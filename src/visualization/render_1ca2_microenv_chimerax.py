import os
"""Classify 1CA2_A into exact TEH 2.0 5 microenvironments (E0-E4) + 6.0 A catalytic shell and render via UCSF ChimeraX 1.12.

Outputs a transparent-background, supersample-4 PNG (`1CA2_A_microenv_transparent.png`) for
inline data-URI embedding inside New Fig. 1 (v3) editable vector SVG.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
PDB_IN = ROOT / "结果" / "v4_formal" / "evoef2_cache" / "1CA2_A" / "1CA2_A_clean.pdb"
OUT_DIR = ROOT / "论文材料" / "figures_v3" / "07_raw_assets" / "chimerax_1ca2"
ASCII_TMP = Path(r"C:\Users\26518\AppData\Local\Temp\chimerax_1ca2")
CHIMERAX_BIN = Path(r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX-console.exe")

CORE_SITES = [94, 96, 119, 199]

MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
POLAR_AA = set("DEKRHNQSTYW")
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "H": 1.20}


def golden_sphere_points(n: int = 100) -> np.ndarray:
    idx = np.arange(n, dtype=float)
    z = 1.0 - 2.0 * (idx + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * idx
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def compute_shrake_rupley_sasa(atom_coords: np.ndarray, atom_radii: np.ndarray, res_idx: np.ndarray, n_res: int) -> np.ndarray:
    """Exact Shrake-Rupley SASA (probe 1.4 A, 100 points/atom) in pure numpy."""
    probe = 1.4
    radii = atom_radii + probe
    pts_unit = golden_sphere_points(100)
    n_atoms = len(atom_coords)
    res_sasa = np.zeros(n_res, dtype=float)

    # Precompute pairwise atom distances once (1CA2_A has ~2000 heavy atoms -> fast!)
    diff = atom_coords[:, None, :] - atom_coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))

    for a in range(n_atoms):
        ra = radii[a]
        # Candidate neighbors whose extended spheres overlap
        nbrs = np.where((dist[a] < (ra + radii)) & (np.arange(n_atoms) != a))[0]
        if len(nbrs) == 0:
            res_sasa[res_idx[a]] += 4.0 * np.pi * ra * ra
            continue
        sphere_pts = atom_coords[a] + ra * pts_unit  # [100, 3]
        nbr_c = atom_coords[nbrs]                     # [M, 3]
        nbr_r2 = (radii[nbrs] ** 2)[None, :]          # [1, M]
        d2 = np.sum((sphere_pts[:, None, :] - nbr_c[None, :, :]) ** 2, axis=-1)
        exposed = np.sum(np.all(d2 >= nbr_r2, axis=1))
        res_sasa[res_idx[a]] += (exposed / 100.0) * 4.0 * np.pi * ra * ra
    return res_sasa


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASCII_TMP.mkdir(parents=True, exist_ok=True)

    raw_lines = [ln for ln in PDB_IN.read_text(encoding="utf-8").splitlines() if ln.startswith("ATOM")]
    res_order: list[int] = []
    res_aa: dict[int, str] = {}
    res_ca: dict[int, np.ndarray] = {}
    res_bfac: dict[int, float] = {}
    atoms_xyz, atoms_rad, atoms_ridx = [], [], []
    polar_side: list[list[np.ndarray]] = []
    all_polar: list[tuple[int, np.ndarray]] = []
    rnum_to_i: dict[int, int] = {}

    for ln in raw_lines:
        rnum = int(ln[22:26])
        rname = ln[17:20].strip()
        if rname not in AA3TO1:
            continue
        if rnum not in rnum_to_i:
            rnum_to_i[rnum] = len(res_order)
            res_order.append(rnum)
            res_aa[rnum] = AA3TO1[rname]
            polar_side.append([])
        i = rnum_to_i[rnum]
        aname = ln[12:16].strip()
        elem = (ln[76:78].strip() or aname[0]).upper()
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        atoms_xyz.append(xyz)
        atoms_rad.append(VDW_RADII.get(elem, 1.70))
        atoms_ridx.append(i)
        if aname == "CA":
            res_ca[rnum] = xyz
            res_bfac[rnum] = float(ln[60:66])
        if elem in ("N", "O", "S"):
            all_polar.append((i, xyz))
            if aname not in ("N", "CA", "C", "O"):
                polar_side[i].append(xyz)

    L = len(res_order)
    ca_coords = np.array([res_ca[r] for r in res_order], dtype=float)
    bfac = np.array([res_bfac[r] for r in res_order], dtype=float)
    seq = "".join(res_aa[r] for r in res_order)

    res_sasa = compute_shrake_rupley_sasa(
        np.array(atoms_xyz), np.array(atoms_rad), np.array(atoms_ridx), L
    )
    rasa = np.array([min(1.0, max(0.0, res_sasa[i] / MAX_ASA.get(seq[i], 180.0))) for i in range(L)])

    dmat = np.sqrt(np.sum((ca_coords[:, None, :] - ca_coords[None, :, :]) ** 2, axis=-1))
    seq_sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    contact_num = np.sum((dmat < 8.0) & (seq_sep > 2), axis=1)
    b_std = float(np.std(bfac))
    bfactor_z = (bfac - float(np.mean(bfac))) / (b_std if b_std > 1e-6 else 1.0)

    # Exact TEH 2.0 5-microenvironment classification
    microenv: dict[int, str] = {}
    for i, rnum in enumerate(res_order):
        aa = seq[i]
        is_e0 = False
        if aa in POLAR_AA and rasa[i] < 0.25 and polar_side[i]:
            for sc in polar_side[i]:
                for j, oc in all_polar:
                    if abs(i - j) > 1 and float(np.linalg.norm(sc - oc)) <= 3.5:
                        is_e0 = True
                        break
                if is_e0:
                    break
        if is_e0:
            microenv[rnum] = "E0"
        elif rasa[i] < 0.20:
            microenv[rnum] = "E1"
        elif rasa[i] >= 0.38:
            microenv[rnum] = "E3"
        elif bfactor_z[i] >= 0.40 or contact_num[i] <= 5:
            microenv[rnum] = "E2"
        else:
            microenv[rnum] = "E4"

    # Protected 6.0 A catalytic shell around C_core = {94, 96, 119, 199}
    core_idxs = [rnum_to_i[r] for r in CORE_SITES if r in rnum_to_i]
    protected = sorted(
        rnum
        for i, rnum in enumerate(res_order)
        if rnum in CORE_SITES or any(float(dmat[i, ci]) <= 6.0 for ci in core_idxs)
    )
    prot_set = set(protected)

    counts = Counter(microenv.values())
    print(f"1CA2_A L={L}, protected (6.0 A shell)={len(protected)} residues, microenv counts={dict(counts)}")

    # Orient 1CA2_A so the catalytic cleft (core centroid) points toward the viewer (+Z)
    com = ca_coords.mean(axis=0)
    core_com = np.mean([res_ca[r] for r in CORE_SITES], axis=0)
    z_axis = core_com - com
    z_axis = z_axis / np.linalg.norm(z_axis)
    # Pick horizontal axis orthogonal to z_axis via PCA of remaining coordinates
    proj = (ca_coords - com) - np.outer((ca_coords - com) @ z_axis, z_axis)
    _, _, vt = np.linalg.svd(proj, full_matrices=False)
    x_axis = vt[0]
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    R_cam = np.vstack([x_axis, y_axis, z_axis])

    # Write oriented clean PDB to ASCII temp folder for ChimeraX
    oriented_pdb = ASCII_TMP / "1CA2_A_oriented.pdb"
    out_pdb_lines = []
    for ln in raw_lines:
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        nxyz = (xyz - com) @ R_cam.T
        out_pdb_lines.append(ln[:30] + f"{nxyz[0]:8.3f}{nxyz[1]:8.3f}{nxyz[2]:8.3f}" + ln[54:])
    out_pdb_lines += ["TER", "END"]
    oriented_pdb.write_text("\n".join(out_pdb_lines) + "\n", encoding="utf-8")

    # Build ChimeraX selection strings per microenvironment (excluding protected shell from editable colors)
    def res_sel(rlist: list[int]) -> str:
        return ":" + ",".join(str(r) for r in sorted(rlist))

    e0_res = [r for r in res_order if microenv[r] == "E0" and r not in prot_set]
    e1_res = [r for r in res_order if microenv[r] == "E1" and r not in prot_set]
    e2_res = [r for r in res_order if microenv[r] == "E2" and r not in prot_set]
    e3_res = [r for r in res_order if microenv[r] == "E3" and r not in prot_set]
    e4_res = [r for r in res_order if microenv[r] == "E4" and r not in prot_set]

    raw_png = ASCII_TMP / "1CA2_A_microenv_raw.png"
    py_script = f"""
from chimerax.core.commands import run

cmds = [
    'set bgColor white',
    'windowsize 1200 1200',
    'open "{oriented_pdb.as_posix()}"',
    'hide atoms',
    'cartoon',
    'cartoon style protein arrows true xsection oval width 1.85 thick 0.50',
    # Color editable scaffold by exact TEH 2.0 microenvironment class (restrained Nature palette)
    'color #1{res_sel(e4_res)} #CFD5DC',  # E4 boundary shell (warm neutral gray)
    'color #1{res_sel(e3_res)} #8FB8DC',  # E3 polar surface (soft sky blue)
    'color #1{res_sel(e2_res)} #2F8F83',  # E2 flexible loops (muted teal)
    'color #1{res_sel(e1_res)} #0F4D92',  # E1 hydrophobic core (deep cobalt)
    'color #1{res_sel(e0_res)} #D98E2B',  # E0 buried polar anchors (warm amber-gold)
    # Mark E0 buried polar H-bond anchors with subtle C-alpha spheres
    'show #1{res_sel(e0_res)}@CA atoms',
    'style #1{res_sel(e0_res)}@CA sphere',
    'color #1{res_sel(e0_res)}@CA #D98E2B',
    'size #1{res_sel(e0_res)}@CA atomRadius 0.95',
    # Highlight 6.0 A protected catalytic shell (P_base) with translucent coral surface + brick-red core sticks
    'color #1{res_sel(protected)} #C85A53',
    'surface #1{res_sel(protected)}',
    'color #1{res_sel(protected)} #D66B64 target s',
    'transparency #1{res_sel(protected)} 68 target s',
    'show #1{res_sel(CORE_SITES)} & ~@N,C,O atoms',
    'style #1{res_sel(CORE_SITES)} stick',
    'color #1{res_sel(CORE_SITES)} #A82828',
    'size #1{res_sel(CORE_SITES)} stickRadius 0.30',
    'lighting soft',
    'lighting shadows true intensity 0.38',
    'graphics silhouettes true width 1.5 color #22262A',
    'camera ortho',
    'view pad 0.08',
    'zoom 0.98',
    'save "{raw_png.as_posix()}" width 2000 height 2000 supersample 4 transparentBackground true',
]
for c in cmds:
    run(session, c)
"""
    script_path = ASCII_TMP / "render_1ca2.py"
    script_path.write_text(py_script, encoding="utf-8")

    subprocess.run([str(CHIMERAX_BIN), "--exit", str(script_path)], check=False)
    if not raw_png.exists():
        raise RuntimeError(f"ChimeraX failed to produce {raw_png}")

    # Tightly crop transparent margins and save compact high-DPI transparent PNG
    img = Image.open(raw_png).convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        pad = 24
        x0, y0, x1, y1 = bbox
        img = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))
    # Resize cleanly to ~1000 px wide (at ~40 mm in Fig. 1 this is >600 DPI while keeping SVG data URI compact!)
    img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    final_png = OUT_DIR / "1CA2_A_microenv_transparent.png"
    img.save(final_png, optimize=True)

    meta = {
        "pdb": "1CA2_A",
        "length": L,
        "core_sites": CORE_SITES,
        "protected_shell_6A_count": len(protected),
        "microenv_counts_all": dict(counts),
        "microenv_counts_editable": {
            "E0": len(e0_res), "E1": len(e1_res), "E2": len(e2_res), "E3": len(e3_res), "E4": len(e4_res),
        },
        "png_size_px": list(img.size),
    }
    (OUT_DIR / "1CA2_A_microenv_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved transparent ChimeraX 1CA2_A render:", final_png, img.size)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
