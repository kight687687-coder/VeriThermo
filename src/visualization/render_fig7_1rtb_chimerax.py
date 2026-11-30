import os
"""Render three ultra-crisp native-resolution UCSF ChimeraX 1.12 views for Fig. 7 (1RTB_A RNase A lock-3-fix-1 repair).

Sharpness & contrast upgrade (v3 — matching Fig. 6d editorial crispness):
- Native 2000x2000 supersample-4 rendering with ZERO post-render downscaling and ZERO sub-cropping
- Pocket 123 framed natively tight in ChimeraX (`pad 0.24`, `zoom 1.12`) -> ~950 effective DPI at final print size
- Sculpted slate ribbon (#9AA9BC global, #B0BCC9 pocket) + exact Fig. 6d palette (#1A5E9A cobalt, #1F8A70 teal, #C84B59 rose)
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
REPAIR_DIR = ROOT / "论文材料" / "figures_v3" / "07_raw_assets" / "chimerax_repair"
ASCII_TMP = Path(r"C:\Users\26518\AppData\Local\Temp\chimerax_fig7_1rtb_v3")
CHIMERAX_BIN = Path(r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX-console.exe")

PRE_PDB = REPAIR_DIR / "1RTB_A_pre_repair.pdb"
POST_PDB = REPAIR_DIR / "1RTB_A_post_repair.pdb"


def load_pdb_atoms(pdb_path: Path):
    lines = [ln for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.startswith("ATOM  ")]
    atoms = {}
    ca_all = []
    for ln in lines:
        rnum = int(ln[22:26])
        aname = ln[12:16].strip()
        elem = (ln[76:78].strip() or aname[0]).upper()
        if elem == "H" or aname.startswith("H"):
            continue
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        atoms[(rnum, aname)] = xyz
        if aname == "CA":
            ca_all.append(xyz)
    return lines, atoms, np.array(ca_all, dtype=float)


def write_transformed_pdb(raw_lines: list[str], center: np.ndarray, R: np.ndarray, dst: Path) -> None:
    out = []
    for ln in raw_lines:
        aname = ln[12:16].strip()
        elem = (ln[76:78].strip() or aname[0]).upper()
        if elem == "H" or aname.startswith("H"):
            continue
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        nxyz = (xyz - center) @ R.T
        out.append(ln[:30] + f"{nxyz[0]:8.3f}{nxyz[1]:8.3f}{nxyz[2]:8.3f}" + ln[54:])
    out += ["TER", "END"]
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def compute_global_frame(atoms: dict, ca_all: np.ndarray):
    com = ca_all.mean(axis=0)
    centered = ca_all - com
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    key_res = [12, 41, 119, 64, 76, 83, 123, 79]
    key_pts = np.array([atoms[(r, "CA")] - com for r in key_res])
    best_R = vt
    best_score = -1e9
    for az_deg in range(0, 360, 15):
        for el_deg in range(-60, 61, 15):
            az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
            Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
            R = Rx @ Rz @ vt
            proj = key_pts @ R.T
            s123_z = proj[6, 2]
            s123_x = proj[6, 0]
            xy = proj[:, :2]
            dmat = np.sqrt(np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)) + np.eye(len(key_res)) * 999.0
            min_sep = float(np.min(dmat))
            score = min_sep * 2.0 + 0.35 * s123_z + 0.25 * s123_x
            if score > best_score:
                best_score = score
                best_R = R
    if np.linalg.det(best_R) < 0:
        best_R[2] *= -1
    return com, best_R


def compute_pocket_frame(pre_atoms: dict, post_atoms: dict, ca_all: np.ndarray):
    com = ca_all.mean(axis=0)
    focus_pts = [
        pre_atoms[(123, "CA")],
        pre_atoms[(123, "CG")],
        pre_atoms[(123, "CE2")],
        pre_atoms[(106, "CG2")],
        pre_atoms[(120, "CD2")],
        post_atoms[(105, "O")],
        post_atoms[(104, "NZ")],
    ]
    center = np.mean(focus_pts, axis=0)
    outward = center - com
    outward = outward / np.linalg.norm(outward)

    check_pts = np.array([
        pre_atoms[(123, "CE2")] - center,
        post_atoms[(123, "OG")] - center,
        pre_atoms[(106, "CG2")] - center,
        pre_atoms[(120, "CD2")] - center,
        post_atoms[(105, "O")] - center,
        post_atoms[(104, "NZ")] - center,
    ])
    other_ca = ca_all - center
    far_ca = other_ca[np.linalg.norm(other_ca, axis=1) > 5.0]

    best_R = np.eye(3)
    best_score = -1e9
    n_dirs = 400
    idx = np.arange(n_dirs)
    z = 1.0 - 2.0 * (idx + 0.5) / n_dirs
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * idx
    dirs = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)

    for z_axis in dirs:
        if np.dot(z_axis, outward) < 0.25:
            continue
        z_far = far_ca @ z_axis
        perp_far = far_ca - np.outer(z_far, z_axis)
        rad_far = np.linalg.norm(perp_far, axis=1)
        fg_blockers = int(np.sum((z_far > 2.5) & (rad_far < 5.5)))

        clash_vec = pre_atoms[(106, "CG2")] - pre_atoms[(123, "CA")]
        x_raw = clash_vec - np.dot(clash_vec, z_axis) * z_axis
        if np.linalg.norm(x_raw) < 1e-4:
            continue
        x_axis = x_raw / np.linalg.norm(x_raw)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        R = np.vstack([x_axis, y_axis, z_axis])

        proj = check_pts @ R.T
        xy = proj[:, :2]
        d_c1 = float(np.linalg.norm(xy[0] - xy[2]))
        d_c2 = float(np.linalg.norm(xy[0] - xy[3]))
        d_h1 = float(np.linalg.norm(xy[1] - xy[4]))
        d_h2 = float(np.linalg.norm(xy[1] - xy[5]))
        d_pair_sep = min(
            float(np.linalg.norm(xy[2] - xy[3])),
            float(np.linalg.norm(xy[4] - xy[5])),
            float(np.linalg.norm(xy[2] - xy[4])),
            float(np.linalg.norm(xy[3] - xy[5])),
        )
        score = (
            -12.0 * fg_blockers
            + 2.0 * min(d_c1, 2.2)
            + 1.5 * min(d_c2, 2.5)
            + 2.0 * min(d_h1, 2.6)
            + 2.0 * min(d_h2, 2.8)
            + 1.5 * d_pair_sep
            + 1.2 * float(np.dot(z_axis, outward))
        )
        if score > best_score:
            best_score = score
            best_R = R
    if np.linalg.det(best_R) < 0:
        best_R[2] *= -1
    return center, best_R


def main() -> None:
    ASCII_TMP.mkdir(parents=True, exist_ok=True)
    pre_lines, pre_atoms, ca_pre = load_pdb_atoms(PRE_PDB)
    post_lines, post_atoms, ca_post = load_pdb_atoms(POST_PDB)

    g_center, g_R = compute_global_frame(pre_atoms, ca_pre)
    global_pdb = ASCII_TMP / "1RTB_A_global.pdb"
    write_transformed_pdb(pre_lines, g_center, g_R, global_pdb)

    p_center, p_R = compute_pocket_frame(pre_atoms, post_atoms, ca_pre)
    pocket_pre_pdb = ASCII_TMP / "1RTB_A_pocket_pre.pdb"
    pocket_post_pdb = ASCII_TMP / "1RTB_A_pocket_post.pdb"
    write_transformed_pdb(pre_lines, p_center, p_R, pocket_pre_pdb)
    write_transformed_pdb(post_lines, p_center, p_R, pocket_post_pdb)

    out_global_raw = ASCII_TMP / "global_raw.png"
    out_pre_raw = ASCII_TMP / "pocket_pre_raw.png"
    out_post_raw = ASCII_TMP / "pocket_post_raw.png"
    for p in (out_global_raw, out_pre_raw, out_post_raw):
        if p.exists():
            p.unlink()

    cx_py = f"""
from chimerax.core.commands import run

def run_all(cmds):
    for c in cmds:
        run(session, c)

# =========================================================================
# VIEW 1: Global RNase A (1RTB_A) Scaffold — crisp sculpted slate ribbon
# =========================================================================
run_all([
    'close all',
    'set bgColor white',
    'windowsize 1600 1600',
    'open "{global_pdb.as_posix()}"',
    'hide atoms',
    'cartoon',
    'cartoon style protein arrows true xsection oval width 1.85 thick 0.50',
    'color #1 #9EB0C4',
    # Protected catalytic triad (His12, Lys41, His119) in Fig 6d muted teal
    'show #1:12,41,119 & ~@N,C,O atoms',
    'style #1:12,41,119 stick',
    'color #1:12,41,119 #1F8A70',
    'color #1:12,41,119 #1F8A70 target c',
    'size #1:12,41,119 stickRadius 0.28',
    # 3 locked safe edits (A64K, Y76K, D83T) in Fig 6d Nature ocean blue
    'show #1:64,76,83 & ~@N,C,O atoms',
    'style #1:64,76,83 stick',
    'color #1:64,76,83 #1A5E9A',
    'color #1:64,76,83 #1A5E9A target c',
    'size #1:64,76,83 stickRadius 0.26',
    'style #1:64,76,83@CA sphere',
    'size #1:64,76,83@CA atomRadius 1.28',
    # Replacement core site M79 (-> M79F) in crisp sky blue
    'show #1:79 & ~@N,C,O atoms',
    'style #1:79 stick',
    'color #1:79 #2E9AD6',
    'color #1:79 #2E9AD6 target c',
    'size #1:79 stickRadius 0.26',
    'style #1:79@CA sphere',
    'size #1:79@CA atomRadius 1.28',
    # Culprit site S123Y in vivid rose-red
    'show #1:123 & ~@N,C,O atoms',
    'style #1:123 ball',
    'color #1:123 #C84B59',
    'color #1:123 #C84B59 target c',
    'size #1:123 stickRadius 0.27',
    'size #1:123@CA atomRadius 1.38',
    'lighting soft',
    'lighting shadows true intensity 0.40',
    'graphics silhouettes true width 1.3 color #2B3036',
    'camera ortho',
    'view pad 0.08',
    'zoom 0.98',
    'save "{out_global_raw.as_posix()}" width 2000 height 2000 supersample 4 transparentBackground true',
])

# =========================================================================
# VIEW 2: Pocket 123 BEFORE Repair — native tight zoom at full 2000x2000!
# =========================================================================
run_all([
    'close all',
    'set bgColor white',
    'windowsize 1600 1600',
    'open "{pocket_pre_pdb.as_posix()}"',
    'hide atoms',
    'cartoon',
    'cartoon style protein arrows true xsection oval width 1.65 thick 0.44',
    'color #1 #B4C0CE',
    'transparency #1 36 target c',
    'transparency #1:104-106,120-124 64 target c',
    # Pocket neighbor residues (Lys104, His105, Ile106, Phe120) — rich dark slate sticks
    'show #1:104,105,106,120 atoms',
    'hide #1:104,106,120@N,C,O',
    'show #1:105@CA,C,O',
    'style #1:104,105,106,120 stick',
    'color #1:104,105,106,120 #3B4452',
    'color #1:104,105,106,120 byhetero',
    'size #1:104,105,106,120 stickRadius 0.23',
    'style #1:105@O #1:104@NZ ball',
    'size #1:105@O #1:104@NZ ballScale 0.36',
    # Clashing partner atoms Ile106.CG2 & Phe120.CD2 in warm amber-terracotta
    'style #1:106@CG2 #1:120@CD2 ball',
    'color #1:106@CG2 #1:120@CD2 #D97706',
    'size #1:106@CG2 #1:120@CD2 ballScale 0.44',
    # Culprit Tyr123 in bold rose-red ball-and-stick
    'show #1:123 & ~@N,C,O atoms',
    'style #1:123 ball',
    'color #1:123 #C84B59',
    'color #1:123@OH #991B1B',
    'size #1:123 stickRadius 0.27',
    'size #1:123 ballScale 0.42',
    # Crisp 3D steric clash pseudobonds
    'distance #1:123@CE2 #1:106@CG2 color #DC2626 radius 0.105 dashes 6',
    'distance #1:123@CD2 #1:106@CG2 color #DC2626 radius 0.085 dashes 6',
    'distance #1:123@OH #1:120@CD2 color #DC2626 radius 0.100 dashes 6',
    'label delete',
    'lighting soft',
    'lighting shadows true intensity 0.38',
    'graphics silhouettes true width 1.4 color #22262A',
    'camera ortho',
    # Native tight zoom on invariant pocket CA frame (fills full 2000x2000 — ZERO post-crop needed!)
    'view #1:104,105,106,120,123@CA pad 0.22',
    'zoom 1.05',
    'clip near -7.5 far 8.5 position 0,0,0',
    'save "{out_pre_raw.as_posix()}" width 2000 height 2000 supersample 4 transparentBackground true',
])

# =========================================================================
# VIEW 3: Pocket 123 AFTER Repair — pixel-identical native 2000x2000 camera!
# =========================================================================
run_all([
    'close all',
    'set bgColor white',
    'windowsize 1600 1600',
    'open "{pocket_post_pdb.as_posix()}"',
    'hide atoms',
    'cartoon',
    'cartoon style protein arrows true xsection oval width 1.65 thick 0.44',
    'color #1 #B4C0CE',
    'transparency #1 36 target c',
    'transparency #1:104-106,120-124 64 target c',
    'show #1:104,105,106,120 atoms',
    'hide #1:104,106,120@N,C,O',
    'show #1:105@CA,C,O',
    'style #1:104,105,106,120 stick',
    'color #1:104,105,106,120 #3B4452',
    'color #1:104,105,106,120 byhetero',
    'size #1:104,105,106,120 stickRadius 0.23',
    'style #1:105@O #1:104@NZ ball',
    'size #1:105@O #1:104@NZ ballScale 0.38',
    # Restored native Ser123 in Fig 6d ocean blue + crimson OG
    'show #1:123 & ~@N,C,O atoms',
    'style #1:123 ball',
    'color #1:123 #1A5E9A',
    'color #1:123@OG #D9383A',
    'size #1:123 stickRadius 0.27',
    'size #1:123 ballScale 0.44',
    # Crisp 3D restored native buried H-bonds in dark teal
    'distance #1:123@OG #1:105@O color #0F766E radius 0.105 dashes 6',
    'distance #1:123@OG #1:104@NZ color #0F766E radius 0.105 dashes 6',
    'label delete',
    'lighting soft',
    'lighting shadows true intensity 0.38',
    'graphics silhouettes true width 1.4 color #22262A',
    'camera ortho',
    'view #1:104,105,106,120,123@CA pad 0.22',
    'zoom 1.05',
    'clip near -7.5 far 8.5 position 0,0,0',
    'save "{out_post_raw.as_posix()}" width 2000 height 2000 supersample 4 transparentBackground true',
])
"""
    script_path = ASCII_TMP / "render_1rtb_fig7_v3.py"
    script_path.write_text(cx_py, encoding="utf-8")

    proc = subprocess.run([str(CHIMERAX_BIN), "--exit", str(script_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        print("ChimeraX stderr:", proc.stderr[-1200:])
    for raw_p in (out_global_raw, out_pre_raw, out_post_raw):
        if not raw_p.exists():
            raise RuntimeError(f"ChimeraX did not produce {raw_p}\nSTDERR:\n{proc.stderr[-1000:]}")

    # Keep FULL native resolution (NO thumbnail downscaling!)
    img_g = Image.open(out_global_raw).convert("RGBA")
    bbox = img_g.getbbox()
    if bbox:
        pad = 24
        x0, y0, x1, y1 = bbox
        img_g = img_g.crop((max(0, x0 - pad), max(0, y0 - pad), min(img_g.width, x1 + pad), min(img_g.height, y1 + pad)))
    img_g.save(REPAIR_DIR / "1RTB_A_global_scaffold.png", optimize=True)

    # Save full native 2000x2000 pocket views directly (zero downscale, zero crop!)
    img_pre = Image.open(out_pre_raw).convert("RGBA")
    img_post = Image.open(out_post_raw).convert("RGBA")
    img_pre.save(REPAIR_DIR / "1RTB_A_pocket123_before.png", optimize=True)
    img_post.save(REPAIR_DIR / "1RTB_A_pocket123_after.png", optimize=True)

    print("Ultra-crisp v3 renders saved:", img_g.size, img_pre.size, img_post.size)


if __name__ == "__main__":
    main()
