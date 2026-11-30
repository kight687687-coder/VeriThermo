import os
"""Batch-align and render all 15 unseen protein families (ESMFold-WT vs. TEH 2.0 Mode B) in UCSF ChimeraX 1.12
for Supplementary Fig. S1 (`FigS1_ESMFold_15Family_Gallery`).

Sharpness & anti-Z-fighting upgrade (v2 — matching Fig. 6d editorial crispness):
- Eliminates 3D dual-ribbon Z-fighting at 0.08-0.29 A RMSD by rendering ESMFold-WT (#1) as a clean slender
  backbone trace (round xsection 0.34, muted slate gray #9AA6B5) nested cleanly beneath/beside the solid
  TEH 2.0 Mode B ribbon (#2, exact Fig. 6d ocean blue #1A5E9A, width 1.78, thick 0.50).
  -> Zero fuzzy double-silhouette stippling on single-domain folds, while cleanly revealing the 1.37 A WW-domain
     offset on two-domain 1PIN_A!
- Renders every tile at full native 1600x1360 supersample-4 with ZERO post-render downscaling.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
ESMFOLD_DIR = ROOT / "results" / "esmfold_validation"
PRED_DIR = ESMFOLD_DIR / "predicted_pdbs"
SPLITS_JSON = ROOT / "data" / "protein_splits.json"
VAL_JSON = ESMFOLD_DIR / "esmfold_structure_validation.json"
CAND_JSON = ESMFOLD_DIR / "candidates_metadata.json"

OUT_DIR = ROOT / "论文材料" / "figures_v3" / "07_raw_assets" / "chimerax_gallery_15"
ASCII_TMP = Path(r"C:\Users\26518\AppData\Local\Temp\chimerax_gallery_15_v2")
CHIMERAX_BIN = Path(r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX-console.exe")

FOLD_SHORT = {
    "alpha+beta_c_lysozyme": "α+β lysozyme",
    "all_alpha_globin": "all-α globin",
    "alpha+beta_OB_nuclease": "α+β OB-fold",
    "alpha+beta_ubiquitin": "α+β β-grasp",
    "all_beta_trefoil": "all-β trefoil",
    "alpha/beta_flavodoxin": "α/β flavodoxin",
    "all_beta_lipocalin": "all-β β-barrel",
    "all_beta_Ig_FN3": "all-β Ig/FN3",
    "alpha+beta_pancreatic_rnase": "α+β RNase",
    "alpha+beta_FKBP": "α+β FKBP",
    "all_alpha_4helix_bundle": "all-α 4-helix",
    "all_beta_jellyroll_GH11": "all-β jelly-roll",
    "alpha/beta_lactamase": "α/β lactamase",
    "alpha+beta_metalloenzyme": "α+β metallo",
    "alpha/beta_parvulin": "α/β 2-domain",
}

DISPLAY_NAME = {
    "4LYZ_A": "HEW Lysozyme",
    "1BVC_A": "Myoglobin",
    "1SNC_A": "Staph. Nuclease",
    "1UBQ_A": "Ubiquitin",
    "2AFG_A": "Acidic FGF1",
    "1CEY_A": "CheY Regulator",
    "2IFB_A": "Intestinal FABP",
    "1TEN_A": "Tenascin FN3",
    "1RTB_A": "RNase A",
    "1FKB_A": "FKBP12",
    "2ABD_A": "ACBP 4-Helix",
    "1XNB_A": "Xylanase GH11",
    "1BTL_A": "TEM-1 β-Lactamase",
    "1CA2_A": "Carbonic Anh. II",
    "1PIN_A": "Pin1 PPIase",
}


def read_ca_and_lines(pdb_path: Path):
    lines = [ln for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.startswith("ATOM  ")]
    ca_map = {}
    res_order = []
    for ln in lines:
        aname = ln[12:16].strip()
        if aname == "CA":
            rn = int(ln[22:26])
            if rn not in ca_map:
                res_order.append(rn)
                ca_map[rn] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
    ca_arr = np.array([ca_map[r] for r in res_order], dtype=float)
    return lines, res_order, ca_map, ca_arr


def kabsch_align(mobile: np.ndarray, target: np.ndarray):
    cm_m = mobile.mean(axis=0)
    cm_t = target.mean(axis=0)
    P = mobile - cm_m
    Q = target - cm_t
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    aligned = P @ R.T + cm_t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return R, cm_m, cm_t, rmsd


def write_oriented_pdb(lines: list[str], transform_fn, dst: Path):
    out = []
    for ln in lines:
        aname = ln[12:16].strip()
        elem = (ln[76:78].strip() or aname[0]).upper()
        if elem == "H" or aname.startswith("H"):
            continue
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        nxyz = transform_fn(xyz)
        out.append(ln[:30] + f"{nxyz[0]:8.3f}{nxyz[1]:8.3f}{nxyz[2]:8.3f}" + ln[54:])
    out += ["TER", "END"]
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASCII_TMP.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))["test"]
    val_rows = json.loads(VAL_JSON.read_text(encoding="utf-8"))["rows"]
    cands = json.loads(CAND_JSON.read_text(encoding="utf-8"))

    val_mb = {r["pdb"]: r for r in val_rows if r["group"] == "M5_TEH2_Full_ModeB"}
    cand_mb = {c["pdb"]: c for c in cands if c["group"] == "M5_TEH2_Full_ModeB"}

    def sort_key(p):
        f = p["fold"]
        grp = 0 if f.startswith("all_alpha") else (1 if f.startswith("all_beta") else (2 if f.startswith("alpha/beta") else 3))
        return (grp, float(val_mb[p["key"]]["ca_rmsd_vs_esmwt"]))

    ordered = sorted(splits, key=sort_key)

    cx_blocks = [
        "from chimerax.core.commands import run",
        "def run_all(cmds):",
        "    for c in cmds: run(session, c)",
    ]

    gallery_meta = []
    for p in ordered:
        key = p["key"]
        wt_pdb = PRED_DIR / f"{key}__WT.pdb"
        mb_pdb = PRED_DIR / f"{key}__M5_TEH2_Full_ModeB.pdb"
        clean_pdb = ROOT / "结果" / "v4_formal" / "evoef2_cache" / key / f"{key}_clean.pdb"

        _, clean_res, _, _ = read_ca_and_lines(clean_pdb)
        wt_lines, esm_res, wt_ca_map, wt_ca = read_ca_and_lines(wt_pdb)
        mb_lines, _, mb_ca_map, mb_ca = read_ca_and_lines(mb_pdb)

        pdb_to_esm = {pr: er for pr, er in zip(clean_res, esm_res)}
        muts = cand_mb[key]["mutations"]
        mut_esm = [pdb_to_esm[int(m[1:-1])] for m in muts]
        core_esm = [pdb_to_esm[c] for c in p["core_sites"] if c in pdb_to_esm]

        R_kab, cm_m, cm_t, calc_rmsd = kabsch_align(mb_ca, wt_ca)

        wt_c = wt_ca - cm_t
        _, _, vt = np.linalg.svd(wt_c, full_matrices=False)
        R_pca = vt.copy()
        if np.linalg.det(R_pca) < 0:
            R_pca[2] *= -1
        mut_xyz_pca = np.array([(wt_ca_map[r] - cm_t) @ R_pca.T for r in mut_esm])
        if float(np.mean(mut_xyz_pca[:, 2])) < 0:
            R_pca[0] *= -1
            R_pca[2] *= -1

        wt_out = ASCII_TMP / f"{key}_wt.pdb"
        mb_out = ASCII_TMP / f"{key}_mb.pdb"
        write_oriented_pdb(wt_lines, lambda xyz, ct=cm_t, rp=R_pca: (xyz - ct) @ rp.T, wt_out)
        write_oriented_pdb(mb_lines, lambda xyz, cm=cm_m, rk=R_kab, rp=R_pca: ((xyz - cm) @ rk.T) @ rp.T, mb_out)

        m_pts = np.array([mb_ca_map[r] for r in mut_esm], dtype=float)
        dm = np.sqrt(np.sum((m_pts[:, None, :] - m_pts[None, :, :]) ** 2, axis=-1)) + np.eye(len(mut_esm)) * 999.0
        d_min = float(np.min(dm))

        raw_png = ASCII_TMP / f"{key}_raw.png"
        if raw_png.exists():
            raw_png.unlink()

        core_sel = ",".join(str(x) for x in sorted(core_esm))
        mut_sel = ",".join(str(x) for x in sorted(mut_esm))

        # Key anti-Z-fighting recipe:
        # #1 (ESMFold-WT): sleek slender round trace (width 0.34, thick 0.34) — ZERO interpenetration with #2 ribbon
        #   when RMSD ~ 0.1 A, yet crisply visible wherever backbone shifts (e.g. 1PIN_A WW domain at 1.37 A)!
        # #2 (TEH 2.0 Mode B): solid sculpted Fig. 6d ocean blue (#1A5E9A) ribbon (width 1.78, thick 0.50)
        cx_blocks.append(f"""
run_all([
    'close all',
    'set bgColor white',
    'windowsize 1400 1200',
    'open "{wt_out.as_posix()}"',
    'open "{mb_out.as_posix()}"',
    'hide atoms',
    'cartoon',
    'cartoon style #1 arrows false xsection round width 0.34 thick 0.34',
    'color #1 #A6B2C0',
    'cartoon style #2 arrows true xsection oval width 1.78 thick 0.50',
    'color #2 #1A5E9A',
    'show #2:{core_sel} & ~@N,C,O atoms',
    'style #2:{core_sel} stick',
    'color #2:{core_sel} #1F8A70',
    'color #2:{core_sel} #1F8A70 target c',
    'size #2:{core_sel} stickRadius 0.28',
    'show #2:{mut_sel} & ~@N,C,O atoms',
    'style #2:{mut_sel} stick',
    'color #2:{mut_sel} #D45D30',
    'size #2:{mut_sel} stickRadius 0.26',
    'style #2:{mut_sel}@CA sphere',
    'size #2:{mut_sel}@CA atomRadius 1.65',
    'lighting soft',
    'lighting shadows true intensity 0.38',
    'graphics silhouettes true width 1.15 color #2B3036',
    'camera ortho',
    'view pad 0.08',
    'zoom 0.98',
    'save "{raw_png.as_posix()}" width 1600 height 1360 supersample 4 transparentBackground true',
])
""")
        gallery_meta.append({
            "pdb": key,
            "display_name": DISPLAY_NAME[key],
            "fold_raw": p["fold"],
            "fold_short": FOLD_SHORT[p["fold"]],
            "length": int(p["length"]),
            "mutations": muts,
            "core_sites_pdb": p["core_sites"],
            "rmsd_vs_esmwt": round(float(val_mb[key]["ca_rmsd_vs_esmwt"]), 3),
            "calc_rmsd": round(calc_rmsd, 3),
            "plddt": round(float(val_mb[key]["plddt"]), 2),
            "min_mut_ca_dist": round(d_min, 2),
            "png_name": f"{key}_gallery.png",
        })

    script_path = ASCII_TMP / "render_all_15_v2.py"
    script_path.write_text("\n".join(cx_blocks), encoding="utf-8")

    proc = subprocess.run([str(CHIMERAX_BIN), "--exit", str(script_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        print("ChimeraX stderr:", proc.stderr[-1200:])

    for item in gallery_meta:
        key = item["pdb"]
        raw_png = ASCII_TMP / f"{key}_raw.png"
        if not raw_png.exists():
            raise RuntimeError(f"Missing render for {key}!\nSTDERR:\n{proc.stderr[-800:]}")
        img = Image.open(raw_png).convert("RGBA")
        bbox = img.getbbox()
        if bbox:
            pad = 16
            x0, y0, x1, y1 = bbox
            img = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))
        # Keep FULL native resolution (NO thumbnail downscaling!)
        dst = OUT_DIR / item["png_name"]
        img.save(dst, optimize=True)
        item["png_size"] = list(img.size)

    (OUT_DIR / "gallery_15_meta.json").write_text(json.dumps(gallery_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Batch-rendered all {len(gallery_meta)}/15 razor-sharp anti-Z-fighting tiles to {OUT_DIR}")


if __name__ == "__main__":
    main()
