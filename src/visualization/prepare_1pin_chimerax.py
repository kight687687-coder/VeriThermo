"""Prepare catalytic-domain-aligned (PDB 45-163) 1PIN_A PDBs and UCSF ChimeraX rendering script.

Superimposes ONLY the 3 requested ESMFold v1 structures (no crystal structure):
  1. 1PIN_A__WT.pdb (ESMFold-WT)
  2. 1PIN_A__M5_TEH2_Full_ModeB.pdb (TEH 2.0 Mode B)
  3. 1PIN_A__M3_Evo_GA_ModeB.pdb (Evo-GA Mode B)

Operations:
- Performs exact Kabsch SVD superposition anchored on C-terminal PPIase catalytic domain (PDB 45-163;
  sequential ESMFold residues 35-153).
- Renumbers residues cleanly to canonical 1PIN_A PDB numbering (WW domain 6-39; PPIase domain 45-163).
- Applies a single shared rigid-body camera orientation placing the catalytic-to-WW axis and the
  19.96 A Evo-GA hinge-swing vector cleanly in the XY screen plane (front view along -Z) so the
  WW-domain swing and G45S hinge-boundary mutation are unobstructed.
- Writes a reproducible headless UCSF ChimeraX command script (.cxc) for 2400x2400 supersample-4 PNG export.
"""
from __future__ import annotations

import os

import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
PRED_DIR = ROOT / "results" / "esmfold_validation" / "predicted_pdbs"
WORK_DIR = ROOT / "论文材料" / "figures_v2" / "chimerax_1pin"


def parse_pdb_atoms(pdb_path: Path):
    lines = pdb_path.read_text(encoding="utf-8").splitlines()
    atoms = []
    for line in lines:
        if line.startswith("ATOM"):
            resseq = int(line[22:26])
            name = line[12:16].strip()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            atoms.append((resseq, name, xyz, line))
    return atoms


def get_ca_coords(atoms) -> np.ndarray:
    return np.array([xyz for (_, name, xyz, _) in atoms if name == "CA"], dtype=float)


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rigid transform mapping P onto Q: P_aligned = (P - cp) @ R.T + cq."""
    cp = P.mean(axis=0)
    cq = Q.mean(axis=0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0])
    R = Vt.T @ D @ U.T
    return R, cp, cq


def seq_to_pdb_resnum(seq_idx_1based: int) -> int:
    """Map ESMFold 1..153 sequential index to canonical 1PIN_A PDB numbering (6..39, 45..163)."""
    if seq_idx_1based <= 34:
        return seq_idx_1based + 5       # 1->6, ..., 34->39 (G39)
    return seq_idx_1based + 10          # 35->45 (G45), ..., 153->163


def write_transformed_pdb(atoms, transform_fn, out_path: Path) -> None:
    out_lines = []
    for resseq, _, xyz, raw in atoms:
        new_xyz = transform_fn(xyz)
        pdb_num = seq_to_pdb_resnum(resseq)
        # Preserve exact PDB fixed-width columns while updating resseq (23-26) and x,y,z (31-54)
        new_line = (
            raw[:22]
            + f"{pdb_num:4d}"
            + raw[26:30]
            + f"{new_xyz[0]:8.3f}{new_xyz[1]:8.3f}{new_xyz[2]:8.3f}"
            + raw[54:]
        )
        out_lines.append(new_line)
    out_lines.append("TER")
    out_lines.append("END")
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    wt_atoms = parse_pdb_atoms(PRED_DIR / "1PIN_A__WT.pdb")
    teh_atoms = parse_pdb_atoms(PRED_DIR / "1PIN_A__M5_TEH2_Full_ModeB.pdb")
    ga_atoms = parse_pdb_atoms(PRED_DIR / "1PIN_A__M3_Evo_GA_ModeB.pdb")

    ca_wt = get_ca_coords(wt_atoms)
    ca_teh = get_ca_coords(teh_atoms)
    ca_ga = get_ca_coords(ga_atoms)
    assert len(ca_wt) == len(ca_teh) == len(ca_ga) == 153

    # Step 1: Kabsch-align TEH 2.0 (Mode B) and Evo-GA (Mode B) onto WT using catalytic domain (indices 34:153 = PDB 45-163)
    R_teh, cp_teh, cq_wt = kabsch(ca_teh[34:], ca_wt[34:])
    R_ga, cp_ga, _ = kabsch(ca_ga[34:], ca_wt[34:])

    ca_teh_on_wt = (ca_teh - cp_teh) @ R_teh.T + cq_wt
    ca_ga_on_wt = (ca_ga - cp_ga) @ R_ga.T + cq_wt

    # Step 2: Compute an optimal publication viewing frame (XY screen plane)
    # Place Catalytic domain at bottom (-Y), WT WW domain at upper-left, Evo-GA WW domain swinging right (+X)
    cat_com = ca_wt[34:].mean(axis=0)
    ww_wt_com = ca_wt[:34].mean(axis=0)
    ww_ga_com = ca_ga_on_wt[:34].mean(axis=0)
    ww_teh_com = ca_teh_on_wt[:34].mean(axis=0)

    swing_vec = ww_ga_com - ww_wt_com
    x_axis = swing_vec / np.linalg.norm(swing_vec)
    up_raw = (0.5 * (ww_wt_com + ww_ga_com)) - cat_com
    y_axis = up_raw - np.dot(up_raw, x_axis) * x_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    # Right-handed rotation matrix mapping world -> camera frame
    R_cam = np.vstack([x_axis, y_axis, z_axis])  # rows are new basis vectors

    all_pts = np.vstack([ca_wt, ca_teh_on_wt, ca_ga_on_wt])
    center = all_pts.mean(axis=0)

    def to_cam_wt(v):
        return (v - center) @ R_cam.T

    def to_cam_teh(v):
        v_wt = (v - cp_teh) @ R_teh.T + cq_wt
        return (v_wt - center) @ R_cam.T

    def to_cam_ga(v):
        v_wt = (v - cp_ga) @ R_ga.T + cq_wt
        return (v_wt - center) @ R_cam.T

    wt_out = WORK_DIR / "1PIN_A_WT_aligned.pdb"
    teh_out = WORK_DIR / "1PIN_A_TEH2_ModeB_aligned.pdb"
    ga_out = WORK_DIR / "1PIN_A_EvoGA_ModeB_aligned.pdb"

    write_transformed_pdb(wt_atoms, to_cam_wt, wt_out)
    write_transformed_pdb(teh_atoms, to_cam_teh, teh_out)
    write_transformed_pdb(ga_atoms, to_cam_ga, ga_out)

    # Record exact landmarks in camera coordinates for verification & panel annotations
    landmarks = {
        "cat_com": to_cam_wt(cat_com).tolist(),
        "ww_wt_com": to_cam_wt(ww_wt_com).tolist(),
        "ww_teh_com": to_cam_wt(ww_teh_com).tolist(),
        "ww_ga_com": to_cam_wt(ww_ga_com).tolist(),
        "g39_wt": to_cam_wt(ca_wt[33]).tolist(),
        "g45_wt": to_cam_wt(ca_wt[34]).tolist(),
        "g45s_ga": to_cam_wt(ca_ga_on_wt[34]).tolist(),
        "ww_centroid_shift_teh_A": float(np.linalg.norm(ww_teh_com - ww_wt_com)),
        "ww_centroid_shift_ga_A": float(np.linalg.norm(ww_ga_com - ww_wt_com)),
        "cat_rmsd_teh_A": float(np.sqrt(np.mean(np.sum((ca_teh_on_wt[34:] - ca_wt[34:]) ** 2, axis=1)))),
        "cat_rmsd_ga_A": float(np.sqrt(np.mean(np.sum((ca_ga_on_wt[34:] - ca_wt[34:]) ** 2, axis=1)))),
    }
    (WORK_DIR / "landmarks.json").write_text(json.dumps(landmarks, indent=2), encoding="utf-8")

    # Step 3: Write UCSF ChimeraX command script (.cxc)
    render_png = (WORK_DIR / "1PIN_A_chimerax_raw.png").as_posix()
    cxc = f"""# UCSF ChimeraX publication render of 1PIN_A (Pin1) superposition
# Anchored on C-terminal PPIase catalytic domain (PDB residues 45-163)
set bgColor white
windowsize 2200 2200

open "{wt_out.as_posix()}"
open "{teh_out.as_posix()}"
open "{ga_out.as_posix()}"

# Clean cartoon ribbons only (no solvent/hydrogens)
hide atoms
cartoon
cartoon style protein arrows true xsection oval width 1.65 thick 0.45

# Unified Nature/BiB suite color palette:
# #1 = ESMFold-WT (translucent neutral gray reference)
# #2 = TEH 2.0 Mode B (hero Nature cobalt #0F4D92)
# #3 = Evo-GA Mode B (alert warm brick-amber #D45D30)
color #1 #BFC5CC
transparency #1 42 target c
color #2 #0F4D92
color #3 #D45D30

# Highlight hinge-boundary culprit mutation G45S on Evo-GA (#3:45) as prominent brick-red spheres+sticks
show #3:45 atoms
style #3:45 ball
color #3:45 #B64342
color #3:45@CA #B64342
size #3:45@CA atomRadius 1.35

# Highlight intact hinge boundary G39 and G45 C-alpha markers on TEH 2.0 (#2)
show #2:39,45@CA
style #2:39,45@CA sphere
color #2:39,45@CA #0F4D92
size #2:39,45@CA atomRadius 1.05

# Highlight protected catalytic core side chains (H59, C113, S154, H157) on TEH 2.0 in muted teal
show #2:59,113,154,157 sideonly
style #2:59,113,154,157 stick
color #2:59,113,154,157 #2F8F83

# Publication lighting & subtle ink silhouettes
lighting soft
lighting shadows true intensity 0.40
graphics silhouettes true width 1.5 color #2B3036

# Fit cleanly in front view (pre-oriented XY swing plane) with generous margin for labels
camera ortho
view pad 0.14
zoom 0.92

save "{render_png}" width 2400 height 2400 supersample 4 transparentBackground false
exit
"""
    cxc_path = WORK_DIR / "render_1pin_a.cxc"
    cxc_path.write_text(cxc, encoding="utf-8")
    print(f"Prepared aligned PDBs and ChimeraX script in {WORK_DIR}")
    print(json.dumps(landmarks, indent=2))


if __name__ == "__main__":
    main()
