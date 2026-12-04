"""Post-Colab Analyzer for Upgrade 1 (Updated Main-15 M5 Exact) + Upgrade 3 (Cross-CATH Multi-Domain Hinge Benchmark).

Reads:
  - Existing frozen Main-15 predicted PDBs (WT, TopK, Evo-GA) from: 论文材料/esmfold/predicted_pdbs/
  - New Colab-predicted PDBs (from all_upgrade_esmfold.fasta) from: 论文材料/esmfold_upgrade/predicted_pdbs/
    (or automatically unzips 论文材料/esmfold_upgrade/esmfold_colab_results.zip if present)
Computes:
  1) Updated Main-15 Table (WT, VeriThermo Exact Mode B, VeriThermo Exact Mode A, TopK Mode B, Evo-GA Mode B)
  2) Cross-CATH Multi-Domain Hinge Stress Table (global RMSD vs ESMFold-WT, <1.5 A gate, pLDDT,
     single-domain intra-domain RMSDs, and anchored inter-domain centroid swing in Angstroms!)
"""
from __future__ import annotations

import os

import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from Bio.PDB import PDBParser, Superimposer
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
OLD_ESMFOLD_DIR = ROOT / "论文材料" / "esmfold" / "predicted_pdbs"
UP_DIR = ROOT / "results" / "esmfold_upgrade"
UP_PDB_DIR = UP_DIR / "predicted_pdbs"
META_JSON = UP_DIR / "upgrade_esmfold_metadata.json"
HINGE_MANIFEST = ROOT / "data" / "hinge_stress" / "hinge_benchmark_manifest.json"
SPLITS_JSON = ROOT / "data" / "protein_splits.json"
MAIN_CACHE = ROOT / "results" / "evoef2_cache"


def load_ca_and_plddt(pdb_path: Path) -> Tuple[List[int], np.ndarray, float, List]:
    """Return (resnums_1based_seq_idx_list, ca_coords [L,3], mean_plddt [0..100], ca_atoms)."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("s", str(pdb_path))
    model = next(struct.get_models())
    cas, coords, bfacs, rnums = [], [], [], []
    for chain in model:
        for res in chain:
            if res.id[0] == " " and "CA" in res:
                cas.append(res["CA"])
                coords.append(res["CA"].get_coord().astype(np.float64))
                bfacs.append(float(res["CA"].get_bfactor()))
                rnums.append(int(res.id[1]))
        break
    mean_b = float(np.mean(bfacs))
    if 0.0 < mean_b <= 1.05:
        mean_b *= 100.0
    return rnums, np.stack(coords, axis=0), mean_b, cas


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Optimal rigid transform (R, t) aligning P onto Q: P_aligned = P @ R.T + t. Returns (rmsd, R, t)."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = cQ - cP @ R.T
    P_al = P @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=-1))))
    return rmsd, R, t


def span_indices(rnums_crystal: List[int], spans: List[List[int]]) -> np.ndarray:
    """Map crystal residue-number spans [(s, e), ...] to 0-based indices along the ESMFold sequence."""
    idxs = []
    for idx, rnum in enumerate(rnums_crystal):
        if any(s <= rnum <= e for s, e in spans):
            idxs.append(idx)
    return np.array(idxs, dtype=int)


def get_crystal_rnums(clean_pdb: Path, chain: str) -> List[int]:
    rnums = []
    seen = set()
    for line in clean_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[21] == chain and line[12:16].strip() == "CA":
            if line[16] not in (" ", "A", "1"):
                continue
            r = int(line[22:26].strip())
            if r not in seen:
                seen.add(r)
                rnums.append(r)
    return sorted(rnums)


def main():
    UP_PDB_DIR.mkdir(parents=True, exist_ok=True)
    # Auto-extract any colab zip placed in UP_DIR
    for zf in UP_DIR.glob("*.zip"):
        with zipfile.ZipFile(zf, "r") as z:
            for member in z.namelist():
                if member.endswith(".pdb"):
                    fname = Path(member).name
                    dst = UP_PDB_DIR / fname
                    if not dst.exists():
                        dst.write_bytes(z.read(member))
        print(f"Extracted PDBs from {zf.name} -> {UP_PDB_DIR}")

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    found = list(UP_PDB_DIR.glob("*.pdb"))
    print(f"Found {len(found)} predicted PDBs in {UP_PDB_DIR} (expected {len(meta)})")
    if len(found) < len(meta):
        missing = [m["seq_id"] for m in meta if not (UP_PDB_DIR / f"{m['seq_id']}.pdb").exists()]
        print(f"WARNING: Missing {len(missing)} PDBs (first 10): {missing[:10]}")
        if not found:
            return

    # 1) Updated Main-15 Structure Fidelity Table
    print("\n================ UPDATED MAIN-15 STRUCTURE FIDELITY (Upgrade 1 Exact Shell M5) ================")
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    main_groups = [
        ("WT", lambda pk: OLD_ESMFOLD_DIR / f"{pk}__WT.pdb"),
        ("VeriThermo_Exact_ModeB", lambda pk: UP_PDB_DIR / f"MAIN15__{pk}__M5_Exact_ModeB.pdb"),
        ("VeriThermo_Exact_ModeA", lambda pk: UP_PDB_DIR / f"MAIN15__{pk}__M5_Exact_ModeA.pdb"),
        ("TopK_Stacking_ModeB", lambda pk: OLD_ESMFOLD_DIR / f"{pk}__M1_TopK_Stacking_ModeB.pdb"),
        ("Evo_GA_ModeB", lambda pk: OLD_ESMFOLD_DIR / f"{pk}__M3_Evo_GA_ModeB.pdb"),
    ]
    main_summary = {}
    main_records = []
    for gname, path_fn in main_groups:
        plddts, rmsds_wt, rmsds_crys = [], [], []
        for pinfo in splits["test"]:
            pk = pinfo["key"]
            p_path = path_fn(pk)
            wt_path = OLD_ESMFOLD_DIR / f"{pk}__WT.pdb"
            crys_path = MAIN_CACHE / pk / f"{pinfo['pdb_id']}_{pinfo['chain']}_clean.pdb"
            if not p_path.exists():
                continue
            _, xyz, plddt, _ = load_ca_and_plddt(p_path)
            _, xyz_wt, _, _ = load_ca_and_plddt(wt_path)
            _, xyz_cr, _, _ = load_ca_and_plddt(crys_path)
            n = min(len(xyz), len(xyz_wt))
            r_wt, _, _ = kabsch_rmsd(xyz[:n], xyz_wt[:n])
            nc = min(len(xyz), len(xyz_cr))
            r_cr, _, _ = kabsch_rmsd(xyz[:nc], xyz_cr[:nc])
            plddts.append(plddt)
            rmsds_wt.append(r_wt)
            rmsds_crys.append(r_cr)
            main_records.append({"pdb": pk, "group": gname, "plddt": round(plddt, 2), "rmsd_wt": round(r_wt, 3), "rmsd_crys": round(r_cr, 3)})
        if rmsds_wt:
            lt15 = sum(1 for x in rmsds_wt if x < 1.5)
            main_summary[gname] = {
                "n": len(rmsds_wt),
                "plddt_mean": round(float(np.mean(plddts)), 2),
                "plddt_sd": round(float(np.std(plddts, ddof=1)), 2),
                "rmsd_wt_mean": round(float(np.mean(rmsds_wt)), 3),
                "rmsd_wt_sd": round(float(np.std(rmsds_wt, ddof=1)), 3),
                "rmsd_wt_median": round(float(np.median(rmsds_wt)), 3),
                "rmsd_wt_max": round(float(np.max(rmsds_wt)), 3),
                "rmsd_crys_mean": round(float(np.mean(rmsds_crys)), 3),
                "pass_1p5A": f"{lt15}/{len(rmsds_wt)}",
            }
            s = main_summary[gname]
            print(
                f"  {gname:24s} | pLDDT={s['plddt_mean']:5.2f} (±{s['plddt_sd']:4.2f}) "
                f"| RMSD_WT={s['rmsd_wt_mean']:.3f} (med={s['rmsd_wt_median']:.3f}, max={s['rmsd_wt_max']:.3f}) "
                f"| <1.5A={s['pass_1p5A']}"
            )

    # 2) Multi-Domain Hinge Stress Benchmark Analysis
    hinge_manifest = json.loads(HINGE_MANIFEST.read_text(encoding="utf-8"))
    hinge_prots = hinge_manifest["proteins"]
    hinge_groups = ["WT", "M1_TopK_Stacking", "M3_Evo_GA", "M6_PLM_MCMC", "M5_VeriThermo_Exact"]
    hinge_records = []
    print(f"\n================ UPGRADE 3 MULTI-DOMAIN HINGE STRESS FOLDING (N={len(hinge_prots)}) ================")
    for pinfo in hinge_prots:
        pk = pinfo["key"]
        wt_pdb = UP_PDB_DIR / f"HINGE__{pk}__WT.pdb"
        if not wt_pdb.exists():
            continue
        clean_pdb = ROOT / "results" / "upgrade3_hinge" / "evoef2_cache" / pk / f"{pinfo['pdb_id']}_{pinfo['chain']}_clean.pdb"
        crys_rnums = get_crystal_rnums(clean_pdb, pinfo["chain"])
        idx_a = span_indices(crys_rnums, pinfo["domain_a"])
        idx_b = span_indices(crys_rnums, pinfo["domain_b"])
        # Anchor on larger domain so smaller domain's hinge swing is measured consistently
        if len(idx_b) >= len(idx_a):
            anc_idx, mob_idx = idx_b, idx_a
        else:
            anc_idx, mob_idx = idx_a, idx_b

        _, xyz_wt, plddt_wt, _ = load_ca_and_plddt(wt_pdb)
        row_str = []
        for gname in hinge_groups:
            p_pdb = UP_PDB_DIR / f"HINGE__{pk}__{gname}.pdb"
            if not p_pdb.exists():
                continue
            _, xyz, plddt, _ = load_ca_and_plddt(p_pdb)
            n = min(len(xyz), len(xyz_wt))
            rmsd_global, _, _ = kabsch_rmsd(xyz[:n], xyz_wt[:n])
            # Intra-domain RMSDs
            rmsd_anc, R_anc, t_anc = kabsch_rmsd(xyz[anc_idx], xyz_wt[anc_idx])
            rmsd_mob, _, _ = kabsch_rmsd(xyz[mob_idx], xyz_wt[mob_idx])
            # Anchored inter-domain centroid shift of mobile domain!
            mob_aligned = xyz[mob_idx] @ R_anc.T + t_anc
            centroid_shift = float(np.linalg.norm(mob_aligned.mean(axis=0) - xyz_wt[mob_idx].mean(axis=0)))
            peak_mob_disp = float(np.max(np.linalg.norm(mob_aligned - xyz_wt[mob_idx], axis=-1)))
            hinge_records.append({
                "pdb": pk, "name": pinfo["name"], "cath": pinfo["cath_topology"],
                "group": gname, "plddt": round(plddt, 2), "d_plddt": round(plddt - plddt_wt, 2),
                "rmsd_global": round(rmsd_global, 3),
                "rmsd_anchor_dom": round(rmsd_anc, 3),
                "rmsd_mobile_dom": round(rmsd_mob, 3),
                "centroid_shift_A": round(centroid_shift, 3),
                "peak_mobile_disp_A": round(peak_mob_disp, 3),
            })
            if gname != "WT":
                row_str.append(f"{gname.split('_')[0]}:{rmsd_global:.2f}A(c={centroid_shift:.1f}A)")
        print(f"  {pk:7s} ({pinfo['name']:20s}) | " + " | ".join(row_str))

    hinge_summary = {}
    print("\n--- Hinge Stress Group Summary ---")
    for gname in hinge_groups:
        sub = [r for r in hinge_records if r["group"] == gname]
        if not sub:
            continue
        rg = [r["rmsd_global"] for r in sub]
        cs = [r["centroid_shift_A"] for r in sub]
        pl = [r["plddt"] for r in sub]
        hinge_summary[gname] = {
            "n": len(sub),
            "plddt_mean": round(float(np.mean(pl)), 2),
            "rmsd_global_mean": round(float(np.mean(rg)), 3),
            "rmsd_global_median": round(float(np.median(rg)), 3),
            "rmsd_global_max": round(float(np.max(rg)), 3),
            "centroid_shift_mean": round(float(np.mean(cs)), 3),
            "centroid_shift_max": round(float(np.max(cs)), 3),
            "pass_1p5A": f"{sum(1 for x in rg if x < 1.5)}/{len(sub)}",
            "pass_2p0A": f"{sum(1 for x in rg if x < 2.0)}/{len(sub)}",
        }
        s = hinge_summary[gname]
        print(
            f"  {gname:22s} | pLDDT={s['plddt_mean']:5.2f} | GlobalRMSD={s['rmsd_global_mean']:.3f} (max={s['rmsd_global_max']:.3f}) "
            f"| CentroidShift={s['centroid_shift_mean']:.2f}A (max={s['centroid_shift_max']:.2f}A) | <1.5A={s['pass_1p5A']}"
        )

    out_file = UP_DIR / "upgrade_esmfold_analysis.json"
    out_file.write_text(
        json.dumps(
            {
                "main15_summary": main_summary,
                "main15_records": main_records,
                "hinge_summary": hinge_summary,
                "hinge_records": hinge_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved complete ESMFold upgrade analysis to {out_file}")


if __name__ == "__main__":
    main()
