"""Experiment 0: Calibrate EvoEF2, ThermoMPNN v2, ThermoMPNN-D, ProteinMPNN, and old H against real PTMUL multi-point ddG."""
from __future__ import annotations

import os

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from evoef2_wrapper import EvoEF2Oracle
from neural_priors import (
    AA20,
    KD,
    BiophysicalPriorEngine,
    mutation_additive_tmpnn_ddg,
    mutation_mpnn_naturalness,
)

PTMUL_CSV = ROOT / "数据" / "v4_multi" / "protddg-bench" / "PTMUL" / "ptmul-5fold.csv"
PDB_DIR = ROOT / "数据" / "v4_multi" / "pdbs"
OUT_DIR = ROOT / "results" / "ptmul_calibration"
CACHE_DIR = ROOT / "results" / "ptmul_calibration" / "evoef2_cache"


def old_H_sum(ctx, muts: List[str]) -> float:
    tot = 0.0
    for m in muts:
        idx = ctx.resnum_to_idx[int(m[1:-1])]
        tot += (1.0 - 2.0 * float(ctx.rasa[idx])) * (KD[m[-1]] - KD[m[0]])
    return tot


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(PTMUL_CSV.open("r", encoding="utf-8")))
    # 5 diverse proteins with rich real wet-lab multi-point ddG in PTMUL
    target_pdbs = [("2LZM", "A"), ("1CSP", "A"), ("1BNI", "A"), ("1BVC", "A"), ("2RN2", "A")]

    eng = BiophysicalPriorEngine()
    all_records = []
    per_protein_summary = {}

    for pdb_id, chain in target_pdbs:
        pdb_key = f"{pdb_id}{chain}"
        sub = [r for r in rows if r["PDB"] == pdb_key]
        pdb_path = PDB_DIR / f"{pdb_id}.pdb"
        print(f"\n=== Calibrating {pdb_key} ({len(sub)} real multi-point mutants) ===")
        ctx = eng.build_context(pdb_id, pdb_path, chain)
        oracle = EvoEF2Oracle(pdb_path, chain, CACHE_DIR / pdb_key, num_runs=3)

        # Gather all double mutants for ThermoMPNN-D batch
        double_pairs = []
        double_row_idxs = []
        for idx_r, r in enumerate(sub):
            muts = [m.strip() for m in r["MUTS"].split(";") if m.strip()]
            if len(muts) == 2:
                double_pairs.append((muts[0], muts[1]))
                double_row_idxs.append(idx_r)
        double_preds_map = {}
        if double_pairs:
            dpreds = eng.predict_doubles(pdb_id, chain, double_pairs)
            for idx_r, pred in zip(double_row_idxs, dpreds):
                double_preds_map[idx_r] = float(pred)

        # Also for n>=3, estimate pairwise epistasis correction: sum(single) + sum_{i<j}(double_ij - single_i - single_j)
        # Wait: collect all pairs in n>=3
        high_pairs = []
        high_map = []
        for idx_r, r in enumerate(sub):
            muts = [m.strip() for m in r["MUTS"].split(";") if m.strip()]
            if len(muts) >= 3:
                for a in range(len(muts)):
                    for b in range(a + 1, len(muts)):
                        high_pairs.append((muts[a], muts[b]))
                        high_map.append((idx_r, muts[a], muts[b]))
        high_epi_sum: Dict[int, float] = {}
        if high_pairs:
            hpreds = eng.predict_doubles(pdb_id, chain, high_pairs)
            for (idx_r, m1, m2), pred_ij in zip(high_map, hpreds):
                s1 = mutation_additive_tmpnn_ddg(ctx, [m1])
                s2 = mutation_additive_tmpnn_ddg(ctx, [m2])
                epi = float(pred_ij) - (s1 + s2)
                high_epi_sum[idx_r] = high_epi_sum.get(idx_r, 0.0) + epi

        prot_recs = []
        t0 = time.time()
        all_muts_list = [[m.strip() for m in r["MUTS"].split(";") if m.strip()] for r in sub]
        evo_results = oracle.evaluate_many(all_muts_list, max_workers=4, use_cache=True)
        for idx_r, (r, muts, evo_res) in enumerate(zip(sub, all_muts_list, evo_results)):
            exp_ddg = float(r["DDG"])  # PTMUL: positive = stabilizing!
            add_tmpnn = -mutation_additive_tmpnn_ddg(ctx, muts)  # flip sign -> positive = stabilizing
            if idx_r in double_preds_map:
                epi_tmpnn = -double_preds_map[idx_r]
            else:
                epi_tmpnn = -(mutation_additive_tmpnn_ddg(ctx, muts) + high_epi_sum.get(idx_r, 0.0))
            mpnn_nat = mutation_mpnn_naturalness(ctx, muts) * len(muts)
            old_h = old_H_sum(ctx, muts)
            evo_stab = -evo_res.ddg if evo_res.ok else np.nan  # flip sign -> positive = stabilizing

            rec = {
                "pdb": pdb_key,
                "muts": muts,
                "nmut": len(muts),
                "exp_ddg_stab": exp_ddg,
                "tmpnn_add_stab": add_tmpnn,
                "tmpnn_d_epi_stab": epi_tmpnn,
                "mpnn_llr_sum": mpnn_nat,
                "evoef2_stab": evo_stab,
                "old_H_sum": old_h,
                "evoef2_ok": evo_res.ok,
            }
            prot_recs.append(rec)
            all_records.append(rec)

        print(f"  Evaluated {len(prot_recs)} mutants in {time.time() - t0:.1f}s")
        valid = [x for x in prot_recs if x["evoef2_ok"]]
        y = np.array([x["exp_ddg_stab"] for x in valid])
        stats = {"n": len(valid)}
        for col in ["tmpnn_add_stab", "tmpnn_d_epi_stab", "mpnn_llr_sum", "evoef2_stab", "old_H_sum"]:
            x = np.array([r[col] for r in valid])
            rho = float(spearmanr(x, y).statistic)
            pr = float(pearsonr(x, y).statistic)
            stats[col] = {"spearman": round(rho, 4), "pearson": round(pr, 4)}
            print(f"  {col:18s}: Spearman={rho:+.4f}, Pearson={pr:+.4f}")
        per_protein_summary[pdb_key] = stats

    # Pooled summary
    valid_all = [x for x in all_records if x["evoef2_ok"]]
    y_all = np.array([x["exp_ddg_stab"] for x in valid_all])
    pooled = {"n": len(valid_all)}
    print(f"\n=== POOLED PTMUL CALIBRATION (N={len(valid_all)} real multi-point mutants across 5 proteins) ===")
    for col in ["tmpnn_add_stab", "tmpnn_d_epi_stab", "mpnn_llr_sum", "evoef2_stab", "old_H_sum"]:
        x = np.array([r[col] for r in valid_all])
        rho = float(spearmanr(x, y_all).statistic)
        pr = float(pearsonr(x, y_all).statistic)
        pooled[col] = {"spearman": round(rho, 4), "pearson": round(pr, 4)}
        print(f"  {col:18s}: Spearman={rho:+.4f}, Pearson={pr:+.4f}")

    # Also test a simple consensus combination (EvoEF2 + ThermoMPNN-D + ProteinMPNN)
    out_obj = {"pooled": pooled, "per_protein": per_protein_summary, "records": all_records}
    (OUT_DIR / "ptmul_calibration.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_DIR / 'ptmul_calibration.json'}")


if __name__ == "__main__":
    main()
