"""Task A: Real Wet-Lab Multi-Point Hidden-Label Screening Benchmark on 7 PTMUL Proteins (N=285 real multi-mutants).

During screening/selection, NO method sees experimental ddG.
All budget-matched methods get strictly equal B=8 EvoEF2 physical evaluations per protein (x 5 seeds).
Final submission is judged strictly by HIDDEN real wet-lab experimental ddG (kcal/mol, positive = stabilizing).
"""
from __future__ import annotations

import os

import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from evoef2_wrapper import EvoEF2Oracle
from neural_priors import (
    AA20,
    KD,
    POLAR_AA,
    BiophysicalPriorEngine,
    ProteinContext,
    mutation_additive_tmpnn_ddg,
    mutation_min_ca_dist,
    mutation_mpnn_naturalness,
)

PTMUL_CSV = ROOT / "数据" / "v4_multi" / "protddg-bench" / "PTMUL" / "ptmul-5fold.csv"
PDB_DIR = ROOT / "数据" / "v4_multi" / "pdbs"
CACHE_DIR = ROOT / "results" / "ptmul_calibration" / "evoef2_cache"
OUT_JSON = ROOT / "results" / "ptmul_calibration" / "ptmul_hidden_label_benchmark.json"

TARGET_PROTEINS = [
    ("2LZM", "A"),
    ("1PGA", "A"),
    ("1VQB", "A"),
    ("1CSP", "A"),
    ("1BNI", "A"),
    ("1SHG", "A"),
    ("1BVC", "A"),
]


def old_H_sum(ctx: ProteinContext, muts: List[str]) -> float:
    return sum((1.0 - 2.0 * float(ctx.rasa[ctx.resnum_to_idx[int(m[1:-1])]])) * (KD[m[-1]] - KD[m[0]]) for m in muts)


def buried_anchor_breaks(ctx: ProteinContext, muts: List[str]) -> int:
    cnt = 0
    for m in muts:
        idx = ctx.resnum_to_idx[int(m[1:-1])]
        if ctx.buried_hbond_anchor[idx] and m[-1] not in POLAR_AA:
            cnt += 1
    return cnt


def main():
    rows = list(csv.DictReader(PTMUL_CSV.open("r", encoding="utf-8")))
    eng = BiophysicalPriorEngine()

    BUDGET = 8
    SEEDS = [7, 19, 43, 101, 202]
    methods = [
        "M0_Random_EvoEF2",
        "M1_Old_v34_H",
        "M2_TMPNN_Add_Only",
        "M3_MPNN_LLR_Only",
        "M4_TEH2_Prior_Only",
        "M5_TEH2_Biophysical_Screen",
    ]

    per_protein_results = {}
    method_prot_top1 = defaultdict(list)
    method_prot_top3 = defaultdict(list)
    method_prot_hit1 = defaultdict(list)  # exp ddG >= +1.0 kcal/mol
    method_prot_pos = defaultdict(list)   # exp ddG > 0.0
    oracle_top1_list = []
    oracle_top3_list = []

    for pdb_id, chain in TARGET_PROTEINS:
        pdb_key = f"{pdb_id}{chain}"
        pdb_path = PDB_DIR / f"{pdb_id}.pdb"
        ctx = eng.build_context(pdb_id, pdb_path, chain)

        # Keep only residue-matched multi-point mutants (deduplicate identical mutation strings by mean exp ddG)
        grouped = defaultdict(list)
        for r in rows:
            if r["PDB"] != pdb_key:
                continue
            muts = [m.strip() for m in r["MUTS"].split(";") if m.strip()]
            if all(int(m[1:-1]) in ctx.resnum_to_idx and ctx.seq[ctx.resnum_to_idx[int(m[1:-1])]] == m[0] for m in muts):
                key = tuple(sorted(muts, key=lambda x: (int(x[1:-1]), x)))
                grouped[key].append(float(r["DDG"]))

        items = [{"muts": list(k), "exp_ddg": float(np.mean(v))} for k, v in sorted(grouped.items())]
        oracle = EvoEF2Oracle(pdb_path, chain, CACHE_DIR / pdb_key)

        # Precompute shared WT priors + close-pair ThermoMPNN-D epistasis (NONE uses exp_ddg!)
        close_pairs = []
        close_map = []
        for idx_i, it in enumerate(items):
            muts = it["muts"]
            for a in range(len(muts)):
                for b in range(a + 1, len(muts)):
                    ia, ib = ctx.resnum_to_idx[int(muts[a][1:-1])], ctx.resnum_to_idx[int(muts[b][1:-1])]
                    if float(ctx.dmat[ia, ib]) < 8.5:
                        close_pairs.append((muts[a], muts[b]))
                        close_map.append((idx_i, muts[a], muts[b]))
        epi_shift = defaultdict(float)
        if close_pairs:
            dpreds = eng.predict_doubles(pdb_id, chain, close_pairs)
            for (idx_i, m1, m2), pij in zip(close_map, dpreds):
                s1 = mutation_additive_tmpnn_ddg(ctx, [m1])
                s2 = mutation_additive_tmpnn_ddg(ctx, [m2])
                epi_shift[idx_i] += float(pij) - (s1 + s2)

        # Compute blind scores per item
        for idx_i, it in enumerate(items):
            muts = it["muts"]
            add_stab = -mutation_additive_tmpnn_ddg(ctx, muts)
            epi_stab = -(mutation_additive_tmpnn_ddg(ctx, muts) + epi_shift.get(idx_i, 0.0))
            mpnn_llr = mutation_mpnn_naturalness(ctx, muts)
            old_h = old_H_sum(ctx, muts)
            n_brk = buried_anchor_breaks(ctx, muts)
            min_d = mutation_min_ca_dist(ctx, muts)
            # TEH 2.0 biophysical prior score (zero peeking at experimental labels!)
            teh2_prior = epi_stab + 0.50 * mpnn_llr * len(muts) - 0.8 * n_brk - (0.4 if min_d < 6.0 else 0.0)
            it.update({
                "tmpnn_add_stab": add_stab,
                "tmpnn_epi_stab": epi_stab,
                "mpnn_llr": mpnn_llr,
                "old_h": old_h,
                "teh2_prior": teh2_prior,
            })

        # Evaluate EvoEF2 for items on demand (cached cleanly)
        def eval_subset_evo(indices: List[int]) -> Dict[int, dict]:
            muts_list = [items[i]["muts"] for i in indices]
            res_list = oracle.evaluate_many(muts_list, max_workers=4, use_cache=True)
            out = {}
            for i, er in zip(indices, res_list):
                out[i] = {
                    "evo_stab": -float(er.ddg) if er.ok else -999.0,
                    "clash": float(er.vdw_clash_ddg) if er.ok else 999.0,
                    "hbond": float(er.hbond_ddg) if er.ok else 999.0,
                    "ok": er.ok,
                }
            return out

        # Oracle upper bound (for reference only)
        exp_sorted = sorted([it["exp_ddg"] for it in items], reverse=True)
        o_top1 = exp_sorted[0]
        o_top3 = float(np.mean(exp_sorted[:3]))
        oracle_top1_list.append(o_top1)
        oracle_top3_list.append(o_top3)

        n_lib = len(items)
        prot_res = {"n_mutants": n_lib, "oracle_top1": round(o_top1, 3), "oracle_top3": round(o_top3, 3), "methods": {}}

        for mname in methods:
            t1s, t3s, h1s, pos_s = [], [], [], []
            for seed in SEEDS:
                rng = random.Random(seed * 997 + len(pdb_key) * 13)
                idxs = list(range(n_lib))
                if mname == "M0_Random_EvoEF2":
                    chosen = rng.sample(idxs, min(BUDGET, n_lib))
                    evos = eval_subset_evo(chosen)
                    ranked = sorted(chosen, key=lambda i: -evos[i]["evo_stab"])
                elif mname == "M1_Old_v34_H":
                    chosen = sorted(idxs, key=lambda i: -items[i]["old_h"])[:BUDGET]
                    evos = eval_subset_evo(chosen)
                    ranked = sorted(chosen, key=lambda i: -evos[i]["evo_stab"])
                elif mname == "M2_TMPNN_Add_Only":
                    # Pure additive ThermoMPNN ranking (no EvoEF2 / no TEH2)
                    ranked = sorted(idxs, key=lambda i: -items[i]["tmpnn_add_stab"])[:BUDGET]
                elif mname == "M3_MPNN_LLR_Only":
                    ranked = sorted(idxs, key=lambda i: -(items[i]["mpnn_llr"] * len(items[i]["muts"])))[:BUDGET]
                elif mname == "M4_TEH2_Prior_Only":
                    ranked = sorted(idxs, key=lambda i: -items[i]["teh2_prior"])[:BUDGET]
                elif mname == "M5_TEH2_Biophysical_Screen":
                    # Stage 1: TEH 2.0 biophysical prior selects top-B=8 candidates (epistasis + naturalness + buried anchor guard)
                    chosen = sorted(idxs, key=lambda i: -items[i]["teh2_prior"])[:BUDGET]
                    # Stage 2: EvoEF2 3D physical verification & clash-penalized consensus reranking (strictly B=8!)
                    evos = eval_subset_evo(chosen)
                    # Standardize within the 8 queried candidates (no external labels!)
                    p_vals = np.array([items[i]["teh2_prior"] for i in chosen])
                    e_vals = np.array([evos[i]["evo_stab"] - 0.5 * max(0.0, evos[i]["clash"] - 2.0) for i in chosen])
                    p_z = (p_vals - p_vals.mean()) / (p_vals.std() + 1e-6)
                    e_z = (e_vals - e_vals.mean()) / (e_vals.std() + 1e-6)
                    comb = {i: 0.65 * float(pz) + 0.35 * float(ez) for i, pz, ez in zip(chosen, p_z, e_z)}
                    ranked = sorted(chosen, key=lambda i: -comb[i])
                else:
                    raise ValueError(mname)

                # Blindly open HIDDEN real experimental ddG ONLY for scoring!
                top1_exp = items[ranked[0]]["exp_ddg"]
                top3_exp = float(np.mean([items[i]["exp_ddg"] for i in ranked[:3]]))
                t1s.append(top1_exp)
                t3s.append(top3_exp)
                h1s.append(1.0 if top1_exp >= 1.0 else 0.0)
                pos_s.append(1.0 if top1_exp > 0.0 else 0.0)

            prot_res["methods"][mname] = {
                "exp_top1_ddg": round(float(np.mean(t1s)), 3),
                "exp_top3_ddg": round(float(np.mean(t3s)), 3),
                "hit_ge_1kcal": round(float(np.mean(h1s)), 3),
                "hit_pos": round(float(np.mean(pos_s)), 3),
            }
            method_prot_top1[mname].append(float(np.mean(t1s)))
            method_prot_top3[mname].append(float(np.mean(t3s)))
            method_prot_hit1[mname].append(float(np.mean(h1s)))
            method_prot_pos[mname].append(float(np.mean(pos_s)))

        per_protein_results[pdb_key] = prot_res
        print(
            f"{pdb_key} (n={n_lib:2d}, Oracle={o_top1:+.2f}) | "
            + " | ".join(f"{m.split('_')[0]}:{prot_res['methods'][m]['exp_top1_ddg']:+.2f}" for m in methods)
        )

    print("\n================ HIDDEN-LABEL REAL WET-LAB PTMUL SUMMARY (N=7 Independent Proteins, B=8) ================")
    print(f"  Oracle Upper Bound          | Top-1 Exp ddG = {np.mean(oracle_top1_list):+.3f} | Top-3 Exp ddG = {np.mean(oracle_top3_list):+.3f}")
    summary = {}
    for m in methods:
        s = {
            "mean_exp_top1_ddg": round(float(np.mean(method_prot_top1[m])), 3),
            "mean_exp_top3_ddg": round(float(np.mean(method_prot_top3[m])), 3),
            "hit_rate_ge_1kcal": round(float(np.mean(method_prot_hit1[m])), 4),
            "hit_rate_pos": round(float(np.mean(method_prot_pos[m])), 4),
        }
        summary[m] = s
        print(
            f"  {m:27s} | Top-1 Exp ddG = {s['mean_exp_top1_ddg']:+.3f} "
            f"| Top-3 Exp ddG = {s['mean_exp_top3_ddg']:+.3f} "
            f"| Stabilizing(>0) = {s['hit_rate_pos']*100:5.1f}% "
            f"| Strong(>=+1) = {s['hit_rate_ge_1kcal']*100:5.1f}%"
        )

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "oracle_mean_top1": round(float(np.mean(oracle_top1_list)), 3), "per_protein": per_protein_results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved hidden-label PTMUL benchmark to {OUT_JSON}")


if __name__ == "__main__":
    main()
