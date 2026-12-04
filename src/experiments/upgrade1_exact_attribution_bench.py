"""Upgrade 1A: Exact 5.0 A Contact-Shell Physical Credit Assignment Benchmark (K=4, B=24, N=15 Unseen Families)
+ Prior-Weight +/-30% Sensitivity Ablation + Out-of-Loop ESM-2-150M Audit + N=15 Protein-Level Statistics.

Non-destructive: reads frozen baseline runs from crossfamily_bench/per_protein/*.json, replaces M5_TEH2_Full with
the upgraded exact per-residue contact-shell attribution engine, compares against legacy static heuristic attribution,
and executes +/-30% prior-weight sensitivity sweeps in Mode B.
"""
from __future__ import annotations

import os

import gc
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
sys.path.insert(0, str(ROOT / "src" / "experiments"))

import teh2_mvp as tm
from evoef2_wrapper import EvoEF2Oracle
from independent_blind_eval import ESM2Scorer
from neural_priors import BiophysicalPriorEngine, mutation_additive_tmpnn_ddg
from phase4_4_crossfamily_bench import (
    METHODS_ORDER,
    holm_adjust,
    rank_biserial,
    run_m5_teh2_full_v2,
)

SPLITS_JSON = ROOT / "data" / "protein_splits.json"
PDB_DIR = ROOT / "data" / "pdbs"
CACHE_DIR = ROOT / "results" / "evoef2_cache"
OLD_BENCH_DIR = ROOT / "results" / "crossfamily_bench"
OLD_PER_PROT_DIR = OLD_BENCH_DIR / "per_protein"
OUT_DIR = ROOT / "results" / "upgrade1_exact_attr"


def compute_tmpnn_d_stab(ctx, eng, pdb_id: str, chain: str, muts: List[str]) -> float:
    add_ddg = mutation_additive_tmpnn_ddg(ctx, muts)
    cpairs = []
    for a in range(len(muts)):
        for b in range(a + 1, len(muts)):
            ia = ctx.resnum_to_idx[int(muts[a][1:-1])]
            ib = ctx.resnum_to_idx[int(muts[b][1:-1])]
            if float(ctx.dmat[ia, ib]) < 10.0:
                cpairs.append((muts[a], muts[b]))
    epi_corr = 0.0
    if cpairs:
        dpreds = eng.predict_doubles(pdb_id, chain, cpairs)
        for (m1, m2), pij in zip(cpairs, dpreds):
            epi_corr += float(pij) - (
                mutation_additive_tmpnn_ddg(ctx, [m1]) + mutation_additive_tmpnn_ddg(ctx, [m2])
            )
    return float(-(add_ddg + epi_corr))


def summarize_n15(all_runs: List[dict], methods_order: List[str], modes: List[str]) -> Tuple[dict, dict]:
    prots = sorted({r["pdb"] for r in all_runs})
    assert len(prots) == 15
    grand_summary: Dict[str, dict] = {}
    protein_stats: Dict[str, dict] = {}

    for mode in modes:
        grand_summary[mode] = {}
        protein_stats[mode] = {}
        print(f"\n================ UPGRADE 1 N=15 SUMMARY — Mode: {mode} ================")
        for m in methods_order:
            p_r8, p_r16, p_r24, p_evo, p_tmpd, p_esm, p_llr, p_hy, p_cl, p_cons = [], [], [], [], [], [], [], [], [], []
            for p in prots:
                sub = [r for r in all_runs if r["mode"] == mode and r["method"] == m and r["pdb"] == p]
                p_r8.append(np.mean([x["best_at_8"] for x in sub]))
                p_r16.append(np.mean([x["best_at_16"] for x in sub]))
                p_r24.append(np.mean([x["best_at_24"] for x in sub]))
                p_evo.append(np.mean([x["best_metrics"]["evoef2_stab"] for x in sub]))
                p_tmpd.append(np.mean([x["tmpnn_d_epi_stab"] for x in sub]))
                p_esm.append(np.mean([x["esm2_joint_llr"] for x in sub]))
                p_llr.append(np.mean([x["best_metrics"]["mpnn_llr"] for x in sub]))
                p_hy.append(np.mean([x["best_metrics"]["hydro_surf"] for x in sub]))
                p_cl.append(np.mean([x["best_metrics"]["vdw_clash"] for x in sub]))
                p_cons.append(np.mean([x["consensus_pass"] for x in sub]))

            s = {
                "R8_mean": round(float(np.mean(p_r8)), 3),
                "R16_mean": round(float(np.mean(p_r16)), 3),
                "R24_mean": round(float(np.mean(p_r24)), 3),
                "R24_sd_across_prots": round(float(np.std(p_r24, ddof=1)), 3),
                "R24_median": round(float(np.median(p_r24)), 3),
                "EvoStab_mean": round(float(np.mean(p_evo)), 3),
                "TMPNN_D_Epi_mean": round(float(np.mean(p_tmpd)), 3),
                "ESM2_Joint_LLR_mean": round(float(np.mean(p_esm)), 4),
                "MPNN_LLR_mean": round(float(np.mean(p_llr)), 3),
                "HydroSurf_mean": round(float(np.mean(p_hy)), 3),
                "Clash_mean": round(float(np.mean(p_cl)), 3),
                "Consensus_Rate": round(float(np.mean(p_cons)), 4),
                "per_protein_R24": {p: round(float(v), 3) for p, v in zip(prots, p_r24)},
                "per_protein_R8": {p: round(float(v), 3) for p, v in zip(prots, p_r8)},
                "per_protein_Cons": {p: round(float(v), 4) for p, v in zip(prots, p_cons)},
            }
            grand_summary[mode][m] = s
            print(
                f"  {m:18s} | R@8={s['R8_mean']:+6.2f} | R@16={s['R16_mean']:+6.2f} | R@24={s['R24_mean']:+6.2f} (±{s['R24_sd_across_prots']:4.2f}) "
                f"| TMPNN-D={s['TMPNN_D_Epi_mean']:+5.2f} | ESM2={s['ESM2_Joint_LLR_mean']:+6.3f} | Hydro={s['HydroSurf_mean']:4.2f} | Cons={s['Consensus_Rate']*100:5.1f}%"
            )

        bases = [m for m in methods_order if m != "M5_TEH2_Full"]
        for metric_key, label in [("per_protein_R8", "R@8"), ("per_protein_R24", "R@24"), ("per_protein_Cons", "Consensus")]:
            t_vec = np.array([grand_summary[mode]["M5_TEH2_Full"][metric_key][p] for p in prots])
            raw_ps = []
            entries = []
            for b in bases:
                b_vec = np.array([grand_summary[mode][b][metric_key][p] for p in prots])
                diffs = t_vec - b_vec
                pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
                rb = rank_biserial(diffs)
                raw_ps.append(pv)
                entries.append((b, float(diffs.mean()), int((diffs > 0).sum()), int((diffs == 0).sum()), rb, pv))
            adj_ps = holm_adjust(raw_ps)
            protein_stats[mode][label] = {}
            print(f"\n  [Protein-Level Paired Tests N=15 | {mode} | {label}]")
            for (b, md, wins, ties, rb, pv), ap in zip(entries, adj_ps):
                protein_stats[mode][label][b] = {
                    "mean_diff": round(md, 4),
                    "wins_of_15": wins,
                    "ties": ties,
                    "rank_biserial": round(rb, 3),
                    "wilcoxon_p": round(pv, 6),
                    "holm_p": round(ap, 6),
                }
                print(
                    f"    VT_Exact - {b:18s}: diff={md:+7.3f} | wins={wins:2d}/15 (ties={ties}) "
                    f"| r_rb={rb:+.2f} | p={pv:.5f} | p_holm={ap:.5f}"
                )
    return grand_summary, protein_stats


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    test_prots = splits["test"]

    K_EDITS = 4
    BUDGET = 24
    SEEDS = [7, 19, 43]
    MODES = ["max_stability", "solubility_preserving"]

    t0_all = time.time()
    print("=== [Upgrade 1A] Running Exact 5.0 A Contact-Shell Attribution M5 across 15 Unseen Families ===")
    eng = BiophysicalPriorEngine()

    # Load old frozen results to preserve the 6 unchanged baselines verbatim
    old_formal = json.loads((OLD_BENCH_DIR / "phase4_4_formal_results.json").read_text(encoding="utf-8"))
    baseline_runs = [r for r in old_formal["runs"] if r["method"] != "M5_TEH2_Full"]
    old_m5_runs = [r for r in old_formal["runs"] if r["method"] == "M5_TEH2_Full"]
    print(f"Loaded {len(baseline_runs)} frozen baseline runs (6 baselines x 15 prots x 2 modes x 3 seeds)")

    new_m5_runs: List[dict] = []
    ctxs_seq: Dict[str, Tuple[str, Dict[int, int]]] = {}
    cached_prot_objs = {}

    # Reset weight scales to default 1.0
    tm.PRIOR_WEIGHT_SCALES.update({"nat": 1.0, "hydro": 1.0, "bio_pen": 1.0, "epi": 1.0})

    for p_idx, pinfo in enumerate(test_prots, 1):
        pdb_id, chain = pinfo["pdb_id"], pinfo["chain"]
        pkey = pinfo["key"]
        pdb_path = PDB_DIR / f"{pdb_id}.pdb"
        oracle = EvoEF2Oracle(pdb_path, chain, CACHE_DIR / pkey)
        ctx = eng.build_context(pdb_id, oracle.clean_pdb, chain)
        ctxs_seq[pkey] = (ctx.seq, ctx.resnum_to_idx)
        protected = tm.get_protected_resnums(ctx, pinfo["core_sites"], shell_A=6.0)
        catalog = tm.build_single_catalog(ctx, protected)
        cached_prot_objs[pkey] = (pinfo, oracle, ctx, catalog)

        t_p = time.time()
        for mode in MODES:
            r24s = []
            for seed in SEEDS:
                soff = zlib.crc32(f"{pkey}|{mode}|M5_TEH2_Full".encode("utf-8")) % 100000
                rng = random.Random(seed * 100003 + soff)
                hist = run_m5_teh2_full_v2(ctx, eng, oracle, catalog, K_EDITS, BUDGET, mode, rng)
                best = max(hist, key=lambda x: x["metrics"]["reward"])
                b8 = max(hist[:8], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                b16 = max(hist[:16], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                b24 = best["metrics"]["reward"]
                muts = best["muts"]
                tmpnn_d_stab = compute_tmpnn_d_stab(ctx, eng, pdb_id, chain, muts)
                r24s.append(b24)
                new_m5_runs.append({
                    "pdb": pkey,
                    "name": pinfo["name"],
                    "fold": pinfo["fold"],
                    "mode": mode,
                    "seed": seed,
                    "method": "M5_TEH2_Full",
                    "best_at_8": b8,
                    "best_at_16": b16,
                    "best_at_24": b24,
                    "best_muts": muts,
                    "best_metrics": best["metrics"],
                    "best_evo": best["evo"],
                    "best_shell_credit": best.get("shell_credit"),
                    "tmpnn_d_epi_stab": round(tmpnn_d_stab, 4),
                })
            print(f"[{p_idx:2d}/15] {pkey:7s} {mode:21s} | M5_Exact R@24={np.mean(r24s):+6.2f} ({time.time()-t_p:.1f}s)")

    # Part 1B: Prior-Weight +/-30% Sensitivity Ablation (Mode B, N=15, 3 seeds)
    print("\n=== [Upgrade 1B] Prior-Weight +/-30% Sensitivity Ablation (Mode B, K=4, B=24, N=15) ===")
    PERTURBATIONS = [
        ("Scale_0.7x_All", {"nat": 0.7, "hydro": 0.7, "bio_pen": 0.7, "epi": 0.7}),
        ("Scale_1.3x_All", {"nat": 1.3, "hydro": 1.3, "bio_pen": 1.3, "epi": 1.3}),
        ("Nat+30_Pen-30", {"nat": 1.3, "hydro": 0.7, "bio_pen": 0.7, "epi": 1.0}),
        ("Nat-30_Pen+30", {"nat": 0.7, "hydro": 1.3, "bio_pen": 1.3, "epi": 1.0}),
    ]
    sens_runs: Dict[str, List[dict]] = {}
    for pname, scales in PERTURBATIONS:
        tm.PRIOR_WEIGHT_SCALES.update(scales)
        t_s = time.time()
        runs_p = []
        for pkey, (pinfo, oracle, ctx, catalog) in cached_prot_objs.items():
            pdb_id, chain = pinfo["pdb_id"], pinfo["chain"]
            for seed in SEEDS:
                soff = zlib.crc32(f"{pkey}|solubility_preserving|M5_TEH2_Full".encode("utf-8")) % 100000
                rng = random.Random(seed * 100003 + soff)
                hist = run_m5_teh2_full_v2(ctx, eng, oracle, catalog, K_EDITS, BUDGET, "solubility_preserving", rng)
                best = max(hist, key=lambda x: x["metrics"]["reward"])
                b8 = max(hist[:8], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                b16 = max(hist[:16], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                b24 = best["metrics"]["reward"]
                muts = best["muts"]
                tmpnn_d_stab = compute_tmpnn_d_stab(ctx, eng, pdb_id, chain, muts)
                runs_p.append({
                    "pdb": pkey,
                    "mode": "solubility_preserving",
                    "seed": seed,
                    "config": pname,
                    "best_at_8": b8,
                    "best_at_16": b16,
                    "best_at_24": b24,
                    "best_muts": muts,
                    "best_metrics": best["metrics"],
                    "tmpnn_d_epi_stab": round(tmpnn_d_stab, 4),
                })
        sens_runs[pname] = runs_p
        print(f"  Completed {pname:16s} in {time.time()-t_s:.1f}s | R@24={np.mean([r['best_at_24'] for r in runs_p]):+6.2f}")

    # Restore default scales
    tm.PRIOR_WEIGHT_SCALES.update({"nat": 1.0, "hydro": 1.0, "bio_pen": 1.0, "epi": 1.0})
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # Out-of-loop ESM-2-150M audit on new_m5_runs and sensitivity runs
    print("\n=== [Upgrade 1C] Strictly Out-of-Loop ESM-2-150M Blind Audit ===")
    esm = ESM2Scorer("facebook/esm2_t30_150M_UR50D")
    for r in new_m5_runs:
        seq, r2i = ctxs_seq[r["pdb"]]
        mut_tuples = [(r2i[int(m[1:-1])], m[0], m[-1]) for m in r["best_muts"]]
        esm_j = esm.score_mutant_joint(seq, mut_tuples)
        evo_stab = r["best_metrics"]["evoef2_stab"]
        mpnn_llr = r["best_metrics"]["mpnn_llr"]
        tmpnn_d = r["tmpnn_d_epi_stab"]
        cons = (evo_stab > 0.0) and (tmpnn_d > 0.0) and (esm_j >= -0.5) and (mpnn_llr > 0.0)
        r["esm2_joint_llr"] = round(float(esm_j), 4)
        r["consensus_pass"] = bool(cons)

    sens_summary = {}
    # Include default Mode B M5 in sensitivity table
    default_modeb = [r for r in new_m5_runs if r["mode"] == "solubility_preserving"]
    all_sens_groups = [("Default_1.0x", default_modeb)] + [(k, v) for k, v in sens_runs.items()]
    prots = sorted(ctxs_seq.keys())
    print("\n================ PRIOR-WEIGHT +/-30% SENSITIVITY ABLATION (Mode B, N=15) ================")
    for cname, rlist in all_sens_groups:
        if cname != "Default_1.0x":
            for r in rlist:
                seq, r2i = ctxs_seq[r["pdb"]]
                mut_tuples = [(r2i[int(m[1:-1])], m[0], m[-1]) for m in r["best_muts"]]
                esm_j = esm.score_mutant_joint(seq, mut_tuples)
                cons = (
                    (r["best_metrics"]["evoef2_stab"] > 0.0)
                    and (r["tmpnn_d_epi_stab"] > 0.0)
                    and (esm_j >= -0.5)
                    and (r["best_metrics"]["mpnn_llr"] > 0.0)
                )
                r["esm2_joint_llr"] = round(float(esm_j), 4)
                r["consensus_pass"] = bool(cons)
        p_r8 = [np.mean([x["best_at_8"] for x in rlist if x["pdb"] == p]) for p in prots]
        p_r16 = [np.mean([x["best_at_16"] for x in rlist if x["pdb"] == p]) for p in prots]
        p_r24 = [np.mean([x["best_at_24"] for x in rlist if x["pdb"] == p]) for p in prots]
        p_hy = [np.mean([x["best_metrics"]["hydro_surf"] for x in rlist if x["pdb"] == p]) for p in prots]
        p_esm = [np.mean([x["esm2_joint_llr"] for x in rlist if x["pdb"] == p]) for p in prots]
        p_cons = [np.mean([x["consensus_pass"] for x in rlist if x["pdb"] == p]) for p in prots]
        sens_summary[cname] = {
            "R8_mean": round(float(np.mean(p_r8)), 3),
            "R16_mean": round(float(np.mean(p_r16)), 3),
            "R24_mean": round(float(np.mean(p_r24)), 3),
            "R24_sd": round(float(np.std(p_r24, ddof=1)), 3),
            "HydroSurf_mean": round(float(np.mean(p_hy)), 3),
            "ESM2_LLR_mean": round(float(np.mean(p_esm)), 4),
            "Consensus_Rate": round(float(np.mean(p_cons)), 4),
        }
        s = sens_summary[cname]
        print(
            f"  {cname:16s} | R@8={s['R8_mean']:+6.2f} | R@16={s['R16_mean']:+6.2f} | R@24={s['R24_mean']:+6.2f} (±{s['R24_sd']:4.2f}) "
            f"| Hydro={s['HydroSurf_mean']:4.2f} | ESM2={s['ESM2_LLR_mean']:+6.3f} | Cons={s['Consensus_Rate']*100:5.1f}%"
        )

    all_runs = baseline_runs + new_m5_runs
    grand_summary, protein_stats = summarize_n15(all_runs, METHODS_ORDER, MODES)

    # Also compute direct comparison: New Exact Attribution M5 vs Legacy Static Heuristic M5
    print("\n================ DIRECT COMPARISON: EXACT SHELL ATTR vs LEGACY STATIC EQ.8 ================")
    for mode in MODES:
        new_m = [np.mean([x["best_at_24"] for x in new_m5_runs if x["mode"] == mode and x["pdb"] == p]) for p in prots]
        old_m = [np.mean([x["best_at_24"] for x in old_m5_runs if x["mode"] == mode and x["pdb"] == p]) for p in prots]
        new_c = np.mean([x["consensus_pass"] for x in new_m5_runs if x["mode"] == mode])
        old_c = np.mean([x["consensus_pass"] for x in old_m5_runs if x["mode"] == mode])
        new_esm = np.mean([x["esm2_joint_llr"] for x in new_m5_runs if x["mode"] == mode])
        old_esm = np.mean([x["esm2_joint_llr"] for x in old_m5_runs if x["mode"] == mode])
        diffs = np.array(new_m) - np.array(old_m)
        pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
        print(
            f"  {mode:21s} | Old R@24={np.mean(old_m):+6.2f} -> New R@24={np.mean(new_m):+6.2f} (diff={diffs.mean():+.3f}, wins={(diffs>0).sum()}/15, p={pv:.4f}) "
            f"| Cons: {old_c*100:.1f}% -> {new_c*100:.1f}% | ESM2: {old_esm:+.3f} -> {new_esm:+.3f}"
        )

    out_obj = {
        "n_unseen_proteins": 15,
        "proteins": prots,
        "total_wall_sec": round(time.time() - t0_all, 1),
        "summary_N15": grand_summary,
        "protein_level_stats_N15": protein_stats,
        "sensitivity_ablation_ModeB_N15": sens_summary,
        "runs": all_runs,
    }
    out_file = OUT_DIR / "upgrade1_formal_results.json"
    out_file.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved Upgrade 1A+1B results to {out_file} in {time.time()-t0_all:.1f}s")


if __name__ == "__main__":
    main()
