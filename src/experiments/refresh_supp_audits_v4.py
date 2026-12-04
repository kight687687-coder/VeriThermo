"""Refresh supplementary audit JSONs for v4 figures & tables:
1. PTMUL (n=188) catastrophe detection AUROC, ROC curves, per-protein correlations,
   and Tri-Paradigm Consensus Gate enrichment -> ptmul_catastrophe_audit.json
2. Out-of-loop SolubleMPNN re-audit of Upgrade 1 M5_Exact designs + updated paired stats
   against S1/S2/S3 SolubleMPNN baselines -> upgrade1_solublempnn_audit.json
"""
from __future__ import annotations

import os

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
sys.path.insert(0, str(ROOT / "src" / "experiments"))

from evoef2_wrapper import EvoEF2Oracle
from neural_priors import BiophysicalPriorEngine
from phase4_4_crossfamily_bench import holm_adjust, rank_biserial
from phase4_5_solublempnn_supp import SOLUBLE_WEIGHTS, SolubleMPNNEngine

OUT_DIR = ROOT / "results" / "upgrade1_exact_attr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_ptmul_audit() -> dict:
    raw = json.loads((ROOT / "结果" / "v4_mvp" / "ptmul_calibration.json").read_text(encoding="utf-8"))
    recs = raw["records"]
    y_exp = np.array([r["exp_ddg_stab"] for r in recs], dtype=float)
    pdbs = [r["pdb"] for r in recs]

    # Build z-normalized Tri-Paradigm Stack (ThermoMPNN-D + ProteinMPNN + EvoEF2)
    def znorm(arr: np.ndarray) -> np.ndarray:
        sd = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (sd if sd > 1e-12 else 1.0)

    cols = {
        "old_H_sum": np.array([r["old_H_sum"] for r in recs], dtype=float),
        "evoef2_stab": np.array([r["evoef2_stab"] for r in recs], dtype=float),
        "tmpnn_d_epi_stab": np.array([r["tmpnn_d_epi_stab"] for r in recs], dtype=float),
        "mpnn_llr_sum": np.array([r["mpnn_llr_sum"] for r in recs], dtype=float),
        "tmpnn_add_stab": np.array([r["tmpnn_add_stab"] for r in recs], dtype=float),
    }
    cols["tri_paradigm_stack"] = (
        znorm(cols["tmpnn_add_stab"]) + znorm(cols["mpnn_llr_sum"]) + znorm(cols["evoef2_stab"])
    ) / 3.0
    cols["tri_paradigm_epi_stack"] = (
        znorm(cols["tmpnn_d_epi_stab"]) + znorm(cols["mpnn_llr_sum"]) + znorm(cols["evoef2_stab"])
    ) / 3.0

    def subset_metrics(mask: np.ndarray) -> dict:
        ye = y_exp[mask]
        y_cat = (ye <= -2.0).astype(int)   # 1 = catastrophic destabilization
        y_stab = (ye > 0.0).astype(int)    # 1 = stabilizing
        out = {
            "n": int(mask.sum()),
            "n_catastrophe": int(y_cat.sum()),
            "n_stabilizing": int(y_stab.sum()),
            "base_catastrophe_rate": float(y_cat.mean()),
            "base_stabilizing_rate": float(y_stab.mean()),
            "scorers": {},
        }
        for name, vals in cols.items():
            v = vals[mask]
            rho, p_rho = spearmanr(v, ye)
            r_p, p_r = pearsonr(v, ye)
            # For catastrophe detection, lower predicted stability predicts catastrophe => score = -v
            auc_cat = float(roc_auc_score(y_cat, -v))
            fpr_c, tpr_c, _ = roc_curve(y_cat, -v)
            auc_stab = float(roc_auc_score(y_stab, v))
            out["scorers"][name] = {
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(p_rho),
                "pearson_r": round(float(r_p), 4),
                "pearson_p": float(p_r),
                "catastrophe_auroc": round(auc_cat, 4),
                "stabilizing_auroc": round(auc_stab, 4),
                "catastrophe_roc_fpr": [round(float(x), 4) for x in fpr_c],
                "catastrophe_roc_tpr": [round(float(x), 4) for x in tpr_c],
            }
        # Tri-Paradigm Consensus Gate: evoef2 > 0 & mpnn > 0 & tmpnn_d > 0
        gate = (
            (cols["evoef2_stab"][mask] > 0.0)
            & (cols["mpnn_llr_sum"][mask] > 0.0)
            & (cols["tmpnn_d_epi_stab"][mask] > 0.0)
        )
        gate_n = int(gate.sum())
        gate_stab = int((ye[gate] > 0.0).sum()) if gate_n else 0
        gate_cat = int((ye[gate] <= -2.0).sum()) if gate_n else 0
        out["consensus_gate"] = {
            "rule": "evoef2_stab > 0 & mpnn_llr_sum > 0 & tmpnn_d_epi_stab > 0",
            "n_selected": gate_n,
            "n_stabilizing": gate_stab,
            "stabilizing_rate": round(gate_stab / gate_n, 4) if gate_n else 0.0,
            "n_catastrophe": gate_cat,
            "catastrophe_rate": round(gate_cat / gate_n, 4) if gate_n else 0.0,
            "mean_exp_ddg_stab": round(float(np.mean(ye[gate])), 4) if gate_n else 0.0,
            "median_exp_ddg_stab": round(float(np.median(ye[gate])), 4) if gate_n else 0.0,
        }
        return out

    all_mask = np.ones(len(recs), dtype=bool)
    nocof_mask = np.array([p not in ("1BVCA", "1BVC_A") for p in pdbs], dtype=bool)

    per_prot = {}
    for p in sorted(set(pdbs)):
        pm = np.array([x == p for x in pdbs], dtype=bool)
        ye = y_exp[pm]
        entry = {"n": int(pm.sum()), "n_catastrophe": int((ye <= -2.0).sum()), "n_stabilizing": int((ye > 0.0).sum()), "scorers": {}}
        for name in ["old_H_sum", "evoef2_stab", "tmpnn_d_epi_stab", "mpnn_llr_sum", "tmpnn_add_stab", "tri_paradigm_stack"]:
            v = cols[name][pm]
            rho, p_rho = spearmanr(v, ye)
            r_p, _ = pearsonr(v, ye)
            cat_auc = float(roc_auc_score((ye <= -2.0).astype(int), -v)) if 0 < (ye <= -2.0).sum() < len(ye) else None
            entry["scorers"][name] = {
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(p_rho),
                "pearson_r": round(float(r_p), 4),
                "catastrophe_auroc": round(cat_auc, 4) if cat_auc is not None else None,
            }
        per_prot[p] = entry

    res = {
        "pooled_all_188": subset_metrics(all_mask),
        "cofactor_free_162": subset_metrics(nocof_mask),
        "per_protein": per_prot,
    }
    out_path = OUT_DIR / "ptmul_catastrophe_audit.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[PTMUL] Saved {out_path}")
    print(f"  Pooled 188 Tri-Paradigm Catastrophe AUROC: {res['pooled_all_188']['scorers']['tri_paradigm_stack']['catastrophe_auroc']:.4f}")
    print(f"  Cofactor-free 162 Tri-Paradigm Catastrophe AUROC: {res['cofactor_free_162']['scorers']['tri_paradigm_stack']['catastrophe_auroc']:.4f}")
    print(f"  Consensus Gate: {res['pooled_all_188']['consensus_gate']}")
    return res


def run_solublempnn_reaudit() -> dict:
    t0 = time.time()
    u1 = json.loads((OUT_DIR / "upgrade1_formal_results.json").read_text(encoding="utf-8"))
    sol_old = json.loads((ROOT / "results" / "solublempnn_supp" / "phase4_5_solublempnn_results.json").read_text(encoding="utf-8"))
    splits = json.loads((ROOT / "data" / "protein_splits.json").read_text(encoding="utf-8"))
    pdb_dir = ROOT / "data" / "pdbs"

    prior_engine = BiophysicalPriorEngine()
    sol_engine = SolubleMPNNEngine(prior_engine.model_single.prot_mpnn, SOLUBLE_WEIGHTS, prior_engine.device)

    test_prots = splits["test"]
    prot_meta = {p["key"]: p for p in test_prots}

    # Score all Upgrade 1 M5_Exact runs (Mode B & Mode A)
    m5_runs = [r for r in u1["runs"] if r["method"] == "M5_TEH2_Full"]
    ctx_cache = {}
    scored_runs = []
    cache_root = ROOT / "results" / "evoef2_cache"
    for pkey in sorted(prot_meta.keys()):
        pinfo = prot_meta[pkey]
        pdb_id = pinfo["pdb_id"]
        chain = pinfo["chain"]
        pdb_path = pdb_dir / f"{pdb_id}.pdb"
        oracle = EvoEF2Oracle(pdb_path, chain, cache_root / pkey)
        ctx_cache[pkey] = prior_engine.build_context(pdb_id, oracle.clean_pdb, chain)
        sol_engine.encode_pdb(pkey, oracle.clean_pdb, chain=chain)

    for r in m5_runs:
        pkey = r["pdb"]
        muts = r["best_muts"]
        wt_llr, joint_llr = sol_engine.score_mutant_wt_and_joint_llr(pkey, ctx_cache[pkey], muts)
        evo_stab = float(r["best_metrics"]["evoef2_stab"])
        tmpnn_d = float(r["tmpnn_d_epi_stab"])
        esm2 = float(r["esm2_joint_llr"])
        sol_gate = bool(evo_stab > 0.0 and tmpnn_d > 0.0 and esm2 >= -0.5 and wt_llr > 0.0)
        scored_runs.append({
            "mode": r["mode"],
            "pdb": pkey,
            "seed": r["seed"],
            "best_muts": muts,
            "best_at_8": float(r["best_at_8"]),
            "best_at_16": float(r["best_at_16"]),
            "best_at_24": float(r["best_at_24"]),
            "solmpnn_wt_llr": round(wt_llr, 4),
            "solmpnn_joint_llr": round(joint_llr, 4),
            "blind_consensus_orig": bool(r["consensus_pass"]),
            "blind_consensus_solmpnn_gate": sol_gate,
        })

    # Aggregate M5_Exact Mode B & Mode A at protein level (N=15, ddof=1)
    prots_sorted = sorted(prot_meta.keys())
    m5_summary = {}
    for mode in ["solubility_preserving", "max_stability"]:
        sub = [x for x in scored_runs if x["mode"] == mode]
        p_wt = [float(np.mean([x["solmpnn_wt_llr"] for x in sub if x["pdb"] == p])) for p in prots_sorted]
        p_jt = [float(np.mean([x["solmpnn_joint_llr"] for x in sub if x["pdb"] == p])) for p in prots_sorted]
        m5_summary[mode] = {
            "n_runs": len(sub),
            "solmpnn_wt_llr_mean": round(float(np.mean(p_wt)), 4),
            "solmpnn_wt_llr_sd": round(float(np.std(p_wt, ddof=1)), 4),
            "solmpnn_joint_llr_mean": round(float(np.mean(p_jt)), 4),
            "solmpnn_joint_llr_sd": round(float(np.std(p_jt, ddof=1)), 4),
            "consensus_orig_pct": round(100.0 * float(np.mean([x["blind_consensus_orig"] for x in sub])), 2),
            "consensus_solmpnn_gate_pct": round(100.0 * float(np.mean([x["blind_consensus_solmpnn_gate"] for x in sub])), 2),
        }

    # Paired protein-level stats (N=15): Upgrade 1 M5_Exact Mode B vs S1, S2, S3 from phase4_5
    m5_b_by_prot = defaultdict(list)
    for x in scored_runs:
        if x["mode"] == "solubility_preserving":
            m5_b_by_prot[x["pdb"]].append(x["best_at_24"])
    m5_vec = np.array([np.mean(m5_b_by_prot[p]) for p in prots_sorted], dtype=float)

    new_runs = sol_old["new_runs"]
    paired_vs_m5_exact = {}
    raw_pvals = []
    methods_s = ["S1_SolubleMPNN_TopK", "S2_SolubleMPNN_AR_B24", "S3_VeriThermo_SolublePrior"]
    for m in methods_s:
        m_by_prot = defaultdict(list)
        for r in new_runs:
            if r["method"] == m:
                m_by_prot[r["pdb"]].append(float(r["best_at_24"]))
        m_vec = np.array([np.mean(m_by_prot[p]) for p in prots_sorted], dtype=float)
        diff = m5_vec - m_vec
        wins = int(np.sum(diff > 1e-9))
        stat, pval = wilcoxon(diff, alternative="two-sided")
        rrb = float(rank_biserial(diff))
        paired_vs_m5_exact[m] = {
            "wins_15": wins,
            "mean_diff_R24": round(float(np.mean(diff)), 3),
            "r_rb": round(rrb, 3),
            "p_raw": float(pval),
        }
        raw_pvals.append(float(pval))

    holm_p = holm_adjust(raw_pvals)
    for m, ph in zip(methods_s, holm_p):
        paired_vs_m5_exact[m]["p_holm"] = float(ph)

    res = {
        "wall_sec": round(time.time() - t0, 2),
        "m5_exact_solmpnn_audit": m5_summary,
        "paired_vs_m5_exact_mode_b_N15": paired_vs_m5_exact,
        "m5_exact_summary_mode_b": u1["summary_N15"]["solubility_preserving"]["M5_TEH2_Full"],
        "s1_s2_s3_summary_mode_b": sol_old["modules2_3_mode_b_summary"],
        "other_methods_out_of_loop_audit": sol_old["module1_out_of_loop_audit"],
        "m5_exact_runs_scored": scored_runs,
    }
    out_path = OUT_DIR / "upgrade1_solublempnn_audit.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SolubleMPNN] Saved {out_path} in {res['wall_sec']}s")
    print("  M5_Exact Mode B SolMPNN:", m5_summary["solubility_preserving"])
    print("  Paired vs M5_Exact:", paired_vs_m5_exact)
    return res


if __name__ == "__main__":
    run_ptmul_audit()
    run_solublempnn_reaudit()
