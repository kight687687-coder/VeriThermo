"""Generate Supplementary Table S2 (CSV & Markdown) from Phase 4.4 and Phase 4.5 JSONs."""
from __future__ import annotations

import os

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
P44_JSON = ROOT / "results" / "crossfamily_benchmark" / "phase4_4_formal_results.json"
OUT_DIR = ROOT / "results" / "solublempnn_controls"
P45_JSON = OUT_DIR / "phase4_5_solublempnn_results.json"


def rank_biserial(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    return float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / (ranks[nz > 0].sum() + ranks[nz < 0].sum()))


def main():
    p44 = json.loads(P44_JSON.read_text(encoding="utf-8"))
    p45 = json.loads(P45_JSON.read_text(encoding="utf-8"))
    prots = p45["proteins"]

    print("=== S3 (VeriThermo + SolubleMPNN Prior) vs Standalone SolubleMPNN Baselines (N=15, Mode B) ===")
    for base in ["S1_SolubleMPNN_TopK", "S2_SolubleMPNN_AR_B24"]:
        v3 = np.array([p45["modules2_3_mode_b_summary"]["S3_VeriThermo_SolublePrior"]["per_protein_R24"][p] for p in prots])
        vb = np.array([p45["modules2_3_mode_b_summary"][base]["per_protein_R24"][p] for p in prots])
        d = v3 - vb
        print(
            f"  S3 - {base:22s} R@24: diff={d.mean():+.3f}, wins={(d > 0).sum():2d}/15, "
            f"r_rb={rank_biserial(d):+.2f}, p={wilcoxon(d).pvalue:.5f}"
        )

    sol_map = {
        (x["pdb"], x["mode"], x["seed"], x["method"]): x["soluble_mpnn_wt_llr"]
        for x in p45["audited_frozen_630"]
    }
    print("\n=== Frozen Table 3 Methods under Out-of-Loop SolubleMPNN Gate (Mode B, 45 runs each) ===")
    frozen_methods = [
        "M0_Random", "M1_TopK_Stacking", "M4_BO_UCB",
        "M2_Greedy_Local", "M3_Evo_GA", "A1_TEH2_NoRepair", "M5_TEH2_Full",
    ]
    sol_gate_rates = {}
    for m in frozen_methods:
        sub = [r for r in p44["runs"] if r["mode"] == "solubility_preserving" and r["method"] == m]
        c_sol = [
            (r["best_metrics"]["evoef2_stab"] > 0.0)
            and (r["tmpnn_d_epi_stab"] > 0.0)
            and (r["esm2_joint_llr"] >= -0.5)
            and (sol_map[(r["pdb"], r["mode"], r["seed"], r["method"])] > 0.0)
            for r in sub
        ]
        sol_gate_rates[m] = float(np.mean(c_sol)) * 100.0
        print(f"  {m:18s}: SolGate Consensus = {sol_gate_rates[m]:5.1f}% ({sum(c_sol)}/{len(c_sol)})")

    print("\n=== Module 1 Mode B Paired Stats (VeriThermo Full vs Baselines on Out-of-Loop SolMPNN Joint LLR) ===")
    for b, st in p45["module1_out_of_loop_audit"]["stats_vs_M5_joint"]["solubility_preserving"].items():
        print(
            f"  M5 - {b:18s}: diff={st['mean_diff']:+.4f}, wins={st['wins_of_15']:2d}/15, "
            f"r_rb={st['rank_biserial']:+.3f}, p={st['wilcoxon_p']:.5f}"
        )

    # Build Supplementary Table S2 Part A
    rows = []
    ref_m5 = p44["summary_N15"]["solubility_preserving"]["M5_TEH2_Full"]
    ref_m5_sol = p45["module1_out_of_loop_audit"]["summary"]["solubility_preserving"]["M5_TEH2_Full"]
    order = [
        ("S1_SolubleMPNN_TopK", "SolubleMPNN (Top-K Stacking, B=24)"),
        ("S2_SolubleMPNN_AR_B24", "SolubleMPNN (Autoregressive T=0.2, B=24)"),
        ("S3_VeriThermo_SolublePrior", "VeriThermo (SolubleMPNN Prior)"),
        ("M5_TEH2_Full", "VeriThermo (Full, Vanilla Prior — Ref.)"),
    ]
    for key, disp in order:
        if key == "M5_TEH2_Full":
            rows.append({
                "Method": disp,
                "R@8": f"{ref_m5['R8_mean']:+.2f}",
                "R@16": f"{ref_m5['R16_mean']:+.2f}",
                "R@24 (SD)": f"{ref_m5['R24_mean']:+.2f} (±{ref_m5['R24_sd_across_prots']:.2f})",
                "EvoEF2 Stab": f"{ref_m5['EvoStab_mean']:+.2f}",
                "TMPNN-D": f"{ref_m5['TMPNN_D_Epi_mean']:+.2f}",
                "ESM-2 LLR": f"{ref_m5['ESM2_Joint_LLR_mean']:+.3f}",
                "SolMPNN Joint LLR": f"{ref_m5_sol['SolMPNN_Joint_LLR_mean']:+.2f}",
                "Hydro": f"{ref_m5['HydroSurf_mean']:.2f}",
                "Consensus (%)": f"{ref_m5['Consensus_Rate'] * 100:.1f}",
                "Wins/15 (Ref-Method)": "Ref.",
                "r_rb (R@24)": "Ref.",
                "p (R@24)": "Ref.",
                "p_holm (R@24)": "Ref.",
            })
        else:
            s = p45["modules2_3_mode_b_summary"][key]
            st = p45["paired_stats_vs_M5_N15"]["R@24"][key]
            rows.append({
                "Method": disp,
                "R@8": f"{s['R8_mean']:+.2f}",
                "R@16": f"{s['R16_mean']:+.2f}",
                "R@24 (SD)": f"{s['R24_mean']:+.2f} (±{s['R24_sd_across_prots']:.2f})",
                "EvoEF2 Stab": f"{s['EvoStab_mean']:+.2f}",
                "TMPNN-D": f"{s['TMPNN_D_Epi_mean']:+.2f}",
                "ESM-2 LLR": f"{s['ESM2_Joint_LLR_mean']:+.3f}",
                "SolMPNN Joint LLR": f"{s['SolMPNN_Joint_LLR_mean']:+.2f}",
                "Hydro": f"{s['HydroSurf_mean']:.2f}",
                "Consensus (%)": f"{s['Consensus_Rate'] * 100:.1f}",
                "Wins/15 (Ref-Method)": f"{st['wins_of_15']}/15",
                "r_rb (R@24)": f"{st['rank_biserial']:+.2f}",
                "p (R@24)": f"{st['wilcoxon_p']:.4f}",
                "p_holm (R@24)": f"{st['holm_p_3way']:.4f}",
            })

    cols = list(rows[0].keys())
    with open(OUT_DIR / "Supplementary_Table_S2_SolubleMPNN.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    name_map = {
        "M0_Random": "Random",
        "M1_TopK_Stacking": "Top-K Stacking",
        "M4_BO_UCB": "BO-UCB",
        "M2_Greedy_Local": "Greedy Local",
        "M3_Evo_GA": "Evo-GA",
        "A1_TEH2_NoRepair": "VeriThermo (w/o Repair)",
        "M5_TEH2_Full": "VeriThermo (Full)",
    }

    md_lines = [
        "# Supplementary Table S2. Cross-Family SolubleMPNN Comparison, Prior-Agnostic Modularity, and Out-of-Loop Solubility Audit (Mode B, N = 15 Unseen Families, K = 4, B = 24)",
        "",
        "## Part A. External SolubleMPNN Baselines and Prior-Replacement Ablation (Mode B: solubility_preserving)",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r[c] for c in cols) + " |")

    md_lines += [
        "",
        "## Part B. Out-of-Loop Independent SolubleMPNN Audit Across Frozen Table 3 Designs (Mode B, N = 15)",
        "",
        "| Method (Frozen Table 3) | SolMPNN WT LLR (SD) | SolMPNN Joint LLR (SD) | Consensus under SolMPNN Gate (%) |",
        "| --- | --- | --- | --- |",
    ]
    for m in frozen_methods:
        au = p45["module1_out_of_loop_audit"]["summary"]["solubility_preserving"][m]
        md_lines.append(
            f"| {name_map[m]} | {au['SolMPNN_WT_LLR_mean']:+.3f} (±{au['SolMPNN_WT_LLR_sd']:.2f}) "
            f"| {au['SolMPNN_Joint_LLR_mean']:+.3f} (±{au['SolMPNN_Joint_LLR_sd']:.2f}) "
            f"| {sol_gate_rates[m]:.1f} |"
        )

    out_md = OUT_DIR / "Supplementary_Table_S2_SolubleMPNN.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_md} and CSV successfully!")


if __name__ == "__main__":
    main()
