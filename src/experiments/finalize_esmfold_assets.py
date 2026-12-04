"""Finalize complete 75/75 ESMFold v1 structure fidelity analysis, Table 5 (.csv/.md/.tex), and Fig 5 (.pdf/.png)."""
from __future__ import annotations

import os

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import PDBParser, Superimposer
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
ESMFOLD_DIR = ROOT / "results" / "esmfold_validation"
PRED_PDB_DIR = ESMFOLD_DIR / "predicted_pdbs"
CACHE_DIR = ROOT / "结果" / "v4_formal" / "evoef2_cache"
FIG_DIR = ROOT / "论文材料" / "figures"
TAB_DIR = ROOT / "论文材料" / "tables"

GROUPS = [
    "WT",
    "M5_TEH2_Full_ModeB",
    "M5_TEH2_Full_ModeA",
    "M1_TopK_Stacking_ModeB",
    "M3_Evo_GA_ModeB",
]

GROUP_LABELS = {
    "WT": "Wild-Type (WT)",
    "M5_TEH2_Full_ModeB": "TEH 2.0 Full (Mode B)",
    "M5_TEH2_Full_ModeA": "TEH 2.0 Full (Mode A)",
    "M1_TopK_Stacking_ModeB": "Top-K Stacking (Mode B)",
    "M3_Evo_GA_ModeB": "Evo-GA (Mode B)",
}

GROUP_COLORS = {
    "WT": "#666666",
    "M5_TEH2_Full_ModeB": "#005AB5",
    "M5_TEH2_Full_ModeA": "#009E73",
    "M1_TopK_Stacking_ModeB": "#D55E00",
    "M3_Evo_GA_ModeB": "#E69F00",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def ca_atoms(pdb_path: Path):
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("s", str(pdb_path))
    model = next(struct.get_models())
    for chain in model:
        return [r["CA"] for r in chain if r.id[0] == " " and "CA" in r]
    return []


def ca_rmsd(p1: Path, p2: Path) -> float:
    c1, c2 = ca_atoms(p1), ca_atoms(p2)
    n = min(len(c1), len(c2))
    sup = Superimposer()
    sup.set_atoms(c1[:n], c2[:n])
    return float(sup.rms)


def rank_biserial(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def main():
    rows_raw = list(csv.DictReader((ESMFOLD_DIR / "esmfold_summary.csv").open("r", encoding="utf-8")))
    assert len(rows_raw) == 75, f"Expected 75 rows, got {len(rows_raw)}"

    wt_plddt = {r["pdb"]: float(r["plddt"]) for r in rows_raw if r["group"] == "WT"}
    enriched = []
    for r in rows_raw:
        sid = r["seq_id"]
        pkey = r["pdb"]
        pid, ch = pkey.split("_")
        pred_p = PRED_PDB_DIR / f"{sid}.pdb"
        assert pred_p.exists() and pred_p.stat().st_size > 1000, f"Missing PDB: {pred_p}"
        crystal_p = CACHE_DIR / pkey / f"{pid}_{ch}_clean.pdb"
        rmsd_crys = ca_rmsd(crystal_p, pred_p) if crystal_p.exists() else float("nan")
        pl = float(r["plddt"])
        rmsd_w = float(r["ca_rmsd_vs_esmwt"])
        enriched.append({
            "seq_id": sid,
            "pdb": pkey,
            "group": r["group"],
            "mode": r["mode"],
            "mutations": r["mutations"],
            "plddt": round(pl, 3),
            "delta_plddt_vs_wt": round(pl - wt_plddt[pkey], 3),
            "ca_rmsd_vs_esmwt": round(rmsd_w, 4),
            "ca_rmsd_vs_crystal": round(rmsd_crys, 4),
        })

    # Per-group summary
    summary = {}
    print("=== COMPLETE 75/75 ESMFold v1 STRUCTURE FIDELITY (N=15 UNSEEN PROTEIN FAMILIES) ===")
    for g in GROUPS:
        sub = [x for x in enriched if x["group"] == g]
        pl = np.array([x["plddt"] for x in sub])
        dpl = np.array([x["delta_plddt_vs_wt"] for x in sub])
        rw = np.array([x["ca_rmsd_vs_esmwt"] for x in sub])
        rc = np.array([x["ca_rmsd_vs_crystal"] for x in sub])
        s = {
            "n": len(sub),
            "plddt_mean": round(float(pl.mean()), 2),
            "plddt_sd": round(float(pl.std(ddof=1)), 2),
            "delta_plddt_mean": round(float(dpl.mean()), 2),
            "rmsd_esmwt_mean": round(float(rw.mean()), 3),
            "rmsd_esmwt_sd": round(float(rw.std(ddof=1)), 3),
            "rmsd_esmwt_median": round(float(np.median(rw)), 3),
            "rmsd_esmwt_max": round(float(rw.max()), 3),
            "rmsd_crystal_mean": round(float(rc.mean()), 3),
            "rmsd_crystal_sd": round(float(rc.std(ddof=1)), 3),
            "pass_lt_1_5A": int(np.sum(rw < 1.5)),
            "pass_lt_2_0A": int(np.sum(rw < 2.0)),
        }
        summary[g] = s
        print(
            f"  {g:24s} | pLDDT={s['plddt_mean']:5.2f} (±{s['plddt_sd']:4.2f}, Δ={s['delta_plddt_mean']:+.2f}) "
            f"| RMSD_WT={s['rmsd_esmwt_mean']:.3f} (±{s['rmsd_esmwt_sd']:.3f}, med={s['rmsd_esmwt_median']:.3f}, max={s['rmsd_esmwt_max']:.3f}) Å "
            f"| RMSD_Crys={s['rmsd_crystal_mean']:.3f} Å | <1.5Å={s['pass_lt_1_5A']}/15"
        )

    # Identify worst outliers per group for transparent discussion
    print("\n--- Notable Outliers (Cα-RMSD vs ESMFold-WT > 1.0 Å) ---")
    for x in sorted(enriched, key=lambda z: -z["ca_rmsd_vs_esmwt"]):
        if x["ca_rmsd_vs_esmwt"] > 1.0:
            print(f"  {x['group']:24s} | {x['pdb']} | RMSD={x['ca_rmsd_vs_esmwt']:.3f} Å | pLDDT={x['plddt']:.2f} | muts={x['mutations']}")

    # Paired N=15 stats comparing M5_TEH2_Full_ModeB RMSD (lower is better -> baseline - M5 > 0 means M5 better)
    prots = sorted(wt_plddt.keys())
    m5b_rmsd = np.array([next(x["ca_rmsd_vs_esmwt"] for x in enriched if x["group"] == "M5_TEH2_Full_ModeB" and x["pdb"] == p) for p in prots])
    paired_stats = {}
    print("\n--- Paired N=15 Cα-RMSD Tests (baseline - TEH2_ModeB > 0 favors TEH2_ModeB) ---")
    for base in ["M1_TopK_Stacking_ModeB", "M3_Evo_GA_ModeB", "M5_TEH2_Full_ModeA"]:
        b_rmsd = np.array([next(x["ca_rmsd_vs_esmwt"] for x in enriched if x["group"] == base and x["pdb"] == p) for p in prots])
        diffs = b_rmsd - m5b_rmsd
        pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
        rb = rank_biserial(diffs)
        paired_stats[base] = {
            "mean_rmsd_reduction_A": round(float(diffs.mean()), 3),
            "teh2_lower_rmsd_wins": f"{int((diffs > 0).sum())}/15",
            "rank_biserial": round(rb, 3),
            "wilcoxon_p": round(pv, 5),
        }
        print(f"  {base:24s} - TEH2_ModeB: mean_diff={diffs.mean():+.3f} Å | TEH2 wins={int((diffs>0).sum())}/15 | r_rb={rb:+.2f} | p={pv:.4f}")

    # Save finalized JSON + CSV + MD in 论文材料/esmfold/
    out_obj = {
        "source": "ESMFold v1 (facebook/esmfold_v1 on Google Colab T4 GPU, 75/75 complete)",
        "total_sequences": 75,
        "n_unseen_proteins": 15,
        "group_summary": summary,
        "paired_rmsd_stats_N15": paired_stats,
        "rows": enriched,
    }
    (ESMFOLD_DIR / "esmfold_structure_validation.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    with (ESMFOLD_DIR / "esmfold_structure_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(enriched[0].keys()))
        w.writeheader()
        w.writerows(enriched)

    # Save Table 5 in 论文材料/tables/ (.csv / .md / .tex)
    headers = [
        "Group (N=15)", "pLDDT (Mean ± SD)", "ΔpLDDT",
        "Cα-RMSD vs ESM-WT (Å)", "Median / Max RMSD (Å)",
        "Cα-RMSD vs Crystal (Å)", "Backbone <1.5 Å",
    ]
    t_rows = []
    for g in GROUPS:
        s = summary[g]
        t_rows.append([
            GROUP_LABELS[g],
            f"{s['plddt_mean']:.2f} (±{s['plddt_sd']:.2f})",
            f"{s['delta_plddt_mean']:+.2f}",
            f"{s['rmsd_esmwt_mean']:.3f} (±{s['rmsd_esmwt_sd']:.3f})",
            f"{s['rmsd_esmwt_median']:.3f} / {s['rmsd_esmwt_max']:.3f}",
            f"{s['rmsd_crystal_mean']:.3f} (±{s['rmsd_crystal_sd']:.3f})",
            f"{s['pass_lt_1_5A']}/15 ({s['pass_lt_1_5A']/15*100:.1f}%)",
        ])

    stem = "Table5_ESMFold_Structure_Fidelity"
    with (TAB_DIR / f"{stem}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(t_rows)
    md_lines = [
        "# ESMFold v1 De Novo Structure Fidelity Validation Across 15 Unseen Protein Families (75/75 Sequences)\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ] + ["| " + " | ".join(r) + " |" for r in t_rows]
    md_txt = "\n".join(md_lines) + "\n"
    (TAB_DIR / f"{stem}.md").write_text(md_txt, encoding="utf-8")
    (ESMFOLD_DIR / "esmfold_structure_validation.md").write_text(md_txt, encoding="utf-8")

    def esc(s: str) -> str:
        return s.replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$").replace("Δ", "$\\Delta$").replace("α", "$\\alpha$").replace("Å", "\\AA{}")

    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{ESMFold v1 de novo structure fidelity across 15 unseen protein families (75/75 sequences).}",
        "\\label{tab:esmfold}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & ".join(esc(h) for h in headers) + " \\\\",
        "\\midrule",
    ] + [" & ".join(esc(c) for c in r) + " \\\\" for r in t_rows] + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Saved {stem} (.csv / .md / .tex)")

    # Generate Fig 5: ESMFold Structure Fidelity (2-panel publication figure)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Per-protein Cα-RMSD (log/linear hybrid or capped scatter + mean/max bar) for the 4 mutant groups
    ax = axes[0]
    mut_groups = ["M5_TEH2_Full_ModeB", "M1_TopK_Stacking_ModeB", "M5_TEH2_Full_ModeA", "M3_Evo_GA_ModeB"]
    short_lbls = ["TEH 2.0\n(Mode B)", "Top-K Stack\n(Mode B)", "TEH 2.0\n(Mode A)", "Evo-GA\n(Mode B)"]
    x = np.arange(len(mut_groups))
    rng = np.random.default_rng(42)

    means = [summary[g]["rmsd_esmwt_mean"] for g in mut_groups]
    maxs = [summary[g]["rmsd_esmwt_max"] for g in mut_groups]
    cols = [GROUP_COLORS[g] for g in mut_groups]

    # Plot individual 15 proteins as jittered dots + mean bar + max callout
    ax.bar(x, means, width=0.45, color=cols, alpha=0.35, edgecolor="black", linewidth=0.8, label="Mean Cα-RMSD (N=15)")
    for i, g in enumerate(mut_groups):
        vals = [x_r["ca_rmsd_vs_esmwt"] for x_r in enriched if x_r["group"] == g]
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, color=cols[i], edgecolor="black", linewidth=0.5, s=34, zorder=6)
        ax.text(i, max(vals) + 0.30, f"max={max(vals):.2f} Å\n(μ={means[i]:.2f} Å)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=cols[i] if i == 0 else "#222222")

    ax.axhline(1.5, color="#005AB5", linestyle="--", linewidth=0.95, alpha=0.85, label="Strict Backbone Fidelity Threshold (1.5 Å)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(0, 9.8)
    ax.set_ylabel("ESMFold Cα-RMSD vs. ESMFold-WT (Å)")
    ax.set_title("A. De Novo Backbone Drift Across 15 Unseen Families", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left")

    # Panel B: pLDDT Retention (Mean ± SD) & Fraction Preserving <1.5 Å Backbone
    ax = axes[1]
    all_lbls = ["WT", "TEH 2.0\n(Mode B)", "TEH 2.0\n(Mode A)", "Top-K\n(Mode B)", "Evo-GA\n(Mode B)"]
    xg = np.arange(len(GROUPS))
    pl_m = [summary[g]["plddt_mean"] for g in GROUPS]
    pl_s = [summary[g]["plddt_sd"] for g in GROUPS]
    cols_all = [GROUP_COLORS[g] for g in GROUPS]

    bars = ax.bar(xg, pl_m, yerr=pl_s, width=0.52, color=cols_all, edgecolor="black", linewidth=0.65, capsize=3.2, alpha=0.88)
    for i, (g, m, sd) in enumerate(zip(GROUPS, pl_m, pl_s)):
        pass_n = summary[g]["pass_lt_1_5A"]
        tag = f"{m:.1f}\n(WT)" if g == "WT" else f"{m:.1f}\n({pass_n}/15 <1.5Å)"
        ax.text(i, m + sd + 0.45, tag, ha="center", va="bottom", fontsize=7.3, fontweight="bold" if g == "M5_TEH2_Full_ModeB" else "normal")

    ax.set_xticks(xg)
    ax.set_xticklabels(all_lbls)
    ax.set_ylim(82, 99.5)
    ax.set_ylabel("ESMFold Mean pLDDT (±SD, N=15)")
    ax.set_title("B. Folding Confidence & Backbone Preservation Rate", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "Fig5_ESMFold_Structure_Fidelity.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig5_ESMFold_Structure_Fidelity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig5_ESMFold_Structure_Fidelity.pdf & .png")


if __name__ == "__main__":
    main()
