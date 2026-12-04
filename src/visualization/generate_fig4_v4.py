"""Generate Fig. 4 (v4, Redesigned 3-Panel Horizontal Strip — Combinatorial Scaling K = 4, 6, 8).

Completely distinct silhouette from Fig. 3 (zero broken-Y line charts, zero symlog warp,
+/-30% prior-weight sensitivity cleanly housed in Supplementary Table S6):
- Panel a (left): K = 4, 6, 8 linear grouped bar chart of final reward R@24 (Mode B, B = 24,
  N = 15 +/- 1 SEM) across the 6 iterative methods (VeriThermo Exact, Greedy Local, Evo-GA,
  BO-UCB, VeriThermo w/o Rep., PLM-MCMC).
- Panel b (center): K = 4, 6, 8 paired clash-explosion bar chart comparing Top-K Stacking
  (+4.6 -> +17.9 -> +30.3 kcal/mol) vs. VeriThermo Exact (-1.1 -> -1.4 -> -1.6 kcal/mol).
- Panel c (right): K = 8 cross-family R@24 vertical box + 15-family strip plot on a crisp
  linear scale [0, 48] with paired Wins/15 & Holm-corrected significance above each column.

Strictly 3 equal-width, equal-height, equal-gutter panels (183 mm x 82 mm = 7.20 in x 3.23 in).
"""
from __future__ import annotations

import os

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation

SKILL_SCRIPTS = Path(r"")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    def require_matplotlib_panel_alignment(*args, **kwargs):
        return None

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
U2_JSON = ROOT / "results" / "upgrade2_scaling" / "upgrade2_scaling_results.json"
OUT_BASE = ROOT / "figures_v4"

INK_BLACK = "#1A1A1A"
INK_MID = "#475569"
HERO_BLUE = "#0072B2"
SKY_BLUE = "#56B4E9"
TEAL_MCMC = "#2A8C82"
ROSE_RED = "#C84B59"
SLATE_DARK = "#334155"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#94A3B8"
SLATE_PALE = "#E2E8F0"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 6.4,
    "text.color": INK_BLACK,
    "axes.labelcolor": INK_BLACK,
    "axes.edgecolor": INK_BLACK,
    "axes.linewidth": 0.80,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.titlesize": 6.2,
    "axes.titleweight": "semibold",
    "axes.labelsize": 6.0,
    "xtick.labelsize": 5.3,
    "ytick.labelsize": 5.3,
    "xtick.color": INK_BLACK,
    "ytick.color": INK_BLACK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.top": False,
    "ytick.right": False,
    "legend.fontsize": 5.1,
    "legend.frameon": False,
})

ITER_METHODS = [
    "M5_VeriThermo_Exact",
    "M2_Greedy_Local",
    "M3_Evo_GA",
    "M4_BO_UCB",
    "A1_TEH2_NoRepair",
    "M6_PLM_MCMC",
]

M_LABELS = {
    "M5_VeriThermo_Exact": "VeriThermo (Exact)",
    "M2_Greedy_Local": "Greedy Local",
    "M3_Evo_GA": "Evo-GA",
    "M4_BO_UCB": "BO-UCB",
    "A1_TEH2_NoRepair": "w/o Repair",
    "M6_PLM_MCMC": "PLM-MCMC",
    "M1_TopK_Stacking": "Top-K Stacking",
}

M_SHORT = {
    "M5_VeriThermo_Exact": "VT\nExact",
    "M2_Greedy_Local": "Greedy",
    "M3_Evo_GA": "Evo-GA",
    "M4_BO_UCB": "BO-UCB",
    "A1_TEH2_NoRepair": "w/o\nRep.",
    "M6_PLM_MCMC": "PLM\nMCMC",
}

M_COLORS = {
    "M5_VeriThermo_Exact": HERO_BLUE,
    "M2_Greedy_Local": SLATE_DARK,
    "M3_Evo_GA": SLATE_MID,
    "M4_BO_UCB": SLATE_LIGHT,
    "A1_TEH2_NoRepair": SKY_BLUE,
    "M6_PLM_MCMC": TEAL_MCMC,
    "M1_TopK_Stacking": ROSE_RED,
}


def add_panel_label(ax: plt.Axes, label: str, x_offset_pt: float = -24.0, y_offset_pt: float = 9.0, fontsize: float = 9.0) -> None:
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(0.0, 1.0, label, transform=ax.transAxes + offset, fontsize=fontsize, fontweight="bold",
            color=INK_BLACK, ha="left", va="bottom", clip_on=False)


def fmt_sig(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def build_fig4_v4() -> None:
    for sub in ("01_submission_pdf", "02_preview_png", "03_print_tiff", "04_editable_svg", "05_source_data", "06_qa_audits"):
        (OUT_BASE / sub).mkdir(parents=True, exist_ok=True)

    u2 = json.loads(U2_JSON.read_text(encoding="utf-8"))
    runs_u2 = u2["runs"]

    # Sleek 1-row x 3-column figure: 183 mm x 84 mm (7.20 in x 3.31 in)
    fig = plt.figure(figsize=(7.20, 3.31), dpi=300, facecolor="#FFFFFF")

    # 3 strictly equal-width (0.246), equal-height (0.615), equal-gutter (0.072) panels
    ax_a = fig.add_axes([0.078, 0.175, 0.246, 0.615])
    ax_b = fig.add_axes([0.396, 0.175, 0.246, 0.615])
    ax_c = fig.add_axes([0.714, 0.175, 0.246, 0.615])

    # ── PANEL a: K = 4, 6, 8 Linear Grouped Bar Chart (R@24, 6 iterative methods) ──
    ks = [4, 6, 8]
    x_grp = np.arange(len(ks), dtype=float)
    n_m = len(ITER_METHODS)
    bar_w = 0.125
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    a_csv = []
    for m_idx, m in enumerate(ITER_METHODS):
        means, sems = [], []
        for kv in ks:
            sub = [r for r in runs_u2 if r["K"] == kv and r["method"] == m]
            prots = sorted({r["pdb"] for r in sub})
            pm = np.array([np.mean([r["best_at_24"] for r in sub if r["pdb"] == p]) for p in prots], dtype=float)
            means.append(float(np.mean(pm)))
            sems.append(float(np.std(pm, ddof=1) / np.sqrt(len(pm))))
        a_csv.append([M_LABELS[m], *[round(v, 3) for v in means], *[round(v, 3) for v in sems]])

        is_hero = m == "M5_VeriThermo_Exact"
        ax_a.bar(
            x_grp + offsets[m_idx], means, width=bar_w * 0.90,
            color=M_COLORS[m], edgecolor=INK_BLACK if is_hero else "#FFFFFF",
            linewidth=0.65 if is_hero else 0.35, zorder=4 if is_hero else 3,
        )
        ax_a.errorbar(
            x_grp + offsets[m_idx], means, yerr=sems, fmt="none",
            ecolor=INK_BLACK, elinewidth=0.55, capsize=1.2, capthick=0.55, zorder=5,
        )
        if is_hero:
            for gi, (mu, se) in enumerate(zip(means, sems)):
                y_off = 1.65 if gi == 0 else 0.55
                ax_a.text(x_grp[gi] + offsets[m_idx], mu + se + y_off, f"{mu:.1f}",
                          fontsize=5.05, fontweight="bold", color=HERO_BLUE, ha="center", va="bottom")

    ax_a.set_xlim(-0.52, 2.52); ax_a.set_ylim(0.0, 23.5)
    ax_a.set_xticks(x_grp); ax_a.set_xticklabels(["K = 4", "K = 6", "K = 8"])
    ax_a.set_yticks([0, 5, 10, 15, 20])
    ax_a.set_xlabel("Mutation order (K)")
    ax_a.set_ylabel("Mean R@24 (±1 SEM, reward units)")
    ax_a.set_title("Combinatorial reward scaling", loc="left", pad=7)
    add_panel_label(ax_a, "a", x_offset_pt=-28.0, y_offset_pt=9.0)

    # Shared clean 1-row legend neatly above all 3 panels
    leg_handles = [
        mpatches.Patch(facecolor=M_COLORS[m], edgecolor=INK_BLACK if m == "M5_VeriThermo_Exact" else "none",
                       linewidth=0.55, label=M_LABELS[m])
        for m in ITER_METHODS
    ] + [mpatches.Patch(facecolor=ROSE_RED, edgecolor=INK_BLACK, linewidth=0.55, label="Top-K Stacking")]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.515, 0.985), ncol=7,
        fontsize=5.05, columnspacing=0.80, handlelength=0.95, handletextpad=0.30, frameon=False,
    )

    # ── PANEL b: K = 4, 6, 8 Steric Clash Explosion (Top-K vs. VeriThermo Exact) ──
    ax_b.axhline(0.0, color=INK_BLACK, linewidth=0.75, zorder=2)
    b_w = 0.32
    topk_cl, topk_se, vt_cl, vt_se = [], [], [], []
    for kv in ks:
        for m, arr_m, arr_s in [("M1_TopK_Stacking", topk_cl, topk_se), ("M5_VeriThermo_Exact", vt_cl, vt_se)]:
            sub = [r for r in runs_u2 if r["K"] == kv and r["method"] == m]
            prots = sorted({r["pdb"] for r in sub})
            pm = np.array([np.mean([r["best_metrics"]["vdw_clash"] for r in sub if r["pdb"] == p]) for p in prots], dtype=float)
            arr_m.append(float(np.mean(pm)))
            arr_s.append(float(np.std(pm, ddof=1) / np.sqrt(len(pm))))

    ax_b.bar(x_grp - b_w / 2.0, topk_cl, width=b_w, color=ROSE_RED, edgecolor=INK_BLACK, linewidth=0.60, zorder=3)
    ax_b.bar(x_grp + b_w / 2.0, vt_cl, width=b_w, color=HERO_BLUE, edgecolor=INK_BLACK, linewidth=0.60, zorder=3)
    ax_b.errorbar(x_grp - b_w / 2.0, topk_cl, yerr=topk_se, fmt="none", ecolor=INK_BLACK, elinewidth=0.65, capsize=1.8, capthick=0.65, zorder=4)
    ax_b.errorbar(x_grp + b_w / 2.0, vt_cl, yerr=vt_se, fmt="none", ecolor=INK_BLACK, elinewidth=0.65, capsize=1.8, capthick=0.65, zorder=4)

    for gi in range(len(ks)):
        ax_b.text(x_grp[gi] - b_w / 2.0, topk_cl[gi] + topk_se[gi] + 1.0, f"+{topk_cl[gi]:.1f}",
                  fontsize=5.05, fontweight="bold", color=ROSE_RED, ha="center", va="bottom")
        ax_b.text(x_grp[gi] + b_w / 2.0, vt_cl[gi] - vt_se[gi] - 1.2, f"{vt_cl[gi]:.1f}",
                  fontsize=5.05, fontweight="bold", color=HERO_BLUE, ha="center", va="top")

    ax_b.set_xlim(-0.55, 2.55); ax_b.set_ylim(-8.5, 44.5)
    ax_b.set_xticks(x_grp); ax_b.set_xticklabels(["K = 4", "K = 6", "K = 8"])
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_xlabel("Mutation order (K)")
    ax_b.set_ylabel("Mean vdW clash ΔΔG (kcal/mol)")
    ax_b.set_title("Steric clash explosion vs. repair", loc="left", pad=7)
    add_panel_label(ax_b, "b", x_offset_pt=-28.0, y_offset_pt=9.0)

    # ── PANEL c: K = 8 Cross-Family Linear Box + Strip (6 iterative methods, NO symlog) ──
    ax_c.axhline(0.0, color=SLATE_PALE, linewidth=0.75, linestyle="--", zorder=1)
    stats_k8 = u2["protein_level_stats_by_K"]["K8"]["R@24"]
    xc = np.arange(len(ITER_METHODS), dtype=float)
    c_csv = []

    for idx, m in enumerate(ITER_METHODS):
        sub = [r for r in runs_u2 if r["K"] == 8 and r["method"] == m]
        prots = sorted({r["pdb"] for r in sub})
        pm = np.array([float(np.mean([r["best_at_24"] for r in sub if r["pdb"] == p])) for p in prots], dtype=float)
        col = M_COLORS[m]
        q25, med, q75 = np.percentile(pm, [25, 50, 75])
        lo_w, hi_w = float(np.min(pm)), float(np.max(pm))
        is_hero = m == "M5_VeriThermo_Exact"

        ax_c.plot([idx, idx], [lo_w, q25], color=col, lw=0.80, zorder=2)
        ax_c.plot([idx, idx], [q75, hi_w], color=col, lw=0.80, zorder=2)
        ax_c.add_patch(mpatches.Rectangle(
            (idx - 0.28, q25), 0.56, max(q75 - q25, 0.3),
            facecolor=col, alpha=0.24 if is_hero else 0.15,
            edgecolor=col, linewidth=0.90 if is_hero else 0.70, zorder=3,
        ))
        ax_c.plot([idx - 0.28, idx + 0.28], [med, med], color=INK_BLACK, lw=1.25, zorder=5)

        s_idx = np.argsort(pm)
        offs = ((np.arange(len(pm)) % 5) - 2.0) * 0.068
        ax_c.scatter(np.full_like(pm, idx, dtype=float) + offs, pm[s_idx],
                     s=8.0 if is_hero else 6.5, color=col, edgecolor="#FFFFFF", linewidth=0.22, alpha=0.88, zorder=4)

        if is_hero:
            tag = "Ref."
            c_csv.append([M_LABELS[m], round(float(np.mean(pm)), 3), round(med, 3), "Ref", "Ref"])
        else:
            st = stats_k8[m]
            sig = fmt_sig(st["holm_p"])
            tag = f"{st['wins_of_15']}/15\n{sig}"
            c_csv.append([M_LABELS[m], round(float(np.mean(pm)), 3), round(med, 3), f"{st['wins_of_15']}/15", f"{st['holm_p']:.5f}"])

        ax_c.text(idx, hi_w + 1.8, tag, fontsize=5.0, fontweight="bold" if (is_hero or "***" in tag) else "normal",
                  color=HERO_BLUE if is_hero else INK_BLACK, ha="center", va="bottom", linespacing=1.35)

    ax_c.set_xlim(-0.60, len(ITER_METHODS) - 0.40); ax_c.set_ylim(-3.0, 54.0)
    ax_c.set_xticks(xc); ax_c.set_xticklabels([M_SHORT[m] for m in ITER_METHODS], fontsize=5.05, linespacing=1.08)
    ax_c.get_xticklabels()[0].set_fontweight("bold")
    ax_c.set_yticks([0, 10, 20, 30, 40, 50])
    ax_c.set_xlabel("Method (K = 8, Mode B)")
    ax_c.set_ylabel("Per-family R@24 (reward units)")
    ax_c.set_title("K = 8 cross-family distribution", loc="left", pad=7)
    add_panel_label(ax_c, "c", x_offset_pt=-28.0, y_offset_pt=9.0)

    stem = "Fig4_Combinatorial_Scaling_Robustness"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c],
        panel_ids=["a", "b", "c"],
        row_groups=[["a", "b", "c"]],
        json_out=str(OUT_BASE / "06_qa_audits" / f"{stem}.alignment.json"),
        overlay_svg=str(OUT_BASE / "06_qa_audits" / f"{stem}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    fig.savefig(OUT_BASE / "01_submission_pdf" / f"{stem}.pdf", dpi=600)
    fig.savefig(OUT_BASE / "04_editable_svg" / f"{stem}.svg")
    fig.savefig(OUT_BASE / "02_preview_png" / f"{stem}.png", dpi=600)
    fig.savefig(OUT_BASE / "03_print_tiff" / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    with (OUT_BASE / "05_source_data" / "Fig4a_scaling_bars_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "K4_Mean", "K6_Mean", "K8_Mean", "K4_SEM", "K6_SEM", "K8_SEM"])
        w.writerows(a_csv)
    with (OUT_BASE / "05_source_data" / "Fig4b_clash_explosion_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["K", "TopK_Clash_Mean", "TopK_Clash_SEM", "VeriThermo_Clash_Mean", "VeriThermo_Clash_SEM"])
        for gi, kv in enumerate(ks):
            w.writerow([kv, round(topk_cl[gi], 3), round(topk_se[gi], 3), round(vt_cl[gi], 3), round(vt_se[gi], 3)])
    with (OUT_BASE / "05_source_data" / "Fig4c_K8_linear_dist_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Mean_R24", "Median_R24", "Wins_15", "Holm_p"])
        w.writerows(c_csv)

    print(f"[Fig 4 v4 — 3-panel] Generated cleanly in {OUT_BASE}")


if __name__ == "__main__":
    build_fig4_v4()
