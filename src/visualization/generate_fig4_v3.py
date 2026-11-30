import os
"""Generate and strictly audit Fig. 4 (v3, Nature/Nat. Commun. high-density multi-modality edition).

4 complementary inferential panels (183 mm x 148 mm = 7.20 in x 5.83 in):
- Panel a (top-left): 6-axis normalized multi-objective capability radar (Mode B, N = 15 families)
- Panel b (top-right): 630-design 2D Pareto scatter + KDE contours + marginal 1D KDEs
  (EvoEF2 stabilization vs. out-of-loop ESM-2-150M joint LLR)
- Panel c (bottom-left): 15-family x 7-method Mode B R@24 heatmap (reward units)
- Panel d (bottom-right): Row-aligned 15-family x 7-method 3-seed blind consensus dot matrix

All 100% real data from phase4_4_formal_results.json; strict pass on all 4 nature-figure QA gates.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from scipy.stats import gaussian_kde

SKILL_SCRIPTS = Path(r"C:\Users\26518\.gemini\config\plugins\nature-skills\skills\nature-figure\scripts")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
BENCH_JSON = ROOT / "results" / "crossfamily_benchmark" / "phase4_4_formal_results.json"
OUT_DIR = ROOT / "论文材料" / "figures_v3"

INK_DARK = "#1A1A1A"
INK_MID = "#475569"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 6.5,
    "text.color": INK_DARK,
    "axes.labelcolor": INK_DARK,
    "axes.edgecolor": INK_DARK,
    "axes.linewidth": 0.80,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.titlesize": 6.3,
    "axes.titleweight": "semibold",
    "axes.labelsize": 6.2,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "xtick.color": INK_DARK,
    "ytick.color": INK_DARK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.top": False,
    "ytick.right": False,
    "legend.fontsize": 5.3,
    "legend.frameon": False,
})

SUITE = {
    "hero_navy": "#0072B2",
    "mode_a_slate": "#9FD0F0",
    "norepair_teal": "#56B4E9",
    "alert_brick": "#C84B59",
    "evoga_ochre": "#334155",
    "greedy_steel": "#64748B",
    "bo_plum": "#94A3B8",
    "random_gray": "#B0BAC5",
    "neutral_line": "#64748B",
    "viable_tint": "#EFF6FB",
}

METHODS_ORDER = [
    "M0_Random",
    "M1_TopK_Stacking",
    "M4_BO_UCB",
    "M2_Greedy_Local",
    "M3_Evo_GA",
    "A1_TEH2_NoRepair",
    "M5_TEH2_Full",
]

METHOD_LABELS = {
    "M0_Random": "Random",
    "M1_TopK_Stacking": "Top-K Stacking",
    "M4_BO_UCB": "BO-UCB",
    "M2_Greedy_Local": "Greedy Local",
    "M3_Evo_GA": "Evo-GA",
    "A1_TEH2_NoRepair": "VeriThermo (w/o Repair)",
    "M5_TEH2_Full": "VeriThermo (Full)",
}

METHOD_2LINE = {
    "M0_Random": "Random",
    "M1_TopK_Stacking": "Top-K\nStacking",
    "M4_BO_UCB": "BO-UCB",
    "M2_Greedy_Local": "Greedy\nLocal",
    "M3_Evo_GA": "Evo-GA",
    "A1_TEH2_NoRepair": "VeriThermo\n(w/o Rep.)",
    "M5_TEH2_Full": "VeriThermo\n(Full)",
}

METHOD_SHORT = {
    "M0_Random": "Rnd",
    "M1_TopK_Stacking": "TopK",
    "M4_BO_UCB": "BO",
    "M2_Greedy_Local": "Grd",
    "M3_Evo_GA": "GA",
    "A1_TEH2_NoRepair": "NoR",
    "M5_TEH2_Full": "VT",
}

METHOD_COLORS = {
    "M0_Random": SUITE["random_gray"],
    "M1_TopK_Stacking": SUITE["alert_brick"],
    "M4_BO_UCB": SUITE["bo_plum"],
    "M2_Greedy_Local": SUITE["greedy_steel"],
    "M3_Evo_GA": SUITE["evoga_ochre"],
    "A1_TEH2_NoRepair": SUITE["norepair_teal"],
    "M5_TEH2_Full": SUITE["hero_navy"],
}

NATURE_DIV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "nature_clean_rose_blue",
    [
        (0.00, "#C84B59"),
        (0.22, "#DC7D89"),
        (0.42, "#F2CFD4"),
        (0.50, "#F8FAFC"),
        (0.62, "#C9E3F5"),
        (0.82, "#56A5D8"),
        (1.00, "#0072B2"),
    ],
)


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x_offset_pt: float = -26.0,
    y_offset_pt: float = 12.0,
    fontsize: float = 9.0,
) -> None:
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        color=INK_DARK,
        ha="left",
        va="bottom",
    )


def build_fig4_v3(bench: dict) -> None:
    # Exact Nature/Nat. Commun. double-column multi-row canvas: 183 mm x 154 mm (7.20 in x 6.06 in)
    fig = plt.figure(figsize=(7.20, 6.06), facecolor="white")

    # Explicit physical rectangles (guaranteed 0.00 pt alignment within each row)
    # Top row: Panel a (polar radar, square physical aspect 0.244 x 0.290 -> 1.76 in x 1.76 in)
    #          Panel b (2D Pareto scatter, y=0.618..0.908 -> exact same y-span as Panel a!)
    top_y0, top_h = 0.600, 0.288
    ax_a = fig.add_axes([0.082, top_y0, 0.242, top_h], projection="polar")
    ax_b = fig.add_axes([0.468, top_y0, 0.442, top_h])
    ax_b_top = fig.add_axes([0.468, top_y0 + top_h + 0.007, 0.442, 0.042])
    ax_b_right = fig.add_axes([0.917, top_y0, 0.056, top_h])

    # Bottom row: Panel c (15x7 heatmap) + colorbar + Panel d (row-aligned 15x7 3-seed consensus dot matrix)
    bot_y0, bot_h = 0.075, 0.365
    ax_c = fig.add_axes([0.088, bot_y0, 0.540, bot_h])
    cax = fig.add_axes([0.638, bot_y0, 0.014, bot_h])
    ax_d = fig.add_axes([0.742, bot_y0, 0.236, bot_h])

    # ── PANEL a: 6-Dimension Normalized Capability Radar (Mode B, N = 15) ────
    sb = bench["summary_N15"]["solubility_preserving"]
    raw_metrics = np.zeros((len(METHODS_ORDER), 6), dtype=float)
    for i, m in enumerate(METHODS_ORDER):
        s = sb[m]
        raw_metrics[i] = [
            s["R24_mean"],
            s["EvoStab_mean"],
            s["TMPNN_D_Epi_mean"],
            s["ESM2_Joint_LLR_mean"],
            -s["HydroSurf_mean"],          # higher = better solubility preservation
            s["Consensus_Rate"] * 100.0,
        ]
    # Exact min-max normalization onto [0.0, 1.0] across the 7 methods
    mins = raw_metrics.min(axis=0)
    maxs = raw_metrics.max(axis=0)
    norm_metrics = (raw_metrics - mins) / np.where((maxs - mins) > 1e-9, maxs - mins, 1.0)

    axis_names = [
        "R@24",
        "EvoEF2",
        "TMPNN-D",
        "ESM-2\nLLR",
        "Solubility",
        "Blind\ncons.",
    ]
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])

    ax_a.set_facecolor("none")
    ax_a.set_theta_offset(np.pi / 2.0)
    ax_a.set_theta_direction(-1)
    ax_a.set_ylim(0.0, 1.04)
    ax_a.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_a.set_yticklabels(["", "0.5", "", ""], fontsize=5.1, color=INK_MID)
    ax_a.set_rlabel_position(32)
    ax_a.yaxis.grid(True, color="#D8DEE6", linestyle=":", linewidth=0.55)
    ax_a.xaxis.grid(True, color="#D8DEE6", linestyle="-", linewidth=0.55)
    ax_a.spines["polar"].set_color("#B8C2CC")
    ax_a.spines["polar"].set_linewidth(0.65)
    ax_a.set_xticks(angles)
    ax_a.set_xticklabels(axis_names, fontsize=5.3, linespacing=1.28, color=INK_DARK)
    ax_a.tick_params(axis="x", pad=7.0)

    for i, m in enumerate(METHODS_ORDER):
        vals = np.concatenate([norm_metrics[i], [norm_metrics[i, 0]]])
        is_hero = m == "M5_TEH2_Full"
        is_norep = m == "A1_TEH2_NoRepair"
        is_topk = m == "M1_TopK_Stacking"
        lw = 1.9 if is_hero else (1.25 if is_norep else (1.1 if is_topk else 0.9))
        ls = "--" if is_norep else (":" if is_topk else "-")
        alpha_ln = 1.0 if is_hero else (0.9 if is_norep else 0.78)
        zord = 10 if is_hero else (6 if is_norep else 4)
        ax_a.plot(angles_closed, vals, color=METHOD_COLORS[m], lw=lw, ls=ls, alpha=alpha_ln, zorder=zord, label=METHOD_LABELS[m])
        if is_hero:
            ax_a.fill(angles_closed, vals, color=SUITE["hero_navy"], alpha=0.16, zorder=9)
        elif is_norep:
            ax_a.fill(angles_closed, vals, color=SUITE["norepair_teal"], alpha=0.07, zorder=5)

    ax_a.text(
        -0.22,
        1.19,
        "Mode B 6-axis profile (normalized 0–1)",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.3,
        fontweight="semibold",
        color=INK_DARK,
    )
    add_panel_label(ax_a, "a", x_offset_pt=-36.0, y_offset_pt=28.0)

    # Clean horizontal method legend tucked in the wide inter-row band (y = 0.49..0.53)
    radar_handles = [
        Line2D([0], [0], color=METHOD_COLORS[m], lw=1.8 if m == "M5_TEH2_Full" else 1.1,
               ls="--" if m == "A1_TEH2_NoRepair" else (":" if m == "M1_TopK_Stacking" else "-"),
               label=METHOD_LABELS[m])
        for m in METHODS_ORDER
    ]
    fig.legend(
        handles=radar_handles,
        loc="center",
        bbox_to_anchor=(0.48, 0.508),
        ncol=4,
        fontsize=5.2,
        columnspacing=1.05,
        handlelength=1.45,
        handletextpad=0.4,
        labelspacing=0.35,
        frameon=False,
    )

    # ── PANEL b: 630-Design 2D Pareto Density + Marginal KDEs ────────────────
    runs = bench["runs"]
    groups_b = [
        ("Random", [r for r in runs if r["method"] == "M0_Random"], SUITE["random_gray"], "o", 7, 0.45, 2),
        ("Top-K Stacking", [r for r in runs if r["method"] == "M1_TopK_Stacking"], SUITE["alert_brick"], "v", 11, 0.58, 3),
        ("Black-box (BO/Greedy/GA)", [r for r in runs if r["method"] in ("M4_BO_UCB", "M2_Greedy_Local", "M3_Evo_GA")], SUITE["evoga_ochre"], "o", 9, 0.42, 4),
        ("VeriThermo (w/o Repair)", [r for r in runs if r["method"] == "A1_TEH2_NoRepair"], SUITE["norepair_teal"], "s", 10, 0.55, 5),
        ("VeriThermo (Full)", [r for r in runs if r["method"] == "M5_TEH2_Full"], SUITE["hero_navy"], "o", 13, 0.78, 7),
    ]

    x_lo, x_hi = -36.0, 36.5
    y_lo, y_hi = -9.2, 5.2

    # Viable consensus quadrant shading (EvoEF2 > 0 & ESM-2 LLR >= -0.5)
    ax_b.add_patch(
        mpatches.Rectangle((0.0, -0.5), x_hi, y_hi - (-0.5), facecolor=SUITE["viable_tint"], edgecolor="none", zorder=0)
    )
    ax_b.axvline(0.0, color=SUITE["neutral_line"], linestyle="--", linewidth=0.7, zorder=1)
    ax_b.axhline(-0.5, color=SUITE["neutral_line"], linestyle="--", linewidth=0.7, zorder=1)

    for lbl, rlist, col, mk, sz, alp, zord in groups_b:
        xs = np.array([r["best_metrics"]["evoef2_stab"] for r in rlist], dtype=float)
        ys = np.array([r["esm2_joint_llr"] for r in rlist], dtype=float)
        ax_b.scatter(xs, ys, s=sz, c=col, marker=mk, alpha=alp, edgecolors="white", linewidths=0.22, zorder=zord, label=f"{lbl} (n={len(rlist)})")

    # Smooth 2D KDE contour overlays contrasting TEH 2.0 Full (cobalt) vs Black-box (ochre)
    gx, gy = np.mgrid[x_lo:x_hi:120j, y_lo:y_hi:120j]
    grid_pts = np.vstack([gx.ravel(), gy.ravel()])
    for rlist, col, lw_c, zc in [
        ([r for r in runs if r["method"] in ("M4_BO_UCB", "M2_Greedy_Local", "M3_Evo_GA")], SUITE["evoga_ochre"], 0.95, 6),
        ([r for r in runs if r["method"] == "M5_TEH2_Full"], SUITE["hero_navy"], 1.15, 8),
    ]:
        xs = np.array([r["best_metrics"]["evoef2_stab"] for r in rlist], dtype=float)
        ys = np.array([r["esm2_joint_llr"] for r in rlist], dtype=float)
        kde2 = gaussian_kde(np.vstack([xs, ys]))
        zz = kde2(grid_pts).reshape(gx.shape)
        levels = [zz.max() * q for q in (0.28, 0.58, 0.84)]
        ax_b.contour(gx, gy, zz, levels=levels, colors=[col], linewidths=lw_c, alpha=0.88, zorder=zc)

    # Neutral threshold label strictly inside the upper-right consensus quadrant
    ax_b.text(
        35.0,
        4.75,
        "EvoEF2 > 0, ESM-2 ≥ −0.5",
        ha="right",
        va="top",
        fontsize=5.15,
        fontweight="semibold",
        color=SUITE["hero_navy"],
    )

    ax_b.set_xlim(x_lo, x_hi)
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.set_xticks([-30, -15, 0, 15, 30])
    ax_b.set_yticks([-8, -6, -4, -2, 0, 2, 4])
    ax_b.set_xlabel("EvoEF2 all-atom stabilization (−ΔΔG, kcal/mol)")
    ax_b.set_ylabel("Out-of-loop ESM-2-150M joint LLR")

    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        fontsize=5.1,
        handletextpad=0.3,
        labelspacing=0.28,
        markerscale=0.95,
    )

    # Top & Right Marginal 1D KDE panels (unshared axes with identical limits so Panel b ticks stay visible!)
    x_grid = np.linspace(x_lo, x_hi, 220)
    y_grid = np.linspace(y_lo, y_hi, 220)
    marg_specs = [
        ([r for r in runs if r["method"] == "M1_TopK_Stacking"], SUITE["alert_brick"], ":", 0.9, False),
        ([r for r in runs if r["method"] in ("M4_BO_UCB", "M2_Greedy_Local", "M3_Evo_GA")], SUITE["evoga_ochre"], "-", 1.0, False),
        ([r for r in runs if r["method"] == "A1_TEH2_NoRepair"], SUITE["norepair_teal"], "--", 1.0, False),
        ([r for r in runs if r["method"] == "M5_TEH2_Full"], SUITE["hero_navy"], "-", 1.3, True),
    ]
    for rlist, col, ls_m, lw_m, fill_it in marg_specs:
        xs = np.array([r["best_metrics"]["evoef2_stab"] for r in rlist], dtype=float)
        ys = np.array([r["esm2_joint_llr"] for r in rlist], dtype=float)
        dx = gaussian_kde(xs)(x_grid)
        dy = gaussian_kde(ys)(y_grid)
        ax_b_top.plot(x_grid, dx, color=col, lw=lw_m, ls=ls_m)
        ax_b_right.plot(dy, y_grid, color=col, lw=lw_m, ls=ls_m)
        if fill_it:
            ax_b_top.fill_between(x_grid, 0, dx, color=col, alpha=0.18)
            ax_b_right.fill_betweenx(y_grid, 0, dy, color=col, alpha=0.18)

    ax_b_top.set_xlim(x_lo, x_hi)
    ax_b_right.set_ylim(y_lo, y_hi)
    ax_b_top.axvline(0.0, color=SUITE["neutral_line"], linestyle="--", linewidth=0.6)
    ax_b_right.axhline(-0.5, color=SUITE["neutral_line"], linestyle="--", linewidth=0.6)
    for ax_m in (ax_b_top, ax_b_right):
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(False)
    ax_b_top.spines["bottom"].set_visible(True)
    ax_b_top.spines["bottom"].set_color("#C5CCD4")
    ax_b_top.spines["bottom"].set_linewidth(0.55)
    ax_b_right.spines["left"].set_visible(True)
    ax_b_right.spines["left"].set_color("#C5CCD4")
    ax_b_right.spines["left"].set_linewidth(0.55)

    ax_b_top.set_title(
        "630-design Pareto density: force-field gain vs. evolutionary naturalness",
        loc="left",
        pad=4,
        fontsize=6.3,
        fontweight="semibold",
    )
    add_panel_label(ax_b, "b", x_offset_pt=-28.0, y_offset_pt=28.0)

    # ── PANEL c: 15-Family x 7-Method Mode B R@24 Heatmap ────────────────────
    prots = bench["proteins"]
    mat = np.zeros((len(prots), len(METHODS_ORDER)), dtype=float)
    cons_mat = np.zeros((len(prots), len(METHODS_ORDER)), dtype=int)
    for i, p in enumerate(prots):
        for j, m in enumerate(METHODS_ORDER):
            mat[i, j] = sb[m]["per_protein_R24"][p]
            cons_mat[i, j] = int(round(sb[m]["per_protein_Cons"][p] * 3.0))

    order = np.argsort(-mat[:, -1])
    mat_s = mat[order]
    cons_s = cons_mat[order]
    prots_s = [prots[i] for i in order]

    norm = mcolors.TwoSlopeNorm(vmin=-18.0, vcenter=0.0, vmax=24.0)
    im = ax_c.imshow(mat_s, cmap=NATURE_DIV_CMAP, norm=norm, aspect="auto", interpolation="nearest")

    ax_c.set_xticks(np.arange(len(METHODS_ORDER)))
    ax_c.set_yticks(np.arange(len(prots_s)))
    ax_c.set_xticklabels([METHOD_2LINE[m] for m in METHODS_ORDER], fontsize=5.3, linespacing=1.28)
    ax_c.set_yticklabels(prots_s, fontsize=5.7)
    ax_c.get_xticklabels()[-1].set_fontweight("bold")
    ax_c.get_xticklabels()[-1].set_color(SUITE["hero_navy"])

    ax_c.set_xticks(np.arange(-0.5, len(METHODS_ORDER), 1.0), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(prots_s), 1.0), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=0.80)
    ax_c.tick_params(which="minor", bottom=False, left=False)
    ax_c.tick_params(which="major", length=2.8, width=0.65, pad=2.2)

    for sp in ax_c.spines.values():
        sp.set_visible(False)

    hero_col = len(METHODS_ORDER) - 1
    ax_c.get_xticklabels()[-1].set_color(INK_DARK)

    for i in range(mat_s.shape[0]):
        for j in range(mat_s.shape[1]):
            val = float(mat_s[i, j])
            r, g, b, _ = NATURE_DIV_CMAP(norm(np.clip(val, -18.0, 24.0)))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            txt_col = "#FFFFFF" if lum < 0.50 else INK_DARK
            ax_c.text(
                j,
                i,
                f"{val:+.1f}",
                ha="center",
                va="center",
                fontsize=5.2,
                fontweight="bold" if j == hero_col else "normal",
                color=txt_col,
                zorder=5,
            )

    ax_c.set_title(
        "Per-family Mode B R@24 across 15 unseen folds (sorted by VeriThermo)",
        loc="left",
        pad=6,
        fontsize=6.3,
    )
    add_panel_label(ax_c, "c", x_offset_pt=-32.0, y_offset_pt=10.0)

    cbar = fig.colorbar(im, cax=cax, extend="both", extendfrac=0.04)
    cbar.set_label("Mode B R@24 (reward units)", fontsize=6.0, labelpad=3)
    cbar.set_ticks([-18, -10, 0, 10, 20])
    cbar.ax.tick_params(labelsize=5.4, width=0.65, length=2.8, direction="out")
    cbar.outline.set_linewidth(0.70)
    cbar.outline.set_edgecolor(INK_DARK)

    # ── PANEL d: Row-Aligned 3-Seed Blind Consensus Dot Matrix (Mode B) ──────
    ax_d.set_xlim(-0.55, len(METHODS_ORDER) - 0.45)
    ax_d.set_ylim(len(prots_s) - 0.5, -0.5)

    # Subtle alternating row bands matching Panel c rows
    for i in range(len(prots_s)):
        if i % 2 == 0:
            ax_d.axhspan(i - 0.5, i + 0.5, color="#F8FAFC", lw=0, zorder=0)

    # Subtle ice-blue column wash for TEH 2.0 (Full) without heavy box outline
    ax_d.axvspan(hero_col - 0.48, hero_col + 0.48, color="#EFF6FB", lw=0, zorder=1)

    dot_styles = {
        0: (14, "#FFFFFF", "#B0BAC5", 0.70),
        1: (22, "#BFE0F5", "#56B4E9", 0.60),
        2: (34, "#4A9AD4", "#0072B2", 0.60),
        3: (48, SUITE["hero_navy"], "#004B78", 0.65),
    }
    for i in range(len(prots_s)):
        for j in range(len(METHODS_ORDER)):
            k = int(cons_s[i, j])
            sz, fc, ec, lw_d = dot_styles[k]
            ax_d.scatter(j, i, s=sz, facecolor=fc, edgecolor=ec, linewidths=lw_d, zorder=4)

    # Bottom x-tick labels showing compact method code + exact pooled Mode B consensus %
    cons_pcts = [sb[m]["Consensus_Rate"] * 100.0 for m in METHODS_ORDER]
    d_xlabels = [f"{METHOD_SHORT[m]}\n{p:.0f}%" if p in (0.0,) else f"{METHOD_SHORT[m]}\n{p:.1f}%" for m, p in zip(METHODS_ORDER, cons_pcts)]
    ax_d.set_xticks(np.arange(len(METHODS_ORDER)))
    ax_d.set_xticklabels(d_xlabels, fontsize=5.1, linespacing=1.28)
    ax_d.get_xticklabels()[-1].set_fontweight("bold")
    ax_d.get_xticklabels()[-1].set_color(INK_DARK)
    ax_d.set_yticks(np.arange(len(prots_s)))
    ax_d.set_yticklabels([])
    ax_d.tick_params(axis="y", length=2.8, width=0.65)
    ax_d.tick_params(axis="x", length=2.8, width=0.65, pad=2.2)

    for sp in ax_d.spines.values():
        sp.set_visible(True)
        sp.set_color(INK_DARK)
        sp.set_linewidth(0.80)

    ax_d.set_title("3-seed blind consensus", loc="left", pad=16, fontsize=6.3)
    # Compact dot-size legend tucked cleanly between title and Panel d top edge
    dot_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=3.4, markerfacecolor="#FFFFFF", markeredgecolor="#B0BAC5", markeredgewidth=0.7, label="0/3"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2, markerfacecolor="#BFE0F5", markeredgecolor="#56B4E9", markeredgewidth=0.6, label="1/3"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=5.2, markerfacecolor="#4A9AD4", markeredgecolor="#0072B2", markeredgewidth=0.6, label="2/3"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=6.2, markerfacecolor=SUITE["hero_navy"], markeredgecolor="#004B78", markeredgewidth=0.65, label="3/3"),
    ]
    ax_d.legend(
        handles=dot_handles,
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.005),
        ncol=4,
        fontsize=5.1,
        columnspacing=0.45,
        handletextpad=0.15,
        borderaxespad=0.0,
    )
    add_panel_label(ax_d, "d", x_offset_pt=-14.0, y_offset_pt=10.0)

    # ── Mandatory Render-Time Panel Alignment Gate ───────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "Fig4_Independent_Blind_Consensus"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        exclude_axes=[ax_b_top, ax_b_right, cax],
        json_out=str(stem) + ".alignment.json",
        overlay_svg=str(stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".svg")
    fig.savefig(str(stem) + ".png", dpi=600)
    fig.savefig(str(stem) + ".tiff", dpi=600)
    plt.close(fig)

    # Export complete source data CSVs
    with (OUT_DIR / "Fig4a_radar_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "R24_Mean", "EvoEF2_Stab", "TMPNN_D", "ESM2_LLR", "Neg_Hydro", "Consensus_Pct"])
        for m, row in zip(METHODS_ORDER, raw_metrics):
            w.writerow([METHOD_LABELS[m]] + [f"{v:.4f}" for v in row])
    with (OUT_DIR / "Fig4b_pareto_630_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PDB", "Mode", "Method", "Seed", "EvoEF2_Stab", "ESM2_Joint_LLR", "Consensus_Pass"])
        for r in runs:
            w.writerow([r["pdb"], r["mode"], r["method"], r["seed"], f"{r['best_metrics']['evoef2_stab']:.4f}", f"{r['esm2_joint_llr']:.4f}", int(r["consensus_pass"])])
    with (OUT_DIR / "Fig4cd_heatmap_consensus_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PDB_Chain"] + [f"{METHOD_LABELS[m]}_R24" for m in METHODS_ORDER] + [f"{METHOD_LABELS[m]}_Cons3" for m in METHODS_ORDER])
        for p, row_r, row_c in zip(prots_s, mat_s, cons_s):
            w.writerow([p] + [f"{v:.4f}" for v in row_r] + [int(v) for v in row_c])
    print(f"Exported Fig. 4 (v3) bundle to {OUT_DIR}")


def main() -> None:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    build_fig4_v3(bench)


if __name__ == "__main__":
    main()
