import os
"""Generate and strictly audit Fig. 3 (v3, Nature / BiB restrained editorial edition with broken y-axis).

5 tightly coordinated quantitative panels (183 mm x 150 mm = 7.20 in x 5.91 in):
- Panel a (top-left): Mode A (Max stability) oracle-budget trajectories (B = 8, 16, 24; N = 15 +/- SEM)
  with broken y-axis (upper 72%: [3, 15.6]; lower 28%: [-40, 2.5]) separating upper 5 methods cleanly
- Panel b (top-right): Mode B (Solubility-preserving) oracle-budget trajectories with identical broken y-axis
- Panel c (bottom-left): 7-method x 5-term EvoEF2 atomic ddG decomposition heatmap (Mode B, kcal/mol)
  using crisp transparent blue-white-rose diverging palette (no thick outline boxes)
- Panel d (bottom-center, row-aligned): Min pairwise C-alpha distance distribution (Mode B, 45 runs/method)
  with crisp small scatter points, IQR horizontal bars, sharp black vertical median ticks, and >=8 A column
- Panel e (bottom-right, row-aligned): Mode A -> Mode B surface hydrophobic-patch paired dumbbells
  with uniform right-aligned Delta column across all 7 methods

Strict Nature palette (#0072B2 hero, #56B4E9 ablation, #C84B59 conflict, cool slates), 4-sided thin
pure-black axes boxes with outward ticks, zero promotional annotations; passes all 4 strict QA gates.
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

SKILL_SCRIPTS = Path(r"C:\Users\26518\.gemini\config\plugins\nature-skills\skills\nature-figure\scripts")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
BENCH_JSON = ROOT / "results" / "crossfamily_benchmark" / "phase4_4_formal_results.json"
OUT_DIR = ROOT / "论文材料" / "figures_v3"

# Strict Nature / BiB Pure-Black Ink & Dual-Tone + Cool-Slate Palette
INK_BLACK = "#1A1A1A"
INK_MID = "#475569"

HERO_BLUE = "#0072B2"
SKY_BLUE = "#56B4E9"
ROSE_RED = "#C84B59"
SLATE_DARK = "#334155"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#94A3B8"
SLATE_PALE = "#CBD5E1"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 6.5,
    "text.color": INK_BLACK,
    "axes.labelcolor": INK_BLACK,
    "axes.edgecolor": INK_BLACK,
    "axes.linewidth": 0.80,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.titlesize": 6.3,
    "axes.titleweight": "semibold",
    "axes.labelsize": 6.2,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "xtick.color": INK_BLACK,
    "ytick.color": INK_BLACK,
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

METHODS_TOP_DOWN = [
    "M5_TEH2_Full",
    "A1_TEH2_NoRepair",
    "M3_Evo_GA",
    "M2_Greedy_Local",
    "M4_BO_UCB",
    "M1_TopK_Stacking",
    "M0_Random",
]

METHOD_LABELS = {
    "M5_TEH2_Full": "VeriThermo (Full)",
    "A1_TEH2_NoRepair": "VeriThermo (w/o Repair)",
    "M3_Evo_GA": "Evo-GA",
    "M2_Greedy_Local": "Greedy Local",
    "M4_BO_UCB": "BO-UCB",
    "M1_TopK_Stacking": "Top-K Stacking",
    "M0_Random": "Random",
}

METHOD_ROW_LABELS = {
    "M5_TEH2_Full": "VeriThermo (Full)",
    "A1_TEH2_NoRepair": "VeriThermo (w/o Rep.)",
    "M3_Evo_GA": "Evo-GA",
    "M2_Greedy_Local": "Greedy Local",
    "M4_BO_UCB": "BO-UCB",
    "M1_TopK_Stacking": "Top-K Stacking",
    "M0_Random": "Random",
}

METHOD_COLORS = {
    "M5_TEH2_Full": HERO_BLUE,
    "A1_TEH2_NoRepair": SKY_BLUE,
    "M3_Evo_GA": SLATE_DARK,
    "M2_Greedy_Local": SLATE_MID,
    "M4_BO_UCB": SLATE_LIGHT,
    "M1_TopK_Stacking": ROSE_RED,
    "M0_Random": "#B0BAC5",
}

METHOD_MARKERS = {
    "M5_TEH2_Full": "o",
    "A1_TEH2_NoRepair": "s",
    "M3_Evo_GA": "D",
    "M2_Greedy_Local": "^",
    "M4_BO_UCB": "v",
    "M1_TopK_Stacking": "X",
    "M0_Random": "P",
}

METHOD_LINESTYLES = {
    "M5_TEH2_Full": "-",
    "A1_TEH2_NoRepair": "-",
    "M3_Evo_GA": "--",
    "M2_Greedy_Local": "-",
    "M4_BO_UCB": ":",
    "M1_TopK_Stacking": "-",
    "M0_Random": "--",
}

# Clean high-clarity blue-white-rose diverging colormap for EvoEF2 ddG terms (<0 stabilizing)
EVO_DDG_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "nature_clean_ddg_div",
    [
        (0.00, "#0072B2"),
        (0.24, "#58A6D8"),
        (0.42, "#CFE6F6"),
        (0.50, "#F8FAFC"),
        (0.60, "#F3CED3"),
        (0.78, "#DB7B87"),
        (1.00, "#C84B59"),
    ],
)


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x_offset_pt: float = -26.0,
    y_offset_pt: float = 10.0,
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
        color=INK_BLACK,
        ha="left",
        va="bottom",
        clip_on=False,
    )


def add_axis_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes, dx_pt: float = 3.0, dy_pt: float = 2.2) -> None:
    """Draw parallel textbook black diagonal double-slashes '//' on left & right broken spines."""
    fig = ax_top.figure
    for ax, y_anchor in ((ax_top, 0.0), (ax_bot, 1.0)):
        for x_anchor in (0.0, 1.0):
            base = ax.transAxes
            p_bl = base + ScaledTranslation(-dx_pt / 72.0, -dy_pt / 72.0, fig.dpi_scale_trans)
            p_tr = base + ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
            # Draw in figure coordinates by transforming endpoints
            xy1 = fig.transFigure.inverted().transform(p_bl.transform((x_anchor, y_anchor)))
            xy2 = fig.transFigure.inverted().transform(p_tr.transform((x_anchor, y_anchor)))
            fig.add_artist(Line2D([xy1[0], xy2[0]], [xy1[1], xy2[1]],
                                  transform=fig.transFigure, color=INK_BLACK, linewidth=0.85, clip_on=False))


def aggregate_budget_stats(runs: list[dict], mode: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute N=15 family-level mean and SEM at B = 8, 16, 24."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m in METHODS_TOP_DOWN:
        sub = [r for r in runs if r["mode"] == mode and r["method"] == m]
        prots = sorted({r["pdb"] for r in sub})
        means, sems = [], []
        for bk in ("best_at_8", "best_at_16", "best_at_24"):
            p_means = np.array([np.mean([r[bk] for r in sub if r["pdb"] == p]) for p in prots], dtype=float)
            means.append(float(np.mean(p_means)))
            sems.append(float(np.std(p_means, ddof=1) / np.sqrt(len(p_means))))
        out[m] = (np.array(means), np.array(sems))
    return out


def build_fig3_v3() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    runs = bench["runs"]

    # Exact double-column physical canvas: 183 mm x 150 mm (7.20 in x 5.91 in)
    fig = plt.figure(figsize=(7.20, 5.91), dpi=300, facecolor="#FFFFFF")

    # Top row (a, b): broken y-axis — upper 72% (h=0.214), gap 0.011, lower 28% (h=0.083)
    # Combined vertical span: y = 0.608 .. 0.916 (h = 0.308)
    ax_a_top = fig.add_axes([0.090, 0.702, 0.388, 0.214])
    ax_a_bot = fig.add_axes([0.090, 0.608, 0.388, 0.083])

    ax_b_top = fig.add_axes([0.576, 0.702, 0.388, 0.214])
    ax_b_bot = fig.add_axes([0.576, 0.608, 0.388, 0.083])

    # Bottom row (c, d, e): strictly equal width (0.245 each) & uniform gutter (0.042 each)
    ax_c = fig.add_axes([0.145, 0.142, 0.245, 0.285])
    cax_c = fig.add_axes([0.145, 0.056, 0.245, 0.014])
    ax_d = fig.add_axes([0.432, 0.142, 0.245, 0.285])
    ax_e = fig.add_axes([0.719, 0.142, 0.245, 0.285])

    # =========================================================================
    # PANELS a & b: Broken-Y Oracle-Budget Trajectories (Mode A & Mode B)
    # =========================================================================
    budgets = np.array([8.0, 16.0, 24.0])
    stats_a = aggregate_budget_stats(runs, "max_stability")
    stats_b = aggregate_budget_stats(runs, "solubility_preserving")

    upper_methods = ["M5_TEH2_Full", "A1_TEH2_NoRepair", "M3_Evo_GA", "M2_Greedy_Local", "M4_BO_UCB"]
    lower_methods = ["M1_TopK_Stacking", "M0_Random"]

    for ax_top, ax_bot, st, title, is_left in [
        (ax_a_top, ax_a_bot, stats_a, "Mode A: Max stability (N = 15 folds)", True),
        (ax_b_top, ax_b_bot, stats_b, "Mode B: Solubility-preserving (N = 15 folds)", False),
    ]:
        # Upper sub-axis (72% height): [3.0, 15.6]
        for m in reversed(upper_methods):
            means, sems = st[m]
            col = METHOD_COLORS[m]
            mk = METHOD_MARKERS[m]
            ls = METHOD_LINESTYLES[m]
            is_hero = m == "M5_TEH2_Full"
            lw = 2.05 if is_hero else (1.50 if m == "A1_TEH2_NoRepair" else 1.20)
            ms = 4.8 if is_hero else 3.8
            z = 6 if is_hero else (5 if m == "A1_TEH2_NoRepair" else 3)
            if m in ("M5_TEH2_Full", "A1_TEH2_NoRepair", "M3_Evo_GA"):
                alpha_r = 0.20 if is_hero else (0.14 if m == "A1_TEH2_NoRepair" else 0.08)
                ax_top.fill_between(budgets, means - sems, means + sems, color=col, alpha=alpha_r, linewidth=0.0, zorder=z - 1)
            ax_top.plot(
                budgets, means, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=ms,
                markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=z,
            )

        ax_top.set_xlim(6.5, 25.5)
        ax_top.set_ylim(3.0, 16.0)
        ax_top.set_yticks([4, 8, 12, 16])
        ax_top.set_xticks([8, 16, 24])
        ax_top.set_xticklabels([])
        ax_top.tick_params(axis="x", bottom=False, length=0)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.set_title(title, pad=7)

        # Lower sub-axis (28% height): [-40.0, 2.5]
        ax_bot.axhline(0.0, color="#CBD5E1", linewidth=0.65, linestyle="--", zorder=1)
        for m in reversed(lower_methods):
            means, sems = st[m]
            col = METHOD_COLORS[m]
            mk = METHOD_MARKERS[m]
            ls = METHOD_LINESTYLES[m]
            lw = 1.50 if m == "M1_TopK_Stacking" else 1.15
            z = 4 if m == "M1_TopK_Stacking" else 3
            ax_bot.fill_between(budgets, means - sems, means + sems, color=col, alpha=0.14, linewidth=0.0, zorder=z - 1)
            ax_bot.plot(
                budgets, means, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=3.8,
                markeredgecolor="#FFFFFF", markeredgewidth=0.40, zorder=z,
            )

        ax_bot.set_xlim(6.5, 25.5)
        ax_bot.set_ylim(-40.0, 2.5)
        ax_bot.set_yticks([-35, -20, -5])
        ax_bot.set_xticks([8, 16, 24])
        ax_bot.set_xticklabels(["8", "16", "24"])
        ax_bot.spines["top"].set_visible(False)
        ax_bot.set_xlabel("EvoEF2 oracle evaluations (B)")

        add_axis_break_marks(ax_top, ax_bot)

    # Single cleanly positioned y-axis label spanning upper + lower panels on left
    ax_a_top.set_ylabel("Best composite reward (reward units)", labelpad=5.5)
    ax_a_top.yaxis.set_label_coords(-0.155, 0.26)

    add_panel_label(ax_a_top, "a", x_offset_pt=-32.0, y_offset_pt=10.0)
    add_panel_label(ax_b_top, "b", x_offset_pt=-24.0, y_offset_pt=10.0)

    # Centered shared 4x2 legend cleanly between Top & Bottom rows
    leg_handles = [
        Line2D([0], [0], color=METHOD_COLORS[m], linestyle=METHOD_LINESTYLES[m],
               lw=1.9 if m == "M5_TEH2_Full" else 1.3,
               marker=METHOD_MARKERS[m], markersize=4.4 if m == "M5_TEH2_Full" else 3.7,
               markeredgecolor="#FFFFFF", markeredgewidth=0.4, label=METHOD_LABELS[m])
        for m in METHODS_TOP_DOWN
    ] + [
        mpatches.Patch(facecolor="#94A3B8", alpha=0.32, edgecolor="none", label="SEM band (±1 SEM)")
    ]
    fig.legend(
        handles=leg_handles,
        loc="center",
        bbox_to_anchor=(0.525, 0.514),
        ncol=4,
        fontsize=5.3,
        columnspacing=1.25,
        handlelength=1.9,
        handletextpad=0.45,
        frameon=False,
    )

    # =========================================================================
    # PANEL c: EvoEF2 Atomic Energy Shift Decomposition (Mode B, kcal/mol)
    # =========================================================================
    evo_terms = [
        ("vdw_clash_ddg", "vdW\nClash"),
        ("vdw_pack_ddg", "vdW\nPack"),
        ("hbond_ddg", "H-bond"),
        ("electr_ddg", "Electro."),
        ("rotamer_ddg", "Rotamer"),
    ]
    evo_mat = np.zeros((len(METHODS_TOP_DOWN), len(evo_terms)), dtype=float)
    total_ddg = np.zeros(len(METHODS_TOP_DOWN), dtype=float)
    for r_idx, m in enumerate(METHODS_TOP_DOWN):
        sub = [r["best_evo"] for r in runs if r["mode"] == "solubility_preserving" and r["method"] == m]
        for c_idx, (tk, _) in enumerate(evo_terms):
            evo_mat[r_idx, c_idx] = float(np.mean([e[tk] for e in sub]))
        total_ddg[r_idx] = float(np.mean([e["ddg"] for e in sub]))

    v_lim = 7.4
    im_c = ax_c.imshow(evo_mat, aspect="auto", cmap=EVO_DDG_CMAP, vmin=-v_lim, vmax=v_lim, interpolation="nearest")

    ax_c.set_xticks(np.arange(-0.5, len(evo_terms), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(METHODS_TOP_DOWN), 1), minor=True)
    ax_c.grid(which="minor", color="#FFFFFF", linewidth=1.0)
    ax_c.tick_params(which="minor", bottom=False, left=False)

    for r_idx in range(evo_mat.shape[0]):
        for c_idx in range(evo_mat.shape[1]):
            val = evo_mat[r_idx, c_idx]
            txt_col = "#FFFFFF" if abs(val) >= 3.6 else INK_BLACK
            s = f"{val:+.2f}" if abs(val) >= 0.005 else "0.00"
            ax_c.text(c_idx, r_idx, s, ha="center", va="center", fontsize=5.1, color=txt_col, zorder=6)

    ax_c.set_xticks(np.arange(len(evo_terms)))
    ax_c.set_xticklabels([lbl for _, lbl in evo_terms], fontsize=5.25, linespacing=1.32)
    ax_c.set_yticks(np.arange(len(METHODS_TOP_DOWN)))
    ax_c.set_yticklabels([METHOD_ROW_LABELS[m] for m in METHODS_TOP_DOWN], fontsize=5.35)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.tick_params(axis="both", length=2.8, width=0.65)
    ax_c.set_title("EvoEF2 atomic ΔΔG terms (Mode B)", pad=7)
    add_panel_label(ax_c, "c", x_offset_pt=-40.0, y_offset_pt=10.0)

    cb_c = fig.colorbar(im_c, cax=cax_c, orientation="horizontal")
    cb_c.set_ticks([-6, -3, 0, 3, 6])
    cb_c.ax.tick_params(labelsize=5.1, width=0.60, length=2.4, pad=1.5, direction="out")
    cb_c.set_label("Mean ΔΔG (kcal/mol; <0 stabilizing)", fontsize=5.2, labelpad=1.8)
    cb_c.outline.set_linewidth(0.65)
    cb_c.outline.set_edgecolor(INK_BLACK)

    # =========================================================================
    # PANEL d: Spatial Decoupling min_ca_dist (Mode B, sharp black median tick + IQR)
    # =========================================================================
    ax_d.axvline(8.0, color=INK_BLACK, linewidth=0.85, linestyle="--", zorder=2)

    all_ca_mode_b = [r["best_metrics"]["min_ca_dist"] for r in runs if r["mode"] == "solubility_preserving"]
    max_ca_b = float(max(all_ca_mode_b))
    pct_col_x = max_ca_b + 5.2

    ca_csv_rows = []
    for r_idx, m in enumerate(METHODS_TOP_DOWN):
        vals = np.array(
            [r["best_metrics"]["min_ca_dist"] for r in runs if r["mode"] == "solubility_preserving" and r["method"] == m],
            dtype=float,
        )
        col = METHOD_COLORS[m]
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        pct8 = float(np.mean(vals >= 8.0) * 100.0)
        ca_csv_rows.append([METHOD_LABELS[m], round(float(med), 3), round(float(q25), 3), round(float(q75), 3), round(pct8, 2)])

        # Crisp small scatter points with deterministic symmetric vertical jitter
        sorted_vals = np.sort(vals)
        offsets = ((np.arange(len(sorted_vals)) % 5) - 2.0) * 0.052
        ax_d.scatter(sorted_vals, np.full_like(sorted_vals, r_idx, dtype=float) + offsets,
                     s=4.2, color=col, alpha=0.50, linewidths=0.0, zorder=3)

        # Clean IQR horizontal bar + sharp pure-black vertical median tick (Nature style)
        ax_d.plot([q25, q75], [r_idx, r_idx], color=col, linewidth=2.3, solid_capstyle="butt", zorder=4)
        ax_d.plot([med, med], [r_idx - 0.22, r_idx + 0.22], color=INK_BLACK, linewidth=1.35, solid_capstyle="butt", zorder=5)

        wt = "bold" if r_idx == 0 else "normal"
        ax_d.text(pct_col_x, r_idx, f"{pct8:.0f}%", fontsize=5.2, fontweight=wt, color=INK_BLACK, ha="right", va="center")

    # Aligned pure-black column header directly above % column
    ax_d.text(pct_col_x, -0.78, "≥8 Å", fontsize=5.2, fontweight="bold", color=INK_BLACK, ha="right", va="bottom", clip_on=False)
    ax_d.set_ylim(len(METHODS_TOP_DOWN) - 0.5, -0.5)
    ax_d.set_xlim(3.0, pct_col_x + 1.0)
    ax_d.set_xticks([4, 8, 12, 16, 20])
    ax_d.set_yticks(np.arange(len(METHODS_TOP_DOWN)))
    ax_d.set_yticklabels([])
    ax_d.tick_params(axis="y", length=3.0)
    ax_d.set_xlabel("Min pairwise Cα dist. (Å)")
    ax_d.set_title("Spatial decoupling", loc="left", pad=7)
    add_panel_label(ax_d, "d", x_offset_pt=-10.0, y_offset_pt=10.0)

    # =========================================================================
    # PANEL e: Mode A -> Mode B Surface Hydrophobicity (Uniform Delta Column)
    # =========================================================================
    hydro_csv_rows = []
    delta_col_x = 4.28
    for r_idx, m in enumerate(METHODS_TOP_DOWN):
        h_a = float(np.mean([r["best_metrics"]["hydro_surf"] for r in runs if r["mode"] == "max_stability" and r["method"] == m]))
        h_b = float(np.mean([r["best_metrics"]["hydro_surf"] for r in runs if r["mode"] == "solubility_preserving" and r["method"] == m]))
        delta_h = h_b - h_a
        hydro_csv_rows.append([METHOD_LABELS[m], round(h_a, 4), round(h_b, 4), round(delta_h, 4)])
        col = METHOD_COLORS[m]
        lw = 1.85 if m == "M5_TEH2_Full" else 1.25
        ax_e.plot([h_b, h_a], [r_idx, r_idx], color=col, linewidth=lw, zorder=3)
        ax_e.scatter([h_a], [r_idx], s=21, marker="o", facecolor="#FFFFFF", edgecolor=col, linewidth=1.0, zorder=4)
        ax_e.scatter([h_b], [r_idx], s=24 if m == "M5_TEH2_Full" else 21, marker="o", facecolor=col, edgecolor="#FFFFFF", linewidth=0.4, zorder=5)

        # Uniform right-aligned Delta value on every row (strictly consistent with Panel d)
        wt = "bold" if r_idx == 0 else "normal"
        ax_e.text(delta_col_x, r_idx, f"{delta_h:+.2f}", fontsize=5.2, fontweight=wt, color=INK_BLACK, ha="right", va="center")

    # Aligned pure-black column header directly above Delta column
    ax_e.text(delta_col_x, -0.78, "Δ", fontsize=5.3, fontweight="bold", color=INK_BLACK, ha="right", va="bottom", clip_on=False)

    e_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=INK_BLACK,
               markersize=4.0, markeredgewidth=0.95, label="Mode A"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK_BLACK, markeredgecolor="#FFFFFF",
               markersize=4.2, markeredgewidth=0.4, label="Mode B"),
    ]
    ax_e.legend(handles=e_handles, loc="upper right", bbox_to_anchor=(0.82, 0.99), frameon=False,
                fontsize=5.15, handletextpad=0.3, borderaxespad=0.2)

    ax_e.set_ylim(len(METHODS_TOP_DOWN) - 0.5, -0.5)
    ax_e.set_xlim(-0.22, delta_col_x + 0.16)
    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_yticks(np.arange(len(METHODS_TOP_DOWN)))
    ax_e.set_yticklabels([])
    ax_e.tick_params(axis="y", length=3.0)
    ax_e.set_xlabel("Added surface hydrophobes")
    ax_e.set_title("Surface hydro. (A → B)", loc="left", pad=7)
    add_panel_label(ax_e, "e", x_offset_pt=-10.0, y_offset_pt=10.0)

    # ── Render-Time Panel Alignment Gate (Strict) ────────────────────────────
    out_stem = OUT_DIR / "Fig3_CrossFamily_Budget_Curves"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a_top, ax_b_top, ax_c, ax_d, ax_e],
        panel_ids=["a", "b", "c", "d", "e"],
        row_groups=[["a", "b"], ["c", "d", "e"]],
        exclude_axes=[ax_a_bot, ax_b_bot, cax_c],
        json_out=str(out_stem) + ".alignment.json",
        overlay_svg=str(out_stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    fig.savefig(out_stem.with_suffix(".pdf"), dpi=600)
    fig.savefig(out_stem.with_suffix(".svg"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=600)
    fig.savefig(out_stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    # Export clean Source Data CSVs
    with (OUT_DIR / "Fig3ab_budget_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Mode", "Method", "B8_Mean", "B8_SEM", "B16_Mean", "B16_SEM", "B24_Mean", "B24_SEM"])
        for mode_lbl, st in [("ModeA_MaxStability", stats_a), ("ModeB_SolubilityPreserving", stats_b)]:
            for m in METHODS_TOP_DOWN:
                ms, ss = st[m]
                w.writerow([mode_lbl, METHOD_LABELS[m], *[round(float(x), 4) for pair in zip(ms, ss) for x in pair]])

    with (OUT_DIR / "Fig3cde_physics_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "vdW_Clash", "vdW_Pack", "Hbond", "Electro", "Rotamer", "Total_ddG",
                    "MinCA_Med_A", "MinCA_Q25_A", "MinCA_Q75_A", "Pct_GE_8A", "Hydro_ModeA", "Hydro_ModeB", "Hydro_Delta"])
        for idx, m in enumerate(METHODS_TOP_DOWN):
            w.writerow([
                METHOD_LABELS[m],
                *[round(float(v), 4) for v in evo_mat[idx]],
                round(float(total_ddg[idx]), 4),
                *ca_csv_rows[idx][1:],
                *hydro_csv_rows[idx][1:],
            ])

    print(f"Generated Nature-style broken-y Fig. 3 (v3) in {OUT_DIR}")


if __name__ == "__main__":
    build_fig3_v3()
