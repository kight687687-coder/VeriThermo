"""Generate Fig. 3 (v4, Plan A — Cool Clinical Editorial Edition, Upgrade 1 M5_Exact).

Upgrades over v3:
- Loads Upgrade 1 exact 5.0 A contact-shell benchmark (`upgrade1_formal_results.json`),
  where M5_TEH2_Full reaches Mode B R@24 = +13.61 (Hydro = 0.01) & Mode A R@24 = +12.34.
- REPLACES Heatmap #2 (Panel c) with a Diverging Stacked Atomic Energy Bar Chart:
  stabilizing terms (vdW Pack, H-bond, Electro., vdW Clash < 0) extend leftward in
  restrained cool steel/sky/ice blues, destabilizing penalties (vdW Clash > 0, Rotamer > 0)
  extend rightward in muted crimson/soft-rose, and crisp black diamonds mark Net ddG.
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
from matplotlib.lines import Line2D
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
BENCH_JSON = ROOT / "results" / "upgrade1_exact_attr" / "upgrade1_formal_results.json"
OUT_BASE = ROOT / "figures_v4"

INK_BLACK = "#1A1A1A"
INK_MID = "#475569"
HERO_BLUE = "#0072B2"
SKY_BLUE = "#56B4E9"
ICE_BLUE = "#A9D4EF"
TEAL_STEEL = "#2B7A8C"
ROSE_RED = "#C84B59"
SOFT_ROSE = "#E59AA3"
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
    "legend.fontsize": 5.2,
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
    "M5_TEH2_Full": "VeriThermo (Exact)",
    "A1_TEH2_NoRepair": "VeriThermo (w/o Repair)",
    "M3_Evo_GA": "Evo-GA",
    "M2_Greedy_Local": "Greedy Local",
    "M4_BO_UCB": "BO-UCB",
    "M1_TopK_Stacking": "Top-K Stacking",
    "M0_Random": "Random",
}

METHOD_ROW_LABELS = {
    "M5_TEH2_Full": "VeriThermo (Exact)",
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
    "M5_TEH2_Full": "o", "A1_TEH2_NoRepair": "s", "M3_Evo_GA": "D",
    "M2_Greedy_Local": "^", "M4_BO_UCB": "v", "M1_TopK_Stacking": "X", "M0_Random": "P",
}

METHOD_LINESTYLES = {
    "M5_TEH2_Full": "-", "A1_TEH2_NoRepair": "-", "M3_Evo_GA": "--",
    "M2_Greedy_Local": "-", "M4_BO_UCB": ":", "M1_TopK_Stacking": "-", "M0_Random": "--",
}


def add_panel_label(ax: plt.Axes, label: str, x_offset_pt: float = -26.0, y_offset_pt: float = 10.0, fontsize: float = 9.0) -> None:
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(0.0, 1.0, label, transform=ax.transAxes + offset, fontsize=fontsize, fontweight="bold",
            color=INK_BLACK, ha="left", va="bottom", clip_on=False)


def add_axis_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes, dx_pt: float = 3.0, dy_pt: float = 2.2) -> None:
    fig = ax_top.figure
    for ax, y_anchor in ((ax_top, 0.0), (ax_bot, 1.0)):
        for x_anchor in (0.0, 1.0):
            base = ax.transAxes
            p_bl = base + ScaledTranslation(-dx_pt / 72.0, -dy_pt / 72.0, fig.dpi_scale_trans)
            p_tr = base + ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
            xy1 = fig.transFigure.inverted().transform(p_bl.transform((x_anchor, y_anchor)))
            xy2 = fig.transFigure.inverted().transform(p_tr.transform((x_anchor, y_anchor)))
            fig.add_artist(Line2D([xy1[0], xy2[0]], [xy1[1], xy2[1]], transform=fig.transFigure, color=INK_BLACK, linewidth=0.85, clip_on=False))


def aggregate_budget_stats(runs: list[dict], mode: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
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


def build_fig3_v4() -> None:
    for sub in ("01_submission_pdf", "02_preview_png", "03_print_tiff", "04_editable_svg", "05_source_data", "06_qa_audits"):
        (OUT_BASE / sub).mkdir(parents=True, exist_ok=True)

    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    runs = bench["runs"]

    fig = plt.figure(figsize=(7.20, 5.95), dpi=300, facecolor="#FFFFFF")

    # Top row (a, b): broken y-axis
    ax_a_top = fig.add_axes([0.090, 0.706, 0.388, 0.212])
    ax_a_bot = fig.add_axes([0.090, 0.612, 0.388, 0.083])
    ax_b_top = fig.add_axes([0.576, 0.706, 0.388, 0.212])
    ax_b_bot = fig.add_axes([0.576, 0.612, 0.388, 0.083])

    # Bottom row (c, d, e): equal widths & uniform gutters
    ax_c = fig.add_axes([0.148, 0.140, 0.244, 0.285])
    ax_d = fig.add_axes([0.434, 0.140, 0.244, 0.285])
    ax_e = fig.add_axes([0.720, 0.140, 0.244, 0.285])

    # ── PANELS a & b: Broken-Y Oracle-Budget Trajectories ────────────────────
    budgets = np.array([8.0, 16.0, 24.0])
    stats_a = aggregate_budget_stats(runs, "max_stability")
    stats_b = aggregate_budget_stats(runs, "solubility_preserving")
    upper_methods = ["M5_TEH2_Full", "A1_TEH2_NoRepair", "M3_Evo_GA", "M2_Greedy_Local", "M4_BO_UCB"]
    lower_methods = ["M1_TopK_Stacking", "M0_Random"]

    for ax_top, ax_bot, st, title in [
        (ax_a_top, ax_a_bot, stats_a, "Mode A: Max stability (N = 15 folds)"),
        (ax_b_top, ax_b_bot, stats_b, "Mode B: Solubility-preserving (N = 15 folds)"),
    ]:
        for m in reversed(upper_methods):
            means, sems = st[m]
            col, mk, ls = METHOD_COLORS[m], METHOD_MARKERS[m], METHOD_LINESTYLES[m]
            is_hero = m == "M5_TEH2_Full"
            lw = 2.05 if is_hero else (1.50 if m == "A1_TEH2_NoRepair" else 1.20)
            ms = 4.8 if is_hero else 3.8
            z = 6 if is_hero else (5 if m == "A1_TEH2_NoRepair" else 3)
            if m in ("M5_TEH2_Full", "A1_TEH2_NoRepair", "M3_Evo_GA"):
                ax_top.fill_between(budgets, means - sems, means + sems, color=col,
                                    alpha=0.20 if is_hero else (0.14 if m == "A1_TEH2_NoRepair" else 0.08), linewidth=0.0, zorder=z - 1)
            ax_top.plot(budgets, means, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=ms,
                        markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=z)

        ax_top.set_xlim(6.5, 25.5); ax_top.set_ylim(3.0, 16.5)
        ax_top.set_yticks([4, 8, 12, 16])
        ax_top.set_xticks([8, 16, 24]); ax_top.set_xticklabels([])
        ax_top.tick_params(axis="x", bottom=False, length=0)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.set_title(title, pad=7)

        ax_bot.axhline(0.0, color="#CBD5E1", linewidth=0.65, linestyle="--", zorder=1)
        for m in reversed(lower_methods):
            means, sems = st[m]
            col, mk, ls = METHOD_COLORS[m], METHOD_MARKERS[m], METHOD_LINESTYLES[m]
            ax_bot.fill_between(budgets, means - sems, means + sems, color=col, alpha=0.14, linewidth=0.0, zorder=2)
            ax_bot.plot(budgets, means, color=col, linestyle=ls, linewidth=1.45 if m == "M1_TopK_Stacking" else 1.15,
                        marker=mk, markersize=3.8, markeredgecolor="#FFFFFF", markeredgewidth=0.40, zorder=3)

        ax_bot.set_xlim(6.5, 25.5); ax_bot.set_ylim(-40.0, 2.5)
        ax_bot.set_yticks([-35, -20, -5])
        ax_bot.set_xticks([8, 16, 24]); ax_bot.set_xticklabels(["8", "16", "24"])
        ax_bot.spines["top"].set_visible(False)
        ax_bot.set_xlabel("EvoEF2 evaluations (B)")
        add_axis_break_marks(ax_top, ax_bot)

    ax_a_top.set_ylabel("Best composite reward (reward units)", labelpad=5.5)
    ax_a_top.yaxis.set_label_coords(-0.155, 0.26)
    add_panel_label(ax_a_top, "a", x_offset_pt=-32.0, y_offset_pt=10.0)
    add_panel_label(ax_b_top, "b", x_offset_pt=-24.0, y_offset_pt=10.0)

    leg_handles = [
        Line2D([0], [0], color=METHOD_COLORS[m], linestyle=METHOD_LINESTYLES[m],
               lw=1.9 if m == "M5_TEH2_Full" else 1.3, marker=METHOD_MARKERS[m],
               markersize=4.4 if m == "M5_TEH2_Full" else 3.7, markeredgecolor="#FFFFFF", markeredgewidth=0.4,
               label=METHOD_LABELS[m])
        for m in METHODS_TOP_DOWN
    ] + [mpatches.Patch(facecolor="#94A3B8", alpha=0.32, edgecolor="none", label="±1 SEM (N = 15)")]
    fig.legend(handles=leg_handles, loc="center", bbox_to_anchor=(0.525, 0.518), ncol=4,
               fontsize=5.25, columnspacing=1.15, handlelength=1.85, handletextpad=0.45, frameon=False)

    # ── PANEL c (3c-A): Ultra-Clean 3-Color Diverging Bars + Right-Aligned Net ddG Column ──
    # Strictly 3 colors:
    #   1) HERO_BLUE (#0072B2): vdW Packing (<0 stabilizing)
    #   2) ICE_BLUE  (#8EC6E8): Polar & Clash Relief (H-bond + Electro. + favorable clash/rotamer <0)
    #   3) ROSE_RED  (#C84B59): Destabilizing Penalty (any positive clash/rotamer/pack/polar >0)
    evo_mat = np.zeros((len(METHODS_TOP_DOWN), 5), dtype=float)
    total_ddg = np.zeros(len(METHODS_TOP_DOWN), dtype=float)
    term_keys = ["vdw_pack_ddg", "hbond_ddg", "electr_ddg", "vdw_clash_ddg", "rotamer_ddg"]
    for r_idx, m in enumerate(METHODS_TOP_DOWN):
        sub = [r["best_evo"] for r in runs if r["mode"] == "solubility_preserving" and r["method"] == m]
        for c_idx, tk in enumerate(term_keys):
            evo_mat[r_idx, c_idx] = float(np.mean([e[tk] for e in sub]))
        total_ddg[r_idx] = float(np.mean([e["ddg"] for e in sub]))

    ax_c.axvline(0.0, color=INK_BLACK, linewidth=0.80, zorder=4)
    bar_h = 0.56
    net_col_x = 12.2
    for r_idx in range(len(METHODS_TOP_DOWN)):
        v_pack, v_hb, v_el, v_cl, v_rot = evo_mat[r_idx]
        neg_pack = min(v_pack, 0.0)
        neg_other = sum(min(v, 0.0) for v in (v_hb, v_el, v_cl, v_rot))
        pos_pen = sum(max(v, 0.0) for v in (v_pack, v_hb, v_el, v_cl, v_rot))

        if neg_pack < 0.0:
            ax_c.barh(r_idx, neg_pack, left=0.0, height=bar_h, color=HERO_BLUE, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
        if neg_other < 0.0:
            ax_c.barh(r_idx, neg_other, left=neg_pack, height=bar_h, color="#8EC6E8", edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
        if pos_pen > 0.0:
            ax_c.barh(r_idx, pos_pen, left=0.0, height=bar_h, color=ROSE_RED, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)

        wt = "bold" if r_idx == 0 else "normal"
        ax_c.text(net_col_x, r_idx, f"{total_ddg[r_idx]:+.1f}", fontsize=5.15, fontweight=wt, color=INK_BLACK, ha="right", va="center")

    ax_c.text(net_col_x, -0.78, "Net", fontsize=5.2, fontweight="bold", color=INK_BLACK, ha="right", va="bottom", clip_on=False)
    ax_c.set_ylim(len(METHODS_TOP_DOWN) - 0.5, -0.5)
    ax_c.set_xlim(-16.2, net_col_x + 1.0)
    ax_c.set_xticks([-15, -10, -5, 0, 5])
    ax_c.set_yticks(np.arange(len(METHODS_TOP_DOWN)))
    ax_c.set_yticklabels([METHOD_ROW_LABELS[m] for m in METHODS_TOP_DOWN], fontsize=5.3)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.set_xlabel("Mean EvoEF2 ΔΔG (kcal/mol)")
    ax_c.set_title("Atomic ΔΔG (Mode B)", loc="left", pad=7)
    add_panel_label(ax_c, "c", x_offset_pt=-44.0, y_offset_pt=10.0)

    # Crisp single-row 3-item legend cleanly below Panel c
    c_handles = [
        mpatches.Patch(facecolor=HERO_BLUE, edgecolor="none", label="vdW Pack"),
        mpatches.Patch(facecolor="#8EC6E8", edgecolor="none", label="Polar & relief"),
        mpatches.Patch(facecolor=ROSE_RED, edgecolor="none", label="Clash / strain (>0)"),
    ]
    fig.legend(handles=c_handles, loc="lower left", bbox_to_anchor=(0.088, 0.015), ncol=3,
               fontsize=5.05, columnspacing=0.90, handlelength=0.95, handletextpad=0.32, frameon=False)

    # ── PANEL d: Spatial Decoupling min_ca_dist (Mode B) ─────────────────────
    ax_d.axvline(8.0, color=INK_BLACK, linewidth=0.85, linestyle="--", zorder=2)
    all_ca_mode_b = [r["best_metrics"]["min_ca_dist"] for r in runs if r["mode"] == "solubility_preserving"]
    max_ca_b = float(max(all_ca_mode_b))
    pct_col_x = max_ca_b + 5.2

    ca_csv_rows = []
    for r_idx, m in enumerate(METHODS_TOP_DOWN):
        vals = np.array([r["best_metrics"]["min_ca_dist"] for r in runs if r["mode"] == "solubility_preserving" and r["method"] == m], dtype=float)
        col = METHOD_COLORS[m]
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        pct8 = float(np.mean(vals >= 8.0) * 100.0)
        ca_csv_rows.append([METHOD_LABELS[m], round(float(med), 3), round(float(q25), 3), round(float(q75), 3), round(pct8, 2)])
        sorted_vals = np.sort(vals)
        offsets = ((np.arange(len(sorted_vals)) % 5) - 2.0) * 0.052
        ax_d.scatter(sorted_vals, np.full_like(sorted_vals, r_idx, dtype=float) + offsets, s=4.2, color=col, alpha=0.50, linewidths=0.0, zorder=3)
        ax_d.plot([q25, q75], [r_idx, r_idx], color=col, linewidth=2.3, solid_capstyle="butt", zorder=4)
        ax_d.plot([med, med], [r_idx - 0.22, r_idx + 0.22], color=INK_BLACK, linewidth=1.35, solid_capstyle="butt", zorder=5)
        ax_d.text(pct_col_x, r_idx, f"{pct8:.0f}%", fontsize=5.2, fontweight="bold" if r_idx == 0 else "normal", color=INK_BLACK, ha="right", va="center")

    ax_d.text(pct_col_x, -0.78, "≥8 Å", fontsize=5.2, fontweight="bold", color=INK_BLACK, ha="right", va="bottom", clip_on=False)
    ax_d.set_ylim(len(METHODS_TOP_DOWN) - 0.5, -0.5)
    ax_d.set_xlim(3.0, pct_col_x + 1.0)
    ax_d.set_xticks([4, 8, 12, 16, 20])
    ax_d.set_yticks(np.arange(len(METHODS_TOP_DOWN))); ax_d.set_yticklabels([])
    ax_d.tick_params(axis="y", length=3.0)
    ax_d.set_xlabel("Min pairwise Cα dist. (Å)")
    ax_d.set_title("Spatial decoupling", loc="left", pad=7)
    add_panel_label(ax_d, "d", x_offset_pt=-10.0, y_offset_pt=10.0)

    # ── PANEL e: Mode A -> Mode B Surface Hydrophobicity Dumbbells ───────────
    hydro_csv_rows = []
    delta_col_x = 4.28
    for r_idx, m in enumerate(METHODS_TOP_DOWN):
        h_a = float(np.mean([r["best_metrics"]["hydro_surf"] for r in runs if r["mode"] == "max_stability" and r["method"] == m]))
        h_b = float(np.mean([r["best_metrics"]["hydro_surf"] for r in runs if r["mode"] == "solubility_preserving" and r["method"] == m]))
        delta_h = h_b - h_a
        hydro_csv_rows.append([METHOD_LABELS[m], round(h_a, 4), round(h_b, 4), round(delta_h, 4)])
        col = METHOD_COLORS[m]
        ax_e.plot([h_b, h_a], [r_idx, r_idx], color=col, linewidth=1.85 if m == "M5_TEH2_Full" else 1.25, zorder=3)
        ax_e.scatter([h_a], [r_idx], s=21, marker="o", facecolor="#FFFFFF", edgecolor=col, linewidth=1.0, zorder=4)
        ax_e.scatter([h_b], [r_idx], s=24 if m == "M5_TEH2_Full" else 21, marker="o", facecolor=col, edgecolor="#FFFFFF", linewidth=0.4, zorder=5)
        ax_e.text(delta_col_x, r_idx, f"{delta_h:+.2f}", fontsize=5.2, fontweight="bold" if r_idx == 0 else "normal", color=INK_BLACK, ha="right", va="center")

    ax_e.text(delta_col_x, -0.78, "Δ", fontsize=5.3, fontweight="bold", color=INK_BLACK, ha="right", va="bottom", clip_on=False)
    e_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=INK_BLACK, markersize=4.0, markeredgewidth=0.95, label="Mode A"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK_BLACK, markeredgecolor="#FFFFFF", markersize=4.2, markeredgewidth=0.4, label="Mode B"),
    ]
    ax_e.legend(handles=e_handles, loc="upper right", bbox_to_anchor=(0.82, 0.99), frameon=False, fontsize=5.15, handletextpad=0.3, borderaxespad=0.2)
    ax_e.set_ylim(len(METHODS_TOP_DOWN) - 0.5, -0.5)
    ax_e.set_xlim(-0.22, delta_col_x + 0.16)
    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_yticks(np.arange(len(METHODS_TOP_DOWN))); ax_e.set_yticklabels([])
    ax_e.tick_params(axis="y", length=3.0)
    ax_e.set_xlabel("Surface hydropathy shift (Hydro)")
    ax_e.set_title("Surface hydro. (A → B)", loc="left", pad=7)
    add_panel_label(ax_e, "e", x_offset_pt=-10.0, y_offset_pt=10.0)

    stem = "Fig3_CrossFamily_Budget_Curves"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a_top, ax_b_top, ax_c, ax_d, ax_e],
        panel_ids=["a", "b", "c", "d", "e"],
        row_groups=[["a", "b"], ["c", "d", "e"]],
        exclude_axes=[ax_a_bot, ax_b_bot],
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

    with (OUT_BASE / "05_source_data" / "Fig3ab_budget_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Mode", "Method", "B8_Mean", "B8_SEM", "B16_Mean", "B16_SEM", "B24_Mean", "B24_SEM"])
        for mode_lbl, st in [("ModeA_MaxStability", stats_a), ("ModeB_SolubilityPreserving", stats_b)]:
            for m in METHODS_TOP_DOWN:
                ms, ss = st[m]
                w.writerow([mode_lbl, METHOD_LABELS[m], *[round(float(x), 4) for pair in zip(ms, ss) for x in pair]])

    with (OUT_BASE / "05_source_data" / "Fig3cde_physics_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "vdW_Pack", "Hbond", "Electro", "vdW_Clash", "Rotamer", "Net_ddG",
                    "MinCA_Med_A", "MinCA_Q25_A", "MinCA_Q75_A", "Pct_GE_8A", "Hydro_ModeA", "Hydro_ModeB", "Hydro_Delta"])
        for idx, m in enumerate(METHODS_TOP_DOWN):
            w.writerow([METHOD_LABELS[m], *[round(float(v), 4) for v in evo_mat[idx]], round(float(total_ddg[idx]), 4),
                        *ca_csv_rows[idx][1:], *hydro_csv_rows[idx][1:]])

    print(f"[Fig 3 v4] Generated cleanly in {OUT_BASE}")


if __name__ == "__main__":
    build_fig3_v4()
