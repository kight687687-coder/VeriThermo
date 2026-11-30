import os
"""Generate and strictly audit Fig. 5 (v3, Nature / BiB restrained editorial edition).

4 complementary panels (183 mm x 142 mm = 7.20 in x 5.59 in):
- Panel a (top-left): Offline repair-planner capability progression across 15 unseen folds (240 states):
  Top-1 selection accuracy bars (left y-axis) + mean oracle regret trajectory (right y-axis, cleanly separated)
- Panel b (top-right): Per-family paired reward delta (Hybrid DPO + Safety Guard minus Programmatic TEH 2.0)
  across all 15 unseen protein families exposing OOD tail drops on 1BTL_A and 1RTB_A
- Panel c (bottom-left): PTMUL wet-lab multi-point calibration scatter (n = 188 variants across 5 proteins),
  contrasting the 4 calibrated proteins against the apo-myoglobin (1BVC_A) heme-pocket outlier cluster
- Panel d (bottom-right): 6-row (5 PTMUL proteins + Pooled) x 5-scorer Spearman rho calibration heatmap
  with clean white group splits and transparent blue-white-rose diverging colormap

100% real data from phase4_3_planner_report.json & ptmul_calibration.json; strict pass on all 4 QA gates.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

SKILL_SCRIPTS = Path(r"C:\Users\26518\.gemini\config\plugins\nature-skills\skills\nature-figure\scripts")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
DPO_JSON = ROOT / "results" / "planner_dpo" / "phase4_3_planner_report.json"
PTMUL_JSON = ROOT / "results" / "ptmul_calibration" / "ptmul_calibration.json"
OUT_DIR = ROOT / "论文材料" / "figures_v3"

# Unified Nature / BiB Restrained Palette
INK_BLACK = "#1A1A1A"
INK_MID = "#475569"

HERO_BLUE = "#0072B2"
SKY_BLUE = "#56B4E9"
LIGHT_BLUE = "#9FD0F0"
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
    "legend.fontsize": 5.2,
    "legend.frameon": False,
})

RHO_DIV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "nature_clean_rho_div",
    [
        (0.00, "#C84B59"),
        (0.24, "#DF838E"),
        (0.42, "#F4D2D6"),
        (0.50, "#F8FAFC"),
        (0.58, "#CFE6F6"),
        (0.76, "#5AA8DA"),
        (1.00, "#0072B2"),
    ],
)


def fmt_pdb(code: str) -> str:
    """Format 5-char PDB+chain like 1RTBA -> 1RTB_A."""
    if "_" not in code and len(code) == 5:
        return f"{code[:4]}_{code[4]}"
    return code


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x_offset_pt: float = -28.0,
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


def build_fig5_v3() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dpo = json.loads(DPO_JSON.read_text(encoding="utf-8"))
    ptmul = json.loads(PTMUL_JSON.read_text(encoding="utf-8"))

    # Exact double-column physical canvas: 183 mm x 142 mm (7.20 in x 5.59 in)
    fig = plt.figure(figsize=(7.20, 5.59), dpi=300, facecolor="#FFFFFF")

    # Clean 2x2 grid
    ax_a = fig.add_axes([0.082, 0.575, 0.370, 0.340])
    ax_b = fig.add_axes([0.595, 0.575, 0.370, 0.340])

    ax_c = fig.add_axes([0.082, 0.095, 0.370, 0.335])
    ax_d = fig.add_axes([0.595, 0.095, 0.315, 0.335])
    cax_d = fig.add_axes([0.922, 0.095, 0.014, 0.335])

    # =========================================================================
    # PANEL a: Offline Planner Progression (Top-1 Acc Bars + Separated Regret Curve)
    # =========================================================================
    planner_specs = [
        ("Frozen_Qwen3_1.7B", "Frozen\n1.7B", SLATE_PALE),
        ("Random", "Random", SLATE_LIGHT),
        ("LoRA_SFT_Qwen3_1.7B", "LoRA\nSFT", SLATE_MID),
        ("LoRA_SFT_DPO_Qwen3_1.7B", "SFT +\nDPO", LIGHT_BLUE),
        ("Hybrid_DPO_SafetyGuard", "Hybrid\n+ Guard", SKY_BLUE),
        ("Programmatic_TEH2", "Prog.\nVeriThermo", HERO_BLUE),
    ]
    res = dpo["results"]
    xs = np.arange(len(planner_specs), dtype=float)
    top1s = [res[k]["top1_acc"] * 100.0 for k, _, _ in planner_specs]
    regrets = [res[k]["mean_regret_vs_oracle"] for k, _, _ in planner_specs]
    bar_cols = [c for _, _, c in planner_specs]

    ax_a.bar(xs, top1s, width=0.56, color=bar_cols, edgecolor=INK_BLACK, linewidth=0.65, zorder=3)
    for i, val in enumerate(top1s):
        ax_a.text(xs[i], val + 1.8, f"{val:.1f}", fontsize=5.15,
                  fontweight="bold" if i == 5 else "normal", color=INK_BLACK, ha="center", va="bottom")

    # Twin right y-axis strictly above bar tops so zero crossing occurs
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["bottom"].set_visible(False)
    ax_a2.spines["right"].set_color(ROSE_RED)
    ax_a2.spines["right"].set_linewidth(0.80)
    ax_a2.tick_params(axis="y", colors=ROSE_RED, direction="out", length=3.5, width=0.75, labelsize=5.5)

    ax_a2.plot(xs, regrets, color=ROSE_RED, linewidth=1.45, marker="D", markersize=3.8,
               markerfacecolor=ROSE_RED, markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=5)
    for i, rv in enumerate(regrets):
        dy = 0.75 if i != 1 else 0.70
        ax_a2.text(xs[i], rv + dy, f"{rv:.1f}", fontsize=5.1, color=ROSE_RED,
                   fontweight="bold" if i == 5 else "normal", ha="center", va="bottom")

    ax_a.set_xlim(-0.55, 5.55)
    ax_a.set_ylim(0.0, 92.0)
    ax_a.set_yticks([0, 20, 40, 60])
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl, _ in planner_specs], fontsize=5.2, linespacing=1.24)
    ax_a.get_xticklabels()[-1].set_fontweight("bold")
    ax_a.set_ylabel("Top-1 selection accuracy (%)")

    ax_a2.set_ylim(-5.0, 22.0)
    ax_a2.set_yticks([10, 15, 20])
    ax_a2.set_ylabel("Mean oracle regret (reward units)", color=ROSE_RED, fontsize=6.0, labelpad=4)

    ax_a.set_title("Offline planner progression (N = 15 unseen folds)", pad=7)
    add_panel_label(ax_a, "a", x_offset_pt=-28.0, y_offset_pt=10.0)

    # =========================================================================
    # PANEL b: Per-Family Paired Delta (Hybrid DPO + Guard minus Programmatic TEH 2.0)
    # =========================================================================
    hyb_pm = res["Hybrid_DPO_SafetyGuard"]["protein_means"]
    prg_pm = res["Programmatic_TEH2"]["protein_means"]
    pairs = sorted(
        [(fmt_pdb(p), hyb_pm[p] - prg_pm[p], hyb_pm[p], prg_pm[p]) for p in hyb_pm],
        key=lambda t: t[1],
        reverse=True,
    )
    y_idx = np.arange(len(pairs), dtype=float)
    deltas = np.array([t[1] for t in pairs], dtype=float)
    p_names = [t[0] for t in pairs]

    ax_b.axvline(0.0, color=INK_BLACK, linewidth=0.80, zorder=2)
    bar_c_b = [SKY_BLUE if d >= 0.0 else ROSE_RED for d in deltas]
    ax_b.barh(y_idx, deltas, height=0.64, color=bar_c_b, edgecolor=INK_BLACK, linewidth=0.50, zorder=3)

    # Clean pure-black numeric annotations on extreme positive & negative tails (uniformly outside bar ends)
    for i, d in enumerate(deltas):
        if d >= 3.0:
            ax_b.text(d + 1.0, i, f"{d:+.1f}", fontsize=5.1, color=INK_BLACK, ha="left", va="center")
        elif d <= -6.0:
            ax_b.text(d - 1.0, i, f"{d:+.1f}", fontsize=5.1, fontweight="bold" if d < -10.0 else "normal",
                      color=INK_BLACK, ha="right", va="center")

    ax_b.set_yticks(y_idx)
    ax_b.set_yticklabels(p_names, fontsize=5.15)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-43.5, 16.5)
    ax_b.set_xticks([-40, -30, -20, -10, 0, 10])
    ax_b.set_xlabel("Mean reward difference (Hybrid − Prog., reward units)")
    ax_b.set_title("Per-family competence boundary (Hybrid vs. Prog.)", pad=7)
    add_panel_label(ax_b, "b", x_offset_pt=-42.0, y_offset_pt=10.0)

    # =========================================================================
    # PANEL c: PTMUL Wet-Lab Calibration Scatter (n = 188 variants, 5 proteins)
    # =========================================================================
    recs = ptmul["records"]
    prot_styles = [
        ("2LZMA", "2LZM_A (n=86)", HERO_BLUE, "o", 12, 0.70),
        ("1CSPA", "1CSP_A (n=30)", SKY_BLUE, "s", 13, 0.78),
        ("1BNIA", "1BNI_A (n=28)", SLATE_MID, "D", 12, 0.72),
        ("2RN2A", "2RN2_A (n=18)", SLATE_DARK, "^", 14, 0.80),
        ("1BVCA", "1BVC_A apo-heme (n=26)", ROSE_RED, "v", 15, 0.85),
    ]

    ax_c.axvline(0.0, color=SLATE_PALE, linewidth=0.65, linestyle="--", zorder=1)
    ax_c.axhline(0.0, color=SLATE_PALE, linewidth=0.65, linestyle="--", zorder=1)

    for pk, plbl, col, mk, sz, alp in prot_styles:
        sub = [r for r in recs if r["pdb"] == pk]
        xs_p = np.array([r["exp_ddg_stab"] for r in sub], dtype=float)
        ys_p = np.array([r["tmpnn_add_stab"] for r in sub], dtype=float)
        ax_c.scatter(xs_p, ys_p, s=sz, c=col, marker=mk, alpha=alp, edgecolors="#FFFFFF", linewidths=0.25,
                     label=plbl, zorder=4 if pk == "1BVCA" else 3)

    # Clean OLS fit lines: 4 calibrated proteins (solid deep blue) vs 1BVC_A outlier (dashed rose)
    cal_recs = [r for r in recs if r["pdb"] != "1BVCA"]
    cal_x = np.array([r["exp_ddg_stab"] for r in cal_recs], dtype=float)
    cal_y = np.array([r["tmpnn_add_stab"] for r in cal_recs], dtype=float)
    m_cal, b_cal = np.polyfit(cal_x, cal_y, 1)
    gx_cal = np.linspace(cal_x.min(), cal_x.max(), 100)
    ax_c.plot(gx_cal, m_cal * gx_cal + b_cal, color=HERO_BLUE, linewidth=1.25, linestyle="-", zorder=5)

    bvc_recs = [r for r in recs if r["pdb"] == "1BVCA"]
    bvc_x = np.array([r["exp_ddg_stab"] for r in bvc_recs], dtype=float)
    bvc_y = np.array([r["tmpnn_add_stab"] for r in bvc_recs], dtype=float)
    m_bvc, b_bvc = np.polyfit(bvc_x, bvc_y, 1)
    gx_bvc = np.linspace(bvc_x.min(), bvc_x.max(), 60)
    ax_c.plot(gx_bvc, m_bvc * gx_bvc + b_bvc, color=ROSE_RED, linewidth=1.15, linestyle="--", zorder=5)

    ax_c.set_xlim(-8.2, 5.8)
    ax_c.set_ylim(-7.2, 4.4)
    ax_c.set_xticks([-8, -4, 0, 4])
    ax_c.set_yticks([-6, -3, 0, 3])
    ax_c.set_xlabel("Experimental ΔΔG stabilization (kcal/mol)")
    ax_c.set_ylabel("ThermoMPNN v2 score (kcal/mol)")
    ax_c.set_title("PTMUL wet-lab calibration (n = 188 variants)", pad=7)
    ax_c.legend(loc="upper left", frameon=False, fontsize=5.1, handletextpad=0.3, labelspacing=0.25, borderaxespad=0.3)
    add_panel_label(ax_c, "c", x_offset_pt=-28.0, y_offset_pt=10.0)

    # =========================================================================
    # PANEL d: 5-Protein + Pooled x 5-Scorer Spearman rho Heatmap (PTMUL)
    # =========================================================================
    scorer_specs = [
        ("tmpnn_add_stab", "Thermo\nMPNN"),
        ("mpnn_llr_sum", "Protein\nMPNN"),
        ("tmpnn_d_epi_stab", "TMPNN\n-D"),
        ("evoef2_stab", "EvoEF2"),
        ("old_H_sum", "Legacy\nH"),
    ]
    row_specs = [
        ("2RN2A", "2RN2_A (18)"),
        ("1CSPA", "1CSP_A (30)"),
        ("2LZMA", "2LZM_A (86)"),
        ("1BNIA", "1BNI_A (28)"),
        ("1BVCA", "1BVC_A (26)"),
        ("POOLED", "Pooled (188)"),
    ]
    rho_mat = np.zeros((len(row_specs), len(scorer_specs)), dtype=float)
    for r_idx, (rk, _) in enumerate(row_specs):
        src_dict = ptmul["pooled"] if rk == "POOLED" else ptmul["per_protein"][rk]
        for c_idx, (sk, _) in enumerate(scorer_specs):
            rho_mat[r_idx, c_idx] = float(src_dict[sk]["spearman"])

    im_d = ax_d.imshow(rho_mat, aspect="auto", cmap=RHO_DIV_CMAP, vmin=-0.85, vmax=0.85, interpolation="nearest")

    ax_d.set_xticks(np.arange(-0.5, len(scorer_specs), 1), minor=True)
    ax_d.set_yticks(np.arange(-0.5, len(row_specs), 1), minor=True)
    ax_d.grid(which="minor", color="#FFFFFF", linewidth=1.0)
    ax_d.tick_params(which="minor", bottom=False, left=False)

    # Clean 3 pt pure-white visual separators before 1BVC_A outlier and before Pooled summary row
    ax_d.axhline(3.5, color="#FFFFFF", linewidth=3.0, zorder=5)
    ax_d.axhline(4.5, color="#FFFFFF", linewidth=3.0, zorder=5)

    for r_idx in range(rho_mat.shape[0]):
        for c_idx in range(rho_mat.shape[1]):
            val = rho_mat[r_idx, c_idx]
            txt_col = "#FFFFFF" if abs(val) >= 0.46 else INK_BLACK
            wt = "bold" if (r_idx == 5 or c_idx == 0) else "normal"
            s = f"{val:+.2f}" if abs(val) >= 0.005 else "0.00"
            ax_d.text(c_idx, r_idx, s, ha="center", va="center", fontsize=5.15, fontweight=wt, color=txt_col, zorder=6)

    ax_d.set_xticks(np.arange(len(scorer_specs)))
    ax_d.set_xticklabels([lbl for _, lbl in scorer_specs], fontsize=5.2, linespacing=1.28)
    ax_d.get_xticklabels()[0].set_fontweight("bold")
    ax_d.set_yticks(np.arange(len(row_specs)))
    ax_d.set_yticklabels([lbl for _, lbl in row_specs], fontsize=5.3)
    ax_d.get_yticklabels()[-1].set_fontweight("bold")
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    ax_d.tick_params(axis="both", length=2.8, width=0.65)
    ax_d.set_title("Per-protein wet-lab Spearman ρ", pad=7)
    add_panel_label(ax_d, "d", x_offset_pt=-42.0, y_offset_pt=10.0)

    cb_d = fig.colorbar(im_d, cax=cax_d)
    cb_d.set_ticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    cb_d.ax.tick_params(labelsize=5.15, width=0.65, length=2.8, direction="out")
    cb_d.set_label("Spearman ρ", fontsize=5.5, labelpad=2.5)
    cb_d.outline.set_linewidth(0.70)
    cb_d.outline.set_edgecolor(INK_BLACK)

    # ── Render-Time Panel Alignment Gate (Strict) ────────────────────────────
    out_stem = OUT_DIR / "Fig5_CrossFamily_DPO_Calibration"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        exclude_axes=[ax_a2, cax_d],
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
    with (OUT_DIR / "Fig5ab_dpo_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "name", "metric_1", "metric_2", "metric_3"])
        for k, lbl, _ in planner_specs:
            w.writerow(["planner_summary", lbl.replace("\n", " "), round(res[k]["top1_acc"] * 100.0, 2),
                        round(res[k]["mean_regret_vs_oracle"], 3), round(res[k]["mean_reward"], 3)])
        for pn, dlt, hv, pv in pairs:
            w.writerow(["family_delta", pn, round(dlt, 3), round(hv, 3), round(pv, 3)])

    with (OUT_DIR / "Fig5cd_ptmul_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PDB", "nmut", "exp_ddg_stab", "tmpnn_add_stab", "tmpnn_d_epi_stab", "mpnn_llr_sum", "evoef2_stab"])
        for r in recs:
            w.writerow([fmt_pdb(r["pdb"]), r["nmut"], round(r["exp_ddg_stab"], 4), round(r["tmpnn_add_stab"], 4),
                        round(r["tmpnn_d_epi_stab"], 4), round(r["mpnn_llr_sum"], 4), round(r["evoef2_stab"], 4)])

    print(f"Generated Nature-style Fig. 5 (v3) in {OUT_DIR}")


if __name__ == "__main__":
    build_fig5_v3()
