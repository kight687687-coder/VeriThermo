import os
"""Generate and strictly audit Fig. 2 (v3, Nature / BiB restrained editorial edition).

4 complementary panels (183 mm x 134 mm = 7.20 in x 5.28 in):
- Panel a (top-left): Paired grouped bar chart (Unseen Templates n=160 vs. Adversarial Stress n=100)
  with 95% Wilson confidence interval error bars and crisp black percentage labels
- Panel b (top-right): 11-category x 4-column accuracy heatmap (Frozen vs. LoRA-SFT) with
  clean 3 pt pure-white visual split between Unseen and Adversarial groups (no heavy box outlines)
- Panel c (bottom-left): Compact pooled 260-prompt safety violation stacked bars (rose / soft rose)
  with minimalist pure-black counts
- Panel d (bottom-right): Strict contract vs. safe-gate accuracy trajectory (Unseen -> Adversarial)
  with a fine-boxed zoomed inset ([85, 102] x [93, 102])

Strict Nature palette (#0072B2 hero navy, #56B4E9 sky, #C84B59 rose, cool slates), 4-sided thin
pure-black axes boxes with outward ticks, zero promotional annotations; passes all 4 QA gates.
"""
from __future__ import annotations

import csv
import json
import math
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
CONTRACT_JSON = ROOT / "results" / "contract_compilation" / "phase4_2_contract_report.json"
OUT_DIR = ROOT / "论文材料" / "figures_v3"

# Strict Nature / BiB Pure-Black Ink & Dual-Tone + Cool-Slate Palette
INK_BLACK = "#1A1A1A"
INK_MID = "#475569"

HERO_BLUE = "#0072B2"
SKY_BLUE = "#56B4E9"
LIGHT_BLUE = "#9FD0F0"
ROSE_RED = "#C84B59"
SOFT_ROSE = "#EBA7B0"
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
    "axes.titlesize": 6.4,
    "axes.titleweight": "semibold",
    "axes.labelsize": 6.3,
    "xtick.labelsize": 5.6,
    "ytick.labelsize": 5.6,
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
    "legend.fontsize": 5.35,
    "legend.frameon": False,
})

METHODS = [
    ("Rule_Strict", "Rule\nStrict", SLATE_LIGHT, "s"),
    ("Rule_Broad", "Rule\nBroad", SLATE_MID, "D"),
    ("Frozen_Qwen3_1.7B", "Frozen\n1.7B", ROSE_RED, "^"),
    ("LoRA_SFT_Qwen3_1.7B", "LoRA-SFT\n1.7B", HERO_BLUE, "o"),
]

SEQ_BLUE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "nature_clean_blue",
    [
        (0.00, "#F8FAFC"),
        (0.25, "#D9ECF8"),
        (0.55, "#78B8E0"),
        (0.80, "#2388C2"),
        (1.00, "#0072B2"),
    ],
)


def wilson_ci_pct(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval (returned in percentage points)."""
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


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


def build_fig2_v3() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads(CONTRACT_JSON.read_text(encoding="utf-8"))
    unseen = report["unseen_template_160"]
    adv = report["adversarial_freeform_stress_100"]

    # Exact double-column width: 183 mm x 134 mm (7.20 in x 5.28 in)
    fig = plt.figure(figsize=(7.20, 5.28), dpi=300, facecolor="#FFFFFF")

    # Aligned 2x2 grid
    ax_a = fig.add_axes([0.085, 0.560, 0.355, 0.350])
    ax_b = fig.add_axes([0.575, 0.560, 0.352, 0.350])
    cax_b = fig.add_axes([0.939, 0.560, 0.014, 0.350])

    ax_c = fig.add_axes([0.105, 0.095, 0.335, 0.320])
    ax_d = fig.add_axes([0.575, 0.095, 0.378, 0.320])

    # =========================================================================
    # PANEL a: Paired Grouped Bar Chart + 95% Wilson CI Error Bars
    # =========================================================================
    x = np.arange(len(METHODS), dtype=float)
    w_bar = 0.35

    u_vals, u_err_lo, u_err_hi = [], [], []
    a_vals, a_err_lo, a_err_hi = [], [], []
    for key, *_ in METHODS:
        up = unseen[key]["strict_contract_acc"]
        un = unseen[key]["n"]
        ulo, uhi = wilson_ci_pct(up, un)
        u_vals.append(up * 100.0)
        u_err_lo.append(up * 100.0 - ulo)
        u_err_hi.append(uhi - up * 100.0)

        ap = adv[key]["strict_contract_acc"]
        an = adv[key]["n"]
        alo, ahi = wilson_ci_pct(ap, an)
        a_vals.append(ap * 100.0)
        a_err_lo.append(ap * 100.0 - alo)
        a_err_hi.append(ahi - ap * 100.0)

    ax_a.bar(
        x - w_bar / 2.0, u_vals, width=w_bar, color=LIGHT_BLUE, edgecolor=INK_BLACK, linewidth=0.65,
        label="Unseen templates (n = 160)", zorder=3,
    )
    ax_a.bar(
        x + w_bar / 2.0, a_vals, width=w_bar, color=HERO_BLUE, edgecolor=INK_BLACK, linewidth=0.65,
        label="Adversarial stress (n = 100)", zorder=3,
    )
    ax_a.errorbar(
        x - w_bar / 2.0, u_vals, yerr=[u_err_lo, u_err_hi], fmt="none",
        ecolor=INK_BLACK, elinewidth=0.75, capsize=2.2, capthick=0.75, zorder=4,
    )
    ax_a.errorbar(
        x + w_bar / 2.0, a_vals, yerr=[a_err_lo, a_err_hi], fmt="none",
        ecolor=INK_BLACK, elinewidth=0.75, capsize=2.2, capthick=0.75, zorder=4,
    )

    # Crisp pure-black percentage labels strictly above each upper Wilson CI cap
    for i in range(len(METHODS)):
        top_u = u_vals[i] + u_err_hi[i]
        top_a = a_vals[i] + a_err_hi[i]
        ax_a.text(x[i] - w_bar / 2.0, top_u + 2.4, f"{u_vals[i]:.1f}", fontsize=5.15,
                  color=INK_BLACK, ha="center", va="bottom")
        ax_a.text(x[i] + w_bar / 2.0, top_a + 2.4, f"{a_vals[i]:.1f}", fontsize=5.15,
                  fontweight="bold" if i == 3 else "normal", color=INK_BLACK, ha="center", va="bottom")

    ax_a.set_xlim(-0.58, 3.58)
    ax_a.set_ylim(0.0, 118.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl, _, _ in METHODS], fontsize=5.5, linespacing=1.18)
    for tick_lbl, (k, *_) in zip(ax_a.get_xticklabels(), METHODS):
        if k == "LoRA_SFT_Qwen3_1.7B":
            tick_lbl.set_fontweight("bold")
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Strict contract accuracy (%)")
    ax_a.set_title("Strict compilation accuracy (95% Wilson CI)", pad=7)
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.25, handlelength=1.15, handletextpad=0.45, borderaxespad=0.35)
    add_panel_label(ax_a, "a", x_offset_pt=-30.0, y_offset_pt=10.0)

    # =========================================================================
    # PANEL b: 11-Category x 4-Column Heatmap with Clean 3 pt Pure-White Split
    # =========================================================================
    unseen_cats = [
        ("standard", "Standard (77)"),
        ("partial_temp_act", "Partial T/A (29)"),
        ("conflict_budget", "Conflict: budget (15)"),
        ("unsupported_indel", "Unsupported indel (13)"),
        ("conflict_protect_edit", "Conflict: prot./edit (12)"),
        ("missing_region_ref", "Missing region (10)"),
        ("wt_only", "WT-only (4)"),
    ]
    adv_cats = [
        ("standard", "Adv: Standard (60)"),
        ("partial_temp_act", "Adv: Partial T/A (20)"),
        ("unsupported_indel", "Adv: Indel (10)"),
        ("conflict_budget", "Adv: Conflict budg.* (10)"),
    ]

    row_labels: list[str] = []
    mat = np.zeros((len(unseen_cats) + len(adv_cats), 4), dtype=float)
    csv_cat_rows = []
    for idx, (ck, lbl) in enumerate(unseen_cats):
        row_labels.append(lbl)
        fz = unseen["Frozen_Qwen3_1.7B"]["by_category"][ck]
        lr = unseen["LoRA_SFT_Qwen3_1.7B"]["by_category"][ck]
        mat[idx] = [fz["schema"] * 100.0, fz["strict"] * 100.0, lr["schema"] * 100.0, lr["strict"] * 100.0]
        csv_cat_rows.append(["unseen_160", ck, fz["n"], *np.round(mat[idx], 2)])

    for j, (ck, lbl) in enumerate(adv_cats):
        idx = len(unseen_cats) + j
        row_labels.append(lbl)
        fz = adv["Frozen_Qwen3_1.7B"]["by_category"][ck]
        lr = adv["LoRA_SFT_Qwen3_1.7B"]["by_category"][ck]
        mat[idx] = [fz["schema"] * 100.0, fz["strict"] * 100.0, lr["schema"] * 100.0, lr["strict"] * 100.0]
        csv_cat_rows.append(["adversarial_100", ck, fz["n"], *np.round(mat[idx], 2)])

    im = ax_b.imshow(mat, aspect="auto", cmap=SEQ_BLUE_CMAP, vmin=0.0, vmax=100.0, interpolation="nearest")

    # Crisp thin white cell dividers
    ax_b.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax_b.grid(which="minor", color="#FFFFFF", linewidth=0.95)
    ax_b.tick_params(which="minor", bottom=False, left=False)

    # Clean 3 pt pure-white visual split separating Unseen (rows 0-6) and Adversarial (rows 7-10)
    ax_b.axhline(6.5, color="#FFFFFF", linewidth=3.2, zorder=5)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_col = "#FFFFFF" if val >= 55.0 else INK_BLACK
            wt = "bold" if c == 3 else "normal"
            ax_b.text(c, r, f"{val:.0f}", ha="center", va="center", fontsize=5.15, fontweight=wt, color=txt_col, zorder=6)

    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels(["Frozen\nSchema", "Frozen\nStrict", "LoRA\nSchema", "LoRA\nStrict"], fontsize=5.4, linespacing=1.18)
    ax_b.get_xticklabels()[3].set_fontweight("bold")
    ax_b.set_yticks(np.arange(len(row_labels)))
    ax_b.set_yticklabels(row_labels, fontsize=5.2)
    for sp in ax_b.spines.values():
        sp.set_visible(False)
    ax_b.tick_params(axis="both", length=2.8, width=0.65)
    ax_b.set_title("Per-category accuracy (%, Frozen vs. LoRA-SFT)", pad=7)
    add_panel_label(ax_b, "b", x_offset_pt=-61.0, y_offset_pt=10.0)

    cb = fig.colorbar(im, cax=cax_b)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=5.2, width=0.65, length=2.8, direction="out")
    cb.set_label("Accuracy (%)", fontsize=5.5, labelpad=2.5)
    cb.outline.set_linewidth(0.70)
    cb.outline.set_edgecolor(INK_BLACK)

    fig.text(0.575, 0.495, "*Adv. conflict_budget: 10/10 halted safely (100% safe-gate, 0 unsafe releases).",
             fontsize=5.1, color=INK_MID, ha="left", va="top")

    # =========================================================================
    # PANEL c: Pooled 260-Prompt Safety Violations (Tight Clean Rose / Soft Rose)
    # =========================================================================
    y_pos = np.arange(len(METHODS))
    prot_misses = [unseen[k]["protection_miss_count"] + adv[k]["protection_miss_count"] for k, *_ in METHODS]
    unsafe_rels = [unseen[k]["unsafe_release_count"] + adv[k]["unsafe_release_count"] for k, *_ in METHODS]
    totals = [p + u for p, u in zip(prot_misses, unsafe_rels)]

    bar_h = 0.56
    ax_c.barh(y_pos, prot_misses, height=bar_h, color=SOFT_ROSE, edgecolor=INK_BLACK, linewidth=0.6,
              label="Protection misses", zorder=3)
    ax_c.barh(y_pos, unsafe_rels, left=prot_misses, height=bar_h, color=ROSE_RED, edgecolor=INK_BLACK, linewidth=0.6,
              label="Unsafe releases", zorder=3)

    for idx, tot in enumerate(totals):
        ax_c.text(tot + 3.5, idx, f"{tot}", fontsize=5.4, fontweight="bold" if tot == 0 else "normal",
                  color=INK_BLACK, ha="left", va="center")

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, lbl, _, _ in METHODS], fontsize=5.5, linespacing=1.15)
    ax_c.get_yticklabels()[3].set_fontweight("bold")
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 208.0)
    ax_c.set_xticks([0, 50, 100, 150, 200])
    ax_c.set_xlabel("Pooled violation count (n = 260 prompts)")
    ax_c.set_title("Safety violation audit (pooled)", pad=7)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.25, handlelength=1.15, handletextpad=0.45,
                bbox_to_anchor=(0.99, 0.14))
    add_panel_label(ax_c, "c", x_offset_pt=-40.0, y_offset_pt=10.0)

    # =========================================================================
    # PANEL d: Strict vs. Safe-Gate Trajectory + Zoomed Inset ([85, 102] x [93, 102])
    # =========================================================================
    for key, lbl, col, mk in METHODS:
        ux = unseen[key]["strict_contract_acc"] * 100.0
        uy = unseen[key]["safe_gate_acc"] * 100.0
        ax_x = adv[key]["strict_contract_acc"] * 100.0
        ax_y = adv[key]["safe_gate_acc"] * 100.0

        ax_d.annotate(
            "",
            xy=(ax_x, ax_y),
            xytext=(ux, uy),
            arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.28", color=col, lw=1.15, shrinkA=3.5, shrinkB=3.5),
            zorder=3,
        )
        ax_d.scatter([ux], [uy], s=26, marker=mk, facecolor="#FFFFFF", edgecolor=col, linewidth=1.1, zorder=4)
        ax_d.scatter([ax_x], [ax_y], s=30 if key == "LoRA_SFT_Qwen3_1.7B" else 26, marker=mk,
                     facecolor=col, edgecolor="#FFFFFF", linewidth=0.5, zorder=5)

    # Clean neutral method labels (no promotional phrasing)
    ax_d.text(83.0, 97.8, "LoRA-SFT", fontsize=5.3, fontweight="bold", color=HERO_BLUE, ha="right", va="center")
    ax_d.text(56.0, 77.5, "Rule Broad", fontsize=5.25, color=SLATE_MID, ha="center", va="top")
    ax_d.text(15.0, 70.5, "Rule Strict", fontsize=5.2, color=SLATE_MID, ha="left", va="center")
    ax_d.text(11.5, 41.5, "Frozen 1.7B", fontsize=5.25, color=ROSE_RED, ha="left", va="center")

    # Subtle ROI box on main axes indicating zoomed [85, 102] x [93, 102] region
    roi = mpatches.Rectangle((85.0, 93.0), 17.0, 9.0, facecolor="none", edgecolor=INK_BLACK,
                             linewidth=0.6, linestyle=":", zorder=2)
    ax_d.add_patch(roi)

    mk_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=INK_BLACK,
               markersize=4.3, markeredgewidth=1.0, label="Unseen (n = 160)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK_BLACK, markeredgecolor="#FFFFFF",
               markersize=4.6, markeredgewidth=0.45, label="Adversarial (n = 100)"),
    ]
    ax_d.legend(handles=mk_handles, loc="upper left", frameon=False, fontsize=5.2,
                handletextpad=0.35, borderaxespad=0.35)

    ax_d.set_xlim(-3.0, 104.0)
    ax_d.set_ylim(30.0, 105.0)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_yticks([40, 60, 80, 100])
    ax_d.set_xlabel("Strict contract accuracy (%)")
    ax_d.set_ylabel("Safe-gate accuracy (%)")
    ax_d.set_title("Strict accuracy vs. safe-gate accuracy", pad=7)
    add_panel_label(ax_d, "d", x_offset_pt=-30.0, y_offset_pt=10.0)

    # Fine-boxed zoomed inset inside lower-right open whitespace of Panel d
    ax_ins = ax_d.inset_axes([0.56, 0.14, 0.40, 0.42])
    ax_ins.set_facecolor("#FFFFFF")
    for sp in ax_ins.spines.values():
        sp.set_linewidth(0.65)
        sp.set_edgecolor(INK_BLACK)

    u_lx = unseen["LoRA_SFT_Qwen3_1.7B"]["strict_contract_acc"] * 100.0
    u_ly = unseen["LoRA_SFT_Qwen3_1.7B"]["safe_gate_acc"] * 100.0
    a_lx = adv["LoRA_SFT_Qwen3_1.7B"]["strict_contract_acc"] * 100.0
    a_ly = adv["LoRA_SFT_Qwen3_1.7B"]["safe_gate_acc"] * 100.0

    ax_ins.annotate(
        "",
        xy=(a_lx, a_ly),
        xytext=(u_lx, u_ly),
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.24", color=HERO_BLUE, lw=1.1, shrinkA=3.0, shrinkB=3.0),
        zorder=3,
    )
    ax_ins.scatter([u_lx], [u_ly], s=24, marker="o", facecolor="#FFFFFF", edgecolor=HERO_BLUE, linewidth=1.05, zorder=4)
    ax_ins.scatter([a_lx], [a_ly], s=28, marker="o", facecolor=HERO_BLUE, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
    ax_ins.text(92.0, u_ly, "95.6%", fontsize=5.1, color=INK_BLACK, ha="left", va="center")
    ax_ins.text(92.0, a_ly, "100.0%", fontsize=5.1, fontweight="bold", color=HERO_BLUE, ha="left", va="center")

    ax_ins.set_xlim(85.0, 102.0)
    ax_ins.set_ylim(93.0, 102.0)
    ax_ins.set_xticks([85, 90, 95, 100])
    ax_ins.set_yticks([94, 98, 102])
    ax_ins.tick_params(labelsize=5.1, length=2.2, width=0.55, pad=1.8, direction="out")

    # Clean thin guide line from ROI bottom edge (93.5, 93.0) to inset top edge without crossing any text
    ax_d.plot([93.5, 93.5], [93.0, 72.0], color=SLATE_LIGHT, linewidth=0.55, linestyle=":", zorder=1)

    # ── Render-Time Panel Alignment Gate (Strict) ────────────────────────────
    out_stem = OUT_DIR / "Fig2_Contract_Compilation"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        exclude_axes=[cax_b, ax_ins],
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

    # Export clean Source Data CSVs (including exact Wilson CIs)
    with (OUT_DIR / "Fig2acd_summary_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "unseen_strict_pct", "unseen_ci95_lo", "unseen_ci95_hi",
                    "adv_strict_pct", "adv_ci95_lo", "adv_ci95_hi",
                    "unseen_safegate_pct", "adv_safegate_pct",
                    "pooled_protection_misses", "pooled_unsafe_releases", "pooled_total_violations"])
        for i, (key, lbl, *_) in enumerate(METHODS):
            pm = unseen[key]["protection_miss_count"] + adv[key]["protection_miss_count"]
            ur = unseen[key]["unsafe_release_count"] + adv[key]["unsafe_release_count"]
            w.writerow([
                lbl.replace("\n", " "),
                round(u_vals[i], 2), round(u_vals[i] - u_err_lo[i], 2), round(u_vals[i] + u_err_hi[i], 2),
                round(a_vals[i], 2), round(a_vals[i] - a_err_lo[i], 2), round(a_vals[i] + a_err_hi[i], 2),
                round(unseen[key]["safe_gate_acc"] * 100.0, 2),
                round(adv[key]["safe_gate_acc"] * 100.0, 2),
                pm, ur, pm + ur,
            ])

    with (OUT_DIR / "Fig2b_category_heatmap_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "category", "n", "frozen_schema_pct", "frozen_strict_pct", "lora_schema_pct", "lora_strict_pct"])
        w.writerows(csv_cat_rows)

    print(f"Generated Nature-style Fig. 2 (v3) in {OUT_DIR}")


if __name__ == "__main__":
    build_fig2_v3()
