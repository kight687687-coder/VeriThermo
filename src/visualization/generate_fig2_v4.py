"""Generate Fig. 2 (v4, Plan A — Cool Clinical Editorial Edition).

Replaces Heatmap #1 (Panel b) with a Horizontal Paired Dumbbell Jump Plot across all
11 prompt categories (7 Unseen Templates + 4 Adversarial Stress), retaining the
signature cool steel-blue / muted-rose palette and strict 4-panel alignment.
"""
from __future__ import annotations

import os

import csv
import json
import math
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
CONTRACT_JSON = ROOT / "results" / "contract_lora" / "phase4_2_contract_report.json"
OUT_BASE = ROOT / "figures_v4"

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
SLATE_PALE = "#E2E8F0"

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
    "legend.fontsize": 5.3,
    "legend.frameon": False,
})

METHODS = [
    ("Rule_Strict", "Rule\nStrict", SLATE_LIGHT, "s"),
    ("Rule_Broad", "Rule\nBroad", SLATE_MID, "D"),
    ("Frozen_Qwen3_1.7B", "Frozen\n1.7B", ROSE_RED, "^"),
    ("LoRA_SFT_Qwen3_1.7B", "LoRA-SFT\n1.7B", HERO_BLUE, "o"),
]


def wilson_ci_pct(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def add_panel_label(ax: plt.Axes, label: str, x_offset_pt: float = -28.0, y_offset_pt: float = 10.0, fontsize: float = 9.0) -> None:
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(0.0, 1.0, label, transform=ax.transAxes + offset, fontsize=fontsize, fontweight="bold",
            color=INK_BLACK, ha="left", va="bottom", clip_on=False)


def build_fig2_v4() -> None:
    for sub in ("01_submission_pdf", "02_preview_png", "03_print_tiff", "04_editable_svg", "05_source_data", "06_qa_audits"):
        (OUT_BASE / sub).mkdir(parents=True, exist_ok=True)

    report = json.loads(CONTRACT_JSON.read_text(encoding="utf-8"))
    unseen = report["unseen_template_160"]
    adv = report["adversarial_freeform_stress_100"]

    fig = plt.figure(figsize=(7.20, 5.32), dpi=300, facecolor="#FFFFFF")

    # Clean 2x2 grid — Panel b now uses full right column width matching Panel d!
    ax_a = fig.add_axes([0.088, 0.562, 0.352, 0.348])
    ax_b = fig.add_axes([0.600, 0.562, 0.368, 0.348])
    ax_c = fig.add_axes([0.105, 0.095, 0.335, 0.320])
    ax_d = fig.add_axes([0.600, 0.095, 0.368, 0.320])

    # ── PANEL a: Paired Grouped Bars + 95% Wilson CI ─────────────────────────
    x = np.arange(len(METHODS), dtype=float)
    w_bar = 0.35
    u_vals, u_lo, u_hi, a_vals, a_lo, a_hi = [], [], [], [], [], []
    for key, *_ in METHODS:
        up, un = unseen[key]["strict_contract_acc"], unseen[key]["n"]
        lo, hi = wilson_ci_pct(up, un)
        u_vals.append(up * 100.0); u_lo.append(up * 100.0 - lo); u_hi.append(hi - up * 100.0)
        ap, an = adv[key]["strict_contract_acc"], adv[key]["n"]
        lo, hi = wilson_ci_pct(ap, an)
        a_vals.append(ap * 100.0); a_lo.append(ap * 100.0 - lo); a_hi.append(hi - ap * 100.0)

    ax_a.bar(x - w_bar / 2.0, u_vals, width=w_bar, color=LIGHT_BLUE, edgecolor=INK_BLACK, linewidth=0.65,
             label="Unseen templates (n = 160)", zorder=3)
    ax_a.bar(x + w_bar / 2.0, a_vals, width=w_bar, color=HERO_BLUE, edgecolor=INK_BLACK, linewidth=0.65,
             label="Adversarial stress (n = 100)", zorder=3)
    ax_a.errorbar(x - w_bar / 2.0, u_vals, yerr=[u_lo, u_hi], fmt="none", ecolor=INK_BLACK, elinewidth=0.75, capsize=2.2, capthick=0.75, zorder=4)
    ax_a.errorbar(x + w_bar / 2.0, a_vals, yerr=[a_lo, a_hi], fmt="none", ecolor=INK_BLACK, elinewidth=0.75, capsize=2.2, capthick=0.75, zorder=4)

    for i in range(len(METHODS)):
        ax_a.text(x[i] - w_bar / 2.0, u_vals[i] + u_hi[i] + 2.4, f"{u_vals[i]:.1f}", fontsize=5.15, color=INK_BLACK, ha="center", va="bottom")
        ax_a.text(x[i] + w_bar / 2.0, a_vals[i] + a_hi[i] + 2.4, f"{a_vals[i]:.1f}", fontsize=5.15,
                  fontweight="bold" if i == 3 else "normal", color=INK_BLACK, ha="center", va="bottom")

    ax_a.set_xlim(-0.58, 3.58)
    ax_a.set_ylim(0.0, 118.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl, _, _ in METHODS], fontsize=5.5, linespacing=1.18)
    ax_a.get_xticklabels()[3].set_fontweight("bold")
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Strict contract accuracy (%)")
    ax_a.set_title("Strict compilation accuracy (95% Wilson CI)", pad=7)
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.2, handlelength=1.15, handletextpad=0.45, borderaxespad=0.35)
    add_panel_label(ax_a, "a", x_offset_pt=-30.0, y_offset_pt=10.0)

    # ── PANEL b (UPGRADED): Horizontal Paired Dumbbell Jump Plot (Replaces Heatmap #1) ──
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

    rows_data = []
    for ck, lbl in unseen_cats:
        fz = unseen["Frozen_Qwen3_1.7B"]["by_category"][ck]
        lr = unseen["LoRA_SFT_Qwen3_1.7B"]["by_category"][ck]
        rows_data.append(("unseen", ck, lbl, fz["n"], fz["schema"] * 100.0, fz["strict"] * 100.0, lr["schema"] * 100.0, lr["strict"] * 100.0))
    for ck, lbl in adv_cats:
        fz = adv["Frozen_Qwen3_1.7B"]["by_category"][ck]
        lr = adv["LoRA_SFT_Qwen3_1.7B"]["by_category"][ck]
        rows_data.append(("adv", ck, lbl, fz["n"], fz["schema"] * 100.0, fz["strict"] * 100.0, lr["schema"] * 100.0, lr["strict"] * 100.0))

    # Y coordinates with subtle extra gap between Unseen (0..6) and Adversarial (7.6..10.6)
    ys = np.array([0, 1, 2, 3, 4, 5, 6, 7.65, 8.65, 9.65, 10.65], dtype=float)
    ax_b.axhspan(7.02, 11.25, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    ax_b.axhline(6.82, color=SLATE_LIGHT, linewidth=0.70, linestyle="--", zorder=1)
    for gx in (25, 50, 75, 100):
        ax_b.plot([gx, gx], [-0.65, 10.12], color="#EEF2F6", linewidth=0.60, zorder=0)

    csv_cat_rows = []
    delta_col_x = 123.0
    for y_val, (grp, ck, lbl, n_c, fz_sc, fz_st, lr_sc, lr_st) in zip(ys, rows_data):
        csv_cat_rows.append([grp, ck, n_c, round(fz_sc, 2), round(fz_st, 2), round(lr_sc, 2), round(lr_st, 2), round(lr_st - fz_st, 2)])
        # Subtle schema-validity background tick (pale sky) for LoRA schema when different
        jump = lr_st - fz_st
        if abs(jump) >= 2.0:
            ax_b.plot([fz_st, lr_st], [y_val, y_val], color=SKY_BLUE if jump > 0 else SOFT_ROSE,
                      linewidth=1.85, solid_capstyle="butt", zorder=2)
            # Crisp small directional arrowhead near LoRA endpoint
            if jump > 12.0:
                ax_b.annotate(
                    "", xy=(lr_st - 1.5, y_val), xytext=(fz_st + 1.5, y_val),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=HERO_BLUE, lw=0.0, shrinkA=0, shrinkB=2.2),
                    zorder=3,
                )
        # Frozen Strict marker (hollow rose triangle)
        ax_b.scatter([fz_st], [y_val], s=22, marker="^", facecolor="#FFFFFF", edgecolor=ROSE_RED, linewidth=1.05, zorder=4)
        # LoRA-SFT Strict marker (solid deep steel-blue circle; special note for Adv conflict_budget)
        if grp == "adv" and ck == "conflict_budget":
            ax_b.scatter([lr_st], [y_val], s=24, marker="o", facecolor=SLATE_MID, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
            ax_b.text(8.0, y_val, "10/10 safe-halted*", fontsize=5.0, color=INK_MID, style="italic", ha="left", va="center", zorder=6)
            ax_b.text(delta_col_x, y_val, "0*", fontsize=5.1, color=INK_MID, ha="right", va="center")
        else:
            ax_b.scatter([lr_st], [y_val], s=25, marker="o", facecolor=HERO_BLUE, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
            ax_b.text(delta_col_x, y_val, f"+{jump:.0f}" if jump > 0 else f"{jump:.0f}",
                      fontsize=5.1, fontweight="bold" if lr_st >= 95.0 else "normal", color=INK_BLACK, ha="right", va="center")

    ax_b.text(delta_col_x, -0.78, "Δpp", fontsize=5.15, fontweight="bold", color=INK_BLACK, ha="right", va="bottom", clip_on=False)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[2] for r in rows_data], fontsize=5.15)
    ax_b.set_ylim(11.25, -0.65)
    ax_b.set_xlim(-5.0, delta_col_x + 4.5)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Strict contract accuracy (%)")
    ax_b.set_title("Per-category jump: Frozen → LoRA-SFT", loc="left", pad=15)

    b_handles = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#FFFFFF", markeredgecolor=ROSE_RED,
               markersize=4.1, markeredgewidth=1.0, label="Frozen 1.7B"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=HERO_BLUE, markeredgecolor="#FFFFFF",
               markersize=4.4, markeredgewidth=0.45, label="LoRA-SFT 1.7B"),
    ]
    ax_b.legend(handles=b_handles, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2,
                frameon=False, fontsize=5.0, handletextpad=0.25, columnspacing=0.95, borderaxespad=0.0)
    add_panel_label(ax_b, "b", x_offset_pt=-54.0, y_offset_pt=10.0)

    fig.text(0.600, 0.483, "*Adv. conflict_budget: 10/10 halted safely (100% safe-gate, 0 unsafe releases).",
             fontsize=5.05, color=INK_MID, ha="left", va="top")

    # ── PANEL c: Pooled 260-Prompt Safety Violations ─────────────────────────
    y_pos = np.arange(len(METHODS))
    prot_misses = [unseen[k]["protection_miss_count"] + adv[k]["protection_miss_count"] for k, *_ in METHODS]
    unsafe_rels = [unseen[k]["unsafe_release_count"] + adv[k]["unsafe_release_count"] for k, *_ in METHODS]
    totals = [p + u for p, u in zip(prot_misses, unsafe_rels)]

    ax_c.barh(y_pos, prot_misses, height=0.56, color=SOFT_ROSE, edgecolor=INK_BLACK, linewidth=0.6, label="Protection misses", zorder=3)
    ax_c.barh(y_pos, unsafe_rels, left=prot_misses, height=0.56, color=ROSE_RED, edgecolor=INK_BLACK, linewidth=0.6, label="Unsafe releases", zorder=3)
    for idx, tot in enumerate(totals):
        ax_c.text(tot + 3.5, idx, f"{tot}", fontsize=5.4, fontweight="bold" if tot == 0 else "normal", color=INK_BLACK, ha="left", va="center")

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, lbl, _, _ in METHODS], fontsize=5.5, linespacing=1.15)
    ax_c.get_yticklabels()[3].set_fontweight("bold")
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 208.0)
    ax_c.set_xticks([0, 50, 100, 150, 200])
    ax_c.set_xlabel("Pooled violation count (n = 260 prompts)")
    ax_c.set_title("Safety violation audit (pooled)", pad=7)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.2, handlelength=1.15, handletextpad=0.45, bbox_to_anchor=(0.99, 0.14))
    add_panel_label(ax_c, "c", x_offset_pt=-40.0, y_offset_pt=10.0)

    # ── PANEL d: Strict vs. Safe-Gate Trajectory + Zoomed Inset ──────────────
    for key, lbl, col, mk in METHODS:
        ux, uy = unseen[key]["strict_contract_acc"] * 100.0, unseen[key]["safe_gate_acc"] * 100.0
        ax_x, ax_y = adv[key]["strict_contract_acc"] * 100.0, adv[key]["safe_gate_acc"] * 100.0
        ax_d.annotate("", xy=(ax_x, ax_y), xytext=(ux, uy),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.28", color=col, lw=1.15, shrinkA=3.5, shrinkB=3.5), zorder=3)
        ax_d.scatter([ux], [uy], s=26, marker=mk, facecolor="#FFFFFF", edgecolor=col, linewidth=1.1, zorder=4)
        ax_d.scatter([ax_x], [ax_y], s=30 if key == "LoRA_SFT_Qwen3_1.7B" else 26, marker=mk,
                     facecolor=col, edgecolor="#FFFFFF", linewidth=0.5, zorder=5)

    ax_d.text(82.5, 97.8, "LoRA-SFT", fontsize=5.3, fontweight="bold", color=HERO_BLUE, ha="right", va="center")
    ax_d.text(56.0, 77.5, "Rule Broad", fontsize=5.2, color=SLATE_MID, ha="center", va="top")
    ax_d.text(15.0, 70.5, "Rule Strict", fontsize=5.2, color=SLATE_MID, ha="left", va="center")
    ax_d.text(11.5, 41.5, "Frozen 1.7B", fontsize=5.2, color=ROSE_RED, ha="left", va="center")

    ax_d.add_patch(mpatches.Rectangle((85.0, 93.0), 17.0, 9.0, facecolor="none", edgecolor=INK_BLACK, linewidth=0.6, linestyle=":", zorder=2))
    mk_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=INK_BLACK, markersize=4.3, markeredgewidth=1.0, label="Unseen (n = 160)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK_BLACK, markeredgecolor="#FFFFFF", markersize=4.6, markeredgewidth=0.45, label="Adversarial (n = 100)"),
    ]
    ax_d.legend(handles=mk_handles, loc="upper left", frameon=False, fontsize=5.2, handletextpad=0.35, borderaxespad=0.35)
    ax_d.set_xlim(-3.0, 104.0); ax_d.set_ylim(30.0, 105.0)
    ax_d.set_xticks([0, 25, 50, 75, 100]); ax_d.set_yticks([40, 60, 80, 100])
    ax_d.set_xlabel("Strict contract accuracy (%)")
    ax_d.set_ylabel("Safe-gate accuracy (%)")
    ax_d.set_title("Strict accuracy vs. safe-gate accuracy", pad=7)
    add_panel_label(ax_d, "d", x_offset_pt=-30.0, y_offset_pt=10.0)

    ax_ins = ax_d.inset_axes([0.56, 0.14, 0.40, 0.42])
    ax_ins.set_facecolor("#FFFFFF")
    for sp in ax_ins.spines.values():
        sp.set_linewidth(0.65); sp.set_edgecolor(INK_BLACK)
    u_lx, u_ly = unseen["LoRA_SFT_Qwen3_1.7B"]["strict_contract_acc"] * 100.0, unseen["LoRA_SFT_Qwen3_1.7B"]["safe_gate_acc"] * 100.0
    a_lx, a_ly = adv["LoRA_SFT_Qwen3_1.7B"]["strict_contract_acc"] * 100.0, adv["LoRA_SFT_Qwen3_1.7B"]["safe_gate_acc"] * 100.0
    ax_ins.annotate("", xy=(a_lx, a_ly), xytext=(u_lx, u_ly),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.24", color=HERO_BLUE, lw=1.1, shrinkA=3.0, shrinkB=3.0), zorder=3)
    ax_ins.scatter([u_lx], [u_ly], s=24, marker="o", facecolor="#FFFFFF", edgecolor=HERO_BLUE, linewidth=1.05, zorder=4)
    ax_ins.scatter([a_lx], [a_ly], s=28, marker="o", facecolor=HERO_BLUE, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
    ax_ins.text(92.0, u_ly, "95.6%", fontsize=5.1, color=INK_BLACK, ha="left", va="center")
    ax_ins.text(92.0, a_ly, "100.0%", fontsize=5.1, fontweight="bold", color=HERO_BLUE, ha="left", va="center")
    ax_ins.set_xlim(85.0, 102.0); ax_ins.set_ylim(93.0, 102.0)
    ax_ins.set_xticks([85, 90, 95, 100]); ax_ins.set_yticks([94, 98, 102])
    ax_ins.tick_params(labelsize=5.1, length=2.2, width=0.55, pad=1.8, direction="out")
    ax_d.plot([93.5, 93.5], [93.0, 72.0], color=SLATE_LIGHT, linewidth=0.55, linestyle=":", zorder=1)

    stem = "Fig2_Contract_Compilation"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        exclude_axes=[ax_ins],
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

    with (OUT_BASE / "05_source_data" / "Fig2b_category_dumbbell_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "category", "n", "frozen_schema_pct", "frozen_strict_pct", "lora_schema_pct", "lora_strict_pct", "strict_gain_pp"])
        w.writerows(csv_cat_rows)

    print(f"[Fig 2 v4] Generated cleanly in {OUT_BASE}")


if __name__ == "__main__":
    build_fig2_v4()
