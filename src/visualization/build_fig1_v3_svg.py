"""Build Redesigned Fig. 1 (v3, Motif-FPD / Nature / BiB editorial layout).

Architecture:
- Pure white canvas (#FFFFFF), 183.0 mm x 156.0 mm (518.74 x 442.20 pt).
- Top Input Bar (~94% width): bilingual prompt with bolded constraints, WT.pdb colorful
  icon, and overlapping minimalist flat scholar avatar (transparent PNG) at bottom-left.
- Left Column (~36% width): 3 vertical method stages connected by wide soft pastel block
  arrows (#E8C4CC rose, #F2D7B6 peach):
    1. NL Contract Compiler (#3A7CA5 / #F3F9FC): LoRA-SFT Qwen3-1.7B + Safety Compiler
    2. 3D Physics-Attributed Repair Core (#C87584 / #FDF5F6): Epistasis-Safe Seeding,
       EvoEF2 Oracle, 3D Attribution Repair + closed-loop Rounds 2-6 arc
    3. Blind Audit & 3D Check (#C49B3E / #FEFBF0): ESM-2 Blind Audit + blue infinity ESMFold v1
- Right Column (~57% width): 3 pure-white (#FFFFFF) artifact boxes 1:1 aligned via crisp
  thin black horizontal arrows, linked top-to-bottom via thin black vertical arrows, each
  carrying a Motif-FPD signature overlapping rounded top-left Header Tab:
    1. Compiled Contract (#94AE96): unboxed high-contrast 6-key intent_ir.json, 1D sequence
       lock bar, bold black "90.0% pass · 0 violations", thin coral Fail-Closed HALT branch
    2. 3D Microenvironments & Repair (#93979B): large unboxed ChimeraX 1CA2_A 3D render +
       compact single-row color dots; right half = Motif-FPD curved macaron pastel amino-acid
       bead chain illustrating "lock 3 safe sites (S1-S3), replace 1 culprit (S4 -> S4' OK)"
    3. 3D Structure Validation (#93979B): large unboxed ChimeraX 1PIN_A 3D superposition +
       pure-black high-contrast academic results (75.6% Mode B, 15/15 < 1.5 A, Never queried)
- Bottom subtle footnote: Offline DPO probe (outside search loop).
- Colorful inline Iconify flat-color-icons SVGs (zero monochrome SaaS outline icons, zero
  colored pill badges, zero nested UI cards).
- Exports editable SVG, vector PDF, 600 DPI PNG (4326 x 3688 px >= 3200 px), and TIFF.
"""
from __future__ import annotations

import base64
import math
import re
from pathlib import Path
from xml.sax.saxutils import escape

# ── Asset Paths ──────────────────────────────────────────────────────────────
OUT_DIR = Path(r"d:\lunwen\第三篇\论文材料\figures_v3")
OUT_SVG = OUT_DIR / "Fig1_Framework_Architecture.svg"
OUT_PDF = OUT_DIR / "Fig1_Framework_Architecture.pdf"
OUT_PNG = OUT_DIR / "Fig1_Framework_Architecture.png"
OUT_TIFF = OUT_DIR / "Fig1_Framework_Architecture.tiff"

RAW_ASSETS = OUT_DIR / "07_raw_assets"
CA2_PNG = RAW_ASSETS / "chimerax_1ca2" / "1CA2_A_microenv_transparent.png"
PIN1_PNG = RAW_ASSETS / "chimerax_1pin" / "1PIN_A_superposition_transparent.png"
ICONS_DIR = RAW_ASSETS / "icons_color"
AVATAR_PNG = ICONS_DIR / "scholar_avatar_transparent.png"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

# Exact Nature / BiB double-column width (183 mm) with Motif-FPD vertical balance
W_MM, H_MM = 183.0, 156.0
W_PT = W_MM * 72.0 / 25.4   # 518.740 pt
H_PT = H_MM * 72.0 / 25.4   # 442.205 pt

# High-contrast print typography (all installed locally: Arial, Noto Sans SC, Microsoft YaHei, Consolas)
FONT_SANS = "'Helvetica Neue', Arial, 'Source Sans 3', 'Noto Sans SC', 'Microsoft YaHei', sans-serif"
FONT_MONO = "'JetBrains Mono', Consolas, 'DejaVu Sans Mono', monospace"

# Print-grade High-Contrast Ink & Motif-FPD Soft Academic Palette
C_BLACK = "#1A1A1A"
C_CHARCOAL = "#2D3748"
C_FOOTNOTE = "#64748B"

# Prompt input frame
C_PROMPT_BORDER = "#7C7FA8"

# Left Stage 1: Teal-Blue
S1_BORDER = "#3A7CA5"
S1_BG = "#F3F9FC"
S1_TITLE = "#235D82"
S1_PURPLE = "#7E57C2"

# Left Stage 2: Coral-Pink
S2_BORDER = "#C87584"
S2_BG = "#FDF5F6"
S2_TITLE = "#9F3A4C"
S2_AMBER = "#C97A22"

# Left Stage 3: Ochre-Gold
S3_BORDER = "#C49B3E"
S3_BG = "#FEFBF0"
S3_TITLE = "#8F6A16"
S3_GREEN = "#268768"
ESM_BLUE = "#2563EB"

# Right Artifact Boxes & Overlapping Header Tabs
R1_BORDER = "#A3B8A5"
R1_TAB = "#94AE96"
R1_TAB_STROKE = "#7D987F"

R23_BORDER = "#B5B9BE"
R23_TAB = "#93979B"
R23_TAB_STROKE = "#7E8286"

# High-contrast editorial accents (deep print red, green, blue)
C_DEEP_RED = "#B91C1C"
C_DEEP_GREEN = "#166534"
C_DEEP_BLUE = "#1D4ED8"
C_CORAL = "#C94A4A"
C_TEAL = "#1F8A70"
C_OCEAN = "#1A5E9A"
C_AMBER = "#D9822B"
C_SKY = "#7BAFD4"
C_E4 = "#B8C0C9"

_ICON_UID = 0


def svg_text(
    x: float,
    y: float,
    text: str,
    size: float = 5.4,
    weight: str = "normal",
    fill: str = C_BLACK,
    anchor: str = "middle",
    font_family: str = FONT_SANS,
) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{font_family}" '
        f'font-size="{size:.2f}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}">{escape(text)}</text>'
    )


def inline_svg_icon(
    filename: str,
    x: float,
    y: float,
    size: float,
    color: str | None = None,
) -> str:
    """Inline a real Iconify SVG from local cache with viewBox scaling and safe ID namespacing."""
    global _ICON_UID
    _ICON_UID += 1
    svg_path = ICONS_DIR / filename
    if not svg_path.exists():
        raise FileNotFoundError(f"Missing cached Iconify SVG: {svg_path}")
    raw = svg_path.read_text(encoding="utf-8")
    vb_m = re.search(r'viewBox="([^"]+)"', raw)
    if vb_m:
        parts = [float(v) for v in vb_m.group(1).split()]
        vx, vy, vw, vh = parts
    else:
        vx, vy, vw, vh = 0.0, 0.0, 48.0, 48.0
    m = re.search(r"<svg[^>]*>(.*)</svg>", raw, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not extract inner SVG from {filename}")
    inner = m.group(1).strip()

    # Namespace internal IDs so multiple inlined icons never collide on gradients/clips
    uid = f"ic{_ICON_UID}_"
    ids = re.findall(r'\bid="([^"]+)"', inner)
    for old_id in set(ids):
        new_id = uid + old_id
        inner = inner.replace(f'id="{old_id}"', f'id="{new_id}"')
        inner = inner.replace(f'url(#{old_id})', f'url(#{new_id})')
        inner = inner.replace(f'href="#{old_id}"', f'href="#{new_id}"')

    sx = size / vw
    sy = size / vh
    color_attr = f' color="{color}"' if color else ""
    tx = x - vx * sx
    ty = y - vy * sy
    return (
        f'    <g transform="translate({tx:.2f}, {ty:.2f}) scale({sx:.5f}, {sy:.5f})"{color_attr}>'
        f"{inner}</g>"
    )


def png_data_uri(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing PNG asset: {path}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def wide_block_arrow_down(
    cx: float, y_top: float, y_bot: float, fill: str, stroke: str
) -> str:
    """Motif-FPD style wide soft pastel downward block arrow (flat fill, no gradient)."""
    hw_shaft = 5.4
    hw_head = 10.6
    y_neck = y_bot - 6.8
    pts = [
        (cx - hw_shaft, y_top),
        (cx + hw_shaft, y_top),
        (cx + hw_shaft, y_neck),
        (cx + hw_head, y_neck),
        (cx, y_bot),
        (cx - hw_head, y_neck),
        (cx - hw_shaft, y_neck),
    ]
    pstr = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts)
    return (
        f'    <polygon points="{pstr}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="0.80" stroke-linejoin="round"/>'
    )


def svg_tabbed_box_frame(
    x: float,
    y: float,
    w: float,
    h: float,
    r: float,
    tab_x: float,
    tab_y: float,
    tab_w: float,
    tab_h: float,
    tab_label: str,
    box_stroke: str,
    tab_fill: str,
    tab_stroke: str,
) -> str:
    """Draw a white artifact box with a Motif-FPD overlapping top-left Header Tab.

    The box border path breaks cleanly at the left and right edges of the overlapping tab
    so zero strokes or fill edges ever pass behind the Header Tab text.
    """
    x_r = x + w
    y_b = y + h
    tx_r = tab_x + tab_w
    border_d = (
        f"M {tx_r:.2f} {y:.2f} "
        f"L {x_r - r:.2f} {y:.2f} Q {x_r:.2f} {y:.2f} {x_r:.2f} {y + r:.2f} "
        f"L {x_r:.2f} {y_b - r:.2f} Q {x_r:.2f} {y_b:.2f} {x_r - r:.2f} {y_b:.2f} "
        f"L {x + r:.2f} {y_b:.2f} Q {x:.2f} {y_b:.2f} {x:.2f} {y_b - r:.2f} "
        f"L {x:.2f} {y + r:.2f} Q {x:.2f} {y:.2f} {x + r:.2f} {y:.2f} "
        f"L {tab_x:.2f} {y:.2f}"
    )
    return "\n".join([
        f'    <path d="{border_d}" fill="none" stroke="{box_stroke}" stroke-width="1.35" stroke-linecap="round"/>',
        f'    <rect x="{tab_x:.2f}" y="{tab_y:.2f}" width="{tab_w:.2f}" height="{tab_h:.2f}" rx="4.5" fill="{tab_fill}" stroke="{tab_stroke}" stroke-width="0.80"/>',
        "    " + svg_text(tab_x + tab_w / 2.0, tab_y + tab_h / 2.0 + 2.2, tab_label, size=5.85, weight="bold", fill="#FFFFFF"),
    ])


def clipped_segment(
    p1: tuple[float, float], p2: tuple[float, float], pad1: float, pad2: float
) -> tuple[float, float, float, float]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    d = math.hypot(dx, dy)
    if d <= pad1 + pad2:
        return p1[0], p1[1], p2[0], p2[1]
    ux, uy = dx / d, dy / d
    return p1[0] + ux * pad1, p1[1] + uy * pad1, p2[0] - ux * pad2, p2[1] - uy * pad2


def build_macaron_bead_chain() -> str:
    """Motif-FPD style curved macaron pastel amino-acid bead chain (lock 3 safe, replace 1 culprit)."""
    # 11 beads arranged in a graceful C/U peptide loop inside Right Box 2 right half (x=354..504, y=205..302)
    beads = [
        # (x, y, label, fill, stroke, stroke_w, role)
        (366.0, 228.0, "A",  "#F4C983", "#D8A452", 0.75, "bg"),
        (381.0, 220.0, "S1", "#7FC49A", "#2E7D52", 1.15, "lock"),
        (397.5, 217.0, "G",  "#C5AEDB", "#9A7DB5", 0.75, "bg"),
        (414.5, 219.5, "S2", "#7FB2DE", "#2563A6", 1.15, "lock"),
        (431.0, 226.0, "L",  "#ECA2B7", "#C7718B", 0.75, "bg"),
        (444.5, 237.0, "S3", "#77C4BC", "#1F7A70", 1.15, "lock"),
        (448.5, 253.5, "K",  "#9AC0E4", "#6B95BE", 0.75, "bg"),
        (438.5, 268.5, "S4", "#E26D6D", "#B91C1C", 1.35, "culprit"),
        (421.5, 275.0, "V",  "#F3B98E", "#D18E5C", 0.75, "bg"),
        (404.0, 272.5, "D",  "#9EADD9", "#7182B5", 0.75, "bg"),
        (389.0, 263.5, "E",  "#A6D1B7", "#74A889", 0.75, "bg"),
    ]
    r_bead = 7.4
    parts: list[str] = ["    <!-- Motif-FPD macaron pastel amino-acid bead chain -->"]

    # Clipped peptide backbone bonds connecting consecutive beads (never crossing bead text)
    for i in range(len(beads) - 1):
        p1 = (beads[i][0], beads[i][1])
        p2 = (beads[i + 1][0], beads[i + 1][1])
        x1, y1, x2, y2 = clipped_segment(p1, p2, r_bead + 0.5, r_bead + 0.5)
        parts.append(
            f'    <line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#94A3B8" stroke-width="1.35" stroke-linecap="round"/>'
        )

    # Render beads
    for bx, by, lbl, bfill, bstroke, bsw, role in beads:
        dash_attr = ' stroke-dasharray="2.2,1.5"' if role == "culprit" else ""
        parts.append(
            f'    <circle cx="{bx:.2f}" cy="{by:.2f}" r="{r_bead:.2f}" '
            f'fill="{bfill}" stroke="{bstroke}" stroke-width="{bsw:.2f}"{dash_attr}/>'
        )
        parts.append("    " + svg_text(bx, by + 1.9, lbl, size=5.15, weight="bold", fill="#FFFFFF"))

    # Repaired replacement bead S4' to the right of culprit S4
    rx_new, ry_new, r_new = 486.0, 250.0, 8.2
    parts.append(
        f'    <circle cx="{rx_new:.2f}" cy="{ry_new:.2f}" r="{r_new:.2f}" '
        f'fill="#5AB483" stroke="#166534" stroke-width="1.25"/>'
    )
    parts.append("    " + svg_text(rx_new, ry_new + 1.95, "S4'", size=5.25, weight="bold", fill="#FFFFFF"))

    # Sleek thin dark curved repair arrow from culprit S4 to repaired bead S4'
    parts.append(
        '    <path d="M 446.50 268.00 C 461.50 270.00, 472.00 266.00, 479.00 257.80" '
        'fill="none" stroke="#1A1A1A" stroke-width="1.15" marker-end="url(#arr-blk)"/>'
    )

    # Crisp high-contrast editorial annotations (no pill boxes)
    parts.append("    " + svg_text(414.0, 206.5, "S1–S3 locked (safe)", size=5.2, weight="bold", fill=C_DEEP_GREEN))
    parts.append("    " + svg_text(452.0, 286.5, "S4 culprit", size=5.15, weight="bold", fill=C_DEEP_RED))
    parts.append("    " + svg_text(486.0, 267.5, "S4' OK", size=5.2, weight="bold", fill=C_DEEP_GREEN))
    parts.append("    " + svg_text(430.0, 300.5, "Lock 3 safe sites · replace 1 culprit", size=5.15, weight="normal", fill=C_BLACK))
    return "\n".join(parts)


def build_svg() -> str:
    ca2_uri = png_data_uri(CA2_PNG)
    pin1_uri = png_data_uri(PIN1_PNG)
    avatar_uri = png_data_uri(AVATAR_PNG)

    elems: list[str] = []
    elems.append(f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W_MM:.1f}mm" height="{H_MM:.1f}mm" viewBox="0 0 {W_PT:.2f} {H_PT:.2f}">
  <defs>
    <marker id="arr-blk" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto-start-reverse">
      <path d="M 0.8 1.2 L 7.2 4 L 0.8 6.8 z" fill="#222222"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 8 8" refX="6.8" refY="4" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse">
      <path d="M 0.8 1.2 L 7.2 4 L 0.8 6.8 z" fill="{C_CORAL}"/>
    </marker>
  </defs>

  <!-- Pure white editorial canvas -->
  <rect x="0" y="0" width="{W_PT:.2f}" height="{H_PT:.2f}" fill="#FFFFFF"/>
''')

    # =========================================================================
    # 1. TOP PROMPT INPUT BAR (~94% width, overlapping bottom-left scholar avatar)
    # =========================================================================
    elems.append(f'''  <g id="n:top-prompt-bar">
    <rect x="26.00" y="8.00" width="484.00" height="42.00" rx="10.0" fill="#FFFFFF" stroke="{C_PROMPT_BORDER}" stroke-width="1.35"/>
    <!-- Overlapping minimalist flat scholar avatar at bottom-left corner -->
    <image x="5.00" y="18.00" width="32.00" height="36.80" href="{avatar_uri}" preserveAspectRatio="xMidYMid meet"/>
    <!-- High-contrast bilingual prompt with bolded core constraints -->
    <text x="44.00" y="24.20" font-family="{FONT_SANS}" font-size="6.05" fill="{C_BLACK}" text-anchor="start">Design a thermostable variant (<tspan font-weight="bold">耐热防聚集</tspan>): <tspan font-weight="bold">max 4 edits</tspan>, preserve activity, <tspan font-weight="bold">protect UniProt 100–110</tspan>.</text>
    <text x="44.00" y="38.50" font-family="{FONT_SANS}" font-size="5.75" fill="{C_CHARCOAL}" text-anchor="start">Input scaffold: wild-type 3D structure (<tspan font-weight="bold" fill="{C_BLACK}">WT.pdb</tspan>) with precursor numbering &amp; automated 6.0 Å catalytic shell lock.</text>
    <!-- Colorful WT.pdb document icon on right -->
{inline_svg_icon("flat-color-icons__document.svg", 476.5, 13.5, 17.5)}
    {svg_text(485.2, 41.5, "WT.pdb", size=5.2, weight="bold", fill=C_BLACK)}
  </g>''')

    # Downward crisp black arrow from Prompt Input Bar -> Left Stage 1
    elems.append('  <g id="e:prompt-to-stage1">')
    elems.append('    <line x1="104.00" y1="50.00" x2="104.00" y2="64.50" stroke="#222222" stroke-width="1.25" marker-end="url(#arr-blk)"/>')
    elems.append('  </g>')

    # =========================================================================
    # 2. ROW 1: LEFT STAGE 1 (NL Contract Compiler) <-> RIGHT BOX 1 (Compiled Contract)
    # =========================================================================
    # Left Stage 1 (Teal-Blue, x=10..198, y=66..168, h=102)
    elems.append(f'''  <g id="n:stage1-compiler">
    <rect x="10.00" y="66.00" width="188.00" height="102.00" rx="9.0" fill="{S1_BG}" stroke="{S1_BORDER}" stroke-width="1.55"/>
{inline_svg_icon("flat-color-icons__electronics.svg", 19.0, 71.5, 14.5)}
    {svg_text(37.5, 81.2, "NL Contract Compiler", size=6.8, weight="bold", fill=S1_TITLE, anchor="start")}
    <!-- Subtle inner dashed grouping frame (Motif-FPD style) -->
    <rect x="16.50" y="89.50" width="175.00" height="71.50" rx="6.0" fill="none" stroke="#A7C4D8" stroke-width="0.75" stroke-dasharray="3.0,2.2"/>
    <!-- Sub-bar 1a: LoRA-SFT Qwen3-1.7B -->
    <rect x="22.00" y="95.50" width="164.00" height="26.50" rx="5.0" fill="#FFFFFF" stroke="{S1_BORDER}" stroke-width="1.05"/>
{inline_svg_icon("flat-color-icons__mind-map.svg", 28.0, 102.0, 13.5)}
    {svg_text(46.0, 107.2, "LoRA-SFT Qwen3-1.7B", size=5.75, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(46.0, 116.5, "Bilingual NL → 6-key Intent IR", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- Sub-bar 1b: Safety Compiler -->
    <rect x="22.00" y="128.00" width="164.00" height="27.00" rx="5.0" fill="#FFFFFF" stroke="{S1_PURPLE}" stroke-width="1.05"/>
{inline_svg_icon("flat-color-icons__privacy.svg", 28.0, 134.8, 13.5)}
    {svg_text(46.0, 139.8, "Safety Compiler", size=5.75, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(46.0, 149.2, "6 Å lock & Fail-Closed HALT", size=5.1, fill=C_CHARCOAL, anchor="start")}
  </g>''')

    # Right Box 1: Compiled Contract (x=216..510, y=66..168; main box y=71..168)
    elems.append(f'''  <g id="n:right1-contract">
{svg_tabbed_box_frame(216.0, 71.0, 294.0, 97.0, 8.0, 224.0, 62.5, 102.0, 16.0, "Compiled Contract", R1_BORDER, R1_TAB, R1_TAB_STROKE)}
    <!-- Unboxed high-contrast 6-key intent_ir.json -->
    <text x="225.00" y="90.00" font-family="{FONT_MONO}" font-size="5.30" text-anchor="start"><tspan fill="{C_BLACK}" font-weight="bold">min_edits:</tspan><tspan fill="{C_DEEP_RED}" font-weight="bold"> 0</tspan></text>
    <text x="225.00" y="98.60" font-family="{FONT_MONO}" font-size="5.30" text-anchor="start"><tspan fill="{C_BLACK}" font-weight="bold">max_edits:</tspan><tspan fill="{C_DEEP_RED}" font-weight="bold"> 4</tspan></text>
    <text x="225.00" y="107.20" font-family="{FONT_MONO}" font-size="5.30" text-anchor="start"><tspan fill="{C_BLACK}" font-weight="bold">mode:</tspan><tspan fill="{C_DEEP_GREEN}" font-weight="bold"> "solubility_preserving"</tspan></text>
    <text x="225.00" y="115.80" font-family="{FONT_MONO}" font-size="5.30" text-anchor="start"><tspan fill="{C_BLACK}" font-weight="bold">numbering:</tspan><tspan fill="{C_DEEP_BLUE}" font-weight="bold"> "precursor"</tspan></text>
    <text x="225.00" y="124.40" font-family="{FONT_MONO}" font-size="5.30" text-anchor="start"><tspan fill="{C_BLACK}" font-weight="bold">extra_protected_spans:</tspan><tspan fill="{C_DEEP_RED}" font-weight="bold"> [[100,110]]</tspan></text>
    <text x="225.00" y="133.00" font-family="{FONT_MONO}" font-size="5.30" text-anchor="start"><tspan fill="{C_BLACK}" font-weight="bold">flags:</tspan><tspan fill="{C_CHARCOAL}" font-weight="bold"> []</tspan></text>
    <!-- Right-side high-contrast print metric + thin coral Fail-Closed HALT branch -->
    <line x1="391.00" y1="84.00" x2="391.00" y2="136.00" stroke="#E2E8F0" stroke-width="0.75"/>
    {svg_text(400.0, 95.5, "90.0% pass · 0 violations", size=5.75, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(400.0, 105.0, "260 unseen & adversarial prompts", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <path d="M 401.00 112.00 L 401.00 125.00 L 414.50 125.00" fill="none" stroke="{C_CORAL}" stroke-width="1.00" marker-end="url(#arr-red)"/>
    {svg_text(418.0, 126.8, "Fail-Closed HALT", size=5.35, weight="bold", fill=C_DEEP_RED, anchor="start")}
    {svg_text(418.0, 135.2, "conflict / indel / ambiguous", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- 1D Sequence Lock Bar across bottom of Box 1 -->
    <rect x="225.00" y="143.50" width="82.00" height="7.50" rx="1.8" fill="#DBEAFE" stroke="{S1_BORDER}" stroke-width="0.70"/>
    <rect x="309.00" y="143.50" width="106.00" height="7.50" rx="1.8" fill="#FEE2E2" stroke="{C_CORAL}" stroke-width="0.80"/>
    <rect x="417.00" y="143.50" width="83.00" height="7.50" rx="1.8" fill="#DBEAFE" stroke="{S1_BORDER}" stroke-width="0.70"/>
    {svg_text(266.0, 160.8, "editable", size=5.15, weight="bold", fill=S1_TITLE)}
    {svg_text(362.0, 160.8, "6 Å lock + [100–110]", size=5.15, weight="bold", fill=C_DEEP_RED)}
    {svg_text(458.5, 160.8, "editable", size=5.15, weight="bold", fill=S1_TITLE)}
  </g>''')

    # =========================================================================
    # 3. ROW 2: LEFT STAGE 2 (3D Repair Core) <-> RIGHT BOX 2 (1CA2_A + Macaron Chain)
    # =========================================================================
    # Left Stage 2 (Coral-Pink, x=10..198, y=188..308, h=120)
    elems.append(f'''  <g id="n:stage2-repair">
    <rect x="10.00" y="188.00" width="188.00" height="120.00" rx="9.0" fill="{S2_BG}" stroke="{S2_BORDER}" stroke-width="1.55"/>
{inline_svg_icon("flat-color-icons__biotech.svg", 17.5, 193.0, 14.5)}
    {svg_text(35.0, 201.5, "3D Physics-Attributed Repair Core", size=6.25, weight="bold", fill=S2_TITLE, anchor="start")}
    {svg_text(35.0, 209.5, "K = 4 edits · B = 24 oracle budget", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- Sub-bar 2a: Epistasis-Safe Seeding -->
    <rect x="16.50" y="214.50" width="150.00" height="26.00" rx="5.0" fill="#FFFFFF" stroke="{S1_BORDER}" stroke-width="1.00"/>
{inline_svg_icon("flat-color-icons__genealogy.svg", 21.5, 221.0, 13.0)}
    {svg_text(37.5, 225.8, "Epistasis-Safe Seeding", size=5.55, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(37.5, 234.8, "ThermoMPNN + MPNN · d_Cα ≥ 8 Å", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- Sub-bar 2b: EvoEF2 Oracle -->
    <rect x="16.50" y="245.50" width="150.00" height="26.00" rx="5.0" fill="#FFFFFF" stroke="{S2_AMBER}" stroke-width="1.00"/>
{inline_svg_icon("flat-color-icons__combo-chart.svg", 21.5, 252.0, 13.0)}
    {svg_text(37.5, 256.8, "EvoEF2 Oracle", size=5.55, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(37.5, 265.8, "Clash / H-bond / Rotamer ΔE", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- Sub-bar 2c: 3D Attribution Repair -->
    <rect x="16.50" y="276.50" width="150.00" height="26.00" rx="5.0" fill="#FFFFFF" stroke="{S2_BORDER}" stroke-width="1.05"/>
{inline_svg_icon("flat-color-icons__settings.svg", 21.5, 283.0, 13.0)}
    {svg_text(37.5, 287.8, "3D Attribution Repair", size=5.55, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(37.5, 296.8, "Rounds 2–6: lock 3, fix 1", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- Delicate black closed-loop arc linking EvoEF2 Oracle <-> 3D Attribution Repair -->
    <path d="M 167.50 258.50 C 178.50 258.50, 178.50 289.50, 167.50 289.50" fill="none" stroke="#222222" stroke-width="1.05" marker-start="url(#arr-blk)" marker-end="url(#arr-blk)"/>
    {svg_text(186.5, 275.8, "R2–6", size=5.1, weight="bold", fill=C_BLACK)}
  </g>''')

    # Right Box 2: 3D Microenvironments & Repair (x=216..510, y=188..308; main box y=193..308)
    elems.append(f'''  <g id="n:right2-microenv-repair">
{svg_tabbed_box_frame(216.0, 193.0, 294.0, 115.0, 8.0, 224.0, 184.5, 156.0, 16.0, "3D Microenvironments & Repair", R23_BORDER, R23_TAB, R23_TAB_STROKE)}
    <!-- Left half: LARGE unboxed ChimeraX 1CA2_A 3D render -->
    <image x="229.00" y="201.50" width="102.00" height="92.80" href="{ca2_uri}" preserveAspectRatio="xMidYMid meet"/>
    <!-- Compact single-row borderless color-dot key -->
    <circle cx="225.0" cy="299.2" r="2.1" fill="{C_CORAL}"/>
    {svg_text(229.0, 300.9, "6 Å", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="246.5" cy="299.2" r="2.1" fill="{C_AMBER}"/>
    {svg_text(250.5, 300.9, "E0", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="266.5" cy="299.2" r="2.1" fill="{C_OCEAN}"/>
    {svg_text(270.5, 300.9, "E1", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="286.5" cy="299.2" r="2.1" fill="{C_TEAL}"/>
    {svg_text(290.5, 300.9, "E2", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="306.5" cy="299.2" r="2.1" fill="{C_SKY}"/>
    {svg_text(310.5, 300.9, "E3", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="326.5" cy="299.2" r="2.1" fill="{C_E4}"/>
    {svg_text(330.5, 300.9, "E4", size=5.1, fill=C_BLACK, anchor="start")}
    <!-- Subtle vertical hairline divider -->
    <line x1="348.00" y1="205.00" x2="348.00" y2="300.00" stroke="#E2E8F0" stroke-width="0.75"/>
    <!-- Right half: Motif-FPD curved macaron pastel bead chain -->
{build_macaron_bead_chain()}
  </g>''')

    # =========================================================================
    # 4. ROW 3: LEFT STAGE 3 (Blind Audit & 3D Check) <-> RIGHT BOX 3 (3D Validation)
    # =========================================================================
    # Left Stage 3 (Ochre-Gold, x=10..198, y=328..422, h=94)
    elems.append(f'''  <g id="n:stage3-audit">
    <rect x="10.00" y="328.00" width="188.00" height="94.00" rx="9.0" fill="{S3_BG}" stroke="{S3_BORDER}" stroke-width="1.55"/>
{inline_svg_icon("flat-color-icons__inspection.svg", 18.0, 333.5, 14.0)}
    {svg_text(35.5, 343.0, "Blind Audit & 3D Check", size=6.6, weight="bold", fill=S3_TITLE, anchor="start")}
    <!-- Sub-bar 3a: ESM-2 Blind Audit -->
    <rect x="16.50" y="352.00" width="175.00" height="29.00" rx="5.0" fill="#FFFFFF" stroke="{S3_GREEN}" stroke-width="1.05"/>
{inline_svg_icon("flat-color-icons__approval.svg", 22.5, 359.5, 14.0)}
    {svg_text(40.5, 364.5, "ESM-2 Blind Audit", size=5.7, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(40.5, 374.2, "3-way: EvoEF2 · ProteinMPNN · ESM-2", size=5.1, fill=C_CHARCOAL, anchor="start")}
    <!-- Sub-bar 3b: ESMFold v1 with classic blue infinity symbol -->
    <rect x="16.50" y="386.50" width="175.00" height="29.00" rx="5.0" fill="#FFFFFF" stroke="{S3_BORDER}" stroke-width="1.05"/>
{inline_svg_icon("ph__infinity-bold.svg", 21.5, 392.8, 16.5, color=ESM_BLUE)}
    {svg_text(42.5, 399.0, "ESMFold v1", size=6.1, weight="bold", fill=S3_TITLE, anchor="start")}
    {svg_text(42.5, 408.8, "De novo full-atom 3D fold", size=5.1, fill=C_CHARCOAL, anchor="start")}
  </g>''')

    # Right Box 3: 3D Structure Validation (x=216..510, y=328..422; main box y=333..422)
    elems.append(f'''  <g id="n:right3-validation">
{svg_tabbed_box_frame(216.0, 333.0, 294.0, 89.0, 8.0, 224.0, 324.5, 124.0, 16.0, "3D Structure Validation", R23_BORDER, R23_TAB, R23_TAB_STROKE)}
    <!-- Left half: LARGE unboxed ChimeraX 1PIN_A transparent superposition -->
    <image x="242.00" y="341.00" width="76.00" height="67.80" href="{pin1_uri}" preserveAspectRatio="xMidYMid meet"/>
    <!-- Compact single-row 1PIN_A key -->
    <circle cx="233.0" cy="414.2" r="2.0" fill="#94A3B8"/>
    {svg_text(237.0, 415.9, "WT", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="255.0" cy="414.2" r="2.0" fill="{C_OCEAN}"/>
    {svg_text(259.0, 415.9, "VeriThermo", size=5.1, fill=C_BLACK, anchor="start")}
    <circle cx="301.0" cy="414.2" r="2.0" fill="#D45D30"/>
    {svg_text(305.0, 415.9, "Evo-GA", size=5.1, fill=C_BLACK, anchor="start")}
    <!-- Subtle vertical hairline divider -->
    <line x1="348.00" y1="344.00" x2="348.00" y2="413.00" stroke="#E2E8F0" stroke-width="0.75"/>
    <!-- Right half: High-contrast pure-black academic results (ZERO colored pill badges) -->
    {svg_text(358.0, 354.5, "Three-way blind consensus:", size=5.25, fill=C_CHARCOAL, anchor="start")}
    {svg_text(358.0, 366.0, "75.6% (Mode B)", size=6.8, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(358.0, 381.0, "De novo fold fidelity (15 families):", size=5.25, fill=C_CHARCOAL, anchor="start")}
    {svg_text(358.0, 392.5, "15/15 < 1.5 Å Cα-RMSD", size=6.65, weight="bold", fill=C_BLACK, anchor="start")}
    {svg_text(358.0, 409.0, "Never queried during search", size=5.4, weight="bold", fill=C_DEEP_GREEN, anchor="start")}
  </g>''')

    # =========================================================================
    # 5. INTER-STAGE FLOW CONNECTORS (Wide pastel arrows left; crisp black arrows middle & right)
    # =========================================================================
    elems.append('  <g id="e:inter-stage-arrows">')
    # Wide soft pastel downward block arrows between Left Stages 1->2 and 2->3
    elems.append(wide_block_arrow_down(104.0, 171.0, 185.0, "#E8C4CC", "#C5939E"))
    elems.append(wide_block_arrow_down(104.0, 311.0, 325.0, "#F2D7B6", "#CFA97A"))

    # Crisp horizontal thin black arrows (Left 1:1 -> Right)
    elems.append('    <line x1="198.50" y1="118.00" x2="214.50" y2="118.00" stroke="#222222" stroke-width="1.25" marker-end="url(#arr-blk)"/>')
    elems.append('    <line x1="198.50" y1="248.00" x2="214.50" y2="248.00" stroke="#222222" stroke-width="1.25" marker-end="url(#arr-blk)"/>')
    elems.append('    <line x1="198.50" y1="376.00" x2="214.50" y2="376.00" stroke="#222222" stroke-width="1.25" marker-end="url(#arr-blk)"/>')

    # Crisp vertical thin black arrows connecting Right Artifact Boxes 1->2->3 (clear of all Header Tabs)
    elems.append('    <line x1="398.00" y1="168.00" x2="398.00" y2="191.20" stroke="#222222" stroke-width="1.25" marker-end="url(#arr-blk)"/>')
    elems.append('    <line x1="398.00" y1="308.00" x2="398.00" y2="331.20" stroke="#222222" stroke-width="1.25" marker-end="url(#arr-blk)"/>')
    elems.append('  </g>')

    # =========================================================================
    # 6. BOTTOM SUBTLE FOOTNOTE (Offline DPO Probe — single light gray line)
    # =========================================================================
    elems.append(f'''  <g id="n:offline-footnote">
    {svg_text(W_PT / 2.0, 434.5, "Offline DPO probe (8 → 15 folds, outside search loop): LoRA-SFT → DPO → Hybrid + Guard vs. Programmatic VeriThermo", size=5.15, fill=C_FOOTNOTE)}
  </g>''')

    elems.append("</svg>\n")
    return "\n".join(elems)


def export_formats() -> None:
    """Export SVG -> exact-size vector PDF via Playwright/Chrome, then 600 DPI PNG (>= 3200 px) & TIFF."""
    import fitz
    from PIL import Image
    from playwright.sync_api import sync_playwright

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {W_MM:.2f}mm {H_MM:.2f}mm; margin: 0; }}
  html, body {{
    margin: 0; padding: 0;
    width: {W_MM:.2f}mm; height: {H_MM:.2f}mm;
    overflow: hidden; background: #FFFFFF;
  }}
  svg {{ display: block; width: {W_MM:.2f}mm; height: {H_MM:.2f}mm; }}
</style>
</head>
<body>
{OUT_SVG.read_text(encoding="utf-8")}
</body>
</html>"""

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(CHROME_EXE), headless=True)
        page = browser.new_page()
        page.set_content(html_doc, wait_until="load")
        page.pdf(
            path=str(OUT_PDF),
            width=f"{W_MM:.2f}mm",
            height=f"{H_MM:.2f}mm",
            margin={"top": "0mm", "right": "0mm", "bottom": "0mm", "left": "0mm"},
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()

    doc = fitz.open(str(OUT_PDF))
    pix = doc[0].get_pixmap(dpi=600, alpha=False)
    pix.save(str(OUT_PNG))
    img = Image.open(str(OUT_PNG)).convert("RGB")
    img.save(str(OUT_TIFF), compression="tiff_lzw", dpi=(600, 600))
    doc.close()
    print(f"Exported PDF ({OUT_PDF.stat().st_size} B), 600 DPI PNG ({pix.width}x{pix.height} px), and TIFF.")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote Motif-FPD editorial Fig. 1 SVG: {OUT_SVG}")
    export_formats()


if __name__ == "__main__":
    main()
