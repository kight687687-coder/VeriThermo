"""Render transparent-background 1PIN_A superposition via UCSF ChimeraX 1.12 for Fig. 1 & Fig. 6 (v3).

Superimposes ONLY the 3 aligned ESMFold v1 structures anchored on PPIase catalytic domain (PDB 45-163):
  - ESMFold-WT (translucent neutral gray)
  - TEH 2.0 Mode B (Nature ocean blue #1A5E9A)
  - Evo-GA Mode B (alert warm terracotta #D45D30, G45S hinge-boundary culprit in coral #C94A4A)
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from PIL import Image

CHIMERAX_EXE = Path(r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX-console.exe")
SRC_DIR = Path(r"d:\lunwen\第三篇\论文材料\figures_v2\chimerax_1pin")
OUT_DIR = Path(r"d:\lunwen\第三篇\论文材料\figures_v3\07_raw_assets\chimerax_1pin")
OUT_PNG = OUT_DIR / "1PIN_A_superposition_transparent.png"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="chimerax_1pin_v3_"))
    try:
        for fn in (
            "1PIN_A_WT_aligned.pdb",
            "1PIN_A_TEH2_ModeB_aligned.pdb",
            "1PIN_A_EvoGA_ModeB_aligned.pdb",
        ):
            shutil.copy2(SRC_DIR / fn, tmp / fn)

        wt_p = (tmp / "1PIN_A_WT_aligned.pdb").as_posix()
        teh_p = (tmp / "1PIN_A_TEH2_ModeB_aligned.pdb").as_posix()
        ga_p = (tmp / "1PIN_A_EvoGA_ModeB_aligned.pdb").as_posix()
        raw_p = (tmp / "raw.png").as_posix()

        render_py = tmp / "render.py"
        render_py.write_text(
            f"""from chimerax.core.commands import run
run(session, 'set bgColor white')
run(session, 'windowsize 1600 1600')
run(session, 'open "{wt_p}"')
run(session, 'open "{teh_p}"')
run(session, 'open "{ga_p}"')
run(session, 'hide atoms')
run(session, 'cartoon')
run(session, 'cartoon style protein arrows true xsection oval width 1.75 thick 0.48')
run(session, 'color #1 #BFC5CC')
run(session, 'transparency #1 42 target c')
run(session, 'color #2 #1A5E9A')
run(session, 'color #3 #D45D30')
run(session, 'show #3:45 atoms')
run(session, 'style #3:45 ball')
run(session, 'color #3:45 #C94A4A')
run(session, 'size #3:45@CA atomRadius 1.35')
run(session, 'show #2:39,45@CA')
run(session, 'style #2:39,45@CA sphere')
run(session, 'color #2:39,45@CA #1A5E9A')
run(session, 'size #2:39,45@CA atomRadius 1.05')
run(session, 'show #2:59,113,154,157 & ~@N,C,O atoms')
run(session, 'style #2:59,113,154,157 & ~@N,C,O stick')
run(session, 'color #2:59,113,154,157 & ~@N,C,O #1F8A70')
run(session, 'size #2:59,113,154,157 & ~@N,C,O stickRadius 0.28')
run(session, 'lighting soft')
run(session, 'lighting shadows true intensity 0.38')
run(session, 'graphics silhouettes true width 1.4 color #2B3036')
run(session, 'camera ortho')
run(session, 'view pad 0.08')
run(session, 'save "{raw_p}" width 1800 height 1800 supersample 4 transparentBackground true')
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(CHIMERAX_EXE), "--exit", str(render_py)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ChimeraX failed ({res.returncode}): {res.stderr[-600:]}")
        img = Image.open(tmp / "raw.png").convert("RGBA")
        bbox = img.getbbox()
        cropped = img.crop(bbox)
        pad = 16
        out_img = Image.new("RGBA", (cropped.width + 2 * pad, cropped.height + 2 * pad), (0, 0, 0, 0))
        out_img.paste(cropped, (pad, pad))
        out_img.save(OUT_PNG)
        print(f"Saved transparent 1PIN_A render: {OUT_PNG} ({out_img.size})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
