import os
"""Compile EvoEF2 natively on Windows using ziglang c++ (zero external DLL dependencies)."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
EVOEF_DIR = ROOT / "third_party" / "EvoEF2"
SRC_DIR = EVOEF_DIR / "src"
OUT_EXE = EVOEF_DIR / "EvoEF2_win64.exe"


def main():
    cpp_files = sorted(str(p) for p in SRC_DIR.glob("*.cpp"))
    print(f"Found {len(cpp_files)} C++ source files in {SRC_DIR}")
    t0 = time.time()
    cmd = [
        sys.executable, "-m", "ziglang", "c++",
        "-O3", "-ffast-math",
        "-target", "x86_64-windows-gnu",
        "-static",
        "-Wno-everything",
        "-o", str(OUT_EXE),
        *cpp_files,
    ]
    print("Compiling EvoEF2_win64.exe ...")
    proc = subprocess.run(cmd, cwd=str(EVOEF_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        print("STDOUT:\n", proc.stdout[-2000:])
        print("STDERR:\n", proc.stderr[-2000:])
        raise RuntimeError(f"Compilation failed with code {proc.returncode}")
    print(f"Compiled {OUT_EXE} ({OUT_EXE.stat().st_size:,} bytes) in {time.time() - t0:.1f}s")

    # Smoke test on example/1aac.pdb
    t1 = time.time()
    test = subprocess.run(
        [str(OUT_EXE), "--command=ComputeStability", "--pdb=example/1aac.pdb"],
        cwd=str(EVOEF_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    print(f"Smoke test exit={test.returncode}, wall={time.time() - t1:.2f}s")
    for line in test.stdout.splitlines():
        if "Total" in line or "interS_vdwrep" in line or "command" in line:
            print("  ", line)
    if test.returncode != 0:
        print("STDERR:", test.stderr)
        raise RuntimeError("Smoke test failed")


if __name__ == "__main__":
    main()
