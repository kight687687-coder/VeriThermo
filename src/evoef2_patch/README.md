# EvoEF2 Per-Residue Energy Decomposition Patch

This patch adds an exact per-residue energy decomposition mode to `ComputeStability` in upstream [EvoEF2](https://github.com/tommyhuangthu/EvoEF2) (`src/Main.cpp` and `src/ProgramFunction.cpp`). Each residue receives 100% of its self and reference energies, while every intra- and inter-chain pairwise term is split 0.5 / 0.5 across the two participating residues (exact total energy conservation within $8 \times 10^{-6}$ kcal/mol).

## Applying and Building

```bash
git clone https://github.com/tommyhuangthu/EvoEF2.git third_party/EvoEF2
cd third_party/EvoEF2
git apply ../../src/evoef2_patch/evoef2_per_residue_decomp.patch
g++ -O3 --fast-math -o EvoEF2 src/*.cpp
```
