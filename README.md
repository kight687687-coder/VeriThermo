<p align="center">
  <img src="./assets/Fig1_Framework_Architecture.png" alt="VeriThermo Framework Architecture" width="900px" />
</p>

# VeriThermo

**VeriThermo: a neuro-symbolic framework for natural-language-guided multi-point protein thermostability engineering**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683172.svg)](https://doi.org/10.5281/zenodo.24683172)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](./LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![Hardware: 8 GB GPU](https://img.shields.io/badge/Local%20Deployment-8%20GB%20Consumer%20GPU-orange.svg)](#installation)

---

## Overview

**VeriThermo** is a locally deployable neuro-symbolic framework for natural-language-guided multi-point ($K = 4, 6, 8$) protein thermostability editing under strict active-site and solubility constraints. Rather than relying on end-to-end cloud LLMs or black-box scalar force-field optimization, VeriThermo couples:

1. **Outer Fail-Closed Neuro-Symbolic Contract Compiler**: A locally fine-tuned `Qwen3-1.7B` (`LoRA-SFT`, 4.88 GiB peak VRAM) extracts a compact six-key structured intent representation from free-form English or Chinese laboratory directives, while a deterministic Python safety compiler executes mature/precursor PDB coordinate-offset arithmetic, locks a $6.0\text{ \AA}$ $\text{C}\alpha$ catalytic shell, and halts conflicting or unsupported requests.
2. **Inner 3D Exact Contact-Shell Attribution & Repair Core**: Editable sites are partitioned into five mutually exclusive three-dimensional microenvironments (`E0` buried polar anchors through `E4` boundary sites) to seed spatially decoupled ($d_{\text{C}\alpha} \ge 8.0\text{ \AA}$) $K$-point variants. A modified `EvoEF2` C++ per-residue energy decomposition mode (conserving total energy within $8 \times 10^{-6}\text{ kcal/mol}$) aggregates non-mutated neighbor shifts across an inverse-distance-weighted $5.0\text{ \AA}$ heavy-atom contact shell to drive deterministic `lock-(K−1)-fix-1` culprit replacement.
3. **Consumer-GPU 2×2 Input-Symmetric Fair DPO & Wet-Lab Catastrophe Audit**: Controlled preference distillation (`LoRA-SFT + NLL-anchored DPO`, 4.12 GiB peak VRAM via exact tail-only `logits_to_keep`) demonstrates that residue-level $5.0\text{ \AA}$ physical credit granularity—not parameter count—boosts 1.7B single-step repair gain 16-fold to match zero-training deterministic rules, while tri-paradigm gating achieves zero-catastrophe enrichment on retrospective `PTMUL` wet-lab variants.

### Key Benchmark Highlights

| Evaluation Axis | Scope | VeriThermo (Exact Shell) | Strongest Baseline |
| --- | --- | :---: | :---: |
| **Natural-Language Safety Compilation** | 260 unseen & adversarial bilingual prompts | **90.0%** strict acc., **0** safety violations | 40.0% adversarial strict acc. (`Rule_Broad`), 48 violations |
| **Multi-Point Solubility-Preserving Search ($K = 4$)** | 15 non-homologous unseen families ($<20\%$ seq. id.) | **+13.61** R@24; **0.01** Hydro; **73.3%** blind consensus | +12.03 R@24 (`Greedy Local`); **57.8%** blind consensus (all black-box) |
| **Higher-Order Combinatorial Scaling ($K = 4, 6, 8$)** | 15 unseen families ($B = 24$, Mode B) | Monotonic **+12.99 → +16.59 → +17.99**; **−1.56** clash; **0.03** Hydro | `Top-K` explodes to **−40.00** (+30.25 clash); `PLM-MCMC` regresses to +10.05 |
| **De Novo 3D Fold Fidelity (`ESMFold v1`)** | 115 folded structures across 22 unique topologies (Main-15 + Hinge-8) | **21/21 (100%)** structured topologies $<1.0\text{ \AA}$ | `Evo-GA` breaches $1.0\text{ \AA}$ on `1CLL_A` ($1.251\text{ \AA}$); shared pLDDT-blind swing on disordered-tether `1PIN_A` |
| **2×2 Input-Symmetric Fair Planner (8 GB GPU)** | 240 held-out 4-way repair states across 15 folds | **65.4%** acc. / **+9.57** gain (Zero-Training); **61.3%** / **+10.36** (Fair DPO, **16×** vs. legacy, $p = 0.5245$) | 44.6% / +4.35 (`Legacy Rules`); 36.7% / +0.64 (`Legacy DPO`) |
| **Retrospective Wet-Lab `PTMUL` Audit** | 188 experimental multi-point variants (5 proteins) | **0.791** all / **0.818** cofactor-free catastrophe AUROC; **13/13 (100%)** stabilizing, **0/13** catastrophes | 0.465 AUROC (`Legacy Hydropathy H`); 39.9% / 20.2% base rates |

---

## Repository Contents

```text
VeriThermo/
├── assets/                          # v4 architecture overview banner for README
├── checkpoints/                     # Exact Qwen3-1.7B LoRA adapter configurations (adapter_config.json)
│   ├── contract_lora/               # Outer-loop 6-key intent extractor (LoRA-SFT Qwen3-1.7B)
│   ├── planner_lora_sft/            # Legacy-prompt Stage-1 trajectory SFT planner
│   ├── planner_lora_sft_dpo/        # Legacy-prompt Stage-2 NLL-anchored DPO planner
│   ├── fair_planner_lora_sft/       # Exact 5.0 Å contact-shell Stage-1 SFT planner
│   └── fair_planner_lora_sft_dpo/   # Exact 5.0 Å contact-shell Stage-2 Fair DPO planner (4.12 GiB VRAM)
├── data/
│   ├── protein_splits.json          # 23 non-homologous main chains (<20% MMseqs2 id.: 8 train / 15 test) & masks
│   ├── nl_contracts/                # 2,060 bilingual prompt–IR pairs (1,800 train / 160 unseen / 100 adversarial)
│   ├── pdbs/                        # Cleaned wild-type PDB structures for main benchmark scaffolds
│   └── hinge_stress/                # Cross-CATH Hinge-8 multi-domain manifest & 8 wild-type/cleaned PDBs
├── notebooks/
│   ├── run_esmfold_colab_standalone.ipynb   # Colab notebook for initial 75-sequence Main-15 ESMFold v1 folding
│   └── run_esmfold_upgrade_colab.ipynb      # Colab notebook for upgraded Main-15 Exact & Hinge-8 folding (115 total)
├── results/
│   ├── contract_compilation/        # 260-prompt compiler evaluation metrics (Table S2)
│   ├── crossfamily_benchmark/       # Baseline 630-design benchmark JSON & per-protein trajectories
│   ├── upgrade1_exact_attr/         # Exact 5.0 Å shell benchmark, ±30% sweeps, refreshed SolubleMPNN & PTMUL catastrophe audits
│   ├── upgrade1_fair_dpo/           # 2×2 input-symmetric repair states (352 train / 240 test) & Fair DPO evaluation report
│   ├── upgrade2_scaling/            # K = 4, 6, 8 scaling & 4-chain parallel-tempering PLM-MCMC results (Table 2)
│   ├── upgrade3_hinge/              # Cross-CATH Hinge-8 benchmark results & per-protein checkpoints
│   ├── esmfold_validation/          # Initial 75 de novo ESMFold v1 predicted PDBs & gallery analysis
│   ├── esmfold_upgrade/             # 70 upgraded Exact-Shell & Hinge-8 ESMFold v1 PDBs & 22-topology analysis (115 total)
│   ├── planner_dpo/                 # Legacy global-scalar trajectory states & DPO report
│   ├── ptmul_calibration/           # 188 experimental multi-point ΔΔG calibration results (PTMUL / ProThermDB)
│   └── solublempnn_controls/        # External SolubleMPNN baselines & prior-swap ablation
├── source_data/                     # Exact CSV source data backing Figures 2–8 and Supplementary Figure S1
├── src/
│   ├── core/                        # Deterministic safety compiler, exact 5.0 Å shell repair engine, & scoring wrappers
│   ├── evoef2_patch/                # Unified git patch adding exact per-residue energy decomposition to EvoEF2 C++
│   ├── experiments/                 # Dataset builders, LoRA/Fair-DPO trainers, K=4/6/8 scaling, Hinge-8 & PTMUL audits
│   └── visualization/               # Publication figure (Fig. 1–8, Fig. S1) & table generation scripts
├── requirements.txt
└── LICENSE
```

---

## Installation

### 1. Create Python Environment

VeriThermo was developed and benchmarked locally on a single **8 GB NVIDIA RTX 4060 Laptop GPU** using Python 3.10 and PyTorch 2.5 (`CUDA 12.4`):

```bash
conda create -n verithermo python=3.10 -y
conda activate verithermo

git clone https://github.com/kight687687-coder/VeriThermo.git
cd VeriThermo

# Install PyTorch (adjust CUDA index URL for your system)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. External Pretrained Weights & Modified EvoEF2 Build

Third-party tools and base weights reused for baseline scoring and evaluation are **not** redistributed in this repository; please obtain them from their official upstream repositories and place them under `third_party/` and `models/`:

| Dependency | Role | Official Source |
| --- | --- | --- |
| **EvoEF2 (+ VeriThermo C++ patch)** | All-atom energy evaluation & exact per-residue decomposition (`src/evoef2_patch/`) | [tommyhuangthu/EvoEF2](https://github.com/tommyhuangthu/EvoEF2) |
| **ProteinMPNN & SolubleMPNN** | Structure-conditioned inverse-folding priors (`v_48_020.pt`) | [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) |
| **ThermoMPNN v2 & ThermoMPNN-D** | Single-site and pairwise epistatic $\Delta\Delta G$ priors | [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) / [ThermoMPNN-D](https://github.com/Kuhlman-Lab/ThermoMPNN-D) |
| **Qwen3-1.7B** | Base lightweight language model for local LoRA fine-tuning | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| **ESM-2-150M & ESMFold v1** | Strictly out-of-loop evolutionary & de novo 3D structure audits | [facebook/esm2_t30_150M_UR50D](https://huggingface.co/facebook/esm2_t30_150M_UR50D) / [facebook/esmfold_v1](https://huggingface.co/facebook/esmfold_v1) |
| **MMseqs2** | Non-homologous ($<20\%$ identity) sequence clustering | [soedinglab/MMseqs2](https://github.com/soedinglab/MMseqs2) |

To enable exact per-residue energy decomposition in `EvoEF2`, apply [`src/evoef2_patch/evoef2_per_residue_decomp.patch`](./src/evoef2_patch/evoef2_per_residue_decomp.patch):

```bash
git clone https://github.com/tommyhuangthu/EvoEF2.git third_party/EvoEF2
cd third_party/EvoEF2
git apply ../../src/evoef2_patch/evoef2_per_residue_decomp.patch
g++ -O3 --fast-math -o EvoEF2 src/*.cpp
```

### 3. Reproducing LoRA Adapters on an 8 GB Consumer GPU

Exact PEFT adapter configurations (`adapter_config.json`, rank $r = 16$, $\alpha = 32$, dropout $0.05$) for the outer-loop contract parser and both legacy/fair inner-loop planners are stored under [`checkpoints/`](./checkpoints). All adapters can be reproduced locally from `Qwen/Qwen3-1.7B` on an 8 GB GPU (`<= 5.5 GiB` peak VRAM; `4.12 GiB` for Fair DPO).

---

## Quick Start & Reproducing Experiments

Set the repository root (optional; defaults automatically to the repository directory):

```bash
export VERITHERMO_ROOT="$(pwd)"
```

### Stage 1: Natural-Language Contract Compilation (260 Bilingual Prompts; Fig. 2, Table S2)

```bash
python src/experiments/phase4_2_contracts.py
```

### Stage 2: Exact 5.0 Å Contact-Shell Benchmark, ±30% Sensitivity & Blind Audits (Fig. 3, Fig. 5, Table 1, Tables S3 & S6)

```bash
# Exact 5.0 Å contact-shell benchmark (Mode A & B, K = 4, B = 24) + ±30% prior-weight sensitivity sweeps
python src/experiments/upgrade1_exact_attribution_bench.py

# Out-of-loop SolubleMPNN re-audit & retrospective PTMUL catastrophe AUROC / consensus gate
python src/experiments/refresh_supp_audits_v4.py
```

### Stage 3: Higher-Order Combinatorial Scaling ($K = 4, 6, 8$) & Parallel-Tempering `PLM-MCMC` (Fig. 4, Table 2)

```bash
python src/experiments/upgrade2_scaling_and_mcmc.py
```

### Stage 4: Cross-CATH Hinge-8 Stress Benchmark & 22-Topology De Novo `ESMFold v1` Audit (Fig. 6, Table 3, Fig. S1)

```bash
# Run Mode B four-point designs across the 8-protein cross-CATH Hinge-8 cohort
python src/experiments/upgrade3_hinge_benchmark.py

# Fold sequences via notebooks/run_esmfold_upgrade_colab.ipynb (or use precomputed PDBs in results/esmfold_upgrade/predicted_pdbs/)
# Compute global, intra-domain Kabsch Cα-RMSD, anchored centroid shifts, and ΔpLDDT across all 22 topologies (115 structures)
python src/experiments/analyze_upgrade_esmfold.py
```

### Stage 5: 2×2 Input-Symmetric Fair DPO Benchmark & PTMUL Calibration (Fig. 7, Fig. 8, Table 4, Table S4)

```bash
# Train & evaluate Fair LoRA-SFT + DPO under exact 5.0 Å contact-shell prompts (4.12 GiB peak VRAM)
python src/experiments/upgrade1_fair_dpo.py

# Legacy global-scalar planner benchmark & zero-shot PTMUL calibration
python src/experiments/phase4_3_planner_dpo.py
python src/core/calibrate_ptmul.py
```

---

## Data Format

All curated datasets and experimental records are stored in standard JSON / CSV / PDB formats:

- **`data/nl_contracts/{train,unseen_test,stress_test}.json`**: 2,060 bilingual prompt–IR pairs (`1,800` train, `160` unseen template, `100` adversarial free-form).
- **`data/protein_splits.json` & `data/hinge_stress/hinge_benchmark_manifest.json`**: 23 main non-homologous chains (`8` train, `15` test) plus 7 newly added cross-CATH multi-domain hinge scaffolds (`22` unique held-out topologies; zero pairwise MMseqs2 hits $\ge 20\%$).
- **`results/upgrade1_fair_dpo/fair_trajectory_states.json`**: `352` training and `240` held-out four-way repair states serialized with exact per-site $5.0\text{ \AA}$ contact-shell credits and shuffled options (`A`–`D`).
- **`source_data/*.csv`**: Ready-to-plot source data files corresponding directly to **Figures 2–8** and **Supplementary Figure S1**.

---

## License

- **Source Code**: Released under the [MIT License](./LICENSE).
- **Curated Datasets, Benchmark Outputs, & Source Data**: Released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.
- **Reused Third-Party Tools & Public Structures**: Retain their respective original licenses (RCSB PDB, EvoEF2, ProteinMPNN/SolubleMPNN, ThermoMPNN, Qwen3-1.7B, ESM-2/ESMFold, PTMUL/ProThermDB).

## Citation

If you find VeriThermo or its benchmarks useful in your research, please cite our manuscript (citation details will be updated upon publication):

```bibtex
@article{verithermo2026,
  title   = {VeriThermo: a neuro-symbolic framework for natural-language-guided multi-point protein thermostability engineering},
  author  = {VeriThermo Authors},
  journal = {Briefings in Bioinformatics (Under Review)},
  year    = {2026},
  url     = {https://github.com/kight687687-coder/VeriThermo},
  doi     = {10.5281/zenodo.24683172}
}
```
