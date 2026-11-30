<p align="center">
  <img src="./assets/Fig1_Framework_Architecture.png" alt="VeriThermo Framework Architecture" width="900px" />
</p>

# VeriThermo

**Physics-Attributed Microenvironment Hypotheses Prevent Force-Field Overfitting in Natural-Language-Guided Multi-Point Protein Stability Editing**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683173.svg)](https://doi.org/10.5281/zenodo.24683173)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](./LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![Hardware: 8 GB GPU](https://img.shields.io/badge/Local%20Deployment-8%20GB%20Consumer%20GPU-orange.svg)](#installation)

---

## Overview

**VeriThermo** is a locally deployable neuro-symbolic framework for natural-language-guided multi-point ($K = 4$) protein thermostability editing under strict active-site and solubility constraints. Rather than relying on end-to-end cloud LLMs or black-box scalar force-field optimization, VeriThermo couples:

1. **Outer Fail-Closed Neuro-Symbolic Contract Compiler**: A locally fine-tuned `Qwen3-1.7B` (`LoRA-SFT`) model extracts a compact six-key structured intent representation from free-form English or Chinese laboratory instructions, while a deterministic Python safety compiler performs mature/precursor PDB coordinate-offset mapping, $6.0\text{ \AA}$ catalytic-shell protection, and fail-closed contradiction checks.
2. **Inner 3D Physics-Attributed Microenvironment Repair Engine**: The scaffold is partitioned into five mutually exclusive three-dimensional microenvironments (`E0` buried polar anchors through `E4` boundary sites) to seed spatially decoupled mutations with buried polar networks locked, followed by closed-loop `lock-3-fix-1` single-culprit repair guided by decomposed all-atom `EvoEF2` energy shifts.
3. **Consumer-GPU Neuro-Symbolic Competence Audit**: Cross-family preference distillation (`LoRA-SFT + NLL-anchored DPO + Safety Guard`) on an 8 GB GPU empirically maps where lightweight language models excel (outer-loop semantic constraint compilation) versus where explicit atomic energy attribution remains indispensable (inner-loop 3D energetic repair).

### Key Benchmark Highlights

| Evaluation Axis | Scope | VeriThermo (Full) | Strongest Baseline |
| --- | --- | :---: | :---: |
| **Natural-Language Safety Compilation** | 260 unseen & adversarial bilingual prompts | **90.0%** strict acc., **0** safety violations | 40.0% adversarial strict acc. (`Rule_Broad`), 48 violations |
| **Multi-Point Solubility-Preserving Search** | 15 non-homologous unseen families ($<20\%$ seq. id.) | **15/15** wins vs. stacking; **75.6%** blind consensus | 57.8% blind consensus (all black-box optimizers) |
| **De Novo 3D Backbone Fidelity (`ESMFold v1`)** | 75 folded structures across all 15 unseen folds | **15/15 (100%)** $<1.5\text{ \AA}$ (mean $0.269\text{ \AA}$) | 14/15 (hinge rupture on flexible Pin1, up to $8.373\text{ \AA}$) |
| **Inner-Loop 3D Repair (8 GB GPU)** | 240 held-out 4-way repair states across 15 folds | **44.6%** Top-1 acc. (Programmatic) | 38.3% (`Hybrid DPO + Safety Guard`), 0.8% (`Frozen 1.7B`) |

---

## Repository Contents

```text
VeriThermo/
├── assets/                          # Architecture overview banner for README
├── checkpoints/                     # Exact Qwen3-1.7B LoRA adapter configurations (adapter_config.json)
│   ├── contract_lora/               # Outer-loop 6-key intent extractor (LoRA-SFT Qwen3-1.7B)
│   ├── planner_lora_sft/            # Stage-1 trajectory SFT planner (Qwen3-1.7B)
│   └── planner_lora_sft_dpo/        # Stage-2 NLL-anchored DPO planner (Qwen3-1.7B)
├── data/
│   ├── protein_splits.json          # 23 non-homologous chains (<20% MMseqs2 id.: 8 train / 15 test) & active-site masks
│   ├── nl_contracts/                # 2,060 bilingual prompt–IR pairs (1,800 train / 160 unseen / 100 adversarial)
│   └── pdbs/                        # Cleaned wild-type PDB structures for benchmark scaffolds
├── notebooks/
│   └── run_esmfold_colab_standalone.ipynb   # Standalone Google Colab notebook for 75-sequence ESMFold v1 folding
├── results/
│   ├── contract_compilation/        # 260-prompt compiler evaluation metrics
│   ├── crossfamily_benchmark/       # Complete 630-design benchmark JSON & 15 per-protein trajectories
│   ├── planner_dpo/                 # 352 train + 240 held-out test repair states & DPO evaluation report
│   ├── solublempnn_controls/        # SolubleMPNN baselines, prior-swap ablation, & out-of-loop re-audit
│   ├── ptmul_calibration/           # 188 experimental multi-point ΔΔG calibration results (PTMUL / ProThermDB)
│   └── esmfold_validation/          # 75 de novo ESMFold v1 predicted PDBs, FASTAs, & Kabsch RMSD tables
├── source_data/                     # Exact CSV source data backing Figures 2–7 and Supplementary Figure S1
├── src/
│   ├── core/                        # Deterministic safety compiler, microenvironment repair engine, & scoring wrappers
│   ├── experiments/                 # Cross-family dataset builder, LoRA/DPO trainers, benchmarks, & ESMFold audits
│   └── visualization/               # Publication figure & ChimeraX rendering scripts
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

### 2. External Pretrained Weights & Biophysical Tools

Third-party tools and base weights reused for baseline scoring and evaluation are **not** redistributed in this repository; please obtain them from their official upstream repositories and place them under `third_party/` and `models/`:

| Dependency | Role | Official Source |
| --- | --- | --- |
| **EvoEF2** | All-atom physical energy evaluation & decomposition | [tommyhuangthu/EvoEF2](https://github.com/tommyhuangthu/EvoEF2) |
| **ProteinMPNN & SolubleMPNN** | Structure-conditioned inverse-folding priors (`v_48_020.pt`) | [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) |
| **ThermoMPNN v2 & ThermoMPNN-D** | Single-site and pairwise epistatic $\Delta\Delta G$ priors | [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) / [ThermoMPNN-D](https://github.com/Kuhlman-Lab/ThermoMPNN-D) |
| **Qwen3-1.7B** | Base lightweight language model for local LoRA fine-tuning | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| **ESM-2-150M & ESMFold v1** | Strictly out-of-loop evolutionary & de novo 3D structure audits | [facebook/esm2_t30_150M_UR50D](https://huggingface.co/facebook/esm2_t30_150M_UR50D) / [facebook/esmfold_v1](https://huggingface.co/facebook/esmfold_v1) |
| **MMseqs2** | Non-homologous ($<20\%$ identity) sequence clustering | [soedinglab/MMseqs2](https://github.com/soedinglab/MMseqs2) |

### 3. Fine-Tuning LoRA Adapters on an 8 GB Consumer GPU

Exact PEFT adapter configurations (`adapter_config.json`, rank $r = 16$, $\alpha = 32$, dropout $0.05$) for `contract_lora`, `planner_lora_sft`, and `planner_lora_sft_dpo` are provided under [`checkpoints/`](./checkpoints). To keep the repository lightweight and immediately clonable, all three adapters can be reproduced directly from `Qwen/Qwen3-1.7B` and the included datasets on a single 8 GB GPU (`<= 5.5 GiB` peak VRAM) via `src/experiments/phase4_2_contracts.py` (~38 min) and `src/experiments/phase4_3_planner_dpo.py` (~15 min).

---

## Quick Start & Reproducing Experiments

Set the repository root (optional; defaults automatically to the repository directory):

```bash
export VERITHERMO_ROOT="$(pwd)"
```

### Stage 1: Natural-Language Contract Compilation (260 Bilingual Prompts)

Run `LoRA-SFT Qwen3-1.7B` paired with the deterministic Python safety compiler alongside `Rule_Strict`, `Rule_Broad`, and `Frozen Qwen3-1.7B`:

```bash
python src/experiments/phase4_2_contracts.py
```

### Stage 2: Cross-Family Multi-Point Benchmark & Out-of-Loop Blind Audit (15 Unseen Families)

Run VeriThermo and all matched-budget baselines ($K = 4$, $B = 24$ EvoEF2 queries, 3 random seeds, Mode A & Mode B) with strictly out-of-loop `ESM-2-150M` and `ThermoMPNN-D` consensus evaluation:

```bash
python src/experiments/phase4_4_crossfamily_bench.py
```

### Stage 3: SolubleMPNN Controls & Prior-Agnostic Modularity Audit

Evaluate `SolubleMPNN-TopK`, `SolubleMPNN-AR`, `VeriThermo (SolubleMPNN Prior)`, and out-of-loop SolubleMPNN re-auditing across all 630 frozen designs:

```bash
python src/experiments/phase4_5_solublempnn_supp.py
```

### Stage 4: De Novo ESMFold v1 Folding Validation (75 Sequences)

1. Export the 75-sequence FASTA bundle (`15 wild-type + 60 Top-1 designs`):
   ```bash
   python src/experiments/prepare_esmfold_validation.py
   ```
2. Run [notebooks/run_esmfold_colab_standalone.ipynb](./notebooks/run_esmfold_colab_standalone.ipynb) on a Google Colab T4 GPU (or use the precomputed 75 PDBs already included in `results/esmfold_validation/predicted_pdbs/`).
3. Compute global and Pin1 per-domain Kabsch $\text{C}\alpha$-RMSD and pLDDT audits:
   ```bash
   python src/experiments/finalize_esmfold_assets.py
   ```

### Stage 5: Consumer-GPU Cross-Family Trajectory DPO & PTMUL Calibration

```bash
# Train & evaluate LoRA-SFT, LoRA-SFT + DPO, and Hybrid DPO + Safety Guard (240 unseen test states)
python src/experiments/phase4_3_planner_dpo.py

# Zero-shot biophysical calibration against 188 experimental multi-point PTMUL variants
python src/core/calibrate_ptmul.py
```

---

## Data Format

All curated datasets and experimental records are stored in standard JSON / CSV / PDB formats for direct inspection in Python:

- **`data/nl_contracts/{train,unseen_test,stress_test}.json`**: 2,060 bilingual prompt–IR pairs (`1,800` train, `160` unseen template, `100` adversarial free-form):
  ```python
  import json

  with open("data/nl_contracts/unseen_test.json", encoding="utf-8") as f:
      prompts = json.load(f)

  print(prompts[0])
  # {
  #   "id": "test_0001",
  #   "category": "standard",
  #   "text": "Boost heat resistance without worsening surface hydrophobicity or solubility.",
  #   "ir": {
  #     "min_edits": 0, "max_edits": 4, "mode": "solubility_preserving",
  #     "numbering": "unspecified", "extra_protected_spans": [], "flags": []
  #   }
  # }
  ```
- **`data/protein_splits.json`**: Non-homologous 23-protein split (`8` train, `15` unseen test; $<20\%$ MMseqs2 sequence identity) with annotated catalytic/ligand-binding core residues and sequence-overlap audits.
- **`results/planner_dpo/formal_trajectory_states.json`**: `352` training and `240` held-out four-way repair states serialized with decomposed `EvoEF2` energy feedback and candidate options (`A`–`D`).
- **`source_data/*.csv`**: Ready-to-plot source data files corresponding directly to Figures 2–7 and Supplementary Figure S1 in the manuscript.

---

## License

- **Source Code**: Released under the [MIT License](./LICENSE).
- **Curated Datasets, Benchmark Outputs, & Source Data**: Released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.
- **Reused Third-Party Tools & Public Structures**: Retain their respective original licenses (RCSB PDB, EvoEF2, ProteinMPNN/SolubleMPNN, ThermoMPNN, Qwen3-1.7B, ESM-2/ESMFold, PTMUL/ProThermDB).

## Citation

If you find VeriThermo or its benchmarks useful in your research, please cite our manuscript (citation details will be updated upon publication):

```bibtex
@article{verithermo2026,
  title   = {Physics-Attributed Microenvironment Hypotheses Prevent Force-Field Overfitting in Natural-Language-Guided Multi-Point Protein Stability Editing},
  author  = {VeriThermo Authors},
  journal = {Briefings in Bioinformatics (Under Review)},
  year    = {2026},
  url     = {https://github.com/kight687687-coder/VeriThermo},
  doi     = {10.5281/zenodo.24683173}
}
```
