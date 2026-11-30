# Qwen3-1.7B LoRA Adapter Configurations

This directory stores the exact `adapter_config.json` metadata for the three LoRA adapters trained locally on an 8 GB consumer GPU (`Qwen/Qwen3-1.7B`, bfloat16, rank $r = 16$, $\alpha = 32$, dropout $0.05$ across all seven attention and feed-forward projections):

1. `contract_lora/` — Outer-loop 6-key natural-language intent extractor (`LoRA-SFT`, trained on 1,800 bilingual prompts in `data/nl_contracts/train.json`; 4.88 GiB peak VRAM).
2. `planner_lora_sft/` — Stage-1 inner-loop repair planner (`LoRA-SFT`, trained on 352 real `EvoEF2` repair states across 8 training families; 4.84 GiB peak VRAM).
3. `planner_lora_sft_dpo/` — Stage-2 preference-distilled repair planner (`LoRA-SFT + NLL-anchored DPO`, $\beta = 0.25$, $\lambda_{\text{NLL}} = 0.10$, trained on 500 high-margin pairs with $\Delta R \ge 7.80$; 5.48 GiB peak VRAM).

## Reproducing the LoRA Adapters Locally

To keep `git clone` lightweight (~28 MB), large binary weight files are not stored in the git history. All three adapters can be reproduced directly on a single 8 GB GPU from `Qwen/Qwen3-1.7B` and the curated datasets included in this repository:

```bash
# Reproduce contract_lora (outer-loop semantic contract compiler)
python src/experiments/phase4_2_contracts.py

# Reproduce planner_lora_sft and planner_lora_sft_dpo (inner-loop 3D repair stress test)
python src/experiments/phase4_3_planner_dpo.py
```
