# Qwen3-1.7B LoRA Adapter Configurations

This directory stores the exact `adapter_config.json` metadata for the five LoRA adapters trained locally on an 8 GB NVIDIA RTX 4060 GPU (`Qwen/Qwen3-1.7B`, bfloat16, rank $r = 16$, $\alpha = 32$, dropout $0.05$ across all seven attention and feed-forward projections `q, k, v, o, gate, up, down`):

1. `contract_lora/` — Outer-loop 6-key natural-language intent extractor (`LoRA-SFT`, trained on 1,800 bilingual prompts in `data/nl_contracts/train.json`; 4.88 GiB peak VRAM).
2. `planner_lora_sft/` — Legacy global-scalar Stage-1 repair planner (`LoRA-SFT`, 352 repair states across 8 training families; 4.84 GiB peak VRAM).
3. `planner_lora_sft_dpo/` — Legacy global-scalar Stage-2 repair planner (`LoRA-SFT + NLL-anchored DPO`, $\beta = 0.25$, $\lambda_{\text{NLL}} = 0.10$, top 500 pairs with $\Delta R \ge 7.80$; 5.48 GiB peak VRAM).
4. `fair_planner_lora_sft/` — Exact $5.0\text{ \AA}$ contact-shell Stage-1 repair planner (`LoRA-SFT`, input-symmetric 2×2 benchmark).
5. `fair_planner_lora_sft_dpo/` — Exact $5.0\text{ \AA}$ contact-shell Stage-2 Fair DPO planner (`LoRA-SFT + NLL-anchored DPO`, $\beta = 0.25$, $\lambda_{\text{NLL}} = 0.10$, tail-only `logits_to_keep`; **4.12 GiB** peak VRAM).

## Reproducing the LoRA Adapters Locally

To keep `git clone` lightweight, large binary weight files (`.safetensors`) are not stored in git history. All adapters can be reproduced directly on a single 8 GB GPU from `Qwen/Qwen3-1.7B` and the curated datasets in this repository:

```bash
# Outer-loop semantic contract compiler
python src/experiments/phase4_2_contracts.py

# Inner-loop 2x2 Fair DPO planner (exact 5.0 A contact-shell prompts)
python src/experiments/upgrade1_fair_dpo.py

# Inner-loop legacy global-scalar planner
python src/experiments/phase4_3_planner_dpo.py
```
