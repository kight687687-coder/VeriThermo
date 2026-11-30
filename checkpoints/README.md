# Fine-Tuned Qwen3-1.7B LoRA Checkpoints

This directory stores the exact `adapter_config.json` metadata for the three LoRA adapters trained on an 8 GB consumer GPU (`Qwen3-1.7B`, rank $r = 16$, $\alpha = 32$, dropout $0.05$ across all seven attention and feed-forward projections):

1. `contract_lora/` — Outer-loop 6-key natural-language intent extractor (`LoRA-SFT`, trained on 1,800 bilingual prompts).
2. `planner_lora_sft/` — Stage-1 inner-loop repair planner (`LoRA-SFT`, trained on 352 real `EvoEF2` repair states across 8 training families).
3. `planner_lora_sft_dpo/` — Stage-2 preference-distilled repair planner (`LoRA-SFT + NLL-anchored DPO`, $\beta = 0.25$, $\lambda_{\text{NLL}} = 0.10$, trained on 500 high-margin pairs with $\Delta R \ge 7.80$).

## Downloading `adapter_model.safetensors`

To keep `git clone` lightweight (~28 MB), the three binary weight files (~66.6 MB each; 184 MB compressed) are distributed via:

- **GitHub Release (`v1.0.0`)**: `VeriThermo_LoRA_Adapters_v1.0.0.zip`
- **Zenodo Permanent Archive**: See the Data & Code Availability section of the manuscript.

After downloading `VeriThermo_LoRA_Adapters_v1.0.0.zip`, extract it into the repository root:

```bash
unzip VeriThermo_LoRA_Adapters_v1.0.0.zip -d .
```
