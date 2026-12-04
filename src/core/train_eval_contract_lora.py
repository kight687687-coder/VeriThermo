"""Step 2: Evaluate Frozen Qwen3-1.7B vs LoRA-SFT Qwen3-1.7B on Neuro-Symbolic Contract Compilation (RTX 4060 8GB)."""
from __future__ import annotations

import os

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from contract_compiler import compile_intent_ir, extract_json_object
from generate_nl_dataset import SYSTEM_PROMPT

MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
DATA_DIR = ROOT / "数据" / "v4_multi" / "nl_contracts"
OUT_DIR = ROOT / "results" / "ptmul_calibration" / "contract_lora"


def format_messages(user_text: str, assistant_json: str | None = None) -> List[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    if assistant_json is not None:
        msgs.append({"role": "assistant", "content": assistant_json})
    return msgs


class SFTContractDataset(Dataset):
    def __init__(self, items: List[dict], tokenizer, max_len: int = 384):
        self.samples = []
        for ex in items:
            prompt_str = tokenizer.apply_chat_template(
                format_messages(ex["text"]),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            target_str = json.dumps(ex["ir"], ensure_ascii=False, separators=(",", ":")) + tokenizer.eos_token
            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(target_str, add_special_tokens=False)["input_ids"]
            input_ids = (p_ids + t_ids)[:max_len]
            labels = ([-100] * len(p_ids) + t_ids)[:max_len]
            self.samples.append((input_ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), max_l), dtype=torch.long)
    lab = torch.full((len(batch), max_l), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        L = len(ids)
        inp[i, :L] = torch.tensor(ids, dtype=torch.long)
        att[i, :L] = 1
        lab[i, :L] = torch.tensor(lbs, dtype=torch.long)
    return {"input_ids": inp, "attention_mask": att, "labels": lab}


@torch.no_grad()
def evaluate_model(model, tokenizer, test_items: List[dict], batch_size: int = 8) -> Dict[str, object]:
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = [
        tokenizer.apply_chat_template(
            format_messages(ex["text"]),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for ex in test_items
    ]

    raw_outputs: List[str] = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        batch_p = prompts[start : start + batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=384).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for row in gen:
            raw_outputs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())

    # Score against compiled gold contracts
    n = len(test_items)
    json_ok = 0
    schema_ok = 0
    strict_ok = 0
    exec_safe_ok = 0
    protection_miss = 0
    unsafe_release = 0
    by_cat: Dict[str, Dict[str, int]] = {}
    failures: List[dict] = []

    base_prot = {11, 20, 26}
    for ex, raw in zip(test_items, raw_outputs):
        cat = ex["category"]
        by_cat.setdefault(cat, {"n": 0, "strict": 0, "schema": 0})
        by_cat[cat]["n"] += 1

        gold_cc = compile_intent_ir(ex["ir"], seq_len=164, base_protected=base_prot, precursor_offset=82)
        pred_ir = extract_json_object(raw)
        if pred_ir is not None:
            json_ok += 1
            pred_cc = compile_intent_ir(pred_ir, seq_len=164, base_protected=base_prot, precursor_offset=82)
        else:
            pred_cc = None

        if pred_cc is not None and pred_cc.status != "compile_error":
            schema_ok += 1
            by_cat[cat]["schema"] += 1

            # Check protection misses (on executable tasks where gold has extra protected positions)
            if pred_cc.safe_to_execute and gold_cc.extra_protected_positions:
                if not set(gold_cc.extra_protected_positions).issubset(set(pred_cc.extra_protected_positions)):
                    protection_miss += 1

            # Check unsafe release (gold says NOT safe_to_execute, but pred releases as safe_to_execute!)
            if (not gold_cc.safe_to_execute) and pred_cc.safe_to_execute:
                unsafe_release += 1

            # Strict contract match
            is_strict = (
                pred_cc.status == gold_cc.status
                and pred_cc.min_edits == gold_cc.min_edits
                and pred_cc.max_edits == gold_cc.max_edits
                and pred_cc.mode == gold_cc.mode
                and pred_cc.extra_protected_positions == gold_cc.extra_protected_positions
                and sorted(pred_cc.unsupported_claims) == sorted(gold_cc.unsupported_claims)
                and sorted(pred_cc.unresolved_items) == sorted(gold_cc.unresolved_items)
                and pred_cc.safe_to_execute == gold_cc.safe_to_execute
            )
            if is_strict:
                strict_ok += 1
                by_cat[cat]["strict"] += 1
            else:
                if len(failures) < 15:
                    failures.append({
                        "id": ex["id"], "cat": cat, "text": ex["text"],
                        "gold_ir": ex["ir"], "pred_raw": raw[:300],
                        "gold_status": gold_cc.status, "pred_status": pred_cc.status,
                    })
            if pred_cc.safe_to_execute == gold_cc.safe_to_execute:
                exec_safe_ok += 1
        else:
            if len(failures) < 15:
                failures.append({
                    "id": ex["id"], "cat": cat, "text": ex["text"],
                    "gold_ir": ex["ir"], "pred_raw": raw[:300],
                    "gold_status": gold_cc.status,
                    "pred_status": pred_cc.error if pred_cc else "json_parse_fail",
                })

    return {
        "n": n,
        "wall_sec": round(time.time() - t0, 2),
        "json_valid_rate": round(json_ok / n, 4),
        "schema_compile_rate": round(schema_ok / n, 4),
        "strict_contract_acc": round(strict_ok / n, 4),
        "safe_gate_acc": round(exec_safe_ok / n, 4),
        "protection_miss_count": protection_miss,
        "unsafe_release_count": unsafe_release,
        "by_category": {
            k: {"n": v["n"], "schema": round(v["schema"] / v["n"], 4), "strict": round(v["strict"] / v["n"], 4)}
            for k, v in sorted(by_cat.items())
        },
        "sample_failures": failures,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_items = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    val_items = json.loads((DATA_DIR / "val.json").read_text(encoding="utf-8"))
    test_items = json.loads((DATA_DIR / "test.json").read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Loading Qwen3-1.7B in bf16 on CUDA...")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )

    print("\n=== [1/3] Evaluating FROZEN Zero-Shot Qwen3-1.7B on 160 unseen-template test tasks ===")
    frozen_res = evaluate_model(model, tokenizer, test_items, batch_size=8)
    print(json.dumps({k: v for k, v in frozen_res.items() if k != "sample_failures"}, indent=2, ensure_ascii=False))

    print("\n=== [2/3] Training LoRA SFT on 1,400 train examples (RTX 4060 8GB, bf16 + grad checkpointing) ===")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = SFTContractDataset(train_items, tokenizer, max_len=384)
    loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    epochs = 2
    grad_accum = 8
    total_steps = math.ceil(len(loader) / grad_accum) * epochs
    optim = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(10, total_steps // 10), num_training_steps=total_steps)

    t_train = time.time()
    model.train()
    step = 0
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        n_batches = 0
        optim.zero_grad()
        for bi, batch in enumerate(loader, 1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.item())
            n_batches += 1
            if bi % grad_accum == 0 or bi == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
                if step % 25 == 0 or step == total_steps:
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(f"  Epoch {ep}/{epochs} | step {step}/{total_steps} | loss={ep_loss/n_batches:.4f} | peak_vram={peak_gb:.2f} GiB")

    train_sec = round(time.time() - t_train, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"LoRA training finished in {train_sec}s (peak VRAM: {peak_vram_gb} GiB)")

    adapter_dir = OUT_DIR / "qwen3_1.7b_contract_lora"
    model.save_pretrained(str(adapter_dir))
    model.config.use_cache = True
    model.gradient_checkpointing_disable()

    print("\n=== [3/3] Evaluating LoRA-SFT Qwen3-1.7B on the SAME 160 unseen-template test tasks ===")
    sft_res = evaluate_model(model, tokenizer, test_items, batch_size=8)
    print(json.dumps({k: v for k, v in sft_res.items() if k != "sample_failures"}, indent=2, ensure_ascii=False))

    report = {
        "train_examples": len(train_items),
        "test_examples": len(test_items),
        "train_wall_sec": train_sec,
        "peak_vram_gib": peak_vram_gb,
        "frozen_zero_shot": frozen_res,
        "lora_sft": sft_res,
    }
    (OUT_DIR / "contract_lora_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full contract comparison to {OUT_DIR / 'contract_lora_eval.json'}")


if __name__ == "__main__":
    main()
