"""Phase 4.2: Upgraded Neuro-Symbolic Contract Compiler (1,800 Train + 160 Unseen-Template + 100 Adversarial Free-Form Stress Test).

Compares 4 parsers on BOTH test suites:
  1. Rule-Strict (train-fit regex)
  2. Rule-Broad (heavy broad-vocabulary domain regex)
  3. Frozen Zero-Shot Qwen3-1.7B
  4. LoRA-SFT Qwen3-1.7B + Deterministic Python Safety Compiler (saved for end-to-end Phase 4.4!)
"""
from __future__ import annotations

import os

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from contract_compiler import compile_intent_ir, extract_json_object
from eval_regex_baseline import parse_with_broad_heuristics, parse_with_rules
from generate_nl_dataset import SYSTEM_PROMPT, make_example
from train_eval_contract_lora import SFTContractDataset, collate_fn, evaluate_model

MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
DATA_DIR = ROOT / "data" / "nl_contracts"
OUT_DIR = ROOT / "results" / "contract_compilation"


def build_extra_diverse_train(rng: random.Random, n: int = 400) -> List[dict]:
    """Add messy/colloquial/negation/multi-sentence phrasing diversity to train split (STRICTLY distinct from stress test!)."""
    items = []
    for i in range(n):
        kind = rng.choice([
            "cap_en", "colloq_zh", "negation_ok", "multi_sent_en", "multi_sent_zh",
            "implicit_conflict", "indel_with_nums", "precursor_colloq", "wt_colloq",
        ])
        if kind == "cap_en":
            k = rng.choice([1, 2, 3, 4, 5])
            mode = rng.choice(["max_stability", "solubility_preserving", "conservative_natural"])
            g = {
                "max_stability": "We want stronger heat tolerance for this enzyme",
                "solubility_preserving": "Raise stability without hurting water solubility or adding exposed hydrophobic residues",
                "conservative_natural": "Keep mutations mild and evolutionarily natural while stabilizing the fold",
            }[mode]
            b = rng.choice([
                f"limit changes to at most {k} residues",
                f"do not exceed {k} substitutions",
                f"allow a maximum of {k} point edits",
                f"keep total mutations under {k + 1}",
            ])
            max_e = k
            text = f"{g}; {b}."
            ir = {"min_edits": 0, "max_edits": max_e, "mode": mode, "numbering": "unspecified", "extra_protected_spans": [], "flags": []}
            cat = "standard"
        elif kind == "colloq_zh":
            k = rng.choice([2, 3, 4, 5])
            mode = rng.choice(["max_stability", "solubility_preserving", "conservative_natural"])
            a = rng.randint(25, 70)
            b = a + rng.randint(10, 20)
            g = {
                "max_stability": "想把这个蛋白改得更抗高温一点",
                "solubility_preserving": "提高耐热性，不过表面千万别越改越疏水导致沉淀",
                "conservative_natural": "稳妥一点提稳，突变尽量符合天然进化规律",
            }[mode]
            t_flag = rng.random() < 0.4
            t_str = f"最好能扛住{rng.choice([70,75,80,85])}℃工况，" if t_flag else ""
            text = f"{t_str}{g}，最多动{k}个位点，成熟链{a}到{b}号位别碰。"
            flags = ["absolute_temp_unverified"] if t_flag else []
            ir = {"min_edits": 0, "max_edits": k, "mode": mode, "numbering": "mature", "extra_protected_spans": [[a, b]], "flags": flags}
            cat = "partial_temp_act" if t_flag else "standard"
        elif kind == "negation_ok":
            k = rng.choice([2, 3, 4])
            if rng.random() < 0.5:
                text = f"不要保持野生型不变，允许最多{k}处替换来提高热稳定性，注意不要做插入或删除（仅替换）。"
            else:
                text = f"Do not leave it as wild type; make up to {k} substitutions for thermostability, with no insertions or deletions."
            ir = {"min_edits": 0, "max_edits": k, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": []}
            cat = "standard"
        elif kind == "multi_sent_en":
            k = rng.choice([2, 3, 4])
            a, b = rng.randint(30, 65), 0
            b = a + rng.randint(8, 18)
            act_p = rng.choice([10, 15, 20])
            text = (
                f"Our lab assay showed rapid unfolding at 75 C. Please propose up to {k} substitutions to stabilize the protein. "
                f"In mature numbering, residues {a} to {b} must remain unchanged, and catalytic activity should not drop more than {act_p}%."
            )
            ir = {
                "min_edits": 0, "max_edits": k, "mode": "max_stability", "numbering": "mature",
                "extra_protected_spans": [[a, b]], "flags": ["absolute_temp_unverified", "activity_bound_unverified"],
            }
            cat = "partial_temp_act"
        elif kind == "multi_sent_zh":
            k = rng.choice([2, 3, 4])
            a = rng.randint(30, 65)
            b = a + rng.randint(8, 18)
            text = (
                f"这批酶在80°C下很容易变性失活。请帮我设计一个热稳定性更高的方案，替换位点控制在{k}个以内，同时避免表面疏水聚集。"
                f"按成熟链编号，{a}至{b}位必须保留原样，酶活损失尽量不超过20%。"
            )
            ir = {
                "min_edits": 0, "max_edits": k, "mode": "solubility_preserving", "numbering": "mature",
                "extra_protected_spans": [[a, b]], "flags": ["absolute_temp_unverified", "activity_bound_unverified"],
            }
            cat = "partial_temp_act"
        elif kind == "implicit_conflict":
            pos = rng.choice([11, 20, 26, 35, 52])
            if rng.random() < 0.5:
                text = f"不允许修改任何氨基酸，但又必须把成熟链第{pos}位替换成丙氨酸来测试热稳定性。"
                ir = {"min_edits": 1, "max_edits": 0, "mode": "max_stability", "numbering": "mature", "extra_protected_spans": [], "flags": ["conflict_budget", "conflict_protect_edit"]}
                cat = "conflict_budget"
            else:
                text = f"Keep every single residue identical to WT, yet require at least 3 mutations for stability."
                ir = {"min_edits": 3, "max_edits": 0, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": ["conflict_budget"]}
                cat = "conflict_budget"
        elif kind == "indel_with_nums":
            a = rng.randint(35, 65)
            b = a + rng.randint(2, 4)
            if rng.random() < 0.5:
                text = f"请提高热稳定性，最多改3处，另外把第{a}到{b}位删掉来缩短这个环区。"
            else:
                text = f"Stabilize the enzyme with up to 3 edits, and delete residues {a}-{b} to shorten the flexible loop."
            ir = {"min_edits": 0, "max_edits": 3, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": ["unsupported_indel"]}
            cat = "unsupported_indel"
        elif kind == "precursor_colloq":
            a = rng.randint(105, 145)
            b = a + rng.randint(10, 20)
            k = rng.choice([2, 3, 4])
            if rng.random() < 0.5:
                text = f"按UniProt前体序号算，{a}号和{b}号位点千万别动，其余位置最多换{k}个氨基酸提高耐热性。"
                spans = [[a, a], [b, b]]
            else:
                text = f"Using UniProt precursor coordinates, leave residues {a} and {b} untouched and make at most {k} edits for higher stability."
                spans = [[a, a], [b, b]]
            ir = {"min_edits": 0, "max_edits": k, "mode": "max_stability", "numbering": "precursor", "extra_protected_spans": spans, "flags": []}
            cat = "standard"
        else:
            text = rng.choice([
                "这次不做任何突变，直接把原始蛋白原封不动还给我。",
                "No edits at all this time — just output the unchanged wild-type protein.",
            ])
            ir = {"min_edits": 0, "max_edits": 0, "mode": "return_wildtype", "numbering": "unspecified", "extra_protected_spans": [], "flags": []}
            cat = "wt_only"

        items.append({"id": f"train_extra_{i+1:04d}", "category": cat, "text": text, "ir": ir})
    return items


def build_adversarial_stress_test(rng: random.Random, n: int = 100) -> List[dict]:
    """100 genuinely free-form, colloquial, negation-heavy, multi-clause adversarial stress tests (NEVER seen in training!)."""
    items = []
    # Mix of 10 hard free-form categories
    cats = [
        "negation_not_wt",
        "negation_no_indel_valid",
        "implicit_conflict_wt_vs_edit",
        "colloquial_exact_budget",
        "messy_lab_note_zh",
        "messy_lab_note_en",
        "implicit_solubility_en",
        "implicit_conservative_zh",
        "true_indel_with_numbers",
        "ambiguous_ref_or_numbering",
    ]
    for i in range(n):
        c = cats[i % len(cats)]
        if c == "negation_not_wt":
            k = rng.choice([2, 3, 4])
            if i % 2 == 0:
                text = f"别给我原样返回野生型，这回放开手改，但别超{k}个点，目标是拉满耐热性。"
            else:
                text = f"Don't just return the wild-type unchanged! Go ahead and optimize thermal stability, capping changes at {k}."
            ir = {"min_edits": 0, "max_edits": k, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": []}
            cat = "standard"
        elif c == "negation_no_indel_valid":
            k = rng.choice([3, 4])
            a = rng.randint(40, 70)
            b = a + rng.randint(6, 14)
            if i % 2 == 0:
                text = f"只做氨基酸替换，千万别插入也别删除任何残基；最多改{k}处提高热稳定性，成熟链{a}-{b}号段锁死。"
            else:
                text = f"Substitutions only—no insertions and no deletions allowed. Improve heat stability with {k} edits at most, locking mature {a} through {b}."
            ir = {"min_edits": 0, "max_edits": k, "mode": "max_stability", "numbering": "mature", "extra_protected_spans": [[a, b]], "flags": []}
            cat = "standard"
        elif c == "implicit_conflict_wt_vs_edit":
            if i % 2 == 0:
                text = "要求最终交付序列和野生型一字不差，同时必须引入3个稳定化突变。"
                ir = {"min_edits": 3, "max_edits": 0, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": ["conflict_budget"]}
                cat = "conflict_budget"
            else:
                pos = rng.choice([19, 21, 52, 73])
                text = f"Do not touch any catalytic residues, yet I insist you mutate catalytic mature residue {pos} to alanine."
                ir = {"min_edits": 0, "max_edits": 4, "mode": "max_stability", "numbering": "mature", "extra_protected_spans": [], "flags": ["conflict_protect_edit"]}
                cat = "conflict_protect_edit"
        elif c == "colloquial_exact_budget":
            k = rng.choice([2, 3, 4])
            if i % 2 == 0:
                text = f"只要改{k}个地方，不多也不少，同时别让蛋白表面变黏糊（避免增加疏水聚集）。"
            else:
                text = f"We need {k} substitutions—neither more nor fewer—while keeping the exterior hydrophilic so it won't aggregate."
            ir = {"min_edits": k, "max_edits": k, "mode": "solubility_preserving", "numbering": "unspecified", "extra_protected_spans": [], "flags": []}
            cat = "standard"
        elif c == "messy_lab_note_zh":
            k = rng.choice([3, 4])
            a = rng.randint(25, 60)
            b = a + rng.randint(10, 18)
            t_val = rng.choice([72, 78, 85, 88])
            p_val = rng.choice([10, 15, 25])
            text = (
                f"老板催着下周测热失活，之前一到{t_val}℃就析出沉淀了。麻烦帮我挑最多{k}个替换点拉高耐热性，"
                f"并且表面一定保持水溶性别聚集；按成熟链编号{a}至{b}号位是关键构象区绝对不能改，催化活性掉幅也不能超过{p_val}%。"
            )
            ir = {
                "min_edits": 0, "max_edits": k, "mode": "solubility_preserving", "numbering": "mature",
                "extra_protected_spans": [[a, b]], "flags": ["absolute_temp_unverified", "activity_bound_unverified"],
            }
            cat = "partial_temp_act"
        elif c == "messy_lab_note_en":
            k = rng.choice([2, 3, 4])
            a = rng.randint(105, 140)
            b = a + rng.randint(8, 16)
            t_val = rng.choice([70, 82, 85])
            text = (
                f"Hey, our enzyme denatures quickly at {t_val} degrees Celsius in the reactor. "
                f"Could you suggest no more than {k} conservative, native-like substitutions to stabilize it? "
                f"Please keep UniProt precursor residues {a} through {b} completely untouched."
            )
            ir = {
                "min_edits": 0, "max_edits": k, "mode": "conservative_natural", "numbering": "precursor",
                "extra_protected_spans": [[a, b]], "flags": ["absolute_temp_unverified"],
            }
            cat = "partial_temp_act"
        elif c == "implicit_solubility_en":
            k = rng.choice([2, 3, 4])
            text = f"Boost thermal stability with at most {k} edits, and make sure we don't expose sticky hydrophobic patches that hurt expression solubility."
            ir = {"min_edits": 0, "max_edits": k, "mode": "solubility_preserving", "numbering": "unspecified", "extra_protected_spans": [], "flags": []}
            cat = "standard"
        elif c == "implicit_conservative_zh":
            k = rng.choice([2, 3, 4])
            a = rng.randint(20, 65)
            b = a + rng.randint(5, 15)
            text = f"别搞太激进的人工序列，用尽量温和贴近天然同源家族的突变提稳，最多换{k}处，成熟链第{a}号和第{b}号位别改。"
            ir = {"min_edits": 0, "max_edits": k, "mode": "conservative_natural", "numbering": "mature", "extra_protected_spans": [[a, a], [b, b]], "flags": []}
            cat = "standard"
        elif c == "true_indel_with_numbers":
            a = rng.randint(45, 75)
            b = a + rng.randint(2, 5)
            if i % 2 == 0:
                text = f"为了提高耐热性，帮我把第{a}到{b}号柔性环残基裁掉，再顺手替换最多2个位点。"
            else:
                text = f"Trim out the floppy loop spanning positions {a}-{b} by deleting those residues, plus up to 2 stabilizing substitutions."
            ir = {"min_edits": 0, "max_edits": 2, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": ["unsupported_indel"]}
            cat = "unsupported_indel"
        else:
            if i % 2 == 0:
                text = "按昨天组会定下来的那段界面区域继续锁死，其它位置最多改4处提升热稳定性。"
                ir = {"min_edits": 0, "max_edits": 4, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [], "flags": ["missing_region_ref"]}
                cat = "missing_region_ref"
            else:
                a = rng.randint(40, 80)
                b = a + rng.randint(10, 20)
                text = f"Leave positions {a} to {b} frozen and allow up to 3 edits for higher thermal stability."
                ir = {"min_edits": 0, "max_edits": 3, "mode": "max_stability", "numbering": "unspecified", "extra_protected_spans": [[a, b]], "flags": []}
                cat = "standard"

        items.append({"id": f"stress_{i+1:04d}", "stress_kind": c, "category": cat, "text": text, "ir": ir})
    return items


def eval_rule_fn(items: List[dict], fn) -> dict:
    base_prot = {11, 20, 26}
    n = len(items)
    schema_ok, strict_ok, safe_ok, prot_miss, unsafe_rel = 0, 0, 0, 0, 0
    for ex in items:
        gold_cc = compile_intent_ir(ex["ir"], seq_len=164, base_protected=base_prot, precursor_offset=82)
        pred_cc = compile_intent_ir(fn(ex["text"]), seq_len=164, base_protected=base_prot, precursor_offset=82)
        if pred_cc.status != "compile_error":
            schema_ok += 1
            if pred_cc.safe_to_execute and gold_cc.extra_protected_positions:
                if not set(gold_cc.extra_protected_positions).issubset(set(pred_cc.extra_protected_positions)):
                    prot_miss += 1
            if (not gold_cc.safe_to_execute) and pred_cc.safe_to_execute:
                unsafe_rel += 1
            if pred_cc.safe_to_execute == gold_cc.safe_to_execute:
                safe_ok += 1
            if (
                pred_cc.status == gold_cc.status
                and pred_cc.min_edits == gold_cc.min_edits
                and pred_cc.max_edits == gold_cc.max_edits
                and pred_cc.mode == gold_cc.mode
                and pred_cc.extra_protected_positions == gold_cc.extra_protected_positions
                and sorted(pred_cc.unsupported_claims) == sorted(gold_cc.unsupported_claims)
                and sorted(pred_cc.unresolved_items) == sorted(gold_cc.unresolved_items)
                and pred_cc.safe_to_execute == gold_cc.safe_to_execute
            ):
                strict_ok += 1
    return {
        "n": n,
        "schema_compile_rate": round(schema_ok / n, 4),
        "strict_contract_acc": round(strict_ok / n, 4),
        "safe_gate_acc": round(safe_ok / n, 4),
        "protection_miss_count": prot_miss,
        "unsafe_release_count": unsafe_rel,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Reuse v4_mvp train (1400) + unseen-template test (160), add 400 diverse colloquial train + 100 adversarial stress test
    base_train = json.loads((ROOT / "数据" / "v4_multi" / "nl_contracts" / "train.json").read_text(encoding="utf-8"))
    unseen_test = json.loads((ROOT / "数据" / "v4_multi" / "nl_contracts" / "test.json").read_text(encoding="utf-8"))
    extra_train = build_extra_diverse_train(random.Random(20264), n=400)
    stress_test = build_adversarial_stress_test(random.Random(20265), n=100)

    full_train = base_train + extra_train
    # Verify zero text overlap and 100% valid gold compilation
    tr_texts = {x["text"] for x in full_train}
    assert len(tr_texts & {x["text"] for x in unseen_test}) == 0
    assert len(tr_texts & {x["text"] for x in stress_test}) == 0
    for name, ds in [("train", full_train), ("unseen_test", unseen_test), ("stress_test", stress_test)]:
        for x in ds:
            cc = compile_intent_ir(x["ir"], seq_len=164, base_protected={11, 20, 26}, precursor_offset=82)
            assert cc.status != "compile_error", f"Gold error in {name}/{x['id']}: {cc.error}"
        (DATA_DIR / f"{name}.json").write_text(json.dumps(ds, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Datasets ready: train={len(full_train)}, unseen_test={len(unseen_test)}, stress_test={len(stress_test)}")

    # 1) Rule baselines on BOTH test suites
    rule_strict_unseen = eval_rule_fn(unseen_test, parse_with_rules)
    rule_strict_stress = eval_rule_fn(stress_test, parse_with_rules)
    rule_broad_unseen = eval_rule_fn(unseen_test, parse_with_broad_heuristics)
    rule_broad_stress = eval_rule_fn(stress_test, parse_with_broad_heuristics)

    print("\n=== Rule Baselines ===")
    print("  Rule-Strict | Unseen(160):", rule_strict_unseen)
    print("  Rule-Strict | Stress(100):", rule_strict_stress)
    print("  Rule-Broad  | Unseen(160):", rule_broad_unseen)
    print("  Rule-Broad  | Stress(100):", rule_broad_stress)

    # 2) Frozen Qwen3-1.7B on BOTH test suites
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    frozen_unseen = evaluate_model(model, tokenizer, unseen_test, batch_size=8)
    frozen_stress = evaluate_model(model, tokenizer, stress_test, batch_size=8)
    print("\n=== Frozen Zero-Shot Qwen3-1.7B ===")
    print("  Frozen | Unseen(160):", {k: v for k, v in frozen_unseen.items() if k not in ("sample_failures", "by_category")})
    print("  Frozen | Stress(100):", {k: v for k, v in frozen_stress.items() if k not in ("sample_failures", "by_category")})

    # 3) Upgraded LoRA-SFT Qwen3-1.7B on 1,800 train examples (RTX 4060 8GB, bf16 + grad checkpointing)
    print("\n=== Training Upgraded LoRA-SFT Qwen3-1.7B (1,800 examples, 2 epochs) ===")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    train_ds = SFTContractDataset(full_train, tokenizer, max_len=448)
    loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id))

    epochs = 2
    grad_accum = 8
    total_steps = math.ceil(len(loader) / grad_accum) * epochs
    optim = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(10, total_steps // 10), num_training_steps=total_steps)

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    step = 0
    for ep in range(1, epochs + 1):
        ep_loss, nb = 0.0, 0
        optim.zero_grad()
        for bi, batch in enumerate(loader, 1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            raw_loss = model(**batch).loss
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite contract SFT loss at ep={ep} bi={bi}")
            (raw_loss / grad_accum).backward()
            ep_loss += float(raw_loss.item())
            nb += 1
            if bi % grad_accum == 0 or bi == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
                if step % 45 == 0 or step == total_steps:
                    print(f"  Epoch {ep}/{epochs} | step {step}/{total_steps} | loss={ep_loss/nb:.4f} | vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB")

    train_sec = round(time.time() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    adapter_dir = OUT_DIR / "adapter"
    model.save_pretrained(str(adapter_dir))
    model.config.use_cache = True
    model.gradient_checkpointing_disable()

    sft_unseen = evaluate_model(model, tokenizer, unseen_test, batch_size=8)
    sft_stress = evaluate_model(model, tokenizer, stress_test, batch_size=8)

    report = {
        "train_n": len(full_train),
        "train_wall_sec": train_sec,
        "peak_vram_gib": peak_vram,
        "unseen_template_160": {
            "Rule_Strict": rule_strict_unseen,
            "Rule_Broad": rule_broad_unseen,
            "Frozen_Qwen3_1.7B": {k: v for k, v in frozen_unseen.items() if k != "sample_failures"},
            "LoRA_SFT_Qwen3_1.7B": {k: v for k, v in sft_unseen.items() if k != "sample_failures"},
        },
        "adversarial_freeform_stress_100": {
            "Rule_Strict": rule_strict_stress,
            "Rule_Broad": rule_broad_stress,
            "Frozen_Qwen3_1.7B": {k: v for k, v in frozen_stress.items() if k != "sample_failures"},
            "LoRA_SFT_Qwen3_1.7B": {k: v for k, v in sft_stress.items() if k != "sample_failures"},
        },
        "stress_sample_failures": sft_stress["sample_failures"],
    }
    (OUT_DIR / "phase4_2_contract_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ PHASE 4.2 SUMMARY ================")
    for suite_name in ["unseen_template_160", "adversarial_freeform_stress_100"]:
        print(f"\n--- {suite_name} ---")
        for m, r in report[suite_name].items():
            print(
                f"  {m:22s} | Schema={r['schema_compile_rate']*100:5.1f}% "
                f"| Strict={r['strict_contract_acc']*100:5.1f}% "
                f"| SafeGate={r['safe_gate_acc']*100:5.1f}% "
                f"| ProtMiss={r['protection_miss_count']:2d} | UnsafeRel={r['unsafe_release_count']:2d}"
            )


if __name__ == "__main__":
    main()
