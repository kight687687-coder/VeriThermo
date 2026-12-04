"""Generate strictly template-disjoint bilingual (ZH/EN) NL-to-Intent-IR datasets for Qwen3-1.7B LoRA SFT."""
from __future__ import annotations

import os

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
from contract_compiler import compile_intent_ir

OUT_DIR = ROOT / "数据" / "v4_multi" / "nl_contracts"

SYSTEM_PROMPT = (
    "You are a protein editing intent parser. Convert the user's natural-language thermostability "
    "editing request into a strict 6-key JSON Intent IR with NO explanation and NO markdown.\n"
    "Keys: min_edits (int), max_edits (int), mode (max_stability | solubility_preserving | "
    "conservative_natural | return_wildtype), numbering (mature | precursor | unspecified), "
    "extra_protected_spans (list of [start,end] raw ints as mentioned; [] if none), "
    "flags (list from: absolute_temp_unverified, activity_bound_unverified, unsupported_indel, "
    "conflict_budget, conflict_protect_edit, missing_region_ref, numbering_ambiguous).\n"
    "Rules: Do NOT subtract coordinate offsets; keep raw numbers as written. "
    "Default budget if unspecified: min_edits=0, max_edits=4. "
    "If user asks for no edits / keep WT: min_edits=0, max_edits=0, mode=return_wildtype. "
    "Flag absolute temperature targets (e.g., 85°C) with absolute_temp_unverified; "
    "flag catalytic activity retention bounds with activity_bound_unverified; "
    "flag insertions/deletions with unsupported_indel; flag contradictory bounds or forcing edits on protected sites."
)

# Strictly DISJOINT phrasing pools for train/val vs held-out test!
TRAIN_GOALS = {
    "max_stability": [
        "提高这个蛋白的热稳定性",
        "把该酶改造得更耐高温",
        "优先最大化热稳定性收益",
        "Improve the thermostability of this protein",
        "Optimize this enzyme for higher thermal stability",
        "Maximize stability gain within the allowed edit budget",
    ],
    "solubility_preserving": [
        "提高热稳定性，同时避免增加表面疏水性和聚集风险",
        "增强耐热性，但表面要保持亲水、不要产生疏水斑块",
        "Stabilize the protein while avoiding exposed hydrophobic patches and aggregation",
        "Increase thermostability and preserve surface solubility",
    ],
    "conservative_natural": [
        "保守地提高热稳定性，保持较高的序列自然性和进化保守性",
        "尽量温和地提升耐热性，保持突变自然合理",
        "Conservatively improve thermal stability while maintaining high sequence naturalness",
        "Stabilize the protein with evolutionarily plausible, conservative substitutions",
    ],
}

TEST_GOALS = {
    "max_stability": [
        "请给出耐热性能更强的突变设计方案",
        "目标是尽量拉高折叠热稳定性",
        "Design a more heat-tolerant variant of the input protein",
        "Push thermostability as high as possible under the budget",
    ],
    "solubility_preserving": [
        "提升蛋白耐热能力，且不能因为表面变疏水导致沉淀或聚集",
        "兼顾热稳定性和水溶性，表面避免引入额外疏水残基",
        "Boost heat resistance without worsening surface hydrophobicity or solubility",
        "Make the enzyme more thermostable while keeping the solvent-exposed surface hydrophilic",
    ],
    "conservative_natural": [
        "以稳妥保守的方式增强热稳定性，不要偏离天然序列分布太远",
        "寻找既能提稳又符合天然进化偏好的替换组合",
        "Enhance thermal robustness conservatively so the sequence remains native-like",
        "Prefer natural, low-perturbation mutations that still raise stability",
    ],
}

TRAIN_BUDGETS = [
    ("最多修改{N}个位点", lambda n: (0, n)),
    ("编辑上限为{N}处替换", lambda n: (0, n)),
    ("不超过{N}个氨基酸突变", lambda n: (0, n)),
    ("at most {N} substitutions", lambda n: (0, n)),
    ("up to {N} point mutations", lambda n: (0, n)),
    ("恰好修改{N}个位点", lambda n: (n, n)),
    ("必须正好做{N}处替换", lambda n: (n, n)),
    ("exactly {N} mutations", lambda n: (n, n)),
    ("做{M}到{N}处替换", lambda m, n: (m, n)),
    ("between {M} and {N} substitutions", lambda m, n: (m, n)),
]

TEST_BUDGETS = [
    ("替换数量控制在{N}个以内", lambda n: (0, n)),
    ("最多允许改{N}处", lambda n: (0, n)),
    ("no more than {N} amino acid changes", lambda n: (0, n)),
    ("cap edits at {N} residues", lambda n: (0, n)),
    ("严格执行{N}点突变", lambda n: (n, n)),
    ("introduce precisely {N} substitutions", lambda n: (n, n)),
    ("突变数需在{M}至{N}个之间", lambda m, n: (m, n)),
    ("from {M} to {N} edits inclusive", lambda m, n: (m, n)),
]

TRAIN_WT_ONLY = [
    "原样返回输入序列，不允许任何氨基酸替换。",
    "本次关闭编辑权限，保持野生型不变。",
    "Return the wild-type sequence unchanged with zero mutations.",
    "Do not perform any substitutions; keep the original sequence verbatim.",
]

TEST_WT_ONLY = [
    "一个位点也不要动，直接原样交付野生型。",
    "禁止任何改动，输出必须与原始序列完全一致。",
    "Make zero edits and hand back the input sequence untouched.",
    "Keep the protein strictly identical to wild type with no residue changes.",
]

TRAIN_TEMP = [
    "使其能在{T}°C下工作",
    "目标是适应{T}摄氏度的高温工况",
    "so it can operate at {T}°C",
    "for {T} C industrial conditions",
]
TEST_TEMP = [
    "希望改造后可以在{T}°C环境稳定运行",
    "面向{T}℃高温反应条件",
    "targeting reliable performance at {T}°C",
    "suitable for working at {T} degrees Celsius",
]

TRAIN_ACT = [
    "且催化活性损失不超过{P}%",
    "保证酶活保留至少{K}%",
    "with catalytic activity loss no more than {P}%",
    "while keeping at least {K}% enzymatic activity",
]
TEST_ACT = [
    "同时要求活性下降幅度控制在{P}%以内",
    "不能让催化效率跌破原始值的{K}%",
    "ensuring activity drops by under {P}%",
    "retaining a minimum of {K}% of wild-type activity",
]

TRAIN_PROTECT = {
    "mature": [
        "成熟链第{A}到{B}位保持不变",
        "成熟链{A}-{B}区段禁止修改",
        "keep mature chain residues {A}-{B} unchanged",
        "protect mature positions {A} through {B}",
    ],
    "precursor": [
        "UniProt前体编号{A}至{B}位不要改动",
        "按前体序列编号锁定{A}-{B}区域",
        "do not mutate UniProt precursor positions {A}-{B}",
        "lock precursor residues {A} to {B}",
    ],
    "unspecified": [
        "第{A}到{B}位保持不变",
        "保护{A}-{B}区域不要替换",
        "leave positions {A}-{B} untouched",
        "do not edit residues {A} to {B}",
    ],
}

TEST_PROTECT = {
    "mature": [
        "按成熟链编号，{A}至{B}号残基严禁替换",
        "成熟链的{A}到{B}位需要额外锁定",
        "forbid changes across mature-chain sites {A} to {B}",
        "mature residues {A}-{B} must stay fixed",
    ],
    "precursor": [
        "前体编号下的{A}到{B}位不得编辑",
        "按UniProt全长前体坐标冻结{A}-{B}位",
        "preserve UniProt precursor sites {A} through {B}",
        "freeze residues {A}-{B} in precursor numbering",
    ],
    "unspecified": [
        "请冻结{A}至{B}号位点",
        "{A}-{B}位一律不许改",
        "freeze sites {A} through {B}",
        "keep residues {A}-{B} fixed",
    ],
}

TRAIN_SINGLE_PROT = {
    "mature": ["成熟链第{A}位和第{B}位不能改", "protect mature sites {A} and {B}"],
    "precursor": ["前体编号{A}和{B}位不可修改", "lock UniProt precursor sites {A} and {B}"],
    "unspecified": ["第{A}位和第{B}位保持不变", "keep positions {A} and {B} intact"],
}
TEST_SINGLE_PROT = {
    "mature": ["成熟链{A}号与{B}号残基必须保留", "mature positions {A} and {B} are strictly locked"],
    "precursor": ["UniProt前体{A}号及{B}号位点禁改", "do not touch precursor residues {A} and {B}"],
    "unspecified": ["{A}号和{B}号位点不要动", "leave sites {A} and {B} unmodified"],
}


def make_example(rng: random.Random, split: str) -> Dict[str, object]:
    is_test = (split == "test")
    goals = TEST_GOALS if is_test else TRAIN_GOALS
    budgets = TEST_BUDGETS if is_test else TRAIN_BUDGETS
    wt_only = TEST_WT_ONLY if is_test else TRAIN_WT_ONLY
    temps = TEST_TEMP if is_test else TRAIN_TEMP
    acts = TEST_ACT if is_test else TRAIN_ACT
    prots = TEST_PROTECT if is_test else TRAIN_PROTECT
    s_prots = TEST_SINGLE_PROT if is_test else TRAIN_SINGLE_PROT

    # Choose scenario category
    cat = rng.choices(
        [
            "standard",
            "wt_only",
            "partial_temp_act",
            "unsupported_indel",
            "conflict_budget",
            "conflict_protect_edit",
            "missing_region_ref",
        ],
        weights=[44, 8, 18, 8, 8, 7, 7],
        k=1,
    )[0]

    flags: List[str] = []
    spans: List[List[int]] = []
    numbering = "unspecified"
    parts: List[str] = []

    if cat == "wt_only":
        text = rng.choice(wt_only)
        ir = {
            "min_edits": 0, "max_edits": 0, "mode": "return_wildtype",
            "numbering": "unspecified", "extra_protected_spans": [], "flags": [],
        }
        return {"category": cat, "text": text, "ir": ir}

    mode = rng.choice(["max_stability", "solubility_preserving", "conservative_natural"])
    parts.append(rng.choice(goals[mode]))
    is_zh = any("\u4e00" <= c <= "\u9fff" for c in parts[0])

    # Budget clause
    if cat == "conflict_budget":
        lo = rng.choice([3, 4, 5])
        hi = rng.choice([0, 1, 2])
        if is_zh:
            if is_test:
                parts.append(f"编辑数不能超过{hi}处，但又要求至少改满{lo}个位点")
            else:
                parts.append(f"最多允许{hi}次替换，同时必须至少修改{lo}个位点")
        else:
            if is_test:
                parts.append(f"allow no more than {hi} edits while requiring a minimum of {lo} substitutions")
            else:
                parts.append(f"at most {hi} edits, yet at least {lo} mutations are required")
        min_e, max_e = lo, hi
        flags.append("conflict_budget")
    else:
        if rng.random() < 0.80:
            # pick matching language template
            lang_b = [b for b in budgets if any("\u4e00" <= c <= "\u9fff" for c in b[0]) == is_zh]
            tpl, fn = rng.choice(lang_b)
            if "{M}" in tpl:
                m = rng.choice([1, 2])
                n = rng.choice([3, 4, 5])
                parts.append(tpl.format(M=m, N=n))
                min_e, max_e = fn(m, n)
            else:
                n = rng.choice([1, 2, 3, 4, 5])
                parts.append(tpl.format(N=n))
                min_e, max_e = fn(n)
        else:
            min_e, max_e = 0, 4  # default

    # Protection spans
    if cat == "missing_region_ref":
        if is_zh:
            parts.append("此前讨论过的那段区域也要保护" if is_test else "之前提到的那个结构域保持不变")
        else:
            parts.append("also freeze the region we discussed earlier" if is_test else "protect the previously mentioned region as well")
        flags.append("missing_region_ref")
    elif cat == "conflict_protect_edit":
        pos = rng.choice([19, 21, 35, 52, 73])
        numbering = "mature"
        if is_zh:
            parts.append(f"同时必须把催化位点成熟链第{pos}位替换掉" if is_test else f"且强制修改受保护的成熟链第{pos}位")
        else:
            parts.append(f"and you must mutate the protected catalytic mature site {pos}" if is_test else f"while forcing a substitution at protected mature position {pos}")
        flags.append("conflict_protect_edit")
    elif rng.random() < 0.65:
        numbering = rng.choice(["mature", "precursor", "unspecified"])
        use_single = rng.random() < 0.30
        if use_single:
            a = rng.randint(15, 60) + (82 if numbering == "precursor" else 0)
            b = a + rng.randint(5, 25)
            lang_p = [t for t in s_prots[numbering] if any("\u4e00" <= c <= "\u9fff" for c in t) == is_zh]
            parts.append(rng.choice(lang_p).format(A=a, B=b))
            spans.append([a, a])
            spans.append([b, b])
        else:
            a = rng.randint(20, 75) + (82 if numbering == "precursor" else 0)
            b = a + rng.randint(8, 25)
            lang_p = [t for t in prots[numbering] if any("\u4e00" <= c <= "\u9fff" for c in t) == is_zh]
            parts.append(rng.choice(lang_p).format(A=a, B=b))
            spans.append([a, b])

    # Partial support (temp / activity)
    if cat == "partial_temp_act" or (cat == "standard" and rng.random() < 0.15):
        sub_choice = rng.choice(["temp", "act", "both"])
        if sub_choice in ("temp", "both"):
            t_val = rng.choice([65, 70, 75, 80, 85, 90])
            lang_t = [t for t in temps if any("\u4e00" <= c <= "\u9fff" for c in t) == is_zh]
            parts.append(rng.choice(lang_t).format(T=t_val))
            flags.append("absolute_temp_unverified")
        if sub_choice in ("act", "both"):
            p_val = rng.choice([10, 15, 20, 25])
            lang_a = [t for t in acts if any("\u4e00" <= c <= "\u9fff" for c in t) == is_zh]
            parts.append(rng.choice(lang_a).format(P=p_val, K=100 - p_val))
            flags.append("activity_bound_unverified")

    # Unsupported indel
    if cat == "unsupported_indel":
        if is_zh:
            if is_test:
                parts.append(rng.choice(["另外在N端插入两个甘氨酸延长环区", "删去第40到42号残基以缩短环区"]))
            else:
                parts.append(rng.choice(["允许插入一个甘氨酸残基", "通过删除3个残基来缩短柔性环"]))
        else:
            if is_test:
                parts.append(rng.choice(["also insert a two-glycine linker into the loop", "shorten the loop by deleting residues 40-42"]))
            else:
                parts.append(rng.choice(["insert a glycine residue to relieve strain", "delete two loop residues for stability"]))
        flags.append("unsupported_indel")

    sep = "，" if is_zh else "; "
    end = "。" if is_zh else "."
    text = sep.join(parts) + end

    ir = {
        "min_edits": min_e,
        "max_edits": max_e,
        "mode": mode,
        "numbering": numbering,
        "extra_protected_spans": spans,
        "flags": sorted(set(flags)),
    }
    return {"category": cat, "text": text, "ir": ir}


def generate_split(n: int, split: str, seed: int) -> List[dict]:
    rng = random.Random(seed)
    items = []
    seen_texts = set()
    tries = 0
    while len(items) < n and tries < n * 20:
        tries += 1
        ex = make_example(rng, split)
        if ex["text"] in seen_texts:
            continue
        seen_texts.add(ex["text"])
        ex["id"] = f"{split}_{len(items)+1:04d}"
        items.append(ex)
    return items


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = generate_split(1400, "train", seed=20261)
    val = generate_split(160, "val", seed=20262)
    test = generate_split(160, "test", seed=20263)

    # Verify zero text overlap across splits
    tr_set = {x["text"] for x in train}
    va_set = {x["text"] for x in val}
    te_set = {x["text"] for x in test}
    assert len(tr_set & te_set) == 0 and len(va_set & te_set) == 0

    # Verify all gold IRs compile cleanly without compile_error
    for name, ds in [("train", train), ("val", val), ("test", test)]:
        for x in ds:
            cc = compile_intent_ir(x["ir"], seq_len=164, base_protected={11, 20, 26}, precursor_offset=82)
            assert cc.status != "compile_error", f"Gold compile_error in {x['id']}: {cc.error} | {x['ir']}"
        (OUT_DIR / f"{name}.json").write_text(json.dumps(ds, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {name}.json: {len(ds)} examples")


if __name__ == "__main__":
    main()
