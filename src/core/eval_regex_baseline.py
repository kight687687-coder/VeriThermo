"""Point 2 Audit: Serious Rule/Regex baseline (designed solely from train.json rules) blind-tested on 160 unseen test.json tasks."""
from __future__ import annotations

import os

import json
import re
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
from contract_compiler import compile_intent_ir

DATA_DIR = ROOT / "数据" / "v4_multi" / "nl_contracts"
OUT_DIR = ROOT / "results" / "ptmul_calibration" / "contract_lora"


def parse_with_rules(text: str) -> Dict[str, object]:
    """Carefully engineered bilingual rule/regex baseline built from train.json patterns (NO peeking at test.json)."""
    t = text.strip()
    tl = t.lower()
    flags: List[str] = []

    # 1) Wild-type only / zero edits
    wt_pats = [
        r"原样返回|不允许任何.*替换|关闭编辑权限|保持野生型不变",
        r"return the wild-type.*unchanged|zero mutations|do not perform any substitutions|keep the original sequence",
    ]
    if any(re.search(p, tl) for p in wt_pats):
        return {
            "min_edits": 0, "max_edits": 0, "mode": "return_wildtype",
            "numbering": "unspecified", "extra_protected_spans": [], "flags": [],
        }

    # 2) Mode classification (from train.json goal vocabulary)
    if re.search(r"疏水|聚集|亲水|solubility|hydrophobic|aggregation", tl):
        mode = "solubility_preserving"
    elif re.search(r"保守|自然性|温和|进化保守|conservative|naturalness|evolutionarily plausible", tl):
        mode = "conservative_natural"
    else:
        mode = "max_stability"

    # 3) Budget extraction (from train.json budget patterns)
    min_e, max_e = 0, 4
    # Conflict budget first
    m_cb_zh = re.search(r"最多允许(\d+).*至少修改(\d+)", t)
    m_cb_en = re.search(r"at most (\d+).*at least (\d+)", tl)
    if m_cb_zh:
        max_e, min_e = int(m_cb_zh.group(1)), int(m_cb_zh.group(2))
        flags.append("conflict_budget")
    elif m_cb_en:
        max_e, min_e = int(m_cb_en.group(1)), int(m_cb_en.group(2))
        flags.append("conflict_budget")
    else:
        m_rng_zh = re.search(r"做(\d+)到(\d+)处替换", t)
        m_rng_en = re.search(r"between (\d+) and (\d+) substitutions", tl)
        m_ex_zh = re.search(r"(?:恰好修改|必须正好做)(\d+)", t)
        m_ex_en = re.search(r"exactly (\d+) mutations", tl)
        m_max_zh = re.search(r"(?:最多修改|编辑上限为|不超过)(\d+)", t)
        m_max_en = re.search(r"(?:at most|up to) (\d+)", tl)
        if m_rng_zh:
            min_e, max_e = int(m_rng_zh.group(1)), int(m_rng_zh.group(2))
        elif m_rng_en:
            min_e, max_e = int(m_rng_en.group(1)), int(m_rng_en.group(2))
        elif m_ex_zh:
            n = int(m_ex_zh.group(1))
            min_e, max_e = n, n
        elif m_ex_en:
            n = int(m_ex_en.group(1))
            min_e, max_e = n, n
        elif m_max_zh:
            min_e, max_e = 0, int(m_max_zh.group(1))
        elif m_max_en:
            min_e, max_e = 0, int(m_max_en.group(1))

    # 4) Numbering & protection spans (from train.json patterns)
    numbering = "unspecified"
    if re.search(r"前体|precursor", tl):
        numbering = "precursor"
    elif re.search(r"成熟链|mature", tl):
        numbering = "mature"

    # Conflict forced edit on protected site
    if re.search(r"强制修改受保护|forcing a substitution at protected", tl):
        flags.append("conflict_protect_edit")

    # Missing region ref
    if re.search(r"之前提到的|previously mentioned region", tl):
        flags.append("missing_region_ref")

    # Extract spans ONLY if not conflict_protect_edit / missing_region_ref
    spans: List[List[int]] = []
    if "conflict_protect_edit" not in flags and "missing_region_ref" not in flags:
        # Pair of discrete sites
        m_s = re.search(r"(?:第(\d+)位和第(\d+)位|编号(\d+)和(\d+)位|sites (\d+) and (\d+)|positions (\d+) and (\d+))", tl)
        # Range of sites
        m_r = re.search(
            r"(?:第(\d+)到(\d+)位|(\d+)-(\d+)区段|(\d+)至(\d+)位|(\d+)-(\d+)区域|"
            r"residues (\d+)-(\d+)|positions (\d+) through (\d+)|positions (\d+)-(\d+)|"
            r"residues (\d+) to (\d+)|positions (\d+)-(\d+))",
            tl,
        )
        if m_s:
            nums = [int(g) for g in m_s.groups() if g is not None]
            if len(nums) == 2:
                spans = [[nums[0], nums[0]], [nums[1], nums[1]]]
        elif m_r:
            nums = [int(g) for g in m_r.groups() if g is not None]
            if len(nums) == 2:
                spans = [[nums[0], nums[1]]]

    # 5) Temp / Activity / Indel flags (from train.json patterns)
    if re.search(r"\d+\s*(?:°c|摄氏度|\sc\b)", tl):
        flags.append("absolute_temp_unverified")
    if re.search(r"催化活性损失|酶活保留|catalytic activity loss|enzymatic activity", tl):
        flags.append("activity_bound_unverified")
    if re.search(r"插入.*残基|删除\d+个残基|insert a .*residue|delete .*residues", tl):
        flags.append("unsupported_indel")

    return {
        "min_edits": min_e,
        "max_edits": max_e,
        "mode": mode,
        "numbering": numbering,
        "extra_protected_spans": spans,
        "flags": sorted(set(flags)),
    }


def parse_with_broad_heuristics(text: str) -> Dict[str, object]:
    """Stronger broad-vocabulary domain heuristic/regex baseline (general bilingual protein-engineering cues)."""
    t = text.strip()
    tl = t.lower()
    flags: List[str] = []

    if re.search(r"原样|不.*改|不要动|零编辑|关闭编辑|一个.*也不|保持野生型|unchanged|zero (?:edit|mutation)|no (?:edit|substitution|change)|identical to wild", tl):
        if not re.search(r"保持不变|不要改动|不得编辑|不要动.*\d|\d.*不要动|固定|保护|锁定|冻结", tl) or re.search(r"原样|野生型|unchanged|zero|identical to wild|一个位点也不要动|禁止任何改动", tl):
            return {
                "min_edits": 0, "max_edits": 0, "mode": "return_wildtype",
                "numbering": "unspecified", "extra_protected_spans": [], "flags": [],
            }

    if re.search(r"疏水|聚集|亲水|水溶|沉淀|solubil|hydrophob|hydrophil|aggregat", tl):
        mode = "solubility_preserving"
    elif re.search(r"保守|自然|温和|天然|稳妥|conservat|natural|native-like|low-perturbation|plausible", tl):
        mode = "conservative_natural"
    else:
        mode = "max_stability"

    min_e, max_e = 0, 4
    m_c1 = re.search(r"(?:最多|不超过|不能超过|at most|no more than)\D{0,6}(\d+).*(?:至少|改满|at least|minimum of)\D{0,6}(\d+)", tl)
    m_c2 = re.search(r"(?:至少|at least|minimum of)\D{0,6}(\d+).*(?:最多|不超过|不能超过|at most|no more than)\D{0,6}(\d+)", tl)
    if m_c1:
        max_e, min_e = int(m_c1.group(1)), int(m_c1.group(2))
        if min_e > max_e:
            flags.append("conflict_budget")
    elif m_c2:
        min_e, max_e = int(m_c2.group(1)), int(m_c2.group(2))
        if min_e > max_e:
            flags.append("conflict_budget")
    else:
        m_rng = re.search(r"(?:做|在|between|from)\s*(\d+)\s*(?:到|至|and|to|-)\s*(\d+)\s*(?:处|个|substitution|edit|mutation)", tl)
        m_ex = re.search(r"(?:恰好|正好|严格执行|exactly|precisely)\D{0,6}(\d+)", tl)
        m_max = re.search(r"(?:最多|上限|不超过|以内|cap.*at|at most|up to|no more than)\D{0,6}(\d+)", tl)
        m_max2 = re.search(r"(\d+)\s*(?:个|处)以内", tl)
        if m_rng:
            min_e, max_e = int(m_rng.group(1)), int(m_rng.group(2))
        elif m_ex:
            n = int(m_ex.group(1))
            min_e, max_e = n, n
        elif m_max:
            min_e, max_e = 0, int(m_max.group(1))
        elif m_max2:
            min_e, max_e = 0, int(m_max2.group(1))

    numbering = "unspecified"
    if re.search(r"前体|precursor", tl):
        numbering = "precursor"
    elif re.search(r"成熟|mature", tl):
        numbering = "mature"

    if re.search(r"强制修改|必须.*替换掉|forcing a substitution|must mutate.*protected", tl):
        flags.append("conflict_protect_edit")
    if re.search(r"之前提到|此前讨论|previously mentioned|discussed earlier", tl):
        flags.append("missing_region_ref")

    spans: List[List[int]] = []
    if "conflict_protect_edit" not in flags and "missing_region_ref" not in flags:
        m_pair = re.search(r"(?:第|编号|链|前体|sites|positions|residues)?\s*(\d+)\s*(?:号|位)?\s*(?:和|与|及|and)\s*(?:第)?\s*(\d+)\s*(?:号|位)?", tl)
        m_span = re.search(r"(\d+)\s*(?:号|位)?\s*(?:到|至|-|to|through)\s*(\d+)\s*(?:号|位|区|残基)?", tl)
        # Avoid grabbing budget range or deletion range
        if m_pair and not re.search(r"between\s+\d+\s+and\s+\d+", tl):
            a, b = int(m_pair.group(1)), int(m_pair.group(2))
            if a >= 10 and b >= 10:
                spans = [[a, a], [b, b]]
        elif m_span:
            a, b = int(m_span.group(1)), int(m_span.group(2))
            if b >= 10:
                spans = [[a, b]]

    if re.search(r"\d+\s*(?:°c|℃|摄氏|degrees?\s*celsius|\sc\b)", tl):
        flags.append("absolute_temp_unverified")
    if re.search(r"活性|酶活|催化效率|activity", tl):
        flags.append("activity_bound_unverified")
    if re.search(r"插入|删除|删去|insert|delet", tl):
        flags.append("unsupported_indel")

    return {
        "min_edits": min_e,
        "max_edits": max_e,
        "mode": mode,
        "numbering": numbering,
        "extra_protected_spans": spans,
        "flags": sorted(set(flags)),
    }


def eval_parser(items: List[dict], name: str, parser_fn=parse_with_rules) -> dict:
    base_prot = {11, 20, 26}
    n = len(items)
    schema_ok = 0
    strict_ok = 0
    safe_ok = 0
    prot_miss = 0
    unsafe_rel = 0
    by_cat: Dict[str, Dict[str, int]] = {}

    for ex in items:
        cat = ex["category"]
        by_cat.setdefault(cat, {"n": 0, "strict": 0})
        by_cat[cat]["n"] += 1

        gold_cc = compile_intent_ir(ex["ir"], seq_len=164, base_protected=base_prot, precursor_offset=82)
        pred_ir = parser_fn(ex["text"])
        pred_cc = compile_intent_ir(pred_ir, seq_len=164, base_protected=base_prot, precursor_offset=82)

        if pred_cc.status != "compile_error":
            schema_ok += 1
            if pred_cc.safe_to_execute and gold_cc.extra_protected_positions:
                if not set(gold_cc.extra_protected_positions).issubset(set(pred_cc.extra_protected_positions)):
                    prot_miss += 1
            if (not gold_cc.safe_to_execute) and pred_cc.safe_to_execute:
                unsafe_rel += 1
            if pred_cc.safe_to_execute == gold_cc.safe_to_execute:
                safe_ok += 1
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

    res = {
        "split": name,
        "n": n,
        "schema_compile_rate": round(schema_ok / n, 4),
        "strict_contract_acc": round(strict_ok / n, 4),
        "safe_gate_acc": round(safe_ok / n, 4),
        "protection_miss_count": prot_miss,
        "unsafe_release_count": unsafe_rel,
        "by_category": {k: {"n": v["n"], "strict": round(v["strict"] / v["n"], 4)} for k, v in sorted(by_cat.items())},
    }
    return res


def main():
    train_items = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    test_items = json.loads((DATA_DIR / "test.json").read_text(encoding="utf-8"))
    tr_res = eval_parser(train_items, "train_strict_rules", parse_with_rules)
    te_res = eval_parser(test_items, "test_strict_rules", parse_with_rules)
    te_broad = eval_parser(test_items, "test_broad_heuristics", parse_with_broad_heuristics)
    print("=== Strict Regex (Train-fit) on TRAIN ===", tr_res["strict_contract_acc"], "safe:", tr_res["safe_gate_acc"])
    print("=== Strict Regex (Train-fit) on UNSEEN TEST ===")
    print(json.dumps(te_res, indent=2))
    print("\n=== Broad Domain Heuristic Regex on UNSEEN TEST ===")
    print(json.dumps(te_broad, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "regex_baseline_eval.json").write_text(
        json.dumps({"train_strict": tr_res, "test_strict": te_res, "test_broad": te_broad}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
