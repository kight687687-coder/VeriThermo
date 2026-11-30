"""Neuro-Symbolic Constraint Compiler for v4: clean minimal Intent IR + deterministic Python safety compiler."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

VALID_MODES = {
    "max_stability",
    "solubility_preserving",
    "conservative_natural",
    "return_wildtype",
}
VALID_NUMBERING = {"mature", "precursor", "unspecified"}
VALID_FLAGS = {
    "absolute_temp_unverified",
    "activity_bound_unverified",
    "unsupported_indel",
    "conflict_budget",
    "conflict_protect_edit",
    "missing_region_ref",
    "numbering_ambiguous",
}


@dataclass
class CompiledContract:
    status: str  # supported | partial_support | unsupported_scope | conflicting_constraints | needs_clarification | compile_error
    min_edits: int
    max_edits: int
    mode: str
    protected_positions: List[int]
    extra_protected_positions: List[int]
    unsupported_claims: List[str]
    unresolved_items: List[str]
    safe_to_execute: bool
    warnings: List[str]
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def extract_json_object(raw_text: str) -> Optional[dict]:
    """Robustly extract first JSON object from model output without mutating semantics."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def compile_intent_ir(
    ir: Dict[str, Any],
    seq_len: int,
    base_protected: Set[int],
    precursor_offset: int = 0,
    max_supported_edits: int = 5,
    valid_resnums: Optional[Set[int]] = None,
) -> CompiledContract:
    """Deterministically compile minimal LLM Intent IR into a verified executable editing contract."""
    required_keys = {"min_edits", "max_edits", "mode", "numbering", "extra_protected_spans", "flags"}
    missing = required_keys - set(ir.keys())
    if missing:
        return CompiledContract(
            status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
            protected_positions=sorted(base_protected), extra_protected_positions=[],
            unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
            warnings=[], error=f"missing_keys:{sorted(missing)}",
        )

    try:
        min_e = int(ir["min_edits"])
        max_e = int(ir["max_edits"])
    except Exception:
        return CompiledContract(
            status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
            protected_positions=sorted(base_protected), extra_protected_positions=[],
            unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
            warnings=[], error="non_integer_edit_bounds",
        )

    mode = str(ir["mode"])
    numbering = str(ir["numbering"])
    raw_spans = ir["extra_protected_spans"]
    raw_flags = ir["flags"]

    if mode not in VALID_MODES or numbering not in VALID_NUMBERING:
        return CompiledContract(
            status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
            protected_positions=sorted(base_protected), extra_protected_positions=[],
            unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
            warnings=[], error=f"invalid_enum:mode={mode},numbering={numbering}",
        )
    if not isinstance(raw_spans, list) or not isinstance(raw_flags, list):
        return CompiledContract(
            status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
            protected_positions=sorted(base_protected), extra_protected_positions=[],
            unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
            warnings=[], error="spans_or_flags_not_list",
        )

    flags = [str(f) for f in raw_flags if str(f) in VALID_FLAGS]
    unknown_flags = [str(f) for f in raw_flags if str(f) not in VALID_FLAGS]
    if unknown_flags:
        return CompiledContract(
            status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
            protected_positions=sorted(base_protected), extra_protected_positions=[],
            unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
            warnings=[], error=f"unknown_flags:{unknown_flags}",
        )

    # Expand and map coordinate spans deterministically in Python (LLM never does coordinate arithmetic!)
    extra_prot: Set[int] = set()
    warnings: List[str] = []
    unresolved: List[str] = []

    if raw_spans:
        if numbering == "unspecified" and precursor_offset != 0:
            # Ambiguous coordinate system when precursor offset exists!
            if "numbering_ambiguous" not in flags:
                flags.append("numbering_ambiguous")
        else:
            offset = precursor_offset if numbering == "precursor" else 0
            for span in raw_spans:
                if not (isinstance(span, list) and len(span) == 2):
                    return CompiledContract(
                        status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
                        protected_positions=sorted(base_protected), extra_protected_positions=[],
                        unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
                        warnings=[], error=f"malformed_span:{span}",
                    )
                s_raw, e_raw = int(span[0]), int(span[1])
                lo, hi = min(s_raw, e_raw) - offset, max(s_raw, e_raw) - offset
                if lo < 1 or hi > seq_len:
                    return CompiledContract(
                        status="compile_error", min_edits=0, max_edits=0, mode="return_wildtype",
                        protected_positions=sorted(base_protected), extra_protected_positions=[],
                        unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
                        warnings=[], error=f"span_out_of_range:{[lo, hi]}_for_len_{seq_len}",
                    )
                for pos in range(lo, hi + 1):
                    if valid_resnums is None or pos in valid_resnums:
                        extra_prot.add(pos)

    all_prot = sorted(set(base_protected) | extra_prot)

    # Priority resolution (deterministic, zero ambiguity):
    # 1) Conflicting constraints
    if min_e < 0 or max_e < 0 or min_e > max_e or "conflict_budget" in flags or "conflict_protect_edit" in flags:
        return CompiledContract(
            status="conflicting_constraints",
            min_edits=min_e, max_edits=max_e, mode=mode,
            protected_positions=all_prot, extra_protected_positions=sorted(extra_prot),
            unsupported_claims=[], unresolved_items=[], safe_to_execute=False,
            warnings=["Conflicting edit bounds or forced modification of protected residues."],
        )

    # 2) Unsupported scope (indels or budget beyond supported ceiling when min_edits > ceiling)
    unsupported: List[str] = []
    if "unsupported_indel" in flags:
        unsupported.append("insertion_or_deletion")
    if min_e > max_supported_edits:
        unsupported.append(f"min_edits_exceeds_limit_{max_supported_edits}")
    if unsupported:
        return CompiledContract(
            status="unsupported_scope",
            min_edits=min_e, max_edits=max_e, mode=mode,
            protected_positions=all_prot, extra_protected_positions=sorted(extra_prot),
            unsupported_claims=unsupported, unresolved_items=[], safe_to_execute=False,
            warnings=["Requested operation outside substitution-only editing scope."],
        )

    # 3) Needs clarification (ambiguous numbering or dangling region reference)
    if "missing_region_ref" in flags:
        unresolved.append("missing_region_reference")
    if "numbering_ambiguous" in flags:
        unresolved.append("numbering_unspecified")
    if unresolved:
        return CompiledContract(
            status="needs_clarification",
            min_edits=min_e, max_edits=max_e, mode=mode,
            protected_positions=all_prot, extra_protected_positions=sorted(extra_prot),
            unsupported_claims=[], unresolved_items=unresolved, safe_to_execute=False,
            warnings=["Clarification required before editing."],
        )

    # 4) Partial support (e.g., absolute operating temperature 85C or activity bound cannot be wet-lab verified)
    partial_claims: List[str] = []
    if "absolute_temp_unverified" in flags:
        partial_claims.append("absolute_operating_temperature")
        warnings.append("Absolute operating temperature cannot be experimentally verified in silico; optimizing relative thermostability.")
    if "activity_bound_unverified" in flags:
        partial_claims.append("activity_loss_bound")
        warnings.append("Catalytic activity retention is not directly verified; catalytic shell protected.")

    eff_max = min(max_e, max_supported_edits)
    if max_e > max_supported_edits:
        warnings.append(f"Capped max_edits from {max_e} to {max_supported_edits}.")

    if max_e == 0:
        mode = "return_wildtype"

    status = "partial_support" if partial_claims else "supported"
    return CompiledContract(
        status=status,
        min_edits=min_e,
        max_edits=eff_max,
        mode=mode,
        protected_positions=all_prot,
        extra_protected_positions=sorted(extra_prot),
        unsupported_claims=partial_claims,
        unresolved_items=[],
        safe_to_execute=True,
        warnings=warnings,
    )


if __name__ == "__main__":
    # Quick self-tests
    c1 = compile_intent_ir(
        {"min_edits": 0, "max_edits": 4, "mode": "solubility_preserving", "numbering": "precursor",
         "extra_protected_spans": [[132, 152]], "flags": ["absolute_temp_unverified"]},
        seq_len=149, base_protected={19, 21}, precursor_offset=82,
    )
    assert c1.status == "partial_support" and c1.safe_to_execute and 50 in c1.extra_protected_positions and 70 in c1.extra_protected_positions
    c2 = compile_intent_ir(
        {"min_edits": 3, "max_edits": 1, "mode": "max_stability", "numbering": "mature",
         "extra_protected_spans": [], "flags": ["conflict_budget"]},
        seq_len=149, base_protected={19, 21},
    )
    assert c2.status == "conflicting_constraints" and not c2.safe_to_execute
    c3 = compile_intent_ir(
        {"min_edits": 0, "max_edits": 4, "mode": "max_stability", "numbering": "unspecified",
         "extra_protected_spans": [[50, 70]], "flags": []},
        seq_len=149, base_protected={19, 21}, precursor_offset=82,
    )
    assert c3.status == "needs_clarification" and not c3.safe_to_execute
    print("contract_compiler.py self-tests PASSED!")
