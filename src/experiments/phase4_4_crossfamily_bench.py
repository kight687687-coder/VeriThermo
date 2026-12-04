"""Phase 4.4: Formal 15-Protein Cross-Family Multi-Point Benchmark (MMseqs2 <30% Unseen Families)
+ Fixed Mode-B TEH 2.0 + End-to-End NL Contract Verification + Independent ESM-2-150M & ThermoMPNN-D Blind Audit
+ Publication-Grade Protein-Level (N=15 Independent Proteins) Wilcoxon + Holm-Bonferroni + Rank-Biserial Statistics.
"""
from __future__ import annotations

import os

import gc
import json
import math
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from peft import PeftModel
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from contract_compiler import compile_intent_ir, extract_json_object
from evoef2_wrapper import EvoEF2Oracle
from generate_nl_dataset import SYSTEM_PROMPT as CONTRACT_SYS_PROMPT
from independent_blind_eval import ESM2Scorer
from neural_priors import (
    POLAR_AA,
    BiophysicalPriorEngine,
    ProteinContext,
    mutation_additive_tmpnn_ddg,
)
from teh2_mvp import (
    CandidateItem,
    _assemble_epistasis_safe_hypothesis,
    _diagnose_and_repair,
    _select_microenv_pools,
    _teh2_site_quality,
    build_single_catalog,
    canon_key,
    compute_objective,
    eval_batch,
    get_protected_resnums,
    run_a1_teh2_norepair,
    run_m0_random,
    run_m1_topk_stacking,
    run_m2_greedy_local,
    run_m3_evo_ga,
    run_m4_bo_ucb,
)

SPLITS_JSON = ROOT / "data" / "protein_splits.json"
PDB_DIR = ROOT / "data" / "pdbs"
CACHE_DIR = ROOT / "结果" / "v4_formal" / "evoef2_cache"
OUT_DIR = ROOT / "results" / "crossfamily_benchmark"
PER_PROT_DIR = OUT_DIR / "per_protein"
MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
CONTRACT_ADAPTER = ROOT / "results" / "contract_compilation" / "adapter"

METHODS_ORDER = [
    "M0_Random",
    "M1_TopK_Stacking",
    "M4_BO_UCB",
    "M2_Greedy_Local",
    "M3_Evo_GA",
    "A1_TEH2_NoRepair",
    "M5_TEH2_Full",
]


def _select_microenv_pools_v2(catalog: List[CandidateItem], mode: str) -> Dict[str, List[CandidateItem]]:
    """Upgraded microenvironment pool decomposition with tight Mode-B solubility discipline."""
    pools = _select_microenv_pools(catalog, mode)
    if mode == "solubility_preserving":
        # Enforce tighter exposed hydrophobicity ceiling (<= 0.15) across ALL pools so repair never drifts!
        tight = {}
        for k_name, lst in pools.items():
            sub = [it for it in lst if it.hydro_surf <= 0.15]
            tight[k_name] = sub if len(sub) >= 6 else lst
        return tight
    return pools


def run_m5_teh2_full_v2(ctx, eng, oracle, catalog, k, budget, mode, rng):
    """Fixed TEH 2.0 (v2): tight Mode-B solubility discipline + physics-attributed diagnosis & anchor locking."""
    pools = _select_microenv_pools_v2(catalog, mode)
    mut_map = {it.mut: it for it in catalog}

    if mode == "solubility_preserving":
        probe_recipes = [
            ["E1_CORE_PACKING", "E3_SURFACE_POLAR", "E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR"],
            ["E1_CORE_PACKING", "E1_CORE_PACKING", "E3_SURFACE_POLAR", "E4_BOUNDARY_SHELL"],
            ["E3_SURFACE_POLAR", "E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE", "E1_CORE_PACKING"],
            ["ALL_SAFE", "E3_SURFACE_POLAR", "E1_CORE_PACKING", "E4_BOUNDARY_SHELL"],
        ]
    else:
        probe_recipes = [
            ["E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR"],
            ["E1_CORE_PACKING", "E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE"],
            ["E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR", "E1_CORE_PACKING"],
            ["ALL_SAFE", "E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE"],
        ]

    seen, history = set(), []
    mut_credit: Dict[str, List[float]] = defaultdict(list)
    bad_muts: Set[str] = set()

    # Round 1 (4 slots): Diverse Microenvironment Probing
    r1_cands = []
    for rec_env in probe_recipes:
        c = _assemble_epistasis_safe_hypothesis(
            ctx, eng, pools, rec_env, k, mode, rng, min_sep_A=8.0, mut_map=mut_map
        )
        if c:
            r1_cands.append(c)
    new_recs = eval_batch(ctx, oracle, mode, r1_cands, seen, history, budget)
    for rec in new_recs:
        for m in rec["muts"]:
            mut_credit[m].append(rec["metrics"]["reward"])

    # Rounds 2..6 (4 slots each)
    round_num = 1
    while len(history) < budget:
        round_num += 1
        for m, vals in mut_credit.items():
            if len(vals) >= 2 and float(np.mean(vals)) < -1.0:
                bad_muts.add(m)

        ranked_hist = sorted(history, key=lambda r: -r["metrics"]["reward"])
        batch = []

        # Slots 1 & 2: Targeted physics-attributed diagnosis & repair on top-2 parents (using tight pools!)
        for p_idx in range(min(2, len(ranked_hist))):
            parent = ranked_hist[p_idx]
            for _ in range(8):
                cand, _ = _diagnose_and_repair(
                    ctx, eng, pools, mut_map, parent, mut_credit, bad_muts, k, mode, rng
                )
                if cand and canon_key(cand) not in seen and canon_key(cand) not in {canon_key(x) for x in batch}:
                    batch.append(cand)
                    break

        # Slot 3: Anchor-lock recombination strictly honoring Mode-B hydro_surf <= 0.15!
        best_emp = sorted(
            [
                (float(np.mean(v)) + 0.3 * _teh2_site_quality(mut_map[m], mode), m)
                for m, v in mut_credit.items()
                if m not in bad_muts and (mode != "solubility_preserving" or mut_map[m].hydro_surf <= 0.15)
            ],
            key=lambda x: -x[0],
        )
        locked_top = []
        used_p = set()
        for _, m in best_emp:
            p = int(m[1:-1])
            if p not in used_p:
                idx_m = ctx.resnum_to_idx[p]
                if all(float(ctx.dmat[idx_m, ctx.resnum_to_idx[int(lm[1:-1])]]) >= 8.0 for lm in locked_top):
                    locked_top.append(m)
                    used_p.add(p)
                    if len(locked_top) == k - 1:
                        break
        for _ in range(8):
            cand = _assemble_epistasis_safe_hypothesis(
                ctx, eng, pools, ["ALL_SAFE"], k, mode, rng,
                min_sep_A=8.0, excluded_muts=bad_muts, locked_muts=locked_top, mut_map=mut_map
            )
            if cand and canon_key(cand) not in seen and canon_key(cand) not in {canon_key(x) for x in batch}:
                batch.append(cand)
                break

        # Slot 4: Controlled microenvironment exploration
        for _ in range(8):
            rec_env = probe_recipes[(round_num + rng.randrange(4)) % len(probe_recipes)]
            cand = _assemble_epistasis_safe_hypothesis(
                ctx, eng, pools, rec_env, k, mode, rng,
                min_sep_A=8.0, excluded_muts=bad_muts, mut_map=mut_map
            )
            if cand and canon_key(cand) not in seen and canon_key(cand) not in {canon_key(x) for x in batch}:
                batch.append(cand)
                break

        if not batch:
            break
        new_recs = eval_batch(ctx, oracle, mode, batch, seen, history, budget)
        for rec in new_recs:
            for m in rec["muts"]:
                mut_credit[m].append(rec["metrics"]["reward"])

    return history


def verify_end2end_nl_contracts(test_prots: List[dict]) -> dict:
    """Sub-stage 4.4A: Parse 30 realistic free-form NL prompts (15 unseen proteins x 2 modes) using Phase 4.2 LoRA-SFT Qwen3-1.7B."""
    if not CONTRACT_ADAPTER.exists():
        print("Contract LoRA adapter not found yet; skipping 4.4A")
        return {"skipped": True}

    print("\n=== [Sub-stage 4.4A] End-to-End Free-Form NL Contract Compilation across 15 Unseen Proteins ===")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model = PeftModel.from_pretrained(base, str(CONTRACT_ADAPTER)).eval()

    nl_tasks = []
    for idx, p in enumerate(test_prots):
        if idx % 2 == 0:
            t_max = f"请帮我把{p['name']}改造成热稳定性更高的版本，严格执行4点替换，保持催化与功能关键区不动。"
            t_sol = f"提高{p['name']}的耐热性，但必须避免表面变疏水引起沉淀聚集，恰好修改4个位点，功能位点保持不变。"
        else:
            t_max = f"Design a more heat-tolerant variant of {p['name']} using exactly 4 substitutions while keeping catalytic/binding sites untouched."
            t_sol = f"Boost the thermostability of {p['name']} with precisely 4 mutations while preserving surface solubility and avoiding exposed hydrophobic patches."
        nl_tasks.append((p, "max_stability", t_max))
        nl_tasks.append((p, "solubility_preserving", t_sol))

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": CONTRACT_SYS_PROMPT}, {"role": "user", "content": txt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for _, _, txt in nl_tasks
    ]

    compiled_ok = 0
    exact_match = 0
    records = []
    with torch.no_grad():
        for start in range(0, len(prompts), 8):
            bp = prompts[start : start + 8]
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=448).to(model.device)
            gen = model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for j, row in enumerate(gen):
                p, gold_mode, txt = nl_tasks[start + j]
                raw = tok.decode(row[in_len:], skip_special_tokens=True).strip()
                ir = extract_json_object(raw)
                cc = compile_intent_ir(ir, seq_len=p["length"], base_protected=set(p["core_sites"])) if ir else None
                ok = (cc is not None) and cc.safe_to_execute
                match = ok and (cc.mode == gold_mode) and (cc.max_edits == 4) and (cc.min_edits == 4)
                if ok:
                    compiled_ok += 1
                if match:
                    exact_match += 1
                records.append({
                    "pdb": p["key"], "gold_mode": gold_mode, "text": txt,
                    "pred_status": cc.status if cc else "json_err",
                    "pred_error": cc.error if cc else "",
                    "pred_mode": cc.mode if cc else "err",
                    "pred_bounds": [cc.min_edits, cc.max_edits] if cc else None,
                    "raw": raw[:200],
                    "safe_to_execute": ok, "exact_match": match,
                })

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  End-to-End NL Contract Compilation: safe_compiled={compiled_ok}/{len(nl_tasks)}, exact_mode_and_budget={exact_match}/{len(nl_tasks)}")
    return {"total": len(nl_tasks), "safe_compiled": compiled_ok, "exact_match": exact_match, "records": records}


def rank_biserial(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_PROT_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    test_prots = splits["test"]

    K_EDITS = 4
    BUDGET = 24
    SEEDS = [7, 19, 43]
    MODES = ["max_stability", "solubility_preserving"]

    # Sub-stage 4.4A: End-to-End Free-Form NL contract check on all 15 unseen proteins
    nl_report = verify_end2end_nl_contracts(test_prots)

    # Sub-stage 4.4B: Run all 7 methods across all 15 MMseqs2-disjoint unseen proteins (checkpointed per protein!)
    print(f"\n=== [Sub-stage 4.4B] 15-Protein Cross-Family Multi-Point Benchmark (K={K_EDITS}, B={BUDGET}, 3 Seeds) ===")
    eng = BiophysicalPriorEngine()
    all_runs: List[dict] = []
    ctxs_seq: Dict[str, Tuple[str, Dict[int, int]]] = {}
    t_all = time.time()

    for p_idx, pinfo in enumerate(test_prots, 1):
        pdb_id, chain = pinfo["pdb_id"], pinfo["chain"]
        pkey = pinfo["key"]
        pdb_path = PDB_DIR / f"{pdb_id}.pdb"
        ckpt_file = PER_PROT_DIR / f"{pkey}.json"

        oracle = EvoEF2Oracle(pdb_path, chain, CACHE_DIR / pkey)
        ctx = eng.build_context(pdb_id, oracle.clean_pdb, chain)
        ctxs_seq[pkey] = (ctx.seq, ctx.resnum_to_idx)

        if ckpt_file.exists():
            prot_runs = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"[{p_idx:2d}/15] {pkey:7s} ({pinfo['name']:22s}) -> Loaded cached {len(prot_runs)} runs")
            all_runs.extend(prot_runs)
            continue

        t_p = time.time()
        protected = get_protected_resnums(ctx, pinfo["core_sites"], shell_A=6.0)
        catalog = build_single_catalog(ctx, protected)
        print(f"\n[{p_idx:2d}/15] {pkey:7s} ({pinfo['name']:22s}) | L={len(ctx.resnums)}, prot={len(protected)}, acts={len(catalog)}, WT_E={oracle.wt_summary['total']:.1f}")

        prot_runs = []
        for mode in MODES:
            mode_r = defaultdict(list)
            for seed in SEEDS:
                methods = [
                    ("M0_Random", lambda r: run_m0_random(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M1_TopK_Stacking", lambda r: run_m1_topk_stacking(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M2_Greedy_Local", lambda r: run_m2_greedy_local(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M3_Evo_GA", lambda r: run_m3_evo_ga(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M4_BO_UCB", lambda r: run_m4_bo_ucb(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("A1_TEH2_NoRepair", lambda r: run_a1_teh2_norepair(ctx, eng, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M5_TEH2_Full", lambda r: run_m5_teh2_full_v2(ctx, eng, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                ]
                for mname, fn in methods:
                    soff = zlib.crc32(f"{pkey}|{mode}|{mname}".encode("utf-8")) % 100000
                    rng = random.Random(seed * 100003 + soff)
                    hist = fn(rng)
                    best = max(hist, key=lambda x: x["metrics"]["reward"])
                    b8 = max(hist[:8], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                    b16 = max(hist[:16], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                    b24 = best["metrics"]["reward"]

                    # Compute independent ThermoMPNN-D epistatic multi-point stability on final best design
                    muts = best["muts"]
                    add_ddg = mutation_additive_tmpnn_ddg(ctx, muts)
                    cpairs = []
                    for a in range(len(muts)):
                        for b in range(a + 1, len(muts)):
                            ia, ib = ctx.resnum_to_idx[int(muts[a][1:-1])], ctx.resnum_to_idx[int(muts[b][1:-1])]
                            if float(ctx.dmat[ia, ib]) < 10.0:
                                cpairs.append((muts[a], muts[b]))
                    epi_corr = 0.0
                    if cpairs:
                        dpreds = eng.predict_doubles(pdb_id, chain, cpairs)
                        for (m1, m2), pij in zip(cpairs, dpreds):
                            epi_corr += float(pij) - (
                                mutation_additive_tmpnn_ddg(ctx, [m1]) + mutation_additive_tmpnn_ddg(ctx, [m2])
                            )
                    tmpnn_d_stab = -(add_ddg + epi_corr)

                    mode_r[mname].append(b24)
                    prot_runs.append({
                        "pdb": pkey,
                        "name": pinfo["name"],
                        "fold": pinfo["fold"],
                        "mode": mode,
                        "seed": seed,
                        "method": mname,
                        "best_at_8": b8,
                        "best_at_16": b16,
                        "best_at_24": b24,
                        "best_muts": muts,
                        "best_metrics": best["metrics"],
                        "best_evo": best["evo"],
                        "tmpnn_d_epi_stab": round(float(tmpnn_d_stab), 4),
                    })
            print(
                f"  {mode:21s} | "
                + " | ".join(f"{m.split('_')[0]}:{np.mean(mode_r[m]):+5.1f}" for m in METHODS_ORDER)
            )

        ckpt_file.write_text(json.dumps(prot_runs, indent=2), encoding="utf-8")
        print(f"  Saved {pkey} checkpoint in {time.time() - t_p:.1f}s")
        all_runs.extend(prot_runs)

    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # Sub-stage 4.4C: Independent Third-Party ESM-2-150M Pure-Sequence Blind Evaluation on ALL 630 designs!
    print(f"\n=== [Sub-stage 4.4C] Independent ESM-2-150M Pure-Sequence Blind Audit on ALL {len(all_runs)} Designs ===")
    esm = ESM2Scorer("facebook/esm2_t30_150M_UR50D")
    t_esm = time.time()
    for r in all_runs:
        seq, r2i = ctxs_seq[r["pdb"]]
        mut_tuples = [(r2i[int(m[1:-1])], m[0], m[-1]) for m in r["best_muts"]]
        esm_j = esm.score_mutant_joint(seq, mut_tuples)
        evo_stab = r["best_metrics"]["evoef2_stab"]
        mpnn_llr = r["best_metrics"]["mpnn_llr"]
        tmpnn_d = r["tmpnn_d_epi_stab"]
        cons = (evo_stab > 0.0) and (tmpnn_d > 0.0) and (esm_j >= -0.5) and (mpnn_llr > 0.0)
        r["esm2_joint_llr"] = round(float(esm_j), 4)
        r["consensus_pass"] = bool(cons)
    print(f"Scored all {len(all_runs)} designs with ESM-2-150M in {time.time() - t_esm:.1f}s")

    # Compute Publication-Grade Protein-Level (N=15 Independent Proteins) Summary & Statistical Tests!
    prots = sorted({r["pdb"] for r in all_runs})
    assert len(prots) == 15
    grand_summary = {}
    protein_stats = {}

    for mode in MODES:
        grand_summary[mode] = {}
        protein_stats[mode] = {}
        print(f"\n================ FORMAL N=15 CROSS-FAMILY SUMMARY — Mode: {mode} ================")
        for m in METHODS_ORDER:
            # Protein-level means first (N=15 independent biological units!)
            p_r8, p_r16, p_r24, p_evo, p_tmpd, p_esm, p_llr, p_hy, p_cl, p_cons = [], [], [], [], [], [], [], [], [], []
            for p in prots:
                sub = [r for r in all_runs if r["mode"] == mode and r["method"] == m and r["pdb"] == p]
                p_r8.append(np.mean([x["best_at_8"] for x in sub]))
                p_r16.append(np.mean([x["best_at_16"] for x in sub]))
                p_r24.append(np.mean([x["best_at_24"] for x in sub]))
                p_evo.append(np.mean([x["best_metrics"]["evoef2_stab"] for x in sub]))
                p_tmpd.append(np.mean([x["tmpnn_d_epi_stab"] for x in sub]))
                p_esm.append(np.mean([x["esm2_joint_llr"] for x in sub]))
                p_llr.append(np.mean([x["best_metrics"]["mpnn_llr"] for x in sub]))
                p_hy.append(np.mean([x["best_metrics"]["hydro_surf"] for x in sub]))
                p_cl.append(np.mean([x["best_metrics"]["vdw_clash"] for x in sub]))
                p_cons.append(np.mean([x["consensus_pass"] for x in sub]))

            s = {
                "R8_mean": round(float(np.mean(p_r8)), 3),
                "R16_mean": round(float(np.mean(p_r16)), 3),
                "R24_mean": round(float(np.mean(p_r24)), 3),
                "R24_sd_across_prots": round(float(np.std(p_r24, ddof=1)), 3),
                "R24_median": round(float(np.median(p_r24)), 3),
                "EvoStab_mean": round(float(np.mean(p_evo)), 3),
                "TMPNN_D_Epi_mean": round(float(np.mean(p_tmpd)), 3),
                "ESM2_Joint_LLR_mean": round(float(np.mean(p_esm)), 4),
                "MPNN_LLR_mean": round(float(np.mean(p_llr)), 3),
                "HydroSurf_mean": round(float(np.mean(p_hy)), 3),
                "Clash_mean": round(float(np.mean(p_cl)), 3),
                "Consensus_Rate": round(float(np.mean(p_cons)), 4),
                "per_protein_R24": {p: round(float(v), 3) for p, v in zip(prots, p_r24)},
                "per_protein_R8": {p: round(float(v), 3) for p, v in zip(prots, p_r8)},
                "per_protein_Cons": {p: round(float(v), 4) for p, v in zip(prots, p_cons)},
            }
            grand_summary[mode][m] = s
            print(
                f"  {m:18s} | R@8={s['R8_mean']:+6.2f} | R@16={s['R16_mean']:+6.2f} | R@24={s['R24_mean']:+6.2f} (±{s['R24_sd_across_prots']:4.2f}) "
                f"| TMPNN-D={s['TMPNN_D_Epi_mean']:+5.2f} | ESM2={s['ESM2_Joint_LLR_mean']:+6.3f} | Hydro={s['HydroSurf_mean']:4.2f} | Cons={s['Consensus_Rate']*100:5.1f}%"
            )

        # Paired Protein-Level Statistical Tests (N=15 independent proteins, Holm-Bonferroni corrected!)
        bases = [m for m in METHODS_ORDER if m != "M5_TEH2_Full"]
        for metric_key, label in [("per_protein_R8", "R@8"), ("per_protein_R24", "R@24"), ("per_protein_Cons", "Consensus")]:
            t_vec = np.array([grand_summary[mode]["M5_TEH2_Full"][metric_key][p] for p in prots])
            raw_ps = []
            entries = []
            for b in bases:
                b_vec = np.array([grand_summary[mode][b][metric_key][p] for p in prots])
                diffs = t_vec - b_vec
                pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
                rb = rank_biserial(diffs)
                raw_ps.append(pv)
                entries.append((b, float(diffs.mean()), int((diffs > 0).sum()), int((diffs == 0).sum()), rb, pv))
            adj_ps = holm_adjust(raw_ps)
            protein_stats[mode][label] = {}
            print(f"\n  [Protein-Level Paired Tests N=15 | {mode} | {label}]")
            for (b, md, wins, ties, rb, pv), ap in zip(entries, adj_ps):
                protein_stats[mode][label][b] = {
                    "mean_diff": round(md, 4),
                    "wins_of_15": wins,
                    "ties": ties,
                    "rank_biserial": round(rb, 3),
                    "wilcoxon_p": round(pv, 6),
                    "holm_p": round(ap, 6),
                }
                print(
                    f"    TEH2 - {b:18s}: diff={md:+7.3f} | wins={wins:2d}/15 (ties={ties}) "
                    f"| r_rb={rb:+.2f} | p={pv:.5f} | p_holm={ap:.5f}"
                )

    final_obj = {
        "n_unseen_proteins": len(prots),
        "proteins": prots,
        "total_wall_sec": round(time.time() - t_all, 1),
        "end2end_nl_contracts": nl_report,
        "summary_N15": grand_summary,
        "protein_level_stats_N15": protein_stats,
        "runs": all_runs,
    }
    out_file = OUT_DIR / "phase4_4_formal_results.json"
    out_file.write_text(json.dumps(final_obj, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 4.4 formal results to {out_file}")


if __name__ == "__main__":
    main()
