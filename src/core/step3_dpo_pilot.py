"""Task B — Step 3 Stop-Loss Pilot: Trajectory Distillation (LoRA-SFT + LoRA-DPO) on Qwen3-1.7B (RTX 4060 8GB).

Train proteins (3 folds): 2LZM, 1BNI, 2RN2
Held-out unseen test proteins (2 distinct folds): 1BVC (all-alpha), 4LYZ (alpha+beta)

Task: Given a real 4-point mutant state + EvoEF2 physical energy decomposition + user preference mode,
choose the highest-real-physics-reward biophysical repair action among 4 shuffled options (A/B/C/D).
Compares: Random vs Frozen Qwen3-1.7B vs LoRA-SFT Qwen3-1.7B vs LoRA-SFT+DPO Qwen3-1.7B vs Programmatic TEH 2.0 Heuristic vs Oracle.
"""
from __future__ import annotations

import os

import gc
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from contract_compiler import extract_json_object
from evoef2_wrapper import EvoEF2Oracle
from neural_priors import (
    BiophysicalPriorEngine,
    ProteinContext,
    mutation_min_ca_dist,
)
from teh2_mvp import (
    BENCHMARK_PROTEINS,
    CandidateItem,
    _select_microenv_pools,
    _teh2_site_quality,
    build_single_catalog,
    canon_key,
    compute_objective,
    get_protected_resnums,
)

PDB_DIR = ROOT / "数据" / "v4_multi" / "pdbs"
CACHE_DIR = ROOT / "results" / "ptmul_calibration" / "evoef2_cache"
MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
OUT_DIR = ROOT / "results" / "ptmul_calibration" / "step3_dpo_pilot"

TRAIN_PDBS = ["2LZM", "1BNI", "2RN2"]
TEST_PDBS = ["1BVC", "4LYZ"]
LABELS = ["A", "B", "C", "D"]

PLANNER_SYSTEM_PROMPT = (
    "You are a biophysical protein thermostability repair planner. "
    "Given the user's objective mode, the current 4-point mutant's EvoEF2 physical energy decomposition "
    "(ddG, steric vdw_clash, hbond, electrostatics, rotamer strain, ProteinMPNN naturalness, surface hydrophobicity), "
    "and 4 candidate single-site repair actions (A, B, C, D), diagnose the dominant physical issue and select the SINGLE "
    "option that yields the highest multi-objective improvement.\n"
    "Output ONLY a compact JSON object with keys: {\"diagnosis\": \"...\", \"choice\": \"A|B|C|D\"}."
)


def classify_diagnosis(evo: dict, met: dict, mode: str) -> str:
    if mode == "solubility_preserving" and met["hydro_surf"] > 0.30:
        return "SOLUBILITY_REPAIR"
    if evo["vdw_clash_ddg"] > 1.5:
        return "STERIC_CLASH_REPAIR"
    if evo["hbond_ddg"] + evo["electr_ddg"] > 1.0:
        return "HBOND_ELECTRO_REPAIR"
    if met["mpnn_llr"] < -0.6:
        return "NATURALNESS_REPAIR"
    if evo["rotamer_ddg"] > 1.5:
        return "ROTAMER_STRAIN_REPAIR"
    return "ANCHOR_LOCK_UPGRADE"


def format_option_line(label: str, old_it: CandidateItem, new_it: CandidateItem, new_min_dist: float) -> str:
    return (
        f"{label}: replace {old_it.mut} ({old_it.microenv}, rASA={old_it.rasa:.2f}, dVol={old_it.dvol:+.0f}, Hydro={old_it.hydro_surf:.2f}) "
        f"-> {new_it.mut} ({new_it.microenv}, rASA={new_it.rasa:.2f}, prior_ddG={new_it.single_ddg:+.2f}, "
        f"LLR={new_it.mpnn_llr:+.2f}, dVol={new_it.dvol:+.0f}, Hydro={new_it.hydro_surf:.2f}, "
        f"breaks_polar={int(new_it.breaks_polar)}, min_CA_dist={new_min_dist:.1f}A)"
    )


def format_state_prompt(pdb_name: str, mode: str, parent_muts: List[str], evo: dict, met: dict, opt_lines: List[str]) -> str:
    lines = [
        f"Protein: {pdb_name} | Mode: {mode}",
        f"Current 4-mut: {', '.join(parent_muts)}",
        (
            f"Physical feedback: EvoEF2_ddG={evo['ddg']:+.2f} (stab={met['evoef2_stab']:+.2f}), "
            f"vdw_clash={evo['vdw_clash_ddg']:+.2f}, hbond={evo['hbond_ddg']:+.2f}, "
            f"electr={evo['electr_ddg']:+.2f}, rotamer={evo['rotamer_ddg']:+.2f}, "
            f"MPNN_LLR={met['mpnn_llr']:+.2f}, HydroSurf={met['hydro_surf']:.2f}, "
            f"min_CA_dist={met['min_ca_dist']:.1f}A, current_reward={met['reward']:+.2f}"
        ),
        "Candidate repair moves:",
        *opt_lines,
    ]
    return "\n".join(lines)


def programmatic_teh2_pick(parent_evo: dict, parent_met: dict, mode: str, options: List[dict]) -> str:
    """Deterministic programmatic TEH 2.0 heuristic picker over the 4 options (for honest peer comparison)."""
    diag = classify_diagnosis(parent_evo, parent_met, mode)
    best_lbl = "A"
    best_sc = -1e9
    for opt in options:
        sc = float(opt["teh2_new_qual"]) - 0.7 * float(opt["teh2_old_qual"])
        if opt["new_min_dist"] < 7.5:
            sc -= 1.8
        if opt["new_breaks_polar"]:
            sc -= 1.5
        if diag == "STERIC_CLASH_REPAIR":
            # reward dropping bulky old mutation and picking low-volume new mutation
            sc += 0.025 * max(0.0, opt["old_dvol"]) - 0.02 * max(0.0, opt["new_dvol"])
        elif diag == "SOLUBILITY_REPAIR":
            sc += 2.0 * opt["old_hydro"] - 2.2 * opt["new_hydro"]
        elif diag == "HBOND_ELECTRO_REPAIR":
            sc += (1.8 if opt["old_breaks_polar"] else 0.0) - (1.8 if opt["new_breaks_polar"] else 0.0)
        elif diag == "NATURALNESS_REPAIR":
            sc += 0.9 * (opt["new_llr"] - opt["old_llr"])
        if sc > best_sc:
            best_sc = sc
            best_lbl = opt["label"]
    return best_lbl


def collect_states_for_protein(
    pinfo: dict,
    eng: BiophysicalPriorEngine,
    n_states_per_mode: int,
    seed: int,
) -> List[dict]:
    pdb_id, chain = pinfo["pdb_id"], pinfo["chain"]
    pdb_path = PDB_DIR / f"{pdb_id}.pdb"
    oracle = EvoEF2Oracle(pdb_path, chain, CACHE_DIR / f"{pdb_id}_{chain}")
    ctx = eng.build_context(pdb_id, oracle.clean_pdb, chain)
    protected = get_protected_resnums(ctx, pinfo["core_sites"], shell_A=6.0)
    catalog = build_single_catalog(ctx, protected)
    mut_map = {it.mut: it for it in catalog}

    rng = random.Random(seed)
    all_states: List[dict] = []

    for mode in ["max_stability", "solubility_preserving"]:
        pools = _select_microenv_pools(catalog, mode)
        top_safe = pools["ALL_SAFE"][:50]
        # Also include some risky / clashing / high-hydro / polar-breaking candidates to create diverse realistic repair states!
        risky_pool = sorted(
            [x for x in catalog if x.single_ddg < 0.0 and (x.dvol > 45 or x.breaks_polar or x.hydro_surf > 0.6)],
            key=lambda x: x.single_ddg,
        )[:40]
        if len(risky_pool) < 10:
            risky_pool = sorted(catalog, key=lambda x: x.single_ddg)[:40]
        all_top = sorted(catalog, key=lambda x: -_teh2_site_quality(x, mode))[:80]

        # Generate diverse parent 4-point mutants (half strong-but-imperfect, half mixed with 1-2 risky/clashing sites)
        parents_to_eval = []
        seen_p = set()
        tries = 0
        while len(parents_to_eval) < n_states_per_mode + 10 and tries < 2000:
            tries += 1
            chosen, used = [], set()
            n_risky = rng.choice([0, 1, 1, 2])
            for _ in range(n_risky):
                it = rng.choice(risky_pool)
                if it.pos not in used:
                    chosen.append(it.mut)
                    used.add(it.pos)
            while len(chosen) < 4:
                it = rng.choice(top_safe[:35] if rng.random() < 0.8 else all_top)
                if it.pos not in used:
                    chosen.append(it.mut)
                    used.add(it.pos)
            ck = canon_key(chosen)
            if ck not in seen_p:
                seen_p.add(ck)
                parents_to_eval.append(list(ck))

        parent_evos = oracle.evaluate_many(parents_to_eval, max_workers=4, use_cache=True)

        # For each parent, generate 4 distinct biophysical repair options (A/B/C/D):
        # 1) Targeted smart repair (fix worst culprit -> top safe non-clashing replacement)
        # 2) Alternative good repair (upgrade another slot -> safe replacement)
        # 3) Mediocre/suboptimal repair (random from top-60)
        # 4) Bad/clashing/distractor move (bulky/close/hydrophobic/polar-breaking move)
        batch_candidates = []
        state_blueprints = []

        for p_muts, p_evo in zip(parents_to_eval, parent_evos):
            if not p_evo.ok:
                continue
            p_met = compute_objective(ctx, p_evo, mode)
            p_evo_d = {
                "ddg": p_evo.ddg, "vdw_clash_ddg": p_evo.vdw_clash_ddg, "hbond_ddg": p_evo.hbond_ddg,
                "electr_ddg": p_evo.electr_ddg, "rotamer_ddg": p_evo.rotamer_ddg,
            }
            p_its = [mut_map[m] for m in p_muts]
            p_pos = {it.pos for it in p_its}

            # Pick 4 distinct single-site replacement moves
            opt_specs = []
            used_new_combos = {canon_key(p_muts)}

            def make_move(slot_idx: int, pool_src: List[CandidateItem], min_dist_req: float = 0.0):
                old_it = p_its[slot_idx]
                locked = [p_muts[j] for j in range(4) if j != slot_idx]
                locked_pos = {int(m[1:-1]) for m in locked}
                locked_idxs = [ctx.resnum_to_idx[p] for p in locked_pos]
                cands = list(pool_src)
                rng.shuffle(cands)
                # Keep top-biased for smart pool
                if min_dist_req > 0:
                    cands = sorted(pool_src, key=lambda x: -_teh2_site_quality(x, mode))[:25]
                    rng.shuffle(cands[:8])
                for nit in cands:
                    if nit.pos in locked_pos or nit.mut == old_it.mut:
                        continue
                    md = min(float(ctx.dmat[nit.idx, li]) for li in locked_idxs)
                    if md < min_dist_req:
                        continue
                    new_m = list(locked) + [nit.mut]
                    ck = canon_key(new_m)
                    if ck not in used_new_combos:
                        used_new_combos.add(ck)
                        return (old_it, nit, list(ck), md)
                return None

            # Slot heuristics: find most suspect slot vs random slot
            diag = classify_diagnosis(p_evo_d, p_met, mode)
            if diag == "STERIC_CLASH_REPAIR":
                suspect = max(range(4), key=lambda i: max(0.0, p_its[i].dvol) * (1.5 - p_its[i].rasa))
            elif diag == "SOLUBILITY_REPAIR":
                suspect = max(range(4), key=lambda i: p_its[i].hydro_surf)
            elif diag == "HBOND_ELECTRO_REPAIR":
                suspect = max(range(4), key=lambda i: (2.0 if p_its[i].breaks_polar else 0.0) - p_its[i].rasa)
            else:
                suspect = min(range(4), key=lambda i: _teh2_site_quality(p_its[i], mode))

            other_slots = [i for i in range(4) if i != suspect]
            rng.shuffle(other_slots)

            m1 = make_move(suspect, top_safe[:25], min_dist_req=8.0)
            m2 = make_move(other_slots[0], top_safe[:35], min_dist_req=7.5)
            m3 = make_move(other_slots[1], all_top[:70], min_dist_req=0.0)
            m4 = make_move(other_slots[2], risky_pool, min_dist_req=0.0)
            moves = [m for m in (m1, m2, m3, m4) if m is not None]
            if len(moves) < 4:
                continue

            rng.shuffle(moves)
            start_idx = len(batch_candidates)
            for _, _, nm, _ in moves:
                batch_candidates.append(nm)
            state_blueprints.append((p_muts, p_evo_d, p_met, moves, start_idx))
            if len(state_blueprints) >= n_states_per_mode:
                break

        # Evaluate ALL candidate options in parallel with EvoEF2 (cached!)
        opt_evos = oracle.evaluate_many(batch_candidates, max_workers=4, use_cache=True)

        for p_muts, p_evo_d, p_met, moves, s_idx in state_blueprints:
            evos_4 = opt_evos[s_idx : s_idx + 4]
            if not all(e.ok for e in evos_4):
                continue
            opt_dicts = []
            opt_lines = []
            for lbl, (old_it, new_it, new_muts, md), oe in zip(LABELS, moves, evos_4):
                omet = compute_objective(ctx, oe, mode)
                opt_lines.append(format_option_line(lbl, old_it, new_it, md))
                opt_dicts.append({
                    "label": lbl,
                    "old_mut": old_it.mut,
                    "new_mut": new_it.mut,
                    "new_muts": new_muts,
                    "reward": omet["reward"],
                    "evoef2_stab": omet["evoef2_stab"],
                    "new_min_dist": md,
                    "old_dvol": old_it.dvol,
                    "new_dvol": new_it.dvol,
                    "old_hydro": old_it.hydro_surf,
                    "new_hydro": new_it.hydro_surf,
                    "old_llr": old_it.mpnn_llr,
                    "new_llr": new_it.mpnn_llr,
                    "old_breaks_polar": old_it.breaks_polar,
                    "new_breaks_polar": new_it.breaks_polar,
                    "teh2_old_qual": _teh2_site_quality(old_it, mode),
                    "teh2_new_qual": _teh2_site_quality(new_it, mode),
                })

            ranked_opts = sorted(opt_dicts, key=lambda x: -x["reward"])
            margin = ranked_opts[0]["reward"] - ranked_opts[-1]["reward"]
            if margin < 0.8:  # skip nearly tied noisy states
                continue

            prompt = format_state_prompt(pinfo["name"], mode, p_muts, p_evo_d, p_met, opt_lines)
            diag = classify_diagnosis(p_evo_d, p_met, mode)
            prog_choice = programmatic_teh2_pick(p_evo_d, p_met, mode, opt_dicts)

            all_states.append({
                "pdb": f"{pdb_id}{chain}",
                "mode": mode,
                "parent_reward": p_met["reward"],
                "diagnosis": diag,
                "prompt": prompt,
                "options": opt_dicts,
                "best_label": ranked_opts[0]["label"],
                "best_reward": ranked_opts[0]["reward"],
                "worst_label": ranked_opts[-1]["label"],
                "worst_reward": ranked_opts[-1]["reward"],
                "margin": margin,
                "programmatic_choice": prog_choice,
            })

    return all_states


def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def format_target_json(diagnosis: str, choice: str) -> str:
    return json.dumps({"diagnosis": diagnosis, "choice": choice}, separators=(",", ":"))


class PlannerSFTDataset(Dataset):
    def __init__(self, states: List[dict], tokenizer, max_len: int = 896):
        self.samples = []
        for st in states:
            p_str = build_chat_prompt(tokenizer, st["prompt"])
            t_str = format_target_json(st["diagnosis"], st["best_label"]) + tokenizer.eos_token
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(t_str, add_special_tokens=False)["input_ids"]
            if len(p_ids) + len(t_ids) > max_len:
                raise ValueError(f"Sequence length {len(p_ids) + len(t_ids)} exceeds max_len={max_len} (would truncate labels!)")
            ids = p_ids + t_ids
            labs = [-100] * len(p_ids) + t_ids
            assert any(x != -100 for x in labs), "No valid target label tokens!"
            self.samples.append((ids, labs))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_sft(batch, pad_id: int):
    ml = max(len(x[0]) for x in batch)
    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), ml), dtype=torch.long)
    lab = torch.full((len(batch), ml), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        L = len(ids)
        inp[i, :L] = torch.tensor(ids, dtype=torch.long)
        att[i, :L] = 1
        lab[i, :L] = torch.tensor(lbs, dtype=torch.long)
    return {"input_ids": inp, "attention_mask": att, "labels": lab}


def seq_logprob(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Compute sum of token log-probabilities on completion tokens [prompt_len:] (exact for DPO)."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(logp, 2, targets.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
    # Mask out prompt tokens (indices < prompt_len - 1) and pad tokens
    mask = attention_mask[:, 1:].float().clone()
    mask[:, : max(0, prompt_len - 1)] = 0.0
    return (tok_lp * mask).sum(dim=-1)


@torch.no_grad()
def evaluate_planner(model, tokenizer, test_states: List[dict], batch_size: int = 8) -> dict:
    model.eval()
    tokenizer.padding_side = "left"
    prompts = [build_chat_prompt(tokenizer, st["prompt"]) for st in test_states]

    raw_outs = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        bp = prompts[start : start + batch_size]
        enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=896).to(model.device)
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for row in gen:
            raw_outs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())

    valid = 0
    top1 = 0
    top2 = 0
    rewards = []
    deltas = []
    regrets = []
    for st, raw in zip(test_states, raw_outs):
        obj = extract_json_object(raw)
        opt_map = {o["label"]: o for o in st["options"]}
        ranked = sorted(st["options"], key=lambda x: -x["reward"])
        choice = str(obj.get("choice", "")).strip().upper() if isinstance(obj, dict) else ""
        if choice in opt_map:
            valid += 1
            chosen_r = opt_map[choice]["reward"]
            if choice == ranked[0]["label"]:
                top1 += 1
            if choice in (ranked[0]["label"], ranked[1]["label"]):
                top2 += 1
        else:
            # Invalid output falls back to parent (no improvement)
            chosen_r = st["parent_reward"]
        rewards.append(chosen_r)
        deltas.append(chosen_r - st["parent_reward"])
        regrets.append(st["best_reward"] - chosen_r)

    n = len(test_states)
    return {
        "n": n,
        "wall_sec": round(time.time() - t0, 2),
        "valid_json_rate": round(valid / n, 4),
        "top1_acc": round(top1 / n, 4),
        "top2_acc": round(top2 / n, 4),
        "mean_reward": round(float(np.mean(rewards)), 3),
        "mean_delta_reward": round(float(np.mean(deltas)), 3),
        "mean_regret_vs_oracle": round(float(np.mean(regrets)), 3),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    traj_cache = OUT_DIR / "trajectory_states.json"

    if traj_cache.exists():
        print(f"Loading cached trajectory states from {traj_cache}")
        data = json.loads(traj_cache.read_text(encoding="utf-8"))
        train_states, test_states = data["train"], data["test"]
    else:
        print("=== [Phase 1] Collecting REAL EvoEF2 trajectory states (3 Train Proteins vs 2 Unseen Test Proteins) ===")
        t0 = time.time()
        eng = BiophysicalPriorEngine()
        p_by_id = {p["pdb_id"]: p for p in BENCHMARK_PROTEINS}

        train_states, test_states = [], []
        for idx, pid in enumerate(TRAIN_PDBS):
            st = collect_states_for_protein(p_by_id[pid], eng, n_states_per_mode=30, seed=1001 + idx * 37)
            train_states.extend(st)
            print(f"  Train {pid}: collected {len(st)} real decision states")
        for idx, pid in enumerate(TEST_PDBS):
            st = collect_states_for_protein(p_by_id[pid], eng, n_states_per_mode=20, seed=2001 + idx * 53)
            test_states.extend(st)
            print(f"  Test  {pid}: collected {len(st)} real decision states (COMPLETELY UNSEEN FOLD)")

        print(f"Collected {len(train_states)} train states and {len(test_states)} unseen-protein test states in {time.time()-t0:.1f}s")
        traj_cache.write_text(json.dumps({"train": train_states, "test": test_states}, indent=2), encoding="utf-8")

        # Free ThermoMPNN GPU VRAM completely before loading Qwen3-1.7B!
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    # Compute Random, Programmatic TEH 2.0, and Oracle reference metrics on unseen test_states
    def eval_non_llm(kind: str) -> dict:
        rng = random.Random(42)
        top1, rewards, deltas, regrets = 0, [], [], []
        for st in test_states:
            opt_map = {o["label"]: o for o in st["options"]}
            if kind == "random":
                ch = rng.choice(LABELS)
            elif kind == "programmatic_teh2":
                ch = st["programmatic_choice"]
            else:
                ch = st["best_label"]
            r = opt_map[ch]["reward"]
            if ch == st["best_label"]:
                top1 += 1
            rewards.append(r)
            deltas.append(r - st["parent_reward"])
            regrets.append(st["best_reward"] - r)
        n = len(test_states)
        return {
            "n": n,
            "top1_acc": round(top1 / n, 4),
            "mean_reward": round(float(np.mean(rewards)), 3),
            "mean_delta_reward": round(float(np.mean(deltas)), 3),
            "mean_regret_vs_oracle": round(float(np.mean(regrets)), 3),
        }

    ref_random = eval_non_llm("random")
    ref_prog = eval_non_llm("programmatic_teh2")
    ref_oracle = eval_non_llm("oracle")
    print("\n=== Non-LLM Reference Bars on UNSEEN Test Proteins (1BVC + 4LYZ) ===")
    print("  Random           :", ref_random)
    print("  Programmatic TEH2:", ref_prog)
    print("  Oracle UpperBound:", ref_oracle)

    # Load Qwen3-1.7B in bf16 on RTX 4060 8GB
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("\n=== [Phase 2] Evaluating FROZEN Zero-Shot Qwen3-1.7B on Unseen Test Proteins ===")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    frozen_res = evaluate_planner(model, tokenizer, test_states, batch_size=4)
    print("  Frozen Qwen3-1.7B:", frozen_res)

    # Phase 3: LoRA SFT on winning repair moves from 3 training proteins
    print("\n=== [Phase 3] Training LoRA-SFT on 3 Train Proteins (RTX 4060 8GB) ===")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    sft_ds = PlannerSFTDataset(train_states, tokenizer, max_len=896)
    loader = DataLoader(sft_ds, batch_size=1, shuffle=True, collate_fn=lambda b: collate_sft(b, tokenizer.pad_token_id))

    epochs_sft = 3
    grad_accum = 16
    total_steps = math.ceil(len(loader) / grad_accum) * epochs_sft
    optim = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(4, total_steps // 10), num_training_steps=total_steps)

    t_sft = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    step = 0
    for ep in range(1, epochs_sft + 1):
        ep_loss, nb = 0.0, 0
        optim.zero_grad()
        for bi, batch in enumerate(loader, 1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            raw_loss = model(**batch).loss
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite SFT loss detected at epoch {ep} batch {bi}: {raw_loss.item()}")
            loss = raw_loss / grad_accum
            loss.backward()
            ep_loss += float(raw_loss.item())
            nb += 1
            if bi % grad_accum == 0 or bi == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
        print(f"  SFT Epoch {ep}/{epochs_sft} | loss={ep_loss/max(1,nb):.4f} | peak_vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB")

    sft_sec = round(time.time() - t_sft, 1)
    sft_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    model.save_pretrained(str(OUT_DIR / "lora_sft"))

    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    sft_res = evaluate_planner(model, tokenizer, test_states, batch_size=4)
    print(f"  LoRA-SFT Qwen3-1.7B ({sft_sec}s, {sft_vram} GiB):", sft_res)

    # Phase 4: LoRA-DPO using REAL EvoEF2 preference pairs (chosen = best repair move, rejected = 2 worst moves with margin >= 1.5)
    print("\n=== [Phase 4] Training LoRA-DPO on Real EvoEF2 Preference Pairs (RTX 4060 8GB, Precomputed Ref LogPs!) ===")
    # Build preference pairs (prompt_ids, chosen_ids, rejected_ids)
    dpo_pairs = []
    for st in train_states:
        ranked = sorted(st["options"], key=lambda x: -x["reward"])
        p_str = build_chat_prompt(tokenizer, st["prompt"])
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        w_str = format_target_json(st["diagnosis"], ranked[0]["label"]) + tokenizer.eos_token
        w_ids = tokenizer(w_str, add_special_tokens=False)["input_ids"]
        for rej in ranked[2:]:  # bottom 2 options as negative preferences
            if ranked[0]["reward"] - rej["reward"] >= 1.5:
                l_str = format_target_json(st["diagnosis"], rej["label"]) + tokenizer.eos_token
                l_ids = tokenizer(l_str, add_special_tokens=False)["input_ids"]
                if len(p_ids) + len(w_ids) > 896 or len(p_ids) + len(l_ids) > 896:
                    raise ValueError("DPO pair exceeds 896 tokens!")
                dpo_pairs.append({
                    "p_len": len(p_ids),
                    "w_ids": p_ids + w_ids,
                    "l_ids": p_ids + l_ids,
                    "margin": ranked[0]["reward"] - rej["reward"],
                })
    print(f"  Built {len(dpo_pairs)} high-margin real EvoEF2 preference pairs (margin >= 1.5 kcal/mol)")

    # Precompute exact reference log-probs from the SFT checkpoint (ZERO second model copy in VRAM!)
    model.eval()
    with torch.no_grad():
        for pair in dpo_pairs:
            w_t = torch.tensor([pair["w_ids"]], dtype=torch.long, device=model.device)
            l_t = torch.tensor([pair["l_ids"]], dtype=torch.long, device=model.device)
            pair["ref_w_lp"] = float(seq_logprob(model, w_t, torch.ones_like(w_t), pair["p_len"]).item())
            pair["ref_l_lp"] = float(seq_logprob(model, l_t, torch.ones_like(l_t), pair["p_len"]).item())

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    beta = 0.25
    dpo_epochs = 2
    dpo_grad_accum = 8
    dpo_steps = math.ceil(len(dpo_pairs) / dpo_grad_accum) * dpo_epochs
    dpo_opt = torch.optim.AdamW(model.parameters(), lr=5.0e-5, weight_decay=0.01)
    dpo_sched = get_cosine_schedule_with_warmup(dpo_opt, num_warmup_steps=max(4, dpo_steps // 10), num_training_steps=dpo_steps)

    t_dpo = time.time()
    torch.cuda.reset_peak_memory_stats()
    rng_dpo = random.Random(2026)
    for ep in range(1, dpo_epochs + 1):
        rng_dpo.shuffle(dpo_pairs)
        ep_loss, ep_acc, nb = 0.0, 0.0, 0
        dpo_opt.zero_grad()
        for bi, pair in enumerate(dpo_pairs, 1):
            w_t = torch.tensor([pair["w_ids"]], dtype=torch.long, device=model.device)
            l_t = torch.tensor([pair["l_ids"]], dtype=torch.long, device=model.device)
            pol_w = seq_logprob(model, w_t, torch.ones_like(w_t), pair["p_len"])
            pol_l = seq_logprob(model, l_t, torch.ones_like(l_t), pair["p_len"])
            ref_w = torch.tensor([pair["ref_w_lp"]], dtype=torch.float32, device=model.device)
            ref_l = torch.tensor([pair["ref_l_lp"]], dtype=torch.float32, device=model.device)

            logits_diff = beta * ((pol_w - ref_w) - (pol_l - ref_l))
            # Add small NLL anchor (0.1) to keep JSON format rock-solid during DPO (standard RPO/DPO+NLL trick)
            nll_anchor = -pol_w / max(1, len(pair["w_ids"]) - pair["p_len"])
            raw_dpo_loss = -F.logsigmoid(logits_diff).mean() + 0.10 * nll_anchor.mean()
            if not torch.isfinite(raw_dpo_loss):
                raise RuntimeError(f"Non-finite DPO loss at epoch {ep} pair {bi}: {raw_dpo_loss.item()}")
            loss = raw_dpo_loss / dpo_grad_accum
            loss.backward()

            ep_loss += float((-F.logsigmoid(logits_diff).mean()).item())
            ep_acc += float((logits_diff > 0).float().mean().item())
            nb += 1
            if bi % dpo_grad_accum == 0 or bi == len(dpo_pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                dpo_opt.step()
                dpo_sched.step()
                dpo_opt.zero_grad()
        print(
            f"  DPO Epoch {ep}/{dpo_epochs} | dpo_loss={ep_loss/max(1,nb):.4f} "
            f"| pair_acc={ep_acc/max(1,nb)*100:.1f}% | peak_vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB"
        )

    dpo_sec = round(time.time() - t_dpo, 1)
    dpo_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    model.save_pretrained(str(OUT_DIR / "lora_sft_dpo"))

    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    dpo_res = evaluate_planner(model, tokenizer, test_states, batch_size=4)
    print(f"  LoRA-SFT+DPO Qwen3-1.7B ({dpo_sec}s, {dpo_vram} GiB):", dpo_res)

    # Stop-Loss Verdict
    gate1_pass = (dpo_res["mean_reward"] > frozen_res["mean_reward"]) and (
        dpo_res["mean_reward"] > sft_res["mean_reward"] or dpo_res["top1_acc"] > sft_res["top1_acc"]
    )
    beats_prog = dpo_res["mean_reward"] >= ref_prog["mean_reward"]

    summary = {
        "train_proteins": TRAIN_PDBS,
        "test_proteins_unseen": TEST_PDBS,
        "n_train_states": len(train_states),
        "n_dpo_pairs": len(dpo_pairs),
        "n_test_states": len(test_states),
        "sft_train_sec": sft_sec,
        "sft_peak_vram_gib": sft_vram,
        "dpo_train_sec": dpo_sec,
        "dpo_peak_vram_gib": dpo_vram,
        "results": {
            "Random": ref_random,
            "Frozen_Qwen3_1.7B": frozen_res,
            "LoRA_SFT_Qwen3_1.7B": sft_res,
            "LoRA_SFT_DPO_Qwen3_1.7B": dpo_res,
            "Programmatic_TEH2": ref_prog,
            "Oracle_UpperBound": ref_oracle,
        },
        "stop_loss_verdict": {
            "dpo_beats_frozen_and_sft": bool(gate1_pass),
            "dpo_matches_or_beats_programmatic_teh2": bool(beats_prog),
        },
    }
    (OUT_DIR / "step3_dpo_pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ STEP 3 STOP-LOSS PILOT SUMMARY (UNSEEN PROTEINS: 1BVC + 4LYZ) ================")
    for name, r in summary["results"].items():
        print(
            f"  {name:24s} | Top1={r['top1_acc']*100:5.1f}% | MeanR={r['mean_reward']:+6.2f} "
            f"| DeltaR={r['mean_delta_reward']:+6.2f} | Regret={r['mean_regret_vs_oracle']:5.2f}"
        )
    print("Verdict:", summary["stop_loss_verdict"])


if __name__ == "__main__":
    main()
