"""Upgrade 1D: Input-Symmetric Fair Cross-Family Planner Benchmark (Phase 4.3 Upgrade).

Pitfall 3 (Information Fairness) Guardrail:
  BOTH Programmatic VeriThermo AND Qwen3-1.7B (Frozen / LoRA-SFT / LoRA-DPO / Hybrid DPO + Safety Guard)
  receive the EXACT SAME per-site 5.0 A contact-shell EvoEF2 physical energy decomposition
  (dE_shell, clash_shell, hbond+electr_shell, rotamer_shell) for all 4 parent mutations!
  Neither planner ever accesses post-repair option EvoEF2 energies.

Reuses the exact 352 training states (8 train folds) and 240 held-out test states (15 unseen folds)
from formal_trajectory_states.json for apples-to-apples comparability, enriching every state with
exact per-residue 5.0 A shell attribution and retraining LoRA-SFT + LoRA-DPO locally on RTX 4060 8GB.
"""
from __future__ import annotations

import os

import gc
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from Bio.PDB import PDBParser
from peft import LoraConfig, get_peft_model
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
sys.path.insert(0, str(ROOT / "src" / "experiments"))

from contract_compiler import extract_json_object
from evoef2_wrapper import PER_RES_CHANNELS, EvoEF2Oracle
from neural_priors import AA3TO1
from phase4_3_planner_dpo import is_option_biophysically_safe, rank_biserial
from step3_dpo_pilot import LABELS, PlannerSFTDataset, collate_sft, format_target_json, seq_logprob

SPLITS_JSON = ROOT / "data" / "protein_splits.json"
FORMAL_PDB_DIR = ROOT / "data" / "pdbs"
FORMAL_CACHE_DIR = ROOT / "results" / "evoef2_cache"
MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
OLD_TRAJ_FILE = ROOT / "results" / "planner_dpo" / "formal_trajectory_states.json"
OUT_DIR = ROOT / "results" / "upgrade1_fair_dpo"

FAIR_SYSTEM_PROMPT = (
    "You are a biophysical protein thermostability repair planner. "
    "Given the user's objective mode, the current 4-point mutant's global EvoEF2 energy decomposition, "
    "the exact per-site 5.0A contact-shell physical energy attribution (dE, clash, hbel, rot) for each of the 4 current mutations, "
    "and 4 candidate single-site repair actions (A, B, C, D), diagnose the dominant physical issue and select the SINGLE "
    "option that yields the highest multi-objective improvement.\n"
    "Output ONLY a compact JSON object with keys: {\"diagnosis\": \"...\", \"choice\": \"A|B|C|D\"}."
)


def build_heavy_dmat_light(clean_pdb: Path, chain_id: str) -> Tuple[Dict[int, int], np.ndarray]:
    """Compute exact pairwise minimum heavy-atom distance matrix on CPU (no GPU needed)."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("wt", str(clean_pdb))
    chain = next(struct.get_models())[chain_id]
    resnums: List[int] = []
    ca_list: List[np.ndarray] = []
    heavy_list: List[np.ndarray] = []
    seen = set()
    for res in chain.get_residues():
        if res.id[0] != " ":
            continue
        rnum = res.id[1]
        if rnum in seen or res.get_resname().strip() not in AA3TO1 or "CA" not in res:
            continue
        seen.add(rnum)
        resnums.append(rnum)
        ca_list.append(res["CA"].get_coord())
        hc = [
            at.get_coord()
            for at in res.get_atoms()
            if (at.element or at.get_name().strip()[0]).upper() != "H"
            and not at.get_name().strip().startswith("H")
        ]
        heavy_list.append(np.stack(hc, axis=0) if hc else np.zeros((0, 3), dtype=np.float64))
    L = len(resnums)
    ca = np.stack(ca_list, axis=0)
    ca_dmat = np.sqrt(np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=-1))
    hdmat = np.full((L, L), 999.0, dtype=np.float64)
    np.fill_diagonal(hdmat, 0.0)
    for i in range(L):
        ci = heavy_list[i]
        if ci.shape[0] == 0:
            continue
        for j in np.where((ca_dmat[i] <= 18.0) & (np.arange(L) > i))[0]:
            cj = heavy_list[j]
            if cj.shape[0] == 0:
                continue
            md = float(np.min(np.sqrt(np.sum((ci[:, None, :] - cj[None, :, :]) ** 2, axis=-1))))
            hdmat[i, j] = md
            hdmat[j, i] = md
    return {r: i for i, r in enumerate(resnums)}, hdmat


def compute_shell_credit_light(
    rnum_to_idx: Dict[int, int],
    hdmat: np.ndarray,
    muts: List[str],
    per_res_ddg: Dict[str, Dict[str, float]],
    shell_A: float = 5.0,
    eps_A: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    credit = {m: {ch: 0.0 for ch in PER_RES_CHANNELS} for m in muts}
    mut_pos_to_m = {int(m[1:-1]): m for m in muts}
    mut_idxs = {m: rnum_to_idx[int(m[1:-1])] for m in muts if int(m[1:-1]) in rnum_to_idx}
    for r_str, d_map in per_res_ddg.items():
        rnum = int(r_str)
        if rnum in mut_pos_to_m:
            ms = mut_pos_to_m[rnum]
            for ch in PER_RES_CHANNELS:
                credit[ms][ch] += float(d_map.get(ch, 0.0))
            continue
        r_idx = rnum_to_idx.get(rnum)
        if r_idx is None:
            continue
        cover = []
        inv_sum = 0.0
        for m, m_idx in mut_idxs.items():
            dh = float(hdmat[r_idx, m_idx])
            if dh <= shell_A:
                w = 1.0 / max(dh, eps_A)
                cover.append((m, w))
                inv_sum += w
        if inv_sum > 0.0:
            for m, w in cover:
                wn = w / inv_sum
                for ch in PER_RES_CHANNELS:
                    credit[m][ch] += wn * float(d_map.get(ch, 0.0))
    for m in credit:
        for ch in PER_RES_CHANNELS:
            credit[m][ch] = round(credit[m][ch], 4)
    return credit


def parse_parent_muts(prompt: str) -> List[str]:
    m = re.search(r"Current 4-mut:\s*(.+)", prompt)
    assert m, f"Could not parse parent muts from prompt: {prompt[:120]}"
    return [x.strip() for x in m.group(1).split(",") if x.strip()]


def inject_shell_into_prompt(old_prompt: str, parent_muts: List[str], shell_credit: Dict[str, Dict[str, float]]) -> str:
    parts = []
    for m in parent_muts:
        sc = shell_credit[m]
        hbel = sc["hbond"] + sc["electr"]
        parts.append(f"{m}(dE={sc['total']:+.2f},clash={sc['vdw_clash']:+.2f},hbel={hbel:+.2f},rot={sc['rotamer']:+.2f})")
    shell_line = "Local 5.0A shell attribution: " + " | ".join(parts)
    lines = old_prompt.splitlines()
    out_lines = []
    inserted = False
    for ln in lines:
        out_lines.append(ln)
        if ln.startswith("Physical feedback:") and not inserted:
            out_lines.append(shell_line)
            inserted = True
    assert inserted, "Failed to insert shell attribution line"
    return "\n".join(out_lines)


def programmatic_exact_shell_pick(st: dict) -> str:
    """Zero-label-peeking programmatic VeriThermo picker using EXACT 5.0 A contact-shell credit.

    Uses ONLY information explicitly present in the LLM prompt:
      - parent diagnosis & mode
      - exact per-site 5.0 A contact-shell energy attribution (dE_shell, clash_shell, hbel_shell, rot_shell)
      - candidate replacement prior quality, spatial separation, polar/hydropathy safety
    """
    diag = st["diagnosis"]
    mode = st["mode"]
    sc = st["parent_shell_credit"]
    options = st["options"]

    # Identify exact culprit site among the 4 parent mutations using channel-matched physical attribution
    parent_muts = list(sc.keys())
    if diag == "SOLUBILITY_REPAIR":
        old_h = {o["old_mut"]: o["old_hydro"] for o in options}
        culprit = max(parent_muts, key=lambda m: old_h.get(m, 0.0))
    elif diag == "STERIC_CLASH_REPAIR":
        culprit = max(parent_muts, key=lambda m: sc[m]["vdw_clash"])
    elif diag == "HBOND_ELECTRO_REPAIR":
        culprit = max(parent_muts, key=lambda m: sc[m]["hbond"] + sc[m]["electr"])
    elif diag == "NATURALNESS_REPAIR":
        old_l = {o["old_mut"]: o["old_llr"] for o in options}
        culprit = min(parent_muts, key=lambda m: old_l.get(m, 0.0))
    elif diag == "ROTAMER_STRAIN_REPAIR":
        culprit = max(parent_muts, key=lambda m: sc[m]["rotamer"])
    else:
        culprit = max(parent_muts, key=lambda m: sc[m]["total"])

    best_lbl = "A"
    best_sc = -1e12
    for opt in options:
        om = opt["old_mut"]
        # Exact physical relief gained by removing old_mut (removing positive shell dE gives stabilization)
        relief = float(sc[om]["total"])
        if diag == "STERIC_CLASH_REPAIR":
            relief += 0.5 * max(0.0, float(sc[om]["vdw_clash"]))
        elif diag == "HBOND_ELECTRO_REPAIR":
            relief += 0.5 * max(0.0, float(sc[om]["hbond"] + sc[om]["electr"]))
        elif diag == "SOLUBILITY_REPAIR":
            relief += 2.0 * float(opt["old_hydro"])
        elif diag == "ROTAMER_STRAIN_REPAIR":
            relief += 0.5 * max(0.0, float(sc[om]["rotamer"]))

        # Bonus for targeting the exact diagnosed culprit site
        if om == culprit:
            relief += 1.5

        # Evaluate replacement move quality & biophysical safety (strictly WT prior, no EvoEF2 peeking)
        rep = float(opt["teh2_new_qual"])
        if opt["new_min_dist"] < 7.5:
            rep -= 2.5
        if opt["new_breaks_polar"]:
            rep -= 2.5
        if mode == "solubility_preserving" and opt["new_hydro"] > 0.35:
            rep -= 2.5 * float(opt["new_hydro"])

        score = relief + rep
        if score > best_sc:
            best_sc = score
            best_lbl = opt["label"]
    return best_lbl


def build_fair_chat_prompt(tokenizer, user_prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": FAIR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def seq_logprob_tail(model, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Exact completion sum-logprob using tail-only logits_to_keep (25x lower LM-head VRAM, mathematically identical)."""
    comp_len = int(input_ids.shape[1]) - int(prompt_len)
    out = model(input_ids=input_ids, logits_to_keep=comp_len + 1)
    shift_logits = out.logits[:, :-1, :].float()  # predicts positions [prompt_len .. L-1]
    targets = input_ids[:, prompt_len:]
    logp = F.log_softmax(shift_logits, dim=-1)
    return torch.gather(logp, 2, targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1)


@torch.no_grad()
def score_options_logprob_fair(model, tokenizer, state: dict) -> Dict[str, float]:
    p_str = build_fair_chat_prompt(tokenizer, state["prompt"])
    prefix = f'{{"diagnosis":"{state["diagnosis"]}","choice":"'
    enc = tokenizer(p_str + prefix, return_tensors="pt", add_special_tokens=False).to(model.device)
    logits = model(**enc, logits_to_keep=1).logits[0, -1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    return {
        lbl: float(logp[tokenizer(lbl, add_special_tokens=False)["input_ids"][0]].item())
        for lbl in LABELS
    }


@torch.no_grad()
def evaluate_planner_fair(model, tokenizer, test_states: List[dict], batch_size: int = 4) -> Tuple[dict, dict, List[dict]]:
    model.eval()
    tokenizer.padding_side = "left"
    prompts = [build_fair_chat_prompt(tokenizer, st["prompt"]) for st in test_states]

    raw_outs = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        bp = prompts[start : start + batch_size]
        enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for row in gen:
            raw_outs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())

    per_state = []
    for st, raw in zip(test_states, raw_outs):
        obj = extract_json_object(raw)
        opt_map = {o["label"]: o for o in st["options"]}
        ranked = sorted(st["options"], key=lambda x: -x["reward"])
        raw_choice = str(obj.get("choice", "")).strip().upper() if isinstance(obj, dict) else ""
        valid = raw_choice in opt_map

        lp_map = score_options_logprob_fair(model, tokenizer, st)
        safe_opts = [o["label"] for o in st["options"] if is_option_biophysically_safe(o, st["mode"])]
        pool_lbls = safe_opts if safe_opts else LABELS
        if valid and raw_choice in pool_lbls:
            hybrid_choice = raw_choice
        else:
            hybrid_choice = max(pool_lbls, key=lambda l: lp_map[l])

        raw_r = opt_map[raw_choice]["reward"] if valid else st["parent_reward"]
        hyb_r = opt_map[hybrid_choice]["reward"]
        per_state.append({
            "pdb": st["pdb"],
            "mode": st["mode"],
            "parent_reward": st["parent_reward"],
            "best_reward": st["best_reward"],
            "best_label": ranked[0]["label"],
            "top2_labels": [ranked[0]["label"], ranked[1]["label"]],
            "valid": valid,
            "raw_choice": raw_choice,
            "raw_reward": raw_r,
            "hybrid_choice": hybrid_choice,
            "hybrid_reward": hyb_r,
        })

    def agg(recs, key_ch, key_r):
        n = len(recs)
        by_p = defaultdict(list)
        for r in recs:
            by_p[r["pdb"]].append(r[key_r])
        return {
            "n": n,
            "wall_sec": round(time.time() - t0, 2),
            "valid_json_rate": round(float(np.mean([r["valid"] for r in recs])), 4),
            "top1_acc": round(float(np.mean([r[key_ch] == r["best_label"] for r in recs])), 4),
            "top2_acc": round(float(np.mean([r[key_ch] in r["top2_labels"] for r in recs])), 4),
            "mean_reward": round(float(np.mean([r[key_r] for r in recs])), 3),
            "mean_delta_reward": round(float(np.mean([r[key_r] - r["parent_reward"] for r in recs])), 3),
            "mean_regret_vs_oracle": round(float(np.mean([r["best_reward"] - r[key_r] for r in recs])), 3),
            "protein_means": {p: round(float(np.mean(v)), 3) for p, v in sorted(by_p.items())},
        }

    return agg(per_state, "raw_choice", "raw_reward"), agg(per_state, "hybrid_choice", "hybrid_reward"), per_state


class FairPlannerSFTDataset(PlannerSFTDataset):
    def __init__(self, states: List[dict], tokenizer, max_len: int = 1024):
        self.samples = []
        for st in states:
            p_str = build_fair_chat_prompt(tokenizer, st["prompt"])
            t_str = format_target_json(st["diagnosis"], st["best_label"]) + tokenizer.eos_token
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(t_str, add_special_tokens=False)["input_ids"]
            if len(p_ids) + len(t_ids) > max_len:
                raise ValueError(f"Fair SFT sample exceeds max_len={max_len}: {len(p_ids)+len(t_ids)}")
            self.samples.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    all_prots = {f"{p['pdb_id']}{p['chain']}": p for p in (splits["train"] + splits["test"])}

    fair_traj_file = OUT_DIR / "fair_trajectory_states.json"
    if fair_traj_file.exists():
        print(f"Loading cached fair trajectories from {fair_traj_file}")
        data = json.loads(fair_traj_file.read_text(encoding="utf-8"))
        train_states, test_states = data["train"], data["test"]
    else:
        print("=== [Upgrade 1D.1] Enriching 352 Train + 240 Test States with Exact 5.0 A Shell Attribution ===")
        t0 = time.time()
        old_data = json.loads(OLD_TRAJ_FILE.read_text(encoding="utf-8"))

        # Group states by protein so each PDB oracle & heavy_dmat is initialized once
        oracles: Dict[str, Tuple[EvoEF2Oracle, Dict[int, int], np.ndarray]] = {}
        for pkey_no_u, pinfo in all_prots.items():
            pdb_id, chain = pinfo["pdb_id"], pinfo["chain"]
            oracle = EvoEF2Oracle(FORMAL_PDB_DIR / f"{pdb_id}.pdb", chain, FORMAL_CACHE_DIR / f"{pdb_id}_{chain}")
            r2i, hdmat = build_heavy_dmat_light(oracle.clean_pdb, chain)
            oracles[pkey_no_u] = (oracle, r2i, hdmat)

        def enrich_split(states: List[dict], split_name: str) -> List[dict]:
            by_prot = defaultdict(list)
            for idx, st in enumerate(states):
                by_prot[st["pdb"]].append((idx, st))
            out = [None] * len(states)
            for p_code, items in by_prot.items():
                oracle, r2i, hdmat = oracles[p_code]
                pmuts_list = [parse_parent_muts(st["prompt"]) for _, st in items]
                evos = oracle.evaluate_many(pmuts_list, max_workers=4, use_cache=True, require_per_residue=True)
                for (idx, st), pmuts, ev in zip(items, pmuts_list, evos):
                    assert ev.ok and ev.per_residue_ddg is not None, f"Failed per-res for {p_code} {pmuts}"
                    sc = compute_shell_credit_light(r2i, hdmat, pmuts, ev.per_residue_ddg, shell_A=5.0)
                    new_st = dict(st)
                    new_st["parent_muts"] = pmuts
                    new_st["parent_shell_credit"] = sc
                    new_st["prompt"] = inject_shell_into_prompt(st["prompt"], pmuts, sc)
                    new_st["programmatic_legacy_choice"] = st["programmatic_choice"]
                    new_st["programmatic_choice"] = programmatic_exact_shell_pick(new_st)
                    out[idx] = new_st
                print(f"  Enriched {split_name:5s} {p_code:6s}: {len(items):2d} states")
            return out

        train_states = enrich_split(old_data["train"], "train")
        test_states = enrich_split(old_data["test"], "test")
        fair_traj_file.write_text(json.dumps({"train": train_states, "test": test_states}, indent=2), encoding="utf-8")
        print(f"Saved enriched fair trajectories in {time.time()-t0:.1f}s")

    # Non-LLM Reference Bars (Random, Legacy Programmatic, Exact-Shell Programmatic, Oracle)
    def eval_ref(kind: str) -> dict:
        rng = random.Random(42)
        by_p = defaultdict(list)
        top1, rewards, deltas, regrets = 0, [], [], []
        for st in test_states:
            opt_map = {o["label"]: o for o in st["options"]}
            if kind == "random":
                ch = rng.choice(LABELS)
            elif kind == "prog_legacy":
                ch = st["programmatic_legacy_choice"]
            elif kind == "prog_exact":
                ch = st["programmatic_choice"]
            else:
                ch = st["best_label"]
            r = opt_map[ch]["reward"]
            if ch == st["best_label"]:
                top1 += 1
            rewards.append(r)
            deltas.append(r - st["parent_reward"])
            regrets.append(st["best_reward"] - r)
            by_p[st["pdb"]].append(r)
        n = len(test_states)
        return {
            "n": n,
            "top1_acc": round(top1 / n, 4),
            "mean_reward": round(float(np.mean(rewards)), 3),
            "mean_delta_reward": round(float(np.mean(deltas)), 3),
            "mean_regret_vs_oracle": round(float(np.mean(regrets)), 3),
            "protein_means": {p: round(float(np.mean(v)), 3) for p, v in sorted(by_p.items())},
        }

    ref_random = eval_ref("random")
    ref_prog_legacy = eval_ref("prog_legacy")
    ref_prog_exact = eval_ref("prog_exact")
    ref_oracle = eval_ref("oracle")
    print("\n=== Non-LLM Reference Bars (N=15 Unseen Families, 240 Held-Out States) ===")
    for nm, ob in [
        ("Random", ref_random),
        ("Programmatic_Legacy", ref_prog_legacy),
        ("Programmatic_ExactShell", ref_prog_exact),
        ("Oracle", ref_oracle),
    ]:
        print(
            f"  {nm:24s} | Top1={ob['top1_acc']*100:5.1f}% | MeanR={ob['mean_reward']:+6.2f} "
            f"| DeltaR={ob['mean_delta_reward']:+6.2f} | Regret={ob['mean_regret_vs_oracle']:5.2f}"
        )

    # Load Qwen3-1.7B on RTX 4060 8GB
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("\n=== [Upgrade 1D.2] Evaluating FROZEN Zero-Shot Qwen3-1.7B (with Exact Shell Prompts) ===")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    frozen_cache = OUT_DIR / "frozen_eval_cache.json"
    if frozen_cache.exists():
        fc = json.loads(frozen_cache.read_text(encoding="utf-8"))
        frozen_raw, frozen_hyb = fc["raw"], fc["hyb"]
        print("  Loaded cached Frozen eval")
    else:
        frozen_raw, frozen_hyb, _ = evaluate_planner_fair(model, tokenizer, test_states, batch_size=2)
        frozen_cache.write_text(json.dumps({"raw": frozen_raw, "hyb": frozen_hyb}, indent=2), encoding="utf-8")
    print("  Frozen Raw   :", {k: v for k, v in frozen_raw.items() if k != "protein_means"})
    print("  Frozen Hybrid:", {k: v for k, v in frozen_hyb.items() if k != "protein_means"})
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 1: LoRA-SFT on 352 Shell-Enriched Train States
    print(f"\n=== [Upgrade 1D.3] Training Fair LoRA-SFT on {len(train_states)} states (RTX 4060 8GB) ===")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    sft_ds = FairPlannerSFTDataset(train_states, tokenizer, max_len=1024)
    loader = DataLoader(sft_ds, batch_size=1, shuffle=True, collate_fn=lambda b: collate_sft(b, tokenizer.pad_token_id))

    epochs_sft = 2
    grad_accum = 16
    total_steps = math.ceil(len(loader) / grad_accum) * epochs_sft
    optim = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(4, total_steps // 10), num_training_steps=total_steps)

    t_sft = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for ep in range(1, epochs_sft + 1):
        ep_loss, nb = 0.0, 0
        optim.zero_grad()
        for bi, batch in enumerate(loader, 1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            comp_len = int((batch["labels"] != -100).sum().item())
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                logits_to_keep=comp_len + 1,
            )
            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = batch["labels"][:, -comp_len:]
            raw_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite SFT loss at ep={ep} bi={bi}")
            (raw_loss / grad_accum).backward()
            ep_loss += float(raw_loss.item())
            nb += 1
            if bi % grad_accum == 0 or bi == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
        print(f"  SFT Epoch {ep}/{epochs_sft} | loss={ep_loss/max(1,nb):.4f} | vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB")

    sft_sec = round(time.time() - t_sft, 1)
    sft_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    model.save_pretrained(str(OUT_DIR / "lora_sft"))

    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()
    sft_raw, sft_hyb, _ = evaluate_planner_fair(model, tokenizer, test_states, batch_size=2)
    print(f"  Fair LoRA-SFT Raw    ({sft_sec}s, {sft_vram} GiB):", {k: v for k, v in sft_raw.items() if k != "protein_means"})
    print(f"  Fair LoRA-SFT Hybrid ({sft_sec}s, {sft_vram} GiB):", {k: v for k, v in sft_hyb.items() if k != "protein_means"})
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: LoRA-DPO on Top-500 High-Margin Preference Pairs
    print("\n=== [Upgrade 1D.4] Training Fair LoRA-DPO on Top-500 High-Margin Preference Pairs ===")
    dpo_pairs = []
    for st in train_states:
        ranked = sorted(st["options"], key=lambda x: -x["reward"])
        p_str = build_fair_chat_prompt(tokenizer, st["prompt"])
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        w_str = format_target_json(st["diagnosis"], ranked[0]["label"]) + tokenizer.eos_token
        w_ids = tokenizer(w_str, add_special_tokens=False)["input_ids"]
        for rej in ranked[2:]:
            if ranked[0]["reward"] - rej["reward"] >= 1.5:
                l_str = format_target_json(st["diagnosis"], rej["label"]) + tokenizer.eos_token
                l_ids = tokenizer(l_str, add_special_tokens=False)["input_ids"]
                if len(p_ids) + len(w_ids) > 1024 or len(p_ids) + len(l_ids) > 1024:
                    raise ValueError("Fair DPO pair exceeds 1024 tokens!")
                dpo_pairs.append({
                    "p_len": len(p_ids),
                    "w_ids": p_ids + w_ids,
                    "l_ids": p_ids + l_ids,
                    "margin": ranked[0]["reward"] - rej["reward"],
                })
    dpo_pairs.sort(key=lambda x: -x["margin"])
    dpo_pairs = dpo_pairs[:500]
    print(f"  Selected {len(dpo_pairs)} highest-margin pairs (min margin={dpo_pairs[-1]['margin']:.2f})")

    model.eval()
    with torch.no_grad():
        for pair in dpo_pairs:
            w_t = torch.tensor([pair["w_ids"]], dtype=torch.long, device=model.device)
            l_t = torch.tensor([pair["l_ids"]], dtype=torch.long, device=model.device)
            pair["ref_w_lp"] = float(seq_logprob_tail(model, w_t, pair["p_len"]).item())
            pair["ref_l_lp"] = float(seq_logprob_tail(model, l_t, pair["p_len"]).item())

    gc.collect()
    torch.cuda.empty_cache()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
            pol_w = seq_logprob_tail(model, w_t, pair["p_len"])
            pol_l = seq_logprob_tail(model, l_t, pair["p_len"])
            ref_w = torch.tensor([pair["ref_w_lp"]], dtype=torch.float32, device=model.device)
            ref_l = torch.tensor([pair["ref_l_lp"]], dtype=torch.float32, device=model.device)
            logits_diff = beta * ((pol_w - ref_w) - (pol_l - ref_l))
            nll_anchor = -pol_w / max(1, len(pair["w_ids"]) - pair["p_len"])
            raw_dpo_loss = -F.logsigmoid(logits_diff).mean() + 0.10 * nll_anchor.mean()
            if not torch.isfinite(raw_dpo_loss):
                raise RuntimeError(f"Non-finite DPO loss at ep={ep} bi={bi}")
            (raw_dpo_loss / dpo_grad_accum).backward()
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
            f"| pair_acc={ep_acc/max(1,nb)*100:.1f}% | vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB"
        )

    dpo_sec = round(time.time() - t_dpo, 1)
    dpo_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    model.save_pretrained(str(OUT_DIR / "lora_sft_dpo"))

    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()
    dpo_raw, dpo_hyb, _ = evaluate_planner_fair(model, tokenizer, test_states, batch_size=2)

    # Protein-level N=15 paired statistical tests
    prots = sorted(dpo_hyb["protein_means"].keys())
    stats_n15 = {}
    for target_name, target_obj in [
        ("Programmatic_ExactShell", ref_prog_exact),
        ("Hybrid_DPO_SafetyGuard", dpo_hyb),
    ]:
        stats_n15[target_name] = {}
        t_vec = np.array([target_obj["protein_means"][p] for p in prots])
        for base_name, base_obj in [
            ("Random", ref_random),
            ("Frozen_1.7B", frozen_raw),
            ("LoRA_SFT_1.7B", sft_raw),
            ("LoRA_SFT_DPO_1.7B", dpo_raw),
            ("Hybrid_DPO_SafetyGuard", dpo_hyb),
            ("Programmatic_Legacy", ref_prog_legacy),
            ("Programmatic_ExactShell", ref_prog_exact),
        ]:
            if base_name == target_name:
                continue
            b_vec = np.array([base_obj["protein_means"][p] for p in prots])
            diffs = t_vec - b_vec
            pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
            stats_n15[target_name][base_name] = {
                "mean_diff": round(float(diffs.mean()), 3),
                "protein_wins": f"{int((diffs > 0).sum())}/{len(prots)}",
                "rank_biserial": round(rank_biserial(diffs), 3),
                "wilcoxon_p": round(pv, 5),
            }

    summary = {
        "n_train_states": len(train_states),
        "n_dpo_pairs": len(dpo_pairs),
        "n_test_states": len(test_states),
        "sft_sec": sft_sec,
        "sft_vram_gib": sft_vram,
        "dpo_sec": dpo_sec,
        "dpo_vram_gib": dpo_vram,
        "results": {
            "Random": ref_random,
            "Frozen_Qwen3_1.7B": frozen_raw,
            "LoRA_SFT_Qwen3_1.7B": sft_raw,
            "LoRA_SFT_DPO_Qwen3_1.7B": dpo_raw,
            "Hybrid_DPO_SafetyGuard": dpo_hyb,
            "Programmatic_Legacy": ref_prog_legacy,
            "Programmatic_ExactShell": ref_prog_exact,
            "Oracle_UpperBound": ref_oracle,
        },
        "protein_level_stats_N15": stats_n15,
    }
    out_file = OUT_DIR / "upgrade1_fair_dpo_report.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ UPGRADE 1D FAIR PLANNER SUMMARY (N=15 UNSEEN FAMILIES) ================")
    for nm, r in summary["results"].items():
        print(
            f"  {nm:26s} | Top1={r['top1_acc']*100:5.1f}% | MeanR={r['mean_reward']:+6.2f} "
            f"| DeltaR={r['mean_delta_reward']:+6.2f} | Regret={r['mean_regret_vs_oracle']:5.2f}"
        )
    print("\n--- Protein-Level Paired Stats (N=15) ---")
    print(json.dumps(stats_n15, indent=2))


if __name__ == "__main__":
    main()
