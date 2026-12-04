"""Experiment 1 (MVP): TEH 2.0 vs Strong Baselines on Multi-Point Combinatorial Thermostability Editing (K=4, B=24)."""
from __future__ import annotations

import os

import json
import math
import random
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.linear_model import BayesianRidge

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))

from evoef2_wrapper import PER_RES_CHANNELS, EvoEF2Oracle, EvoEF2Result
from neural_priors import (
    AA20,
    AA_VOL,
    KD,
    POLAR_AA,
    BiophysicalPriorEngine,
    ProteinContext,
    mutation_additive_tmpnn_ddg,
    mutation_min_ca_dist,
    mutation_mpnn_naturalness,
    mutation_surface_hydro_risk,
)

PDB_DIR = ROOT / "数据" / "v4_multi" / "pdbs"
OUT_DIR = ROOT / "结果" / "v4_mvp"
CACHE_DIR = ROOT / "结果" / "v4_mvp" / "evoef2_cache"

# 5 diverse full-size benchmark proteins (>100 aa, NOT in MegaScale) with canonical catalytic/binding cores
BENCHMARK_PROTEINS = [
    {"pdb_id": "2LZM", "chain": "A", "name": "T4_Lysozyme", "core_sites": [11, 20, 26]},
    {"pdb_id": "1BNI", "chain": "A", "name": "Barnase", "core_sites": [59, 73, 87, 102]},
    {"pdb_id": "1BVC", "chain": "A", "name": "Myoglobin", "core_sites": [43, 64, 68, 93]},
    {"pdb_id": "2RN2", "chain": "A", "name": "RNase_H", "core_sites": [10, 48, 70, 134]},
    {"pdb_id": "4LYZ", "chain": "A", "name": "HEW_Lysozyme", "core_sites": [35, 52, 62, 63, 101]},
]


@dataclass
class CandidateItem:
    mut: str          # e.g. "T157I"
    pos: int          # PDB residue number
    idx: int          # 0..L-1
    wt: str
    mt: str
    single_ddg: float  # ThermoMPNN v2 (negative = stabilizing)
    mpnn_llr: float    # ProteinMPNN LLR (positive = more natural)
    rasa: float
    bfactor_z: float
    microenv: str
    hydro_surf: float  # rASA * max(0, KD_mut - KD_wt)
    dvol: float        # AA_VOL[mt] - AA_VOL[wt]
    breaks_polar: bool # True if polar -> apolar at buried/boundary site


def get_protected_resnums(ctx: ProteinContext, core_sites: List[int], shell_A: float = 6.0) -> Set[int]:
    prot: Set[int] = set()
    core_idxs = [ctx.resnum_to_idx[r] for r in core_sites if r in ctx.resnum_to_idx]
    for i, rnum in enumerate(ctx.resnums):
        if rnum in core_sites:
            prot.add(rnum)
            continue
        if any(float(ctx.dmat[i, ci]) <= shell_A for ci in core_idxs):
            prot.add(rnum)
    return prot


def build_single_catalog(ctx: ProteinContext, protected: Set[int]) -> List[CandidateItem]:
    items: List[CandidateItem] = []
    for i, rnum in enumerate(ctx.resnums):
        if rnum in protected:
            continue
        wt = ctx.seq[i]
        for a_idx, mt in enumerate(AA20):
            if mt == wt or mt == "C":  # avoid introducing unpaired free Cys by default
                continue
            dkd_pos = max(0.0, KD[mt] - KD[wt])
            hs = float(ctx.rasa[i]) * dkd_pos
            breaks_polar = (wt in POLAR_AA) and (mt not in POLAR_AA) and (float(ctx.rasa[i]) < 0.30)
            items.append(
                CandidateItem(
                    mut=f"{wt}{rnum}{mt}",
                    pos=rnum,
                    idx=i,
                    wt=wt,
                    mt=mt,
                    single_ddg=float(ctx.single_ddg[i, a_idx]),
                    mpnn_llr=float(ctx.mpnn_llr[i, a_idx]),
                    rasa=float(ctx.rasa[i]),
                    bfactor_z=float(ctx.bfactor_z[i]),
                    microenv=ctx.microenv[i],
                    hydro_surf=hs,
                    dvol=AA_VOL[mt] - AA_VOL[wt],
                    breaks_polar=breaks_polar,
                )
            )
    return items


def compute_objective(ctx: ProteinContext, evo: EvoEF2Result, mode: str) -> Dict[str, float]:
    if not evo.ok:
        return {
            "reward": -999.0,
            "evoef2_stab": -999.0,
            "mpnn_llr": -99.0,
            "hydro_surf": 99.0,
            "vdw_clash": 99.0,
            "min_ca_dist": 0.0,
        }
    stab = -float(evo.ddg)  # positive = more stable
    llr = mutation_mpnn_naturalness(ctx, evo.mutations)
    hs = mutation_surface_hydro_risk(ctx, evo.mutations)
    clash = float(evo.vdw_clash_ddg)
    mdist = mutation_min_ca_dist(ctx, evo.mutations)

    if mode == "max_stability":
        # Maximize physical stability while avoiding severe steric clash and unnatural sequences
        reward = stab - 0.5 * max(0.0, clash - 2.0) - 1.5 * max(0.0, -1.0 - llr)
    elif mode == "solubility_preserving":
        # Maximize stability while strictly penalizing exposed hydrophobicity & preserving high naturalness
        reward = stab - 1.5 * hs - 0.5 * max(0.0, clash - 2.0) - 1.5 * max(0.0, -0.5 - llr)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "reward": float(reward),
        "evoef2_stab": float(stab),
        "mpnn_llr": float(llr),
        "hydro_surf": float(hs),
        "vdw_clash": float(clash),
        "min_ca_dist": float(mdist),
    }


def canon_key(muts: Sequence[str]) -> Tuple[str, ...]:
    return tuple(sorted(muts, key=lambda m: (int(m[1:-1]), m)))


def valid_k_combo(muts: Sequence[str], k: int) -> bool:
    if len(muts) != k:
        return False
    positions = [int(m[1:-1]) for m in muts]
    return len(set(positions)) == k


def compute_shell_credit(
    ctx: ProteinContext,
    muts: Sequence[str],
    per_residue_ddg: Optional[Dict[str, Dict[str, float]]],
    shell_A: float = 5.0,
    eps_A: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Exact local 5.0 A heavy-atom contact-shell physical credit assignment.

    Each mutated site i_k receives 100% of its own exact per-residue energy shift
    Delta E_{i_k}^{(c)} plus inverse-distance-normalized shares of every non-mutated
    neighbor residue r within d_heavy(i_k, r) <= shell_A. Shared neighbors sum to
    weight 1 across covering mutated sites (zero double-counting).
    """
    credit: Dict[str, Dict[str, float]] = {
        m: {ch: 0.0 for ch in PER_RES_CHANNELS} for m in muts
    }
    if not per_residue_ddg or not muts:
        return credit

    mut_pos_to_m = {int(m[1:-1]): m for m in muts}
    mut_idxs = {m: ctx.resnum_to_idx[int(m[1:-1])] for m in muts if int(m[1:-1]) in ctx.resnum_to_idx}

    for r_str, d_map in per_residue_ddg.items():
        rnum = int(r_str)
        if rnum in mut_pos_to_m:
            m_self = mut_pos_to_m[rnum]
            for ch in PER_RES_CHANNELS:
                credit[m_self][ch] += float(d_map.get(ch, 0.0))
            continue
        r_idx = ctx.resnum_to_idx.get(rnum)
        if r_idx is None:
            continue
        # Find mutated sites whose local heavy-atom contact shell covers residue r
        cover_inv: List[Tuple[str, float]] = []
        inv_sum = 0.0
        for m, m_idx in mut_idxs.items():
            d_h = float(ctx.heavy_dmat[r_idx, m_idx])
            if d_h <= shell_A:
                w_raw = 1.0 / max(d_h, eps_A)
                cover_inv.append((m, w_raw))
                inv_sum += w_raw
        if inv_sum > 0.0:
            for m, w_raw in cover_inv:
                w = w_raw / inv_sum
                for ch in PER_RES_CHANNELS:
                    credit[m][ch] += w * float(d_map.get(ch, 0.0))

    for m in credit:
        for ch in PER_RES_CHANNELS:
            credit[m][ch] = round(credit[m][ch], 5)
    return credit


def eval_batch(
    ctx: ProteinContext,
    oracle: EvoEF2Oracle,
    mode: str,
    candidates: List[List[str]],
    seen: Set[Tuple[str, ...]],
    history: List[dict],
    budget: int,
    require_per_residue: bool = True,
) -> List[dict]:
    to_eval: List[Tuple[str, ...]] = []
    for muts in candidates:
        if len(history) + len(to_eval) >= budget:
            break
        ck = canon_key(muts)
        if ck in seen:
            continue
        seen.add(ck)
        to_eval.append(ck)
    if not to_eval:
        return []
    evo_results = oracle.evaluate_many(
        [list(ck) for ck in to_eval],
        max_workers=4,
        use_cache=True,
        require_per_residue=require_per_residue,
    )
    new_records = []
    for ck, evo in zip(to_eval, evo_results):
        metrics = compute_objective(ctx, evo, mode)
        shell_cr = (
            compute_shell_credit(ctx, list(ck), evo.per_residue_ddg, shell_A=5.0)
            if (require_per_residue and evo.ok and evo.per_residue_ddg is not None)
            else None
        )
        rec = {
            "step": len(history) + 1,
            "muts": list(ck),
            "evo": {
                "ddg": evo.ddg,
                "vdw_clash_ddg": evo.vdw_clash_ddg,
                "vdw_pack_ddg": evo.vdw_pack_ddg,
                "hbond_ddg": evo.hbond_ddg,
                "electr_ddg": evo.electr_ddg,
                "desolv_polar_ddg": evo.desolv_polar_ddg,
                "desolv_hydro_ddg": evo.desolv_hydro_ddg,
                "rotamer_ddg": evo.rotamer_ddg,
                "ok": evo.ok,
            },
            "metrics": metrics,
            "shell_credit": shell_cr,
            "tmpnn_add_stab": -mutation_additive_tmpnn_ddg(ctx, list(ck)),
        }
        history.append(rec)
        new_records.append(rec)
    return new_records


# ---------------------------
# Baseline Methods (All B=24)
# ---------------------------

def run_m0_random(ctx, oracle, catalog, k, budget, mode, rng):
    by_pos = defaultdict(list)
    for it in catalog:
        by_pos[it.pos].append(it)
    positions = sorted(by_pos.keys())
    seen, history = set(), []
    cands = []
    seen_local = set()
    tries = 0
    while len(cands) < budget and tries < budget * 20:
        tries += 1
        chosen_pos = rng.sample(positions, k)
        muts = [rng.choice(by_pos[p]).mut for p in chosen_pos]
        ck = canon_key(muts)
        if ck not in seen_local:
            seen_local.add(ck)
            cands.append(muts)
    eval_batch(ctx, oracle, mode, cands, seen, history, budget)
    return history


def run_m1_topk_stacking(ctx, oracle, catalog, k, budget, mode, rng):
    """Strong protein engineering baseline: rank single mutations by ThermoMPNN ddG (top-1 per site) and stack."""
    best_per_pos: Dict[int, CandidateItem] = {}
    for it in catalog:
        if it.pos not in best_per_pos or it.single_ddg < best_per_pos[it.pos].single_ddg:
            best_per_pos[it.pos] = it
    ranked = sorted(best_per_pos.values(), key=lambda x: x.single_ddg)
    top_pool = ranked[:24]

    seen, history = set(), []
    from itertools import combinations
    combos = []
    for comb in combinations(top_pool[:14], k):
        score = sum(x.single_ddg for x in comb)
        combos.append((score, [x.mut for x in comb]))
    combos.sort(key=lambda x: x[0])
    chosen = [muts for _, muts in combos[:12]]
    rest = combos[12:300]
    rng.shuffle(rest)
    chosen.extend(muts for _, muts in rest[: budget])
    eval_batch(ctx, oracle, mode, chosen, seen, history, budget)
    return history


def _prior_score(it: CandidateItem, mode: str) -> float:
    """Shared lightweight prior score combining ThermoMPNN + ProteinMPNN + mode preference."""
    stab = -it.single_ddg
    if mode == "solubility_preserving":
        return stab + 0.35 * it.mpnn_llr - 1.2 * it.hydro_surf
    return stab + 0.25 * it.mpnn_llr


def run_m2_greedy_local(ctx, oracle, catalog, k, budget, mode, rng):
    """Greedy single-site coordinate ascent (4 neighbors per round) from a strong prior-seeded K-mutant."""
    ranked = sorted(catalog, key=lambda x: -_prior_score(x, mode))
    top_muts = ranked[: (80 if k <= 4 else max(120, k * 20))]
    seen, history = set(), []

    # Round 1: 4 top-prior diverse seeds
    r1 = []
    seed_pool_len = 24 if k <= 4 else max(60, k * 12)
    for offset in range(4):
        seed_pool = ranked[:seed_pool_len]
        order = list(range(len(seed_pool)))
        if offset > 0:
            head = order[: max(10, k * 3)]
            rng.shuffle(head)
            order = head + order[max(10, k * 3) :]
        init_muts, used_pos = [], set()
        for idx_o in order:
            it = seed_pool[idx_o]
            if it.pos not in used_pos:
                init_muts.append(it.mut)
                used_pos.add(it.pos)
                if len(init_muts) == k:
                    break
        if valid_k_combo(init_muts, k):
            r1.append(init_muts)
    eval_batch(ctx, oracle, mode, r1, seen, history, budget)

    while len(history) < budget:
        best_rec = max(history, key=lambda r: r["metrics"]["reward"])
        cur = list(best_rec["muts"])
        cur_pos = {int(m[1:-1]) for m in cur}
        batch = []
        batch_keys = set()
        tries = 0
        while len(batch) < 4 and tries < 120:
            tries += 1
            slot = rng.randrange(k)
            cand_it = rng.choice(top_muts[:50])
            if cand_it.pos in cur_pos and cand_it.pos != int(cur[slot][1:-1]):
                continue
            nxt = list(cur)
            nxt[slot] = cand_it.mut
            if valid_k_combo(nxt, k):
                ck = canon_key(nxt)
                if ck not in seen and ck not in batch_keys:
                    batch_keys.add(ck)
                    batch.append(nxt)
        if not batch:
            break
        eval_batch(ctx, oracle, mode, batch, seen, history, budget)
    return history


def run_m3_evo_ga(ctx, oracle, catalog, k, budget, mode, rng):
    """Evolutionary / Genetic Algorithm over K-point mutants."""
    ranked = sorted(catalog, key=lambda x: -_prior_score(x, mode))
    pool = ranked[:100]
    seen, history = set(), []

    def sample_mutant():
        chosen = []
        used = set()
        weights = [max(0.05, math.exp(0.6 * _prior_score(it, mode))) for it in pool]
        for _ in range(200):
            it = rng.choices(pool, weights=weights, k=1)[0]
            if it.pos not in used:
                chosen.append(it.mut)
                used.add(it.pos)
                if len(chosen) == k:
                    return chosen
        return chosen

    # Initial population of 6
    init_cands = []
    while len(init_cands) < 6:
        m = sample_mutant()
        if valid_k_combo(m, k):
            init_cands.append(m)
    eval_batch(ctx, oracle, mode, init_cands, seen, history, budget)

    # 3 generations x 6 offspring
    while len(history) < budget:
        parents = sorted(history, key=lambda r: -r["metrics"]["reward"])[:4]
        offspring = []
        tries = 0
        while len(offspring) < 6 and tries < 100:
            tries += 1
            p1 = rng.choice(parents)["muts"]
            p2 = rng.choice(parents)["muts"]
            # crossover
            union = list(dict.fromkeys(list(p1) + list(p2)))
            rng.shuffle(union)
            child = []
            used = set()
            for m in union:
                pos = int(m[1:-1])
                if pos not in used:
                    child.append(m)
                    used.add(pos)
                    if len(child) == k:
                        break
            # mutate 1 site with prob 0.85
            if len(child) == k and rng.random() < 0.85:
                slot = rng.randrange(k)
                old_pos = int(child[slot][1:-1])
                used.discard(old_pos)
                for _ in range(30):
                    it = rng.choice(pool[:60])
                    if it.pos not in used:
                        child[slot] = it.mut
                        used.add(it.pos)
                        break
            if valid_k_combo(child, k) and canon_key(child) not in seen:
                offspring.append(child)
        if not offspring:
            offspring = [sample_mutant()]
        eval_batch(ctx, oracle, mode, offspring, seen, history, budget)
    return history


def _combo_features(ctx: ProteinContext, mut_map: Dict[str, CandidateItem], muts: List[str]) -> np.ndarray:
    its = [mut_map[m] for m in muts]
    return np.array([
        sum(-x.single_ddg for x in its),
        float(np.mean([x.mpnn_llr for x in its])),
        sum(x.hydro_surf for x in its),
        mutation_min_ca_dist(ctx, muts) / 20.0,
        sum(1.0 for x in its if x.microenv == "E0_BURIED_POLAR_ANCHOR"),
        sum(1.0 for x in its if x.breaks_polar),
        float(np.mean([x.rasa for x in its])),
        sum(max(0.0, x.dvol) for x in its) / 200.0,
    ], dtype=np.float64)


def run_m4_bo_ucb(ctx, oracle, catalog, k, budget, mode, rng):
    """Online BayesianRidge UCB over a 600-candidate combinatorial pool."""
    mut_map = {it.mut: it for it in catalog}
    ranked = sorted(catalog, key=lambda x: -_prior_score(x, mode))
    top_single = ranked[: (70 if k <= 4 else max(120, k * 18))]

    # Build candidate pool of 600 distinct K-point combos
    pool_keys = set()
    pool_muts: List[List[str]] = []
    weights = [max(0.05, math.exp(0.5 * _prior_score(it, mode))) for it in top_single]
    tries = 0
    max_draws = 40 if k <= 4 else max(100, k * 20)
    while len(pool_muts) < 600 and tries < 6000:
        tries += 1
        chosen, used = [], set()
        for _ in range(max_draws):
            it = rng.choices(top_single, weights=weights, k=1)[0]
            if it.pos not in used:
                chosen.append(it.mut)
                used.add(it.pos)
                if len(chosen) == k:
                    break
        if len(chosen) == k:
            ck = canon_key(chosen)
            if ck not in pool_keys:
                pool_keys.add(ck)
                pool_muts.append(list(ck))

    X_pool = np.stack([_combo_features(ctx, mut_map, m) for m in pool_muts], axis=0)
    seen, history = set(), []

    # Round 1: 4 random from top-50 prior-scored pool
    prior_order = np.argsort(-X_pool[:, 0])
    init_idxs = rng.sample(list(prior_order[:40]), 4)
    eval_batch(ctx, oracle, mode, [pool_muts[i] for i in init_idxs], seen, history, budget)

    while len(history) < budget:
        X_tr = np.stack([_combo_features(ctx, mut_map, r["muts"]) for r in history], axis=0)
        y_tr = np.array([r["metrics"]["reward"] for r in history], dtype=np.float64)
        model = BayesianRidge()
        model.fit(X_tr, y_tr)
        mean, std = model.predict(X_pool, return_std=True)
        ucb = mean + 1.5 * std
        order = np.argsort(-ucb)
        batch = []
        for idx_p in order:
            ck = canon_key(pool_muts[idx_p])
            if ck not in seen:
                batch.append(pool_muts[idx_p])
                if len(batch) == 4:
                    break
        if not batch:
            break
        eval_batch(ctx, oracle, mode, batch, seen, history, budget)
    return history


# ------------------------------------------------------------------
# TEH 2.0: Biophysical Microenvironment + Epistasis + Physics Repair
# ------------------------------------------------------------------

# Optional global multiplier dict for prior-weight sensitivity ablation (default all 1.0)
PRIOR_WEIGHT_SCALES: Dict[str, float] = {
    "nat": 1.0,
    "hydro": 1.0,
    "bio_pen": 1.0,
    "epi": 1.0,
}


def _teh2_site_quality(it: CandidateItem, mode: str) -> float:
    """Biophysics-informed single-mutation score inside a microenvironment."""
    w_bio = PRIOR_WEIGHT_SCALES.get("bio_pen", 1.0)
    w_nat = PRIOR_WEIGHT_SCALES.get("nat", 1.0)
    w_hyd = PRIOR_WEIGHT_SCALES.get("hydro", 1.0)

    # Never reward breaking a buried polar H-bond anchor with a hydrophobic swap!
    penalty = 0.0
    if it.microenv == "E0_BURIED_POLAR_ANCHOR" and it.mt not in POLAR_AA:
        penalty += 2.5 * w_bio
    if it.breaks_polar:
        penalty += 1.2 * w_bio
    # Penalize huge steric volume jumps in buried core (prone to EvoEF2 vdW clash)
    if it.rasa < 0.20 and it.dvol > 55.0:
        penalty += 0.025 * w_bio * (it.dvol - 55.0)
    # Naturalness floor
    nat_bonus = w_nat * (0.45 * it.mpnn_llr - 0.8 * max(0.0, -1.0 - it.mpnn_llr))
    stab = -it.single_ddg
    if mode == "solubility_preserving":
        # Strongly suppress exposed hydrophobic additions
        return stab + nat_bonus - (1.8 * w_hyd) * it.hydro_surf - penalty
    return stab + nat_bonus - (0.15 * w_hyd) * it.hydro_surf - penalty


def _select_microenv_pools(catalog: List[CandidateItem], mode: str) -> Dict[str, List[CandidateItem]]:
    """Decompose editable actions into biophysically distinct microenvironment pools."""
    # Keep best 2 substitutions per position inside each microenvironment to prevent position collapse
    by_pos: Dict[int, List[CandidateItem]] = defaultdict(list)
    for it in catalog:
        by_pos[it.pos].append(it)

    filtered: List[CandidateItem] = []
    for pos, its in by_pos.items():
        its_sorted = sorted(its, key=lambda x: -_teh2_site_quality(x, mode))
        filtered.extend(its_sorted[:2])

    pools: Dict[str, List[CandidateItem]] = {
        "E1_CORE_PACKING": [],
        "E2_LOOP_FLEXIBLE": [],
        "E3_SURFACE_POLAR": [],
        "E4_BOUNDARY_SHELL": [],
        "ALL_SAFE": [],
    }
    for it in filtered:
        # Exclude buried polar anchors from hydrophobic destruction
        if it.microenv == "E0_BURIED_POLAR_ANCHOR" and it.mt not in POLAR_AA:
            continue
        if mode == "solubility_preserving" and it.hydro_surf > 0.35:
            continue
        pools["ALL_SAFE"].append(it)
        if it.microenv in pools:
            pools[it.microenv].append(it)

    for k_name in pools:
        pools[k_name].sort(key=lambda x: -_teh2_site_quality(x, mode))
    return pools


def _assemble_epistasis_safe_hypothesis(
    ctx: ProteinContext,
    eng: BiophysicalPriorEngine,
    pools: Dict[str, List[CandidateItem]],
    recipe: List[str],
    k: int,
    mode: str,
    rng: random.Random,
    min_sep_A: float = 8.0,
    excluded_muts: Optional[Set[str]] = None,
    locked_muts: Optional[List[str]] = None,
    mut_map: Optional[Dict[str, CandidateItem]] = None,
) -> Optional[List[str]]:
    """Assemble a K-point hypothesis honoring microenvironment recipe + spatial decoupling (>=8 A) or positive ThermoMPNN-D epistasis."""
    excluded_muts = excluded_muts or set()
    chosen: List[str] = list(locked_muts or [])
    chosen_idxs = [ctx.resnum_to_idx[int(m[1:-1])] for m in chosen]
    used_pos = {int(m[1:-1]) for m in chosen}

    slots_needed = k - len(chosen)
    if slots_needed <= 0:
        return chosen[:k]

    # Pick each remaining slot from requested microenvironment (fallback to ALL_SAFE)
    for s_i in range(slots_needed):
        env_name = recipe[s_i % len(recipe)]
        cand_list = [x for x in pools.get(env_name, []) if x.pos not in used_pos and x.mut not in excluded_muts]
        if len(cand_list) < 3:
            cand_list = [x for x in pools["ALL_SAFE"] if x.pos not in used_pos and x.mut not in excluded_muts]
        if not cand_list:
            return None

        # Top-12 candidates in this microenvironment: check spatial separation & pairwise ThermoMPNN-D epistasis!
        shortlist = cand_list[:14]
        scored = []
        close_pairs = []
        close_map = []
        for c_idx, it in enumerate(shortlist):
            if chosen_idxs:
                dists = [float(ctx.dmat[it.idx, ci]) for ci in chosen_idxs]
                min_d = min(dists)
            else:
                min_d = 99.0
            if min_d < min_sep_A:
                for cm in chosen:
                    close_pairs.append((cm, it.mut))
                    close_map.append((c_idx, cm, it))
            scored.append([_teh2_site_quality(it, mode), min_d, it])

        # Batch epistatic check via ThermoMPNN-D ONLY for spatially proximal pairs (< 8 A)!
        if close_pairs:
            dpreds = eng.predict_doubles(ctx.pdb_id, ctx.chain, close_pairs)
            epi_adj = defaultdict(float)
            w_epi = PRIOR_WEIGHT_SCALES.get("epi", 1.0)
            for (c_idx, cm, it), pred_ij in zip(close_map, dpreds):
                s_cm = mutation_additive_tmpnn_ddg(ctx, [cm])
                s_it = it.single_ddg
                # epistasis: pred_ij - (s_cm + s_it); negative = synergistic stabilization, positive = clash/anti-synergy!
                epi = float(pred_ij) - (s_cm + s_it)
                # Penalize negative epistasis (positive ddG shift) heavily, reward synergy!
                epi_adj[c_idx] += w_epi * (-1.5 * epi - 0.6)  # slight distance caution
            for c_idx, adj in epi_adj.items():
                scored[c_idx][0] += adj

        # Softmax / top-biased sampling for diversity across rounds while strongly favoring top quality
        scored.sort(key=lambda x: -x[0])
        top_n = scored[: min(5, len(scored))]
        max_sc = top_n[0][0]
        ws = [math.exp(1.2 * (x[0] - max_sc)) for x in top_n]
        picked = rng.choices(top_n, weights=ws, k=1)[0][2]
        chosen.append(picked.mut)
        chosen_idxs.append(picked.idx)
        used_pos.add(picked.pos)

    return chosen if valid_k_combo(chosen, k) else None


def run_a1_teh2_norepair(ctx, eng, oracle, catalog, k, budget, mode, rng):
    """Ablation: TEH 2.0 microenvironment decomposition + epistasis-safe assembly WITHOUT physics-attributed repair."""
    pools = _select_microenv_pools(catalog, mode)
    mut_map = {it.mut: it for it in catalog}
    if mode == "solubility_preserving":
        recipes = [
            ["E1_CORE_PACKING", "E3_SURFACE_POLAR", "E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR"],
            ["E1_CORE_PACKING", "E1_CORE_PACKING", "E3_SURFACE_POLAR", "E4_BOUNDARY_SHELL"],
            ["E3_SURFACE_POLAR", "E2_LOOP_FLEXIBLE", "E4_BOUNDARY_SHELL", "E1_CORE_PACKING"],
            ["ALL_SAFE", "E3_SURFACE_POLAR", "E1_CORE_PACKING", "E2_LOOP_FLEXIBLE"],
        ]
    else:
        recipes = [
            ["E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR"],
            ["E1_CORE_PACKING", "E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE"],
            ["E4_BOUNDARY_SHELL", "E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR", "E1_CORE_PACKING"],
            ["ALL_SAFE", "E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E3_SURFACE_POLAR"],
        ]

    seen, history = set(), []
    cands = []
    cands_keys = set()
    tries = 0
    while len(cands) < budget and tries < budget * 12:
        tries += 1
        rec_env = recipes[tries % len(recipes)]
        cand = _assemble_epistasis_safe_hypothesis(
            ctx, eng, pools, rec_env, k, mode, rng, min_sep_A=8.0, mut_map=mut_map
        )
        if cand:
            ck = canon_key(cand)
            if ck not in cands_keys:
                cands_keys.add(ck)
                cands.append(cand)
    eval_batch(ctx, oracle, mode, cands, seen, history, budget)
    return history


def _diagnose_and_repair(
    ctx: ProteinContext,
    eng: BiophysicalPriorEngine,
    pools: Dict[str, List[CandidateItem]],
    mut_map: Dict[str, CandidateItem],
    parent_rec: dict,
    mut_credit: Dict[str, List[float]],
    bad_muts: Set[str],
    k: int,
    mode: str,
    rng: random.Random,
) -> Tuple[Optional[List[str]], str]:
    """Exact local 5.0 A contact-shell physical credit assignment & targeted lock-(K-1)-fix-1 repair."""
    evo = parent_rec["evo"]
    met = parent_rec["metrics"]
    muts = list(parent_rec["muts"])
    its = [mut_map[m] for m in muts]
    sc = parent_rec.get("shell_credit")

    # Identify dominant physical failure mode from EvoEF2 energy decomposition + mode constraints
    clash = evo["vdw_clash_ddg"]
    hb_el = evo["hbond_ddg"] + evo["electr_ddg"]
    rot = evo["rotamer_ddg"]
    hs = met["hydro_surf"]
    llr = met["mpnn_llr"]

    diagnosis = "ANCHOR_REFINEMENT"
    culprit_idx = None

    if mode == "solubility_preserving" and hs > 0.25:
        diagnosis = "SOLUBILITY_REPAIR"
        culprit_idx = max(range(k), key=lambda i: its[i].hydro_surf)
        target_env = ["E3_SURFACE_POLAR", "E1_CORE_PACKING"]
    elif clash > 1.5:
        diagnosis = "STERIC_CLASH_REPAIR"
        # Exact 3D local contact-shell vdW clash attribution (zero hand-tuned weights)
        assert sc is not None, "shell_credit must be populated for exact physical attribution"
        culprit_idx = max(range(k), key=lambda i: sc[muts[i]]["vdw_clash"])
        target_env = ["E2_LOOP_FLEXIBLE", "E3_SURFACE_POLAR", "E4_BOUNDARY_SHELL"]
    elif hb_el > 1.0:
        diagnosis = "HBOND_ELECTRO_REPAIR"
        assert sc is not None, "shell_credit must be populated for exact physical attribution"
        culprit_idx = max(range(k), key=lambda i: sc[muts[i]]["hbond"] + sc[muts[i]]["electr"])
        target_env = ["E1_CORE_PACKING", "E3_SURFACE_POLAR", "E4_BOUNDARY_SHELL"]
    elif llr < -0.6:
        diagnosis = "NATURALNESS_REPAIR"
        culprit_idx = min(range(k), key=lambda i: its[i].mpnn_llr)
        target_env = ["ALL_SAFE"]
    elif rot > 1.5:
        diagnosis = "ROTAMER_STRAIN_REPAIR"
        assert sc is not None, "shell_credit must be populated for exact physical attribution"
        culprit_idx = max(range(k), key=lambda i: sc[muts[i]]["rotamer"])
        target_env = ["E3_SURFACE_POLAR", "E2_LOOP_FLEXIBLE"]
    else:
        # No severe physical defect -> lock the (K-1) strongest-evidence anchors combining exact local 3D stabilization
        # (-Delta E_shell^total) and structural prior quality (prevents rigid-backbone EvoEF2 overfitting), upgrading the weakest link
        diagnosis = "ANCHOR_LOCK_UPGRADE"
        assert sc is not None, "shell_credit must be populated for exact physical attribution"
        culprit_idx = min(
            range(k),
            key=lambda i: (-sc[muts[i]]["total"]) + _teh2_site_quality(its[i], mode),
        )
        target_env = ["ALL_SAFE", "E1_CORE_PACKING", "E4_BOUNDARY_SHELL", "E3_SURFACE_POLAR"]

    locked = [muts[i] for i in range(k) if i != culprit_idx]
    culprit_mut = muts[culprit_idx]
    local_excl = set(bad_muts) | {culprit_mut}

    cand = _assemble_epistasis_safe_hypothesis(
        ctx, eng, pools, target_env, k, mode, rng,
        min_sep_A=8.5 if diagnosis == "STERIC_CLASH_REPAIR" else 8.0,
        excluded_muts=local_excl,
        locked_muts=locked,
        mut_map=mut_map,
    )
    return cand, diagnosis


def run_m5_teh2_full(ctx, eng, oracle, catalog, k, budget, mode, rng):
    """Full TEH 2.0: Microenvironment Probing -> Physics-Attributed Diagnosis & Targeted Repair -> Anchor Locking."""
    pools = _select_microenv_pools(catalog, mode)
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
    diag_log: List[str] = []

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

    # Rounds 2..6 (4 slots each): Targeted Physics-Attributed Repair + Anchor-Locking + 1 Microenvironment Exploration
    round_num = 1
    while len(history) < budget:
        round_num += 1
        # Update bad_muts: mutations repeatedly associated with severe clash or very negative reward
        for m, vals in mut_credit.items():
            if len(vals) >= 2 and float(np.mean(vals)) < -1.0:
                bad_muts.add(m)

        ranked_hist = sorted(history, key=lambda r: -r["metrics"]["reward"])
        batch = []

        # Slot 1 & 2: Targeted physics-attributed repair on the top-1 and top-2 parents
        for p_idx in range(min(2, len(ranked_hist))):
            parent = ranked_hist[p_idx]
            for _ in range(8):
                cand, diag = _diagnose_and_repair(
                    ctx, eng, pools, mut_map, parent, mut_credit, bad_muts, k, mode, rng
                )
                if cand and canon_key(cand) not in seen and canon_key(cand) not in {canon_key(x) for x in batch}:
                    batch.append(cand)
                    diag_log.append(f"R{round_num}:{diag}")
                    break

        # Slot 3: Anchor-lock recombination from empirically best single mutations observed so far
        best_emp = sorted(
            [(float(np.mean(v)) + 0.3 * _teh2_site_quality(mut_map[m], mode), m) for m, v in mut_credit.items() if m not in bad_muts],
            key=lambda x: -x[0],
        )
        locked_top = []
        used_p = set()
        for _, m in best_emp:
            p = int(m[1:-1])
            if p not in used_p:
                # verify >= 8 A from existing locked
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
                diag_log.append(f"R{round_num}:ANCHOR_RECOMB")
                break

        # Slot 4: Controlled microenvironment exploration (avoid local optima)
        for _ in range(8):
            rec_env = probe_recipes[(round_num + rng.randrange(4)) % len(probe_recipes)]
            cand = _assemble_epistasis_safe_hypothesis(
                ctx, eng, pools, rec_env, k, mode, rng,
                min_sep_A=8.0, excluded_muts=bad_muts, mut_map=mut_map
            )
            if cand and canon_key(cand) not in seen and canon_key(cand) not in {canon_key(x) for x in batch}:
                batch.append(cand)
                diag_log.append(f"R{round_num}:MICROENV_EXPLORE")
                break

        if not batch:
            break
        new_recs = eval_batch(ctx, oracle, mode, batch, seen, history, budget)
        for rec in new_recs:
            for m in rec["muts"]:
                mut_credit[m].append(rec["metrics"]["reward"])

    return history


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    K_EDITS = 4
    BUDGET = 24
    SEEDS = [7, 19, 43]
    MODES = ["max_stability", "solubility_preserving"]

    eng = BiophysicalPriorEngine()
    results = []
    t_start = time.time()

    for pinfo in BENCHMARK_PROTEINS:
        pdb_id, chain = pinfo["pdb_id"], pinfo["chain"]
        pdb_path = PDB_DIR / f"{pdb_id}.pdb"
        print(f"\n================ {pdb_id}_{chain} ({pinfo['name']}) ================")
        ctx = eng.build_context(pdb_id, pdb_path, chain)
        protected = get_protected_resnums(ctx, pinfo["core_sites"], shell_A=6.0)
        catalog = build_single_catalog(ctx, protected)
        oracle = EvoEF2Oracle(pdb_path, chain, CACHE_DIR / f"{pdb_id}{chain}", num_runs=3)
        print(f"L={len(ctx.resnums)}, protected={len(protected)}, editable_actions={len(catalog)}, WT_E={oracle.wt_summary['total']:.2f}")

        for mode in MODES:
            print(f"  -- Mode: {mode} --")
            mode_scores = defaultdict(list)
            mode_stabs = defaultdict(list)
            mode_hs = defaultdict(list)
            mode_llr = defaultdict(list)

            for seed in SEEDS:
                methods = [
                    ("M0_Random", lambda r: run_m0_random(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M1_TopK_Stacking", lambda r: run_m1_topk_stacking(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M2_Greedy_Local", lambda r: run_m2_greedy_local(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M3_Evo_GA", lambda r: run_m3_evo_ga(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M4_BO_UCB", lambda r: run_m4_bo_ucb(ctx, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("A1_TEH2_NoRepair", lambda r: run_a1_teh2_norepair(ctx, eng, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                    ("M5_TEH2_Full", lambda r: run_m5_teh2_full(ctx, eng, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                ]
                for mname, fn in methods:
                    seed_offset = zlib.crc32(f"{pdb_id}|{mode}|{mname}".encode("utf-8")) % 100000
                    rng = random.Random(seed * 100003 + seed_offset)
                    hist = fn(rng)
                    best = max(hist, key=lambda x: x["metrics"]["reward"])
                    b_at_8 = max(hist[:8], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                    b_at_16 = max(hist[:16], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                    b_at_24 = best["metrics"]["reward"]
                    mode_scores[mname].append(b_at_24)
                    mode_stabs[mname].append(best["metrics"]["evoef2_stab"])
                    mode_hs[mname].append(best["metrics"]["hydro_surf"])
                    mode_llr[mname].append(best["metrics"]["mpnn_llr"])
                    results.append({
                        "pdb": f"{pdb_id}{chain}",
                        "name": pinfo["name"],
                        "mode": mode,
                        "seed": seed,
                        "method": mname,
                        "n_evals": len(hist),
                        "best_at_8": b_at_8,
                        "best_at_16": b_at_16,
                        "best_at_24": b_at_24,
                        "best_muts": best["muts"],
                        "best_metrics": best["metrics"],
                        "best_evo": best["evo"],
                        "best_tmpnn_add_stab": best["tmpnn_add_stab"],
                    })

            for mname in ["M0_Random", "M1_TopK_Stacking", "M2_Greedy_Local", "M3_Evo_GA", "M4_BO_UCB", "A1_TEH2_NoRepair", "M5_TEH2_Full"]:
                print(
                    f"    {mname:18s} | Reward@24={np.mean(mode_scores[mname]):+6.2f} "
                    f"| EvoEF2_stab={np.mean(mode_stabs[mname]):+6.2f} "
                    f"| MPNN_LLR={np.mean(mode_llr[mname]):+5.2f} "
                    f"| HydroSurf={np.mean(mode_hs[mname]):4.2f}"
                )

    # Grand summary across all 5 proteins x 3 seeds
    print(f"\n================ GRAND SUMMARY (5 Proteins x 3 Seeds = 15 Runs/Mode, K=4, B=24, wall={time.time()-t_start:.1f}s) ================")
    summary = {}
    for mode in MODES:
        print(f"\n--- Mode: {mode} ---")
        summary[mode] = {}
        for mname in ["M0_Random", "M1_TopK_Stacking", "M2_Greedy_Local", "M3_Evo_GA", "M4_BO_UCB", "A1_TEH2_NoRepair", "M5_TEH2_Full"]:
            sub = [r for r in results if r["mode"] == mode and r["method"] == mname]
            s = {
                "reward_at_8": round(float(np.mean([r["best_at_8"] for r in sub])), 3),
                "reward_at_16": round(float(np.mean([r["best_at_16"] for r in sub])), 3),
                "reward_at_24": round(float(np.mean([r["best_at_24"] for r in sub])), 3),
                "reward_std": round(float(np.std([r["best_at_24"] for r in sub])), 3),
                "evoef2_stab": round(float(np.mean([r["best_metrics"]["evoef2_stab"] for r in sub])), 3),
                "mpnn_llr": round(float(np.mean([r["best_metrics"]["mpnn_llr"] for r in sub])), 3),
                "hydro_surf": round(float(np.mean([r["best_metrics"]["hydro_surf"] for r in sub])), 3),
                "vdw_clash": round(float(np.mean([r["best_metrics"]["vdw_clash"] for r in sub])), 3),
                "tmpnn_add_stab": round(float(np.mean([r["best_tmpnn_add_stab"] for r in sub])), 3),
            }
            summary[mode][mname] = s
            print(
                f"  {mname:18s} | R@8={s['reward_at_8']:+6.2f} | R@16={s['reward_at_16']:+6.2f} | R@24={s['reward_at_24']:+6.2f} (±{s['reward_std']:4.2f}) "
                f"| EvoStab={s['evoef2_stab']:+6.2f} | LLR={s['mpnn_llr']:+5.2f} | Hydro={s['hydro_surf']:4.2f} | Clash={s['vdw_clash']:+5.2f}"
            )

    out_path = OUT_DIR / "teh2_mvp_results.json"
    out_path.write_text(json.dumps({"summary": summary, "runs": results}, indent=2), encoding="utf-8")
    print(f"\nSaved full MVP results to {out_path}")


if __name__ == "__main__":
    main()
