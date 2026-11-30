"""Phase 4.5 (Supplementary): Three-in-One SolubleMPNN Cross-Family Evaluation (N=15 Unseen Families, K=4, B=24).

Strictly READ-ONLY with respect to all frozen Phase 4.4 main results and tables.
Evaluates three complementary questions under identical N=15 MMseqs2 <20% protocol:
  1) Out-of-Loop Independent SolubleMPNN Audit on ALL 630 frozen Phase 4.4 designs
     (both WT-masked LLR and joint mutant-context conditional LLR across Mode A & Mode B).
  2) Fair External SolubleMPNN Baselines in Mode B (solubility_preserving, K=4, B=24, 3 seeds):
     - S1_SolubleMPNN_TopK: zero-shot SolubleMPNN single-site LLR ranking + Top-K stacking (B=24 EvoEF2 re-ranking).
     - S2_SolubleMPNN_AR_B24: native autoregressive SolubleMPNN conditional decoding (T=0.2) of K=4 sites
       conditioned on fixed WT background + prior sampled mutations, with B=24 EvoEF2 re-ranking.
  3) Prior-Agnostic Modularity Ablation in Mode B:
     - S3_VeriThermo_SolublePrior: VeriThermo (Full) with internal vanilla ProteinMPNN prior swapped
       for SolubleMPNN (evaluated strictly under the exact frozen Phase 4.4 reward & blind consensus rubric).
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import json
import math
import random
import shutil
import sys
import time
import zlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
sys.path.insert(0, str(ROOT / "src" / "experiments"))

from evoef2_wrapper import EvoEF2Oracle
from independent_blind_eval import ESM2Scorer
from neural_priors import (
    AA20,
    AA_TO_IDX,
    BiophysicalPriorEngine,
    ProteinContext,
    mutation_additive_tmpnn_ddg,
)
from phase4_4_crossfamily_bench import (
    holm_adjust,
    rank_biserial,
    run_m5_teh2_full_v2,
)
from teh2_mvp import (
    CandidateItem,
    build_single_catalog,
    canon_key,
    eval_batch,
    get_protected_resnums,
)

SPLITS_JSON = ROOT / "data" / "protein_splits.json"
PDB_DIR = ROOT / "data" / "pdbs"
ORIG_CACHE_DIR = ROOT / "结果" / "v4_formal" / "evoef2_cache"
PHASE44_JSON = ROOT / "results" / "crossfamily_benchmark" / "phase4_4_formal_results.json"

SOLUBLE_WEIGHTS = ROOT / "third_party" / "ThermoMPNN-D" / "soluble_model_weights" / "v_48_020.pt"
OUT_DIR = ROOT / "results" / "solublempnn_controls"
SUPP_CACHE_DIR = OUT_DIR / "evoef2_cache"
PER_PROT_DIR = OUT_DIR / "per_protein"

K_EDITS = 4
BUDGET = 24
SEEDS = [7, 19, 43]
NEW_METHODS = [
    "S1_SolubleMPNN_TopK",
    "S2_SolubleMPNN_AR_B24",
    "S3_VeriThermo_SolublePrior",
]


class SolubleMPNNEngine:
    """Loads official SolubleMPNN (v_48_020.pt) into a cloned ProteinMPNN module."""

    def __init__(self, base_mpnn: torch.nn.Module, ckpt_path: Path, device: str):
        self.device = device
        self.mpnn = copy.deepcopy(base_mpnn).to(device).eval()
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        missing, unexpected = self.mpnn.load_state_dict(ckpt["model_state_dict"], strict=True)
        assert not missing and not unexpected, f"Weight mismatch: {missing}, {unexpected}"
        self._enc_cache: Dict[str, dict] = {}

    @torch.no_grad()
    def encode_pdb(self, pkey: str, pdb_path: Path, chain: str) -> dict:
        if pkey in self._enc_cache:
            return self._enc_cache[pkey]

        from thermompnn.ssm_utils import load_pdb
        from thermompnn.datasets.v2_datasets import tied_featurize_mut
        from thermompnn.datasets.dataset_utils import Mutation
        from proteinmpnn.model_utils import gather_nodes, cat_neighbors_nodes

        pdb_loaded = load_pdb(str(pdb_path), [chain])
        pdb = pdb_loaded[0] if isinstance(pdb_loaded, list) else pdb_loaded
        raw_resns = pdb[f"resn_list_{chain}"]
        raw_seq = pdb[f"seq_chain_{chain}"]

        resnums, valid_indices = [], []
        for idx, (rn, aa) in enumerate(zip(raw_resns, raw_seq)):
            if aa in AA20 and rn.lstrip("-").isdigit():
                resnums.append(int(rn))
                valid_indices.append(idx)

        pdb_copy = dict(pdb)
        pdb_copy["mutation"] = Mutation([0], ["A"], ["A"], [0.0], "")
        batch = tied_featurize_mut([pdb_copy])
        X, S, mask, lengths, chain_M, chain_encoding_all, residue_idx = [
            b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch[:7]
        ]
        X = torch.nan_to_num(X, nan=0.0)

        E, E_idx = self.mpnn.features(X, mask, residue_idx, chain_encoding_all)
        h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=self.device)
        h_E = self.mpnn.W_e(E)
        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in self.mpnn.encoder_layers:
            h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, mask_attend)

        h_S_wt = self.mpnn.W_s(S)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S_wt), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V_enc, h_EX_encoder, E_idx)

        # Compute WT masked-decoding LLR (exact same 4-order causal protocol as BiophysicalPriorEngine)
        L = X.shape[1]
        h_ES_wt = cat_neighbors_nodes(h_S_wt, h_E, E_idx)
        log_probs_acc = torch.zeros((L, 21), device=self.device)
        n_orders = 4
        gen = torch.Generator(device=self.device)
        gen.manual_seed(2026)
        for _ in range(n_orders):
            randn = torch.randn((1, L), generator=gen, device=self.device)
            decoding_order = torch.argsort(torch.abs(randn), dim=-1)
            perm_rev = F.one_hot(decoding_order, num_classes=L).float()
            order_mask_bw = torch.einsum(
                "ij,biq,bjp->bqp",
                1.0 - torch.triu(torch.ones((L, L), device=self.device)),
                perm_rev,
                perm_rev,
            )
            m_att = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
            m_1d = mask.view([1, L, 1, 1])
            mask_bw = m_1d * m_att
            mask_fw = m_1d * (1.0 - m_att)

            h_V = h_V_enc.clone()
            h_EXV_fw = mask_fw * h_EXV_encoder
            for layer in self.mpnn.decoder_layers:
                h_ESV = cat_neighbors_nodes(h_V, h_ES_wt, E_idx)
                h_ESV = mask_bw * h_ESV + h_EXV_fw
                h_V = layer(h_V, h_ESV, mask)
            logits = self.mpnn.W_out(h_V)
            log_probs_acc += F.log_softmax(logits, dim=-1)[0]

        log_probs_wt = (log_probs_acc / n_orders).cpu().numpy()
        wt_idx = S[0].cpu().numpy()
        llr_full = log_probs_wt[:, :20] - log_probs_wt[np.arange(L), wt_idx][:, None]
        llr_valid = llr_full[valid_indices]

        cache = {
            "S_wt": S,
            "mask": mask,
            "E_idx": E_idx,
            "h_V_enc": h_V_enc,
            "h_E": h_E,
            "h_EXV_encoder": h_EXV_encoder,
            "L_raw": L,
            "resnums": resnums,
            "valid_indices": valid_indices,
            "rnum_to_raw": {r: raw_i for r, raw_i in zip(resnums, valid_indices)},
            "llr_valid": llr_valid,  # [L_valid, 20]
        }
        self._enc_cache[pkey] = cache
        return cache

    @torch.no_grad()
    def _decode_with_visible_mask(self, cache: dict, S_seq: torch.Tensor, visible_1d: torch.Tensor) -> torch.Tensor:
        """Run SolubleMPNN decoder where positions with visible_1d==1 have their sequence revealed to all positions,
        and positions with visible_1d==0 are hidden (cannot be attended to via sequence embeddings).
        Returns logits [L_raw, 21]."""
        from proteinmpnn.model_utils import cat_neighbors_nodes

        mask = cache["mask"]
        E_idx = cache["E_idx"]
        h_V_enc = cache["h_V_enc"]
        h_E = cache["h_E"]
        h_EXV_encoder = cache["h_EXV_encoder"]
        L = cache["L_raw"]

        h_S = self.mpnn.W_s(S_seq)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)

        # Neighbor j's sequence is visible to node i iff visible_1d[j] == 1 (and i != j implicitly for hidden targets)
        vis_row = visible_1d.view(1, 1, L).expand(1, L, L)
        m_att = torch.gather(vis_row, 2, E_idx).unsqueeze(-1)
        m_1d = mask.view([1, L, 1, 1])
        mask_bw = m_1d * m_att
        mask_fw = m_1d * (1.0 - m_att)

        h_V = h_V_enc.clone()
        h_EXV_fw = mask_fw * h_EXV_encoder
        for layer in self.mpnn.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_fw
            h_V = layer(h_V, h_ESV, mask)
        return self.mpnn.W_out(h_V)[0]  # [L_raw, 21]

    @torch.no_grad()
    def score_mutant_wt_and_joint_llr(self, pkey: str, ctx: ProteinContext, muts: List[str]) -> Tuple[float, float]:
        """Return (wt_masked_mean_llr, mutant_context_joint_mean_llr) from SolubleMPNN."""
        cache = self._enc_cache[pkey]
        llr_valid = cache["llr_valid"]
        r2raw = cache["rnum_to_raw"]

        # 1) WT-masked mean LLR
        wt_vals = []
        for m in muts:
            idx = ctx.resnum_to_idx[int(m[1:-1])]
            wt_vals.append(float(llr_valid[idx, AA20.index(m[-1])]))
        wt_mean = float(np.mean(wt_vals)) if wt_vals else 0.0

        # 2) Mutant-context conditional LLR: score each mutated position i conditioned on WT backbone
        #    and all other L-1 residues INCLUDING the other K-1 mutations!
        S_mut = cache["S_wt"].clone()
        S_wt = cache["S_wt"]
        L = cache["L_raw"]
        for m in muts:
            raw_i = r2raw[int(m[1:-1])]
            S_mut[0, raw_i] = AA_TO_IDX[m[-1]]

        joint_vals = []
        for m in muts:
            raw_i = r2raw[int(m[1:-1])]
            vis = torch.ones(L, device=self.device)
            vis[raw_i] = 0.0
            logits_m = self._decode_with_visible_mask(cache, S_mut, vis)
            lp_m = F.log_softmax(logits_m[raw_i], dim=-1)

            logits_w = self._decode_with_visible_mask(cache, S_wt, vis)
            lp_w = F.log_softmax(logits_w[raw_i], dim=-1)

            mt_idx = AA_TO_IDX[m[-1]]
            wt_idx = AA_TO_IDX[m[0]]
            joint_vals.append(float(lp_m[mt_idx].item() - lp_w[wt_idx].item()))

        return wt_mean, float(np.mean(joint_vals)) if joint_vals else 0.0

    @torch.no_grad()
    def sample_autoregressive_k_mutants(
        self,
        pkey: str,
        ctx: ProteinContext,
        protected: Set[int],
        k: int,
        budget: int,
        rng: random.Random,
        temperature: float = 0.2,
    ) -> List[List[str]]:
        """Native autoregressive SolubleMPNN K-point multi-site sampling conditioned on fixed WT context.

        For each proposal:
          1) Choose K distinct unprotected sites weighted by SolubleMPNN's top positive substitution preference.
          2) Reveal all L-K fixed WT residues, then autoregressively decode the K chosen sites in random order
             at temperature T=0.2 (masking WT, Cys, X), feeding each sampled mutation back into S_cur before
             decoding the next site.
        """
        cache = self._enc_cache[pkey]
        llr_valid = cache["llr_valid"]
        r2raw = cache["rnum_to_raw"]
        L_raw = cache["L_raw"]

        # Rank unprotected sites by their best non-WT non-Cys SolubleMPNN LLR
        cys_idx = AA20.index("C")
        site_scores: List[Tuple[float, int, int]] = []  # (best_llr, valid_idx, resnum)
        for v_idx, rnum in enumerate(ctx.resnums):
            if rnum in protected:
                continue
            wt_aa = ctx.seq[v_idx]
            wt_i = AA20.index(wt_aa)
            row = llr_valid[v_idx].copy()
            row[wt_i] = -1e9
            row[cys_idx] = -1e9
            best_s = float(np.max(row))
            site_scores.append((best_s, v_idx, rnum))

        site_scores.sort(key=lambda x: -x[0])
        top_sites = site_scores[: min(24, len(site_scores))]
        max_s = top_sites[0][0]
        site_weights = [math.exp(max(-10.0, min(10.0, (s - max_s) / 1.0))) for s, _, _ in top_sites]

        proposals: List[List[str]] = []
        seen_keys: Set[Tuple[str, ...]] = set()
        tries = 0
        cys_mpnn_idx = AA_TO_IDX["C"]

        while len(proposals) < budget and tries < budget * 12:
            tries += 1
            # Sample K distinct positions without replacement according to site_weights
            chosen_sites: List[Tuple[float, int, int]] = []
            used_rnums: Set[int] = set()
            sub_tries = 0
            while len(chosen_sites) < k and sub_tries < 100:
                sub_tries += 1
                pick = rng.choices(top_sites, weights=site_weights, k=1)[0]
                if pick[2] not in used_rnums:
                    used_rnums.add(pick[2])
                    chosen_sites.append(pick)
            if len(chosen_sites) < k:
                continue

            rng.shuffle(chosen_sites)

            S_cur = cache["S_wt"].clone()
            vis = torch.ones(L_raw, device=self.device)
            for _, _, rnum in chosen_sites:
                vis[r2raw[rnum]] = 0.0

            muts: List[str] = []
            for _, v_idx, rnum in chosen_sites:
                raw_i = r2raw[rnum]
                logits = self._decode_with_visible_mask(cache, S_cur, vis)[raw_i, :20].clone()
                wt_aa = ctx.seq[v_idx]
                logits[AA_TO_IDX[wt_aa]] = -1e9
                logits[cys_mpnn_idx] = -1e9

                # Temperature-scaled autoregressive sampling
                scaled = logits / max(0.05, temperature)
                probs = F.softmax(scaled, dim=-1).cpu().numpy().astype(np.float64)
                probs = probs / probs.sum()
                # Deterministic draw using Python rng
                u = rng.random()
                cdf = 0.0
                mt_i = 0
                for a_i, p_a in enumerate(probs):
                    cdf += p_a
                    if u <= cdf:
                        mt_i = a_i
                        break
                mt_aa = AA20[mt_i]
                S_cur[0, raw_i] = mt_i
                vis[raw_i] = 1.0  # reveal newly sampled mutation to subsequent target sites!
                muts.append(f"{wt_aa}{rnum}{mt_aa}")

            ck = canon_key(muts)
            if ck not in seen_keys:
                seen_keys.add(ck)
                proposals.append(list(ck))

        return proposals


def run_s1_solublempnn_topk(ctx_eval, sol_llr, oracle, catalog, k, budget, mode, rng):
    """S1: Zero-shot SolubleMPNN single-site LLR ranking + Top-K stacking (exact mirror of M1_TopK_Stacking)."""
    best_per_pos: Dict[int, Tuple[float, CandidateItem]] = {}
    for it in catalog:
        s_val = float(sol_llr[it.idx, AA20.index(it.mt)])
        if it.pos not in best_per_pos or s_val > best_per_pos[it.pos][0]:
            best_per_pos[it.pos] = (s_val, it)
    ranked = sorted(best_per_pos.values(), key=lambda x: -x[0])
    top_pool = ranked[:24]

    seen, history = set(), []
    combos = []
    for comb in combinations(top_pool[:14], k):
        score = sum(x[0] for x in comb)
        combos.append((score, [x[1].mut for x in comb]))
    combos.sort(key=lambda x: -x[0])
    chosen = [muts for _, muts in combos[:12]]
    rest = combos[12:300]
    rng.shuffle(rest)
    chosen.extend(muts for _, muts in rest[:budget])
    eval_batch(ctx_eval, oracle, mode, chosen, seen, history, budget)
    return history


def run_s2_solublempnn_ar(ctx_eval, sol_eng, pkey, protected, oracle, k, budget, mode, rng):
    """S2: Native autoregressive SolubleMPNN K=4 sampling (T=0.2) + B=24 EvoEF2 re-ranking."""
    cands = sol_eng.sample_autoregressive_k_mutants(
        pkey=pkey, ctx=ctx_eval, protected=protected, k=k, budget=budget, rng=rng, temperature=0.2
    )
    seen, history = set(), []
    eval_batch(ctx_eval, oracle, mode, cands, seen, history, budget)
    return history


def run_s3_verithermo_soluble_prior(ctx_eval, sol_llr, eng, oracle, protected, k, budget, mode, rng):
    """S3: VeriThermo (Full) with internal ProteinMPNN prior replaced by SolubleMPNN.

    Internal candidate ranking / microenvironment pool construction uses SolubleMPNN LLR,
    while EvoEF2 objective evaluation uses ctx_eval (exact frozen Table 3 reward rubric)
    so reward values are 100% apples-to-apples comparable!
    """
    ctx_sol_internal = dataclasses.replace(ctx_eval, mpnn_llr=sol_llr)
    catalog_sol = build_single_catalog(ctx_sol_internal, protected)
    return run_m5_teh2_full_v2(ctx_eval, eng, oracle, catalog_sol, k, budget, mode, rng)


def prepare_isolated_cache(pkey: str) -> Path:
    """Copy ONLY the 3 WT baseline files from original cache into isolated supp cache (read-only on original)."""
    src = ORIG_CACHE_DIR / pkey
    dst = SUPP_CACHE_DIR / pkey
    dst.mkdir(parents=True, exist_ok=True)
    for fname in os.listdir(src):
        if fname.endswith("_clean.pdb") or fname.endswith("_Repair.pdb") or fname.endswith("_wt_energy.json"):
            dst_f = dst / fname
            if not dst_f.exists():
                shutil.copy2(src / fname, dst_f)
    return dst


def compute_tmpnn_d_epi(ctx: ProteinContext, eng: BiophysicalPriorEngine, pdb_id: str, chain: str, muts: List[str]) -> float:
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
    return float(-(add_ddg + epi_corr))


import os


def main():
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_PROT_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    test_prots = splits["test"]
    phase44 = json.loads(PHASE44_JSON.read_text(encoding="utf-8"))
    frozen_runs = phase44["runs"]

    print("=== [Phase 4.5] Loading BiophysicalPriorEngine + Official SolubleMPNN (v_48_020.pt) ===")
    eng = BiophysicalPriorEngine()
    sol_eng = SolubleMPNNEngine(eng.model_single.prot_mpnn, SOLUBLE_WEIGHTS, eng.device)

    ctxs: Dict[str, ProteinContext] = {}
    new_runs: List[dict] = []

    for p_idx, pinfo in enumerate(test_prots, 1):
        pdb_id, chain, pkey = pinfo["pdb_id"], pinfo["chain"], pinfo["key"]
        pdb_path = PDB_DIR / f"{pdb_id}.pdb"
        cache_dir = prepare_isolated_cache(pkey)
        oracle = EvoEF2Oracle(pdb_path, chain, cache_dir)
        ctx = eng.build_context(pdb_id, oracle.clean_pdb, chain)
        sol_cache = sol_eng.encode_pdb(pkey, oracle.clean_pdb, chain)
        sol_llr = sol_cache["llr_valid"]
        ctxs[pkey] = ctx

        ckpt_file = PER_PROT_DIR / f"{pkey}.json"
        if ckpt_file.exists():
            prot_runs = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"[{p_idx:2d}/15] {pkey:7s} ({pinfo['name']:22s}) -> Loaded cached {len(prot_runs)} supp runs")
            new_runs.extend(prot_runs)
            continue

        t_p = time.time()
        protected = get_protected_resnums(ctx, pinfo["core_sites"], shell_A=6.0)
        catalog = build_single_catalog(ctx, protected)
        mode = "solubility_preserving"
        prot_runs = []
        mode_r = defaultdict(list)

        for seed in SEEDS:
            runners = [
                ("S1_SolubleMPNN_TopK", lambda r: run_s1_solublempnn_topk(ctx, sol_llr, oracle, catalog, K_EDITS, BUDGET, mode, r)),
                ("S2_SolubleMPNN_AR_B24", lambda r: run_s2_solublempnn_ar(ctx, sol_eng, pkey, protected, oracle, K_EDITS, BUDGET, mode, r)),
                ("S3_VeriThermo_SolublePrior", lambda r: run_s3_verithermo_soluble_prior(ctx, sol_llr, eng, oracle, protected, K_EDITS, BUDGET, mode, r)),
            ]
            for mname, fn in runners:
                soff = zlib.crc32(f"{pkey}|{mode}|{mname}".encode("utf-8")) % 100000
                rng = random.Random(seed * 100003 + soff)
                hist = fn(rng)
                best = max(hist, key=lambda x: x["metrics"]["reward"])
                b8 = max(hist[:8], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                b16 = max(hist[:16], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"]
                b24 = best["metrics"]["reward"]
                muts = best["muts"]

                tmpnn_d_stab = compute_tmpnn_d_epi(ctx, eng, pdb_id, chain, muts)
                sol_wt_llr, sol_joint_llr = sol_eng.score_mutant_wt_and_joint_llr(pkey, ctx, muts)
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
                    "tmpnn_d_epi_stab": round(tmpnn_d_stab, 4),
                    "soluble_mpnn_wt_llr": round(sol_wt_llr, 4),
                    "soluble_mpnn_joint_llr": round(sol_joint_llr, 4),
                })

        ckpt_file.write_text(json.dumps(prot_runs, indent=2), encoding="utf-8")
        print(
            f"[{p_idx:2d}/15] {pkey:7s} ({pinfo['name']:22s}) | "
            + " | ".join(f"{m.split('_')[0]}:{np.mean(mode_r[m]):+5.1f}" for m in NEW_METHODS)
            + f" ({time.time() - t_p:.1f}s)"
        )
        new_runs.extend(prot_runs)

    # Module 1: Out-of-Loop SolubleMPNN Audit on ALL 630 frozen Phase 4.4 designs!
    print(f"\n=== [Module 1] Out-of-Loop SolubleMPNN Audit on ALL {len(frozen_runs)} Frozen Phase 4.4 Designs ===")
    t_aud = time.time()
    audited_frozen = []
    for r in frozen_runs:
        pkey = r["pdb"]
        ctx = ctxs[pkey]
        sol_wt, sol_joint = sol_eng.score_mutant_wt_and_joint_llr(pkey, ctx, r["best_muts"])
        rec = {
            "pdb": pkey,
            "mode": r["mode"],
            "seed": r["seed"],
            "method": r["method"],
            "best_muts": r["best_muts"],
            "soluble_mpnn_wt_llr": round(sol_wt, 4),
            "soluble_mpnn_joint_llr": round(sol_joint, 4),
        }
        audited_frozen.append(rec)
    print(f"Audited {len(audited_frozen)} frozen designs with SolubleMPNN in {time.time() - t_aud:.1f}s")

    # Free MPNN / ThermoMPNN before loading ESM-2-150M on 8 GB VRAM
    del sol_eng, eng
    gc.collect()
    torch.cuda.empty_cache()

    # Independent ESM-2-150M Blind Audit on all 135 newly generated Mode-B designs
    print(f"\n=== [Blind Audit] Independent ESM-2-150M Scoring on {len(new_runs)} SolubleMPNN Designs ===")
    esm = ESM2Scorer("facebook/esm2_t30_150M_UR50D")
    t_esm = time.time()
    for r in new_runs:
        ctx = ctxs[r["pdb"]]
        mut_tuples = [(ctx.resnum_to_idx[int(m[1:-1])], m[0], m[-1]) for m in r["best_muts"]]
        esm_j = esm.score_mutant_joint(ctx.seq, mut_tuples)
        evo_stab = r["best_metrics"]["evoef2_stab"]
        mpnn_llr = r["best_metrics"]["mpnn_llr"]
        tmpnn_d = r["tmpnn_d_epi_stab"]
        cons_std = (evo_stab > 0.0) and (tmpnn_d > 0.0) and (esm_j >= -0.5) and (mpnn_llr > 0.0)
        cons_sol = (evo_stab > 0.0) and (tmpnn_d > 0.0) and (esm_j >= -0.5) and (r["soluble_mpnn_wt_llr"] > 0.0)
        r["esm2_joint_llr"] = round(float(esm_j), 4)
        r["consensus_pass"] = bool(cons_std)
        r["consensus_pass_soluble_gate"] = bool(cons_sol)
    print(f"Scored {len(new_runs)} designs with ESM-2-150M in {time.time() - t_esm:.1f}s")

    # Build combined summaries & paired N=15 statistics
    prots = sorted(ctxs.keys())
    frozen_methods = [
        "M0_Random", "M1_TopK_Stacking", "M4_BO_UCB",
        "M2_Greedy_Local", "M3_Evo_GA", "A1_TEH2_NoRepair", "M5_TEH2_Full",
    ]

    # 1) Module 1 Summary: Out-of-Loop SolubleMPNN LLR across all 7 frozen methods (Mode A & Mode B)
    audit_summary = {}
    audit_stats = {}
    for mode in ["max_stability", "solubility_preserving"]:
        audit_summary[mode] = {}
        audit_stats[mode] = {}
        print(f"\n================ MODULE 1: OUT-OF-LOOP SOLUBLEMPNN AUDIT ({mode}) ================")
        for m in frozen_methods:
            p_wt, p_jt = [], []
            for p in prots:
                sub = [x for x in audited_frozen if x["mode"] == mode and x["method"] == m and x["pdb"] == p]
                p_wt.append(float(np.mean([x["soluble_mpnn_wt_llr"] for x in sub])))
                p_jt.append(float(np.mean([x["soluble_mpnn_joint_llr"] for x in sub])))
            audit_summary[mode][m] = {
                "SolMPNN_WT_LLR_mean": round(float(np.mean(p_wt)), 4),
                "SolMPNN_WT_LLR_sd": round(float(np.std(p_wt, ddof=1)), 4),
                "SolMPNN_Joint_LLR_mean": round(float(np.mean(p_jt)), 4),
                "SolMPNN_Joint_LLR_sd": round(float(np.std(p_jt, ddof=1)), 4),
                "per_protein_joint": {p: round(v, 4) for p, v in zip(prots, p_jt)},
                "per_protein_wt": {p: round(v, 4) for p, v in zip(prots, p_wt)},
            }
            print(
                f"  {m:18s} | SolMPNN_WT={audit_summary[mode][m]['SolMPNN_WT_LLR_mean']:+6.3f} (±{audit_summary[mode][m]['SolMPNN_WT_LLR_sd']:4.2f}) "
                f"| SolMPNN_Joint={audit_summary[mode][m]['SolMPNN_Joint_LLR_mean']:+6.3f} (±{audit_summary[mode][m]['SolMPNN_Joint_LLR_sd']:4.2f})"
            )

        # Paired stats vs M5_TEH2_Full on SolMPNN_Joint_LLR
        ref_vec = np.array([audit_summary[mode]["M5_TEH2_Full"]["per_protein_joint"][p] for p in prots])
        for b in [x for x in frozen_methods if x != "M5_TEH2_Full"]:
            b_vec = np.array([audit_summary[mode][b]["per_protein_joint"][p] for p in prots])
            diffs = ref_vec - b_vec
            pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
            rb = rank_biserial(diffs)
            audit_stats[mode][b] = {
                "mean_diff": round(float(diffs.mean()), 4),
                "wins_of_15": int((diffs > 0).sum()),
                "rank_biserial": round(rb, 3),
                "wilcoxon_p": round(pv, 6),
            }

    # 2) Modules 2 & 3 Summary: New SolubleMPNN methods vs Frozen M5_TEH2_Full (Mode B)
    mode_b_summary = {}
    print("\n================ MODULES 2 & 3: SOLUBLEMPNN BASELINES & MODULARITY (Mode B, N=15) ================")
    for m in NEW_METHODS:
        p_r8, p_r16, p_r24, p_evo, p_tmpd, p_esm, p_llr, p_hy, p_cl, p_cons, p_cons_sol, p_swt, p_sjt, p_dist = (
            [], [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        for p in prots:
            sub = [r for r in new_runs if r["method"] == m and r["pdb"] == p]
            p_r8.append(np.mean([x["best_at_8"] for x in sub]))
            p_r16.append(np.mean([x["best_at_16"] for x in sub]))
            p_r24.append(np.mean([x["best_at_24"] for x in sub]))
            p_evo.append(np.mean([x["best_metrics"]["evoef2_stab"] for x in sub]))
            p_tmpd.append(np.mean([x["tmpnn_d_epi_stab"] for x in sub]))
            p_esm.append(np.mean([x["esm2_joint_llr"] for x in sub]))
            p_llr.append(np.mean([x["best_metrics"]["mpnn_llr"] for x in sub]))
            p_hy.append(np.mean([x["best_metrics"]["hydro_surf"] for x in sub]))
            p_cl.append(np.mean([x["best_metrics"]["vdw_clash"] for x in sub]))
            p_dist.append(np.mean([x["best_metrics"]["min_ca_dist"] >= 8.0 for x in sub]))
            p_cons.append(np.mean([x["consensus_pass"] for x in sub]))
            p_cons_sol.append(np.mean([x["consensus_pass_soluble_gate"] for x in sub]))
            p_swt.append(np.mean([x["soluble_mpnn_wt_llr"] for x in sub]))
            p_sjt.append(np.mean([x["soluble_mpnn_joint_llr"] for x in sub]))

        s = {
            "R8_mean": round(float(np.mean(p_r8)), 3),
            "R16_mean": round(float(np.mean(p_r16)), 3),
            "R24_mean": round(float(np.mean(p_r24)), 3),
            "R24_sd_across_prots": round(float(np.std(p_r24, ddof=1)), 3),
            "EvoStab_mean": round(float(np.mean(p_evo)), 3),
            "TMPNN_D_Epi_mean": round(float(np.mean(p_tmpd)), 3),
            "ESM2_Joint_LLR_mean": round(float(np.mean(p_esm)), 4),
            "MPNN_LLR_mean": round(float(np.mean(p_llr)), 3),
            "SolMPNN_WT_LLR_mean": round(float(np.mean(p_swt)), 4),
            "SolMPNN_Joint_LLR_mean": round(float(np.mean(p_sjt)), 4),
            "HydroSurf_mean": round(float(np.mean(p_hy)), 3),
            "Clash_mean": round(float(np.mean(p_cl)), 3),
            "Decouple8A_rate": round(float(np.mean(p_dist)), 4),
            "Consensus_Rate": round(float(np.mean(p_cons)), 4),
            "Consensus_SolubleGate_Rate": round(float(np.mean(p_cons_sol)), 4),
            "per_protein_R24": {p: round(float(v), 3) for p, v in zip(prots, p_r24)},
            "per_protein_R8": {p: round(float(v), 3) for p, v in zip(prots, p_r8)},
            "per_protein_Cons": {p: round(float(v), 4) for p, v in zip(prots, p_cons)},
            "per_protein_SolJoint": {p: round(float(v), 4) for p, v in zip(prots, p_sjt)},
        }
        mode_b_summary[m] = s
        print(
            f"  {m:26s} | R@8={s['R8_mean']:+6.2f} | R@16={s['R16_mean']:+6.2f} | R@24={s['R24_mean']:+6.2f} (±{s['R24_sd_across_prots']:4.2f}) "
            f"| Evo={s['EvoStab_mean']:+5.2f} | Clash={s['Clash_mean']:+5.2f} | TMPNN-D={s['TMPNN_D_Epi_mean']:+5.2f} "
            f"| ESM2={s['ESM2_Joint_LLR_mean']:+6.3f} | SolJt={s['SolMPNN_Joint_LLR_mean']:+5.2f} | Hydro={s['HydroSurf_mean']:4.2f} "
            f"| Cons={s['Consensus_Rate']*100:5.1f}% (SolG:{s['Consensus_SolubleGate_Rate']*100:5.1f}%)"
        )

    # Also print frozen M5_TEH2_Full Mode B reference line
    ref_m5 = phase44["summary_N15"]["solubility_preserving"]["M5_TEH2_Full"]
    ref_m5_sol = audit_summary["solubility_preserving"]["M5_TEH2_Full"]
    print(
        f"  {'M5_TEH2_Full (Ref, Van)':26s} | R@8={ref_m5['R8_mean']:+6.2f} | R@16={ref_m5['R16_mean']:+6.2f} | R@24={ref_m5['R24_mean']:+6.2f} (±{ref_m5['R24_sd_across_prots']:4.2f}) "
        f"| Evo={ref_m5['EvoStab_mean']:+5.2f} | Clash={ref_m5['Clash_mean']:+5.2f} | TMPNN-D={ref_m5['TMPNN_D_Epi_mean']:+5.2f} "
        f"| ESM2={ref_m5['ESM2_Joint_LLR_mean']:+6.3f} | SolJt={ref_m5_sol['SolMPNN_Joint_LLR_mean']:+5.2f} | Hydro={ref_m5['HydroSurf_mean']:4.2f} "
        f"| Cons={ref_m5['Consensus_Rate']*100:5.1f}%"
    )

    # Paired N=15 Protein-Level Wilcoxon comparisons: M5_TEH2_Full vs S1, S2, S3
    paired_vs_m5 = {}
    print("\n================ PAIRED PROTEIN-LEVEL TESTS (N=15, Mode B): VeriThermo (Ref) vs SolubleMPNN ================")
    for metric_key, label in [("per_protein_R8", "R@8"), ("per_protein_R24", "R@24"), ("per_protein_Cons", "Consensus")]:
        ref_vec = np.array([ref_m5[metric_key][p] for p in prots])
        paired_vs_m5[label] = {}
        raw_ps, entries = [], []
        for m in NEW_METHODS:
            b_vec = np.array([mode_b_summary[m][metric_key][p] for p in prots])
            diffs = ref_vec - b_vec
            pv = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
            rb = rank_biserial(diffs)
            raw_ps.append(pv)
            entries.append((m, float(diffs.mean()), int((diffs > 0).sum()), int((diffs == 0).sum()), rb, pv))
        adj_ps = holm_adjust(raw_ps)
        for (m, md, wins, ties, rb, pv), ap in zip(entries, adj_ps):
            paired_vs_m5[label][m] = {
                "mean_diff": round(md, 4),
                "wins_of_15": wins,
                "ties": ties,
                "rank_biserial": round(rb, 3),
                "wilcoxon_p": round(pv, 6),
                "holm_p_3way": round(ap, 6),
            }
            print(
                f"  [{label:9s}] VeriThermo - {m:26s}: diff={md:+7.3f} | wins={wins:2d}/15 (ties={ties}) "
                f"| r_rb={rb:+.2f} | p={pv:.5f} | p_holm3={ap:.5f}"
            )

    # Check 1PIN_A Top-1 designs of S1, S2, S3 (to inspect whether SolubleMPNN mutates hinge glycines G39/G45!)
    pin1_designs = {}
    for m in NEW_METHODS:
        sub = [r for r in new_runs if r["pdb"] == "1PIN_A" and r["method"] == m]
        best_pin = max(sub, key=lambda x: x["best_at_24"])
        pin1_designs[m] = {
            "seed": best_pin["seed"],
            "muts": best_pin["best_muts"],
            "R24": round(best_pin["best_at_24"], 3),
            "esm2_joint_llr": best_pin["esm2_joint_llr"],
            "tmpnn_d": best_pin["tmpnn_d_epi_stab"],
            "hydro": round(best_pin["best_metrics"]["hydro_surf"], 3),
            "consensus": best_pin["consensus_pass"],
        }
    print("\n================ 1PIN_A (Pin1 Hinge Check, Mode B Top-1) ================")
    for m, d in pin1_designs.items():
        print(f"  {m:26s}: muts={d['muts']} | R@24={d['R24']:+5.2f} | TMPNN-D={d['tmpnn_d']:+5.2f} | ESM2={d['esm2_joint_llr']:+5.2f} | Cons={d['consensus']}")

    final_payload = {
        "n_unseen_proteins": len(prots),
        "proteins": prots,
        "solublempnn_weights": str(SOLUBLE_WEIGHTS),
        "total_wall_sec": round(time.time() - t_all, 1),
        "module1_out_of_loop_audit": {
            "summary": audit_summary,
            "stats_vs_M5_joint": audit_stats,
        },
        "modules2_3_mode_b_summary": mode_b_summary,
        "frozen_M5_reference_mode_b": {
            **{k: v for k, v in ref_m5.items() if not k.startswith("per_protein_")},
            "SolMPNN_WT_LLR_mean": ref_m5_sol["SolMPNN_WT_LLR_mean"],
            "SolMPNN_Joint_LLR_mean": ref_m5_sol["SolMPNN_Joint_LLR_mean"],
        },
        "paired_stats_vs_M5_N15": paired_vs_m5,
        "pin1_top1_inspection": pin1_designs,
        "new_runs": new_runs,
        "audited_frozen_630": audited_frozen,
    }
    out_json = OUT_DIR / "phase4_5_solublempnn_results.json"
    out_json.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 4.5 SolubleMPNN supplementary results to {out_json} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
