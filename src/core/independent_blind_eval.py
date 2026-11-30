import os
"""Point 1 Audit: Independent Third-Party Blind Evaluation of all 210 designs from teh2_mvp_results.json.

Evaluates every submitted 4-point mutant with TWO independent judges NOT used as the EvoEF2 search reward:
  1. ESM-2 (facebook/esm2_t30_150M_UR50D): pure sequence-only evolutionary language model (masked marginal delta-LLR).
     ZERO 3D structure training, ZERO EvoEF2 physics, ZERO ThermoMPNN/ProteinMPNN overlap!
  2. ThermoMPNN-D full epistatic ddG (single sum + proximal <10A pairwise epistasis terms).
Also computes Multi-Paradigm Consensus Rate (simultaneously stabilizing under Physics + Neural-Epistatic + Evolutionary).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
from neural_priors import BiophysicalPriorEngine, mutation_additive_tmpnn_ddg

PDB_DIR = ROOT / "数据" / "v4_multi" / "pdbs"
MVP_JSON = ROOT / "results" / "ptmul_calibration" / "teh2_mvp_results.json"
OUT_JSON = ROOT / "results" / "ptmul_calibration" / "independent_blind_eval.json"


class ESM2Scorer:
    """Zero-shot evolutionary plausibility scorer using ESM-2 (150M, ~600MB, runs in seconds on RTX 4060)."""

    def __init__(self, model_name: str = "facebook/esm2_t30_150M_UR50D"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        print(f"Loading independent sequence judge {model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32)
        self.model.to(self.device).eval()
        print(f"Loaded {model_name} in {time.time() - t0:.1f}s")
        self._wt_cache: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def get_wt_masked_marginals(self, key: str, seq: str) -> Tuple[np.ndarray, Dict[str, int]]:
        """Compute [L, V] log_softmax with each position i masked individually (true ESM-2 masked marginal)."""
        if key in self._wt_cache:
            return self._wt_cache[key]
        enc = self.tokenizer(seq, return_tensors="pt")
        ids = enc["input_ids"][0]  # [L+2] with BOS/EOS
        L = len(seq)
        mask_id = self.tokenizer.mask_token_id
        # Batch mask all L positions in chunks of 32
        aa_list = list("ACDEFGHIKLMNPQRSTVWY")
        aa_tok_ids = [self.tokenizer.convert_tokens_to_ids(a) for a in aa_list]
        aa_map = {a: i for i, a in enumerate(aa_list)}
        out_lp = np.zeros((L, 20), dtype=np.float32)

        batch_size = 32
        for start in range(0, L, batch_size):
            end = min(L, start + batch_size)
            B = end - start
            inp = ids.unsqueeze(0).repeat(B, 1)
            for b_i, pos in enumerate(range(start, end)):
                inp[b_i, pos + 1] = mask_id  # +1 for BOS
            logits = self.model(inp.to(self.device)).logits  # [B, L+2, V]
            for b_i, pos in enumerate(range(start, end)):
                lp = torch.log_softmax(logits[b_i, pos + 1].float(), dim=-1)
                out_lp[pos] = lp[aa_tok_ids].cpu().numpy()

        # Convert to LLR relative to WT
        wt_idx = np.array([aa_map[a] for a in seq])
        llr = out_lp - out_lp[np.arange(L), wt_idx][:, None]
        self._wt_cache[key] = (llr, aa_map)
        return llr, aa_map

    @torch.no_grad()
    def score_mutant_joint(self, seq: str, mut_positions_0based: List[Tuple[int, str, str]]) -> float:
        """Jointly mask ALL K mutated positions simultaneously in the mutant sequence context to capture multi-site epistatic sequence plausibility!"""
        mut_seq = list(seq)
        for idx0, wt, mt in mut_positions_0based:
            mut_seq[idx0] = mt
        mut_str = "".join(mut_seq)
        enc_m = self.tokenizer(mut_str, return_tensors="pt")["input_ids"].to(self.device)
        enc_w = self.tokenizer(seq, return_tensors="pt")["input_ids"].to(self.device)
        mask_id = self.tokenizer.mask_token_id

        # Score each mutated position in the context of the OTHER K-1 mutations (mutant-background conditional LLR)
        total = 0.0
        for idx0, wt, mt in mut_positions_0based:
            inp_m = enc_m.clone()
            inp_m[0, idx0 + 1] = mask_id
            lp_m = torch.log_softmax(self.model(inp_m).logits[0, idx0 + 1].float(), dim=-1)

            inp_w = enc_w.clone()
            inp_w[0, idx0 + 1] = mask_id
            lp_w = torch.log_softmax(self.model(inp_w).logits[0, idx0 + 1].float(), dim=-1)

            mt_tok = self.tokenizer.convert_tokens_to_ids(mt)
            wt_tok = self.tokenizer.convert_tokens_to_ids(wt)
            total += float(lp_m[mt_tok].item() - lp_w[wt_tok].item())
        return total / max(1, len(mut_positions_0based))


def main():
    mvp = json.loads(MVP_JSON.read_text(encoding="utf-8"))
    runs = mvp["runs"]

    eng = BiophysicalPriorEngine()
    esm = ESM2Scorer("facebook/esm2_t30_150M_UR50D")

    ctxs = {}
    for pdb_key in sorted({r["pdb"] for r in runs}):
        pdb_id, chain = pdb_key[:-1], pdb_key[-1]
        ctxs[pdb_key] = eng.build_context(pdb_id, PDB_DIR / f"{pdb_id}.pdb", chain)
        esm.get_wt_masked_marginals(pdb_key, ctxs[pdb_key].seq)

    enriched = []
    t0 = time.time()
    for r in runs:
        pdb_key = r["pdb"]
        ctx = ctxs[pdb_key]
        muts = r["best_muts"]
        pdb_id, chain = pdb_key[:-1], pdb_key[-1]

        # 1) Independent ESM-2 masked-marginal LLR (mean per mutation) & mutant-context conditional LLR
        wt_llr, aa_map = esm.get_wt_masked_marginals(pdb_key, ctx.seq)
        mut_tuples = [(ctx.resnum_to_idx[int(m[1:-1])], m[0], m[-1]) for m in muts]
        esm_wt_mean = float(np.mean([wt_llr[idx0, aa_map[mt]] for idx0, _, mt in mut_tuples]))
        esm_joint_mean = esm.score_mutant_joint(ctx.seq, mut_tuples)

        # 2) Independent ThermoMPNN-D epistatic multi-point stability (positive = stabilizing)
        add_ddg = mutation_additive_tmpnn_ddg(ctx, muts)
        close_pairs = []
        for a in range(len(muts)):
            for b in range(a + 1, len(muts)):
                ia, ib = ctx.resnum_to_idx[int(muts[a][1:-1])], ctx.resnum_to_idx[int(muts[b][1:-1])]
                if float(ctx.dmat[ia, ib]) < 10.0:
                    close_pairs.append((muts[a], muts[b]))
        epi_corr = 0.0
        if close_pairs:
            dpreds = eng.predict_doubles(pdb_id, chain, close_pairs)
            for (m1, m2), pij in zip(close_pairs, dpreds):
                s1 = mutation_additive_tmpnn_ddg(ctx, [m1])
                s2 = mutation_additive_tmpnn_ddg(ctx, [m2])
                epi_corr += float(pij) - (s1 + s2)
        tmpnn_d_stab = -(add_ddg + epi_corr)  # positive = stabilizing!

        # 3) Consensus check: EvoEF2 > 0 AND ThermoMPNN-D > 0 AND ESM-2 joint >= -0.5 AND ProteinMPNN LLR > 0
        evo_stab = r["best_metrics"]["evoef2_stab"]
        mpnn_llr = r["best_metrics"]["mpnn_llr"]
        hydro = r["best_metrics"]["hydro_surf"]
        consensus_pass = (evo_stab > 0.0) and (tmpnn_d_stab > 0.0) and (esm_joint_mean >= -0.5) and (mpnn_llr > 0.0)

        rec = dict(r)
        rec["independent"] = {
            "esm2_wt_llr": round(esm_wt_mean, 4),
            "esm2_joint_llr": round(esm_joint_mean, 4),
            "tmpnn_d_epi_stab": round(tmpnn_d_stab, 4),
            "consensus_pass": bool(consensus_pass),
        }
        enriched.append(rec)

    print(f"\nScored all {len(enriched)} multi-point designs with ESM-2-150M + ThermoMPNN-D in {time.time() - t0:.1f}s")

    methods_order = [
        "M0_Random", "M1_TopK_Stacking", "M4_BO_UCB",
        "M2_Greedy_Local", "M3_Evo_GA", "A1_TEH2_NoRepair", "M5_TEH2_Full",
    ]
    summary = {}
    for mode in ["max_stability", "solubility_preserving"]:
        print(f"\n================ INDEPENDENT BLIND AUDIT — Mode: {mode} ================")
        summary[mode] = {}
        for m in methods_order:
            sub = [x for x in enriched if x["mode"] == mode and x["method"] == m]
            s = {
                "evoef2_stab_search": round(float(np.mean([x["best_metrics"]["evoef2_stab"] for x in sub])), 3),
                "tmpnn_d_epi_stab_indep": round(float(np.mean([x["independent"]["tmpnn_d_epi_stab"] for x in sub])), 3),
                "esm2_joint_llr_indep": round(float(np.mean([x["independent"]["esm2_joint_llr"] for x in sub])), 3),
                "mpnn_llr": round(float(np.mean([x["best_metrics"]["mpnn_llr"] for x in sub])), 3),
                "hydro_surf": round(float(np.mean([x["best_metrics"]["hydro_surf"] for x in sub])), 3),
                "consensus_rate": round(float(np.mean([x["independent"]["consensus_pass"] for x in sub])), 4),
            }
            summary[mode][m] = s
            print(
                f"  {m:18s} | EvoStab={s['evoef2_stab_search']:+6.2f} "
                f"| TMPNN-D_Epi={s['tmpnn_d_epi_stab_indep']:+5.2f} "
                f"| ESM2_LLR={s['esm2_joint_llr_indep']:+6.3f} "
                f"| MPNN_LLR={s['mpnn_llr']:+5.2f} "
                f"| Hydro={s['hydro_surf']:4.2f} "
                f"| Consensus={s['consensus_rate']*100:5.1f}%"
            )

    OUT_JSON.write_text(json.dumps({"summary": summary, "runs": enriched}, indent=2), encoding="utf-8")
    print(f"\nSaved independent blind audit to {OUT_JSON}")


if __name__ == "__main__":
    main()
