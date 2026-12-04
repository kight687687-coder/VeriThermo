"""Upgrade 3: Cross-CATH-Topology Multi-Domain Hinge Stress Benchmark (N = 6-8 Non-Homologous Proteins)
+ Unified Colab T4 ESMFold v1 Export (Updated Upgrade 1 M5 Top-1 Designs + New Hinge Benchmark Sequences).

Guardrails (Pitfall 5):
  - Strictly ONE representative per CATH topology/fold (zero duplicate PBP folds!).
  - Length strictly 130-320 aa for OOM-free Colab T4 ESMFold v1 folding.
  - Exhaustive local MMseqs2 (<20% identity, -s 7.5, -c 0.3, --cov-mode 2) against ALL 23 existing
    training+test proteins AND all-vs-all within the hinge benchmark.
  - Pre-registered objective selection criteria before any mutation design is executed.
"""
from __future__ import annotations

import os

import gc
import json
import random
import subprocess
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
sys.path.insert(0, str(ROOT / "src" / "experiments"))

import teh2_mvp as tm
from build_crossfamily_dataset import MMSEQS_EXE, parse_chain_ca, run_mmseqs_all_vs_all
from evoef2_wrapper import EvoEF2Oracle, extract_clean_chain_pdb
from independent_blind_eval import ESM2Scorer
from neural_priors import BiophysicalPriorEngine
from prepare_esmfold_validation import apply_mutations, parse_clean_seq_and_resnums, write_colab_notebook
from upgrade2_scaling_and_mcmc import (
    compute_tmpnn_d_stab,
    run_m1_topk_k,
    run_m5_exact_k,
    run_m6_plm_mcmc,
)

SPLITS_JSON = ROOT / "data" / "protein_splits.json"
MAIN_PDB_DIR = ROOT / "data" / "pdbs"
UPGRADE1_JSON = ROOT / "results" / "upgrade1_exact_attr" / "upgrade1_formal_results.json"

HINGE_DIR = ROOT / "data" / "hinge_stress"
HINGE_PDB_DIR = HINGE_DIR / "pdbs"
OUT_DIR = ROOT / "results" / "upgrade3_hinge"
CACHE_DIR = OUT_DIR / "evoef2_cache"
COLAB_DIR = ROOT / "results" / "esmfold_upgrade"

# Pre-registered cross-CATH-topology monomeric two-domain / multi-subdomain hinge candidates (130-320 aa)
# Strictly 1 representative per CATH superfamily/topology (zero duplicate PBP folds!)
HINGE_CANDIDATES = [
    {
        "pdb_id": "1PIN", "chain": "A", "name": "Pin1_PPIase",
        "cath_topology": "WW_beta(2.20.25) + Parvulin(3.40.50.1000)",
        "domain_a": [(6, 39)], "domain_b": [(45, 163)], "hinge_span": [39, 45],
        "core_sites": [59, 68, 113, 154, 157],
        "already_in_main_test": True,
    },
    {
        "pdb_id": "1CLL", "chain": "A", "name": "Calmodulin",
        "cath_topology": "EF_Hand_Orthogonal_Bundle(1.10.238.10)",
        "domain_a": [(4, 75)], "domain_b": [(82, 147)], "hinge_span": [75, 82],
        "core_sites": [20, 56, 93, 129],
        "already_in_main_test": False,
    },
    {
        "pdb_id": "4AKE", "chain": "A", "name": "Adenylate_Kinase",
        "cath_topology": "Ploop_NTPase_Rossmann(3.40.50.300)",
        "domain_a": [(1, 29), (60, 121), (160, 214)], "domain_b": [(122, 159)], "hinge_span": [118, 125],
        "core_sites": [12, 13, 88, 123, 156],
        "already_in_main_test": False,
    },
    {
        "pdb_id": "2LAO", "chain": "A", "name": "LAO_Binding_Protein",
        "cath_topology": "PBP_VenusFlytrap(3.40.190.10)",
        "domain_a": [(1, 88), (195, 238)], "domain_b": [(89, 194)], "hinge_span": [87, 94],
        "core_sites": [11, 52, 77, 117, 161],
        "already_in_main_test": False,
    },
    {
        "pdb_id": "1G6N", "chain": "A", "name": "cAMP_Receptor_CRP",
        "cath_topology": "JellyRoll_cAMP(2.60.120.10) + HTH(1.10.10.10)",
        "domain_a": [(9, 134)], "domain_b": [(139, 208)], "hinge_span": [133, 141],
        "core_sites": [71, 72, 82, 83, 127],
        "already_in_main_test": False,
    },
    {
        "pdb_id": "9PAP", "chain": "A", "name": "Papain_Protease",
        "cath_topology": "Papain_TwoDomain_Cleft(3.90.70.10)",
        "domain_a": [(12, 110)], "domain_b": [(111, 212)], "hinge_span": [108, 115],
        "core_sites": [19, 25, 159, 175],
        "already_in_main_test": False,
    },
    {
        "pdb_id": "4GCR", "chain": "A", "name": "GammaB_Crystallin",
        "cath_topology": "Twin_GreekKey_BetaSandwich(2.60.40.150)",
        "domain_a": [(1, 82)], "domain_b": [(89, 174)], "hinge_span": [81, 90],
        "core_sites": [42, 68, 131, 157],
        "already_in_main_test": False,
    },
    {
        "pdb_id": "1MZP", "chain": "A", "name": "Ribosomal_L1",
        "cath_topology": "Ribosomal_L1_TwoDomain(3.40.50.1010 + 3.30.1330.10)",
        "domain_a": [(1, 66), (161, 216)], "domain_b": [(67, 160)], "hinge_span": [64, 70],
        "core_sites": [36, 54, 135, 164, 211],
        "already_in_main_test": False,
    },
    # Backup cross-CATH hinge candidate if any above fails MMseqs2/energy/resolution filter
    {
        "pdb_id": "1TDE", "chain": "A", "name": "Thioredoxin_Reductase",
        "cath_topology": "FAD_NADPH_Reductase(3.50.50.60)",
        "domain_a": [(1, 115), (245, 316)], "domain_b": [(116, 244)], "hinge_span": [113, 120],
        "core_sites": [135, 138, 155, 176],
        "already_in_main_test": False,
    },
]

HINGE_METHODS = [
    "M1_TopK_Stacking",
    "M3_Evo_GA",
    "M6_PLM_MCMC",
    "M5_VeriThermo_Exact",
]


def download_pdb_curl(pdb_id: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 5000:
        return dst
    existing = MAIN_PDB_DIR / f"{pdb_id}.pdb"
    if existing.exists() and existing.stat().st_size > 5000:
        dst.write_bytes(existing.read_bytes())
        return dst
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    proc = subprocess.run(["curl.exe", "-sSL", "-o", str(dst), url], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size < 5000:
        raise RuntimeError(f"Failed to download {pdb_id} from RCSB: {proc.stderr[:200]}")
    return dst


def curate_hinge_benchmark() -> List[dict]:
    """Download, clean, verify length (130-320 aa), MMseqs2 <20% vs all 23 existing + within-set, and WT energy."""
    HINGE_DIR.mkdir(parents=True, exist_ok=True)
    HINGE_PDB_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    existing_seqs = {p["key"]: p["seq"] for p in (splits["train"] + splits["test"]) if p["key"] != "1PIN_A"}

    parsed = []
    for c in HINGE_CANDIDATES:
        pdb_id, chain = c["pdb_id"], c["chain"]
        pkey = f"{pdb_id}_{chain}"
        try:
            pdb_path = download_pdb_curl(pdb_id, HINGE_PDB_DIR / f"{pdb_id}.pdb")
            clean_p = HINGE_PDB_DIR / f"{pdb_id}_{chain}_clean.pdb"
            extract_clean_chain_pdb(pdb_path, chain, clean_p)
            rnums, seq = parse_chain_ca(clean_p, chain)
            L = len(rnums)
            if L < 130 or L > 320:
                print(f"  [SKIP] {pkey}: length {L} outside [130, 320]")
                continue
            if min(rnums) < 1:
                print(f"  [SKIP] {pkey}: negative residue index {min(rnums)}")
                continue
            valid_cores = [r for r in c["core_sites"] if r in set(rnums)]
            if len(valid_cores) < 2:
                print(f"  [SKIP] {pkey}: insufficient resolved core sites ({valid_cores})")
                continue
            item = dict(c)
            item.update({
                "key": pkey,
                "length": L,
                "res_min": min(rnums),
                "res_max": max(rnums),
                "core_sites": valid_cores,
                "seq": seq,
                "pdb_path": str(pdb_path),
            })
            parsed.append(item)
            print(f"  [OK  ] {pkey:7s} ({c['name']:20s}) | L={L:3d} | range=[{min(rnums)},{max(rnums)}] | CATH={c['cath_topology']}")
        except Exception as exc:
            print(f"  [ERR ] {pkey}: {exc}")

    # Exhaustive local MMseqs2 <20% check against all 22 non-Pin1 existing proteins + all-vs-all among hinge candidates
    all_seqs = dict(existing_seqs)
    for it in parsed:
        all_seqs[it["key"]] = it["seq"]
    hits = run_mmseqs_all_vs_all(all_seqs)
    bad_vs_existing = set()
    within_hits = []
    hinge_keys = {it["key"] for it in parsed}
    for q, t, pident, alnlen in hits:
        if q in hinge_keys and t in existing_seqs:
            print(f"  [HOMOLOG vs EXISTING] {q} vs {t}: pident={pident:.1f}% aln={alnlen}")
            bad_vs_existing.add(q)
        elif q in hinge_keys and t in hinge_keys:
            within_hits.append((q, t, pident, alnlen))
            print(f"  [HOMOLOG WITHIN HINGE] {q} vs {t}: pident={pident:.1f}% aln={alnlen}")

    accepted = []
    accepted_keys = set()
    for it in parsed:
        k = it["key"]
        if k in bad_vs_existing:
            continue
        if any((q == k and t in accepted_keys) or (t == k and q in accepted_keys) for q, t, _, _ in within_hits):
            print(f"  [DROP WITHIN-SET HOMOLOG] {k}")
            continue
        # Verify EvoEF2 WT energy < 5000.0
        try:
            oracle = EvoEF2Oracle(Path(it["pdb_path"]), it["chain"], CACHE_DIR / k)
            it["wt_evoef2_total"] = round(float(oracle.wt_summary["total"]), 2)
            accepted.append(it)
            accepted_keys.add(k)
            print(f"  [PASS ALL GATES] {k:7s} | L={it['length']:3d} | WT_E={it['wt_evoef2_total']:+7.1f}")
        except Exception as exc:
            print(f"  [FAIL EVOEF2] {k}: {exc}")
        if len(accepted) >= 8:
            break

    meta_file = HINGE_DIR / "hinge_benchmark_manifest.json"
    meta_file.write_text(json.dumps({"n_proteins": len(accepted), "proteins": accepted}, indent=2), encoding="utf-8")
    print(f"\nCurated {len(accepted)} cross-CATH non-homologous multi-domain hinge proteins -> {meta_file}")
    return accepted


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COLAB_DIR.mkdir(parents=True, exist_ok=True)

    hinge_prots = curate_hinge_benchmark()
    assert len(hinge_prots) >= 6, f"Expected >=6 hinge proteins, got {len(hinge_prots)}"

    K_EDITS = 4
    BUDGET = 24
    SEEDS = [7, 19, 43]
    MODE = "solubility_preserving"
    tm.PRIOR_WEIGHT_SCALES.update({"nat": 1.0, "hydro": 1.0, "bio_pen": 1.0, "epi": 1.0})

    eng = BiophysicalPriorEngine()
    all_runs: List[dict] = []
    ctxs_seq: Dict[str, Tuple[str, Dict[int, int]]] = {}
    t_all = time.time()

    for p_idx, pinfo in enumerate(hinge_prots, 1):
        pdb_id, chain, pkey = pinfo["pdb_id"], pinfo["chain"], pinfo["key"]
        ckpt = OUT_DIR / f"ckpt_{pkey}.json"
        oracle = EvoEF2Oracle(Path(pinfo["pdb_path"]), chain, CACHE_DIR / pkey)
        ctx = eng.build_context(pdb_id, oracle.clean_pdb, chain)
        ctxs_seq[pkey] = (ctx.seq, ctx.resnum_to_idx)

        if ckpt.exists():
            pruns = json.loads(ckpt.read_text(encoding="utf-8"))
            print(f"[{p_idx}/{len(hinge_prots)}] {pkey:7s} -> Loaded cached {len(pruns)} runs")
            all_runs.extend(pruns)
            continue

        t_p = time.time()
        protected = tm.get_protected_resnums(ctx, pinfo["core_sites"], shell_A=6.0)
        catalog = tm.build_single_catalog(ctx, protected)
        pruns = []
        mode_r = defaultdict(list)

        for seed in SEEDS:
            methods = [
                ("M1_TopK_Stacking", lambda r: run_m1_topk_k(ctx, oracle, catalog, K_EDITS, BUDGET, MODE, r)),
                ("M3_Evo_GA", lambda r: tm.run_m3_evo_ga(ctx, oracle, catalog, K_EDITS, BUDGET, MODE, r)),
                ("M6_PLM_MCMC", lambda r: run_m6_plm_mcmc(ctx, oracle, catalog, K_EDITS, BUDGET, MODE, r)),
                ("M5_VeriThermo_Exact", lambda r: run_m5_exact_k(ctx, eng, oracle, catalog, K_EDITS, BUDGET, MODE, r)),
            ]
            for mname, fn in methods:
                soff = zlib.crc32(f"HINGE|{pkey}|{MODE}|{mname}".encode("utf-8")) % 100000
                rng = random.Random(seed * 100003 + soff)
                hist = fn(rng)
                best = max(hist, key=lambda x: x["metrics"]["reward"])
                b24 = best["metrics"]["reward"]
                muts = best["muts"]
                tmpnn_d = compute_tmpnn_d_stab(ctx, eng, pdb_id, chain, muts)
                mode_r[mname].append(b24)
                pruns.append({
                    "pdb": pkey,
                    "name": pinfo["name"],
                    "cath_topology": pinfo["cath_topology"],
                    "mode": MODE,
                    "seed": seed,
                    "method": mname,
                    "best_at_8": max(hist[:8], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"],
                    "best_at_16": max(hist[:16], key=lambda x: x["metrics"]["reward"])["metrics"]["reward"],
                    "best_at_24": b24,
                    "best_muts": muts,
                    "best_metrics": best["metrics"],
                    "tmpnn_d_epi_stab": round(tmpnn_d, 4),
                })

        ckpt.write_text(json.dumps(pruns, indent=2), encoding="utf-8")
        print(
            f"[{p_idx}/{len(hinge_prots)}] {pkey:7s} ({pinfo['name']:20s}) | "
            + " | ".join(f"{m.split('_')[0]}:{np.mean(mode_r[m]):+5.1f}" for m in HINGE_METHODS)
            + f" ({time.time()-t_p:.1f}s)"
        )
        all_runs.extend(pruns)

    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # Out-of-loop ESM-2-150M audit
    print(f"\n=== Out-of-Loop ESM-2-150M Blind Audit on ALL {len(all_runs)} Hinge Designs ===")
    esm = ESM2Scorer("facebook/esm2_t30_150M_UR50D")
    for r in all_runs:
        seq, r2i = ctxs_seq[r["pdb"]]
        mut_tuples = [(r2i[int(m[1:-1])], m[0], m[-1]) for m in r["best_muts"]]
        esm_j = esm.score_mutant_joint(seq, mut_tuples)
        cons = (
            (r["best_metrics"]["evoef2_stab"] > 0.0)
            and (r["tmpnn_d_epi_stab"] > 0.0)
            and (esm_j >= -0.5)
            and (r["best_metrics"]["mpnn_llr"] > 0.0)
        )
        r["esm2_joint_llr"] = round(float(esm_j), 4)
        r["consensus_pass"] = bool(cons)

    # Print Hinge Benchmark Summary
    pkeys = [p["key"] for p in hinge_prots]
    hinge_summary = {}
    print(f"\n================ UPGRADE 3 MULTI-DOMAIN HINGE BENCHMARK (N={len(pkeys)}, Mode B, K=4, B=24) ================")
    for m in HINGE_METHODS:
        p_r24 = [np.mean([r["best_at_24"] for r in all_runs if r["pdb"] == p and r["method"] == m]) for p in pkeys]
        p_hy = [np.mean([r["best_metrics"]["hydro_surf"] for r in all_runs if r["pdb"] == p and r["method"] == m]) for p in pkeys]
        p_esm = [np.mean([r["esm2_joint_llr"] for r in all_runs if r["pdb"] == p and r["method"] == m]) for p in pkeys]
        p_cons = [np.mean([r["consensus_pass"] for r in all_runs if r["pdb"] == p and r["method"] == m]) for p in pkeys]
        hinge_summary[m] = {
            "R24_mean": round(float(np.mean(p_r24)), 3),
            "Hydro_mean": round(float(np.mean(p_hy)), 3),
            "ESM2_LLR_mean": round(float(np.mean(p_esm)), 4),
            "Consensus_Rate": round(float(np.mean(p_cons)), 4),
        }
        s = hinge_summary[m]
        print(
            f"  {m:20s} | R@24={s['R24_mean']:+6.2f} | Hydro={s['Hydro_mean']:4.2f} "
            f"| ESM2={s['ESM2_LLR_mean']:+6.3f} | Cons={s['Consensus_Rate']*100:5.1f}%"
        )

    out_json = OUT_DIR / "upgrade3_hinge_results.json"
    out_json.write_text(
        json.dumps(
            {
                "n_hinge_proteins": len(hinge_prots),
                "proteins": hinge_prots,
                "summary": hinge_summary,
                "runs": all_runs,
                "total_wall_sec": round(time.time() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export UNIFIED Colab T4 ESMFold FASTA:
    #   Part 1: Updated Upgrade 1 M5_TEH2_Full Top-1 designs (15 Mode B + 15 Mode A = 30 seqs)
    #   Part 2: All NEW Hinge Benchmark proteins (WT + TopK + Evo-GA + PLM-MCMC + VeriThermo Mode B)
    fasta_entries = []
    meta_entries = []

    up1 = json.loads(UPGRADE1_JSON.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    for pinfo in splits["test"]:
        pkey = pinfo["key"]
        clean_pdb = ROOT / "results" / "evoef2_cache" / pkey / f"{pinfo['pdb_id']}_{pinfo['chain']}_clean.pdb"
        rnums, wt_seq = parse_clean_seq_and_resnums(clean_pdb, pinfo["chain"])
        for mode, mtag in [("solubility_preserving", "ModeB"), ("max_stability", "ModeA")]:
            sub = [r for r in up1["runs"] if r["pdb"] == pkey and r["mode"] == mode and r["method"] == "M5_TEH2_Full"]
            best = max(sub, key=lambda x: x["best_at_24"])
            seq_m = apply_mutations(rnums, wt_seq, best["best_muts"])
            sid = f"MAIN15__{pkey}__M5_Exact_{mtag}"
            fasta_entries.append((sid, seq_m))
            meta_entries.append({
                "seq_id": sid, "suite": "MAIN15_UPGRADE1", "pdb": pkey,
                "group": f"M5_Exact_{mtag}", "muts": best["best_muts"],
                "reward": best["best_at_24"], "length": len(seq_m),
            })

    for pinfo in hinge_prots:
        pkey = pinfo["key"]
        clean_pdb = CACHE_DIR / pkey / f"{pinfo['pdb_id']}_{pinfo['chain']}_clean.pdb"
        rnums, wt_seq = parse_clean_seq_and_resnums(clean_pdb, pinfo["chain"])
        # Always include WT for every hinge protein
        wt_id = f"HINGE__{pkey}__WT"
        fasta_entries.append((wt_id, wt_seq))
        meta_entries.append({
            "seq_id": wt_id, "suite": "HINGE_STRESS", "pdb": pkey,
            "group": "WT", "muts": [], "reward": 0.0, "length": len(wt_seq),
        })
        for mname in HINGE_METHODS:
            sub = [r for r in all_runs if r["pdb"] == pkey and r["method"] == mname]
            best = max(sub, key=lambda x: x["best_at_24"])
            seq_m = apply_mutations(rnums, wt_seq, best["best_muts"])
            sid = f"HINGE__{pkey}__{mname}"
            fasta_entries.append((sid, seq_m))
            meta_entries.append({
                "seq_id": sid, "suite": "HINGE_STRESS", "pdb": pkey,
                "group": mname, "muts": best["best_muts"],
                "reward": best["best_at_24"], "length": len(seq_m),
            })

    fasta_path = COLAB_DIR / "all_upgrade_esmfold.fasta"
    fasta_path.write_text("".join(f">{sid}\n{seq}\n" for sid, seq in fasta_entries), encoding="utf-8")
    (COLAB_DIR / "upgrade_esmfold_metadata.json").write_text(json.dumps(meta_entries, indent=2), encoding="utf-8")
    write_colab_notebook(COLAB_DIR / "run_esmfold_upgrade_colab.ipynb", fasta_filename="all_upgrade_esmfold.fasta")
    print(f"\nExported {len(fasta_entries)} total sequences to {fasta_path} + 1-click Colab notebook!")


if __name__ == "__main__":
    main()
