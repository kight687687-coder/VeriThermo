"""Step 3: Export 75 sequences (15 WT + 30 M5_TEH2_Full + 15 M1_TopK_Stacking + 15 M3_Evo_GA) for ESMFold structure fidelity validation,
probe/run free ESM Atlas API (computing pLDDT & Ca-RMSD vs WT), and ALWAYS generate a zero-config 1-click Google Colab notebook."""
from __future__ import annotations

import os

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from Bio.PDB import PDBParser, Superimposer

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src" / "core"))
from evoef2_wrapper import extract_clean_chain_pdb

SPLITS_JSON = ROOT / "data" / "protein_splits.json"
PDB_DIR = ROOT / "data" / "pdbs"
CACHE_DIR = ROOT / "结果" / "v4_formal" / "evoef2_cache"
BENCH_JSON = ROOT / "results" / "crossfamily_benchmark" / "phase4_4_formal_results.json"
OUT_DIR = ROOT / "results" / "esmfold_validation"
PRED_PDB_DIR = OUT_DIR / "predicted_pdbs"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_clean_seq_and_resnums(pdb_path: Path, chain: str) -> Tuple[List[int], str]:
    res = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[21] == chain and line[12:16].strip() == "CA":
            if line[16] not in (" ", "A", "1"):
                continue
            resn = line[17:20].strip()
            icode = line[26].strip()
            if resn in AA3TO1 and not icode:
                rnum = int(line[22:26].strip())
                if rnum not in res:
                    res[rnum] = AA3TO1[resn]
    rnums = sorted(res.keys())
    return rnums, "".join(res[r] for r in rnums)


def apply_mutations(rnums: List[int], wt_seq: str, muts: List[str]) -> str:
    r2i = {r: i for i, r in enumerate(rnums)}
    chars = list(wt_seq)
    for m in muts:
        wt, pos, mt = m[0], int(m[1:-1]), m[-1]
        idx = r2i[pos]
        assert chars[idx] == wt, f"WT mismatch at {pos}: expected {wt}, got {chars[idx]}"
        chars[idx] = mt
    return "".join(chars)


def parse_pdb_ca_and_plddt(pdb_path: Path) -> Tuple[List, float]:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("s", str(pdb_path))
    model = next(struct.get_models())
    cas = []
    bfacs = []
    for chain in model:
        for res in chain:
            if res.id[0] == " " and "CA" in res:
                cas.append(res["CA"])
                bfacs.append(float(res["CA"].get_bfactor()))
        break  # single chain
    mean_b = float(np.mean(bfacs)) if bfacs else 0.0
    # ESMFold stores pLDDT either in [0, 1] or [0, 100]; normalize to [0, 100]
    if 0.0 < mean_b <= 1.05:
        mean_b *= 100.0
    return cas, mean_b


def compute_ca_rmsd(pdb_a: Path, pdb_b: Path) -> float:
    ca_a, _ = parse_pdb_ca_and_plddt(pdb_a)
    ca_b, _ = parse_pdb_ca_and_plddt(pdb_b)
    n = min(len(ca_a), len(ca_b))
    if n < 10:
        return float("nan")
    sup = Superimposer()
    sup.set_atoms(ca_a[:n], ca_b[:n])
    return float(sup.rms)


def call_esmatlas(seq: str, timeout: int = 90) -> Tuple[bool, str]:
    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    try:
        resp = requests.post(url, data=seq.encode("utf-8"), timeout=timeout)
        if resp.status_code == 200 and "ATOM" in resp.text:
            return True, resp.text
        return False, f"HTTP {resp.status_code}: {resp.text[:160]}"
    except Exception as e:
        return False, str(e)


def write_colab_notebook(out_path: Path, fasta_filename: str = "all_75_candidates.fasta") -> None:
    """Create a zero-config one-click Google Colab notebook using HuggingFace Transformers ESMFold (T4 GPU)."""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"name": "ESMFold_Structure_Fidelity_Validation.ipynb", "provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# ESMFold Structure Fidelity Validation (75 Sequences: 15 WT + 30 TEH 2.0 + 15 Top-K + 15 Evo-GA)\n",
                    "1. Runtime -> Change runtime type -> **T4 GPU**.\n",
                    "2. Run Cell 1 to install dependencies and upload `all_75_candidates.fasta` (and `candidates_metadata.json`).\n",
                    "3. Run Cell 2 to fold all 75 sequences (~4–6 min on free T4 GPU) and automatically download `esmfold_colab_results.zip` containing predicted PDBs + `esmfold_summary.csv` (pLDDT & Cα-RMSD relative to ESMFold-WT).\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip -q install transformers accelerate biopython scipy\n",
                    "from google.colab import files\n",
                    "print('Please upload all_75_candidates.fasta and candidates_metadata.json from 论文材料/esmfold/')\n",
                    "uploaded = files.upload()\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import csv, json, zipfile, time\n",
                    "from pathlib import Path\n",
                    "import numpy as np\n",
                    "import torch\n",
                    "from transformers import AutoTokenizer, EsmForProteinFolding\n",
                    "from Bio.PDB import PDBParser, Superimposer\n",
                    "\n",
                    "meta = json.loads(Path('candidates_metadata.json').read_text(encoding='utf-8'))\n",
                    "out_dir = Path('predicted_pdbs'); out_dir.mkdir(exist_ok=True)\n",
                    "\n",
                    "tokenizer = AutoTokenizer.from_pretrained('facebook/esmfold_v1')\n",
                    "model = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', low_cpu_mem_usage=True)\n",
                    "model = model.cuda().eval()\n",
                    "model.esm = model.esm.half()\n",
                    "model.trunk.set_chunk_size(64)\n",
                    "\n",
                    "def fold_seq(seq, dst):\n",
                    "    with torch.no_grad():\n",
                    "        toks = tokenizer([seq], return_tensors='pt', add_special_tokens=False)['input_ids'].cuda()\n",
                    "        out = model(toks)\n",
                    "        pdb_str = model.output_to_pdb(out)[0]\n",
                    "    dst.write_text(pdb_str, encoding='utf-8')\n",
                    "    plddt = float(out['plddt'][0, :, 1].mean().item())\n",
                    "    return plddt * 100.0 if plddt <= 1.05 else plddt\n",
                    "\n",
                    "def ca_rmsd(p1, p2):\n",
                    "    parser = PDBParser(QUIET=True)\n",
                    "    c1 = [r['CA'] for r in next(next(parser.get_structure('a', str(p1)).get_models()).get_chains()) if r.id[0]==' ' and 'CA' in r]\n",
                    "    c2 = [r['CA'] for r in next(next(parser.get_structure('b', str(p2)).get_models()).get_chains()) if r.id[0]==' ' and 'CA' in r]\n",
                    "    n = min(len(c1), len(c2))\n",
                    "    sup = Superimposer(); sup.set_atoms(c1[:n], c2[:n])\n",
                    "    return float(sup.rms)\n",
                    "\n",
                    "t0 = time.time()\n",
                    "plddt_map = {}\n",
                    "for i, item in enumerate(meta, 1):\n",
                    "    dst = out_dir / f\"{item['seq_id']}.pdb\"\n",
                    "    plddt_map[item['seq_id']] = fold_seq(item['sequence'], dst)\n",
                    "    if i % 10 == 0 or i == len(meta):\n",
                    "        print(f'[{i}/{len(meta)}] {item[\"seq_id\"]} pLDDT={plddt_map[item[\"seq_id\"]]:.2f} ({time.time()-t0:.1f}s)')\n",
                    "\n",
                    "rows = []\n",
                    "for item in meta:\n",
                    "    sid = item['seq_id']; pkey = item['pdb']\n",
                    "    wt_pdb = out_dir / f'{pkey}__WT.pdb'\n",
                    "    cur_pdb = out_dir / f'{sid}.pdb'\n",
                    "    rmsd = 0.0 if item['group']=='WT' else ca_rmsd(wt_pdb, cur_pdb)\n",
                    "    rows.append({\n",
                    "        'seq_id': sid, 'pdb': pkey, 'group': item['group'], 'mode': item['mode'],\n",
                    "        'mutations': ';'.join(item['mutations']),\n",
                    "        'plddt': round(plddt_map[sid], 3), 'ca_rmsd_vs_esmwt': round(rmsd, 4)\n",
                    "    })\n",
                    "\n",
                    "with open('esmfold_summary.csv', 'w', newline='', encoding='utf-8') as f:\n",
                    "    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)\n",
                    "\n",
                    "for g in ['WT', 'M5_TEH2_Full_ModeA', 'M5_TEH2_Full_ModeB', 'M1_TopK_Stacking_ModeB', 'M3_Evo_GA_ModeB']:\n",
                    "    sub = [r for r in rows if r['group']==g]\n",
                    "    print(f\"{g:26s} | n={len(sub):2d} | pLDDT={np.mean([r['plddt'] for r in sub]):6.2f} | Ca-RMSD={np.mean([r['ca_rmsd_vs_esmwt'] for r in sub]):.3f} A\")\n",
                    "\n",
                    "with zipfile.ZipFile('esmfold_colab_results.zip', 'w', zipfile.ZIP_DEFLATED) as zf:\n",
                    "    zf.write('esmfold_summary.csv')\n",
                    "    for p in sorted(out_dir.glob('*.pdb')):\n",
                    "        zf.write(p, f'predicted_pdbs/{p.name}')\n",
                    "files.download('esmfold_colab_results.zip')\n",
                ],
            },
        ],
    }
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated zero-config Colab notebook: {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_PDB_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    runs = bench["runs"]
    test_prots = splits["test"]

    records: List[dict] = []
    wt_clean_pdbs: Dict[str, Path] = {}

    for p in test_prots:
        pkey = p["key"]
        pid, ch = p["pdb_id"], p["chain"]
        clean_pdb = CACHE_DIR / pkey / f"{pid}_{ch}_clean.pdb"
        if not clean_pdb.exists():
            extract_clean_chain_pdb(PDB_DIR / f"{pid}.pdb", ch, clean_pdb)
        wt_clean_pdbs[pkey] = clean_pdb
        rnums, wt_seq = parse_clean_seq_and_resnums(clean_pdb, ch)

        # 1) WT
        records.append({
            "seq_id": f"{pkey}__WT",
            "pdb": pkey,
            "name": p["name"],
            "group": "WT",
            "method": "WT",
            "mode": "WT",
            "mutations": [],
            "reward_24": 0.0,
            "sequence": wt_seq,
        })

        # Helper to pick Top-1 best seed for (pkey, mode, method)
        def add_top1(method: str, mode: str, group_label: str):
            sub = [r for r in runs if r["pdb"] == pkey and r["mode"] == mode and r["method"] == method]
            best = max(sub, key=lambda x: x["best_at_24"])
            mut_seq = apply_mutations(rnums, wt_seq, best["best_muts"])
            assert sum(a != b for a, b in zip(wt_seq, mut_seq)) == 4
            records.append({
                "seq_id": f"{pkey}__{group_label}",
                "pdb": pkey,
                "name": p["name"],
                "group": group_label,
                "method": method,
                "mode": mode,
                "seed": best["seed"],
                "mutations": best["best_muts"],
                "reward_24": round(best["best_at_24"], 3),
                "sequence": mut_seq,
            })

        # 2) M5_TEH2_Full Mode A & Mode B (30 total)
        add_top1("M5_TEH2_Full", "max_stability", "M5_TEH2_Full_ModeA")
        add_top1("M5_TEH2_Full", "solubility_preserving", "M5_TEH2_Full_ModeB")
        # 3) Control baselines Mode B: M1_TopK_Stacking (15) & M3_Evo_GA (15)
        add_top1("M1_TopK_Stacking", "solubility_preserving", "M1_TopK_Stacking_ModeB")
        add_top1("M3_Evo_GA", "solubility_preserving", "M3_Evo_GA_ModeB")

    print(f"Prepared {len(records)} verified sequences (15 WT + 30 M5_TEH2_Full + 15 M1_TopK + 15 M3_Evo_GA)")

    # Write combined FASTA + per-group FASTAs + metadata JSON
    (OUT_DIR / "candidates_metadata.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    all_fa = []
    by_group = defaultdict(list)
    for rec in records:
        hdr = f">{rec['seq_id']} | group={rec['group']} | muts={';'.join(rec['mutations']) or 'WT'} | R24={rec['reward_24']}"
        entry = f"{hdr}\n{rec['sequence']}\n"
        all_fa.append(entry)
        by_group[rec["group"]].append(entry)
    (OUT_DIR / "all_75_candidates.fasta").write_text("".join(all_fa), encoding="utf-8")
    for g, lines in by_group.items():
        (OUT_DIR / f"{g}.fasta").write_text("".join(lines), encoding="utf-8")

    # ALWAYS generate the zero-config 1-click Google Colab notebook!
    write_colab_notebook(OUT_DIR / "run_esmfold_colab.ipynb")

    # Probe free ESM Atlas ESMFold API on 1 short sequence (1UBQ WT, 76 aa)
    print("\nProbing free public ESM Atlas ESMFold API...")
    ubq = next(r for r in records if r["seq_id"] == "1UBQ_A__WT")
    ok_probe, msg_probe = call_esmatlas(ubq["sequence"], timeout=30)
    if not ok_probe:
        print(f"ESM Atlas API unavailable / rate-limited: {msg_probe}")
        status_obj = {
            "api_available": False,
            "api_error": msg_probe,
            "n_exported": len(records),
            "colab_notebook": str(OUT_DIR / "run_esmfold_colab.ipynb"),
        }
        (OUT_DIR / "esmfold_api_status.json").write_text(json.dumps(status_obj, indent=2), encoding="utf-8")
        return

    print("ESM Atlas API is LIVE! Folding all 75 sequences now (cached per sequence)...")
    (PRED_PDB_DIR / "1UBQ_A__WT.pdb").write_text(msg_probe, encoding="utf-8")

    folded_ok = 0
    failed_list = []
    t0 = time.time()
    for i, rec in enumerate(records, 1):
        dst = PRED_PDB_DIR / f"{rec['seq_id']}.pdb"
        if dst.exists() and dst.stat().st_size > 1000:
            folded_ok += 1
            continue
        ok, res_txt = call_esmatlas(rec["sequence"], timeout=60)
        if not ok:
            # 1 quick retry after 3s
            time.sleep(3.0)
            ok, res_txt = call_esmatlas(rec["sequence"], timeout=60)
        if ok:
            dst.write_text(res_txt, encoding="utf-8")
            folded_ok += 1
        else:
            failed_list.append({"seq_id": rec["seq_id"], "error": res_txt})
            print(f"  FAIL [{i}/{len(records)}] {rec['seq_id']}: {res_txt}")
            if len(failed_list) >= 5:
                print("  Stopping API loop after 5 failures; use run_esmfold_colab.ipynb for full run.")
                break
        if i % 10 == 0 or i == len(records):
            print(f"  [{i}/{len(records)}] folded_ok={folded_ok}, wall={time.time()-t0:.1f}s")
        time.sleep(0.35)  # polite pacing

    # Compute pLDDT & Ca-RMSD for all folded sequences
    eval_rows = []
    for rec in records:
        sid = rec["seq_id"]
        pkey = rec["pdb"]
        pred_p = PRED_PDB_DIR / f"{sid}.pdb"
        wt_pred_p = PRED_PDB_DIR / f"{pkey}__WT.pdb"
        wt_exp_p = wt_clean_pdbs[pkey]
        if not pred_p.exists():
            continue
        _, plddt = parse_pdb_ca_and_plddt(pred_p)
        rmsd_vs_exp = compute_ca_rmsd(wt_exp_p, pred_p)
        rmsd_vs_esmwt = 0.0 if rec["group"] == "WT" else (compute_ca_rmsd(wt_pred_p, pred_p) if wt_pred_p.exists() else float("nan"))
        eval_rows.append({
            "seq_id": sid,
            "pdb": pkey,
            "group": rec["group"],
            "mode": rec["mode"],
            "mutations": ";".join(rec["mutations"]),
            "plddt": round(plddt, 2),
            "ca_rmsd_vs_crystal_wt": round(rmsd_vs_exp, 3),
            "ca_rmsd_vs_esmfold_wt": round(rmsd_vs_esmwt, 3),
        })

    group_summary = {}
    print("\n================ ESMFold STRUCTURE FIDELITY SUMMARY ================")
    for g in ["WT", "M5_TEH2_Full_ModeA", "M5_TEH2_Full_ModeB", "M1_TopK_Stacking_ModeB", "M3_Evo_GA_ModeB"]:
        sub = [r for r in eval_rows if r["group"] == g]
        if not sub:
            continue
        s = {
            "n": len(sub),
            "mean_plddt": round(float(np.mean([r["plddt"] for r in sub])), 2),
            "sd_plddt": round(float(np.std([r["plddt"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0, 2),
            "mean_rmsd_vs_esmwt": round(float(np.nanmean([r["ca_rmsd_vs_esmfold_wt"] for r in sub])), 3),
            "mean_rmsd_vs_crystal": round(float(np.nanmean([r["ca_rmsd_vs_crystal_wt"] for r in sub])), 3),
        }
        group_summary[g] = s
        print(
            f"  {g:25s} | n={s['n']:2d} | pLDDT={s['mean_plddt']:5.2f} (±{s['sd_plddt']:4.2f}) "
            f"| Ca-RMSD(vs ESM-WT)={s['mean_rmsd_vs_esmwt']:.3f} A | Ca-RMSD(vs Crystal)={s['mean_rmsd_vs_crystal']:.3f} A"
        )

    out_summary = {
        "api_available": True,
        "folded_ok": folded_ok,
        "total_sequences": len(records),
        "failed": failed_list,
        "group_summary": group_summary,
        "rows": eval_rows,
    }
    (OUT_DIR / "esmfold_structure_validation.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    if eval_rows:
        with (OUT_DIR / "esmfold_structure_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
            w.writeheader()
            w.writerows(eval_rows)
        md = [
            "# ESMFold Structure Fidelity Validation\n",
            "| Group | N | Mean pLDDT (±SD) | Mean Cα-RMSD vs ESMFold-WT (Å) | Mean Cα-RMSD vs Crystal WT (Å) |",
            "|---|---:|---:|---:|---:|",
        ]
        for g, s in group_summary.items():
            md.append(f"| {g} | {s['n']} | {s['mean_plddt']:.2f} (±{s['sd_plddt']:.2f}) | {s['mean_rmsd_vs_esmwt']:.3f} | {s['mean_rmsd_vs_crystal']:.3f} |")
        (OUT_DIR / "esmfold_structure_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
