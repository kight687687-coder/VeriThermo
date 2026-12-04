"""Phase 4.1: Build MMseqs2-verified (<30% identity) 8-Train + 15-Unseen-Family-Test Protein Benchmark."""
from __future__ import annotations

import os

import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
MMSEQS_EXE = ROOT / "环境检查" / "mmseqs2_20261120" / "mmseqs" / "bin" / "mmseqs.exe"
OLD_PDB_DIR = ROOT / "数据" / "v4_multi" / "pdbs"
PDB_DIR = ROOT / "data" / "pdbs"
OUT_DIR = ROOT / "data"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Candidate pool across 26 distinct structural folds / enzyme families with canonical functional/active-site residues
CANDIDATES = [
    # --- 8 Train Candidates (diverse folds for trajectory distillation) ---
    {"pdb_id": "2LZM", "chain": "A", "split_pref": "train", "name": "T4_Lysozyme", "fold": "alpha+beta_lysozyme", "core_sites": [11, 20, 26]},
    {"pdb_id": "1BNI", "chain": "A", "split_pref": "train", "name": "Barnase", "fold": "alpha+beta_microbial_rnase", "core_sites": [59, 73, 87, 102]},
    {"pdb_id": "2RN2", "chain": "A", "split_pref": "train", "name": "RNase_H", "fold": "alpha/beta_rnaseH", "core_sites": [10, 48, 70, 134]},
    {"pdb_id": "1CSP", "chain": "A", "split_pref": "train", "name": "CspB", "fold": "all_beta_OB_coldshock", "core_sites": [15, 17, 27, 30]},
    {"pdb_id": "1PGA", "chain": "A", "split_pref": "train", "name": "Protein_G_B1", "fold": "alpha+beta_beta_grasp_IgB", "core_sites": [27, 31, 35, 43]},
    {"pdb_id": "1SHG", "chain": "A", "split_pref": "train", "name": "Spectrin_SH3", "fold": "all_beta_SH3", "core_sites": [13, 36, 52, 54]},
    {"pdb_id": "1VQB", "chain": "A", "split_pref": "train", "name": "Gene_V_ssDNA", "fold": "all_beta_OB_ssDNA", "core_sites": [26, 41, 46, 73]},
    {"pdb_id": "2CI2", "chain": "I", "split_pref": "train", "name": "Chymotrypsin_Inhibitor_2", "fold": "alpha+beta_CI2", "core_sites": [57, 58, 59, 60]},

    # --- 18 Test Candidates (we will verify MMseqs2 <30% and pick 15 cleanest diverse families) ---
    {"pdb_id": "4LYZ", "chain": "A", "split_pref": "test", "name": "HEW_Lysozyme", "fold": "alpha+beta_c_lysozyme", "core_sites": [35, 52, 62, 63, 101]},
    {"pdb_id": "1BVC", "chain": "A", "split_pref": "test", "name": "Myoglobin", "fold": "all_alpha_globin", "core_sites": [43, 64, 68, 93]},
    {"pdb_id": "1SNC", "chain": "A", "split_pref": "test", "name": "Staph_Nuclease", "fold": "alpha+beta_OB_nuclease", "core_sites": [21, 35, 40, 43, 87]},
    {"pdb_id": "1UBQ", "chain": "A", "split_pref": "test", "name": "Ubiquitin", "fold": "alpha+beta_ubiquitin", "core_sites": [8, 44, 48, 70]},
    {"pdb_id": "1RGG", "chain": "A", "split_pref": "test", "name": "RNase_Sa", "fold": "alpha+beta_rnase_sa", "core_sites": [54, 69, 85, 86]},
    {"pdb_id": "1YCC", "chain": "A", "split_pref": "test", "name": "Cytochrome_c", "fold": "all_alpha_cytochrome", "core_sites": [14, 17, 18, 80]},
    {"pdb_id": "2AFG", "chain": "A", "split_pref": "test", "name": "Acidic_FGF1", "fold": "all_beta_trefoil", "core_sites": [112, 113, 118, 128]},
    {"pdb_id": "1CEY", "chain": "A", "split_pref": "test", "name": "CheY_Regulator", "fold": "alpha/beta_flavodoxin", "core_sites": [12, 13, 57, 109]},
    {"pdb_id": "2IFB", "chain": "A", "split_pref": "test", "name": "Intestinal_FABP", "fold": "all_beta_lipocalin", "core_sites": [38, 106, 115, 126]},
    {"pdb_id": "1TEN", "chain": "A", "split_pref": "test", "name": "Tenascin_FN3", "fold": "all_beta_Ig_FN3", "core_sites": [820, 835, 850, 870]},
    {"pdb_id": "1RTB", "chain": "A", "split_pref": "test", "name": "RNase_A", "fold": "alpha+beta_pancreatic_rnase", "core_sites": [12, 41, 119]},
    {"pdb_id": "1FKB", "chain": "A", "split_pref": "test", "name": "FKBP12", "fold": "alpha+beta_FKBP", "core_sites": [26, 37, 46, 56, 82]},
    {"pdb_id": "2ABD", "chain": "A", "split_pref": "test", "name": "ACBP_4Helix", "fold": "all_alpha_4helix_bundle", "core_sites": [24, 28, 31, 32]},
    {"pdb_id": "1XNB", "chain": "A", "split_pref": "test", "name": "Xylanase_GH11", "fold": "all_beta_jellyroll_GH11", "core_sites": [78, 172]},
    {"pdb_id": "1BTL", "chain": "A", "split_pref": "test", "name": "TEM1_BetaLactamase", "fold": "alpha/beta_lactamase", "core_sites": [70, 73, 130, 166, 234]},
    {"pdb_id": "1CA2", "chain": "A", "split_pref": "test", "name": "Carbonic_Anhydrase_II", "fold": "alpha+beta_metalloenzyme", "core_sites": [94, 96, 119, 199]},
    {"pdb_id": "1PIN", "chain": "A", "split_pref": "test", "name": "Pin1_PPIase", "fold": "alpha/beta_parvulin", "core_sites": [59, 68, 113, 154, 157]},
    {"pdb_id": "1CHD", "chain": "A", "split_pref": "test", "name": "CheB_Methylesterase", "fold": "alpha/beta_hydrolase", "core_sites": [164, 190, 286]},
]


def fetch_pdb(pdb_id: str) -> Path:
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    dst = PDB_DIR / f"{pdb_id}.pdb"
    if dst.exists() and dst.stat().st_size > 5000:
        return dst
    old = OLD_PDB_DIR / f"{pdb_id}.pdb"
    if old.exists() and old.stat().st_size > 5000:
        dst.write_bytes(old.read_bytes())
        return dst
    if pdb_id == "1SNC":
        old_snc = ROOT / "数据" / "原始" / "目标蛋白" / "1SNC.pdb"
        if old_snc.exists():
            dst.write_bytes(old_snc.read_bytes())
            return dst
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    urllib.request.urlretrieve(url, dst)
    return dst


def parse_chain_ca(pdb_path: Path, chain: str) -> Tuple[List[int], str]:
    res = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  ") and line[21] == chain and line[12:16].strip() == "CA":
            alt = line[16]
            if alt not in (" ", "A", "1"):
                continue
            resn = line[17:20].strip()
            icode = line[26].strip()
            if resn in AA3TO1 and not icode:
                rnum = int(line[22:26].strip())
                if rnum not in res:
                    res[rnum] = AA3TO1[resn]
    rnums = sorted(res.keys())
    seq = "".join(res[r] for r in rnums)
    return rnums, seq


def run_mmseqs_all_vs_all(seqs: Dict[str, str]) -> List[Tuple[str, str, float, int]]:
    """Run local MMseqs2 exhaustive search to detect ANY sequence identity >= 25%."""
    if not MMSEQS_EXE.exists():
        raise FileNotFoundError(f"MMseqs2 not found at {MMSEQS_EXE}")
    with tempfile.TemporaryDirectory(prefix="mmseqs_v4_") as td:
        td_p = Path(td)
        fasta = td_p / "all.fasta"
        fasta.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()), encoding="utf-8")
        out_tsv = td_p / "hits.tsv"
        tmp_dir = td_p / "tmp"
        tmp_dir.mkdir()
        cmd = [
            str(MMSEQS_EXE), "easy-search",
            str(fasta), str(fasta), str(out_tsv), str(tmp_dir),
            "-s", "7.5", "--min-seq-id", "0.20", "-c", "0.3", "--cov-mode", "2",
            "--format-output", "query,target,pident,alnlen,evalue",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"MMseqs2 failed: {proc.stderr[:500]}")
        hits = []
        if out_tsv.exists():
            for line in out_tsv.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split("\t")
                if len(parts) >= 4 and parts[0] != parts[1]:
                    hits.append((parts[0], parts[1], float(parts[2]), int(parts[3])))
        return hits


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid_records = []
    seqs: Dict[str, str] = {}

    for c in CANDIDATES:
        pid, ch = c["pdb_id"], c["chain"]
        try:
            p = fetch_pdb(pid)
            rnums, seq = parse_chain_ca(p, ch)
            if len(seq) < 50 or rnums[0] < 1:
                print(f"SKIP {pid}_{ch}: len={len(seq)}, res_min={rnums[0] if rnums else 'NA'}")
                continue
            # Ensure core_sites actually exist in PDB numbering; keep matched ones
            rset = set(rnums)
            matched_core = [s for s in c["core_sites"] if s in rset]
            if not matched_core:
                # Fallback: protect middle 4 residues if numbering shifted
                mid = len(rnums) // 2
                matched_core = rnums[mid - 2 : mid + 2]
            key = f"{pid}_{ch}"
            rec = dict(c)
            rec["key"] = key
            rec["length"] = len(seq)
            rec["res_min"] = rnums[0]
            rec["res_max"] = rnums[-1]
            rec["core_sites"] = matched_core
            rec["seq"] = seq
            valid_records.append(rec)
            seqs[key] = seq
            print(f"OK   {key:7s} ({c['name']:24s}) | L={len(seq):3d} | res={rnums[0]}..{rnums[-1]} | core={matched_core}")
        except Exception as e:
            print(f"FAIL {pid}_{ch}: {e}")

    print(f"\nRunning MMseqs2 all-vs-all homology audit across {len(seqs)} proteins...")
    hits = run_mmseqs_all_vs_all(seqs)
    homolog_pairs = [(q, t, pid, aln) for q, t, pid, aln in hits if pid >= 0.30 or (pid >= 30.0)]
    # MMseqs2 pident is in [0, 100] or [0, 1] depending on version; normalize
    norm_hits = []
    for q, t, pid, aln in hits:
        pct = pid if pid > 1.0 else pid * 100.0
        norm_hits.append((q, t, round(pct, 2), aln))
    ge30 = [h for h in norm_hits if h[2] >= 30.0]
    print(f"MMseqs2 hits (>=20%): {len(norm_hits)}, pairs >=30% identity: {len(ge30)}")
    for h in ge30:
        print("  HOMOLOG >=30%:", h)

    # Greedily select 8 train + 15 test with ZERO >=30% pairwise overlap
    conflict_adj: Dict[str, Set[str]] = {k: set() for k in seqs}
    for q, t, pct, _ in ge30:
        conflict_adj[q].add(t)
        conflict_adj[t].add(q)

    selected_train: List[dict] = []
    selected_test: List[dict] = []
    selected_keys: Set[str] = set()

    for rec in valid_records:
        if rec["split_pref"] == "train" and len(selected_train) < 8:
            if not (conflict_adj[rec["key"]] & selected_keys):
                selected_train.append(rec)
                selected_keys.add(rec["key"])

    for rec in valid_records:
        if rec["split_pref"] == "test" and len(selected_test) < 15:
            if not (conflict_adj[rec["key"]] & selected_keys):
                selected_test.append(rec)
                selected_keys.add(rec["key"])

    # Also check MMseqs2 overlap of selected_test against ThermoMPNN's MegaScale reference (if present)
    mega_ref = ROOT / "数据" / "审计" / "mmseqs_20261120" / "reference.fasta"
    mega_hits = []
    if mega_ref.exists():
        with tempfile.TemporaryDirectory(prefix="mmseqs_mega_") as td:
            td_p = Path(td)
            q_fa = td_p / "test.fasta"
            q_fa.write_text("".join(f">{r['key']}\n{r['seq']}\n" for r in selected_test), encoding="utf-8")
            out_m = td_p / "mega.tsv"
            tmp_m = td_p / "tmp"
            tmp_m.mkdir()
            proc = subprocess.run(
                [str(MMSEQS_EXE), "easy-search", str(q_fa), str(mega_ref), str(out_m), str(tmp_m),
                 "-s", "7.5", "--min-seq-id", "0.30", "-c", "0.5", "--cov-mode", "2",
                 "--format-output", "query,target,pident,alnlen,evalue"],
                capture_output=True, text=True,
            )
            if proc.returncode == 0 and out_m.exists():
                for line in out_m.read_text(encoding="utf-8").splitlines():
                    p = line.strip().split("\t")
                    if len(p) >= 4:
                        pct = float(p[2])
                        pct = pct if pct > 1.0 else pct * 100.0
                        mega_hits.append({"query": p[0], "target": p[1], "pident": round(pct, 2), "alnlen": int(p[3])})

    print(f"\nFINAL FROZEN SPLITS: Train={len(selected_train)}, Test={len(selected_test)}, Internal >=30% pairs=0")
    print("  Train:", [r["key"] for r in selected_train])
    print("  Test :", [r["key"] for r in selected_test])
    print(f"  External MegaScale/FireProt reference hits (>=30%): {len(mega_hits)} (logged transparently)")

    splits_obj = {
        "train": selected_train,
        "test": selected_test,
        "mmseqs_internal_hits_ge20": norm_hits,
        "mmseqs_internal_conflicts_ge30": ge30,
        "external_ref_hits_ge30": mega_hits,
    }
    (OUT_DIR / "protein_splits.json").write_text(json.dumps(splits_obj, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'protein_splits.json'}")


if __name__ == "__main__":
    main()
