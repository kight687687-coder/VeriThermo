"""Clean Python wrapper for EvoEF2 multi-point stability and physical energy decomposition."""
from __future__ import annotations

import os

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
EVOEF_DIR = ROOT / "third_party" / "EvoEF2"
EVOEF_EXE = EVOEF_DIR / "EvoEF2_win64.exe"


@dataclass
class EvoEF2Result:
    mutations: List[str]
    total_energy: float
    ddg: float  # mut - wt (negative = stabilizing!)
    vdw_clash_ddg: float
    vdw_pack_ddg: float
    hbond_ddg: float
    electr_ddg: float
    desolv_polar_ddg: float
    desolv_hydro_ddg: float
    rotamer_ddg: float
    wall_sec: float
    raw_terms: Dict[str, float]
    ok: bool = True
    error: str = ""
    per_residue_ddg: Optional[Dict[str, Dict[str, float]]] = None

    def to_dict(self) -> dict:
        return asdict(self)


PER_RES_CHANNELS = (
    "total",
    "vdw_clash",
    "vdw_pack",
    "hbond",
    "electr",
    "desolv_polar",
    "desolv_hydro",
    "rotamer",
)


def parse_per_residue_output(text: str) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Parse PER_RESIDUE_ENERGY_START..END block emitted by EvoEF2 --per_residue."""
    global_exact: Dict[str, float] = {}
    per_res: Dict[str, Dict[str, float]] = {}
    in_block = False
    for line in text.splitlines():
        s = line.strip()
        if s == "PER_RESIDUE_ENERGY_START":
            in_block = True
            continue
        if s == "PER_RESIDUE_ENERGY_END":
            in_block = False
            continue
        if not in_block:
            continue
        if s.startswith("GLOBAL_EXACT"):
            for k, v in re.findall(r"([a-z_]+)=([+-]?\d+\.\d+)", s):
                global_exact[k] = float(v)
        elif s.startswith("RES "):
            parts = s.split()
            rnum_str = parts[2]
            vals = {k: float(v) for k, v in re.findall(r"([a-z_]+)=([+-]?\d+\.\d+)", s)}
            per_res[rnum_str] = vals
    return global_exact, per_res


def parse_stability_output(text: str) -> Dict[str, float]:
    terms: Dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*=\s*([+-]?\d+(?:\.\d+)?)\s*$", line)
        if m:
            terms[m.group(1)] = float(m.group(2))
    return terms


def summarize_energy(terms: Dict[str, float]) -> Dict[str, float]:
    def g(k: str) -> float:
        return terms.get(k, 0.0)

    vdw_clash = g("intraR_vdwrep") + g("interS_vdwrep") + g("interD_vdwrep")
    vdw_pack = g("intraR_vdwatt") + g("interS_vdwatt") + g("interD_vdwatt")
    hbond = sum(v for k, v in terms.items() if "hb" in k)
    electr = g("intraR_electr") + g("interS_electr") + g("interD_electr")
    desolv_p = g("intraR_deslvP") + g("interS_deslvP") + g("interD_deslvP")
    desolv_h = g("intraR_deslvH") + g("interS_deslvH") + g("interD_deslvH")
    rotamer = g("dunbrack") + g("ramachandran")
    return {
        "total": g("Total"),
        "vdw_clash": vdw_clash,
        "vdw_pack": vdw_pack,
        "hbond": hbond,
        "electr": electr,
        "desolv_polar": desolv_p,
        "desolv_hydro": desolv_h,
        "rotamer": rotamer,
    }


def extract_clean_chain_pdb(src_pdb: Path, chain: str, dst_pdb: Path) -> Path:
    """Keep only ATOM records for the target chain (standard residues, altloc A/blank)."""
    std_aa = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    }
    lines = []
    for line in src_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  "):
            if line[21] != chain:
                continue
            alt = line[16]
            if alt not in (" ", "A", "1"):
                continue
            resn = line[17:20].strip()
            if resn not in std_aa:
                continue
            # clear altloc indicator
            lines.append(line[:16] + " " + line[17:])
    lines.append("TER")
    lines.append("END")
    dst_pdb.parent.mkdir(parents=True, exist_ok=True)
    dst_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst_pdb


class EvoEF2Oracle:
    """Thread/process-safe disk-cached EvoEF2 multi-point stability oracle."""

    def __init__(self, pdb_path: Path, chain: str, cache_dir: Path, num_runs: int = 3):
        if not EVOEF_EXE.exists():
            raise FileNotFoundError(f"EvoEF2 binary not found: {EVOEF_EXE}")
        self.pdb_path = Path(pdb_path)
        self.chain = chain
        self.num_runs = num_runs
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.clean_pdb = self.cache_dir / f"{self.pdb_path.stem}_{chain}_clean.pdb"
        if not self.clean_pdb.exists():
            extract_clean_chain_pdb(self.pdb_path, chain, self.clean_pdb)

        self.repaired_pdb = self.cache_dir / f"{self.pdb_path.stem}_{chain}_Repair.pdb"
        self.wt_energy_path = self.cache_dir / f"{self.pdb_path.stem}_{chain}_wt_energy.json"
        self.wt_per_res_path = self.cache_dir / f"{self.pdb_path.stem}_{chain}_wt_per_res.json"
        self._ensure_repaired()
        self.wt_terms = json.loads(self.wt_energy_path.read_text(encoding="utf-8"))
        self.wt_summary = summarize_energy(self.wt_terms)
        self._ensure_wt_per_res()
        self.wt_per_res: Dict[str, Dict[str, float]] = json.loads(
            self.wt_per_res_path.read_text(encoding="utf-8")
        )
        self.mut_cache_dir = self.cache_dir / "mut_cache"
        self.mut_cache_dir.mkdir(exist_ok=True)

    def _run_evoef2(self, args: List[str], work_dir: Path, timeout: int = 120) -> str:
        # EvoEF2 locates wread/ and library/ relative to CWD or executable dir;
        # run from EVOEF_DIR with absolute paths for pdb/mutant files.
        proc = subprocess.run(
            [str(EVOEF_EXE), *args],
            cwd=str(EVOEF_DIR),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"EvoEF2 failed ({proc.returncode}): {proc.stderr[:500]}")
        return proc.stdout

    def _ensure_wt_per_res(self) -> None:
        if self.wt_per_res_path.exists():
            return
        tag = f"tmp_wtpr_{hashlib.md5(str(self.repaired_pdb).encode()).hexdigest()[:10]}"
        tmp_pdb = EVOEF_DIR / f"{tag}.pdb"
        try:
            shutil.copy2(self.repaired_pdb, tmp_pdb)
            out = self._run_evoef2(
                ["--command=ComputeStability", f"--pdb={tmp_pdb.name}", "--per_residue"],
                EVOEF_DIR,
                timeout=120,
            )
            _, per_res = parse_per_residue_output(out)
            if not per_res:
                raise RuntimeError(f"Failed to parse WT per-residue energies for {self.repaired_pdb}")
            self.wt_per_res_path.write_text(json.dumps(per_res), encoding="utf-8")
        finally:
            if tmp_pdb.exists():
                tmp_pdb.unlink()

    def _ensure_repaired(self) -> None:
        if self.repaired_pdb.exists() and self.wt_energy_path.exists():
            return
        with tempfile.TemporaryDirectory(prefix="evoef_rep_") as td:
            td_path = Path(td)
            local_in = td_path / "wt.pdb"
            shutil.copy2(self.clean_pdb, local_in)
            # RepairStructure writes <stem>_Repair.pdb in CWD (EVOEF_DIR)!
            # To avoid polluting EVOEF_DIR, symlink/copy or move immediately after.
            out_stem = f"tmp_rep_{hashlib.md5(str(self.clean_pdb).encode()).hexdigest()[:10]}"
            tmp_pdb = EVOEF_DIR / f"{out_stem}.pdb"
            tmp_rep = EVOEF_DIR / f"{out_stem}_Repair.pdb"
            try:
                shutil.copy2(self.clean_pdb, tmp_pdb)
                self._run_evoef2(
                    ["--command=RepairStructure", f"--pdb={tmp_pdb.name}"],
                    EVOEF_DIR,
                    timeout=180,
                )
                if not tmp_rep.exists():
                    raise RuntimeError(f"RepairStructure did not create {tmp_rep}")
                shutil.copy2(tmp_rep, self.repaired_pdb)
                stab_out = self._run_evoef2(
                    ["--command=ComputeStability", f"--pdb={tmp_rep.name}"],
                    EVOEF_DIR,
                    timeout=120,
                )
                terms = parse_stability_output(stab_out)
                if "Total" not in terms:
                    raise RuntimeError(f"Could not parse WT Total energy:\n{stab_out[-500:]}")
                if terms["Total"] > 5000.0:
                    raise RuntimeError(f"Abnormal WT energy {terms['Total']} (possible overlapping NMR models or broken PDB!)")
                self.wt_energy_path.write_text(json.dumps(terms, indent=2), encoding="utf-8")
            finally:
                for p in (tmp_pdb, tmp_rep):
                    if p.exists():
                        p.unlink()

    def _format_mut_line(self, mutations: List[str]) -> str:
        """Convert ['A12V', 'T33I'] -> 'AA12V,TA33I;' for chain self.chain."""
        parts = []
        for m in mutations:
            wt, pos, mt = m[0], m[1:-1], m[-1]
            parts.append(f"{wt}{self.chain}{pos}{mt}")
        return ",".join(parts) + ";"

    def evaluate(
        self, mutations: List[str], use_cache: bool = True, require_per_residue: bool = True
    ) -> EvoEF2Result:
        canon = sorted(mutations, key=lambda x: (int(x[1:-1]), x))
        key = "_".join(canon) if canon else "WT"
        h = hashlib.sha256(f"{self.repaired_pdb.name}|{self.num_runs}|{key}".encode()).hexdigest()[:16]
        cache_file = self.mut_cache_dir / f"{h}.json"
        if use_cache and cache_file.exists():
            d = json.loads(cache_file.read_text(encoding="utf-8"))
            if (not require_per_residue) or (d.get("per_residue_ddg") is not None):
                return EvoEF2Result(**d)

        if not canon:
            return EvoEF2Result(
                mutations=[],
                total_energy=self.wt_summary["total"],
                ddg=0.0,
                vdw_clash_ddg=0.0,
                vdw_pack_ddg=0.0,
                hbond_ddg=0.0,
                electr_ddg=0.0,
                desolv_polar_ddg=0.0,
                desolv_hydro_ddg=0.0,
                rotamer_ddg=0.0,
                wall_sec=0.0,
                raw_terms=self.wt_terms,
                ok=True,
                per_residue_ddg={},
            )

        t0 = time.time()
        tag = f"tmp_mut_{h}"
        tmp_pdb = EVOEF_DIR / f"{tag}.pdb"
        tmp_list = EVOEF_DIR / f"{tag}_list.txt"
        tmp_model = EVOEF_DIR / f"{tag}_Model_0001.pdb"
        try:
            shutil.copy2(self.repaired_pdb, tmp_pdb)
            tmp_list.write_text(self._format_mut_line(canon) + "\n", encoding="utf-8")
            self._run_evoef2(
                [
                    "--command=BuildMutant",
                    f"--pdb={tmp_pdb.name}",
                    f"--mutant_file={tmp_list.name}",
                ],
                EVOEF_DIR,
                timeout=120,
            )
            if not tmp_model.exists():
                raise RuntimeError(f"BuildMutant did not produce {tmp_model.name}")
            stab_args = ["--command=ComputeStability", f"--pdb={tmp_model.name}"]
            if require_per_residue:
                stab_args.append("--per_residue")
            stab_out = self._run_evoef2(stab_args, EVOEF_DIR, timeout=60)
            terms = parse_stability_output(stab_out)
            if "Total" not in terms:
                raise RuntimeError("Failed to parse mutant Total energy")
            ms = summarize_energy(terms)
            ws = self.wt_summary

            per_res_ddg: Optional[Dict[str, Dict[str, float]]] = None
            if require_per_residue:
                _, mut_pr = parse_per_residue_output(stab_out)
                per_res_ddg = {}
                for r_str, m_vals in mut_pr.items():
                    w_vals = self.wt_per_res.get(r_str)
                    if w_vals is None:
                        continue
                    deltas = {ch: round(m_vals[ch] - w_vals[ch], 5) for ch in PER_RES_CHANNELS}
                    if any(abs(v) >= 1e-4 for v in deltas.values()):
                        per_res_ddg[r_str] = deltas

            res = EvoEF2Result(
                mutations=canon,
                total_energy=ms["total"],
                ddg=ms["total"] - ws["total"],
                vdw_clash_ddg=ms["vdw_clash"] - ws["vdw_clash"],
                vdw_pack_ddg=ms["vdw_pack"] - ws["vdw_pack"],
                hbond_ddg=ms["hbond"] - ws["hbond"],
                electr_ddg=ms["electr"] - ws["electr"],
                desolv_polar_ddg=ms["desolv_polar"] - ws["desolv_polar"],
                desolv_hydro_ddg=ms["desolv_hydro"] - ws["desolv_hydro"],
                rotamer_ddg=ms["rotamer"] - ws["rotamer"],
                wall_sec=time.time() - t0,
                raw_terms=terms,
                ok=True,
                per_residue_ddg=per_res_ddg,
            )
            if use_cache:
                cache_file.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
            return res
        except Exception as exc:
            return EvoEF2Result(
                mutations=canon,
                total_energy=0.0,
                ddg=999.0,
                vdw_clash_ddg=0.0,
                vdw_pack_ddg=0.0,
                hbond_ddg=0.0,
                electr_ddg=0.0,
                desolv_polar_ddg=0.0,
                desolv_hydro_ddg=0.0,
                rotamer_ddg=0.0,
                wall_sec=time.time() - t0,
                raw_terms={},
                ok=False,
                error=str(exc),
                per_residue_ddg=None,
            )
        finally:
            for p in (tmp_pdb, tmp_list, tmp_model):
                if p.exists():
                    p.unlink()

    def evaluate_many(
        self,
        muts_list: List[List[str]],
        max_workers: int = 4,
        use_cache: bool = True,
        require_per_residue: bool = True,
    ) -> List[EvoEF2Result]:
        if len(muts_list) <= 1 or max_workers <= 1:
            return [
                self.evaluate(m, use_cache=use_cache, require_per_residue=require_per_residue)
                for m in muts_list
            ]
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            return list(
                ex.map(
                    lambda m: self.evaluate(
                        m, use_cache=use_cache, require_per_residue=require_per_residue
                    ),
                    muts_list,
                )
            )
