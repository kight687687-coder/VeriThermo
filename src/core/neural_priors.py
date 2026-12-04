"""Neural & structural biophysical priors for TEH 2.0 (ThermoMPNN v2, ThermoMPNN-D, ProteinMPNN, WT geometry)."""
from __future__ import annotations

import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

# Avoid requiring wandb for offline ThermoMPNN-D inference
if "wandb" not in sys.modules:
    import importlib.machinery
    _wb = types.ModuleType("wandb")
    _wb.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    sys.modules["wandb"] = _wb

ROOT = Path(os.environ.get("VERITHERMO_ROOT", Path(__file__).resolve().parents[2]))
TMPNN_D_DIR = ROOT / "third_party" / "ThermoMPNN-D"
if str(TMPNN_D_DIR) not in sys.path:
    sys.path.insert(0, str(TMPNN_D_DIR))

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(ALPHABET)}

# Tien et al. (2013) theoretical max ASA (A^2)
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Kyte-Doolittle hydropathy
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Zamyatnin (1972) amino acid volumes (A^3)
AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

POLAR_AA = set("DEKRHNQSTYW")
HYDROPHOBIC_AA = set("AILMFVW")
CHARGED_AA = set("DEKRH")
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


@dataclass
class ProteinContext:
    pdb_id: str
    chain: str
    pdb_path: Path
    resnums: List[int]           # length L, PDB integer residue numbers
    resnum_to_idx: Dict[int, int]
    seq: str                     # length L
    ca_coords: np.ndarray        # [L, 3]
    dmat: np.ndarray             # [L, L] Ca-Ca distances
    heavy_dmat: np.ndarray       # [L, L] min heavy-atom distances (exact within Ca<=18A)
    rasa: np.ndarray             # [L] in [0, 1]
    bfactor_z: np.ndarray        # [L] z-scored Ca B-factor
    buried_hbond_anchor: np.ndarray  # [L] bool: buried polar making close non-local polar contact
    contact_num: np.ndarray      # [L] number of Ca neighbors < 8 A (|i-j| > 2)
    single_ddg: np.ndarray       # [L, 20] ThermoMPNN v2 predicted ddG (neg = stabilizing)
    mpnn_llr: np.ndarray         # [L, 20] ProteinMPNN log p(mut) - log p(wt) (pos = more natural)
    microenv: List[str]          # [L] structural microenvironment class per residue


class BiophysicalPriorEngine:
    """Loads ThermoMPNN v2 (single), ThermoMPNN-D (epistatic double), and vanilla ProteinMPNN once on GPU."""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from thermompnn.ssm_utils import get_config, get_model

        self.cfg_single = get_config("single")
        self.cfg_double = get_config("epistatic")
        # Fix local.yaml paths dynamically so checkpoints load regardless of cwd
        self.cfg_single.platform.thermompnn_dir = str(TMPNN_D_DIR)
        self.cfg_double.platform.thermompnn_dir = str(TMPNN_D_DIR)

        self.model_single = get_model("single", self.cfg_single).to(self.device).eval()
        self.model_double = get_model("epistatic", self.cfg_double).to(self.device).eval()
        self._double_cache: Dict[str, tuple] = {}

    def _compute_wt_geometry(self, pdb_path: Path, chain_id: str, resnums: List[int], seq: str):
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("wt", str(pdb_path))
        model = next(struct.get_models())
        chain = model[chain_id]

        # Compute SASA
        sr = ShrakeRupley(probe_radius=1.4, n_points=100)
        sr.compute(chain, level="R")

        L = len(resnums)
        ca_coords = np.zeros((L, 3), dtype=np.float64)
        rasa = np.zeros(L, dtype=np.float64)
        bfac = np.zeros(L, dtype=np.float64)
        polar_atoms: List[List[np.ndarray]] = [[] for _ in range(L)]
        heavy_atoms: List[np.ndarray] = [np.zeros((0, 3), dtype=np.float64) for _ in range(L)]
        all_polar_coords: List[Tuple[int, np.ndarray]] = []

        res_map = {}
        for res in chain.get_residues():
            if res.id[0] != " ":
                continue
            rnum = res.id[1]
            if rnum not in res_map and res.get_resname().strip() in AA3TO1:
                res_map[rnum] = res

        for i, rnum in enumerate(resnums):
            res = res_map.get(rnum)
            aa = seq[i]
            if res is None:
                continue
            if "CA" in res:
                ca_coords[i] = res["CA"].get_coord()
                bfac[i] = float(res["CA"].get_bfactor())
            sasa = float(getattr(res, "sasa", 0.0))
            rasa[i] = min(1.0, max(0.0, sasa / MAX_ASA.get(aa, 180.0)))
            h_coords = []
            for atom in res.get_atoms():
                aname = atom.get_name().strip()
                elem = (atom.element or aname[0]).upper()
                coord = atom.get_coord()
                if elem != "H" and not aname.startswith("H"):
                    h_coords.append(coord)
                if elem in ("N", "O", "S"):
                    all_polar_coords.append((i, coord))
                    if aname not in ("N", "CA", "C", "O"):
                        polar_atoms[i].append(coord)
            if h_coords:
                heavy_atoms[i] = np.stack(h_coords, axis=0)

        diff = ca_coords[:, None, :] - ca_coords[None, :, :]
        dmat = np.sqrt(np.sum(diff ** 2, axis=-1))

        # Exact pairwise minimum heavy-atom distance matrix for pairs with Ca-Ca <= 18 A
        heavy_dmat = np.full((L, L), 999.0, dtype=np.float64)
        np.fill_diagonal(heavy_dmat, 0.0)
        for i in range(L):
            ci = heavy_atoms[i]
            if ci.shape[0] == 0:
                continue
            cand_js = np.where((dmat[i] <= 18.0) & (np.arange(L) > i))[0]
            for j in cand_js:
                cj = heavy_atoms[j]
                if cj.shape[0] == 0:
                    continue
                md = float(np.min(np.sqrt(np.sum((ci[:, None, :] - cj[None, :, :]) ** 2, axis=-1))))
                heavy_dmat[i, j] = md
                heavy_dmat[j, i] = md

        # Contact number (Ca < 8 A, |i-j| > 2)
        seq_sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
        contact_num = np.sum((dmat < 8.0) & (seq_sep > 2), axis=1)

        # B-factor z-score
        b_std = float(np.std(bfac))
        bfactor_z = (bfac - float(np.mean(bfac))) / (b_std if b_std > 1e-6 else 1.0)

        # Buried polar H-bond / salt-bridge anchors:
        # buried (rASA < 0.25) polar residue whose sidechain N/O/S is within 3.5 A of any non-adjacent residue's N/O/S
        buried_anchor = np.zeros(L, dtype=bool)
        if all_polar_coords:
            all_idx = np.array([x[0] for x in all_polar_coords])
            all_xyz = np.stack([x[1] for x in all_polar_coords], axis=0)
            for i in range(L):
                if seq[i] in POLAR_AA and rasa[i] < 0.25 and polar_atoms[i]:
                    sc_xyz = np.stack(polar_atoms[i], axis=0)
                    dists = np.sqrt(np.sum((sc_xyz[:, None, :] - all_xyz[None, :, :]) ** 2, axis=-1))
                    non_adj = np.abs(all_idx - i) > 1
                    if np.any(dists[:, non_adj] < 3.5):
                        buried_anchor[i] = True

        return ca_coords, dmat, heavy_dmat, rasa, bfactor_z, buried_anchor, contact_num

    def _compute_proteinmpnn_llr(self, pdb_dict: dict, device: str) -> np.ndarray:
        """Compute zero-shot ProteinMPNN conditional log-likelihood ratio using masked decoding (averaged over 4 orders)."""
        from thermompnn.datasets.v2_datasets import tied_featurize_mut
        from thermompnn.datasets.dataset_utils import Mutation
        import torch.nn.functional as F

        pdb_copy = dict(pdb_dict)
        pdb_copy["mutation"] = Mutation([0], ["A"], ["A"], [0.0], "")
        batch = tied_featurize_mut([pdb_copy])
        X, S, mask, lengths, chain_M, chain_encoding_all, residue_idx = [
            b.to(device) if isinstance(b, torch.Tensor) else b for b in batch[:7]
        ]
        X = torch.nan_to_num(X, nan=0.0)
        mpnn = self.model_single.prot_mpnn

        # Proper masked scoring: run encoder once, then decode with random causal orders so position i never sees itself!
        with torch.no_grad():
            E, E_idx = mpnn.features(X, mask, residue_idx, chain_encoding_all)
            h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device)
            h_E = mpnn.W_e(E)
            from proteinmpnn.model_utils import gather_nodes, cat_neighbors_nodes
            mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
            mask_attend = mask.unsqueeze(-1) * mask_attend
            for layer in mpnn.encoder_layers:
                h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, mask_attend)

            h_S = mpnn.W_s(S)
            h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
            h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
            h_EXV_encoder = cat_neighbors_nodes(h_V_enc, h_EX_encoder, E_idx)

            L = X.shape[1]
            log_probs_acc = torch.zeros((L, 21), device=device)
            n_orders = 4
            gen = torch.Generator(device=device)
            gen.manual_seed(2026)
            for _ in range(n_orders):
                randn = torch.randn((1, L), generator=gen, device=device)
                decoding_order = torch.argsort(torch.abs(randn), dim=-1)
                perm_rev = F.one_hot(decoding_order, num_classes=L).float()
                order_mask_bw = torch.einsum(
                    "ij,biq,bjp->bqp",
                    1.0 - torch.triu(torch.ones((L, L), device=device)),
                    perm_rev,
                    perm_rev,
                )
                m_att = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
                m_1d = mask.view([1, L, 1, 1])
                mask_bw = m_1d * m_att
                mask_fw = m_1d * (1.0 - m_att)

                h_V = h_V_enc.clone()
                h_EXV_fw = mask_fw * h_EXV_encoder
                for layer in mpnn.decoder_layers:
                    h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
                    h_ESV = mask_bw * h_ESV + h_EXV_fw
                    h_V = layer(h_V, h_ESV, mask)
                logits = mpnn.W_out(h_V)
                lp = F.log_softmax(logits, dim=-1)[0]  # [L, 21]
                log_probs_acc += lp

            log_probs = (log_probs_acc / n_orders).cpu().numpy()  # [L, 21]
            wt_idx = S[0].cpu().numpy()
            llr = log_probs[:, :20] - log_probs[np.arange(L), wt_idx][:, None]
        return llr

    def build_context(self, pdb_id: str, pdb_path: Path, chain: str) -> ProteinContext:
        from thermompnn.ssm_utils import load_pdb
        from thermompnn.datasets.v2_datasets import tied_featurize_mut
        from thermompnn.datasets.dataset_utils import Mutation
        from thermompnn.model.v2_model import batched_index_select, _dist

        pdb_loaded = load_pdb(str(pdb_path), [chain])
        pdb = pdb_loaded[0] if isinstance(pdb_loaded, list) else pdb_loaded
        raw_resns = pdb[f"resn_list_{chain}"]
        raw_seq = pdb[f"seq_chain_{chain}"]

        # Filter to valid integer resnums with non-gap AA
        resnums: List[int] = []
        valid_indices: List[int] = []
        seq_chars: List[str] = []
        for idx, (rn, aa) in enumerate(zip(raw_resns, raw_seq)):
            if aa in AA20 and rn.lstrip("-").isdigit():
                resnums.append(int(rn))
                valid_indices.append(idx)
                seq_chars.append(aa)
        seq = "".join(seq_chars)

        # Single-point ThermoMPNN v2 pass
        pdb_copy = dict(pdb)
        pdb_copy["mutation"] = Mutation([0], ["A"], ["A"], [0.0], "")
        batch = tied_featurize_mut([pdb_copy])
        X, S, mask, lengths, chain_M, chain_encoding_all, residue_idx = [
            b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch[:7]
        ]
        X = torch.nan_to_num(X, nan=0.0)

        with torch.no_grad():
            all_mpnn_hid, mpnn_embed, _, _ = self.model_single.prot_mpnn(
                X, S, mask, chain_M, residue_idx, chain_encoding_all
            )
            hid = torch.cat(all_mpnn_hid[: self.cfg_single.model.num_final_layers], -1)
            hid = torch.squeeze(torch.cat([hid, mpnn_embed], -1), 0)
            hid = self.model_single.light_attention(torch.unsqueeze(hid, -1))
            ddg_full = self.model_single.ddg_out(hid)  # [L_raw, 21]
            S_sq = torch.squeeze(S)
            wt_ddg = batched_index_select(ddg_full, dim=-1, index=S_sq)
            ddg_full = (ddg_full - wt_ddg.expand(-1, 21)).cpu().numpy()[:, :20]

            # Cache double-mutant embeddings on GPU/CPU for fast pairwise queries
            all_hid_d, embed_d, _, edges_d = self.model_double.prot_mpnn(
                X, S, mask, chain_M, residue_idx, chain_encoding_all
            )
            hid_d = torch.cat(all_hid_d[: self.cfg_double.model.num_final_layers], -1)
            _, E_idx_d = _dist(X[:, :, 1, :], mask)

        self._double_cache[f"{pdb_id}_{chain}"] = (
            hid_d.detach(),
            embed_d.detach(),
            edges_d.detach(),
            E_idx_d.detach(),
            {r: raw_idx for r, raw_idx in zip(resnums, valid_indices)},
            raw_seq,
        )

        # ProteinMPNN LLR
        llr_full = self._compute_proteinmpnn_llr(pdb, self.device)

        # Subset to valid_indices
        single_ddg = ddg_full[valid_indices]
        mpnn_llr = llr_full[valid_indices]

        # WT geometry
        ca_coords, dmat, heavy_dmat, rasa, bfactor_z, buried_anchor, contact_num = self._compute_wt_geometry(
            pdb_path, chain, resnums, seq
        )

        # Assign structural microenvironment per residue
        microenv: List[str] = []
        for i in range(len(resnums)):
            if buried_anchor[i]:
                microenv.append("E0_BURIED_POLAR_ANCHOR")
            elif rasa[i] < 0.20:
                microenv.append("E1_CORE_PACKING")
            elif rasa[i] >= 0.38:
                microenv.append("E3_SURFACE_POLAR")
            elif bfactor_z[i] >= 0.40 or contact_num[i] <= 5:
                microenv.append("E2_LOOP_FLEXIBLE")
            else:
                microenv.append("E4_BOUNDARY_SHELL")

        return ProteinContext(
            pdb_id=pdb_id,
            chain=chain,
            pdb_path=pdb_path,
            resnums=resnums,
            resnum_to_idx={r: i for i, r in enumerate(resnums)},
            seq=seq,
            ca_coords=ca_coords,
            dmat=dmat,
            heavy_dmat=heavy_dmat,
            rasa=rasa,
            bfactor_z=bfactor_z,
            buried_hbond_anchor=buried_anchor,
            contact_num=contact_num,
            single_ddg=single_ddg,
            mpnn_llr=mpnn_llr,
            microenv=microenv,
        )

    def predict_doubles(
        self, pdb_id: str, chain: str, pairs: List[Tuple[str, str]], batch_size: int = 256
    ) -> np.ndarray:
        """Predict epistatic double-mutant ddG (neg = stabilizing) for a list of (mut1, mut2) pairs."""
        from thermompnn.model.v2_model import batched_index_select

        if not pairs:
            return np.array([], dtype=np.float64)

        hid_d, embed_d, edges_d, E_idx_d, rnum_to_raw, _ = self._double_cache[f"{pdb_id}_{chain}"]
        pos_list, mut_list = [], []
        for m1, m2 in pairs:
            p1, a1 = rnum_to_raw[int(m1[1:-1])], AA_TO_IDX[m1[-1]]
            p2, a2 = rnum_to_raw[int(m2[1:-1])], AA_TO_IDX[m2[-1]]
            pos_list.append([p1, p2])
            mut_list.append([a1, a2])

        pos_t = torch.tensor(pos_list, dtype=torch.long, device=self.device)
        mut_t = torch.tensor(mut_list, dtype=torch.long, device=self.device)

        preds = []
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                pos_b = pos_t[start : start + batch_size]
                mut_b = mut_t[start : start + batch_size]
                B = pos_b.shape[0]

                all_hid = hid_d.expand(B, -1, -1)
                mpnn_emb = embed_d.expand(B, -1, -1)
                edges_raw = edges_d.expand(B, -1, -1, -1)
                e_idx = E_idx_d.expand(B, -1, -1)

                mut_emb = torch.stack(
                    [self.model_double.prot_mpnn.W_s(mut_b[:, 0]), self.model_double.prot_mpnn.W_s(mut_b[:, 1])],
                    dim=-1,
                )

                edges = []
                for n_cur in (0, 1):
                    n_oth = 1 - n_cur
                    e_tmp = torch.squeeze(batched_index_select(edges_raw, 1, pos_b[:, n_cur : n_cur + 1]), 1)
                    ei_tmp = torch.squeeze(batched_index_select(e_idx, 1, pos_b[:, n_cur : n_cur + 1]), 1)
                    mp_oth = pos_b[:, n_oth : n_oth + 1].unsqueeze(-1).expand(-1, 1, ei_tmp.shape[-1])
                    a, _, c = torch.where(ei_tmp[:, None, :] == mp_oth)
                    edge = torch.zeros((B, e_tmp.shape[-1]), dtype=e_tmp.dtype, device=self.device)
                    edge[a, :] = e_tmp[a, c, :]
                    edges.append(edge)
                mpnn_edges = torch.stack(edges, dim=-1)

                final_embed = []
                for i in (0, 1):
                    cp = pos_b[:, i : i + 1]
                    g_s = torch.squeeze(
                        torch.gather(all_hid, 1, cp.unsqueeze(-1).expand(B, 1, all_hid.size(2))), 1
                    )
                    g_q = torch.squeeze(
                        torch.gather(mpnn_emb, 1, cp.unsqueeze(-1).expand(B, 1, mpnn_emb.size(2))), 1
                    )
                    if self.cfg_double.model.mutant_embedding:
                        g_q = g_q - mut_emb[:, :, i]
                    g_e = torch.cat([g_s, g_q], dim=-1)
                    if self.cfg_double.model.edges:
                        g_e = torch.cat([g_e, mpnn_edges[:, :, i]], dim=-1)
                    final_embed.append(g_e)

                fe = torch.stack(final_embed, dim=0)  # [2, B, D]
                fe = self.model_double.light_attention(fe)
                embAB = torch.cat((fe[0], fe[1]), dim=-1)
                embBA = torch.cat((fe[1], fe[0]), dim=-1)
                ddg = 0.5 * (self.model_double.ddg_out(embAB) + self.model_double.ddg_out(embBA))
                preds.append(ddg.squeeze(-1).cpu().numpy())

        return np.concatenate(preds, axis=0)


def mutation_surface_hydro_risk(ctx: ProteinContext, muts: List[str]) -> float:
    """Exposed hydrophobic increase risk (lower is better; 0 means no hydrophobic exposure added)."""
    total = 0.0
    for m in muts:
        idx = ctx.resnum_to_idx[int(m[1:-1])]
        wt, mt = m[0], m[-1]
        dkd = max(0.0, KD[mt] - KD[wt])
        total += float(ctx.rasa[idx]) * dkd
    return total


def mutation_mpnn_naturalness(ctx: ProteinContext, muts: List[str]) -> float:
    """Mean ProteinMPNN log-likelihood ratio across mutated sites (higher = more structurally natural)."""
    if not muts:
        return 0.0
    vals = []
    for m in muts:
        idx = ctx.resnum_to_idx[int(m[1:-1])]
        mt_idx = AA20.index(m[-1])
        vals.append(float(ctx.mpnn_llr[idx, mt_idx]))
    return float(np.mean(vals))


def mutation_additive_tmpnn_ddg(ctx: ProteinContext, muts: List[str]) -> float:
    """Sum of single-point ThermoMPNN v2 ddG (negative = stabilizing)."""
    total = 0.0
    for m in muts:
        idx = ctx.resnum_to_idx[int(m[1:-1])]
        mt_idx = AA20.index(m[-1])
        total += float(ctx.single_ddg[idx, mt_idx])
    return total


def mutation_min_ca_dist(ctx: ProteinContext, muts: List[str]) -> float:
    """Minimum pairwise Ca-Ca distance among mutated residues (999.0 if <2 mutations)."""
    if len(muts) < 2:
        return 999.0
    idxs = [ctx.resnum_to_idx[int(m[1:-1])] for m in muts]
    mn = 999.0
    for a in range(len(idxs)):
        for b in range(a + 1, len(idxs)):
            d = float(ctx.dmat[idxs[a], idxs[b]])
            if d < mn:
                mn = d
    return mn
