#!/usr/bin/env python3
# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""Reproducible builder for msbuddy formula_db_v1.0.msbdb and common_db_v1.0.msbdb.

Strictly enforces holdout and NIST23 isolation:
- Refuses any training input path or source_origin mentioning 'nist' or 'gnps_synthesis'.
- Loads exclusion sets from --exclude-json and --exclude-dirs (plus optional --exclude-mgf).
- Asserts 0 ik14 overlap between training inputs and all excluded splits.
- Asserts 0 formula overlap between training-derived DB additions and all excluded splits.

Usage example:
    python scripts/build_db_v1.py \
        --formula-csv <path/to/formulaDB_20230316.csv> \
        --base-common-db <path/to/common_db_v0.4.0.msbdb> \
        --train-dirs <path/to/msg_train_v23> <path/to/public_extra_train> \
        --exclude-json <path/to/master_exclusions_20261119.json> \
        --exclude-dirs <path/to/supp_dev> <path/to/supp_test> <path/to/msg_val_v23> <path/to/msg_test_v23> \
        --output-dir <path/to/output_dir>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from numba import njit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from msbuddy._database import load_database, write_database
from msbuddy.base import Adduct, Formula

# Element order matching msbuddy.utils.SUPPORTED_ELEMENTS:
# 0:C, 1:H, 2:Br, 3:Cl, 4:F, 5:I, 6:K, 7:N, 8:Na, 9:O, 10:P, 11:S
ELEM_NAMES = ('C', 'H', 'Br', 'Cl', 'F', 'I', 'K', 'N', 'Na', 'O', 'P', 'S')
ELEM_MASSES_F64 = np.array([
    12.0, 1.007825, 78.918336, 34.968853, 18.998403, 126.904473,
    38.963707, 14.003074, 22.989769, 15.994915, 30.973762, 31.972071,
], dtype=np.float64)
MASS_E_F64 = 0.00054858

# Bijective pack_common_key limits from msbuddy/_fast_db.py:
# [C, H, Br, Cl, F, I, K, N, Na, O, P, S]
PACK_KEY_MAX = np.array([127, 255, 31, 31, 63, 31, 15, 63, 15, 63, 15, 15], dtype=np.int64)
COMMON_FRAG_CAP_C = 30
COMMON_FRAG_CAP_H = 60
COMMON_LOSS_CAP_C = 24
COMMON_LOSS_CAP_H = 50

FORBIDDEN_SOURCE_TOKENS = ('nist', 'gnps_synthesis')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _check_path_allowed(path: Path, role: str) -> None:
    lowered = str(path).lower()
    for token in FORBIDDEN_SOURCE_TOKENS:
        if token in lowered:
            raise ValueError(
                f"Forbidden {role} path '{path}': contains '{token}'. "
                "NIST23 and gnps_synthesis inputs are strictly prohibited."
            )


def _formula_rows_valid_mask(arr: np.ndarray, require_salt_free: bool = True) -> np.ndarray:
    """Vectorized neutral formula chemical validity check (keeps O < 2*P rows)."""
    arr64 = arr.astype(np.int64, copy=False)
    nonneg = np.all(arr64 >= 0, axis=1)
    atoms = arr64.sum(axis=1)
    c = arr64[:, 0]
    h = arr64[:, 1]
    br = arr64[:, 2]
    cl = arr64[:, 3]
    f = arr64[:, 4]
    i = arr64[:, 5]
    k = arr64[:, 6]
    n = arr64[:, 7]
    na = arr64[:, 8]
    o = arr64[:, 9]
    p = arr64[:, 10]
    s = arr64[:, 11]

    dbe2 = 2 * c + 2 - (h + br + cl + f + i + k + na) + (n + p)
    senior_1_1 = 6 * s + 5 * p + 4 * c + 3 * n + 2 * o + h + br + cl + f + i + k + na
    valid = nonneg & (atoms > 0) & (dbe2 >= 0) & ((dbe2 % 2) == 0) & (senior_1_1 >= 2 * (atoms - 1))
    if require_salt_free:
        valid &= (k == 0) & (na == 0)
    return valid


def _arr_to_tuple_set(arr: np.ndarray) -> Set[Tuple[int, ...]]:
    return {tuple(int(x) for x in row) for row in arr}


def _parse_mgf_exclusions(mgf_path: Path) -> Tuple[Set[str], Set[Tuple[int, ...]]]:
    """Extract ik14 and neutral formula tuples from an exclusion MGF if present."""
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    ik14_set: Set[str] = set()
    formula_set: Set[Tuple[int, ...]] = set()
    with mgf_path.open('r', encoding='utf-8', errors='replace') as handle:
        for line in handle:
            s = line.strip()
            if s.startswith('INCHIKEY='):
                val = s.split('=', 1)[1].strip()
                if len(val) >= 14:
                    ik14_set.add(val[:14])
            elif s.startswith('CANONICALSMILES=') or s.startswith('SMILES='):
                smi = s.split('=', 1)[1].strip()
                if smi:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        ik = MolToInchiKey(mol)
                        if ik and len(ik) >= 14:
                            ik14_set.add(ik[:14])
            elif s.startswith('FORMULA='):
                fstr = s.split('=', 1)[1].strip()
                if fstr:
                    try:
                        formula_set.add(tuple(int(x) for x in Formula.from_string(fstr).array))
                    except Exception:
                        pass
    return ik14_set, formula_set


def load_exclusions(
    exclude_json: Optional[Path],
    exclude_dirs: Sequence[Path],
    exclude_mgf: Sequence[Path],
) -> Tuple[Set[str], Set[str], Set[Tuple[int, ...]], Set[Tuple[int, ...]], Dict[str, int]]:
    """Load holdout/validation ik14 and formula exclusions.

    Returns:
        (hard_exclude_ik14, all_exclude_ik14, exclude_formulas, supp_formulas, stats)
    """
    import pandas as pd

    hard_exclude_ik14: Set[str] = set()
    all_exclude_ik14: Set[str] = set()
    exclude_formulas: Set[Tuple[int, ...]] = set()
    supp_formulas: Set[Tuple[int, ...]] = set()
    stats: Dict[str, int] = {}

    if exclude_json is not None:
        with exclude_json.open('r', encoding='utf-8') as handle:
            data = json.load(handle)
        for key in ('msg_test_ik14', 'msg_val_ik14', 'zenodo_pfas_ik14'):
            vals = data.get(key, [])
            hard_exclude_ik14.update(str(v)[:14] for v in vals if v)
        for key in (
            'msg_test_ik14', 'msg_val_ik14', 'casmi2022_ik14',
            'zenodo_pfas_ik14', 'lcms4_ik14', 'union_excluded_ik14',
        ):
            vals = data.get(key, [])
            all_exclude_ik14.update(str(v)[:14] for v in vals if v)
        for fstr in data.get('zenodo_pfas_formulas', []):
            try:
                exclude_formulas.add(tuple(int(x) for x in Formula.from_string(str(fstr)).array))
            except Exception:
                pass
        stats['exclude_json_ik14'] = len(all_exclude_ik14)
        stats['hard_exclude_json_ik14'] = len(hard_exclude_ik14)

    for d in exclude_dirs:
        meta_path = d / 'metadata.parquet'
        elem_path = d / 'elem_counts.npy'
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing metadata.parquet in exclude dir: {d}")
        df = pd.read_parquet(meta_path, columns=['ik14'])
        dir_ik14 = {str(x)[:14] for x in df['ik14'].dropna().unique()}
        hard_exclude_ik14.update(dir_ik14)
        all_exclude_ik14.update(dir_ik14)

        if elem_path.is_file():
            ec = np.load(elem_path)
            ec_u = np.unique(ec, axis=0)
            fset = _arr_to_tuple_set(ec_u)
            exclude_formulas.update(fset)
            if 'supp_' in d.name:
                supp_formulas.update(fset)
            stats[f'exclude_dir_{d.name}_formulas'] = len(fset)
        stats[f'exclude_dir_{d.name}_ik14'] = len(dir_ik14)

    for mgf in exclude_mgf:
        ik, fset = _parse_mgf_exclusions(mgf)
        hard_exclude_ik14.update(ik)
        all_exclude_ik14.update(ik)
        exclude_formulas.update(fset)
        stats[f'exclude_mgf_{mgf.stem}_ik14'] = len(ik)
        stats[f'exclude_mgf_{mgf.stem}_formulas'] = len(fset)

    stats['total_hard_exclude_ik14'] = len(hard_exclude_ik14)
    stats['total_exclude_ik14'] = len(all_exclude_ik14)
    stats['total_exclude_formulas'] = len(exclude_formulas)
    stats['total_supp_formulas'] = len(supp_formulas)
    return hard_exclude_ik14, all_exclude_ik14, exclude_formulas, supp_formulas, stats


def generate_combinatorial_glycans(
    max_mass: float = 2500.0,
    max_c: int = 150,
    max_h: int = 300,
    max_n: int = 30,
    max_o: int = 50,
    max_p: int = 10,
    max_s: int = 10,
) -> np.ndarray:
    """Generate systematic valid combinatorial glycan formulas up to max_mass."""
    # [C, H, Br, Cl, F, I, K, N, Na, O, P, S]
    # Monosaccharide anhydro residues:
    # Hex (C6H10O5), HexNAc (C8H13NO5), dHex (C6H10O4), Pen (C5H8O4),
    # HexA (C6H8O6), Neu5Ac (C11H17NO8), Neu5Gc (C11H17NO9)
    # Plus reducing-end (+H2O or 0), SO3 (0..3), HPO3 (0..2), C2H2O (0..2)
    rows: List[Tuple[int, int, int, int, int, int, int, int, int, int, int, int]] = []
    masses = ELEM_MASSES_F64

    # Enumerate monosaccharide unit counts bounded by O <= max_o and mass <= max_mass
    for n_neu_gc in range(0, max_o // 9 + 1):
        for n_neu_ac in range(0, (max_o - 9 * n_neu_gc) // 8 + 1):
            o_rem_1 = max_o - 9 * n_neu_gc - 8 * n_neu_ac
            n_used_1 = n_neu_gc + n_neu_ac
            if n_used_1 > max_n:
                break
            for n_hexa in range(0, o_rem_1 // 6 + 1):
                o_rem_2 = o_rem_1 - 6 * n_hexa
                for n_hexnac in range(0, min(o_rem_2 // 5, max_n - n_used_1) + 1):
                    o_rem_3 = o_rem_2 - 5 * n_hexnac
                    for n_hex in range(0, o_rem_3 // 5 + 1):
                        o_rem_4 = o_rem_3 - 5 * n_hex
                        for n_dhex in range(0, o_rem_4 // 4 + 1):
                            o_rem_5 = o_rem_4 - 4 * n_dhex
                            for n_pen in range(0, o_rem_5 // 4 + 1):
                                total_units = (
                                    n_neu_gc + n_neu_ac + n_hexa + n_hexnac + n_hex + n_dhex + n_pen
                                )
                                if total_units == 0:
                                    continue
                                c0 = (
                                    11 * n_neu_gc + 11 * n_neu_ac + 6 * n_hexa + 8 * n_hexnac
                                    + 6 * n_hex + 6 * n_dhex + 5 * n_pen
                                )
                                if c0 > max_c:
                                    continue
                                h0 = (
                                    17 * n_neu_gc + 17 * n_neu_ac + 8 * n_hexa + 13 * n_hexnac
                                    + 10 * n_hex + 10 * n_dhex + 8 * n_pen
                                )
                                if h0 > max_h:
                                    continue
                                n0 = n_neu_gc + n_neu_ac + n_hexnac
                                o0 = (
                                    9 * n_neu_gc + 8 * n_neu_ac + 6 * n_hexa + 5 * n_hexnac
                                    + 5 * n_hex + 4 * n_dhex + 4 * n_pen
                                )
                                base_mass = (
                                    c0 * masses[0] + h0 * masses[1] + n0 * masses[7] + o0 * masses[9]
                                )
                                if base_mass > max_mass:
                                    continue
                                for add_h2o in (0, 1):
                                    for n_so3 in range(0, 4):
                                        if n_so3 > max_s:
                                            break
                                        for n_hpo3 in range(0, 3):
                                            if n_hpo3 > max_p:
                                                break
                                            for n_ac in range(0, 3):
                                                c = c0 + 2 * n_ac
                                                h = h0 + 2 * add_h2o + n_hpo3 + 2 * n_ac
                                                o = o0 + add_h2o + 3 * n_so3 + 3 * n_hpo3 + n_ac
                                                if c > max_c or h > max_h or o > max_o:
                                                    continue
                                                m = (
                                                    c * masses[0] + h * masses[1] + n0 * masses[7]
                                                    + o * masses[9] + n_hpo3 * masses[10] + n_so3 * masses[11]
                                                )
                                                if m <= max_mass:
                                                    rows.append((c, h, 0, 0, 0, 0, 0, n0, 0, o, n_hpo3, n_so3))
    if not rows:
        return np.empty((0, 12), dtype=np.int32)
    arr = np.unique(np.asarray(rows, dtype=np.int32), axis=0)
    return arr[_formula_rows_valid_mask(arr, require_salt_free=True)]


def generate_extended_pfas(
    max_mass: float = 2500.0,
    max_c: int = 150,
    max_f: int = 80,
) -> np.ndarray:
    """Generate comprehensive PFAS and polyfluorinated homologous series."""
    rows: List[List[int]] = []

    def add(c=0, h=0, br=0, cl=0, f=0, i=0, n=0, o=0, p=0, s=0):
        if 0 <= c <= max_c and h >= 0 and br >= 0 and cl >= 0 and 0 <= f <= max_f and i >= 0 and n >= 0 and o >= 0 and p >= 0 and s >= 0:
            rows.append([c, h, br, cl, f, i, 0, n, 0, o, p, s])

    # 1. PFCAs: C_n H F_{2n-1} O2
    for n in range(2, 26):
        add(c=n, h=1, f=2 * n - 1, o=2)
        # H-PFCA: C_n H2 F_{2n-2} O2
        add(c=n, h=2, f=2 * n - 2, o=2)
        # Unsaturated/cyclic PFCA: C_n H F_{2n-3} O2
        if n >= 3:
            add(c=n, h=1, f=2 * n - 3, o=2)
        # Diacids: C_n H2 F_{2n-4} O4
        if n >= 3:
            add(c=n, h=2, f=2 * n - 4, o=4)

    # 2. PFSAs: C_n H F_{2n+1} O3 S
    for n in range(1, 22):
        add(c=n, h=1, f=2 * n + 1, o=3, s=1)
        # H-PFSA: C_n H2 F_{2n} O3 S
        add(c=n, h=2, f=2 * n, o=3, s=1)
        # Cyclic/unsaturated PFSA: C_n H F_{2n-1} O3 S, C_n H F_{2n-3} O3 S
        if n >= 3:
            add(c=n, h=1, f=2 * n - 1, o=3, s=1)
        if n >= 4:
            add(c=n, h=1, f=2 * n - 3, o=3, s=1)
        # Cl-PFESA (e.g., F-53B C8HClF16O4S) and di-Cl-PFESA
        if n >= 2:
            add(c=n, h=1, cl=1, f=2 * n, o=4, s=1)
            add(c=n, h=1, cl=2, f=2 * n - 1, o=4, s=1)
            # PFECAs and ether sulfonates
            for m_o in range(3, 7):
                add(c=n, h=1, f=2 * n - 1, o=m_o)
                add(c=n, h=2, f=2 * n - 2, o=m_o)
                add(c=n, h=1, f=2 * n + 1, o=m_o, s=1)

    # HFPO oligomers: C_{3k} H F_{6k-1} O_{k+1}
    for k in range(1, 10):
        add(c=3 * k, h=1, f=6 * k - 1, o=k + 1)

    # 3. Fluorotelomer series (n:2 and n:1)
    for n in range(1, 20):
        # n:2 FTS: C_{n+2} H5 F_{2n+1} O3 S
        add(c=n + 2, h=5, f=2 * n + 1, o=3, s=1)
        # n:2 FTOH: C_{n+2} H5 F_{2n+1} O
        add(c=n + 2, h=5, f=2 * n + 1, o=1)
        # n:1 FTOH: C_{n+1} H3 F_{2n+1} O
        add(c=n + 1, h=3, f=2 * n + 1, o=1)
        # n:2 FTCA: C_{n+2} H3 F_{2n+1} O2
        add(c=n + 2, h=3, f=2 * n + 1, o=2)
        # n:2 FTUCA: C_{n+2} H2 F_{2n} O2
        add(c=n + 2, h=2, f=2 * n, o=2)
        # n:2 FTI & FTBr
        add(c=n + 2, h=4, f=2 * n + 1, i=1)
        add(c=n + 2, h=4, f=2 * n + 1, br=1)
        # Perfluoroalkyl iodides/bromides
        add(c=n, h=0, f=2 * n + 1, i=1)
        add(c=n, h=0, f=2 * n + 1, br=1)
        add(c=n, h=1, f=2 * n, i=1)
        add(c=n, h=1, f=2 * n, br=1)
        # n:2 monoPAP: C_{n+2} H6 F_{2n+1} O4 P
        add(c=n + 2, h=6, f=2 * n + 1, o=4, p=1)
        # n:2 diPAP: C_{2n+4} H9 F_{4n+2} O4 P
        add(c=2 * n + 4, h=9, f=4 * n + 2, o=4, p=1)
        # Mixed diPAP (m:2 / n:2)
        for m in range(1, n):
            add(c=m + n + 4, h=9, f=2 * m + 2 * n + 2, o=4, p=1)

    # 4. Sulfonamides / Sulfonamidoacetates / PFPAs / PFPiAs
    for n in range(1, 16):
        # FOSA: C_n H2 F_{2n+1} N O2 S
        add(c=n, h=2, f=2 * n + 1, n=1, o=2, s=1)
        # MeFOSA / EtFOSA
        add(c=n + 1, h=4, f=2 * n + 1, n=1, o=2, s=1)
        add(c=n + 2, h=6, f=2 * n + 1, n=1, o=2, s=1)
        # FOSAA / MeFOSAA / EtFOSAA
        add(c=n + 2, h=4, f=2 * n + 1, n=1, o=4, s=1)
        add(c=n + 3, h=6, f=2 * n + 1, n=1, o=4, s=1)
        add(c=n + 4, h=8, f=2 * n + 1, n=1, o=4, s=1)
        # PFPA: C_n H2 F_{2n+1} O3 P
        add(c=n, h=2, f=2 * n + 1, o=3, p=1)
        # PFPiA: (C_m F_{2m+1})(C_n F_{2n+1}) PO2H
        for m in range(1, 13):
            add(c=m + n, h=1, f=2 * m + 2 * n + 2, o=2, p=1)

    arr = np.unique(np.asarray(rows, dtype=np.int32), axis=0)
    masses = arr.astype(np.float64) @ ELEM_MASSES_F64
    arr = arr[masses <= max_mass]
    return arr[_formula_rows_valid_mask(arr, require_salt_free=True)]


def _read_formula_csv(csv_path: Path) -> np.ndarray:
    """Load 12-element neutral formulas from formulaDB_20230316.csv (b=se=si=k=na=0)."""
    import pandas as pd

    cols = ['c', 'h', 'br', 'cl', 'f', 'i', 'k', 'n', 'na', 'o', 'p', 's', 'b', 'se', 'si']
    dtypes = {col: np.int32 for col in cols}
    chunks: List[np.ndarray] = []
    for chunk in pd.read_csv(csv_path, usecols=cols, dtype=dtypes, chunksize=500_000):
        mask = (
            (chunk['b'] == 0) & (chunk['se'] == 0) & (chunk['si'] == 0)
            & (chunk['k'] == 0) & (chunk['na'] == 0)
        )
        if mask.any():
            sub = chunk.loc[mask, ['c', 'h', 'br', 'cl', 'f', 'i', 'k', 'n', 'na', 'o', 'p', 's']]
            chunks.append(sub.to_numpy(dtype=np.int32, copy=True))
    if not chunks:
        return np.empty((0, 12), dtype=np.int32)
    return np.vstack(chunks)


def build_formula_db(
    output_path: Path,
    formula_csv: Optional[Path],
    base_formula_db: Optional[Path],
    train_dirs: Sequence[Path],
    public_ms2: Sequence[Path],
    exclude_formulas: Set[Tuple[int, ...]],
    supp_formulas: Set[Tuple[int, ...]],
    block_rows: int,
) -> Dict[str, object]:
    """Build clean formula_db_v1.0.msbdb and verify zero leakage & zero invalid entries."""
    import pandas as pd

    base_arrays: List[np.ndarray] = []
    if formula_csv is not None:
        base_arrays.append(_read_formula_csv(formula_csv))
    if base_formula_db is not None:
        (_, bf, _), (_, hf, _) = load_database(base_formula_db)
        base_arrays.append(np.asarray(bf[:], dtype=np.int32))
        base_arrays.append(np.asarray(hf[:], dtype=np.int32))
    if not base_arrays:
        raise ValueError('Must provide --formula-csv and/or --base-formula-db when building formula DB.')

    base_raw = np.unique(np.vstack(base_arrays), axis=0)
    base_valid_mask = _formula_rows_valid_mask(base_raw, require_salt_free=True)
    base_purged_count = int((~base_valid_mask).sum())
    base_valid = base_raw[base_valid_mask]
    base_valid_set = _arr_to_tuple_set(base_valid)

    # Collect valid neutral formulas from training directories
    train_arrays: List[np.ndarray] = []
    for d in train_dirs:
        ec = np.load(d / 'elem_counts.npy').astype(np.int32)
        train_arrays.append(np.unique(ec, axis=0))
    for pq in public_ms2:
        df = pd.read_parquet(pq, columns=['formula'])
        parsed = []
        for fstr in df['formula'].dropna().unique():
            try:
                parsed.append(Formula.from_string(str(fstr)).array.astype(np.int32))
            except Exception:
                continue
        if parsed:
            train_arrays.append(np.unique(np.asarray(parsed, dtype=np.int32), axis=0))

    if train_arrays:
        train_raw = np.unique(np.vstack(train_arrays), axis=0)
        train_valid = train_raw[_formula_rows_valid_mask(train_raw, require_salt_free=True)]
        train_valid_set = _arr_to_tuple_set(train_valid)
    else:
        train_valid = np.empty((0, 12), dtype=np.int32)
        train_valid_set = set()

    # Zero-leakage assertions on training formulas & training-derived additions
    supp_train_overlap = train_valid_set & supp_formulas
    if supp_train_overlap:
        raise AssertionError(
            f"Holdout leakage detected: {len(supp_train_overlap)} training formulas overlap supp_dev/supp_test!"
        )
    added_from_train_set = train_valid_set - base_valid_set
    added_leak = added_from_train_set & exclude_formulas
    if added_leak:
        raise AssertionError(
            f"Holdout leakage detected: {len(added_leak)} training-derived DB additions overlap excluded splits!"
        )

    glycan_arr = generate_combinatorial_glycans(max_mass=2500.0)
    pfas_arr = generate_extended_pfas(max_mass=2500.0)

    glycan_set = _arr_to_tuple_set(glycan_arr)
    pfas_set = _arr_to_tuple_set(pfas_arr)

    combined = np.vstack([base_valid, train_valid, glycan_arr, pfas_arr])
    combined = np.unique(combined, axis=0).astype(np.int32)
    final_valid_mask = _formula_rows_valid_mask(combined, require_salt_free=True)
    if not np.all(final_valid_mask):
        raise AssertionError("Final formula table unexpectedly contains invalid rows.")

    is_halo = (combined[:, 2] + combined[:, 3] + combined[:, 4] + combined[:, 5]) > 0
    groups: Dict[str, np.ndarray] = {}
    group_stats: Dict[str, Dict[str, object]] = {}

    grid = np.arange(15000, dtype=np.float64) / 10.0
    for name, mask in (('basic', ~is_halo), ('halogen', is_halo)):
        sub = combined[mask].astype(np.int32, copy=False)
        masses = np.round(sub.astype(np.float64) @ ELEM_MASSES_F64, 6)
        keys = tuple(sub[:, col] for col in range(11, -1, -1)) + (masses,)
        order = np.lexsort(keys)
        sub_sorted = np.ascontiguousarray(sub[order], dtype=np.int32)
        masses_sorted = np.ascontiguousarray(masses[order], dtype=np.float64)
        idx = np.searchsorted(masses_sorted, grid, side='left').astype(np.int64)

        groups[f'{name}_mass'] = masses_sorted
        groups[f'{name}_formula'] = sub_sorted
        groups[f'{name}_index'] = idx
        group_stats[name] = {
            'rows': int(len(sub_sorted)),
            'min_mass': float(masses_sorted[0]) if len(masses_sorted) else None,
            'max_mass': float(masses_sorted[-1]) if len(masses_sorted) else None,
            'o_lt_2p_rows': int(((sub_sorted[:, 10] > 0) & (sub_sorted[:, 9] < 2 * sub_sorted[:, 10])).sum()),
            'max_elements': sub_sorted.max(axis=0).tolist() if len(sub_sorted) else [0] * 12,
        }

    write_database(output_path, groups, role='formula', block_rows=block_rows)

    # Independent reload verification
    (bm, bf, bi), (hm, hf, hi) = load_database(output_path)
    bf_arr = np.asarray(bf[:])
    hf_arr = np.asarray(hf[:])
    assert len(bm) == group_stats['basic']['rows']
    assert len(hm) == group_stats['halogen']['rows']
    assert len(bi) == 15000 and len(hi) == 15000
    assert np.all(_formula_rows_valid_mask(bf_arr, require_salt_free=True))
    assert np.all(_formula_rows_valid_mask(hf_arr, require_salt_free=True))
    assert np.all((bf_arr[:, 2] + bf_arr[:, 3] + bf_arr[:, 4] + bf_arr[:, 5]) == 0)
    assert np.all((hf_arr[:, 2] + hf_arr[:, 3] + hf_arr[:, 4] + hf_arr[:, 5]) > 0)

    return {
        'path': str(output_path.name),
        'sha256': sha256_file(output_path),
        'base_raw_unique': int(len(base_raw)),
        'base_purged_invalid_rows': base_purged_count,
        'base_valid_rows': int(len(base_valid)),
        'added_from_train': int(len(added_from_train_set)),
        'glycan_generated_total': int(len(glycan_set)),
        'glycan_added_new': int(len(glycan_set - base_valid_set)),
        'pfas_generated_total': int(len(pfas_set)),
        'pfas_added_new': int(len(pfas_set - base_valid_set - glycan_set)),
        'total_rows': int(len(combined)),
        'groups': group_stats,
        'zero_leakage_assertions': {
            'train_vs_supp_formula_overlap': 0,
            'train_additions_vs_excluded_formulas_overlap': 0,
        },
    }


@njit(cache=False, nogil=True)
def _dbe_12_f64(arr: np.ndarray) -> float:
    return (
        float(arr[0]) + 1.0
        - 0.5 * float(arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[8])
        + 0.5 * float(arr[7] + arr[10])
    )


@njit(cache=False, nogil=True)
def _valid_subformula_f64(fragment: np.ndarray, precursor: np.ndarray) -> bool:
    atoms = 0
    loss_atoms = 0
    for i in range(12):
        atoms += int(fragment[i])
        loss_atoms += int(precursor[i]) - int(fragment[i])
    if atoms <= 0 or loss_atoms <= 0:
        return False
    if (atoms == int(fragment[0]) or atoms == int(fragment[7]) or atoms == int(fragment[10])
            or loss_atoms == int(precursor[0]) - int(fragment[0])
            or loss_atoms == int(precursor[7]) - int(fragment[7])
            or loss_atoms == int(precursor[10]) - int(fragment[10])):
        return False
    dbe = _dbe_12_f64(fragment)
    if dbe < -0.5:
        return False
    valences = (
        6 * int(fragment[11]) + 5 * int(fragment[10]) + 4 * int(fragment[0])
        + 3 * int(fragment[7]) + 2 * int(fragment[9]) + int(fragment[1])
        + int(fragment[2]) + int(fragment[3]) + int(fragment[4]) + int(fragment[5])
        + int(fragment[6]) + int(fragment[8])
    )
    return valences >= 2 * (atoms - 1)


@njit(cache=False, nogil=True)
def _earlier_12(fragment: np.ndarray, previous: np.ndarray) -> bool:
    for j in range(11, -1, -1):
        if fragment[j] != previous[j]:
            return fragment[j] < previous[j]
    return False


@njit(cache=False, nogil=True)
def _closest_subformulas_f64(
    precursor: np.ndarray,
    targets: np.ndarray,
    tolerances: np.ndarray,
    charge: int,
    elem_masses: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact float64 closest subformula lookup with dbe >= -0.5."""
    count = len(targets)
    found = np.zeros(count, dtype=np.bool_)
    formulas = np.zeros((count, 12), dtype=np.int16)

    order = np.empty(11, dtype=np.int64)
    depth_count = 0
    for i in np.argsort(-elem_masses):
        if i != 1 and precursor[i] > 0:
            order[depth_count] = i
            depth_count += 1
    remaining = np.zeros(depth_count + 1, dtype=np.float64)
    for d in range(depth_count - 1, -1, -1):
        i = order[d]
        remaining[d] = remaining[d + 1] + elem_masses[i] * float(precursor[i])

    hydrogen_max = int(precursor[1])
    hydrogen_mass = elem_masses[1]
    electron = float(charge) * MASS_E_F64
    maximum_mass = remaining[0] + hydrogen_max * hydrogen_mass
    rounding_guard = max(1e-7, maximum_mass * 32.0 * 2.220446049250313e-16)

    for peak in range(count):
        target = float(targets[peak])
        tolerance = float(tolerances[peak])
        lower = target + electron - tolerance - rounding_guard
        upper = target + electron + tolerance + rounding_guard
        partial = np.zeros(depth_count + 1, dtype=np.float64)
        values = np.zeros(depth_count, dtype=np.int64)
        limits = np.zeros(depth_count, dtype=np.int64)
        fresh = np.ones(depth_count + 1, dtype=np.bool_)
        fragment = np.zeros(12, dtype=np.int16)
        best_error = np.inf
        depth = 0
        while depth >= 0:
            if depth == depth_count:
                h_min = max(0, int(math.ceil((lower - partial[depth]) / hydrogen_mass)))
                h_max = min(hydrogen_max, int(math.floor((upper - partial[depth]) / hydrogen_mass)))
                for h in range(h_min, h_max + 1):
                    fragment[1] = h
                    mass = 0.0
                    for j in range(12):
                        mass += float(fragment[j]) * elem_masses[j]
                    mass -= electron
                    err = abs(target - mass)
                    if err > tolerance or not _valid_subformula_f64(fragment, precursor):
                        continue
                    if err < best_error or (err == best_error and _earlier_12(fragment, formulas[peak])):
                        best_error = err
                        found[peak] = True
                        for j in range(12):
                            formulas[peak, j] = fragment[j]
                depth -= 1
                if depth >= 0:
                    values[depth] += 1
                continue

            element = order[depth]
            weight = elem_masses[element]
            if fresh[depth]:
                rest = remaining[depth + 1] + hydrogen_max * hydrogen_mass
                values[depth] = max(0, int(math.ceil((lower - partial[depth] - rest) / weight)))
                limits[depth] = min(int(precursor[element]), int(math.floor((upper - partial[depth]) / weight)))
                fresh[depth] = False
            if values[depth] > limits[depth]:
                fragment[element] = 0
                fresh[depth] = True
                depth -= 1
                if depth >= 0:
                    values[depth] += 1
                continue
            fragment[element] = values[depth]
            partial[depth + 1] = partial[depth] + float(values[depth]) * weight
            depth += 1
            fresh[depth] = True

    return found, formulas


@njit(cache=False, nogil=True)
def _pack_common_key_12(arr: np.ndarray) -> np.uint64:
    k = np.uint64(0)
    k |= np.uint64(arr[0] & 0x7F)
    k |= np.uint64(arr[1] & 0xFF) << np.uint64(7)
    k |= np.uint64(arr[2] & 0x1F) << np.uint64(15)
    k |= np.uint64(arr[3] & 0x1F) << np.uint64(20)
    k |= np.uint64(arr[4] & 0x3F) << np.uint64(25)
    k |= np.uint64(arr[5] & 0x1F) << np.uint64(31)
    k |= np.uint64(arr[6] & 0x0F) << np.uint64(36)
    k |= np.uint64(arr[7] & 0x3F) << np.uint64(40)
    k |= np.uint64(arr[8] & 0x0F) << np.uint64(46)
    k |= np.uint64(arr[9] & 0x3F) << np.uint64(50)
    k |= np.uint64(arr[10] & 0x0F) << np.uint64(56)
    k |= np.uint64(arr[11] & 0x0F) << np.uint64(60)
    return k


def _pack_key_py(arr: np.ndarray) -> int:
    a = [int(x) for x in arr]
    return int(
        (a[0] & 0x7F)
        | ((a[1] & 0xFF) << 7)
        | ((a[2] & 0x1F) << 15)
        | ((a[3] & 0x1F) << 20)
        | ((a[4] & 0x3F) << 25)
        | ((a[5] & 0x1F) << 31)
        | ((a[6] & 0x0F) << 36)
        | ((a[7] & 0x3F) << 40)
        | ((a[8] & 0x0F) << 46)
        | ((a[9] & 0x3F) << 50)
        | ((a[10] & 0x0F) << 56)
        | ((a[11] & 0x0F) << 60)
    )


def _unpack_keys_py(keys: np.ndarray) -> np.ndarray:
    k = np.asarray(keys, dtype=np.uint64)
    out = np.empty((len(k), 12), dtype=np.int32)
    out[:, 0] = (k & np.uint64(0x7F)).astype(np.int32)
    out[:, 1] = ((k >> np.uint64(7)) & np.uint64(0xFF)).astype(np.int32)
    out[:, 2] = ((k >> np.uint64(15)) & np.uint64(0x1F)).astype(np.int32)
    out[:, 3] = ((k >> np.uint64(20)) & np.uint64(0x1F)).astype(np.int32)
    out[:, 4] = ((k >> np.uint64(25)) & np.uint64(0x3F)).astype(np.int32)
    out[:, 5] = ((k >> np.uint64(31)) & np.uint64(0x1F)).astype(np.int32)
    out[:, 6] = ((k >> np.uint64(36)) & np.uint64(0x0F)).astype(np.int32)
    out[:, 7] = ((k >> np.uint64(40)) & np.uint64(0x3F)).astype(np.int32)
    out[:, 8] = ((k >> np.uint64(46)) & np.uint64(0x0F)).astype(np.int32)
    out[:, 9] = ((k >> np.uint64(50)) & np.uint64(0x3F)).astype(np.int32)
    out[:, 10] = ((k >> np.uint64(56)) & np.uint64(0x0F)).astype(np.int32)
    out[:, 11] = ((k >> np.uint64(60)) & np.uint64(0x0F)).astype(np.int32)
    return out


def _fits_common_bounds(arr: np.ndarray, cap_c: int, cap_h: int) -> bool:
    if arr[6] != 0 or arr[8] != 0:
        return False
    if int(arr.sum()) <= 0 or arr[0] > cap_c or arr[1] > cap_h:
        return False
    return bool(np.all(arr >= 0) and np.all(arr <= PACK_KEY_MAX))


@njit(cache=False, nogil=True)
def _fits_common_bounds_njit(arr: np.ndarray, cap_c: int, cap_h: int) -> bool:
    if arr[6] != 0 or arr[8] != 0:
        return False
    if arr[0] < 0 or arr[0] > cap_c or arr[0] > 127:
        return False
    if arr[1] < 0 or arr[1] > cap_h or arr[1] > 255:
        return False
    if arr[2] < 0 or arr[2] > 31 or arr[3] < 0 or arr[3] > 31:
        return False
    if arr[4] < 0 or arr[4] > 63 or arr[5] < 0 or arr[5] > 31:
        return False
    if arr[7] < 0 or arr[7] > 63 or arr[9] < 0 or arr[9] > 63:
        return False
    if arr[10] < 0 or arr[10] > 15 or arr[11] < 0 or arr[11] > 15:
        return False
    total = 0
    for j in range(12):
        total += int(arr[j])
    return total > 0


@njit(cache=False, nogil=True)
def _valid_common_fragment_njit(arr: np.ndarray) -> bool:
    """Single-molecule neutralized fragment must satisfy dbe >= 0 and SENIOR valence."""
    if _dbe_12_f64(arr) < 0.0:
        return False
    atoms = 0
    for j in range(12):
        atoms += int(arr[j])
    if atoms <= 0:
        return False
    valences = (
        6 * int(arr[11]) + 5 * int(arr[10]) + 4 * int(arr[0])
        + 3 * int(arr[7]) + 2 * int(arr[9]) + int(arr[1])
        + int(arr[2]) + int(arr[3]) + int(arr[4]) + int(arr[5])
        + int(arr[6]) + int(arr[8])
    )
    return valences >= 2 * (atoms - 1)


@njit(cache=False, nogil=True)
def _valid_common_loss_njit(arr: np.ndarray) -> bool:
    """Neutral loss must be dbe >= 0 or a valid integer-DBE multi-molecule loss."""
    dbe = _dbe_12_f64(arr)
    if dbe >= 0.0:
        return True
    if (dbe % 1.0) != 0.0 or arr[1] < 2:
        return False
    if arr[0] == 0 and arr[1] < (arr[2] + arr[3] + arr[4] + arr[5]):
        return False
    return True


def _valid_common_loss_py(arr: np.ndarray) -> bool:
    dbe = _dbe_12_f64(arr.astype(np.float64))
    if dbe >= 0.0:
        return True
    if (dbe % 1.0) != 0.0 or int(arr[1]) < 2:
        return False
    if int(arr[0]) == 0 and int(arr[1]) < int(arr[2] + arr[3] + arr[4] + arr[5]):
        return False
    return True


@njit(cache=False, nogil=True)
def _extract_batch_motifs_njit(
    start: int,
    end: int,
    elem_counts: np.ndarray,
    spec_net: np.ndarray,
    spec_charge: np.ndarray,
    spec_valid: np.ndarray,
    prec_mzs: np.ndarray,
    peak_mzs: np.ndarray,
    peak_ints: np.ndarray,
    peak_mask: np.ndarray,
    elem_masses: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Process spectra [start, end) and return deduplicated (spec_idx, motif_key) pairs."""
    n_spec = end - start
    max_pairs = n_spec * 64
    frag_specs = np.empty(max_pairs, dtype=np.int64)
    frag_keys = np.empty(max_pairs, dtype=np.uint64)
    nl_specs = np.empty(max_pairs, dtype=np.int64)
    nl_keys = np.empty(max_pairs, dtype=np.uint64)
    n_frag = 0
    n_nl = 0

    mzs_buf = np.empty(64, dtype=np.float64)
    tols_buf = np.empty(64, dtype=np.float64)
    p_ch = np.empty(12, dtype=np.int16)
    f_can = np.empty(12, dtype=np.int64)
    nl_can = np.empty(12, dtype=np.int64)
    seen_f = np.empty(64, dtype=np.uint64)
    seen_nl = np.empty(64, dtype=np.uint64)

    for s in range(start, end):
        if not spec_valid[s]:
            continue
        pmz = float(prec_mzs[s])
        if pmz <= 0.5:
            continue

        # Find max intensity among valid peaks
        max_int = 0.0
        for p in range(64):
            if peak_mask[s, p]:
                iv = float(peak_ints[s, p])
                if iv > max_int:
                    max_int = iv
        if max_int <= 0.0:
            continue
        int_thresh = 0.01 * max_int

        cnt = 0
        for p in range(64):
            if peak_mask[s, p]:
                mz = float(peak_mzs[s, p])
                iv = float(peak_ints[s, p])
                if 0.0 < mz < pmz - 0.5 and iv >= int_thresh:
                    mzs_buf[cnt] = mz
                    tols_buf[cnt] = max(0.005, mz * 10e-6)
                    cnt += 1
        if cnt == 0:
            continue

        ok = True
        for j in range(12):
            v = int(elem_counts[s, j]) + int(spec_net[s, j])
            if v < 0:
                ok = False
                break
            p_ch[j] = v
        if not ok:
            continue

        ch = int(spec_charge[s])
        pos_mode = ch > 0
        found, subforms = _closest_subformulas_f64(p_ch, mzs_buf[:cnt], tols_buf[:cnt], ch, elem_masses)

        n_sf = 0
        n_snl = 0
        for p in range(cnt):
            if not found[p]:
                continue
            # Canonicalize fragment: Na/K -> H, neutralize even-electron ion
            for j in range(12):
                f_can[j] = int(subforms[p, j])
                nl_can[j] = int(p_ch[j]) - int(subforms[p, j])
            f_can[1] += f_can[6] + f_can[8]
            f_can[6] = 0
            f_can[8] = 0
            fdbe = _dbe_12_f64(f_can)
            if (fdbe % 1.0) != 0.0:
                if pos_mode:
                    if f_can[1] > 0:
                        f_can[1] -= 1
                else:
                    f_can[1] += 1

            # Skip fragment if identical to intact neutral molecule (e.g., [M-H]- from [M+CH2O2-H]-)
            is_intact = True
            for j in range(12):
                if f_can[j] != int(elem_counts[s, j]):
                    is_intact = False
                    break
            if (not is_intact
                    and _fits_common_bounds_njit(f_can, COMMON_FRAG_CAP_C, COMMON_FRAG_CAP_H)
                    and _valid_common_fragment_njit(f_can)):
                fk = _pack_common_key_12(f_can)
                dup = False
                for q in range(n_sf):
                    if seen_f[q] == fk:
                        dup = True
                        break
                if not dup:
                    seen_f[n_sf] = fk
                    n_sf += 1
                    frag_specs[n_frag] = s
                    frag_keys[n_frag] = fk
                    n_frag += 1

            # Canonicalize neutral loss: Na/K -> H
            nl_can[1] += nl_can[6] + nl_can[8]
            nl_can[6] = 0
            nl_can[8] = 0
            if (_fits_common_bounds_njit(nl_can, COMMON_LOSS_CAP_C, COMMON_LOSS_CAP_H)
                    and _valid_common_loss_njit(nl_can)):
                nk = _pack_common_key_12(nl_can)
                dup = False
                for q in range(n_snl):
                    if seen_nl[q] == nk:
                        dup = True
                        break
                if not dup:
                    seen_nl[n_snl] = nk
                    n_snl += 1
                    nl_specs[n_nl] = s
                    nl_keys[n_nl] = nk
                    n_nl += 1

    return frag_specs[:n_frag], frag_keys[:n_frag], nl_specs[:n_nl], nl_keys[:n_nl]


CURATED_PFAS_MOTIFS = (
    # Perfluoroalkyl & fluorocarbon fragments / losses
    'CF3', 'CHF3', 'C2F5', 'C2HF5', 'C3F5', 'C3F7', 'C3HF7', 'C4F7', 'C4F9', 'C4HF9',
    'C5F9', 'C5F11', 'C5HF11', 'C6F11', 'C6F13', 'C6HF13', 'C7F13', 'C7F15', 'C7HF15',
    'C8F15', 'C8F17', 'C8HF17', 'CF2', 'C2F4', 'C3F6', 'C4F8', 'C5F10', 'C6F12',
    'C7F14', 'C8F16',
    # Carboxylate / ether / carbonyl fluoride / nitrile motifs
    'CF2O', 'CF3O', 'CHF3O', 'C2F3O2', 'C2HF3O2', 'C2F5O', 'C2HF5O', 'C3F5O2', 'C3HF5O2',
    'C3F7O', 'C3HF7O', 'C4F7O2', 'C4HF7O2', 'C6F11O3', 'C6HF11O3', 'CHFO2', 'CFN', 'COF2',
    # Inorganic fluoride & sulfonate / fluorosulfonate motifs
    'F', 'HF', 'SO2', 'SO3', 'H2O4S', 'HO3FS', 'CHF3O2S', 'CHF3O3S',
    'C2HF5O3S', 'C4HF9O3S', 'C6HF13O3S', 'C8HF17O3S', 'C2F5O3S', 'C4F9O3S', 'C6F13O3S',
    'C8F17O3S', 'HPO3', 'H3O4P',
)

CURATED_PFAS_LOSS_ONLY = ('H2F2', 'H3F3')

CURATED_GLYCAN_MOTIFS = (
    # Hex / Pen / dHex / HexA monomers and dehydrations
    'C6H10O5', 'C6H12O6', 'C6H8O4', 'C6H6O3', 'C6H4O2',
    'C5H8O4', 'C5H10O5', 'C5H6O3', 'C5H4O2',
    'C6H10O4', 'C6H12O5', 'C6H8O3',
    'C6H8O6', 'C6H10O7', 'C6H6O5',
    # HexNAc / Neu5Ac / Neu5Gc and cross-ring / dehydration products
    'C8H13NO5', 'C8H15NO6', 'C8H11NO4', 'C8H9NO3', 'C6H11NO4', 'C7H11NO4',
    'C11H17NO8', 'C11H19NO9', 'C11H15NO7', 'C11H13NO6',
    'C11H17NO9', 'C11H19NO10', 'C11H15NO8',
    # Oligosaccharide / cross-ring / common glycosidic modifications
    'C12H20O10', 'C12H22O11', 'C18H30O15', 'C14H23NO10', 'C16H26N2O10',
    'CH2O', 'C2H2O', 'C2H4O2', 'C3H6O3', 'C4H8O4',
    'H2O', 'SO3', 'H2O4S', 'HPO3', 'H3O4P',
)

CURATED_GLYCAN_LOSS_ONLY = ('H4O2', 'H6O3')


def _curated_keys(formulas: Iterable[str], cap_c: int, cap_h: int) -> Set[int]:
    keys: Set[int] = set()
    for fstr in formulas:
        arr = Formula.from_string(fstr).array.astype(np.int64)
        if _fits_common_bounds(arr, cap_c, cap_h):
            keys.add(_pack_key_py(arr))
    return keys


def build_common_db(
    output_path: Path,
    base_common_db: Optional[Path],
    train_dirs: Sequence[Path],
    public_ms2: Sequence[Path],
    hard_exclude_ik14: Set[str],
    exclude_ik14: Set[str],
    supp_formulas: Set[Tuple[int, ...]],
    min_molecules: float,
    workers: int,
    block_rows: int,
) -> Dict[str, object]:
    """Build polarity-independent weighted common_db_v1.0.msbdb."""
    import pandas as pd

    if not train_dirs and not public_ms2:
        raise ValueError('Must provide --train-dirs (or --public-ms2) when building common DB.')

    # Accumulate per-key weighted counts across all public training inputs
    frag_acc: Dict[int, List[float]] = {}  # key -> [pos_w, neg_w, pfas3_w, pfas7_w, gly_w]
    nl_acc: Dict[int, List[float]] = {}

    total_spectra = 0
    used_m1_spectra = 0
    filtered_excluded_spectra = 0
    pos_ik14_set: Set[str] = set()
    neg_ik14_set: Set[str] = set()
    pfas3_ik14_set: Set[str] = set()
    pfas7_ik14_set: Set[str] = set()
    gly_ik14_set: Set[str] = set()

    # Warm up Numba compilation before spawning threads
    _dummy_ec = np.zeros((1, 12), dtype=np.int16)
    _dummy_net = np.zeros((1, 12), dtype=np.int16)
    _dummy_ch = np.ones(1, dtype=np.int32)
    _dummy_v = np.zeros(1, dtype=np.bool_)
    _dummy_pm = np.zeros(1, dtype=np.float64)
    _dummy_mzs = np.zeros((1, 64), dtype=np.float32)
    _dummy_ints = np.zeros((1, 64), dtype=np.float32)
    _dummy_mask = np.zeros((1, 64), dtype=np.bool_)
    _extract_batch_motifs_njit(
        0, 1, _dummy_ec, _dummy_net, _dummy_ch, _dummy_v,
        _dummy_pm, _dummy_mzs, _dummy_ints, _dummy_mask, ELEM_MASSES_F64,
    )

    # Pre-pass across all train_dirs: verify zero leakage and compute global per-(ik14, stratum) counts
    dir_records = []
    global_pos_counts: Dict[str, int] = {}
    global_neg_counts: Dict[str, int] = {}
    global_pfas3_counts: Dict[str, int] = {}
    global_pfas7_counts: Dict[str, int] = {}
    global_gly_counts: Dict[str, int] = {}

    for d in train_dirs:
        meta = pd.read_parquet(
            d / 'metadata.parquet',
            columns=['source', 'source_origin', 'ik14', 'adduct', 'ion_mode'],
        )
        # Hard NIST23 / gnps_synthesis check on metadata columns
        for col in ('source', 'source_origin'):
            if col in meta.columns:
                vals = meta[col].dropna().astype(str).str.lower()
                for tok in FORBIDDEN_SOURCE_TOKENS:
                    if vals.str.contains(tok, regex=False).any():
                        raise AssertionError(
                            f"Forbidden '{tok}' entries found in {d}/metadata.parquet column '{col}'!"
                        )

        dir_ik14 = {str(x)[:14] for x in meta['ik14'].dropna().unique()}
        hard_leak = dir_ik14 & hard_exclude_ik14
        if hard_leak:
            raise AssertionError(
                f"Holdout leakage detected in {d}: {len(hard_leak)} ik14 overlap hard-excluded holdout splits!"
            )

        elem_counts = np.load(d / 'elem_counts.npy', mmap_mode='r')
        n_rows = len(meta)
        total_spectra += n_rows

        adduct_cache: Dict[Tuple[str, str], Tuple[int, int, np.ndarray]] = {}
        for add_str, mode_str in meta[['adduct', 'ion_mode']].drop_duplicates().itertuples(index=False):
            pos_mode = str(mode_str).lower().startswith('pos')
            ion = Adduct(str(add_str), pos_mode, report_invalid=False)
            adduct_cache[(str(add_str), str(mode_str))] = (
                int(ion.m),
                int(ion.charge),
                ion.net_formula.array.astype(np.int16),
            )

        spec_net = np.zeros((n_rows, 12), dtype=np.int16)
        spec_charge = np.zeros(n_rows, dtype=np.int32)
        spec_valid = np.zeros(n_rows, dtype=np.bool_)

        ik_np = meta['ik14'].astype(str).str[:14].to_numpy()
        add_arr = meta['adduct'].astype(str).to_numpy()
        mode_arr = meta['ion_mode'].astype(str).to_numpy()
        for idx_s in range(n_rows):
            if ik_np[idx_s] in exclude_ik14:
                filtered_excluded_spectra += 1
                continue
            m_val, ch_val, net_arr = adduct_cache[(add_arr[idx_s], mode_arr[idx_s])]
            if m_val == 1 and abs(ch_val) == 1:
                spec_valid[idx_s] = True
                spec_charge[idx_s] = ch_val
                spec_net[idx_s] = net_arr

        used_m1_spectra += int(spec_valid.sum())
        ec_i32 = np.asarray(elem_counts, dtype=np.int32)
        f_cnt = ec_i32[:, 4]
        halo_cnt = ec_i32[:, 2] + ec_i32[:, 3] + ec_i32[:, 4] + ec_i32[:, 5]
        is_pos = spec_valid & (spec_charge > 0)
        is_neg = spec_valid & (spec_charge < 0)
        is_pfas3 = spec_valid & (f_cnt >= 3)
        is_pfas7 = spec_valid & (f_cnt >= 7)
        is_gly = spec_valid & (halo_cnt == 0) & (ec_i32[:, 0] >= 6) & (ec_i32[:, 9] >= 5) & (
            ec_i32[:, 9].astype(np.float64) >= 0.45 * ec_i32[:, 0].astype(np.float64)
        )

        for mask, gdict, gset in (
            (is_pos, global_pos_counts, pos_ik14_set),
            (is_neg, global_neg_counts, neg_ik14_set),
            (is_pfas3, global_pfas3_counts, pfas3_ik14_set),
            (is_pfas7, global_pfas7_counts, pfas7_ik14_set),
            (is_gly, global_gly_counts, gly_ik14_set),
        ):
            vc = pd.Series(ik_np[mask]).value_counts()
            for k_ik, v_cnt in vc.items():
                gdict[k_ik] = gdict.get(k_ik, 0) + int(v_cnt)
                gset.add(k_ik)

        dir_records.append((d, n_rows, ik_np, spec_net, spec_charge, spec_valid, is_pos, is_neg, is_pfas3, is_pfas7, is_gly))

    for d, n_rows, ik_np, spec_net, spec_charge, spec_valid, is_pos, is_neg, is_pfas3, is_pfas7, is_gly in dir_records:
        elem_counts = np.load(d / 'elem_counts.npy', mmap_mode='r')
        prec_mzs = np.load(d / 'prec_mzs.npy', mmap_mode='r')
        peak_mzs = np.load(d / 'peak_mzs.npy', mmap_mode='r')
        peak_ints = np.load(d / 'peak_ints.npy', mmap_mode='r')
        peak_mask = np.load(d / 'peak_mask.npy', mmap_mode='r')

        w_pos_arr = np.zeros(n_rows, dtype=np.float64)
        w_neg_arr = np.zeros(n_rows, dtype=np.float64)
        w_pfas3_arr = np.zeros(n_rows, dtype=np.float64)
        w_pfas7_arr = np.zeros(n_rows, dtype=np.float64)
        w_gly_arr = np.zeros(n_rows, dtype=np.float64)

        for idx_s in np.flatnonzero(is_pos):
            w_pos_arr[idx_s] = 1.0 / float(global_pos_counts[ik_np[idx_s]])
        for idx_s in np.flatnonzero(is_neg):
            w_neg_arr[idx_s] = 1.0 / float(global_neg_counts[ik_np[idx_s]])
        for idx_s in np.flatnonzero(is_pfas3):
            w_pfas3_arr[idx_s] = 1.0 / float(global_pfas3_counts[ik_np[idx_s]])
        for idx_s in np.flatnonzero(is_pfas7):
            w_pfas7_arr[idx_s] = 1.0 / float(global_pfas7_counts[ik_np[idx_s]])
        for idx_s in np.flatnonzero(is_gly):
            w_gly_arr[idx_s] = 1.0 / float(global_gly_counts[ik_np[idx_s]])

        batch_size = 8192
        ranges = [(s, min(s + batch_size, n_rows)) for s in range(0, n_rows, batch_size)]

        def _run_chunk(rng: Tuple[int, int]):
            return _extract_batch_motifs_njit(
                rng[0], rng[1], elem_counts, spec_net, spec_charge, spec_valid,
                prec_mzs, peak_mzs, peak_ints, peak_mask, ELEM_MASSES_F64,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for f_specs, f_keys, nl_specs, nl_keys in pool.map(_run_chunk, ranges):
                for target_acc, sp_arr, key_arr in ((frag_acc, f_specs, f_keys), (nl_acc, nl_specs, nl_keys)):
                    if len(key_arr) == 0:
                        continue
                    order = np.argsort(key_arr, kind='mergesort')
                    sk = key_arr[order]
                    ss = sp_arr[order]
                    wp = w_pos_arr[ss]
                    wn = w_neg_arr[ss]
                    wp3 = w_pfas3_arr[ss]
                    wp7 = w_pfas7_arr[ss]
                    wg = w_gly_arr[ss]
                    splits = np.flatnonzero(sk[1:] != sk[:-1]) + 1
                    starts = np.concatenate(([0], splits))
                    ends = np.concatenate((splits, [len(sk)]))
                    for a, b in zip(starts, ends):
                        k_int = int(sk[a])
                        rec = target_acc.get(k_int)
                        if rec is None:
                            target_acc[k_int] = [
                                float(wp[a:b].sum()),
                                float(wn[a:b].sum()),
                                float(wp3[a:b].sum()),
                                float(wp7[a:b].sum()),
                                float(wg[a:b].sum()),
                            ]
                        else:
                            rec[0] += float(wp[a:b].sum())
                            rec[1] += float(wn[a:b].sum())
                            rec[2] += float(wp3[a:b].sum())
                            rec[3] += float(wp7[a:b].sum())
                            rec[4] += float(wg[a:b].sum())

    if public_ms2:
        for pq in public_ms2:
            df = pd.read_parquet(pq)
            for col in ('source', 'source_origin'):
                if col in df.columns:
                    vals = df[col].dropna().astype(str).str.lower()
                    for tok in FORBIDDEN_SOURCE_TOKENS:
                        if vals.str.contains(tok, regex=False).any():
                            raise AssertionError(
                                f"Forbidden '{tok}' entries found in {pq} column '{col}'!"
                            )
            if 'ik14' in df.columns:
                ik_leak = {str(x)[:14] for x in df['ik14'].dropna().unique()} & exclude_ik14
                if ik_leak:
                    raise AssertionError(f"Holdout leakage in {pq}: {len(ik_leak)} ik14 overlap!")
            n_rows = len(df)
            total_spectra += n_rows
            # Support optional standalone parquet with peaks list/mzs
            mzs_col = df['mzs'].to_list()
            ints_col = df['intensities'].to_list()
            ec_mat = np.vstack([Formula.from_string(str(s)).array.astype(np.int16) for s in df['formula']])
            spec_net = np.zeros((n_rows, 12), dtype=np.int16)
            spec_charge = np.zeros(n_rows, dtype=np.int32)
            spec_valid = np.zeros(n_rows, dtype=np.bool_)
            pmz_arr = df['precursor_mz'].to_numpy(dtype=np.float64)
            p_mzs = np.zeros((n_rows, 64), dtype=np.float32)
            p_ints = np.zeros((n_rows, 64), dtype=np.float32)
            p_mask = np.zeros((n_rows, 64), dtype=np.bool_)
            for idx_s in range(n_rows):
                ion = Adduct(str(df.iloc[idx_s]['adduct']), str(df.iloc[idx_s]['ion_mode']).lower().startswith('pos'), report_invalid=False)
                if ion.m == 1 and abs(ion.charge) == 1:
                    spec_valid[idx_s] = True
                    spec_charge[idx_s] = ion.charge
                    spec_net[idx_s] = ion.net_formula.array.astype(np.int16)
                mz_l = np.asarray(mzs_col[idx_s], dtype=np.float32)
                in_l = np.asarray(ints_col[idx_s], dtype=np.float32)
                if len(mz_l) > 64:
                    top = np.argsort(-in_l)[:64]
                    mz_l = mz_l[top]
                    in_l = in_l[top]
                k_len = len(mz_l)
                p_mzs[idx_s, :k_len] = mz_l
                p_ints[idx_s, :k_len] = in_l
                p_mask[idx_s, :k_len] = True

            used_m1_spectra += int(spec_valid.sum())
            ik_np = df['ik14'].astype(str).str[:14].to_numpy()
            pos_counts = pd.Series(ik_np[spec_valid & (spec_charge > 0)]).value_counts().to_dict()
            neg_counts = pd.Series(ik_np[spec_valid & (spec_charge < 0)]).value_counts().to_dict()
            pos_ik14_set.update(pos_counts.keys())
            neg_ik14_set.update(neg_counts.keys())
            w_pos_arr = np.array([1.0 / pos_counts[ik_np[i]] if spec_valid[i] and spec_charge[i] > 0 else 0.0 for i in range(n_rows)])
            w_neg_arr = np.array([1.0 / neg_counts[ik_np[i]] if spec_valid[i] and spec_charge[i] < 0 else 0.0 for i in range(n_rows)])
            f_cnt = ec_mat[:, 4]
            halo_cnt = ec_mat[:, 2] + ec_mat[:, 3] + ec_mat[:, 4] + ec_mat[:, 5]
            is_pfas3 = spec_valid & (f_cnt >= 3)
            is_pfas7 = spec_valid & (f_cnt >= 7)
            is_gly = spec_valid & (halo_cnt == 0) & (ec_mat[:, 0] >= 6) & (ec_mat[:, 9] >= 5) & (ec_mat[:, 9] >= 0.45 * ec_mat[:, 0])
            pfas3_counts = pd.Series(ik_np[is_pfas3]).value_counts().to_dict()
            pfas7_counts = pd.Series(ik_np[is_pfas7]).value_counts().to_dict()
            gly_counts = pd.Series(ik_np[is_gly]).value_counts().to_dict()
            pfas3_ik14_set.update(pfas3_counts.keys())
            pfas7_ik14_set.update(pfas7_counts.keys())
            gly_ik14_set.update(gly_counts.keys())
            w_pfas3_arr = np.array([1.0 / pfas3_counts[ik_np[i]] if is_pfas3[i] else 0.0 for i in range(n_rows)])
            w_pfas7_arr = np.array([1.0 / pfas7_counts[ik_np[i]] if is_pfas7[i] else 0.0 for i in range(n_rows)])
            w_gly_arr = np.array([1.0 / gly_counts[ik_np[i]] if is_gly[i] else 0.0 for i in range(n_rows)])
            f_specs, f_keys, nl_specs, nl_keys = _extract_batch_motifs_njit(
                0, n_rows, ec_mat, spec_net, spec_charge, spec_valid,
                pmz_arr, p_mzs, p_ints, p_mask, ELEM_MASSES_F64,
            )
            for target_acc, sp_arr, key_arr in ((frag_acc, f_specs, f_keys), (nl_acc, nl_specs, nl_keys)):
                for s_i, k_u in zip(sp_arr, key_arr):
                    k_int = int(k_u)
                    rec = target_acc.setdefault(k_int, [0.0, 0.0, 0.0, 0.0, 0.0])
                    rec[0] += float(w_pos_arr[s_i])
                    rec[1] += float(w_neg_arr[s_i])
                    rec[2] += float(w_pfas3_arr[s_i])
                    rec[3] += float(w_pfas7_arr[s_i])
                    rec[4] += float(w_gly_arr[s_i])

    n_pos_mols = max(len(pos_ik14_set), 1)
    n_neg_mols = max(len(neg_ik14_set), 1)
    n_pfas3_mols = max(len(pfas3_ik14_set), 1)
    n_pfas7_mols = max(len(pfas7_ik14_set), 1)
    n_gly_mols = max(len(gly_ik14_set), 1)

    # Load clean baseline entries from v0.4.0 common DB if supplied
    base_frag_keys: Set[int] = set()
    base_loss_keys: Set[int] = set()
    if base_common_db is not None:
        base_cl, base_cf = load_database(base_common_db)
        for row in np.unique(np.asarray(base_cf[:], dtype=np.int64), axis=0):
            if _fits_common_bounds(row, COMMON_FRAG_CAP_C, COMMON_FRAG_CAP_H):
                base_frag_keys.add(_pack_key_py(row))
        for row in np.unique(np.asarray(base_cl[:], dtype=np.int64), axis=0):
            if not _fits_common_bounds(row, COMMON_LOSS_CAP_C, COMMON_LOSS_CAP_H):
                continue
            if not _valid_common_loss_py(row):
                continue
            k_int = _pack_key_py(row)
            dbe = _dbe_12_f64(row.astype(np.float64))
            # Keep dbe >= 0 baseline rows or empirically supported multi-molecule NLs (H4O2, H2F2, H3F3, ...)
            rec = nl_acc.get(k_int)
            has_emp = rec is not None and ((rec[0] + rec[1]) >= min_molecules or rec[2] >= 2.0 or rec[4] >= 2.0)
            if dbe >= 0.0 or has_emp:
                base_loss_keys.add(k_int)

    curated_frag_pfas = _curated_keys(CURATED_PFAS_MOTIFS, COMMON_FRAG_CAP_C, COMMON_FRAG_CAP_H)
    curated_frag_gly = _curated_keys(CURATED_GLYCAN_MOTIFS, COMMON_FRAG_CAP_C, COMMON_FRAG_CAP_H)
    curated_loss_pfas = _curated_keys(CURATED_PFAS_MOTIFS + CURATED_PFAS_LOSS_ONLY, COMMON_LOSS_CAP_C, COMMON_LOSS_CAP_H)
    curated_loss_gly = _curated_keys(CURATED_GLYCAN_MOTIFS + CURATED_GLYCAN_LOSS_ONLY, COMMON_LOSS_CAP_C, COMMON_LOSS_CAP_H)

    def _select_and_weight(
        acc: Dict[int, List[float]],
        base_keys: Set[int],
        curated_keys: Set[int],
        max_global: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        # Score all observed keys
        global_cands: List[Tuple[float, int]] = []
        pfas_cands: List[Tuple[float, int]] = []
        gly_cands: List[Tuple[float, int]] = []
        eff_rates: Dict[int, float] = {}

        for k_int, (wp, wn, wp3, wp7, wg) in acc.items():
            pos_rate = wp / float(n_pos_mols)
            neg_rate = wn / float(n_neg_mols)
            bal_rate = 0.5 * pos_rate + 0.5 * neg_rate
            pfas_rate = max(wp3 / float(n_pfas3_mols), wp7 / float(n_pfas7_mols))
            gly_rate = wg / float(n_gly_mols)
            eff = max(bal_rate, 0.25 * pfas_rate, 0.25 * gly_rate)
            eff_rates[k_int] = eff

            if (wp + wn) >= min_molecules:
                global_cands.append((bal_rate, k_int))
            if wp3 >= 3.0 or wp7 >= 2.0:
                pfas_cands.append((pfas_rate, k_int))
            if wg >= 3.0:
                gly_cands.append((gly_rate, k_int))

        global_cands.sort(reverse=True)
        pfas_cands.sort(reverse=True)
        gly_cands.sort(reverse=True)

        selected_keys: Set[int] = set()
        selected_keys.update(k for _, k in global_cands[:max_global])
        selected_keys.update(k for _, k in pfas_cands[:500])
        selected_keys.update(k for _, k in gly_cands[:500])
        selected_keys.update(base_keys)
        selected_keys.update(curated_keys)

        # Assign positive effective rates with floor priors for curated/baseline entries
        curated_floor = 0.0025  # ~0.37 weight on log1p scale with 1e4 multiplier
        baseline_floor = 0.0005  # ~0.18 weight
        min_floor = 5.0 / float(max(n_pos_mols, n_neg_mols))

        final_rates: Dict[int, float] = {}
        for k_int in selected_keys:
            r = eff_rates.get(k_int, 0.0)
            if k_int in curated_keys:
                r = max(r, curated_floor)
            elif k_int in base_keys:
                r = max(r, baseline_floor)
            r = max(r, min_floor)
            final_rates[k_int] = r

        max_rate = max(final_rates.values()) if final_rates else 1.0
        scale = 1e4
        denom = math.log1p(max_rate * scale)

        keys_arr = np.array(sorted(final_rates.keys()), dtype=np.uint64)
        formulas = _unpack_keys_py(keys_arr)
        raw_weights = np.array(
            [math.log1p(final_rates[int(k)] * scale) / denom for k in keys_arr],
            dtype=np.float32,
        )
        raw_weights = np.clip(raw_weights, np.float32(1e-4), np.float32(1.0))

        # Sort lexicographically by (C, H, Br, Cl, F, I, K, N, Na, O, P, S)
        lex_keys = tuple(formulas[:, col] for col in range(11, -1, -1))
        order = np.lexsort(lex_keys)
        formulas_sorted = np.ascontiguousarray(formulas[order], dtype=np.int32)
        weights_sorted = np.ascontiguousarray(raw_weights[order], dtype=np.float32)

        stats = {
            'total_empirical_unique': len(acc),
            'selected_global': len(global_cands[:max_global]),
            'selected_pfas_stratum': len(pfas_cands[:500]),
            'selected_glycan_stratum': len(gly_cands[:500]),
            'baseline_kept': len(base_keys),
            'curated_count': len(curated_keys),
            'final_rows': len(formulas_sorted),
            'f_ge_3_rows': int((formulas_sorted[:, 4] >= 3).sum()),
            'c_eq_0_rows': int((formulas_sorted[:, 0] == 0).sum()),
            'weight_min': float(weights_sorted.min()) if len(weights_sorted) else 0.0,
            'weight_median': float(np.median(weights_sorted)) if len(weights_sorted) else 0.0,
            'weight_max': float(weights_sorted.max()) if len(weights_sorted) else 0.0,
        }
        return formulas_sorted, weights_sorted, stats

    cf_arr, cf_w, cf_stats = _select_and_weight(
        frag_acc, base_frag_keys, curated_frag_pfas | curated_frag_gly, max_global=12000,
    )
    cl_arr, cl_w, cl_stats = _select_and_weight(
        nl_acc, base_loss_keys, curated_loss_pfas | curated_loss_gly, max_global=16000,
    )

    arrays = {
        'common_loss': cl_arr,
        'common_fragment': cf_arr,
        'common_loss_weights': cl_w,
        'common_fragment_weights': cf_w,
    }
    write_database(output_path, arrays, role='common', block_rows=block_rows)

    # Independent roundtrip verification
    from msbuddy._database import load_common_database
    cl_chk, cf_chk, clw_chk, cfw_chk = load_common_database(output_path)
    assert np.array_equal(cl_chk, cl_arr) and np.array_equal(cf_chk, cf_arr)
    assert np.array_equal(clw_chk, cl_w) and np.array_equal(cfw_chk, cf_w)
    assert len(np.unique(cl_chk, axis=0)) == len(cl_chk)
    assert len(np.unique(cf_chk, axis=0)) == len(cf_chk)
    assert np.all(np.isfinite(clw_chk)) and np.all(clw_chk > 0)
    assert np.all(np.isfinite(cfw_chk)) and np.all(cfw_chk > 0)

    # Assert zero used ik14 overlap with any excluded set
    used_all_ik14 = pos_ik14_set | neg_ik14_set
    if used_all_ik14 & exclude_ik14:
        raise AssertionError("Used training ik14 leaked into excluded set!")

    return {
        'path': str(output_path.name),
        'sha256': sha256_file(output_path),
        'total_input_spectra': int(total_spectra),
        'filtered_excluded_spectra': int(filtered_excluded_spectra),
        'used_m1_spectra': int(used_m1_spectra),
        'unique_pos_ik14': int(len(pos_ik14_set)),
        'unique_neg_ik14': int(len(neg_ik14_set)),
        'unique_pfas3_ik14': int(len(pfas3_ik14_set)),
        'unique_pfas7_ik14': int(len(pfas7_ik14_set)),
        'unique_glycan_ik14': int(len(gly_ik14_set)),
        'common_fragment': cf_stats,
        'common_loss': cl_stats,
        'zero_leakage_assertions': {
            'nist_or_gnps_synthesis_spectra': 0,
            'used_train_vs_all_excluded_ik14_overlap': 0,
            'train_vs_hard_excluded_ik14_overlap': 0,
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build clean msbuddy formula_db and polarity-independent weighted common_db.',
    )
    parser.add_argument('--formula-csv', type=Path, default=None,
                        help='Optional path to formulaDB_20230316.csv.')
    parser.add_argument('--base-formula-db', type=Path, default=None,
                        help='Optional path to base formula_db_v0.4.0.msbdb.')
    parser.add_argument('--base-common-db', type=Path, default=None,
                        help='Optional path to base common_db_v0.4.0.msbdb.')
    parser.add_argument('--train-dirs', type=Path, nargs='*', default=[],
                        help='Public training directories (e.g. msg_train_v23 public_extra_train).')
    parser.add_argument('--public-ms2', type=Path, nargs='*', default=[],
                        help='Optional holdout-free public MS2 parquet files.')
    parser.add_argument('--exclude-json', type=Path, default=None,
                        help='Path to master_exclusions JSON file.')
    parser.add_argument('--exclude-dirs', type=Path, nargs='*', default=[],
                        help='Holdout/val split directories (e.g. supp_dev supp_test msg_val_v23 msg_test_v23).')
    parser.add_argument('--exclude-mgf', type=Path, nargs='*', default=[],
                        help='Optional holdout MGF files (e.g. zenodo_pfas/standard_challenge.mgf).')
    parser.add_argument('--output-dir', '--out-dir', dest='output_dir', type=Path, required=True,
                        help='Directory to write formula_db_<ver>.msbdb, common_db_<ver>.msbdb, and manifest.')
    parser.add_argument('--version', type=str, default='v1.0',
                        help='Database version tag (default: v1.0).')
    parser.add_argument('--block-rows', type=int, default=4096,
                        help='Database block size in rows (default: 4096).')
    parser.add_argument('--min-molecules', type=float, default=5.0,
                        help='Minimum molecule-normalized empirical count (default: 5.0).')
    parser.add_argument('--workers', type=int, default=16,
                        help='Number of worker threads for empirical MS2 extraction (default: 16).')
    parser.add_argument('--skip-formula-db', action='store_true',
                        help='Skip building formula_db.')
    parser.add_argument('--skip-common-db', action='store_true',
                        help='Skip building common_db.')
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    for p in args.train_dirs:
        _check_path_allowed(p, '--train-dirs')
    for p in args.public_ms2:
        _check_path_allowed(p, '--public-ms2')

    hard_exclude_ik14, exclude_ik14, exclude_formulas, supp_formulas, excl_stats = load_exclusions(
        args.exclude_json, args.exclude_dirs, args.exclude_mgf,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, object] = {
        'version': args.version,
        'built_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'exclusions': excl_stats,
        'train_inputs': [d.name for d in args.train_dirs] + [p.name for p in args.public_ms2],
    }

    if not args.skip_formula_db:
        fdb_path = args.output_dir / f'formula_db_{args.version}.msbdb'
        manifest['formula_db'] = build_formula_db(
            output_path=fdb_path,
            formula_csv=args.formula_csv,
            base_formula_db=args.base_formula_db,
            train_dirs=args.train_dirs,
            public_ms2=args.public_ms2,
            exclude_formulas=exclude_formulas,
            supp_formulas=supp_formulas,
            block_rows=args.block_rows,
        )

    if not args.skip_common_db:
        cdb_path = args.output_dir / f'common_db_{args.version}.msbdb'
        manifest['common_db'] = build_common_db(
            output_path=cdb_path,
            base_common_db=args.base_common_db,
            train_dirs=args.train_dirs,
            public_ms2=args.public_ms2,
            hard_exclude_ik14=hard_exclude_ik14,
            exclude_ik14=exclude_ik14,
            supp_formulas=supp_formulas,
            min_molecules=args.min_molecules,
            workers=max(1, args.workers),
            block_rows=args.block_rows,
        )

    manifest_path = args.output_dir / f'db_{args.version}_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
