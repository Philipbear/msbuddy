# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""Compiled Numba database search, bottom-up MS2 stitching, subformula evidence,
analytical MS1 isotope simulation, and exact-mass chemistry featurization for msbuddy 2.0.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from numba import njit

from msbuddy._subformula import closest_subformulas, top_m_subformulas_f64

# Element order matching msbuddy.utils.SUPPORTED_ELEMENTS:
# 0:C, 1:H, 2:Br, 3:Cl, 4:F, 5:I, 6:K, 7:N, 8:Na, 9:O, 10:P, 11:S
ELEM_MASSES_F64 = np.array([
    12.0, 1.007825, 78.918336, 34.968853, 18.998403, 126.904473,
    38.963707, 14.003074, 22.989769, 15.994915, 30.973762, 31.972071,
], dtype=np.float64)

MASS_H = 1.007825
MASS_E = 0.00054858
MASS_PROTON = 1.007276
NA_H_DELTA = 22.989769 - 1.007825
K_H_DELTA = 38.963707 - 1.007825

UNIVERSAL_DELTAS = np.array([
    18.010565,  # H2O
    17.026549,  # NH3
    27.994915,  # CO
    43.989830,  # CO2
    14.015650,  # CH2
    28.031300,  # C2H4
    20.006228,  # HF
    35.976678,  # HCl
    79.926161,  # HBr
    127.912297, # HI
    49.996806,  # CF2
    63.961901,  # SO2
    79.956816,  # SO3
    79.966331,  # HPO3
], dtype=np.float64)

HALIDE_NEUTRAL_MASSES = np.array([34.968853, 78.918336, 126.904473], dtype=np.float64)
OXYANION_NEUTRAL_MASSES = np.array([78.958507, 96.969072, 79.956816, 96.959553], dtype=np.float64)

QUERY_META_60_DIM = 60
MS1_FEAT_DIM = 12
MS2_V3_FEAT_DIM = 48
MS2_V21_DIM = 74
MS2_V21_FEATURE_NAMES = (
    'exp_cnt_pct', 'exp_int_pct',
    'db_f_cnt_pct', 'db_nl_cnt_pct', 'db_fnl_cnt_pct',
    'db_f_int_pct', 'db_nl_int_pct', 'db_fnl_int_pct',
    'cm_f_cnt_pct', 'cm_nl_cnt_pct', 'cm_fnl_cnt_pct',
    'cm_f_int_pct', 'cm_nl_int_pct', 'cm_fnl_int_pct',
    'sub_score', 'sub_cm_score', 'rad_frac',
    'w_dbe', 'w_h2c', 'w_err', 'w_nl_dbe_diff',
    'n_valid_peaks', 'sqrt_exp_cnt_pct', 'sqrt_exp_int_pct',
    'w_signed_ppm', 'w_med_ppm', 'w_std_ppm', 'tight_3ppm_int_pct',
    'idf_exp', 'disc_int', 'idf_db', 'idf_cm', 'idf_fit', 'best_disc',
    'dag_cm_int_sup', 'dag_chain_frac', 'dag_int_nest_frac',
    'frag_n_int_frac', 'frag_o_int_frac', 'frag_s_int_frac',
    'frag_halo_int_frac', 'frag_na_int_frac',
    'nl_n_int_frac', 'nl_o_int_frac', 'nl_s_int_frac', 'nl_halo_int_frac',
    'frag_n2c_diff', 'frag_o2c_diff',
    'dag_score_gain', 'dag_ambig_resolved_frac', 'dag_ambig_peak_frac',
    'w_cm_f_int_pct', 'w_cm_nl_int_pct', 'w_cm_fnl_int_pct',
    'w_cm_f_int_exp', 'w_cm_nl_int_exp',
    'w_cm_f_max', 'w_cm_nl_max',
    'w_sub_cm_score', 'w_dag_cm_int_sup',
    'multicharge_frag_zgt1_int_frac', 'dbe_minus_half_int_frac',
    'dimer_mono_match_flag', 'dimer_mono_int_frac',
    'dimer_submono_int_frac', 'dimer_supermono_int_frac', 'dimer_mono_dag_sup',
    'ms2_iso_ll_c13', 'ms2_iso_ll_cl37', 'ms2_iso_ll_br81', 'ms2_iso_ll_s34',
    'ms2_iso_ll_total', 'ms2_iso_match_int_frac', 'ms2_iso_window_open_feat',
)

ISO_DM_C13 = 1.003354835
ISO_DM_CL37 = 1.9970499
ISO_DM_BR81 = 1.9979535
ISO_DM_S34 = 1.9957960
ISO_DM_C13_2 = 2.00670967

_COMMON_KEY_BOUNDS = np.array([127, 255, 31, 31, 63, 31, 15, 63, 15, 63, 15, 15], dtype=np.int64)
_COMMON_KEY_SHIFTS = np.array([0, 7, 15, 20, 25, 31, 36, 40, 46, 50, 56, 60], dtype=np.uint64)


@njit(cache=True, nogil=True)
def _pack_formula_hash(arr: np.ndarray) -> Tuple[np.uint64, np.uint64]:
    """Bijective 128-bit key for any 12-element formula (counts 0..1023)."""
    lo = np.uint64(0)
    hi = np.uint64(0)
    for i in range(6):
        lo |= (np.uint64(arr[i]) & np.uint64(0x3FF)) << np.uint64(10 * i)
    for i in range(6):
        hi |= (np.uint64(arr[6 + i]) & np.uint64(0x3FF)) << np.uint64(10 * i)
    return lo, hi


@njit(cache=True, nogil=True)
def pack_common_key(arr: np.ndarray) -> np.uint64:
    """Exact 64-bit bijective packing for small common neutral losses."""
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


@njit(cache=True, nogil=True)
def common_nl_lookup_fast(arr: np.ndarray, sorted_keys: np.ndarray) -> bool:
    """O(log n) lookup for common neutral loss in sorted packed uint64 keys."""
    if len(sorted_keys) == 0:
        return False
    if (arr[0] < 0 or arr[0] > 127 or arr[1] < 0 or arr[1] > 255
            or arr[2] < 0 or arr[2] > 31 or arr[3] < 0 or arr[3] > 31
            or arr[4] < 0 or arr[4] > 63 or arr[5] < 0 or arr[5] > 31
            or arr[6] < 0 or arr[6] > 15 or arr[7] < 0 or arr[7] > 63
            or arr[8] < 0 or arr[8] > 15 or arr[9] < 0 or arr[9] > 63
            or arr[10] < 0 or arr[10] > 15 or arr[11] < 0 or arr[11] > 15):
        return False
    key = pack_common_key(arr)
    lo = 0
    hi = len(sorted_keys)
    while lo < hi:
        mid = (lo + hi) >> 1
        v = sorted_keys[mid]
        if v == key:
            return True
        if v < key:
            lo = mid + 1
        else:
            hi = mid
    return False


def _build_common_key_table(
    arr: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build sorted unique uint64 common keys and max-reduced float32 weights."""
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32)
    arr_i64 = np.asarray(arr, dtype=np.int64)
    if weights is None:
        w = np.ones(len(arr_i64), dtype=np.float32)
    else:
        w = np.ascontiguousarray(weights, dtype=np.float32)
    in_b = np.all((arr_i64 >= 0) & (arr_i64 <= _COMMON_KEY_BOUNDS[None, :]), axis=1)
    if not np.any(in_b):
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32)
    rows_u64 = arr_i64[in_b].astype(np.uint64)
    w_in = w[in_b]
    keys = np.zeros(len(rows_u64), dtype=np.uint64)
    for j in range(12):
        keys |= rows_u64[:, j] << _COMMON_KEY_SHIFTS[j]
    order = np.argsort(keys, kind='mergesort')
    sorted_keys = keys[order]
    sorted_w = w_in[order]
    first = np.empty(len(sorted_keys), dtype=bool)
    first[0] = True
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    first_idx = np.flatnonzero(first)
    unique_keys = np.ascontiguousarray(sorted_keys[first_idx], dtype=np.uint64)
    unique_weights = np.ascontiguousarray(np.maximum.reduceat(sorted_w, first_idx), dtype=np.float32)
    return unique_keys, unique_weights


@njit(cache=True, nogil=True)
def common_key_weight_lookup_fast(
    arr: np.ndarray,
    sorted_keys: np.ndarray,
    weights: np.ndarray,
) -> np.float32:
    """O(log n) lookup returning continuous log-frequency weight in (0, 1], or 0.0 if absent/OOB."""
    n = len(sorted_keys)
    if n == 0 or len(weights) != n:
        return np.float32(0.0)
    if (arr[0] < 0 or arr[0] > 127 or arr[1] < 0 or arr[1] > 255
            or arr[2] < 0 or arr[2] > 31 or arr[3] < 0 or arr[3] > 31
            or arr[4] < 0 or arr[4] > 63 or arr[5] < 0 or arr[5] > 31
            or arr[6] < 0 or arr[6] > 15 or arr[7] < 0 or arr[7] > 63
            or arr[8] < 0 or arr[8] > 15 or arr[9] < 0 or arr[9] > 63
            or arr[10] < 0 or arr[10] > 15 or arr[11] < 0 or arr[11] > 15):
        return np.float32(0.0)
    key = pack_common_key(arr)
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        v = sorted_keys[mid]
        if v == key:
            return np.float32(weights[mid])
        if v < key:
            lo = mid + 1
        else:
            hi = mid
    return np.float32(0.0)


@njit(cache=True, nogil=True)
def _dbe_12(arr: np.ndarray) -> float:
    return (
        float(arr[0]) + 1.0
        - 0.5 * float(arr[1] + arr[4] + arr[3] + arr[2] + arr[5] + arr[8] + arr[6])
        + 0.5 * float(arr[7] + arr[10])
    )


@njit(cache=True, nogil=True)
def _formula_valid_precursor(arr: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                             loss_arr: np.ndarray, has_loss: bool,
                             allow_low_op: bool = False) -> bool:
    atoms = 0
    for i in range(12):
        v = int(arr[i])
        if v < int(lower[i]) or v > int(upper[i]):
            return False
        if has_loss and v < int(loss_arr[i]):
            return False
        atoms += v
    if atoms <= 0:
        return False
    if not allow_low_op and arr[10] > 0 and arr[9] < 2 * arr[10]:
        return False
    dbe = _dbe_12(arr)
    if dbe < -0.5 or (dbe % 1.0) != 0.0:
        return False
    val = (
        6 * int(arr[11]) + 5 * int(arr[10]) + 4 * int(arr[0]) + 3 * int(arr[7])
        + 2 * int(arr[9]) + int(arr[1]) + int(arr[4]) + int(arr[3])
        + int(arr[2]) + int(arr[5]) + int(arr[8]) + int(arr[6])
    )
    return val >= 2 * (atoms - 1)


@njit(cache=True, nogil=True)
def _binsearch_window(masses: np.ndarray, index: np.ndarray, target: float, tol: float) -> Tuple[int, int]:
    """Return exact [lo, hi) row slice in sorted masses matching |m - target| <= tol."""
    n = len(masses)
    if n == 0 or target + tol < 0.0:
        return 0, 0
    s_bin = int(math.floor((target - tol) * 10.0))
    e_bin = int(math.floor((target + tol) * 10.0)) + 1
    n_idx = len(index)
    if n_idx == 0:
        lo_bound = 0
        hi_bound = n
    else:
        lo_bound = 0 if s_bin <= 0 else int(index[min(s_bin, n_idx - 1)])
        if e_bin <= 0:
            return 0, 0
        hi_bound = n if e_bin >= n_idx else int(index[e_bin])
    if lo_bound >= hi_bound:
        return 0, 0

    t_lo = target - tol
    t_hi = target + tol
    l = lo_bound
    r = hi_bound
    while l < r:
        mid = (l + r) >> 1
        if masses[mid] < t_lo:
            l = mid + 1
        else:
            r = mid
    start = l

    l = start
    r = hi_bound
    while l < r:
        mid = (l + r) >> 1
        if masses[mid] <= t_hi:
            l = mid + 1
        else:
            r = mid
    return start, l


@njit(cache=True, nogil=True)
def mass_exists_fast(masses: np.ndarray, index: np.ndarray, target: float, tol: float) -> bool:
    """Bit-exact mass-only existence check without decoding formula rows."""
    lo, hi = _binsearch_window(masses, index, target, tol)
    return hi > lo


@njit(cache=True, nogil=True)
def formula_exists_exact(
    forms: np.ndarray,
    masses: np.ndarray,
    index: np.ndarray,
    target_arr: np.ndarray,
    target_mass: float,
    tol: float,
) -> bool:
    """Exact 12-element row verification within the [lo, hi) mass window."""
    lo, hi = _binsearch_window(masses, index, target_mass, tol)
    for r in range(lo, hi):
        match = True
        for e in range(12):
            if int(forms[r, e]) != int(target_arr[e]):
                match = False
                break
        if match:
            return True
    return False


_EMPTY_FORM_I16 = np.empty((0, 12), dtype=np.int16)


@njit(cache=True, nogil=True)
def _query_fragnl_arrays(
    mass: float, fragment: bool, pos_mode: bool, na_contain: bool, k_contain: bool,
    mz_tol: float, ppm: bool, db_mode: int,
    b_mass: np.ndarray, b_form: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_form: np.ndarray, h_idx: np.ndarray,
):
    """Exact compiled equivalent of msbuddy.query.query_fragnl_mass returning sorted arrays."""
    mass_tol = mass * mz_tol / 1e6 if ppm else mz_tol
    ion_mode_int = 1 if pos_mode else -1

    win_db = np.empty(32, dtype=np.int8)
    win_lo = np.empty(32, dtype=np.int64)
    win_hi = np.empty(32, dtype=np.int64)
    win_rad = np.empty(32, dtype=np.int8)
    win_conv = np.empty(32, dtype=np.int8)
    n_win = 0
    total = 0

    n_db = 2 if db_mode > 0 else 1
    for conv_idx in range(3):
        if conv_idx == 1 and not na_contain:
            continue
        if conv_idx == 2 and not k_contain:
            continue
        cd = 0.0 if conv_idx == 0 else (NA_H_DELTA if conv_idx == 1 else K_H_DELTA)
        for rad in range(2):
            if fragment:
                if rad == 0:
                    tm = mass - cd - MASS_PROTON if pos_mode else mass - cd + MASS_PROTON
                else:
                    tm = mass - cd + MASS_E if pos_mode else mass - cd - MASS_E
            else:
                if rad == 0:
                    tm = mass - cd
                else:
                    tm = mass - cd - MASS_H if pos_mode else mass - cd + MASS_H
            for dbi in range(n_db):
                lo, hi = (_binsearch_window(b_mass, b_idx, tm, mass_tol)
                          if dbi == 0 else _binsearch_window(h_mass, h_idx, tm, mass_tol))
                if hi > lo:
                    win_db[n_win] = dbi
                    win_lo[n_win] = lo
                    win_hi[n_win] = hi
                    win_rad[n_win] = rad
                    win_conv[n_win] = conv_idx
                    n_win += 1
                    total += (hi - lo)

    out_arr = np.empty((total, 12), dtype=np.int16)
    out_mass = np.empty(total, dtype=np.float64)
    out_dbe = np.empty(total, dtype=np.float32)
    if total == 0:
        return out_arr, out_mass, out_dbe

    pos = 0
    for wi in range(n_win):
        dbi = win_db[wi]
        lo = win_lo[wi]
        hi = win_hi[wi]
        rad = win_rad[wi]
        ct = win_conv[wi]
        src_m = b_mass if dbi == 0 else h_mass
        src_f = b_form if dbi == 0 else h_form
        for r in range(lo, hi):
            for e in range(12):
                out_arr[pos, e] = np.int16(src_f[r, e])
            m0 = float(src_m[r])
            if fragment:
                if ct == 1:
                    out_arr[pos, 8] += 1
                    if rad == 1:
                        out_arr[pos, 1] -= 1
                        out_mass[pos] = m0 - ion_mode_int * MASS_E + NA_H_DELTA
                    else:
                        out_arr[pos, 1] = out_arr[pos, 1] - 1 + ion_mode_int
                        out_mass[pos] = m0 + ion_mode_int * MASS_PROTON + NA_H_DELTA
                elif ct == 2:
                    out_arr[pos, 6] += 1
                    if rad == 1:
                        out_arr[pos, 1] -= 1
                        out_mass[pos] = m0 - ion_mode_int * MASS_E + K_H_DELTA
                    else:
                        out_arr[pos, 1] = out_arr[pos, 1] - 1 + ion_mode_int
                        out_mass[pos] = m0 + ion_mode_int * MASS_PROTON + K_H_DELTA
                else:
                    if rad == 1:
                        out_mass[pos] = m0 - ion_mode_int * MASS_E
                    else:
                        out_arr[pos, 1] += ion_mode_int
                        out_mass[pos] = m0 + ion_mode_int * MASS_PROTON
            else:
                if ct == 1:
                    out_arr[pos, 8] += 1
                    if rad == 1:
                        out_arr[pos, 1] = out_arr[pos, 1] - 1 + ion_mode_int
                        out_mass[pos] = m0 + ion_mode_int * MASS_H + NA_H_DELTA
                    else:
                        out_arr[pos, 1] -= 1
                        out_mass[pos] = m0 + NA_H_DELTA
                elif ct == 2:
                    out_arr[pos, 6] += 1
                    if rad == 1:
                        out_arr[pos, 1] = out_arr[pos, 1] - 1 + ion_mode_int
                        out_mass[pos] = m0 + ion_mode_int * MASS_H + K_H_DELTA
                    else:
                        out_arr[pos, 1] -= 1
                        out_mass[pos] = m0 + K_H_DELTA
                else:
                    if rad == 1:
                        out_arr[pos, 1] += ion_mode_int
                        out_mass[pos] = m0 + ion_mode_int * MASS_H
                    else:
                        out_mass[pos] = m0
            out_dbe[pos] = np.float32(_dbe_12(out_arr[pos]))
            pos += 1

    order = np.argsort(out_mass)
    return out_arr[order], out_mass[order], out_dbe[order]


@njit(cache=True, nogil=True)
def generate_candidates_fast_numba(
    precursor_mz: float,
    ms2_mzs: np.ndarray,
    ms2_ints: np.ndarray,
    ppm: bool,
    ms1_tol: float,
    ms2_tol: float,
    adduct_net: np.ndarray,
    adduct_m: int,
    adduct_charge: int,
    adduct_net_mass: float,
    adduct_loss: np.ndarray,
    has_loss: bool,
    lower_limit: np.ndarray,
    upper_limit: np.ndarray,
    db_mode: int,
    b_mass: np.ndarray, b_form: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_form: np.ndarray, h_idx: np.ndarray,
):
    """Ultra-fast compiled candidate generation: precursor DB + binary-search MS2 stitching."""
    pos_mode = adduct_charge > 0
    abs_q = abs(adduct_charge)
    na_contain = adduct_net[8] > 0
    k_contain = adduct_net[6] > 0
    mz_tol_da = precursor_mz * ms1_tol / 1e6 if ppm else ms1_tol
    neutral_tol = mz_tol_da * float(abs_q) / float(adduct_m)
    target_neutral = (precursor_mz * float(abs_q) + float(adduct_charge) * MASS_E - adduct_net_mass) / float(adduct_m)

    cap = 512
    cand_arr = np.empty((cap, 12), dtype=np.int16)
    cand_lo = np.empty(cap, dtype=np.uint64)
    cand_hi = np.empty(cap, dtype=np.uint64)
    cand_db = np.zeros(cap, dtype=np.int8)
    cand_int = np.zeros(cap, dtype=np.float32)
    cand_last_pk = np.full(cap, -1, dtype=np.int32)
    n_cand = 0

    ht_size = 2048
    ht_mask = ht_size - 1
    ht_slot = np.full(ht_size, -1, dtype=np.int32)

    tmp_neutral = np.empty(12, dtype=np.int16)

    # 1. Precursor DB candidates
    n_db = 2 if db_mode > 0 else 1
    for dbi in range(n_db):
        lo, hi = (_binsearch_window(b_mass, b_idx, target_neutral, neutral_tol)
                  if dbi == 0 else _binsearch_window(h_mass, h_idx, target_neutral, neutral_tol))
        src_f = b_form if dbi == 0 else h_form
        for r in range(lo, hi):
            for e in range(12):
                tmp_neutral[e] = np.int16(src_f[r, e])
            if not _formula_valid_precursor(tmp_neutral, lower_limit, upper_limit, adduct_loss, has_loss, True):
                continue
            klo, khi = _pack_formula_hash(tmp_neutral)
            if (n_cand + 1) * 2 >= ht_size:
                ht_size *= 2
                ht_mask = ht_size - 1
                ht_slot = np.full(ht_size, -1, dtype=np.int32)
                for ci in range(n_cand):
                    hv = (cand_lo[ci] ^ (cand_hi[ci] * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(ht_mask)
                    s = np.int64(hv)
                    while ht_slot[s] != -1:
                        s = (s + 1) & ht_mask
                    ht_slot[s] = ci
            hv = (klo ^ (khi * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(ht_mask)
            s = np.int64(hv)
            found = -1
            while ht_slot[s] != -1:
                ci = ht_slot[s]
                if cand_lo[ci] == klo and cand_hi[ci] == khi:
                    found = ci
                    break
                s = (s + 1) & ht_mask
            if found == -1:
                if n_cand == cap:
                    cap *= 2
                    new_arr = np.empty((cap, 12), dtype=np.int16); new_arr[:n_cand] = cand_arr; cand_arr = new_arr
                    new_lo = np.empty(cap, dtype=np.uint64); new_lo[:n_cand] = cand_lo; cand_lo = new_lo
                    new_hi = np.empty(cap, dtype=np.uint64); new_hi[:n_cand] = cand_hi; cand_hi = new_hi
                    new_db = np.zeros(cap, dtype=np.int8); new_db[:n_cand] = cand_db; cand_db = new_db
                    new_int = np.zeros(cap, dtype=np.float32); new_int[:n_cand] = cand_int; cand_int = new_int
                    new_lp = np.full(cap, -1, dtype=np.int32); new_lp[:n_cand] = cand_last_pk; cand_last_pk = new_lp
                for e in range(12):
                    cand_arr[n_cand, e] = tmp_neutral[e]
                cand_lo[n_cand] = klo
                cand_hi[n_cand] = khi
                cand_db[n_cand] = 1
                cand_int[n_cand] = 0.0
                cand_last_pk[n_cand] = -1
                ht_slot[s] = n_cand
                n_cand += 1

    # 2. Bottom-up MS2 stitching via sorted binary search (supports |z| >= 1)
    n_peaks = len(ms2_mzs)
    if n_peaks > 0:
        sign_q = 1 if pos_mode else -1
        target_sum_1z = precursor_mz * float(abs_q) + float(adduct_charge - sign_q) * MASS_E
        prec_mz_tol_1z = mz_tol_da * float(abs_q)
        sum_int = 0.0
        for p in range(n_peaks):
            sum_int += float(ms2_ints[p])
        if sum_int <= 0.0:
            sum_int = 1.0

        for p in range(n_peaks):
            fmz = float(ms2_mzs[p])
            nl_mz = target_sum_1z - fmz
            if nl_mz <= 0.0:
                continue
            rel_int = float(ms2_ints[p]) / sum_int

            f_arr, f_mass, f_dbe = _query_fragnl_arrays(
                fmz, True, pos_mode, na_contain, k_contain, ms2_tol, ppm, db_mode,
                b_mass, b_form, b_idx, h_mass, h_form, h_idx,
            )
            if len(f_mass) == 0:
                continue
            l_arr, l_mass, l_dbe = _query_fragnl_arrays(
                nl_mz, False, pos_mode, na_contain, k_contain, ms2_tol, ppm, db_mode,
                b_mass, b_form, b_idx, h_mass, h_form, h_idx,
            )
            n_l = len(l_mass)
            if n_l == 0:
                continue

            for fi in range(len(f_mass)):
                fm = f_mass[fi]
                fd = f_dbe[fi]
                lo_t = target_sum_1z - prec_mz_tol_1z - fm
                hi_t = target_sum_1z + prec_mz_tol_1z - fm

                l = 0; r = n_l
                while l < r:
                    mid = (l + r) >> 1
                    if l_mass[mid] < lo_t:
                        l = mid + 1
                    else:
                        r = mid
                li_start = l

                for li in range(li_start, n_l):
                    if l_mass[li] > hi_t:
                        break
                    if (fd + l_dbe[li]) < -0.5:
                        continue
                    ok_div = True
                    for e in range(12):
                        v = int(f_arr[fi, e]) + int(l_arr[li, e]) - int(adduct_net[e])
                        if v < 0 or (v % adduct_m) != 0:
                            ok_div = False
                            break
                        tmp_neutral[e] = np.int16(v // adduct_m)
                    if not ok_div:
                        continue
                    if not _formula_valid_precursor(tmp_neutral, lower_limit, upper_limit, adduct_loss, has_loss, True):
                        continue

                    klo, khi = _pack_formula_hash(tmp_neutral)
                    if (n_cand + 1) * 2 >= ht_size:
                        ht_size *= 2
                        ht_mask = ht_size - 1
                        ht_slot = np.full(ht_size, -1, dtype=np.int32)
                        for ci in range(n_cand):
                            hv = (cand_lo[ci] ^ (cand_hi[ci] * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(ht_mask)
                            s = np.int64(hv)
                            while ht_slot[s] != -1:
                                s = (s + 1) & ht_mask
                            ht_slot[s] = ci
                    hv = (klo ^ (khi * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(ht_mask)
                    s = np.int64(hv)
                    found = -1
                    while ht_slot[s] != -1:
                        ci = ht_slot[s]
                        if cand_lo[ci] == klo and cand_hi[ci] == khi:
                            found = ci
                            break
                        s = (s + 1) & ht_mask
                    if found == -1:
                        if tmp_neutral[10] > 0 and tmp_neutral[9] < 2 * tmp_neutral[10]:
                            continue
                        if n_cand == cap:
                            cap *= 2
                            new_arr = np.empty((cap, 12), dtype=np.int16); new_arr[:n_cand] = cand_arr; cand_arr = new_arr
                            new_lo = np.empty(cap, dtype=np.uint64); new_lo[:n_cand] = cand_lo; cand_lo = new_lo
                            new_hi = np.empty(cap, dtype=np.uint64); new_hi[:n_cand] = cand_hi; cand_hi = new_hi
                            new_db = np.zeros(cap, dtype=np.int8); new_db[:n_cand] = cand_db; cand_db = new_db
                            new_int = np.zeros(cap, dtype=np.float32); new_int[:n_cand] = cand_int; cand_int = new_int
                            new_lp = np.full(cap, -1, dtype=np.int32); new_lp[:n_cand] = cand_last_pk; cand_last_pk = new_lp
                        for e in range(12):
                            cand_arr[n_cand, e] = tmp_neutral[e]
                        cand_lo[n_cand] = klo
                        cand_hi[n_cand] = khi
                        cand_db[n_cand] = 0
                        cand_int[n_cand] = np.float32(rel_int)
                        cand_last_pk[n_cand] = p
                        ht_slot[s] = n_cand
                        n_cand += 1
                    else:
                        if cand_last_pk[found] != p:
                            cand_int[found] = np.float32(float(cand_int[found]) + rel_int)
                            cand_last_pk[found] = p

    out_arr = cand_arr[:n_cand].copy()
    out_db = cand_db[:n_cand].copy()
    out_int = cand_int[:n_cand].copy()
    out_err = np.empty(n_cand, dtype=np.float32)
    for ci in range(n_cand):
        nm = 0.0
        for e in range(12):
            nm += float(out_arr[ci, e]) * ELEM_MASSES_F64[e]
        theo_mz = (nm * float(adduct_m) + adduct_net_mass - float(adduct_charge) * MASS_E) / float(abs_q)
        if ppm:
            out_err[ci] = np.float32((theo_mz - precursor_mz) / precursor_mz * 1e6)
        else:
            out_err[ci] = np.float32(theo_mz - precursor_mz)

    return out_arr, out_db, out_int, out_err


@njit(cache=True, nogil=True)
def _compute_ms2_evidence_fast_core(
    cand_neutral: np.ndarray,
    cand_charged: np.ndarray,
    peak_mzs: np.ndarray,
    peak_ints: np.ndarray,
    n_valid_peaks: int,
    adduct_charge: int,
    ppm: bool,
    ms2_tol: float,
    b_mass: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_idx: np.ndarray,
    common_loss_keys: np.ndarray,
    common_frag_db: np.ndarray,
    b_form: np.ndarray,
    h_form: np.ndarray,
    use_exact_form: bool,
):
    """Vectorized Numba Stage-2 subformula assignment + 24 MS2 evidence features + explanations."""
    K = cand_neutral.shape[0]
    N = peak_mzs.shape[0]
    ms2_feats = np.zeros((K, 24), dtype=np.float32)
    best_frags = np.zeros((K, N, 12), dtype=np.int16)
    best_found = np.zeros((K, N), dtype=np.bool_)

    if K == 0 or n_valid_peaks == 0:
        return ms2_feats, best_frags, best_found

    pos_mode = adduct_charge > 0
    targets = np.empty(n_valid_peaks, dtype=np.float32)
    tols = np.empty(n_valid_peaks, dtype=np.float32)
    total_int = 0.0
    for i in range(n_valid_peaks):
        targets[i] = np.float32(peak_mzs[i])
        tols[i] = np.float32(float(peak_mzs[i]) * ms2_tol * 1e-6 if ppm else ms2_tol)
        total_int += float(peak_ints[i])
    if total_int <= 0.0:
        total_int = 1.0

    tmp_f = np.empty(12, dtype=np.int16)
    tmp_nl = np.empty(12, dtype=np.int16)
    delta_arr = np.empty(12, dtype=np.int16)

    frag_q = 1 if pos_mode else -1
    for k in range(K):
        found, formulas, masses = closest_subformulas(
            cand_charged[k], targets, tols, targets, frag_q
        )
        n_exp = 0
        exp_int_sum = 0.0
        for i in range(n_valid_peaks):
            if found[i]:
                best_found[k, i] = True
                for e in range(12):
                    best_frags[k, i, e] = formulas[i, e]
                n_exp += 1
                exp_int_sum += float(peak_ints[i])

        if n_exp == 0:
            continue

        pre_dbe = _dbe_12(cand_neutral[k])
        pre_h2c = float(cand_neutral[k, 1]) / float(cand_neutral[k, 0]) if cand_neutral[k, 0] > 0 else 0.0

        db_f_cnt = 0; db_nl_cnt = 0; db_fnl_cnt = 0
        db_f_int = 0.0; db_nl_int = 0.0; db_fnl_int = 0.0
        cm_f_cnt = 0; cm_nl_cnt = 0; cm_fnl_cnt = 0
        cm_f_int = 0.0; cm_nl_int = 0.0; cm_fnl_int = 0.0
        rad_cnt = 0
        w_dbe = 0.0; w_h2c = 0.0; w_err = 0.0; w_nl_dbe_diff = 0.0

        exp_arrs = np.empty((n_exp, 12), dtype=np.int16)
        ei = 0
        for i in range(n_valid_peaks):
            if not found[i]:
                continue
            pint = float(peak_ints[i])
            norm_w = pint / exp_int_sum

            for e in range(12):
                tmp_f[e] = formulas[i, e]
                exp_arrs[ei, e] = formulas[i, e]
                tmp_nl[e] = cand_charged[k, e] - formulas[i, e]
            ei += 1

            fdbe = _dbe_12(tmp_f)
            if (fdbe % 1.0) == 0.0:
                rad_cnt += 1
            w_dbe += fdbe * norm_w
            fh2c = float(tmp_f[1]) / float(tmp_f[0]) if tmp_f[0] > 0 else pre_h2c
            w_h2c += fh2c * norm_w
            w_nl_dbe_diff += (fdbe - (pre_dbe - fdbe + 1.0)) * norm_w

            fmass = float(masses[i])
            raw_mz = float(peak_mzs[i])
            err_val = abs((fmass - raw_mz) / fmass * 1e6) if (ppm and fmass > 0.0) else abs(fmass - raw_mz)
            z_err = err_val / max(ms2_tol / 3.0, 1e-6)
            p_tail = math.erfc(z_err / 1.41421356237)
            lp = math.log(max(p_tail, 1e-12))
            if lp < -2.0:
                lp = -2.0
            w_err += lp * norm_w

            # Exact 12-element (or mass-only fallback) DB existence + common check for fragment
            f_halo = (tmp_f[2] + tmp_f[3] + tmp_f[4] + tmp_f[5]) > 0
            tmp_f[1] = tmp_f[1] + tmp_f[8] + tmp_f[6]
            tmp_f[8] = 0; tmp_f[6] = 0
            if (_dbe_12(tmp_f) % 1.0) != 0.0:
                if pos_mode:
                    if tmp_f[1] > 0:
                        tmp_f[1] = tmp_f[1] - 1
                else:
                    tmp_f[1] = tmp_f[1] + 1
            f_nm = 0.0
            for e in range(12):
                f_nm += float(tmp_f[e]) * ELEM_MASSES_F64[e]
            if use_exact_form:
                f_db = (formula_exists_exact(h_form, h_mass, h_idx, tmp_f, f_nm, 1e-4)
                        if f_halo else formula_exists_exact(b_form, b_mass, b_idx, tmp_f, f_nm, 1e-4))
            else:
                f_db = (mass_exists_fast(h_mass, h_idx, f_nm, 1e-4)
                        if f_halo else mass_exists_fast(b_mass, b_idx, f_nm, 1e-4))

            if tmp_f[0] == 0:
                f_cm = False
                for cf_i in range(common_frag_db.shape[0]):
                    if common_frag_db[cf_i, 0] > 0:
                        break
                    if common_frag_db[cf_i, 0] != 0:
                        continue
                    hd = int(common_frag_db[cf_i, 1]) - int(tmp_f[1])
                    if -1 <= hd <= 1:
                        eq_cf = True
                        for e in range(2, 12):
                            if common_frag_db[cf_i, e] != tmp_f[e]:
                                eq_cf = False
                                break
                        if eq_cf:
                            f_cm = True
                            break
                    elif hd > 1:
                        break
            else:
                f_cm = common_nl_lookup_fast(tmp_f, common_loss_keys)

            # Exact 12-element (or mass-only fallback) DB existence + common check for neutral loss
            nl_halo = (tmp_nl[2] + tmp_nl[3] + tmp_nl[4] + tmp_nl[5]) > 0
            tmp_nl[1] = tmp_nl[1] + tmp_nl[8] + tmp_nl[6]
            tmp_nl[8] = 0; tmp_nl[6] = 0
            nl_nm = 0.0
            for e in range(12):
                nl_nm += float(tmp_nl[e]) * ELEM_MASSES_F64[e]
            if use_exact_form:
                nl_db = (formula_exists_exact(h_form, h_mass, h_idx, tmp_nl, nl_nm, 1e-4)
                         if nl_halo else formula_exists_exact(b_form, b_mass, b_idx, tmp_nl, nl_nm, 1e-4))
            else:
                nl_db = (mass_exists_fast(h_mass, h_idx, nl_nm, 1e-4)
                         if nl_halo else mass_exists_fast(b_mass, b_idx, nl_nm, 1e-4))
            nl_cm = common_nl_lookup_fast(tmp_nl, common_loss_keys)

            if f_db:
                db_f_cnt += 1; db_f_int += pint
            if nl_db:
                db_nl_cnt += 1; db_nl_int += pint
            if f_db or nl_db:
                db_fnl_cnt += 1; db_fnl_int += pint
            if f_cm:
                cm_f_cnt += 1; cm_f_int += pint
            if nl_cm:
                cm_nl_cnt += 1; cm_nl_int += pint
            if f_cm or nl_cm:
                cm_fnl_cnt += 1; cm_fnl_int += pint

        sub_cnt = 0
        sub_cm_cnt = 0
        if n_exp > 1:
            for a in range(n_exp):
                for b in range(a + 1, n_exp):
                    all_ge = True
                    sum_non_c = 0
                    sum_non_n = 0
                    for e in range(12):
                        d = exp_arrs[b, e] - exp_arrs[a, e]
                        if d < 0:
                            all_ge = False
                            break
                        delta_arr[e] = d
                        if e != 0:
                            sum_non_c += d
                        if e != 7:
                            sum_non_n += d
                    if all_ge and sum_non_c > 0 and sum_non_n > 0:
                        sub_cnt += 1
                        if common_nl_lookup_fast(delta_arr, common_loss_keys):
                            sub_cm_cnt += 1
            denom = float(n_exp * (n_exp - 1))
            sub_score = 2.0 * sub_cnt / denom
            sub_cm_score = 2.0 * sub_cm_cnt / denom
        else:
            sub_score = 0.0
            sub_cm_score = 0.0

        inv_nv = 1.0 / float(n_valid_peaks)
        inv_ti = 1.0 / total_int
        exp_cnt_pct = float(n_exp) * inv_nv
        exp_int_pct = exp_int_sum * inv_ti

        ms2_feats[k, 0] = exp_cnt_pct
        ms2_feats[k, 1] = exp_int_pct
        ms2_feats[k, 2] = float(db_f_cnt) * inv_nv
        ms2_feats[k, 3] = float(db_nl_cnt) * inv_nv
        ms2_feats[k, 4] = float(db_fnl_cnt) * inv_nv
        ms2_feats[k, 5] = db_f_int * inv_ti
        ms2_feats[k, 6] = db_nl_int * inv_ti
        ms2_feats[k, 7] = db_fnl_int * inv_ti
        ms2_feats[k, 8] = float(cm_f_cnt) * inv_nv
        ms2_feats[k, 9] = float(cm_nl_cnt) * inv_nv
        ms2_feats[k, 10] = float(cm_fnl_cnt) * inv_nv
        ms2_feats[k, 11] = cm_f_int * inv_ti
        ms2_feats[k, 12] = cm_nl_int * inv_ti
        ms2_feats[k, 13] = cm_fnl_int * inv_ti
        ms2_feats[k, 14] = sub_score
        ms2_feats[k, 15] = sub_cm_score
        ms2_feats[k, 16] = float(rad_cnt) / float(n_exp)
        ms2_feats[k, 17] = w_dbe
        ms2_feats[k, 18] = w_h2c
        ms2_feats[k, 19] = w_err
        ms2_feats[k, 20] = w_nl_dbe_diff
        ms2_feats[k, 21] = float(n_valid_peaks)
        ms2_feats[k, 22] = math.sqrt(exp_cnt_pct)
        ms2_feats[k, 23] = math.sqrt(exp_int_pct)

    return ms2_feats, best_frags, best_found


def compute_ms2_evidence_fast(
    cand_neutral: np.ndarray,
    cand_charged: np.ndarray,
    peak_mzs: np.ndarray,
    peak_ints: np.ndarray,
    n_valid_peaks: int,
    adduct_charge: int,
    ppm: bool,
    ms2_tol: float,
    b_mass: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_idx: np.ndarray,
    common_loss_keys: np.ndarray,
    common_frag_db: np.ndarray,
    b_form: Optional[np.ndarray] = None,
    h_form: Optional[np.ndarray] = None,
):
    """Vectorized Numba Stage-2 subformula assignment + 24 MS2 evidence features + explanations."""
    use_exact = b_form is not None and h_form is not None
    b_form_arr = _EMPTY_FORM_I16 if b_form is None else b_form
    h_form_arr = _EMPTY_FORM_I16 if h_form is None else h_form
    return _compute_ms2_evidence_fast_core(
        cand_neutral, cand_charged, peak_mzs, peak_ints, n_valid_peaks,
        adduct_charge, ppm, ms2_tol,
        b_mass, b_idx, h_mass, h_idx,
        common_loss_keys, common_frag_db,
        b_form_arr, h_form_arr, use_exact,
    )


@njit(cache=True, nogil=True)
def _compute_ms2_evidence_fast_v3_core(
    cand_neutral: np.ndarray,     # (K, 12) int16
    cand_charged: np.ndarray,     # (K, 12) int16
    peak_mzs: np.ndarray,         # (N,) float32
    peak_ints: np.ndarray,        # (N,) float32
    n_valid_peaks: int,
    adduct_charge: int,
    ppm: bool,
    ms2_tol: float,
    b_mass: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_idx: np.ndarray,
    common_loss_keys: np.ndarray,
    common_frag_db: np.ndarray,
    b_form: np.ndarray,
    h_form: np.ndarray,
    use_exact_form: bool,
):
    """Compute 48 MS2 physics features + assigned fragment arrays for msbuddy 2.0 v3 (format_version=5).

    Cols 0..23 match compute_ms2_evidence_fast bit-for-bit; cols 24..47 append:
      24..27: MS1-MS2 internal self-recalibration (wmean/wmed/wstd signed ppm, tight <=3 ppm int)
      28..33: Pool-relative IDF discriminative peak explanation
      34..36: Fast O(M^2) subformula-nesting DAG (common-loss edge support, chain depth, weighted nesting)
      37..47: Assigned subformula & neutral-loss heteroatom / Na+ balance
    """
    K = cand_neutral.shape[0]
    ms2_feats = np.zeros((K, MS2_V3_FEAT_DIM), dtype=np.float32)
    best_frags = np.zeros((K, max(n_valid_peaks, 1), 12), dtype=np.int16)
    best_found = np.zeros((K, max(n_valid_peaks, 1)), dtype=np.bool_)

    if K == 0 or n_valid_peaks == 0:
        return ms2_feats, best_frags, best_found

    pos_mode = adduct_charge > 0
    targets = np.empty(n_valid_peaks, dtype=np.float32)
    tols = np.empty(n_valid_peaks, dtype=np.float32)
    total_int = 0.0
    for i in range(n_valid_peaks):
        targets[i] = np.float32(peak_mzs[i])
        tols[i] = np.float32(float(peak_mzs[i]) * ms2_tol * 1e-6 if ppm else ms2_tol)
        total_int += float(peak_ints[i])
    if total_int <= 0.0:
        total_int = 1.0

    k_found = np.zeros((K, n_valid_peaks), dtype=np.uint8)
    k_dbfnl = np.zeros((K, n_valid_peaks), dtype=np.uint8)
    k_cm = np.zeros((K, n_valid_peaks), dtype=np.uint8)
    k_fit = np.zeros((K, n_valid_peaks), dtype=np.float32)

    tmp_f = np.empty(12, dtype=np.int16)
    tmp_nl = np.empty(12, dtype=np.int16)
    delta_arr = np.empty(12, dtype=np.int16)

    frag_q = 1 if pos_mode else -1
    for k in range(K):
        found, formulas, masses = closest_subformulas(
            cand_charged[k], targets, tols, targets, frag_q
        )
        n_exp = 0
        exp_int_sum = 0.0
        for i in range(n_valid_peaks):
            if found[i]:
                best_found[k, i] = True
                for e in range(12):
                    best_frags[k, i, e] = formulas[i, e]
                n_exp += 1
                exp_int_sum += float(peak_ints[i])
                k_found[k, i] = 1

        if n_exp == 0:
            continue

        pre_dbe = _dbe_12(cand_neutral[k])
        pre_c = float(cand_neutral[k, 0])
        pre_h2c = float(cand_neutral[k, 1]) / pre_c if pre_c > 0.0 else 0.0
        pre_n2c = float(cand_neutral[k, 7]) / (pre_c + 1.0)
        pre_o2c = float(cand_neutral[k, 9]) / (pre_c + 1.0)

        db_f_cnt = 0; db_nl_cnt = 0; db_fnl_cnt = 0
        db_f_int = 0.0; db_nl_int = 0.0; db_fnl_int = 0.0
        cm_f_cnt = 0; cm_nl_cnt = 0; cm_fnl_cnt = 0
        cm_f_int = 0.0; cm_nl_int = 0.0; cm_fnl_int = 0.0
        rad_cnt = 0
        w_dbe = 0.0; w_h2c = 0.0; w_err = 0.0; w_nl_dbe_diff = 0.0

        w_signed_ppm = 0.0
        w_signed_ppm_sq = 0.0
        tight_3ppm_int = 0.0
        frag_n_int = 0.0; frag_o_int = 0.0; frag_s_int = 0.0; frag_halo_int = 0.0; frag_na_int = 0.0
        nl_n_int = 0.0; nl_o_int = 0.0; nl_s_int = 0.0; nl_halo_int = 0.0
        w_frag_n2c = 0.0; w_frag_o2c = 0.0

        exp_arrs = np.empty((n_exp, 12), dtype=np.int16)
        exp_ints_arr = np.empty(n_exp, dtype=np.float64)
        exp_sppm_arr = np.empty(n_exp, dtype=np.float64)
        ei = 0

        for i in range(n_valid_peaks):
            if not found[i]:
                continue
            pint = float(peak_ints[i])
            norm_w = pint / exp_int_sum

            for e in range(12):
                tmp_f[e] = formulas[i, e]
                exp_arrs[ei, e] = formulas[i, e]
                tmp_nl[e] = cand_charged[k, e] - formulas[i, e]

            if tmp_f[7] > 0:
                frag_n_int += pint
            if tmp_f[9] > 0:
                frag_o_int += pint
            if tmp_f[11] > 0:
                frag_s_int += pint
            if (tmp_f[2] + tmp_f[3] + tmp_f[4] + tmp_f[5]) > 0:
                frag_halo_int += pint
            if tmp_f[8] > 0:
                frag_na_int += pint

            if tmp_nl[7] > 0:
                nl_n_int += pint
            if tmp_nl[9] > 0:
                nl_o_int += pint
            if tmp_nl[11] > 0:
                nl_s_int += pint
            if (tmp_nl[2] + tmp_nl[3] + tmp_nl[4] + tmp_nl[5]) > 0:
                nl_halo_int += pint

            fc = float(tmp_f[0])
            w_frag_n2c += (float(tmp_f[7]) / (fc + 1.0)) * norm_w
            w_frag_o2c += (float(tmp_f[9]) / (fc + 1.0)) * norm_w

            fdbe = _dbe_12(tmp_f)
            if (fdbe % 1.0) == 0.0:
                rad_cnt += 1
            w_dbe += fdbe * norm_w
            fh2c = float(tmp_f[1]) / fc if fc > 0.0 else pre_h2c
            w_h2c += fh2c * norm_w
            w_nl_dbe_diff += (fdbe - (pre_dbe - fdbe + 1.0)) * norm_w

            fmass = float(masses[i])
            raw_mz = float(peak_mzs[i])
            sppm = ((raw_mz - fmass) / fmass * 1e6) if fmass > 0.0 else 0.0
            err_val = abs(sppm) if ppm else abs(raw_mz - fmass)
            if abs(sppm) <= 3.0:
                tight_3ppm_int += pint

            w_signed_ppm += sppm * norm_w
            w_signed_ppm_sq += (sppm * sppm) * norm_w
            exp_ints_arr[ei] = pint
            exp_sppm_arr[ei] = sppm
            ei += 1

            z_err = err_val / max(ms2_tol / 3.0, 1e-6)
            k_fit[k, i] = np.float32(math.exp(-0.5 * min(z_err * z_err, 16.0)))
            p_tail = math.erfc(z_err / 1.41421356237)
            lp = math.log(max(p_tail, 1e-12))
            if lp < -2.0:
                lp = -2.0
            w_err += lp * norm_w

            f_halo = (tmp_f[2] + tmp_f[3] + tmp_f[4] + tmp_f[5]) > 0
            tmp_f[1] = tmp_f[1] + tmp_f[8] + tmp_f[6]
            tmp_f[8] = 0; tmp_f[6] = 0
            if (_dbe_12(tmp_f) % 1.0) != 0.0:
                if pos_mode:
                    if tmp_f[1] > 0:
                        tmp_f[1] = tmp_f[1] - 1
                else:
                    tmp_f[1] = tmp_f[1] + 1
            f_nm = 0.0
            for e in range(12):
                f_nm += float(tmp_f[e]) * ELEM_MASSES_F64[e]
            if use_exact_form:
                f_db = (formula_exists_exact(h_form, h_mass, h_idx, tmp_f, f_nm, 1e-4)
                        if f_halo else formula_exists_exact(b_form, b_mass, b_idx, tmp_f, f_nm, 1e-4))
            else:
                f_db = (mass_exists_fast(h_mass, h_idx, f_nm, 1e-4)
                        if f_halo else mass_exists_fast(b_mass, b_idx, f_nm, 1e-4))

            if tmp_f[0] == 0:
                f_cm = False
                for cf_i in range(common_frag_db.shape[0]):
                    if common_frag_db[cf_i, 0] > 0:
                        break
                    if common_frag_db[cf_i, 0] != 0:
                        continue
                    hd = int(common_frag_db[cf_i, 1]) - int(tmp_f[1])
                    if -1 <= hd <= 1:
                        eq_cf = True
                        for e in range(2, 12):
                            if common_frag_db[cf_i, e] != tmp_f[e]:
                                eq_cf = False
                                break
                        if eq_cf:
                            f_cm = True
                            break
                    elif hd > 1:
                        break
            else:
                f_cm = common_nl_lookup_fast(tmp_f, common_loss_keys)

            nl_halo = (tmp_nl[2] + tmp_nl[3] + tmp_nl[4] + tmp_nl[5]) > 0
            tmp_nl[1] = tmp_nl[1] + tmp_nl[8] + tmp_nl[6]
            tmp_nl[8] = 0; tmp_nl[6] = 0
            nl_nm = 0.0
            for e in range(12):
                nl_nm += float(tmp_nl[e]) * ELEM_MASSES_F64[e]
            if use_exact_form:
                nl_db = (formula_exists_exact(h_form, h_mass, h_idx, tmp_nl, nl_nm, 1e-4)
                         if nl_halo else formula_exists_exact(b_form, b_mass, b_idx, tmp_nl, nl_nm, 1e-4))
            else:
                nl_db = (mass_exists_fast(h_mass, h_idx, nl_nm, 1e-4)
                         if nl_halo else mass_exists_fast(b_mass, b_idx, nl_nm, 1e-4))
            nl_cm = common_nl_lookup_fast(tmp_nl, common_loss_keys)

            if f_db:
                db_f_cnt += 1; db_f_int += pint
            if nl_db:
                db_nl_cnt += 1; db_nl_int += pint
            if f_db or nl_db:
                db_fnl_cnt += 1; db_fnl_int += pint
            if f_db and nl_db:
                k_dbfnl[k, i] = 1
            if f_cm:
                cm_f_cnt += 1; cm_f_int += pint
            if nl_cm:
                cm_nl_cnt += 1; cm_nl_int += pint
            if f_cm or nl_cm:
                cm_fnl_cnt += 1; cm_fnl_int += pint
                k_cm[k, i] = 1

        ord_p = np.arange(n_exp)
        for a in range(1, n_exp):
            key_idx = ord_p[a]
            key_val = exp_sppm_arr[key_idx]
            b = a - 1
            while b >= 0 and exp_sppm_arr[ord_p[b]] > key_val:
                ord_p[b + 1] = ord_p[b]
                b -= 1
            ord_p[b + 1] = key_idx
        half_w = 0.5 * exp_int_sum
        cum_w = 0.0
        w_med_ppm = w_signed_ppm
        for a in range(n_exp):
            cum_w += exp_ints_arr[ord_p[a]]
            if cum_w >= half_w:
                w_med_ppm = exp_sppm_arr[ord_p[a]]
                break
        w_std_ppm = math.sqrt(max(w_signed_ppm_sq - w_signed_ppm * w_signed_ppm, 0.0))

        sub_cnt = 0
        sub_cm_cnt = 0
        dag_int_nest = 0.0
        dag_int_pair_tot = 0.0
        has_cm_edge = np.zeros(n_exp, dtype=np.uint8)
        dp_depth = np.ones(n_exp, dtype=np.int16)
        max_chain = 1
        if n_exp > 1:
            for a in range(n_exp):
                ia = exp_ints_arr[a]
                for b in range(a + 1, n_exp):
                    w_ab = ia * exp_ints_arr[b]
                    dag_int_pair_tot += w_ab
                    all_ge = True
                    sum_non_c = 0
                    sum_non_n = 0
                    for e in range(12):
                        d = exp_arrs[b, e] - exp_arrs[a, e]
                        if d < 0:
                            all_ge = False
                            break
                        delta_arr[e] = d
                        if e != 0:
                            sum_non_c += d
                        if e != 7:
                            sum_non_n += d
                    if all_ge and sum_non_c > 0 and sum_non_n > 0:
                        sub_cnt += 1
                        dag_int_nest += w_ab
                        cand_d = dp_depth[a] + 1
                        if cand_d > dp_depth[b]:
                            dp_depth[b] = cand_d
                            if cand_d > max_chain:
                                max_chain = cand_d
                        if common_nl_lookup_fast(delta_arr, common_loss_keys):
                            sub_cm_cnt += 1
                            has_cm_edge[a] = 1
                            has_cm_edge[b] = 1
            denom = float(n_exp * (n_exp - 1))
            sub_score = 2.0 * sub_cnt / denom
            sub_cm_score = 2.0 * sub_cm_cnt / denom
            dag_int_nest_frac = dag_int_nest / max(dag_int_pair_tot, 1e-12)
            cm_edge_int = 0.0
            for a in range(n_exp):
                if has_cm_edge[a] == 1:
                    cm_edge_int += exp_ints_arr[a]
            dag_cm_int_sup = cm_edge_int / exp_int_sum
            dag_chain_frac = float(max_chain) / float(n_exp)
        else:
            sub_score = 0.0
            sub_cm_score = 0.0
            dag_int_nest_frac = 0.0
            dag_cm_int_sup = 0.0
            dag_chain_frac = 0.0

        inv_nv = 1.0 / float(n_valid_peaks)
        inv_ti = 1.0 / total_int
        inv_ei = 1.0 / exp_int_sum
        exp_cnt_pct = float(n_exp) * inv_nv
        exp_int_pct = exp_int_sum * inv_ti

        ms2_feats[k, 0] = exp_cnt_pct
        ms2_feats[k, 1] = exp_int_pct
        ms2_feats[k, 2] = float(db_f_cnt) * inv_nv
        ms2_feats[k, 3] = float(db_nl_cnt) * inv_nv
        ms2_feats[k, 4] = float(db_fnl_cnt) * inv_nv
        ms2_feats[k, 5] = db_f_int * inv_ti
        ms2_feats[k, 6] = db_nl_int * inv_ti
        ms2_feats[k, 7] = db_fnl_int * inv_ti
        ms2_feats[k, 8] = float(cm_f_cnt) * inv_nv
        ms2_feats[k, 9] = float(cm_nl_cnt) * inv_nv
        ms2_feats[k, 10] = float(cm_fnl_cnt) * inv_nv
        ms2_feats[k, 11] = cm_f_int * inv_ti
        ms2_feats[k, 12] = cm_nl_int * inv_ti
        ms2_feats[k, 13] = cm_fnl_int * inv_ti
        ms2_feats[k, 14] = sub_score
        ms2_feats[k, 15] = sub_cm_score
        ms2_feats[k, 16] = float(rad_cnt) / float(n_exp)
        ms2_feats[k, 17] = w_dbe
        ms2_feats[k, 18] = w_h2c
        ms2_feats[k, 19] = w_err
        ms2_feats[k, 20] = w_nl_dbe_diff
        ms2_feats[k, 21] = float(n_valid_peaks)
        ms2_feats[k, 22] = math.sqrt(exp_cnt_pct)
        ms2_feats[k, 23] = math.sqrt(exp_int_pct)

        ms2_feats[k, 24] = np.float32(max(-30.0, min(30.0, w_signed_ppm)))
        ms2_feats[k, 25] = np.float32(max(-30.0, min(30.0, w_med_ppm)))
        ms2_feats[k, 26] = np.float32(min(30.0, w_std_ppm))
        ms2_feats[k, 27] = np.float32(tight_3ppm_int * inv_ti)

        ms2_feats[k, 34] = np.float32(dag_cm_int_sup)
        ms2_feats[k, 35] = np.float32(dag_chain_frac)
        ms2_feats[k, 36] = np.float32(dag_int_nest_frac)

        ms2_feats[k, 37] = np.float32(frag_n_int * inv_ei)
        ms2_feats[k, 38] = np.float32(frag_o_int * inv_ei)
        ms2_feats[k, 39] = np.float32(frag_s_int * inv_ei)
        ms2_feats[k, 40] = np.float32(frag_halo_int * inv_ei)
        ms2_feats[k, 41] = np.float32(frag_na_int * inv_ei)
        ms2_feats[k, 42] = np.float32(nl_n_int * inv_ei)
        ms2_feats[k, 43] = np.float32(nl_o_int * inv_ei)
        ms2_feats[k, 44] = np.float32(nl_s_int * inv_ei)
        ms2_feats[k, 45] = np.float32(nl_halo_int * inv_ei)
        ms2_feats[k, 46] = np.float32(w_frag_n2c - pre_n2c)
        ms2_feats[k, 47] = np.float32(w_frag_o2c - pre_o2c)

    inv_K = 1.0 / float(K)
    idf_exp = np.empty(n_valid_peaks, dtype=np.float64)
    idf_db = np.empty(n_valid_peaks, dtype=np.float64)
    idf_cm = np.empty(n_valid_peaks, dtype=np.float64)
    is_disc = np.zeros(n_valid_peaks, dtype=np.uint8)
    tot_w_idf_exp = 0.0; tot_w_idf_db = 0.0; tot_w_idf_cm = 0.0; tot_w_disc = 0.0
    for i in range(n_valid_peaks):
        c_f = 0; c_d = 0; c_c = 0
        for k in range(K):
            c_f += k_found[k, i]
            c_d += k_dbfnl[k, i]
            c_c += k_cm[k, i]
        df_f = float(c_f) * inv_K
        df_d = float(c_d) * inv_K
        df_c = float(c_c) * inv_K
        ie = -math.log(max(df_f, inv_K))
        idb = -math.log(max(df_d, inv_K))
        icm = -math.log(max(df_c, inv_K))
        idf_exp[i] = ie; idf_db[i] = idb; idf_cm[i] = icm
        pint = float(peak_ints[i])
        tot_w_idf_exp += pint * ie
        tot_w_idf_db += pint * idb
        tot_w_idf_cm += pint * icm
        if df_f > 0.0 and df_f <= 0.45:
            is_disc[i] = 1
            tot_w_disc += pint

    for k in range(K):
        s_ie = 0.0; s_idb = 0.0; s_icm = 0.0; s_disc = 0.0; s_fit_idf = 0.0; best_disc = 0.0
        for i in range(n_valid_peaks):
            pint = float(peak_ints[i])
            if k_found[k, i] == 1:
                s_ie += pint * idf_exp[i]
                s_fit_idf += pint * idf_exp[i] * float(k_fit[k, i])
                if is_disc[i] == 1:
                    s_disc += pint
                    if pint > best_disc:
                        best_disc = pint
            if k_dbfnl[k, i] == 1:
                s_idb += pint * idf_db[i]
            if k_cm[k, i] == 1:
                s_icm += pint * idf_cm[i]
        ms2_feats[k, 28] = np.float32(s_ie / tot_w_idf_exp) if tot_w_idf_exp > 1e-12 else 0.0
        ms2_feats[k, 29] = np.float32(s_disc / tot_w_disc) if tot_w_disc > 1e-12 else 0.0
        ms2_feats[k, 30] = np.float32(s_idb / tot_w_idf_db) if tot_w_idf_db > 1e-12 else 0.0
        ms2_feats[k, 31] = np.float32(s_icm / tot_w_idf_cm) if tot_w_idf_cm > 1e-12 else 0.0
        ms2_feats[k, 32] = np.float32(s_fit_idf / tot_w_idf_exp) if tot_w_idf_exp > 1e-12 else 0.0
        ms2_feats[k, 33] = np.float32(best_disc)

    return ms2_feats, best_frags, best_found


def compute_ms2_evidence_fast_v3(
    cand_neutral: np.ndarray,     # (K, 12) int16
    cand_charged: np.ndarray,     # (K, 12) int16
    peak_mzs: np.ndarray,         # (N,) float32
    peak_ints: np.ndarray,        # (N,) float32
    n_valid_peaks: int,
    adduct_charge: int,
    ppm: bool,
    ms2_tol: float,
    b_mass: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_idx: np.ndarray,
    common_loss_keys: np.ndarray,
    common_frag_db: np.ndarray,
    b_form: Optional[np.ndarray] = None,
    h_form: Optional[np.ndarray] = None,
):
    """Compute 48 MS2 physics features + assigned fragment arrays for msbuddy 2.0 v3 (format_version=5)."""
    use_exact = b_form is not None and h_form is not None
    b_form_arr = _EMPTY_FORM_I16 if b_form is None else b_form
    h_form_arr = _EMPTY_FORM_I16 if h_form is None else h_form
    return _compute_ms2_evidence_fast_v3_core(
        cand_neutral, cand_charged, peak_mzs, peak_ints, n_valid_peaks,
        adduct_charge, ppm, ms2_tol,
        b_mass, b_idx, h_mass, h_idx,
        common_loss_keys, common_frag_db,
        b_form_arr, h_form_arr, use_exact,
    )


# -----------------------------------------------------------------------------
# Analytical Numba MS1 Isotope Engine (exact M0..M4 convolution + mass shifts)
# -----------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def _convolve_trunc5(dist_p, dist_m, q0, q1, q2, dm1, dm2, count):
    if count <= 0:
        return
    bp = np.zeros(5, dtype=np.float64)
    bm = np.zeros(5, dtype=np.float64)
    bp[0] = q0; bp[1] = q1; bp[2] = q2
    bm[1] = q1 * dm1; bm[2] = q2 * dm2

    rp = np.zeros(5, dtype=np.float64)
    rm = np.zeros(5, dtype=np.float64)
    rp[0] = 1.0

    n = count
    while n > 0:
        if n & 1:
            np_ = np.zeros(5, dtype=np.float64)
            nm_ = np.zeros(5, dtype=np.float64)
            for i in range(5):
                pi = rp[i]
                if pi == 0.0:
                    continue
                mi = rm[i]
                for j in range(5 - i):
                    pj = bp[j]
                    if pj == 0.0:
                        continue
                    np_[i + j] += pi * pj
                    nm_[i + j] += mi * pj + pi * bm[j]
            rp = np_; rm = nm_
        n >>= 1
        if n > 0:
            np_ = np.zeros(5, dtype=np.float64)
            nm_ = np.zeros(5, dtype=np.float64)
            for i in range(5):
                pi = bp[i]
                if pi == 0.0:
                    continue
                mi = bm[i]
                for j in range(5 - i):
                    pj = bp[j]
                    if pj == 0.0:
                        continue
                    np_[i + j] += pi * pj
                    nm_[i + j] += mi * pj + pi * bm[j]
            bp = np_; bm = nm_

    out_p = np.zeros(5, dtype=np.float64)
    out_m = np.zeros(5, dtype=np.float64)
    for i in range(5):
        pi = dist_p[i]
        if pi == 0.0:
            continue
        mi = dist_m[i]
        for j in range(5 - i):
            pj = rp[j]
            if pj == 0.0:
                continue
            out_p[i + j] += pi * pj
            out_m[i + j] += mi * pj + pi * rm[j]
    for i in range(5):
        dist_p[i] = out_p[i]
        dist_m[i] = out_m[i]


@njit(cache=True, nogil=True)
def calc_isotope_envelope_numba(formula_arr: np.ndarray):
    """Return exact normalized M0..M4 intensities and mean mass shifts (Da)."""
    dp = np.zeros(5, dtype=np.float64)
    dm = np.zeros(5, dtype=np.float64)
    dp[0] = 1.0

    if formula_arr[0] > 0:
        _convolve_trunc5(dp, dm, 0.9893, 0.0107, 0.0, 1.003354835, 0.0, int(formula_arr[0]))
    if formula_arr[1] > 0:
        _convolve_trunc5(dp, dm, 0.999885, 0.000115, 0.0, 1.006276746, 0.0, int(formula_arr[1]))
    if formula_arr[2] > 0:
        _convolve_trunc5(dp, dm, 0.5069, 0.0, 0.4931, 0.0, 1.9979535, int(formula_arr[2]))
    if formula_arr[3] > 0:
        _convolve_trunc5(dp, dm, 0.7576, 0.0, 0.2424, 0.0, 1.9970499, int(formula_arr[3]))
    if formula_arr[6] > 0:
        _convolve_trunc5(dp, dm, 0.932581, 0.000117, 0.067302, 1.000287, 1.998119, int(formula_arr[6]))
    if formula_arr[7] > 0:
        _convolve_trunc5(dp, dm, 0.99636, 0.00364, 0.0, 0.997034893, 0.0, int(formula_arr[7]))
    if formula_arr[9] > 0:
        _convolve_trunc5(dp, dm, 0.99757, 0.00038, 0.00205, 1.004217, 2.004245, int(formula_arr[9]))
    if formula_arr[11] > 0:
        _convolve_trunc5(dp, dm, 0.9499, 0.0075, 0.0425, 0.999387, 1.995796, int(formula_arr[11]))

    shifts = np.zeros(5, dtype=np.float64)
    s = 0.0
    for i in range(5):
        if dp[i] > 1e-15:
            shifts[i] = dm[i] / dp[i]
        s += dp[i]
    if s > 0.0:
        for i in range(5):
            dp[i] /= s
    return dp, shifts


@njit(cache=True, nogil=True)
def _extract_ms2_iso_core(
    kept_mzs: np.ndarray,
    kept_ints: np.ndarray,
    raw_mzs: np.ndarray,
    raw_ints: np.ndarray,
    precursor_mz: float,
    abs_charge: int,
    ppm: bool,
    ms2_tol: float,
):
    n_v = len(kept_mzs)
    m_raw = len(raw_mzs)
    out = np.zeros((max(n_v, 1), 7), dtype=np.float32)
    if n_v == 0 or m_raw == 0:
        return out, 0.0

    abs_q = abs_charge if abs_charge >= 1 else 1
    raw_max_int = 0.0
    for j in range(m_raw):
        if raw_ints[j] > raw_max_int:
            raw_max_int = raw_ints[j]
    max_kept = 0.0
    for i in range(n_v):
        if kept_ints[i] > max_kept:
            max_kept = kept_ints[i]

    for i in range(n_v):
        mz_i = float(kept_mzs[i])
        if not (mz_i > 0.0):
            continue
        tol_i = max(0.003, mz_i * ms2_tol * 1e-6 if ppm else ms2_tol)
        base_tol = min(tol_i, 0.01)

        # Match mz_i in sorted raw_mzs
        lo = 0
        hi = m_raw
        t_lo = mz_i - base_tol
        t_hi = mz_i + base_tol
        while lo < hi:
            mid = (lo + hi) >> 1
            if raw_mzs[mid] < t_lo:
                lo = mid + 1
            else:
                hi = mid
        base_raw_int = 0.0
        for j in range(lo, m_raw):
            if raw_mzs[j] > t_hi:
                break
            if raw_ints[j] > base_raw_int:
                base_raw_int = raw_ints[j]
        if base_raw_int <= 0.0:
            base_raw_int = float(kept_ints[i])
        if base_raw_int <= 0.0:
            continue

        n_z = 2 if (abs_q >= 2 and mz_i < precursor_mz - 0.5) else 1

        # M+1 search
        found_m1 = False
        best_m1_err = 1e18
        best_m1_ratio = 0.0
        best_m1_err_da = 0.0
        for zi in range(n_z):
            zf = 1 if zi == 0 else abs_q
            c_mz = mz_i + ISO_DM_C13 / float(zf)
            s_lo = c_mz - tol_i
            s_hi = c_mz + tol_i
            l = 0
            r = m_raw
            while l < r:
                mid = (l + r) >> 1
                if raw_mzs[mid] < s_lo:
                    l = mid + 1
                else:
                    r = mid
            for j in range(l, m_raw):
                if raw_mzs[j] > s_hi:
                    break
                ratio = raw_ints[j] / base_raw_int
                if 0.003 <= ratio <= 2.5:
                    dm_obs = (raw_mzs[j] - mz_i) * float(zf)
                    err_da = dm_obs - ISO_DM_C13
                    aerr = abs(err_da)
                    if aerr < best_m1_err:
                        best_m1_err = aerr
                        best_m1_ratio = ratio
                        best_m1_err_da = err_da
                        found_m1 = True
            if found_m1:
                break

        if found_m1:
            out[i, 0] = np.float32(1.0)
            out[i, 1] = np.float32(min(10.0, max(0.0, best_m1_ratio)))
            out[i, 2] = np.float32(best_m1_err_da)

        # M+2 search (34S / 37Cl / 81Br)
        found_m2 = False
        best_m2_err = 1e18
        best_m2_ratio = 0.0
        best_m2_dm = 0.0
        for zi in range(n_z):
            zf = 1 if zi == 0 else abs_q
            s_lo = mz_i + ISO_DM_S34 / float(zf) - tol_i
            s_hi = mz_i + ISO_DM_BR81 / float(zf) + tol_i
            l = 0
            r = m_raw
            while l < r:
                mid = (l + r) >> 1
                if raw_mzs[mid] < s_lo:
                    l = mid + 1
                else:
                    r = mid
            for j in range(l, m_raw):
                if raw_mzs[j] > s_hi:
                    break
                ratio = raw_ints[j] / base_raw_int
                if 0.005 <= ratio <= 4.5:
                    dm_obs = (raw_mzs[j] - mz_i) * float(zf)
                    e_s = abs(dm_obs - ISO_DM_S34)
                    e_cl = abs(dm_obs - ISO_DM_CL37)
                    e_br = abs(dm_obs - ISO_DM_BR81)
                    e_min = min(e_s, min(e_cl, e_br))
                    e_c13_2 = abs(dm_obs - ISO_DM_C13_2)
                    if e_c13_2 < e_min and e_c13_2 <= 0.004 and ratio < 0.35:
                        continue
                    if e_min < best_m2_err:
                        best_m2_err = e_min
                        best_m2_ratio = ratio
                        best_m2_dm = dm_obs
                        found_m2 = True
            if found_m2:
                break

        if found_m2:
            e_s = abs(best_m2_dm - ISO_DM_S34)
            e_cl = abs(best_m2_dm - ISO_DM_CL37)
            e_br = abs(best_m2_dm - ISO_DM_BR81)
            if best_m2_ratio > 0.35:
                if e_cl <= e_br:
                    m2_kind = 1
                    ref_shift = ISO_DM_CL37
                else:
                    m2_kind = 2
                    ref_shift = ISO_DM_BR81
            else:
                if e_cl <= e_br and e_cl <= e_s:
                    m2_kind = 1
                    ref_shift = ISO_DM_CL37
                elif e_br <= e_cl and e_br <= e_s:
                    m2_kind = 2
                    ref_shift = ISO_DM_BR81
                else:
                    m2_kind = 3
                    ref_shift = ISO_DM_S34
            out[i, 3] = np.float32(1.0)
            out[i, 4] = np.float32(min(10.0, max(0.0, best_m2_ratio)))
            out[i, 5] = np.float32(best_m2_dm - ref_shift)
            out[i, 6] = np.float32(m2_kind)

    # Evidence A: precursor-region isotopes in raw MS2
    prec_score = 0.0
    if precursor_mz > 0.0 and raw_max_int > 0.0:
        p_lo = precursor_mz - 0.5
        p_hi = precursor_mz + 0.5
        l = 0
        r = m_raw
        while l < r:
            mid = (l + r) >> 1
            if raw_mzs[mid] < p_lo:
                l = mid + 1
            else:
                r = mid
        i_prec0 = 0.0
        for j in range(l, m_raw):
            if raw_mzs[j] > p_hi:
                break
            if raw_ints[j] > i_prec0:
                i_prec0 = raw_ints[j]
        if i_prec0 > 0.0:
            tol_p = max(0.01, precursor_mz * ms2_tol * 1e-6 if ppm else ms2_tol)
            min_abs_int = 0.001 * raw_max_int
            # prec_m1
            prec_m1 = False
            m1_lo = precursor_mz + ISO_DM_C13 / float(abs_q) - tol_p
            m1_hi = precursor_mz + ISO_DM_C13 / float(abs_q) + tol_p
            l = 0
            r = m_raw
            while l < r:
                mid = (l + r) >> 1
                if raw_mzs[mid] < m1_lo:
                    l = mid + 1
                else:
                    r = mid
            for j in range(l, m_raw):
                if raw_mzs[j] > m1_hi:
                    break
                v = raw_ints[j]
                if v >= min_abs_int and (0.01 * i_prec0 <= v <= 2.5 * i_prec0):
                    prec_m1 = True
                    break
            # prec_m2
            prec_m2 = False
            m2_lo = precursor_mz + 1.995 / float(abs_q) - tol_p
            m2_hi = precursor_mz + 2.008 / float(abs_q) + tol_p
            l = 0
            r = m_raw
            while l < r:
                mid = (l + r) >> 1
                if raw_mzs[mid] < m2_lo:
                    l = mid + 1
                else:
                    r = mid
            for j in range(l, m_raw):
                if raw_mzs[j] > m2_hi:
                    break
                v = raw_ints[j]
                if v >= min_abs_int and (0.005 * i_prec0 <= v <= 4.5 * i_prec0):
                    prec_m2 = True
                    break
            if prec_m2:
                prec_score = 1.0
            elif prec_m1:
                prec_score = 0.5

    # Evidence B: intense fragment twins
    frag_score = 0.0
    if max_kept > 0.0:
        w_base = 0.0
        w_twin = 0.0
        has_any_intense_twin = False
        for i in range(n_v):
            irel = float(kept_ints[i]) / max_kept
            if irel < 0.10:
                continue
            w_base += irel
            mz_i = float(kept_mzs[i])
            tol_i = max(0.003, mz_i * ms2_tol * 1e-6 if ppm else ms2_tol)
            ok_m1 = (
                out[i, 0] > 0.5
                and abs(float(out[i, 2])) <= tol_i
                and (0.01 <= float(out[i, 1]) <= 2.0)
            )
            ok_m2 = (
                out[i, 3] > 0.5
                and abs(float(out[i, 5])) <= tol_i
                and (0.01 <= float(out[i, 4]) <= 4.0)
            )
            if ok_m1 or ok_m2:
                w_twin += irel
                has_any_intense_twin = True
        if has_any_intense_twin:
            frag_score = min(1.0, w_twin / max(0.5 * w_base, 1e-12))

    ms2_iso_window_open = min(1.0, max(prec_score, frag_score))
    return out, ms2_iso_window_open


def extract_ms2_peak_isotope_obs(
    kept_mzs: np.ndarray,
    kept_ints: np.ndarray,
    raw_mzs: np.ndarray,
    raw_ints: np.ndarray,
    precursor_mz: float,
    abs_charge: int = 1,
    ppm: bool = True,
    ms2_tol: float = 10.0,
) -> Tuple[np.ndarray, float]:
    """Extract pre-Top-64 MS2 fragment isotope twins and open-isolation evidence."""
    km = np.ascontiguousarray(kept_mzs, dtype=np.float64)
    ki = np.ascontiguousarray(kept_ints, dtype=np.float64)
    rm = np.asarray(raw_mzs, dtype=np.float64)
    ri = np.asarray(raw_ints, dtype=np.float64)
    n_v = len(km)
    if n_v == 0 or len(rm) == 0:
        return np.zeros((max(n_v, 1), 7), dtype=np.float32), 0.0
    valid = np.isfinite(rm) & np.isfinite(ri) & (rm > 0.0) & (ri > 0.0)
    if not np.any(valid):
        return np.zeros((max(n_v, 1), 7), dtype=np.float32), 0.0
    rm_v = rm[valid]
    ri_v = ri[valid]
    if rm_v.size > 1 and np.any(rm_v[1:] < rm_v[:-1]):
        order = np.argsort(rm_v, kind='mergesort')
        rm_v = rm_v[order]
        ri_v = ri_v[order]
    rm_c = np.ascontiguousarray(rm_v, dtype=np.float64)
    ri_c = np.ascontiguousarray(ri_v, dtype=np.float64)
    obs, win_open = _extract_ms2_iso_core(
        km, ki, rm_c, ri_c,
        float(precursor_mz), max(1, abs(int(abs_charge))), bool(ppm), float(ms2_tol),
    )
    return obs, float(win_open)


@njit(cache=True, nogil=True)
def _peak_iso_llr_single(
    frag: np.ndarray,
    iso_row: np.ndarray,
    tol_iso: float,
    irel: float,
    m2_window_proven: bool,
):
    """Isolation-window-aware MS2 fragment isotope LLR for one peak & candidate fragment."""
    has_m1 = iso_row[0] > 0.5
    has_m2 = iso_row[3] > 0.5
    if (not has_m1) and (not has_m2) and (not m2_window_proven):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False

    dp, shifts = calc_isotope_envelope_numba(frag)
    if dp[0] <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False

    th_r1 = dp[1] / dp[0]
    th_dm1 = shifts[1]
    th_r2 = dp[2] / dp[0]
    th_dm2 = shifts[2]

    r2_cl = float(frag[3]) * 0.319958
    r2_br = float(frag[2]) * 0.972776
    r2_s = float(frag[11]) * 0.044742

    ll_c13 = 0.0
    ll_cl37 = 0.0
    ll_br81 = 0.0
    ll_s34 = 0.0
    llr2 = 0.0

    m1_compat = True
    m2_compat = True

    if has_m1:
        r1_obs = float(iso_row[1])
        dm1_obs = ISO_DM_C13 + float(iso_row[2])
        sig_r1 = 0.03 + 0.15 * th_r1
        sig_m1 = max(0.002, tol_iso)
        dr1 = (r1_obs - th_r1) / sig_r1
        dm1_err = (dm1_obs - th_dm1) if th_dm1 > 0.5 else (3.0 * sig_m1)
        dm1_z = dm1_err / sig_m1
        ll_c1 = -0.5 * min(dr1 * dr1, 16.0) - 0.5 * min(dm1_z * dm1_z, 9.0)
        bg1 = r1_obs / 0.06
        ll_bg1 = -0.5 * min(bg1 * bg1, 9.0) - 0.5
        ll_c13 = ll_c1 - ll_bg1
        m1_compat = abs(r1_obs - th_r1) <= 2.0 * sig_r1

    if has_m2:
        r2_obs = float(iso_row[4])
        k2 = int(round(float(iso_row[6])))
        ref_dm2 = ISO_DM_CL37
        if k2 == 2:
            ref_dm2 = ISO_DM_BR81
        elif k2 == 3:
            ref_dm2 = ISO_DM_S34
        dm2_obs = ref_dm2 + float(iso_row[5])

        sig_r2 = 0.025 + 0.15 * th_r2
        sig_m2 = max(0.002, tol_iso)
        dr2 = (r2_obs - th_r2) / sig_r2
        dm2_err = (dm2_obs - th_dm2) if th_dm2 > 1.5 else (3.5 * sig_m2)
        dm2_z = dm2_err / sig_m2
        ll_c2 = -0.5 * min(dr2 * dr2, 16.0) - 0.5 * min(dm2_z * dm2_z, 9.0)
        bg2 = r2_obs / 0.03
        ll_bg2 = -0.5 * min(bg2 * bg2, 16.0) - 0.5
        llr2 = ll_c2 - ll_bg2

        z_cl = (dm2_obs - ISO_DM_CL37) / sig_m2
        z_br = (dm2_obs - ISO_DM_BR81) / sig_m2
        z_s = (dm2_obs - ISO_DM_S34) / sig_m2
        w_cl = math.exp(-0.5 * z_cl * z_cl)
        w_br = math.exp(-0.5 * z_br * z_br)
        w_s = math.exp(-0.5 * z_s * z_s)

        denom_r2 = max(th_r2, 1e-6)
        no_cbs = (frag[3] == 0 and frag[2] == 0 and frag[11] == 0)
        pen_r2 = min(((r2_obs - th_r2) / 0.05) ** 2, 8.0)

        if frag[3] > 0:
            ll_cl37 = llr2 * w_cl * (r2_cl / denom_r2)
        elif no_cbs and r2_obs >= 0.10 and w_cl >= 0.3:
            ll_cl37 = -0.5 * pen_r2 * w_cl

        if frag[2] > 0:
            ll_br81 = llr2 * w_br * (r2_br / denom_r2)
        elif no_cbs and r2_obs >= 0.25 and w_br >= 0.3:
            ll_br81 = -0.5 * pen_r2 * w_br

        if frag[11] > 0:
            ll_s34 = llr2 * w_s * (r2_s / denom_r2)
        elif no_cbs and 0.02 <= r2_obs <= 0.25 and w_s >= 0.3:
            ll_s34 = -0.5 * pen_r2 * w_s

        m2_compat = (abs(r2_obs - th_r2) <= 2.0 * sig_r2) and (th_dm2 > 1.5) and (abs(dm2_obs - th_dm2) <= 2.0 * sig_m2)
    elif m2_window_proven and irel >= 0.30 and th_r2 >= 0.25 and (irel * th_r2) >= 0.15:
        miss_pen = -0.5 * min((irel * th_r2) / 0.15, 3.0)
        llr2 = miss_pen
        denom_r2 = max(th_r2, 1e-6)
        ll_cl37 = miss_pen * (r2_cl / denom_r2)
        ll_br81 = miss_pen * (r2_br / denom_r2)
        m2_compat = False

    compat = (m1_compat if has_m1 else True) and (m2_compat if has_m2 else True) and (has_m1 or has_m2)
    iso_u = ll_c13 + llr2
    if iso_u > 2.0:
        iso_u = 2.0
    elif iso_u < -2.0:
        iso_u = -2.0
    return iso_u, ll_c13, ll_cl37, ll_br81, ll_s34, llr2, compat


@njit(cache=True, nogil=True)
def _dag_pair_score(
    fa: np.ndarray,
    atoms_a: int,
    fb: np.ndarray,
    atoms_b: int,
    allow_low_op: bool,
    common_loss_keys: np.ndarray,
    common_loss_key_weights: np.ndarray,
    delta_buf: np.ndarray,
) -> float:
    """Undirected DAG edge score E((a), (b)) oriented by total atom count."""
    if atoms_a == atoms_b:
        return 0.0
    sum_non_c = 0
    sum_non_n = 0
    if atoms_a < atoms_b:
        for e in range(12):
            d = int(fb[e]) - int(fa[e])
            if d < 0:
                return 0.0
            delta_buf[e] = d
            if e != 0:
                sum_non_c += d
            if e != 7:
                sum_non_n += d
    else:
        for e in range(12):
            d = int(fa[e]) - int(fb[e])
            if d < 0:
                return 0.0
            delta_buf[e] = d
            if e != 0:
                sum_non_c += d
            if e != 7:
                sum_non_n += d

    if sum_non_c <= 0 or sum_non_n <= 0:
        return 0.0
    if not allow_low_op and delta_buf[10] > 0 and delta_buf[9] < 2 * delta_buf[10]:
        return 0.0
    nl_w = float(common_key_weight_lookup_fast(delta_buf, common_loss_keys, common_loss_key_weights))
    d_dbe = _dbe_12(delta_buf)
    if d_dbe >= -0.5 or nl_w > 0.0:
        return 0.5 * (1.0 + 2.0 * nl_w)
    return 0.0


_SWAR_G0 = np.uint64(0x0040080100200400)
_SWAR_G1 = np.uint64(0x4020100804020100)
_BLOOM_WORDS = 4096
_BLOOM_MASK = np.uint64(_BLOOM_WORDS * 64 - 1)


@njit(cache=True, nogil=True)
def _build_common_key_bloom(sorted_keys: np.ndarray) -> np.ndarray:
    bloom = np.zeros(_BLOOM_WORDS, dtype=np.uint64)
    n = len(sorted_keys)
    for idx in range(n):
        k = sorted_keys[idx]
        h1 = (k ^ (k >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        h2 = (h1 ^ (h1 >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        b1 = h1 & _BLOOM_MASK
        b2 = (h2 >> np.uint64(18)) & _BLOOM_MASK
        bloom[b1 >> np.uint64(6)] |= np.uint64(1) << (b1 & np.uint64(63))
        bloom[b2 >> np.uint64(6)] |= np.uint64(1) << (b2 & np.uint64(63))
    return bloom


@njit(cache=True, nogil=True, inline='always')
def _common_key_weight_bloom(
    arr: np.ndarray,
    sorted_keys: np.ndarray,
    weights: np.ndarray,
    bloom: np.ndarray,
    n_keys: int,
) -> float:
    if n_keys == 0 or len(weights) != n_keys:
        return 0.0
    if (arr[0] < 0 or arr[0] > 127 or arr[1] < 0 or arr[1] > 255
            or arr[2] < 0 or arr[2] > 31 or arr[3] < 0 or arr[3] > 31
            or arr[4] < 0 or arr[4] > 63 or arr[5] < 0 or arr[5] > 31
            or arr[6] < 0 or arr[6] > 15 or arr[7] < 0 or arr[7] > 63
            or arr[8] < 0 or arr[8] > 15 or arr[9] < 0 or arr[9] > 63
            or arr[10] < 0 or arr[10] > 15 or arr[11] < 0 or arr[11] > 15):
        return 0.0
    key_u64 = (
        np.uint64(arr[0])
        | (np.uint64(arr[1]) << np.uint64(7))
        | (np.uint64(arr[2]) << np.uint64(15))
        | (np.uint64(arr[3]) << np.uint64(20))
        | (np.uint64(arr[4]) << np.uint64(25))
        | (np.uint64(arr[5]) << np.uint64(31))
        | (np.uint64(arr[6]) << np.uint64(36))
        | (np.uint64(arr[7]) << np.uint64(40))
        | (np.uint64(arr[8]) << np.uint64(46))
        | (np.uint64(arr[9]) << np.uint64(50))
        | (np.uint64(arr[10]) << np.uint64(56))
        | (np.uint64(arr[11]) << np.uint64(60))
    )
    h1 = (key_u64 ^ (key_u64 >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    b1 = h1 & _BLOOM_MASK
    if (bloom[b1 >> np.uint64(6)] & (np.uint64(1) << (b1 & np.uint64(63)))) == np.uint64(0):
        return 0.0
    h2 = (h1 ^ (h1 >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    b2 = (h2 >> np.uint64(18)) & _BLOOM_MASK
    if (bloom[b2 >> np.uint64(6)] & (np.uint64(1) << (b2 & np.uint64(63)))) == np.uint64(0):
        return 0.0
    lo = 0
    hi = n_keys
    while lo < hi:
        mid = (lo + hi) >> 1
        v = sorted_keys[mid]
        if v == key_u64:
            return float(np.float32(weights[mid]))
        if v < key_u64:
            lo = mid + 1
        else:
            hi = mid
    return 0.0


@njit(cache=True, nogil=True, inline='always')
def _dag_pair_nl_idx(
    cf: np.ndarray,
    ei: int, ri: int, atoms_i: int, wi0: np.uint64, wi1: np.uint64,
    ej: int, rj: int, atoms_j: int, wj0: np.uint64, wj1: np.uint64,
    use_swar: bool, allow_low_op: bool,
    common_loss_keys: np.ndarray, common_loss_key_weights: np.ndarray,
    loss_bloom: np.ndarray, n_cl: int,
):
    """Exact DAG edge check (valid, nl_w) on packed cf[ei, ri] vs cf[ej, rj] without array slicing."""
    if atoms_i == atoms_j:
        return False, 0.0
    if atoms_i < atoms_j:
        if use_swar:
            if (((wj0 | _SWAR_G0) - wi0) & _SWAR_G0) != _SWAR_G0 or (((wj1 | _SWAR_G1) - wi1) & _SWAR_G1) != _SWAR_G1:
                return False, 0.0
            da = atoms_j - atoms_i
            d0 = int(cf[ej, rj, 0]) - int(cf[ei, ri, 0])
            if da == d0:
                return False, 0.0
            d7 = int(cf[ej, rj, 7]) - int(cf[ei, ri, 7])
            if da == d7:
                return False, 0.0
            d9 = int(cf[ej, rj, 9]) - int(cf[ei, ri, 9])
            d10 = int(cf[ej, rj, 10]) - int(cf[ei, ri, 10])
            if not allow_low_op and d10 > 0 and d9 < 2 * d10:
                return False, 0.0
            d1 = int(cf[ej, rj, 1]) - int(cf[ei, ri, 1]); d2 = int(cf[ej, rj, 2]) - int(cf[ei, ri, 2])
            d3 = int(cf[ej, rj, 3]) - int(cf[ei, ri, 3]); d4 = int(cf[ej, rj, 4]) - int(cf[ei, ri, 4])
            d5 = int(cf[ej, rj, 5]) - int(cf[ei, ri, 5]); d6 = int(cf[ej, rj, 6]) - int(cf[ei, ri, 6])
            d8 = int(cf[ej, rj, 8]) - int(cf[ei, ri, 8]); d11 = int(cf[ej, rj, 11]) - int(cf[ei, ri, 11])
        else:
            d0 = int(cf[ej, rj, 0]) - int(cf[ei, ri, 0]); d1 = int(cf[ej, rj, 1]) - int(cf[ei, ri, 1])
            d2 = int(cf[ej, rj, 2]) - int(cf[ei, ri, 2]); d3 = int(cf[ej, rj, 3]) - int(cf[ei, ri, 3])
            d4 = int(cf[ej, rj, 4]) - int(cf[ei, ri, 4]); d5 = int(cf[ej, rj, 5]) - int(cf[ei, ri, 5])
            d6 = int(cf[ej, rj, 6]) - int(cf[ei, ri, 6]); d7 = int(cf[ej, rj, 7]) - int(cf[ei, ri, 7])
            d8 = int(cf[ej, rj, 8]) - int(cf[ei, ri, 8]); d9 = int(cf[ej, rj, 9]) - int(cf[ei, ri, 9])
            d10 = int(cf[ej, rj, 10]) - int(cf[ei, ri, 10]); d11 = int(cf[ej, rj, 11]) - int(cf[ei, ri, 11])
            if (d0 < 0 or d1 < 0 or d2 < 0 or d3 < 0 or d4 < 0 or d5 < 0
                    or d6 < 0 or d7 < 0 or d8 < 0 or d9 < 0 or d10 < 0 or d11 < 0):
                return False, 0.0
            da = atoms_j - atoms_i
            if da == d0 or da == d7:
                return False, 0.0
            if not allow_low_op and d10 > 0 and d9 < 2 * d10:
                return False, 0.0
    else:
        if use_swar:
            if (((wi0 | _SWAR_G0) - wj0) & _SWAR_G0) != _SWAR_G0 or (((wi1 | _SWAR_G1) - wj1) & _SWAR_G1) != _SWAR_G1:
                return False, 0.0
            da = atoms_i - atoms_j
            d0 = int(cf[ei, ri, 0]) - int(cf[ej, rj, 0])
            if da == d0:
                return False, 0.0
            d7 = int(cf[ei, ri, 7]) - int(cf[ej, rj, 7])
            if da == d7:
                return False, 0.0
            d9 = int(cf[ei, ri, 9]) - int(cf[ej, rj, 9])
            d10 = int(cf[ei, ri, 10]) - int(cf[ej, rj, 10])
            if not allow_low_op and d10 > 0 and d9 < 2 * d10:
                return False, 0.0
            d1 = int(cf[ei, ri, 1]) - int(cf[ej, rj, 1]); d2 = int(cf[ei, ri, 2]) - int(cf[ej, rj, 2])
            d3 = int(cf[ei, ri, 3]) - int(cf[ej, rj, 3]); d4 = int(cf[ei, ri, 4]) - int(cf[ej, rj, 4])
            d5 = int(cf[ei, ri, 5]) - int(cf[ej, rj, 5]); d6 = int(cf[ei, ri, 6]) - int(cf[ej, rj, 6])
            d8 = int(cf[ei, ri, 8]) - int(cf[ej, rj, 8]); d11 = int(cf[ei, ri, 11]) - int(cf[ej, rj, 11])
        else:
            d0 = int(cf[ei, ri, 0]) - int(cf[ej, rj, 0]); d1 = int(cf[ei, ri, 1]) - int(cf[ej, rj, 1])
            d2 = int(cf[ei, ri, 2]) - int(cf[ej, rj, 2]); d3 = int(cf[ei, ri, 3]) - int(cf[ej, rj, 3])
            d4 = int(cf[ei, ri, 4]) - int(cf[ej, rj, 4]); d5 = int(cf[ei, ri, 5]) - int(cf[ej, rj, 5])
            d6 = int(cf[ei, ri, 6]) - int(cf[ej, rj, 6]); d7 = int(cf[ei, ri, 7]) - int(cf[ej, rj, 7])
            d8 = int(cf[ei, ri, 8]) - int(cf[ej, rj, 8]); d9 = int(cf[ei, ri, 9]) - int(cf[ej, rj, 9])
            d10 = int(cf[ei, ri, 10]) - int(cf[ej, rj, 10]); d11 = int(cf[ei, ri, 11]) - int(cf[ej, rj, 11])
            if (d0 < 0 or d1 < 0 or d2 < 0 or d3 < 0 or d4 < 0 or d5 < 0
                    or d6 < 0 or d7 < 0 or d8 < 0 or d9 < 0 or d10 < 0 or d11 < 0):
                return False, 0.0
            da = atoms_i - atoms_j
            if da == d0 or da == d7:
                return False, 0.0
            if not allow_low_op and d10 > 0 and d9 < 2 * d10:
                return False, 0.0

    nl_w = 0.0
    if (n_cl > 0 and len(common_loss_key_weights) == n_cl
            and d0 <= 127 and d1 <= 255 and d2 <= 31 and d3 <= 31 and d4 <= 63 and d5 <= 31
            and d6 <= 15 and d7 <= 63 and d8 <= 15 and d9 <= 63 and d10 <= 15 and d11 <= 15):
        key_u64 = (
            np.uint64(d0)
            | (np.uint64(d1) << np.uint64(7))
            | (np.uint64(d2) << np.uint64(15))
            | (np.uint64(d3) << np.uint64(20))
            | (np.uint64(d4) << np.uint64(25))
            | (np.uint64(d5) << np.uint64(31))
            | (np.uint64(d6) << np.uint64(36))
            | (np.uint64(d7) << np.uint64(40))
            | (np.uint64(d8) << np.uint64(46))
            | (np.uint64(d9) << np.uint64(50))
            | (np.uint64(d10) << np.uint64(56))
            | (np.uint64(d11) << np.uint64(60))
        )
        h1 = (key_u64 ^ (key_u64 >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        b1 = h1 & _BLOOM_MASK
        if (loss_bloom[b1 >> np.uint64(6)] & (np.uint64(1) << (b1 & np.uint64(63)))) != np.uint64(0):
            h2 = (h1 ^ (h1 >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
            b2 = (h2 >> np.uint64(18)) & _BLOOM_MASK
            if (loss_bloom[b2 >> np.uint64(6)] & (np.uint64(1) << (b2 & np.uint64(63)))) != np.uint64(0):
                lo = 0
                hi = n_cl
                while lo < hi:
                    mid = (lo + hi) >> 1
                    v = common_loss_keys[mid]
                    if v == key_u64:
                        nl_w = float(np.float32(common_loss_key_weights[mid]))
                        break
                    if v < key_u64:
                        lo = mid + 1
                    else:
                        hi = mid
    if nl_w > 0.0:
        return True, nl_w
    d_dbe = float(d0) + 1.0 - 0.5 * float(d1 + d4 + d3 + d2 + d5 + d8 + d6) + 0.5 * float(d7 + d10)
    if d_dbe >= -0.5:
        return True, 0.0
    return False, 0.0


@njit(cache=True, nogil=True)
def _compute_ms2_evidence_fast_v4_core(
    cand_neutral: np.ndarray,
    cand_charged: np.ndarray,
    peak_mzs: np.ndarray,
    peak_ints: np.ndarray,
    n_valid_peaks: int,
    adduct_charge: int,
    adduct_m: int,
    adduct_net: np.ndarray,
    ppm: bool,
    ms2_tol: float,
    b_mass: np.ndarray, b_form: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_form: np.ndarray, h_idx: np.ndarray,
    common_loss_keys: np.ndarray,
    common_loss_key_weights: np.ndarray,
    common_frag_keys: np.ndarray,
    common_frag_key_weights: np.ndarray,
    peak_iso_obs: np.ndarray,
    ms2_iso_window_open: float,
    cand_db: np.ndarray,
    top_m: int,
):
    """Stage-2 v2.1 Numba kernel: Top-m float64 DAG, weighted common_db, dimer, and ~1 Da iso LL."""
    K = cand_neutral.shape[0]
    n_v = n_valid_peaks if n_valid_peaks > 0 else 0
    out_cols = n_v if n_v > 0 else 1
    m_cap = top_m if top_m >= 1 else 1

    ms2_feats = np.zeros((K, MS2_V21_DIM), dtype=np.float32)
    best_frags = np.zeros((K, out_cols, 12), dtype=np.int16)
    best_found = np.zeros((K, out_cols), dtype=np.bool_)
    best_charges = np.zeros((K, out_cols), dtype=np.int8)

    if K == 0:
        return ms2_feats, best_frags, best_found, best_charges
    if n_v == 0:
        for k in range(K):
            ms2_feats[k, 73] = np.float32(ms2_iso_window_open)
        return ms2_feats, best_frags, best_found, best_charges

    n_cl = len(common_loss_keys)
    n_cf = len(common_frag_keys)
    loss_bloom = _build_common_key_bloom(common_loss_keys)
    frag_bloom = _build_common_key_bloom(common_frag_keys)

    pos_mode = adduct_charge > 0
    abs_prec_q = abs(adduct_charge)
    if abs_prec_q < 1:
        abs_prec_q = 1

    targets = np.empty(n_v, dtype=np.float64)
    tols = np.empty(n_v, dtype=np.float64)
    iso_tols = np.empty(n_v, dtype=np.float64)
    total_int = 0.0
    max_kept_int = 0.0
    m2_window_proven = False
    for i in range(n_v):
        mz_i = float(peak_mzs[i])
        pint_i = max(0.0, float(peak_ints[i]))
        targets[i] = mz_i
        tols[i] = max(1e-6, mz_i * ms2_tol * 1e-6 if ppm else ms2_tol)
        iso_tols[i] = max(0.003, mz_i * ms2_tol * 1e-6 if ppm else ms2_tol)
        total_int += pint_i
        if pint_i > max_kept_int:
            max_kept_int = pint_i
        if ms2_iso_window_open >= 0.99 and peak_iso_obs[i, 3] > 0.5 and peak_iso_obs[i, 4] >= 0.02:
            m2_window_proven = True
    if total_int <= 0.0:
        total_int = 1.0
    if max_kept_int <= 0.0:
        max_kept_int = 1.0

    k_found = np.zeros((K, n_v), dtype=np.uint8)
    k_dbfnl = np.zeros((K, n_v), dtype=np.uint8)
    k_cm = np.zeros((K, n_v), dtype=np.uint8)
    k_fit = np.zeros((K, n_v), dtype=np.float32)

    tmp_f = np.empty(12, dtype=np.int16)
    tmp_nl = np.empty(12, dtype=np.int16)
    mono_ion = np.empty(12, dtype=np.int16)
    f_slice = np.empty(12, dtype=np.int16)

    # Pre-allocated scratch buffers reused across candidates k
    exp_idx = np.empty(n_v, dtype=np.int32)
    exp_cnt = np.empty(n_v, dtype=np.int32)
    cf = np.empty((n_v, m_cap, 12), dtype=np.int16)
    U = np.empty((n_v, m_cap), dtype=np.float64)
    cand_f_db = np.empty((n_v, m_cap), dtype=np.uint8)
    cand_nl_db = np.empty((n_v, m_cap), dtype=np.uint8)
    cand_f_cm_w = np.empty((n_v, m_cap), dtype=np.float64)
    cand_nl_cm_w = np.empty((n_v, m_cap), dtype=np.float64)
    cand_atoms = np.empty((n_v, m_cap), dtype=np.int32)
    cand_w0 = np.empty((n_v, m_cap), dtype=np.uint64)
    cand_w1 = np.empty((n_v, m_cap), dtype=np.uint64)
    cand_iso_c13 = np.empty((n_v, m_cap), dtype=np.float64)
    cand_iso_cl37 = np.empty((n_v, m_cap), dtype=np.float64)
    cand_iso_br81 = np.empty((n_v, m_cap), dtype=np.float64)
    cand_iso_s34 = np.empty((n_v, m_cap), dtype=np.float64)
    cand_iso_llr2 = np.empty((n_v, m_cap), dtype=np.float64)
    cand_iso_compat = np.empty((n_v, m_cap), dtype=np.uint8)
    w_pk = np.empty(n_v, dtype=np.float64)
    sel = np.empty(n_v, dtype=np.int16)
    ambig_idx = np.empty(n_v, dtype=np.int32)
    S_edge = np.empty((n_v, m_cap), dtype=np.float64)
    denom_ws = np.empty(n_v, dtype=np.float64)
    is_mono_ei = np.empty(n_v, dtype=np.uint8)
    exp_ints_arr = np.empty(n_v, dtype=np.float64)
    exp_sppm_arr = np.empty(n_v, dtype=np.float64)
    sel_atoms = np.empty(n_v, dtype=np.int32)
    sel_w0 = np.empty(n_v, dtype=np.uint64)
    sel_w1 = np.empty(n_v, dtype=np.uint64)
    ord_p = np.empty(n_v, dtype=np.int64)
    ord_topo = np.empty(n_v, dtype=np.int64)
    has_cm_edge = np.empty(n_v, dtype=np.uint8)
    max_cm_edge_w = np.empty(n_v, dtype=np.float64)
    dp_depth = np.empty(n_v, dtype=np.int16)
    mono_anc = np.empty(n_v, dtype=np.uint8)

    for k in range(K):
        ms2_feats[k, 73] = np.float32(ms2_iso_window_open)

        allow_low_op_k = (
            cand_db[k] > 0
            and (
                (cand_neutral[k, 10] > 0 and cand_neutral[k, 9] < 2 * cand_neutral[k, 10])
                or (cand_charged[k, 10] > 0 and cand_charged[k, 9] < 2 * cand_charged[k, 10])
            )
        )
        use_swar = (
            0 <= cand_charged[k, 0] <= 1023 and 0 <= cand_charged[k, 1] <= 1023
            and 0 <= cand_charged[k, 7] <= 1023 and 0 <= cand_charged[k, 9] <= 1023
            and 0 <= cand_charged[k, 11] <= 1023 and 0 <= cand_charged[k, 10] <= 255
            and 0 <= cand_charged[k, 4] <= 255 and 0 <= cand_charged[k, 3] <= 255
            and 0 <= cand_charged[k, 2] <= 255 and 0 <= cand_charged[k, 5] <= 255
            and 0 <= cand_charged[k, 8] <= 255 and 0 <= cand_charged[k, 6] <= 255
        )

        counts, c_forms, c_mzs, c_errs, c_dbes, c_qs = top_m_subformulas_f64(
            cand_charged[k], targets, tols, targets, adduct_charge, m_cap, -0.5, allow_low_op_k
        )

        n_exp = 0
        for i in range(n_v):
            if counts[i] > 0:
                exp_idx[n_exp] = i
                exp_cnt[n_exp] = int(counts[i])
                n_exp += 1

        if n_exp == 0:
            continue

        mono_valid = True
        for e in range(12):
            mv = int(cand_neutral[k, e]) + int(adduct_net[e])
            mono_ion[e] = np.int16(mv)
            if mv < 0:
                mono_valid = False

        # Step 2: Unary scoring per (ei, r)
        W_tot = 0.0
        for ei in range(n_exp):
            i = exp_idx[ei]
            irel_i = max(0.0, float(peak_ints[i])) / max_kept_int
            wp = min(1.0, max(0.25, math.sqrt(irel_i)))
            w_pk[ei] = wp
            W_tot += wp

            c_i = exp_cnt[ei]
            raw_mz = float(peak_mzs[i])
            for r in range(c_i):
                fmass = float(c_mzs[i, r])
                err_val = abs((raw_mz - fmass) / fmass * 1e6) if (ppm and fmass > 0.0) else float(c_errs[i, r])
                z_err = err_val / max(ms2_tol / 3.0, 1e-6)
                mass_ll = -0.5 * min(z_err * z_err, 16.0)

                atoms_r = 0
                eq_mono = mono_valid
                sub_mono = mono_valid
                eq_nl_neutral = True
                for e in range(12):
                    fv = c_forms[i, r, e]
                    cf[ei, r, e] = fv
                    f_slice[e] = fv
                    tmp_f[e] = fv
                    nlv = cand_charged[k, e] - fv
                    tmp_nl[e] = nlv
                    atoms_r += int(fv)
                    if eq_mono and fv != mono_ion[e]:
                        eq_mono = False
                    if sub_mono and fv > mono_ion[e]:
                        sub_mono = False
                    if eq_nl_neutral and nlv != cand_neutral[k, e]:
                        eq_nl_neutral = False
                cand_atoms[ei, r] = atoms_r
                if use_swar:
                    cand_w0[ei, r] = (
                        np.uint64(f_slice[0])
                        | (np.uint64(f_slice[1]) << np.uint64(11))
                        | (np.uint64(f_slice[7]) << np.uint64(22))
                        | (np.uint64(f_slice[9]) << np.uint64(33))
                        | (np.uint64(f_slice[11]) << np.uint64(44))
                    )
                    cand_w1[ei, r] = (
                        np.uint64(f_slice[10])
                        | (np.uint64(f_slice[4]) << np.uint64(9))
                        | (np.uint64(f_slice[3]) << np.uint64(18))
                        | (np.uint64(f_slice[2]) << np.uint64(27))
                        | (np.uint64(f_slice[5]) << np.uint64(36))
                        | (np.uint64(f_slice[8]) << np.uint64(45))
                        | (np.uint64(f_slice[6]) << np.uint64(54))
                    )

                q_signed = int(c_qs[i, r])
                abs_fq = abs(q_signed)
                if abs_fq < 1:
                    abs_fq = 1

                # Neutralize fragment for DB & common_frag_keys lookup
                f_halo = (tmp_f[2] + tmp_f[3] + tmp_f[4] + tmp_f[5]) > 0
                tmp_f[1] = tmp_f[1] + tmp_f[8] + tmp_f[6]
                tmp_f[8] = 0
                tmp_f[6] = 0
                if ((_dbe_12(tmp_f) + 0.5 * float(abs_fq)) % 1.0) == 0.0:
                    if pos_mode:
                        if tmp_f[1] >= abs_fq:
                            tmp_f[1] = tmp_f[1] - abs_fq
                    else:
                        tmp_f[1] = tmp_f[1] + abs_fq
                f_nm = 0.0
                for e in range(12):
                    f_nm += float(tmp_f[e]) * ELEM_MASSES_F64[e]
                f_db = (
                    formula_exists_exact(h_form, h_mass, h_idx, tmp_f, f_nm, 1e-4)
                    if f_halo else formula_exists_exact(b_form, b_mass, b_idx, tmp_f, f_nm, 1e-4)
                )
                f_cm_w = _common_key_weight_bloom(tmp_f, common_frag_keys, common_frag_key_weights, frag_bloom, n_cf)

                # Neutralize neutral loss for DB & common_loss_keys lookup
                nl_halo = (tmp_nl[2] + tmp_nl[3] + tmp_nl[4] + tmp_nl[5]) > 0
                tmp_nl[1] = tmp_nl[1] + tmp_nl[8] + tmp_nl[6]
                tmp_nl[8] = 0
                tmp_nl[6] = 0
                rem_q = abs_prec_q - abs_fq
                if rem_q > 0 and ((_dbe_12(tmp_nl) + 0.5 * float(rem_q)) % 1.0) == 0.0:
                    if pos_mode:
                        if tmp_nl[1] >= rem_q:
                            tmp_nl[1] = tmp_nl[1] - rem_q
                    else:
                        tmp_nl[1] = tmp_nl[1] + rem_q
                nl_nm = 0.0
                for e in range(12):
                    nl_nm += float(tmp_nl[e]) * ELEM_MASSES_F64[e]
                nl_db = (
                    formula_exists_exact(h_form, h_mass, h_idx, tmp_nl, nl_nm, 1e-4)
                    if nl_halo else formula_exists_exact(b_form, b_mass, b_idx, tmp_nl, nl_nm, 1e-4)
                )
                nl_cm_w = _common_key_weight_bloom(tmp_nl, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl)

                cand_f_db[ei, r] = 1 if f_db else 0
                cand_nl_db[ei, r] = 1 if nl_db else 0
                cand_f_cm_w[ei, r] = f_cm_w
                cand_nl_cm_w[ei, r] = nl_cm_w

                fdbe = float(c_dbes[i, r])
                is_even = ((fdbe + 0.5 * float(abs_fq)) % 1.0) == 0.0
                even_bonus = 0.35 if is_even else 0.0

                iso_u, ll_c13_r, ll_cl37_r, ll_br81_r, ll_s34_r, llr2_r, compat_r = _peak_iso_llr_single(
                    f_slice, peak_iso_obs[i], iso_tols[i], irel_i, m2_window_proven
                )
                cand_iso_c13[ei, r] = ll_c13_r
                cand_iso_cl37[ei, r] = ll_cl37_r
                cand_iso_br81[ei, r] = ll_br81_r
                cand_iso_s34[ei, r] = ll_s34_r
                cand_iso_llr2[ei, r] = llr2_r
                cand_iso_compat[ei, r] = 1 if compat_r else 0

                dimer_u = 0.0
                if adduct_m >= 2 and mono_valid:
                    if eq_mono or eq_nl_neutral:
                        dimer_u = 0.5
                    elif sub_mono:
                        dimer_u = 0.2

                U[ei, r] = (
                    mass_ll
                    + (0.8 if f_db else 0.0)
                    + (0.5 if nl_db else 0.0)
                    + 1.2 * f_cm_w
                    + 1.0 * nl_cm_w
                    + even_bonus
                    + iso_u
                    + dimer_u
                )

        # Step 3: Coordinate-ascent DAG disambiguation (incremental S_edge + early-exit + SWAR/Bloom)
        n_ambig = 0
        for ei in range(n_exp):
            c_i = exp_cnt[ei]
            denom_ws[ei] = max(W_tot - w_pk[ei], 1e-12)
            best_r = 0
            best_u = U[ei, 0]
            for r in range(1, c_i):
                if U[ei, r] > best_u + 1e-12:
                    best_u = U[ei, r]
                    best_r = r
            sel[ei] = np.int16(best_r)
            if c_i > 1:
                ambig_idx[n_ambig] = ei
                n_ambig += 1

        n_resolved = 0
        dag_score_gain = 0.0
        if n_ambig > 0:
            if n_exp > 1:
                # Initialize S_edge[ei, r] ONCE for ambiguous peaks against all other peaks
                for ai in range(n_ambig):
                    ei = ambig_idx[ai]
                    c_i = exp_cnt[ei]
                    for r in range(c_i):
                        S_edge[ei, r] = 0.0
                for ai in range(n_ambig):
                    ei = ambig_idx[ai]
                    c_i = exp_cnt[ei]
                    si0 = int(sel[ei])
                    wi = w_pk[ei]
                    for ej in range(n_exp):
                        if ej == ei:
                            continue
                        sj = int(sel[ej])
                        wj = w_pk[ej]
                        aj = cand_atoms[ej, sj]
                        wj0 = cand_w0[ej, sj]
                        wj1 = cand_w1[ej, sj]
                        ej_ambig = exp_cnt[ej] > 1
                        for r in range(c_i):
                            if ej_ambig and r == si0:
                                if ej > ei:
                                    valid_e, nl_w = _dag_pair_nl_idx(
                                        cf, ei, r, cand_atoms[ei, r], cand_w0[ei, r], cand_w1[ei, r],
                                        ej, sj, aj, wj0, wj1,
                                        use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                                    )
                                    if valid_e:
                                        es = 0.5 * (1.0 + 2.0 * nl_w)
                                        S_edge[ei, r] += wj * es
                                        S_edge[ej, sj] += wi * es
                            else:
                                valid_e, nl_w = _dag_pair_nl_idx(
                                    cf, ei, r, cand_atoms[ei, r], cand_w0[ei, r], cand_w1[ei, r],
                                    ej, sj, aj, wj0, wj1,
                                    use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                                )
                                if valid_e:
                                    S_edge[ei, r] += wj * (0.5 * (1.0 + 2.0 * nl_w))

                # Up to 3 Gauss-Seidel sweeps with incremental S_edge updates & early exit
                for _sweep in range(3):
                    changed = False
                    for ai in range(n_ambig):
                        ei = ambig_idx[ai]
                        c_i = exp_cnt[ei]
                        dw = denom_ws[ei]
                        best_r = 0
                        best_sc = -1e18
                        for r in range(c_i):
                            sc = U[ei, r] + 0.8 * (S_edge[ei, r] / dw)
                            if sc > best_sc + 1e-12:
                                best_sc = sc
                                best_r = r
                        old_r = int(sel[ei])
                        if best_r != old_r:
                            changed = True
                            sel[ei] = np.int16(best_r)
                            w_ei = w_pk[ei]
                            an = cand_atoms[ei, best_r]; wn0 = cand_w0[ei, best_r]; wn1 = cand_w1[ei, best_r]
                            ao = cand_atoms[ei, old_r]; wo0 = cand_w0[ei, old_r]; wo1 = cand_w1[ei, old_r]
                            for aj in range(n_ambig):
                                if aj == ai:
                                    continue
                                ej = ambig_idx[aj]
                                c_j = exp_cnt[ej]
                                for s in range(c_j):
                                    as_ = cand_atoms[ej, s]; ws0 = cand_w0[ej, s]; ws1 = cand_w1[ej, s]
                                    vn, nln = _dag_pair_nl_idx(
                                        cf, ej, s, as_, ws0, ws1,
                                        ei, best_r, an, wn0, wn1,
                                        use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                                    )
                                    vo, nlo = _dag_pair_nl_idx(
                                        cf, ej, s, as_, ws0, ws1,
                                        ei, old_r, ao, wo0, wo1,
                                        use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                                    )
                                    e_new = (0.5 * (1.0 + 2.0 * nln)) if vn else 0.0
                                    e_old = (0.5 * (1.0 + 2.0 * nlo)) if vo else 0.0
                                    if e_new != e_old:
                                        S_edge[ej, s] += w_ei * (e_new - e_old)
                    if not changed:
                        break

                # n_resolved directly from converged S_edge (zero extra DAG lookups)
                for ai in range(n_ambig):
                    ei = ambig_idx[ai]
                    if sel[ei] > 0:
                        n_resolved += 1
                    else:
                        c_i = exp_cnt[ei]
                        dw = denom_ws[ei]
                        sc_0 = U[ei, 0] + 0.8 * (S_edge[ei, 0] / dw)
                        best_other_sc = -1e18
                        best_other_u = -1e18
                        for r in range(1, c_i):
                            sc_r = U[ei, r] + 0.8 * (S_edge[ei, r] / dw)
                            if sc_r > best_other_sc:
                                best_other_sc = sc_r
                            if U[ei, r] > best_other_u:
                                best_other_u = U[ei, r]
                        if (sc_0 - best_other_sc) > (U[ei, 0] - best_other_u) + 1e-3:
                            n_resolved += 1
            else:
                if sel[0] > 0:
                    n_resolved = 1
                dag_score_gain = max(0.0, U[0, int(sel[0])] - U[0, 0])

        dag_ambig_peak_frac = float(n_ambig) / float(n_exp)
        dag_ambig_resolved_frac = (float(n_resolved) / float(n_ambig)) if n_ambig > 0 else 0.0

        # Record DAG selections and compute per-peak summary features
        exp_int_sum = 0.0
        for ei in range(n_exp):
            i = exp_idx[ei]
            sr = int(sel[ei])
            best_found[k, i] = True
            for e in range(12):
                best_frags[k, i, e] = cf[ei, sr, e]
            best_charges[k, i] = c_qs[i, sr]
            k_found[k, i] = 1
            exp_int_sum += max(0.0, float(peak_ints[i]))
        if exp_int_sum <= 0.0:
            exp_int_sum = 1.0

        pre_dbe = _dbe_12(cand_neutral[k])
        pre_c = float(cand_neutral[k, 0])
        pre_h2c = float(cand_neutral[k, 1]) / pre_c if pre_c > 0.0 else 0.0
        pre_n2c = float(cand_neutral[k, 7]) / (pre_c + 1.0)
        pre_o2c = float(cand_neutral[k, 9]) / (pre_c + 1.0)

        db_f_cnt = 0; db_nl_cnt = 0; db_fnl_cnt = 0
        db_f_int = 0.0; db_nl_int = 0.0; db_fnl_int = 0.0
        cm_f_cnt = 0; cm_nl_cnt = 0; cm_fnl_cnt = 0
        cm_f_int = 0.0; cm_nl_int = 0.0; cm_fnl_int = 0.0
        rad_cnt = 0
        w_dbe = 0.0; w_h2c = 0.0; w_err = 0.0; w_nl_dbe_diff = 0.0

        w_signed_ppm = 0.0
        w_signed_ppm_sq = 0.0
        tight_3ppm_int = 0.0
        frag_n_int = 0.0; frag_o_int = 0.0; frag_s_int = 0.0; frag_halo_int = 0.0; frag_na_int = 0.0
        nl_n_int = 0.0; nl_o_int = 0.0; nl_s_int = 0.0; nl_halo_int = 0.0
        w_frag_n2c = 0.0; w_frag_o2c = 0.0

        w_cm_f_int_sum = 0.0
        w_cm_nl_int_sum = 0.0
        w_cm_fnl_int_sum = 0.0
        w_cm_f_max = 0.0
        w_cm_nl_max = 0.0

        zgt1_int = 0.0
        dbe_half_int = 0.0

        dimer_mono_int = 0.0
        dimer_submono_int = 0.0
        dimer_supermono_int = 0.0
        dimer_mono_flag = 0.0

        ll_c13_sum = 0.0
        ll_cl37_sum = 0.0
        ll_br81_sum = 0.0
        ll_s34_sum = 0.0
        ll_m2_sum = 0.0
        matched_twin_int = 0.0
        total_twin_int = 0.0

        for ei in range(n_exp):
            i = exp_idx[ei]
            sr = int(sel[ei])
            pint = max(0.0, float(peak_ints[i]))
            norm_w = pint / exp_int_sum
            tot_w = pint / total_int
            sel_atoms[ei] = cand_atoms[ei, sr]
            sel_w0[ei] = cand_w0[ei, sr]
            sel_w1[ei] = cand_w1[ei, sr]
            is_mono_ei[ei] = 0
            has_cm_edge[ei] = 0
            max_cm_edge_w[ei] = 0.0
            dp_depth[ei] = 1
            ord_p[ei] = ei
            ord_topo[ei] = ei

            eq_mono = mono_valid
            sub_mono = mono_valid
            eq_nl_neutral = True
            for e in range(12):
                fv = cf[ei, sr, e]
                tmp_f[e] = fv
                nlv = cand_charged[k, e] - fv
                tmp_nl[e] = nlv
                if eq_mono and fv != mono_ion[e]:
                    eq_mono = False
                if sub_mono and fv > mono_ion[e]:
                    sub_mono = False
                if eq_nl_neutral and nlv != cand_neutral[k, e]:
                    eq_nl_neutral = False

            if tmp_f[7] > 0:
                frag_n_int += pint
            if tmp_f[9] > 0:
                frag_o_int += pint
            if tmp_f[11] > 0:
                frag_s_int += pint
            if (tmp_f[2] + tmp_f[3] + tmp_f[4] + tmp_f[5]) > 0:
                frag_halo_int += pint
            if tmp_f[8] > 0:
                frag_na_int += pint

            if tmp_nl[7] > 0:
                nl_n_int += pint
            if tmp_nl[9] > 0:
                nl_o_int += pint
            if tmp_nl[11] > 0:
                nl_s_int += pint
            if (tmp_nl[2] + tmp_nl[3] + tmp_nl[4] + tmp_nl[5]) > 0:
                nl_halo_int += pint

            fc = float(tmp_f[0])
            w_frag_n2c += (float(tmp_f[7]) / (fc + 1.0)) * norm_w
            w_frag_o2c += (float(tmp_f[9]) / (fc + 1.0)) * norm_w

            fdbe = float(c_dbes[i, sr])
            abs_fq_sr = max(1, abs(int(c_qs[i, sr])))
            if ((fdbe + 0.5 * float(abs_fq_sr)) % 1.0) != 0.0:
                rad_cnt += 1
            if fdbe < 0.0:
                dbe_half_int += pint
            if abs_fq_sr > 1:
                zgt1_int += pint
            w_dbe += fdbe * norm_w
            fh2c = float(tmp_f[1]) / fc if fc > 0.0 else pre_h2c
            w_h2c += fh2c * norm_w
            w_nl_dbe_diff += (fdbe - (pre_dbe - fdbe + 1.0)) * norm_w

            fmass = float(c_mzs[i, sr])
            raw_mz = float(peak_mzs[i])
            sppm = ((raw_mz - fmass) / fmass * 1e6) if fmass > 0.0 else 0.0
            err_val = abs(sppm) if ppm else abs(raw_mz - fmass)
            if abs(sppm) <= 3.0:
                tight_3ppm_int += pint

            w_signed_ppm += sppm * norm_w
            w_signed_ppm_sq += (sppm * sppm) * norm_w
            exp_ints_arr[ei] = pint
            exp_sppm_arr[ei] = sppm

            z_err = err_val / max(ms2_tol / 3.0, 1e-6)
            k_fit[k, i] = np.float32(math.exp(-0.5 * min(z_err * z_err, 16.0)))
            p_tail = math.erfc(z_err / 1.41421356237)
            lp = math.log(max(p_tail, 1e-12))
            if lp < -2.0:
                lp = -2.0
            w_err += lp * norm_w

            f_db = cand_f_db[ei, sr] == 1
            nl_db = cand_nl_db[ei, sr] == 1
            f_cm_w = cand_f_cm_w[ei, sr]
            nl_cm_w = cand_nl_cm_w[ei, sr]
            f_cm = f_cm_w > 0.0
            nl_cm = nl_cm_w > 0.0

            if f_db:
                db_f_cnt += 1; db_f_int += pint
            if nl_db:
                db_nl_cnt += 1; db_nl_int += pint
            if f_db or nl_db:
                db_fnl_cnt += 1; db_fnl_int += pint
            if f_db and nl_db:
                k_dbfnl[k, i] = 1
            if f_cm:
                cm_f_cnt += 1; cm_f_int += pint
            if nl_cm:
                cm_nl_cnt += 1; cm_nl_int += pint
            if f_cm or nl_cm:
                cm_fnl_cnt += 1; cm_fnl_int += pint
                k_cm[k, i] = 1

            w_cm_f_int_sum += pint * f_cm_w
            w_cm_nl_int_sum += pint * nl_cm_w
            w_cm_fnl_int_sum += pint * max(f_cm_w, nl_cm_w)
            if f_cm_w > w_cm_f_max:
                w_cm_f_max = f_cm_w
            if nl_cm_w > w_cm_nl_max:
                w_cm_nl_max = nl_cm_w

            if adduct_m >= 2 and mono_valid:
                if eq_mono or eq_nl_neutral:
                    is_mono_ei[ei] = 1
                    dimer_mono_flag = 1.0
                    dimer_mono_int += pint
                if sub_mono:
                    dimer_submono_int += pint
                else:
                    dimer_supermono_int += pint

            ll_c13_sum += tot_w * cand_iso_c13[ei, sr]
            ll_cl37_sum += tot_w * cand_iso_cl37[ei, sr]
            ll_br81_sum += tot_w * cand_iso_br81[ei, sr]
            ll_s34_sum += tot_w * cand_iso_s34[ei, sr]
            ll_m2_sum += tot_w * cand_iso_llr2[ei, sr]
            if peak_iso_obs[i, 0] > 0.5 or peak_iso_obs[i, 3] > 0.5:
                total_twin_int += pint
                if cand_iso_compat[ei, sr] == 1:
                    matched_twin_int += pint

        # Weighted median & std of signed ppm
        for a in range(1, n_exp):
            key_idx = ord_p[a]
            key_val = exp_sppm_arr[key_idx]
            b = a - 1
            while b >= 0 and exp_sppm_arr[ord_p[b]] > key_val:
                ord_p[b + 1] = ord_p[b]
                b -= 1
            ord_p[b + 1] = key_idx
        half_w = 0.5 * exp_int_sum
        cum_w = 0.0
        w_med_ppm = w_signed_ppm
        for a in range(n_exp):
            cum_w += exp_ints_arr[ord_p[a]]
            if cum_w >= half_w:
                w_med_ppm = exp_sppm_arr[ord_p[a]]
                break
        w_std_ppm = math.sqrt(max(w_signed_ppm_sq - w_signed_ppm * w_signed_ppm, 0.0))

        # Step 4: Topological sort by total atom count + DAG structural DP & dimer reachability
        for a in range(1, n_exp):
            key_idx = ord_topo[a]
            key_atoms = sel_atoms[key_idx]
            b = a - 1
            while b >= 0 and sel_atoms[ord_topo[b]] > key_atoms:
                ord_topo[b + 1] = ord_topo[b]
                b -= 1
            ord_topo[b + 1] = key_idx

        sub_cnt = 0
        sub_cm_cnt = 0
        w_sub_cm_sum = 0.0
        dag_int_nest = 0.0
        dag_int_pair_tot = 0.0
        max_chain = 1

        if n_exp > 1:
            diff_obj = 0.0
            if n_ambig > 0:
                for ei in range(n_exp):
                    si = int(sel[ei])
                    if si > 0:
                        diff_obj += w_pk[ei] * (U[ei, si] - U[ei, 0])
            for a in range(n_exp):
                ao = ord_topo[a]
                ia = exp_ints_arr[ao]
                s_ao = int(sel[ao])
                a_ao = sel_atoms[ao]; w0_ao = sel_w0[ao]; w1_ao = sel_w1[ao]
                w_ao = w_pk[ao]; inv_dw_ao = 1.0 / denom_ws[ao]
                for b in range(a + 1, n_exp):
                    bo = ord_topo[b]
                    ib = exp_ints_arr[bo]
                    w_ab = ia * ib
                    dag_int_pair_tot += w_ab
                    s_bo = int(sel[bo])
                    valid_e, nl_w = _dag_pair_nl_idx(
                        cf, ao, s_ao, a_ao, w0_ao, w1_ao,
                        bo, s_bo, sel_atoms[bo], sel_w0[bo], sel_w1[bo],
                        use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                    )
                    if valid_e:
                        sub_cnt += 1
                        dag_int_nest += w_ab
                        cand_d = dp_depth[a] + 1
                        if cand_d > dp_depth[b]:
                            dp_depth[b] = cand_d
                            if cand_d > max_chain:
                                max_chain = cand_d
                        if nl_w > 0.0:
                            sub_cm_cnt += 1
                            w_sub_cm_sum += nl_w
                            has_cm_edge[ao] = 1
                            has_cm_edge[bo] = 1
                            if nl_w > max_cm_edge_w[ao]:
                                max_cm_edge_w[ao] = nl_w
                            if nl_w > max_cm_edge_w[bo]:
                                max_cm_edge_w[bo] = nl_w
                    if n_ambig > 0 and (s_ao > 0 or s_bo > 0):
                        e_sel = (0.5 * (1.0 + 2.0 * nl_w)) if valid_e else 0.0
                        vz, nlz = _dag_pair_nl_idx(
                            cf, ao, 0, cand_atoms[ao, 0], cand_w0[ao, 0], cand_w1[ao, 0],
                            bo, 0, cand_atoms[bo, 0], cand_w0[bo, 0], cand_w1[bo, 0],
                            use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                        )
                        e_z = (0.5 * (1.0 + 2.0 * nlz)) if vz else 0.0
                        if e_sel != e_z:
                            diff_obj += 0.4 * w_ao * w_pk[bo] * (inv_dw_ao + 1.0 / denom_ws[bo]) * (e_sel - e_z)

            if n_ambig > 0:
                dag_score_gain = max(0.0, diff_obj / max(W_tot, 1e-12))

            denom = float(n_exp * (n_exp - 1))
            sub_score = 2.0 * sub_cnt / denom
            sub_cm_score = 2.0 * sub_cm_cnt / denom
            w_sub_cm_score = 2.0 * w_sub_cm_sum / denom
            dag_int_nest_frac = dag_int_nest / max(dag_int_pair_tot, 1e-12)
            cm_edge_int = 0.0
            w_cm_edge_int = 0.0
            for ei in range(n_exp):
                if has_cm_edge[ei] == 1:
                    cm_edge_int += exp_ints_arr[ei]
                w_cm_edge_int += exp_ints_arr[ei] * max_cm_edge_w[ei]
            dag_cm_int_sup = cm_edge_int / exp_int_sum
            w_dag_cm_int_sup = w_cm_edge_int / exp_int_sum
            dag_chain_frac = float(max_chain) / float(n_exp)
        else:
            sub_score = 0.0
            sub_cm_score = 0.0
            w_sub_cm_score = 0.0
            dag_int_nest_frac = 0.0
            dag_cm_int_sup = 0.0
            w_dag_cm_int_sup = 0.0
            dag_chain_frac = 0.0

        dimer_mono_dag_sup = 0.0
        if adduct_m >= 2 and mono_valid:
            for ei in range(n_exp):
                mono_anc[ei] = is_mono_ei[ei]
            for b in range(n_exp - 1, -1, -1):
                bo = ord_topo[b]
                if mono_anc[bo] == 0:
                    continue
                s_bo = int(sel[bo])
                a_bo = sel_atoms[bo]; w0_bo = sel_w0[bo]; w1_bo = sel_w1[bo]
                for a in range(b - 1, -1, -1):
                    ao = ord_topo[a]
                    if mono_anc[ao] == 1:
                        continue
                    valid_e, _ = _dag_pair_nl_idx(
                        cf, ao, int(sel[ao]), sel_atoms[ao], sel_w0[ao], sel_w1[ao],
                        bo, s_bo, a_bo, w0_bo, w1_bo,
                        use_swar, allow_low_op_k, common_loss_keys, common_loss_key_weights, loss_bloom, n_cl,
                    )
                    if valid_e:
                        mono_anc[ao] = 1
            mono_anc_int = 0.0
            for ei in range(n_exp):
                if mono_anc[ei] == 1:
                    mono_anc_int += exp_ints_arr[ei]
            dimer_mono_dag_sup = mono_anc_int / exp_int_sum

        inv_nv = 1.0 / float(n_v)
        inv_ti = 1.0 / total_int
        inv_ei = 1.0 / exp_int_sum
        exp_cnt_pct = float(n_exp) * inv_nv
        exp_int_pct = exp_int_sum * inv_ti

        ms2_feats[k, 0] = np.float32(exp_cnt_pct)
        ms2_feats[k, 1] = np.float32(exp_int_pct)
        ms2_feats[k, 2] = np.float32(float(db_f_cnt) * inv_nv)
        ms2_feats[k, 3] = np.float32(float(db_nl_cnt) * inv_nv)
        ms2_feats[k, 4] = np.float32(float(db_fnl_cnt) * inv_nv)
        ms2_feats[k, 5] = np.float32(db_f_int * inv_ti)
        ms2_feats[k, 6] = np.float32(db_nl_int * inv_ti)
        ms2_feats[k, 7] = np.float32(db_fnl_int * inv_ti)
        ms2_feats[k, 8] = np.float32(float(cm_f_cnt) * inv_nv)
        ms2_feats[k, 9] = np.float32(float(cm_nl_cnt) * inv_nv)
        ms2_feats[k, 10] = np.float32(float(cm_fnl_cnt) * inv_nv)
        ms2_feats[k, 11] = np.float32(cm_f_int * inv_ti)
        ms2_feats[k, 12] = np.float32(cm_nl_int * inv_ti)
        ms2_feats[k, 13] = np.float32(cm_fnl_int * inv_ti)
        ms2_feats[k, 14] = np.float32(sub_score)
        ms2_feats[k, 15] = np.float32(sub_cm_score)
        ms2_feats[k, 16] = np.float32(float(rad_cnt) / float(n_exp))
        ms2_feats[k, 17] = np.float32(w_dbe)
        ms2_feats[k, 18] = np.float32(w_h2c)
        ms2_feats[k, 19] = np.float32(w_err)
        ms2_feats[k, 20] = np.float32(w_nl_dbe_diff)
        ms2_feats[k, 21] = np.float32(float(n_v))
        ms2_feats[k, 22] = np.float32(math.sqrt(exp_cnt_pct))
        ms2_feats[k, 23] = np.float32(math.sqrt(exp_int_pct))

        ms2_feats[k, 24] = np.float32(max(-30.0, min(30.0, w_signed_ppm)))
        ms2_feats[k, 25] = np.float32(max(-30.0, min(30.0, w_med_ppm)))
        ms2_feats[k, 26] = np.float32(min(30.0, w_std_ppm))
        ms2_feats[k, 27] = np.float32(tight_3ppm_int * inv_ti)

        ms2_feats[k, 34] = np.float32(dag_cm_int_sup)
        ms2_feats[k, 35] = np.float32(dag_chain_frac)
        ms2_feats[k, 36] = np.float32(dag_int_nest_frac)

        ms2_feats[k, 37] = np.float32(frag_n_int * inv_ei)
        ms2_feats[k, 38] = np.float32(frag_o_int * inv_ei)
        ms2_feats[k, 39] = np.float32(frag_s_int * inv_ei)
        ms2_feats[k, 40] = np.float32(frag_halo_int * inv_ei)
        ms2_feats[k, 41] = np.float32(frag_na_int * inv_ei)
        ms2_feats[k, 42] = np.float32(nl_n_int * inv_ei)
        ms2_feats[k, 43] = np.float32(nl_o_int * inv_ei)
        ms2_feats[k, 44] = np.float32(nl_s_int * inv_ei)
        ms2_feats[k, 45] = np.float32(nl_halo_int * inv_ei)
        ms2_feats[k, 46] = np.float32(w_frag_n2c - pre_n2c)
        ms2_feats[k, 47] = np.float32(w_frag_o2c - pre_o2c)

        ms2_feats[k, 48] = np.float32(dag_score_gain)
        ms2_feats[k, 49] = np.float32(dag_ambig_resolved_frac)
        ms2_feats[k, 50] = np.float32(dag_ambig_peak_frac)

        ms2_feats[k, 51] = np.float32(w_cm_f_int_sum * inv_ti)
        ms2_feats[k, 52] = np.float32(w_cm_nl_int_sum * inv_ti)
        ms2_feats[k, 53] = np.float32(w_cm_fnl_int_sum * inv_ti)
        ms2_feats[k, 54] = np.float32(w_cm_f_int_sum * inv_ei)
        ms2_feats[k, 55] = np.float32(w_cm_nl_int_sum * inv_ei)
        ms2_feats[k, 56] = np.float32(w_cm_f_max)
        ms2_feats[k, 57] = np.float32(w_cm_nl_max)
        ms2_feats[k, 58] = np.float32(w_sub_cm_score)
        ms2_feats[k, 59] = np.float32(w_dag_cm_int_sup)

        ms2_feats[k, 60] = np.float32(zgt1_int * inv_ei)
        ms2_feats[k, 61] = np.float32(dbe_half_int * inv_ei)

        if adduct_m >= 2 and mono_valid:
            ms2_feats[k, 62] = np.float32(dimer_mono_flag)
            ms2_feats[k, 63] = np.float32(dimer_mono_int * inv_ei)
            ms2_feats[k, 64] = np.float32(dimer_submono_int * inv_ei)
            ms2_feats[k, 65] = np.float32(dimer_supermono_int * inv_ei)
            ms2_feats[k, 66] = np.float32(dimer_mono_dag_sup)

        c13_cl = max(-10.0, min(10.0, ll_c13_sum))
        cl37_cl = max(-10.0, min(10.0, ll_cl37_sum))
        br81_cl = max(-10.0, min(10.0, ll_br81_sum))
        s34_cl = max(-10.0, min(10.0, ll_s34_sum))
        tot_cl = max(-15.0, min(15.0, c13_cl + max(-10.0, min(10.0, ll_m2_sum))))
        ms2_feats[k, 67] = np.float32(c13_cl)
        ms2_feats[k, 68] = np.float32(cl37_cl)
        ms2_feats[k, 69] = np.float32(br81_cl)
        ms2_feats[k, 70] = np.float32(s34_cl)
        ms2_feats[k, 71] = np.float32(tot_cl)
        ms2_feats[k, 72] = np.float32(matched_twin_int / total_twin_int) if total_twin_int > 1e-12 else np.float32(0.0)

    # Step 6: Pool-IDF on DAG-chosen best_frags
    inv_K = 1.0 / float(K)
    idf_exp = np.empty(n_v, dtype=np.float64)
    idf_db = np.empty(n_v, dtype=np.float64)
    idf_cm = np.empty(n_v, dtype=np.float64)
    is_disc = np.zeros(n_v, dtype=np.uint8)
    tot_w_idf_exp = 0.0; tot_w_idf_db = 0.0; tot_w_idf_cm = 0.0; tot_w_disc = 0.0
    for i in range(n_v):
        c_f = 0; c_d = 0; c_c = 0
        for k in range(K):
            c_f += k_found[k, i]
            c_d += k_dbfnl[k, i]
            c_c += k_cm[k, i]
        df_f = float(c_f) * inv_K
        df_d = float(c_d) * inv_K
        df_c = float(c_c) * inv_K
        ie = -math.log(max(df_f, inv_K))
        idb = -math.log(max(df_d, inv_K))
        icm = -math.log(max(df_c, inv_K))
        idf_exp[i] = ie; idf_db[i] = idb; idf_cm[i] = icm
        pint = max(0.0, float(peak_ints[i]))
        tot_w_idf_exp += pint * ie
        tot_w_idf_db += pint * idb
        tot_w_idf_cm += pint * icm
        if df_f > 0.0 and df_f <= 0.45:
            is_disc[i] = 1
            tot_w_disc += pint

    for k in range(K):
        s_ie = 0.0; s_idb = 0.0; s_icm = 0.0; s_disc = 0.0; s_fit_idf = 0.0; best_disc = 0.0
        for i in range(n_v):
            pint = max(0.0, float(peak_ints[i]))
            if k_found[k, i] == 1:
                s_ie += pint * idf_exp[i]
                s_fit_idf += pint * idf_exp[i] * float(k_fit[k, i])
                if is_disc[i] == 1:
                    s_disc += pint
                    if pint > best_disc:
                        best_disc = pint
            if k_dbfnl[k, i] == 1:
                s_idb += pint * idf_db[i]
            if k_cm[k, i] == 1:
                s_icm += pint * idf_cm[i]
        ms2_feats[k, 28] = np.float32(s_ie / tot_w_idf_exp) if tot_w_idf_exp > 1e-12 else np.float32(0.0)
        ms2_feats[k, 29] = np.float32(s_disc / tot_w_disc) if tot_w_disc > 1e-12 else np.float32(0.0)
        ms2_feats[k, 30] = np.float32(s_idb / tot_w_idf_db) if tot_w_idf_db > 1e-12 else np.float32(0.0)
        ms2_feats[k, 31] = np.float32(s_icm / tot_w_idf_cm) if tot_w_idf_cm > 1e-12 else np.float32(0.0)
        ms2_feats[k, 32] = np.float32(s_fit_idf / tot_w_idf_exp) if tot_w_idf_exp > 1e-12 else np.float32(0.0)
        ms2_feats[k, 33] = np.float32(best_disc)

    return ms2_feats, best_frags, best_found, best_charges


def compute_ms2_evidence_fast_v4(
    cand_neutral: np.ndarray,
    cand_charged: np.ndarray,
    peak_mzs: np.ndarray,
    peak_ints: np.ndarray,
    n_valid_peaks: int,
    adduct_charge: int,
    adduct_m: int,
    adduct_net: np.ndarray,
    ppm: bool,
    ms2_tol: float,
    b_mass: np.ndarray, b_form: np.ndarray, b_idx: np.ndarray,
    h_mass: np.ndarray, h_form: np.ndarray, h_idx: np.ndarray,
    common_loss_keys: np.ndarray,
    common_loss_key_weights: np.ndarray,
    common_frag_keys: np.ndarray,
    common_frag_key_weights: np.ndarray,
    peak_iso_obs: Optional[np.ndarray] = None,
    ms2_iso_window_open: float = 0.0,
    cand_db: Optional[np.ndarray] = None,
    top_m: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 74-dim Stage-2 v2.1 MS2 evidence features + DAG-chosen subformula assignments."""
    cn = np.ascontiguousarray(cand_neutral, dtype=np.int16)
    cc = np.ascontiguousarray(cand_charged, dtype=np.int16)
    pm64 = np.ascontiguousarray(peak_mzs, dtype=np.float64)
    pi64 = np.ascontiguousarray(peak_ints, dtype=np.float64)
    anet = np.ascontiguousarray(adduct_net, dtype=np.int16)
    n_v = max(0, min(int(n_valid_peaks), len(pm64), len(pi64)))
    cl_k = np.ascontiguousarray(common_loss_keys, dtype=np.uint64)
    cl_w = np.ascontiguousarray(common_loss_key_weights, dtype=np.float32)
    cf_k = np.ascontiguousarray(common_frag_keys, dtype=np.uint64)
    cf_w = np.ascontiguousarray(common_frag_key_weights, dtype=np.float32)

    if peak_iso_obs is None:
        iso_obs = np.zeros((max(n_v, 1), 7), dtype=np.float32)
    else:
        iso_obs = np.ascontiguousarray(peak_iso_obs, dtype=np.float32)
        if iso_obs.shape[0] < max(n_v, 1):
            padded = np.zeros((max(n_v, 1), 7), dtype=np.float32)
            padded[:iso_obs.shape[0]] = iso_obs
            iso_obs = padded

    if cand_db is None:
        cdb = np.zeros(cn.shape[0], dtype=np.int8)
    else:
        cdb = np.ascontiguousarray(cand_db, dtype=np.int8)

    return _compute_ms2_evidence_fast_v4_core(
        cn, cc, pm64, pi64, n_v,
        int(adduct_charge), max(1, int(adduct_m)), anet,
        bool(ppm), float(ms2_tol),
        b_mass, b_form, b_idx,
        h_mass, h_form, h_idx,
        cl_k, cl_w, cf_k, cf_w,
        iso_obs, float(ms2_iso_window_open), cdb, max(1, int(top_m)),
    )


@njit(cache=True, nogil=True)
def compute_ms1_features_numba(
    cand_charged: np.ndarray,
    exp_iso_ints: np.ndarray,
    exp_iso_mzs: np.ndarray,
    n_exp_iso: int,
    abs_charge: int,
):
    """Compute 12-dim rich MS1 isotope-fit features for (K, 12) charged candidates."""
    K = cand_charged.shape[0]
    out = np.zeros((K, MS1_FEAT_DIM), dtype=np.float32)
    if n_exp_iso <= 1 or K == 0:
        return out

    n_use = min(n_exp_iso, 4)
    exp_p = np.zeros(4, dtype=np.float64)
    exp_sum = 0.0
    for j in range(n_use):
        v = max(float(exp_iso_ints[j]), 0.0)
        exp_p[j] = v
        exp_sum += v
    if exp_sum <= 0.0 or exp_p[0] <= 0.0:
        return out

    exp_norm = exp_p / exp_sum
    exp_r1 = exp_p[1] / exp_p[0] if n_use >= 2 else 0.0
    exp_r2 = exp_p[2] / exp_p[0] if n_use >= 3 else 0.0
    exp_r3 = exp_p[3] / exp_p[0] if n_use >= 4 else 0.0

    has_mz = len(exp_iso_mzs) >= n_use and exp_iso_mzs[0] > 0.0
    obs_dm1 = (exp_iso_mzs[1] - exp_iso_mzs[0]) * abs_charge if (has_mz and n_use >= 2 and exp_iso_mzs[1] > 0) else 0.0
    obs_dm2 = (exp_iso_mzs[2] - exp_iso_mzs[0]) * abs_charge if (has_mz and n_use >= 3 and exp_iso_mzs[2] > 0) else 0.0

    max_sim = -1e9
    for k in range(K):
        dp, shifts = calc_isotope_envelope_numba(cand_charged[k])
        th_sum = 0.0
        for j in range(n_use):
            th_sum += dp[j]
        if th_sum <= 0.0 or dp[0] <= 1e-12:
            continue
        l1_diff = 0.0
        for j in range(n_use):
            l1_diff += abs(exp_norm[j] - dp[j] / th_sum)
        sim = 1.0 - l1_diff
        if sim > max_sim:
            max_sim = sim

        th_r1 = dp[1] / dp[0]
        th_r2 = dp[2] / dp[0]
        th_r3 = dp[3] / dp[0]

        e1 = (exp_r1 - th_r1) / (0.05 + th_r1) if n_use >= 2 else 0.0
        e2 = (exp_r2 - th_r2) / (0.05 + th_r2) if n_use >= 3 else 0.0
        e3 = (exp_r3 - th_r3) / (0.05 + th_r3) if n_use >= 4 else 0.0

        iso_ll = 0.0
        if n_use >= 2:
            s1 = 0.025 + 0.12 * th_r1
            iso_ll -= 0.5 * min(((exp_r1 - th_r1) / s1) ** 2, 25.0)
        if n_use >= 3:
            s2 = 0.020 + 0.15 * th_r2
            iso_ll -= 0.5 * min(((exp_r2 - th_r2) / s2) ** 2, 25.0)
        if n_use >= 4:
            s3 = 0.020 + 0.20 * th_r3
            iso_ll -= 0.5 * min(((exp_r3 - th_r3) / s3) ** 2, 25.0)

        m1_mda = 0.0
        if obs_dm1 > 0.5 and exp_r1 > 0.02 and shifts[1] > 0.5:
            m1_mda = max(-20.0, min(20.0, (obs_dm1 - shifts[1]) * 1000.0)) / 10.0
        m2_mda = 0.0
        if obs_dm2 > 1.5 and exp_r2 > 0.02 and shifts[2] > 1.5:
            m2_mda = max(-20.0, min(20.0, (obs_dm2 - shifts[2]) * 1000.0)) / 10.0

        out[k, 0] = 1.0
        out[k, 1] = float(n_use) / 4.0
        out[k, 2] = float(sim)
        out[k, 3] = float(min(abs(e1), 5.0))
        out[k, 4] = float(min(abs(e2), 5.0))
        out[k, 5] = float(min(abs(e3), 5.0))
        out[k, 6] = float(max(-5.0, min(5.0, e1)))
        out[k, 7] = float(max(-5.0, min(5.0, e2)))
        out[k, 8] = float(iso_ll) / 10.0
        out[k, 9] = float(m1_mda)
        out[k, 10] = float(m2_mda)
        out[k, 11] = 0.0

    if max_sim > -1e8:
        for k in range(K):
            out[k, 11] = float(out[k, 2] - max_sim)
    return out


# -----------------------------------------------------------------------------
# General Exact-Mass Spectral Summary (32 dims) + Universal Query Meta (60 dims)
# -----------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def general_chemistry_summary_numba(
    mzs: np.ndarray,
    ints: np.ndarray,
    precursor_mz: float,
    charge: int,
    ms2_tol_ppm: float = 20.0,
    ppm: bool = True,
    ms2_tol: float = 0.01,
) -> np.ndarray:
    """32-dim general exact-mass chemistry summary across pos/neg & all 12 elements."""
    out = np.zeros(32, dtype=np.float32)
    n_raw = len(mzs)
    if n_raw == 0 or not math.isfinite(precursor_mz) or precursor_mz <= 0.0:
        return out

    abs_q = abs(charge)
    if abs_q < 1:
        abs_q = 1
    prec_eff = precursor_mz * float(abs_q)
    mz_upper = prec_eff - 0.5

    max_int = 0.0
    for i in range(n_raw):
        m = mzs[i]; v = ints[i]
        if math.isfinite(m) and math.isfinite(v) and m > 0.0 and v > 0.0 and m < mz_upper:
            if abs_q > 1 and precursor_mz - 0.5 <= m <= precursor_mz + 4.5:
                continue
            if v > max_int:
                max_int = v
    if max_int <= 0.0:
        return out

    cut = max_int * 0.001
    cnt = 0
    for i in range(n_raw):
        m = mzs[i]; v = ints[i]
        if math.isfinite(m) and math.isfinite(v) and m > 0.0 and v >= cut and m < mz_upper:
            if abs_q > 1 and precursor_mz - 0.5 <= m <= precursor_mz + 4.5:
                continue
            cnt += 1
    if cnt == 0:
        return out

    pm = np.empty(cnt, dtype=np.float64)
    pv = np.empty(cnt, dtype=np.float64)
    c = 0
    for i in range(n_raw):
        m = mzs[i]; v = ints[i]
        if math.isfinite(m) and math.isfinite(v) and m > 0.0 and v >= cut and m < mz_upper:
            if abs_q > 1 and precursor_mz - 0.5 <= m <= precursor_mz + 4.5:
                continue
            pm[c] = m; pv[c] = v; c += 1

    if cnt > 128:
        order = np.argsort(-pv)
        pm = pm[order[:128]]; pv = pv[order[:128]]; cnt = 128

    wsum = 0.0; wmax = 0.0
    for i in range(cnt):
        wsum += pv[i]
        if pv[i] > wmax:
            wmax = pv[i]
    w = pv / max(wsum, 1e-12)

    f_mz = 0.0; f_def = 0.0; f_abs = 0.0; f_neg = 0.0
    for i in range(cnt):
        d = pm[i] - round(pm[i])
        f_mz += w[i] * pm[i]; f_def += w[i] * d; f_abs += w[i] * abs(d)
        if d < 0.0:
            f_neg += w[i]
    f_var = 0.0
    for i in range(cnt):
        d = pm[i] - round(pm[i])
        f_var += w[i] * (d - f_def) ** 2

    out[0] = math.log1p(cnt) / 6.0
    out[1] = f_mz / 1000.0
    out[2] = f_def
    out[3] = math.sqrt(max(f_var, 0.0))
    out[4] = f_abs
    out[5] = f_neg

    l_mz = 0.0; l_def = 0.0; l_neg = 0.0
    for i in range(cnt):
        ls = prec_eff - pm[i]
        d = ls - round(ls)
        l_mz += w[i] * ls; l_def += w[i] * d
        if d < 0.0:
            l_neg += w[i]
    l_var = 0.0
    for i in range(cnt):
        ls = prec_eff - pm[i]
        d = ls - round(ls)
        l_var += w[i] * (d - l_def) ** 2

    out[6] = l_mz / 1000.0
    out[7] = l_def
    out[8] = math.sqrt(max(l_var, 0.0))
    out[9] = l_neg

    if cnt > 64:
        ord64 = np.argsort(-pv)[:64]
        sm = pm[ord64]; sv = pv[ord64]; sw = w[ord64]
    else:
        sm = pm; sv = pv; sw = w
    ord_m = np.argsort(sm)
    sm = sm[ord_m]; sv = sv[ord_m]; sw = sw[ord_m]
    n64 = len(sm)

    pair_tot = 1e-12
    delta_hits = np.zeros(14, dtype=np.float64)
    for i in range(n64):
        ls = prec_eff - sm[i]
        tol = max(0.0025, prec_eff * ms2_tol_ppm * 1e-6) if ppm else max(0.0025, ms2_tol)
        wi = sw[i]
        pair_tot += wi
        for d_idx in range(14):
            if abs(ls - UNIVERSAL_DELTAS[d_idx]) <= tol:
                delta_hits[d_idx] += wi

    iso_13c = 0.0; iso_37cl = 0.0; iso_81br = 0.0; iso_34s = 0.0
    for i in range(n64):
        mi = sm[i]; vi = sv[i]; wi = sw[i]
        for j in range(i + 1, n64):
            diff = sm[j] - mi
            if diff > 130.0:
                break
            pw = math.sqrt(wi * sw[j])
            pair_tot += pw
            tol = max(0.0025, math.hypot(mi, sm[j]) * ms2_tol_ppm * 1e-6) if ppm else max(0.0025, ms2_tol * 1.4142135623730951)
            for d_idx in range(14):
                if abs(diff - UNIVERSAL_DELTAS[d_idx]) <= tol:
                    delta_hits[d_idx] += pw
            if diff < 2.2:
                ratio = sv[j] / max(vi, 1e-12)
                if abs(diff - 1.003355) <= tol and ratio < 1.2:
                    iso_13c += pw
                if abs(diff - 1.997050) <= tol and 0.10 <= ratio <= 1.2:
                    lr = math.log(ratio / 0.32)
                    iso_37cl += pw * math.exp(-0.5 * (lr / 0.5) ** 2)
                if abs(diff - 1.997952) <= tol and 0.35 <= ratio <= 2.2:
                    lr = math.log(ratio / 0.97)
                    iso_81br += pw * math.exp(-0.5 * (lr / 0.45) ** 2)
                if abs(diff - 1.995796) <= tol and 0.01 <= ratio <= 0.25:
                    lr = math.log(ratio / 0.045)
                    iso_34s += pw * math.exp(-0.5 * (lr / 0.6) ** 2)

    for d_idx in range(14):
        out[10 + d_idx] = math.log1p(10.0 * delta_hits[d_idx] / pair_tot)

    out[24] = math.log1p(10.0 * iso_13c / pair_tot)
    out[25] = math.log1p(10.0 * iso_37cl / pair_tot)
    out[26] = math.log1p(10.0 * iso_81br / pair_tot)
    out[27] = math.log1p(10.0 * iso_34s / pair_tot)

    sgn = 1.0 if charge > 0 else -1.0
    hal_w = 0.0; oxy_w = 0.0
    for i in range(n64):
        m = sm[i]
        tol = max(0.0025, m * ms2_tol_ppm * 1e-6) if ppm else max(0.0025, ms2_tol)
        for hm in HALIDE_NEUTRAL_MASSES:
            if abs(m - (hm - sgn * MASS_E)) <= tol:
                hal_w += sw[i]
        for om in OXYANION_NEUTRAL_MASSES:
            if abs(m - (om - sgn * MASS_E)) <= tol:
                oxy_w += sw[i]
    out[28] = hal_w
    out[29] = oxy_w

    ent = 0.0
    if cnt > 1:
        for i in range(cnt):
            if w[i] > 1e-12:
                ent -= w[i] * math.log(w[i])
        ent /= math.log(float(cnt))
    out[30] = ent
    out[31] = wmax / max(wsum, 1e-12)
    return out


def build_query_meta_60(
    mzs: np.ndarray,
    ints: np.ndarray,
    precursor_mz: float,
    adduct_net_counts: np.ndarray,
    adduct_charge: int,
    adduct_m: int,
    adduct_mass: float,
    instrument: Optional[str] = None,
    collision_energy: Optional[float] = None,
    ms2_tol_ppm: float = 20.0,
    zero_mdef: bool = False,
    ppm: bool = True,
    ms2_tol: Optional[float] = None,
) -> np.ndarray:
    """Build 60-dim universal query_meta = 28-dim adduct/precursor/inst/CE + 32-dim general chemistry."""
    meta = np.zeros(QUERY_META_60_DIM, dtype=np.float32)
    meta[:12] = np.asarray(adduct_net_counts, dtype=np.float32) / 4.0
    meta[12] = float(adduct_charge)
    meta[13] = float(adduct_m) / 2.0
    meta[14] = 1.0 if adduct_charge > 0 else 0.0
    meta[15] = float(adduct_mass) / 50.0

    if math.isfinite(precursor_mz) and precursor_mz > 0.0 and math.isfinite(adduct_mass):
        m_est = (precursor_mz * abs(adduct_charge) - adduct_mass + adduct_charge * MASS_E) / max(adduct_m, 1)
        m_est = max(m_est, 1.0)
        if math.isfinite(m_est):
            two_pi = 2.0 * math.pi
            meta[16] = 0.0 if zero_mdef else float(m_est - round(m_est))
            meta[17] = math.sin(two_pi * m_est)
            meta[18] = math.cos(two_pi * m_est)
            meta[19] = math.sin(two_pi * m_est / 0.1)
            meta[20] = math.cos(two_pi * m_est / 0.1)
            meta[21] = math.log1p(m_est / 500.0)

    inst = str(instrument or '').strip().lower()
    if 'orbitrap' in inst or 'qexactive' in inst or 'hcd' in inst:
        meta[22] = 1.0
    elif 'tof' in inst:
        meta[23] = 1.0
    elif 'fticr' in inst or 'ftms' in inst or 'ft' in inst:
        meta[24] = 1.0
    else:
        meta[25] = 1.0

    if collision_energy is not None and math.isfinite(collision_energy) and collision_energy >= 0:
        meta[26] = min(float(collision_energy) / 100.0, 2.0)
        meta[27] = 1.0

    if math.isfinite(precursor_mz) and precursor_mz > 0.0:
        mzs64 = np.asarray(mzs, dtype=np.float64)
        ints64 = np.asarray(ints, dtype=np.float64)
        valid = np.isfinite(mzs64) & np.isfinite(ints64) & (mzs64 > 0.0) & (ints64 > 0.0)
        mzs64 = np.ascontiguousarray(mzs64[valid], dtype=np.float64)
        ints64 = np.ascontiguousarray(ints64[valid], dtype=np.float64)
        meta[28:60] = general_chemistry_summary_numba(
            mzs64, ints64, float(precursor_mz), int(adduct_charge), float(ms2_tol_ppm),
            bool(ppm), float(ms2_tol if ms2_tol is not None else 0.01),
        )
    return meta


def _materialize_int16(obj) -> np.ndarray:
    """Stream a Database Array directly into a contiguous int16 ndarray without int64 spikes."""
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj, dtype=np.int16)
    db = getattr(obj, 'database', None)
    name = getattr(obj, 'name', None)
    if db is not None and name is not None:
        spec = db.manifest['arrays'][name]
        out = np.empty(tuple(spec['shape']), dtype=np.int16)
        offset = 0
        for idx, blk in enumerate(spec['blocks']):
            rows = int(blk['rows'])
            out[offset:offset + rows] = db.rows(name, idx, 0, rows)
            offset += rows
        db._cache.clear()
        db._cached_bytes = 0
        return out
    return np.ascontiguousarray(obj[:], dtype=np.int16)


def _materialize_float64(obj) -> np.ndarray:
    """Stream a 1D Database Array directly into a contiguous float64 ndarray."""
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj, dtype=np.float64)
    db = getattr(obj, 'database', None)
    name = getattr(obj, 'name', None)
    if db is not None and name is not None:
        out = np.ascontiguousarray(db.materialize(name), dtype=np.float64)
        db._cache.clear()
        db._cached_bytes = 0
        return out
    return np.ascontiguousarray(obj[:], dtype=np.float64)


class FastFormulaStore:
    """In-RAM contiguous int16 formula store + packed common-loss keys built lazily from gd."""

    def __init__(self, gd: dict):
        self.basic_mass = _materialize_float64(gd['basic_db_mass'])
        self.basic_idx = np.ascontiguousarray(gd['basic_db_idx'], dtype=np.int64)
        self.basic_form = _materialize_int16(gd['basic_db_formula'])

        self.halogen_mass = _materialize_float64(gd['halogen_db_mass'])
        self.halogen_idx = np.ascontiguousarray(gd['halogen_db_idx'], dtype=np.int64)
        self.halogen_form = _materialize_int16(gd['halogen_db_formula'])

        self.common_frag_db = _materialize_int16(gd['common_frag_db'])
        cl = _materialize_int16(gd['common_loss_db'])
        self.common_loss_keys, self.common_loss_key_weights = _build_common_key_table(
            cl, gd.get('common_loss_weights')
        )
        self.common_frag_keys, self.common_frag_key_weights = _build_common_key_table(
            self.common_frag_db, gd.get('common_frag_weights')
        )


def get_fast_store(gd: dict) -> FastFormulaStore:
    """Return cached FastFormulaStore for a dependencies dict, materializing once."""
    store = gd.get('_fast_store')
    if store is None:
        store = FastFormulaStore(gd)
        gd['_fast_store'] = store
    return store


def get_common_loss_keys(gd: dict) -> np.ndarray:
    """Return cached sorted uint64 packed common_loss keys without materializing full formula DB."""
    keys = gd.get('_common_loss_keys')
    if keys is None:
        cl_obj = gd['common_loss_db']
        cl = np.ascontiguousarray(
            cl_obj[:] if not isinstance(cl_obj, np.ndarray) else cl_obj, dtype=np.int16
        )
        if len(cl) > 0:
            keys = np.ascontiguousarray(np.unique(np.array([pack_common_key(row) for row in cl], dtype=np.uint64)))
        else:
            keys = np.empty(0, dtype=np.uint64)
        gd['_common_loss_keys'] = keys
    return keys
