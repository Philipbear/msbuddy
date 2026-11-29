# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""
File: query.py
Author: Shipei Xing
Email: sxing@fudan.edu.cn
GitHub: Philipbear
Description: query mass in database
"""

from math import floor
from typing import List, Tuple, Union

import numpy as np
from numba import njit

from msbuddy.base import Adduct, Formula, calc_formula_dbe

# constants
na_h_delta = 22.989769 - 1.007825
k_h_delta = 38.963707 - 1.007825


def _mass_bin_bounds(target_mass: float, mass_tol: float) -> Tuple[int, int]:
    """Return an inclusive mass window as a half-open range of index bins."""
    return floor((target_mass - mass_tol) * 10), floor((target_mass + mass_tol) * 10) + 1


def _get_formula_db_idx(start_idx, end_idx, db_mode: int, gd) -> Tuple[int, int]:
    """
    get formula database index
    :param start_idx: start index of candidate space
    :param end_idx: end index of candidate space
    :param db_mode: database label (0: basic, 1: halogen)
    :param gd: global dependencies dictionary
    :return: database start index, database end index
    """
    prefix = 'basic' if db_mode == 0 else 'halogen'
    index = gd[f'{prefix}_db_idx']
    masses = gd[f'{prefix}_db_mass']
    if not len(index):
        return 0, len(masses)

    # The index ends at 1499.9 Da, but the database can extend beyond it.
    # Scan the unindexed tail when needed and clamp negative bounds to zero.
    db_start_idx = 0 if start_idx <= 0 else index[min(start_idx, len(index) - 1)]
    if end_idx <= 0:
        db_end_idx = 0
    elif end_idx >= len(index):
        db_end_idx = len(masses)
    else:
        db_end_idx = index[end_idx]
    return int(db_start_idx), int(db_end_idx)


def _matching_database_rows(prefix, start, end, target_mass, mass_tol, gd):
    """Filter resident masses before decoding any formula rows."""
    masses = gd[prefix + '_db_mass'][start:end]
    selected = np.flatnonzero(np.abs(masses - target_mass) <= mass_tol)
    formulas = gd[prefix + '_db_formula']
    if not len(selected):
        return masses[:0], formulas[:0]
    left, right = int(selected[0]), int(selected[-1]) + 1
    if right - left == len(selected):
        return masses[left:right], formulas[start + left:start + right]
    return masses[selected], formulas[selected + start]


def query_neutral_mass(mass: float, mz_tol: float, ppm: bool, halogen: bool, gd) -> List[Formula]:
    """
    search neutral mass in neutral formula database
    :param mass: mass to search
    :param mz_tol: mass tolerance
    :param ppm: whether ppm is used
    :param halogen: whether halogen is considered
    :param gd: global dependencies dictionary
    :return: list of Formula
    """
    mass = float(mass)
    # calculate mass tolerance
    mass_tol = mass * mz_tol / 1e6 if ppm else mz_tol
    # search in database
    target_mass = mass
    # formulas to return
    formulas = []

    # query database, quick filter by in-memory index array
    start_idx, end_idx = _mass_bin_bounds(target_mass, mass_tol)

    db_start_idx, db_end_idx = _get_formula_db_idx(start_idx, end_idx, 0, gd)
    results_basic_mass, results_basic_formula = _matching_database_rows('basic', db_start_idx, db_end_idx, target_mass, mass_tol, gd)
    forms_basic = _func_a(results_basic_mass, results_basic_formula, target_mass, mass_tol, None)
    formulas.extend(forms_basic)

    if halogen:
        db_start_idx, db_end_idx = _get_formula_db_idx(start_idx, end_idx, 1, gd)
        results_halogen_mass, results_halogen_formula = _matching_database_rows('halogen', db_start_idx, db_end_idx, target_mass, mass_tol, gd)
        forms_halogen = _func_a(results_halogen_mass, results_halogen_formula, target_mass, mass_tol, None)
        formulas.extend(forms_halogen)

    return formulas


def check_formula_existence(form_arr, pos_mode: bool, frag: bool, gd) -> Tuple[bool, bool]:
    """
    check whether this formula exists in the database
    :param form_arr: 12-dim array
    :param pos_mode: whether this is a frag in positive ion mode
    :param frag: whether this is a fragment ion or neutral loss
    :param gd: global dependencies dictionary
    :return: True if this formula exists in the database
    """
    form_arr = np.array(form_arr, copy=True)
    halogen_bool = (form_arr[2] + form_arr[3] + form_arr[4] + form_arr[5]) > 0

    # Na, K => H
    form_arr = convert_na_k(form_arr)

    # if not a radical fragment, convert to neutral form
    if frag:
        radical_bool = (calc_formula_dbe(form_arr) % 1.0) == 0.0
        if not radical_bool:
            form_arr = convert_neutral(form_arr, pos_mode)

    from msbuddy._fast_db import (
        ELEM_MASSES_F64,
        _binsearch_window,
        common_nl_lookup_fast,
        formula_exists_exact,
        get_common_loss_keys,
    )

    # recalculated target mass
    target_mass = float(np.dot(np.asarray(form_arr, dtype=np.float64), ELEM_MASSES_F64))

    # query database, exact 12-element matching in [lo, hi) mass window
    mass_tol = 1e-4
    db_mode = 0 if not halogen_bool else 1
    prefix = 'basic' if db_mode == 0 else 'halogen'
    store = gd.get('_fast_store')
    if store is not None:
        forms = store.basic_form if db_mode == 0 else store.halogen_form
        masses = store.basic_mass if db_mode == 0 else store.halogen_mass
        idx = store.basic_idx if db_mode == 0 else store.halogen_idx
        db_existed_bool = bool(formula_exists_exact(
            forms, masses, idx, np.asarray(form_arr, dtype=np.int64), float(target_mass), mass_tol
        ))
    else:
        forms_obj = gd[prefix + '_db_formula']
        masses = np.asarray(gd[prefix + '_db_mass'], dtype=np.float64)
        idx = np.asarray(gd[prefix + '_db_idx'], dtype=np.int64)
        if isinstance(forms_obj, np.ndarray):
            db_existed_bool = bool(formula_exists_exact(
                np.ascontiguousarray(forms_obj), masses, idx,
                np.asarray(form_arr, dtype=np.int64), float(target_mass), mass_tol
            ))
        else:
            lo, hi = _binsearch_window(masses, idx, float(target_mass), mass_tol)
            if hi > lo:
                target_row = np.asarray(form_arr, dtype=np.int64)
                rows = np.asarray(forms_obj[lo:hi], dtype=np.int64)
                db_existed_bool = bool(np.any(np.all(rows == target_row, axis=1)))
            else:
                db_existed_bool = False

    if frag and form_arr[0] == 0:
        common_bool = common_frag_from_array(form_arr, gd['common_frag_db'])
    else:
        common_bool = bool(common_nl_lookup_fast(np.asarray(form_arr, dtype=np.int16), get_common_loss_keys(gd)))

    return db_existed_bool, common_bool


def query_precursor_mass(mass: float, adduct: Adduct, mz_tol: float,
                         ppm: bool, db_mode: int, gd) -> Tuple[List[Formula], List[Formula]]:
    """
    search precursor mass in neutral database
    :param mass: mass to search
    :param adduct: adduct type
    :param mz_tol: mass tolerance
    :param ppm: whether ppm is used
    :param db_mode: database label (0: basic, 1: halogen)
    :param gd: global dependencies dictionary
    :return: list of Formula
    """
    mass = float(mass)
    # calculate mass tolerance
    mz_tolerance = mass * mz_tol / 1e6 if ppm else mz_tol
    mass_tol = mz_tolerance * abs(adduct.charge) / adduct.m
    # search in database
    target_mass = (mass * abs(adduct.charge) + adduct.charge * 0.00054858 - adduct.net_formula.mass) / adduct.m

    # formulas to return
    neutral_formulas = []
    charged_formulas = []

    # query database, quick filter by in-memory index array
    start_idx, end_idx = _mass_bin_bounds(target_mass, mass_tol)

    db_start_idx, db_end_idx = _get_formula_db_idx(start_idx, end_idx, 0, gd)
    results_basic_mass, results_basic_formula = _matching_database_rows('basic', db_start_idx, db_end_idx, target_mass, mass_tol, gd)
    forms_basic = _func_a(results_basic_mass, results_basic_formula, target_mass, mass_tol, adduct.loss_formula)
    neutral_formulas.extend(forms_basic)
    charged_formulas.extend([Formula._from_array(adduct.m * f.array + adduct.net_formula.array,
                                     charge=adduct.charge) for f in forms_basic])

    if db_mode > 0:
        db_start_idx, db_end_idx = _get_formula_db_idx(start_idx, end_idx, 1, gd)
        results_halogen_mass, results_halogen_formula = _matching_database_rows('halogen', db_start_idx, db_end_idx, target_mass, mass_tol, gd)
        forms_halogen = _func_a(results_halogen_mass, results_halogen_formula,
                                target_mass, mass_tol, adduct.loss_formula)
        neutral_formulas.extend(forms_halogen)
        charged_formulas.extend([Formula._from_array(adduct.m * f.array + adduct.net_formula.array,
                                         charge=adduct.charge) for f in forms_halogen])

    return neutral_formulas, charged_formulas


def query_fragnl_mass(mass: float, fragment: bool, pos_mode: bool, na_contain: bool, k_contain: bool,
                      mz_tol: float, ppm: bool, db_mode: int, gd) -> List[Formula]:
    """
    search fragment or neutral loss mass in neutral database
    by default, both radical and non-radical formulas are searched
    for fragments, return charged formulas; for neutral losses, return neutral formulas
    :param mass: mass to search
    :param fragment: whether this is a fragment or neutral loss
    :param pos_mode: whether this is a frag in positive ion mode
    :param na_contain: whether Na is contained in the adduct form
    :param k_contain: whether K is contained in the adduct form
    :param mz_tol: mass tolerance
    :param ppm: whether ppm is used
    :param db_mode: database label (0: basic, 1: halogen)
    :param gd: global dependencies dictionary
    :return: list of Formula
    """
    # Spectrum peaks are float32. Use double precision for scalar mass
    # arithmetic on both NumPy 1.x and 2.x, including narrow search windows.
    mass = float(mass)

    # calculate mass tolerance
    mass_tol = mass * mz_tol / 1e6 if ppm else mz_tol

    # formulas to return
    formulas = []

    # search in database
    # consider non-radical ions (even-electron)
    t_mass, start_idx, end_idx = _calc_t_mass_db_idx(mass, fragment, False, 0, pos_mode, mass_tol)
    formulas.extend(_func_b(t_mass, mass_tol, start_idx, end_idx, fragment, False,
                            False, False, pos_mode, db_mode, gd))

    # consider radical ions (odd-electron)
    t_mass, start_idx, end_idx = _calc_t_mass_db_idx(mass, fragment, True, 0, pos_mode, mass_tol)
    formulas.extend(_func_b(t_mass, mass_tol, start_idx, end_idx, fragment, True,
                            False, False, pos_mode, db_mode, gd))

    # consider Na and K
    if na_contain:
        t_mass, start_idx, end_idx = _calc_t_mass_db_idx(mass, fragment, False, na_h_delta, pos_mode, mass_tol)
        formulas.extend(_func_b(t_mass, mass_tol, start_idx, end_idx, fragment, False,
                                True, False, pos_mode, db_mode, gd))

        t_mass, start_idx, end_idx = _calc_t_mass_db_idx(mass, fragment, True, na_h_delta, pos_mode, mass_tol)
        formulas.extend(_func_b(t_mass, mass_tol, start_idx, end_idx, fragment, True,
                                True, False, pos_mode, db_mode, gd))

    if k_contain:
        t_mass, start_idx, end_idx = _calc_t_mass_db_idx(mass, fragment, False, k_h_delta, pos_mode, mass_tol)
        formulas.extend(_func_b(t_mass, mass_tol, start_idx, end_idx, fragment, False,
                                False, True, pos_mode, db_mode, gd))

        t_mass, start_idx, end_idx = _calc_t_mass_db_idx(mass, fragment, True, k_h_delta, pos_mode, mass_tol)
        formulas.extend(_func_b(t_mass, mass_tol, start_idx, end_idx, fragment, True,
                                False, True, pos_mode, db_mode, gd))

    return formulas


def check_common_frag(formula: Formula, gd) -> bool:
    """
    check whether this formula is a common fragment in Buddy.common_frag_db
    :param formula: formula to check
    :param gd: global dependencies dictionary
    :return: True if this formula is a common fragment
    """
    form_arr = np.array(formula.array, copy=True)

    # Na, K => H
    form_arr = convert_na_k(form_arr)
    return common_frag_from_array(form_arr, gd['common_frag_db'])


def check_common_nl(formula: Formula, gd) -> bool:
    """
    check whether this formula is a common neutral loss in Buddy.common_nl_db
    :param formula: formula to check
    :param gd: global dependencies dictionary
    :return: True if this formula is a common neutral loss
    """
    form_arr = formula.array

    # Na, K => H
    form_arr = convert_na_k(form_arr)
    return common_nl_from_array(form_arr, gd['common_loss_db'])


def _calc_t_mass_db_idx(mass: float, fragment: bool, radical: bool, convert_mass: float, pos_mode: bool,
                        mass_tol: float) -> Tuple[float, int, int]:
    """
    calculate target mass and calculate database index
    :param mass: mass to search
    :param fragment: whether this is a fragment ion or neutral loss
    :param radical: whether this is a radical ion
    :param convert_mass: mass to convert
    :param pos_mode: whether this is a frag in positive ion mode
    :param mass_tol: mass tolerance
    :return: target mass, database indices
    """
    if fragment:
        if not radical:
            t_mass = mass - convert_mass - 1.007276 if pos_mode else mass - convert_mass + 1.007276
        else:
            t_mass = mass - convert_mass + 0.00054858 if pos_mode else mass - convert_mass - 0.00054858
    else:
        if not radical:
            t_mass = mass - convert_mass
        else:
            t_mass = mass - convert_mass - 1.007825 if pos_mode else mass - convert_mass + 1.007825

    start_idx, end_idx = _mass_bin_bounds(t_mass, mass_tol)
    return t_mass, start_idx, end_idx


def _func_a(results_mass, results_formula, target_mass: float, mass_tol: float,
            adduct_loss_form: Union[Formula, None]) -> List[Formula]:
    """
    a helper function for query_precursor_mass
    filter and convert the sql query results to Formula objects
    :param results_mass: mass array
    :param results_formula: formula array
    :param target_mass: target mass
    :param mass_tol: mass tolerance
    :param adduct_loss_form: adduct loss formula
    :return: list of Formula
    """
    # filter by mass
    all_idx = np.where(np.abs(results_mass - target_mass) <= mass_tol)[0]

    if len(all_idx) == 0:
        return []

    # convert to Formula in neutral form
    formulas = []
    # if adduct has loss formula
    if adduct_loss_form is not None:
        l_arr = adduct_loss_form.array
        for idx in all_idx:
            if np.all(results_formula[idx] >= l_arr):
                formulas.append(Formula._from_array(results_formula[idx], charge=0, mass=results_mass[idx]))
    # if adduct has no loss formula
    else:
        for idx in all_idx:
            formulas.append(Formula._from_array(results_formula[idx], charge=0, mass=results_mass[idx]))
    return formulas


def _func_b(target_mass, mass_tol, start_idx, end_idx, fragment: bool, radical: bool,
            na_contain: bool, k_contain: bool, pos_mode: bool, db_mode: int, gd) -> List[Formula]:
    """
    a helper function for "query_fragnl_mass"
    first query the database, then convert the results to Formula objects
    :param target_mass: target mass
    :param mass_tol: mass tolerance
    :param start_idx: database start index
    :param end_idx: database end index
    :param fragment: whether this is a fragment ion or neutral loss
    :param radical: whether this is a radical ion
    :param na_contain: whether Na is contained in the adduct form
    :param k_contain: whether K is contained in the adduct form
    :param pos_mode: whether this is a frag in positive ion mode
    :param db_mode: database label (0: basic, 1: halogen, 2: all)
    :param gd: global dependencies dictionary
    :return: list of Formula
    """

    forms = []
    forms_basic = _func_c(target_mass, mass_tol, start_idx, end_idx, fragment, radical, na_contain,
                          k_contain, pos_mode, 0, gd)
    forms.extend(forms_basic)
    if db_mode > 0:
        forms_halogen = _func_c(target_mass, mass_tol, start_idx, end_idx, fragment, radical, na_contain,
                                k_contain, pos_mode, 1, gd)
        forms.extend(forms_halogen)
    return forms


def _func_c(target_mass, mass_tol, start_idx, end_idx, fragment: bool, radical: bool,
            na_contain: bool, k_contain: bool, pos_mode: bool, db_mode: int, gd) -> List[Formula]:
    """
    a helper function for _func_b
    query the database
    :param target_mass: target mass
    :param mass_tol: mass tolerance
    :param start_idx: database start index
    :param end_idx: database end index
    :param fragment: whether this is a fragment ion or neutral loss
    :param radical: whether this is a radical ion
    :param na_contain: whether Na is contained in the adduct form
    :param k_contain: whether K is contained in the adduct form
    :param pos_mode: whether this is a frag in positive ion mode
    :param db_mode: database label (0: basic, 1: halogen)
    :param gd: global dependencies dictionary
    :return: list of Formula
    """
    db_start_idx, db_end_idx = _get_formula_db_idx(start_idx, end_idx, db_mode, gd)
    if db_mode == 0:
        results_mass, results_formula = _matching_database_rows('basic', db_start_idx, db_end_idx, target_mass, mass_tol, gd)
    else:
        results_mass, results_formula = _matching_database_rows('halogen', db_start_idx, db_end_idx, target_mass, mass_tol, gd)

    all_idx = np.where(np.abs(results_mass - target_mass) <= mass_tol)[0]

    forms = []
    if len(all_idx) == 0:
        return forms

    # Explicit float64 scalars keep mass corrections and later fragment/loss
    # sums precise even when the database stores float32 values (NumPy 2).
    ion_mode_int = 1 if pos_mode else -1

    if fragment:
        if na_contain:
            if radical:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[8] += 1
                    arr[1] -= 1
                    forms.append(Formula._from_array(arr, charge=ion_mode_int,
                                         mass=np.float64(results_mass[idx]) - ion_mode_int * 0.00054858 + na_h_delta))
            else:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[8] += 1
                    arr[1] = arr[1] - 1 + ion_mode_int
                    forms.append(Formula._from_array(arr, charge=ion_mode_int,
                                         mass=np.float64(results_mass[idx]) + ion_mode_int * 1.007276 + na_h_delta))
        elif k_contain:
            if radical:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[6] += 1
                    arr[1] -= 1
                    forms.append(Formula._from_array(arr, charge=ion_mode_int,
                                         mass=np.float64(results_mass[idx]) - ion_mode_int * 0.00054858 + k_h_delta))
            else:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[6] += 1
                    arr[1] = arr[1] - 1 + ion_mode_int
                    forms.append(Formula._from_array(arr, charge=ion_mode_int,
                                         mass=np.float64(results_mass[idx]) + ion_mode_int * 1.007276 + k_h_delta))
        else:
            if radical:
                for idx in all_idx:
                    forms.append(Formula._from_array(results_formula[idx], charge=ion_mode_int,
                                         mass=np.float64(results_mass[idx]) - ion_mode_int * 0.00054858))
            else:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[1] += ion_mode_int
                    forms.append(Formula._from_array(arr, charge=ion_mode_int, mass=np.float64(results_mass[idx]) + ion_mode_int * 1.007276))
    else:  # neutral loss
        if na_contain:
            if radical:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[8] += 1
                    arr[1] = arr[1] - 1 + ion_mode_int
                    forms.append(Formula._from_array(arr, charge=0,
                                         mass=np.float64(results_mass[idx]) + ion_mode_int * 1.007825 + na_h_delta))
            else:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[8] += 1
                    arr[1] -= 1
                    forms.append(Formula._from_array(arr, charge=0, mass=np.float64(results_mass[idx]) + na_h_delta))
        elif k_contain:
            if radical:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[6] += 1
                    arr[1] = arr[1] - 1 + ion_mode_int
                    forms.append(Formula._from_array(arr, charge=0,
                                         mass=np.float64(results_mass[idx]) + ion_mode_int * 1.007825 + k_h_delta))
            else:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[6] += 1
                    arr[1] -= 1
                    forms.append(Formula._from_array(arr, charge=0, mass=np.float64(results_mass[idx]) + k_h_delta))
        else:
            if radical:
                for idx in all_idx:
                    arr = results_formula[idx].copy()
                    arr[1] += ion_mode_int
                    forms.append(Formula._from_array(arr, charge=0, mass=np.float64(results_mass[idx]) + ion_mode_int * 1.007825))
            else:
                for idx in all_idx:
                    forms.append(Formula._from_array(results_formula[idx], charge=0, mass=results_mass[idx]))

    return forms


@njit(cache=True)
def convert_na_k(form_arr: np.array) -> np.array:
    """
    convert formula to Na K converted form, Na K into H
    :param form_arr: 12-dim array
    :return: 12-dim array
    """
    # convert Na K into H
    form_arr[1] = form_arr[1] + form_arr[8] + form_arr[6]
    form_arr[8] = 0
    form_arr[6] = 0
    return form_arr


@njit(cache=True)
def convert_neutral(form_arr: np.array, pos_mode: bool) -> np.array:
    """
    convert charged formula into neutral formula, for fragments
    :param form_arr: 12-dim array
    :param pos_mode: whether this is a frag in positive ion mode
    :return: 12-dim array
    """
    # convert charged formula into neutral formula
    if pos_mode:
        if form_arr[1] > 0:
            form_arr[1] -= 1
    else:
        form_arr[1] += 1
    return form_arr


@njit(cache=True)
def common_frag_from_array(form_arr: np.array, frag_db: np.array) -> bool:
    """
    a helper function for checking whether a formula is a common fragment, numba accelerated
    :param form_arr: 12-dim array, Na K converted
    :param frag_db: common fragment database
    :return: True if it is a common fragment, False otherwise
    """
    # check, exact C count and H tolerance: +/- 1
    target_c = form_arr[0]
    target_h = form_arr[1]
    for frag in frag_db:
        c_val = frag[0]
        if c_val < target_c:
            continue
        if c_val > target_c:
            break
        h_diff = frag[1] - target_h
        if abs(h_diff) <= 1:
            if (frag[2:] == form_arr[2:]).all():
                return True
        # if H diff > 1, no need to check further, since the common frag db is sorted
        elif h_diff > 1:
            break
    return False


@njit(cache=True)
def common_nl_from_array(form_arr: np.array, nl_db: np.array) -> bool:
    """
    a helper function for checking whether a formula is a common neutral loss, numba accelerated
    :param form_arr: 15-dim array, Na K converted
    :return: True if it is a common neutral loss, False otherwise
    """
    # check
    for nl in nl_db:
        if nl[0] == form_arr[0]:
            if (nl == form_arr).all():
                return True
        # no need to check further, since the common nl db is sorted
        elif nl[0] > form_arr[0]:
            break
    return False
