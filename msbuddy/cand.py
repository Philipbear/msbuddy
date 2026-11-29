# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""
File: cand.py
Author: Shipei Xing
Email: sxing@fudan.edu.cn
GitHub: Philipbear
Description: generate candidate formula space for a metabolic feature; mass search and bottom-up MS/MS interrogation
"""

import logging
from math import isfinite
from typing import Union, List, Tuple

import numpy as np
from brainpy import isotopic_variants
from numba import njit

from msbuddy.base import Formula, CandidateFormula, MS2Explanation, MetaFeature, check_adduct, Adduct
from msbuddy.ml import _calc_log_p_norm
from msbuddy.query import check_common_frag, check_common_nl, query_precursor_mass, query_fragnl_mass
from msbuddy.utils import (form_arr_to_str, enumerate_subformula, read_formula,
                           _composition_to_array, SubformulaResult, FormulaResult)


class FragExplanation:
    """
    FragExplanation is a class for storing all potential fragment/nl explanations for a single MS/MS peak.
    It contains a list of fragment formulas, neutral loss formulas, and the index of the fragment.
    """

    def __init__(self, idx: int, frag: Formula, nl: Formula):
        self.idx = idx  # raw MS2 peak index
        self.frag_list = [frag]  # List[Formula]
        self.nl_list = [nl]  # List[Formula]
        self.optim_nl = None
        self.optim_frag = None

    def direct_assign_optim(self):
        """
        Directly assign the first explanation as the optimized explanation.
        """
        self.optim_frag = self.frag_list[0]
        self.optim_nl = self.nl_list[0]

    def add_frag_nl(self, frag: Formula, nl: Formula):
        self.frag_list.append(frag)
        self.nl_list.append(nl)

    def __len__(self):
        return len(self.frag_list)

    def refine_explanation_v1(self, raw_ms2_mz_arr: np.array, gd):
        """
        Refine the MS2 explanation by selecting the most reasonable explanation.
        :param raw_ms2_mz_arr: raw MS2 m/z array
        :param gd: global dictionary
        :return: fill in self.optim_frag, self.optim_nl
        """
        if len(self) == 1:
            self.optim_frag = self.frag_list[0]
            self.optim_nl = self.nl_list[0]
            return

        # if multiple explanations, select the most reasonable one
        # 1. check common neutral loss/fragment
        # 2. select the closest to the raw MS2 m/z

        # either common frag or common nl is True
        common_bool = [check_common_frag(frag, gd) or check_common_nl(nl, gd) for frag, nl in
                       zip(self.frag_list, self.nl_list)]
        # if only one common frag/nl, select it
        if sum(common_bool) == 1:
            idx = common_bool.index(True)
            self.optim_frag = self.frag_list[idx]
            self.optim_nl = self.nl_list[idx]
            return
        # if multiple common frag/nl, select the mz closest one
        elif sum(common_bool) > 1:
            # get the mass-closest one
            idx = np.argmin(np.abs(raw_ms2_mz_arr[self.idx] - np.array([f.mass for i, f in enumerate(self.frag_list)
                                                                        if common_bool[i]])))
            self.optim_frag = [f for i, f in enumerate(self.frag_list) if common_bool[i]][idx]
            self.optim_nl = [f for i, f in enumerate(self.nl_list) if common_bool[i]][idx]
            return
        # if no common frag/nl, select the closest one
        else:
            idx = np.argmin(np.abs(raw_ms2_mz_arr[self.idx] - np.array([f.mass for f in self.frag_list])))
            self.optim_frag = self.frag_list[idx]
            self.optim_nl = self.nl_list[idx]
            return

    def refine_explanation(self, raw_ms2_mz_arr: np.array):
        """
        Refine the MS2 explanation by selecting the most reasonable explanation.
        :param raw_ms2_mz_arr: raw MS2 m/z array
        :return: fill in self.optim_frag, self.optim_nl
        """
        if len(self) == 1:
            self.optim_frag = self.frag_list[0]
            self.optim_nl = self.nl_list[0]
            return

        # if multiple explanations, select the closest to the raw MS2 m/z
        idx = _find_closest_mass_idx(raw_ms2_mz_arr[self.idx], np.array([f.mass for f in self.frag_list]))
        # idx = np.argmin(np.abs(raw_ms2_mz_arr[self.idx] - np.array([f.mass for f in self.frag_list])))
        self.optim_frag = self.frag_list[idx]
        self.optim_nl = self.nl_list[idx]
        return


class CandidateSpace:
    """
    CandidateSpace is a class for bottom-up MS/MS interrogation.
    It contains a precursor candidate and a list of FragExplanations.
    """

    def __init__(self, pre_neutral_array: np.array, pre_charged_array: np.array,
                 pre_neutral_form_str: Union[str, None] = None,
                 exp_frag_sum_int: Union[float, None] = None,
                 exp_frag_idx_ls: Union[List[int], None] = None,
                 frag_exp_ls: Union[List[FragExplanation], None] = None):
        self.pre_neutral_array = np.int16(pre_neutral_array)  # precursor neutral array
        self.pre_charged_array = np.int16(pre_charged_array)  # used for ms2 global optim.
        self.pre_neutral_form_str = pre_neutral_form_str
        self.exp_frag_sum_int = exp_frag_sum_int  # during candidate space generation
        self.exp_frag_idx_ls = exp_frag_idx_ls  # during candidate space generation
        self.neutral_mass = float(np.sum(pre_neutral_array * Formula.mass_arr))
        self.frag_exp_list = frag_exp_ls  # during subformula assignment, List[FragExplanation]

    def add_frag_exp(self, frag_exp: FragExplanation):
        self.frag_exp_list.append(frag_exp)

    def refine_explanation(self, meta_feature: MetaFeature,
                           ms2_iso_tol: float) -> CandidateFormula:
        """
        Refine the MS2 explanation by selecting the most reasonable explanation.
        Annotate the processed monoisotopic peaks.
        Convert into a CandidateFormula.
        :param meta_feature: MetaFeature object
        :param ms2_iso_tol: MS2 tolerance for isotope peaks, in Da
        :return: CandidateFormula
        """
        ms2_raw = getattr(meta_feature, '_ms2_pooled', None) or meta_feature.ms2_raw
        ms2_processed = meta_feature.ms2_processed
        # for each frag_exp, refine the explanation, select the most reasonable frag/nl
        for frag_exp in self.frag_exp_list:
            frag_exp.refine_explanation(ms2_raw.mz_array)

        # Annotations describe the processed monoisotopic peaks. The former
        # isotope-extension loop selected an already explained index and always
        # continued, so it never added annotations. Keep that behavior explicit.

        # sort the frag_exp_list by idx
        self.frag_exp_list = sorted(self.frag_exp_list, key=lambda x: x.idx)

        # convert into a CandidateFormula
        # construct MS2Explanation first
        ms2_raw_exp = MS2Explanation(idx_array=np.array([f.idx for f in self.frag_exp_list], dtype=np.intp),
                                     explanation_list=[f.optim_frag for f in self.frag_exp_list])

        return CandidateFormula(formula=Formula._from_array(self.pre_neutral_array, 0, self.neutral_mass),
                                charged_formula=Formula._from_array(self.pre_charged_array, meta_feature.adduct.charge),
                                ms2_raw_explanation=ms2_raw_exp)


def gen_candidate_formula(mf: MetaFeature, ppm: bool, ms1_tol: float, ms2_tol: float,
                          db_mode: int, ele_lower_limit: np.array, ele_upper_limit: np.array,
                          max_isotope_cnt: int, gd: dict, *, trace=None,
                          fragment_query=None, propagate_loss_tolerance=False,
                          candidate_limit=None) -> MetaFeature:
    """
    Generate candidate formulas for a metabolic feature.
    :param mf: MetaFeature object
    :param ppm: whether to use ppm as the unit of tolerance
    :param ms1_tol: mz tolerance for precursor ion
    :param ms2_tol: mz tolerance for fragment ions / neutral losses
    :param db_mode: database mode (int, 0: basic; 1: halogen)
    :param ele_lower_limit: lower limit of each element
    :param ele_upper_limit: upper limit of each element
    :param max_isotope_cnt: maximum isotope count, used for MS1 isotope pattern matching
    :param gd: global dictionary
    :param trace: optional diagnostic callback receiving stage names and formula arrays
    :param fragment_query: optional experimental replacement for query_fragnl_mass
    :param propagate_loss_tolerance: include precursor and fragment uncertainty in neutral-loss queries
    :return: fill in list of candidate formulas (CandidateFormula) in metaFeature
    """

    # if MS2 data missing or non-singly charged species, query precursor mass directly
    if not mf.ms2_processed or abs(mf.adduct.charge) > 1:
        query_options = {'trace': trace} if trace is not None else {}
        cf_list, _ = _gen_candidate_formula_from_mz(mf, ppm, ms1_tol,
                                                    ele_lower_limit, ele_upper_limit, db_mode, gd,
                                                    **query_options)

    else:
        # query precursor mass first, so DB-backed formulas are known for O/P handling and db_existed
        ms1_query_options = {'trace': trace} if trace is not None else {}
        ms1_cand_form_ls, ms1_cand_form_str_ls = _gen_candidate_formula_from_mz(mf, ppm, ms1_tol, ele_lower_limit,
                                                                                ele_upper_limit, db_mode, gd,
                                                                                **ms1_query_options)
        db_formula_keys = {tuple(cf.formula.array) for cf in ms1_cand_form_ls}

        # if MS2 data available, generate candidate space with MS2 data
        query_options = {'db_formula_keys': db_formula_keys}
        if trace is not None:
            query_options['trace'] = trace
        if fragment_query is not None:
            query_options['fragment_query'] = fragment_query
        if propagate_loss_tolerance:
            query_options['propagate_loss_tolerance'] = True
        ms2_cand_form_ls, ms2_cand_form_str_ls = _gen_candidate_formula_from_ms2(mf, ppm, ms1_tol, ms2_tol,
                                                                                 ele_lower_limit,
                                                                                 ele_upper_limit, db_mode, gd,
                                                                                 **query_options)

        cf_list = _merge_cand_form_list(ms1_cand_form_ls, ms2_cand_form_ls,
                                        ms1_cand_form_str_ls, ms2_cand_form_str_ls)

        # if len(mf.ms2_processed) <= 5:
        #     # merge candidate formulas from ms1 and ms2
        #     cf_list = _merge_cand_form_list(ms1_cand_form_ls, ms2_cand_form_ls,
        #                                     ms1_cand_form_str_ls, ms2_cand_form_str_ls)
        # else:
        #     # fill in db_existed
        #     cf_list = _fill_in_db_existence(ms1_cand_form_ls, ms2_cand_form_ls,
        #                                     ms1_cand_form_str_ls, ms2_cand_form_str_ls)

    if trace is not None:
        trace('merged', arrays=(candidate.formula.array for candidate in cf_list))

    # Empty or physically invalid formulas can otherwise cause division by
    # zero during ranking or fail during subformula/isotope generation.
    valid_candidates = []
    for candidate in cf_list:
        neutral = candidate.formula
        charged = candidate.charged_formula
        if (neutral is not None and charged is not None
                and isfinite(neutral.mass) and neutral.mass > 0
                and isfinite(charged.mass) and charged.mass > 0
                and np.any(neutral.array) and not np.any(neutral.array < 0)
                and np.any(charged.array) and not np.any(charged.array < 0)):
            valid_candidates.append(candidate)
    invalid_count = len(cf_list) - len(valid_candidates)
    if invalid_count:
        logging.warning('Skipped %s invalid candidate formula(s) for spectrum %s.', invalid_count, mf.identifier)
    cf_list = valid_candidates
    if trace is not None:
        trace('valid', arrays=(candidate.formula.array for candidate in cf_list))

    # calculate mz error
    cf_list = _calc_mz_error(cf_list, mf.mz, ppm)

    # if MS1 isotope data is available and >1 iso peaks, calculate isotope similarity
    ms1_iso_available = mf.ms1_processed and len(mf.ms1_processed) > 1
    if ms1_iso_available:
        for k, cf in enumerate(cf_list):
            cf_list[k].ms1_isotope_similarity = _calc_ms1_iso_sim(cf, mf, max_isotope_cnt)

    ms2_available = mf.ms2_processed

    if trace is not None:
        trace('pre_pruning', arrays=(candidate.formula.array for candidate in cf_list), candidates=cf_list)

    # retain top candidate formulas
    from msbuddy._candidate_selection import select_candidates
    mf.candidate_formula_list = select_candidates(mf, cf_list, ppm, ms1_tol, ms2_tol, gd,
                                                  limit=candidate_limit)
    if trace is not None:
        trace('retained', arrays=(candidate.formula.array for candidate in mf.candidate_formula_list))

    return mf


def _calc_mz_error(cf_list: List[CandidateFormula], precursor_mz: float, ppm: bool) -> List[CandidateFormula]:
    """
    Calculate mz error for each candidate formula.
    :param cf_list: list of candidate formulas
    :param precursor_mz: precursor mz
    :param ppm: whether to use ppm as the unit of tolerance
    :return: list of candidate formulas
    """
    if ppm:
        for k, cf in enumerate(cf_list):
            cf_list[k].mz_error = (cf.charged_formula.mass - precursor_mz) / precursor_mz * 1e6
    else:
        for k, cf in enumerate(cf_list):
            cf_list[k].mz_error = cf.charged_formula.mass - precursor_mz
    return cf_list


@njit(cache=True)
def _find_closest_mass_idx(mass: float, mass_arr: np.array) -> int:
    """
    find the closest mass in mass_arr to mass
    :param mass: float
    :param mass_arr: mass array
    :return: index of the closest mass
    """
    idx = np.argmin(np.abs(mass - mass_arr))
    return idx


def calc_isotope_pattern(formula: Formula, iso_peaks: Union[int, None] = 4) -> np.array:
    """
    calculate isotope pattern of a neutral formula with a given adduct
    :param formula: Formula object
    :param iso_peaks: number of isotope peaks to calculate
    :return: intensity array of isotope pattern
    """
    # mapping to a dictionary
    arr_dict = {}
    for i, element in enumerate(Formula.alphabet):
        arr_dict[element] = formula.array[i]

    # calculate isotope pattern
    isotope_pattern = isotopic_variants(arr_dict, npeaks=iso_peaks)
    int_arr = np.array([iso.intensity for iso in isotope_pattern], dtype=np.float32)

    return int_arr


@njit(cache=True)
def calc_isotope_similarity(int_arr_x, int_arr_y, iso_num: int) -> float:
    """
    calculate isotope similarity between two ms1 isotope patterns
    :param int_arr_x: intensity array of theoretical isotope pattern
    :param int_arr_y: intensity array of experimental isotope pattern
    :param iso_num: number of isotope peaks to calculate
    :return: isotope similarity
    """
    min_len = min(len(int_arr_x), iso_num)
    int_arr_x = int_arr_x[:min_len]  # theoretical isotope pattern
    if len(int_arr_y) > min_len:  # experimental isotope pattern
        int_arr_y = int_arr_y[:min_len]
    if len(int_arr_y) < min_len:
        int_arr_y = np.append(int_arr_y, np.zeros(min_len - len(int_arr_y), dtype=np.float32))

    # normalize
    int_arr_x = int_arr_x / np.sum(int_arr_x, dtype=np.float32)
    int_arr_y = int_arr_y / np.sum(int_arr_y, dtype=np.float32)

    # calculate the similarity
    int_diff_arr = np.abs(int_arr_y - int_arr_x)
    sim_score = 1 - np.sum(int_diff_arr)

    return sim_score


@njit(cache=True)
def _element_check(form_array: np.array, lower_limit: np.array, upper_limit: np.array) -> bool:
    """
    check whether a formula satisfies the element restriction
    :param form_array: 12-dim array
    :param lower_limit: 12-dim array
    :param upper_limit: 12-dim array
    :return: True if satisfies, False otherwise
    """
    if np.any(form_array < lower_limit) or np.any(form_array > upper_limit):
        return False
    return True


@njit(cache=True)
def _senior_rules(form: np.array) -> bool:
    """
    check whether a formula satisfies the senior rules
    :param form: 12-dim array
    :return: True if satisfies, False otherwise
    """
    # ["C", "H", "Br", "Cl", "F", "I", "K", "N", "Na", "O", "P", "S"]
    # int senior_1_1 = 6 * s + 5 * p + 4 * c + 3 * n + 2 * o + h + f + cl + br + i + na + k
    # int senior_1_2 = p + n + h + f + cl + br + i + na + k
    # int senior_2 = c + h + n + o + p + f + cl + br + i + s + na + k

    senior_1_1 = (6 * form[11] + 5 * form[10] + 4 * form[0] + 3 * form[7] + 2 * form[9] + form[1] + form[4] +
                  form[3] + form[2] + form[5] + form[8] + form[6])
    senior_1_1 = np.float32(senior_1_1)
    senior_1_2 = form[10] + form[7] + form[1] + form[4] + form[3] + form[2] + form[5] + form[8] + form[6]
    senior_1_2 = np.float32(senior_1_2)

    # The sum of valences or the total number of atoms having odd valences is even
    if senior_1_1 % 2 != 0 or senior_1_2 % 2 != 0:
        return False

    senior_2 = np.float32(np.sum(form))
    # The sum of valences is greater than or equal to twice the number of atoms minus 1
    if senior_1_1 < 2 * (senior_2 - 1):
        return False
    return True


@njit(cache=True)
def _o_p_check(form: np.array) -> bool:
    """
    check whether a formula satisfies the O/P ratio rule
    :param form: 12-dim array
    :return: True if satisfies, False otherwise
    """
    # ["C", "H", "Br", "Cl", "F", "I", "K", "N", "Na", "O", "P", "S"]
    if form[10] == 0:
        return True
    if form[9] < 3 * form[10]:
        return False
    return True


@njit(cache=True)
def _dbe_check(form: np.array) -> bool:
    """
    check whether a formula DBE >= 0
    :param form: 12-dim array
    :return: True if satisfies, False otherwise
    """
    dbe = form[0] + 1 - (form[1] + form[4] + form[3] + form[2] + form[5] + form[8] +
                         form[6]) / 2.0 + (form[7] + form[10]) / 2.0
    if dbe < 0:
        return False
    return True


def _adduct_loss_check(form: np.array, adduct_loss_form) -> bool:
    """
    check whether a precursor neutral formula contains the adduct loss
    :param form: 12-dim array
    :param adduct_loss_form: Formula object or None
    :return: True if contains, False otherwise
    """
    if adduct_loss_form is None:
        return True
    if np.any(form - adduct_loss_form.array < 0):
        return False
    return True


def _calc_ms1_iso_sim(cand_form, meta_feature, max_isotope_cnt) -> float:
    """
    calculate isotope similarity for a neutral precursor formula (CandidateFormula object)
    :param cand_form: CandidateFormula object
    :param meta_feature: MetaFeature object
    :param max_isotope_cnt: maximum isotope count, used for MS1 isotope pattern matching
    :return: ms1 isotope similarity
    """
    # calculate theoretical isotope pattern
    theo_isotope_pattern = calc_isotope_pattern(cand_form.charged_formula, max_isotope_cnt)

    # calculate ms1 isotope similarity
    ms1_isotope_sim = calc_isotope_similarity(meta_feature.ms1_processed.int_array, theo_isotope_pattern,
                                              max_isotope_cnt)

    return ms1_isotope_sim


def _gen_candidate_formula_from_mz(meta_feature: MetaFeature,
                                   ppm: bool, ms1_tol: float,
                                   lower_limit: np.array, upper_limit: np.array,
                                   db_mode: int, gd: dict, *, trace=None) -> Tuple[List[CandidateFormula], List[str]]:
    """
    Generate candidate formulas for a metabolic feature with precursor mz only
    :param meta_feature: MetaFeature object
    :param ppm: whether to use ppm as the unit of tolerance
    :param ms1_tol: mz tolerance for precursor ions
    :param lower_limit: lower limit of each element
    :param upper_limit: upper limit of each element
    :param db_mode: database mode
    :param gd: global dictionary
    :return: list of candidate formulas (CandidateFormula), list of candidate formula strings
    """
    # query precursor mz
    neutral_formulas, charged_formulas = query_precursor_mass(meta_feature.mz, meta_feature.adduct,
                                                              ms1_tol, ppm, db_mode, gd)
    if trace is not None:
        trace('precursor_database', arrays=(formula.array for formula in neutral_formulas))
    # filter out formulas that exceed element limits
    neutral_forms, charged_forms = [], []
    for m, f in enumerate(neutral_formulas):
        if _element_check(f.array, lower_limit, upper_limit) and _senior_rules(f.array) \
                and _dbe_check(f.array) and _adduct_loss_check(f.array, meta_feature.adduct.loss_formula):
            neutral_forms.append(f)
            charged_forms.append(charged_formulas[m])

    # convert neutral formulas into CandidateFormula objects
    cand_form_list = [CandidateFormula(formula=form, charged_formula=charged_form, exp_ms2_sum_int=0.0,
                                       db_existed=True) for form, charged_form in zip(neutral_forms, charged_forms)]
    cand_form_str_list = [form_arr_to_str(cf.formula.array) for cf in cand_form_list]
    if trace is not None:
        trace('precursor_filtered', arrays=(formula.array for formula in neutral_forms))

    return cand_form_list, cand_form_str_list


def _gen_candidate_formula_from_ms2(mf: MetaFeature, ppm: bool, ms1_tol: float, ms2_tol: float,
                                    lower_limit: np.array, upper_limit: np.array,
                                    db_mode: int, gd, *, trace=None,
                                    fragment_query=None, propagate_loss_tolerance=False,
                                    db_formula_keys=None
                                    ) -> Tuple[List[CandidateFormula], List[str]]:
    """
    Generate candidate formulas for a metabolic feature with MS2 data, then apply element limits
    :param mf: MetaFeature object
    :param ppm: whether to use ppm as the unit of tolerance
    :param ms1_tol: mz tolerance for precursor ions
    :param ms2_tol: mz tolerance for fragment ions / neutral losses
    :param lower_limit: lower limit of each element
    :param upper_limit: upper limit of each element
    :param db_mode: database mode
    :param gd: global dictionary
    :return: list of candidate formulas (CandidateFormula), list of candidate formula strings
    """

    # normalize MS2 intensity
    mf.ms2_processed.normalize_intensity(method='sum')

    # check whether Na and K are contained in the adduct
    na_bool = True if mf.adduct.net_formula.array[8] > 0 else False
    k_bool = True if mf.adduct.net_formula.array[6] > 0 else False

    # calculate absolute MS1 tolerance
    ms1_abs_tol = ms1_tol if not ppm else ms1_tol * mf.mz * 1e-6

    candidate_space_list = []
    candidate_space_by_formula = {}
    for i in range(len(mf.ms2_processed.mz_array)):
        # fragment ion m/z
        # Preserve precursor-minus-fragment precision with NumPy 2 scalar
        # promotion rules as well as NumPy 1.x.
        frag_mz = float(mf.ms2_processed.mz_array[i])
        # neutral loss m/z
        nl_mz = mf.mz - frag_mz

        # query mass in formula database
        query_options = {'query': fragment_query} if fragment_query is not None else {}
        if propagate_loss_tolerance:
            fragment_abs_tol = abs(frag_mz) * ms2_tol * 1e-6 if ppm else ms2_tol
            query_options['loss_tol'] = ms1_abs_tol + fragment_abs_tol
        frag_form_list, nl_form_list = _query_frag_nl_pair(frag_mz, nl_mz, mf.adduct.pos_mode, na_bool, k_bool,
                                                           ms2_tol, ppm, db_mode, gd, **query_options)
        if trace is not None:
            trace('fragment_query', index=i, fragment_mz=frag_mz, loss_mass=nl_mz,
                  fragments=frag_form_list, losses=nl_form_list,
                  loss_tolerance_da=query_options.get('loss_tol', abs(nl_mz) * ms2_tol * 1e-6 if ppm else ms2_tol))
        if frag_form_list is None or nl_form_list is None:
            continue

        # frag intensity
        frag_int = mf.ms2_processed.int_array[i]

        # formula stitching
        # iterate fragment formula list and neutral loss formula list
        for frag in frag_form_list:
            for nl in nl_form_list:
                # DBE check, sum of DBE should be a non-integer
                if (frag.dbe + nl.dbe) % 1 == 0 or (frag.dbe + nl.dbe) < 0 or frag.dbe < -0.5:
                    continue
                # sum mass check
                if abs(frag.mass + nl.mass - mf.mz) > ms1_abs_tol:
                    continue

                # generate precursor formula & check adduct M
                # NOTE: pre_form_arr is in neutral form
                pre_form_arr = (frag.array + nl.array - mf.adduct.net_formula.array) / mf.adduct.m
                valid_pre_form = _valid_precursor_array(pre_form_arr)
                if not valid_pre_form:
                    continue
                # if valid, convert to int16
                pre_form_arr = np.int16(pre_form_arr)

                # add to candidate space list
                _add_to_candidate_space_list(candidate_space_list, candidate_space_by_formula,
                                             pre_form_arr.astype(int), frag.array, nl.array,
                                             frag_int, i)

    if trace is not None:
        trace('ms2_stitched', arrays=(candidate.pre_neutral_array for candidate in candidate_space_list))

    # element limit check, SENIOR rules, O/P check, DBE check
    candidate_list = [cs for cs in candidate_space_list
                      if _element_check(cs.pre_neutral_array, lower_limit, upper_limit)
                      and _senior_rules(cs.pre_neutral_array)
                      and (_o_p_check(cs.pre_neutral_array)
                           or (db_formula_keys is not None and tuple(cs.pre_neutral_array) in db_formula_keys))
                      and _dbe_check(cs.pre_neutral_array)
                      and _adduct_loss_check(cs.pre_neutral_array, mf.adduct.loss_formula)]
    if trace is not None:
        trace('ms2_filtered', arrays=(candidate.pre_neutral_array for candidate in candidate_list))

    # remove candidate space variable to save memory
    del candidate_space_list

    # generate CandidateFormula object
    candidate_formula_list = [CandidateFormula(formula=Formula._from_array(cs.pre_neutral_array, 0, cs.neutral_mass),
                                               charged_formula=Formula._from_array(cs.pre_charged_array, mf.adduct.charge),
                                               exp_ms2_sum_int=cs.exp_frag_sum_int) for cs in candidate_list]
    cand_form_str_list = [form_arr_to_str(cf.formula.array) for cf in candidate_formula_list]

    return candidate_formula_list, cand_form_str_list


def _query_frag_nl_pair(frag_mz: float, nl_mz: float, pos_mode: bool, na_bool: bool, k_bool: bool,
                        ms2_tol: float, ppm: bool,
                        db_mode: int, gd, *, query=None,
                        loss_tol=None) -> Tuple[Union[List[Formula], None], Union[List[Formula], None]]:
    """
    query fragment and neutral loss formulas from database
    :param frag_mz: fragment m/z
    :param nl_mz: neutral loss m/z
    :param pos_mode: positive mode or negative mode
    :param na_bool: whether Na is contained in the adduct
    :param k_bool: whether K is contained in the adduct
    :param ms2_tol: MS2 tolerance
    :param ppm: whether to use ppm as the unit of tolerance
    :param db_mode: database mode
    :param gd: global dictionary
    :return: fragment formula list, neutral loss formula list
    """
    lookup = query_fragnl_mass if query is None else query
    loss_query_tol, loss_ppm = (ms2_tol, ppm) if loss_tol is None else (loss_tol, False)
    if nl_mz < frag_mz:
        # search neutral loss first, for faster search
        nl_form_list = lookup(nl_mz, False, pos_mode, na_bool, k_bool,
                                         loss_query_tol, loss_ppm, db_mode, gd)
        if nl_form_list:
            frag_form_list = lookup(frag_mz, True, pos_mode,
                                               na_bool, k_bool, ms2_tol, ppm, db_mode, gd)
        else:
            return None, None
    else:
        frag_form_list = lookup(frag_mz, True, pos_mode, na_bool, k_bool,
                                           ms2_tol, ppm, db_mode, gd)
        if frag_form_list:
            nl_form_list = lookup(nl_mz, False, pos_mode, na_bool, k_bool,
                                             loss_query_tol, loss_ppm, db_mode, gd)
        else:
            return None, None

    return frag_form_list, nl_form_list


def _add_to_candidate_space_list(candidate_space_list: List[CandidateSpace], candidate_space_by_formula: dict,
                                 pre_form_arr: np.array, frag_arr: np.array, nl_arr: np.array,
                                 fragment_intensity: float, frag_idx: int) -> None:
    """
    add a new candidate formula to the candidate space list
    :param candidate_space_list: candidate space list
    :param candidate_space_by_formula: mapping from formula arrays to candidate spaces
    :param pre_form_arr: precursor formula array
    :param frag_arr: fragment formula array
    :param nl_arr: neutral loss formula array
    :param fragment_intensity: fragment intensity
    :param frag_idx: index of the fragment in ms2_processed
    Updates the list and lookup in place.
    """
    key = tuple(pre_form_arr)
    candidate = candidate_space_by_formula.get(key)
    if candidate is None:
        candidate = CandidateSpace(pre_form_arr, frag_arr + nl_arr,
                                   pre_neutral_form_str=form_arr_to_str(pre_form_arr),
                                   exp_frag_sum_int=fragment_intensity,
                                   exp_frag_idx_ls=[frag_idx])
        candidate_space_list.append(candidate)
        candidate_space_by_formula[key] = candidate
    elif frag_idx not in candidate.exp_frag_idx_ls:
        candidate.exp_frag_sum_int += fragment_intensity
        candidate.exp_frag_idx_ls.append(frag_idx)


@njit(cache=True)
def _valid_precursor_array(pre_arr: np.array) -> bool:
    """
    check adduct M
    :param pre_arr: precursor formula array
    :return: precursor formula array or None
    """
    for i in range(len(pre_arr)):
        if pre_arr[i] < 0 or pre_arr[i] % 1 != 0:
            return False
    return True


def _merge_cand_form_list(ms1_cand_list: List[CandidateFormula], ms2_cand_list: List[CandidateFormula],
                          ms1_cand_str_list: List[str], ms2_cand_str_list: List[str]) -> List[CandidateFormula]:
    """
    Merge MS1 and MS2 candidate formula lists.
    Map MS2 candidate formulas to MS1 candidate formulas (db_existed=True)
    :param ms1_cand_list: candidate formula list from MS1 mz search
    :param ms2_cand_list: candidate formula list from MS2 interrogation
    :param ms1_cand_str_list: candidate formula string list from MS1 mz search
    :param ms2_cand_str_list: candidate formula string list from MS2 interrogation
    :return: merged candidate formula list, remove duplicates
    """
    ms1_by_formula = dict(zip(ms1_cand_str_list, ms1_cand_list))
    # A precursor database hit and a bottom-up explanation can describe the
    # same formula. Keep its database membership and mass, but also retain the
    # MS2 evidence used by the pre-ranking cutoff. Otherwise every database
    # hit has zero explained intensity and can lose to weaker novel formulas.
    for candidate, formula in zip(ms2_cand_list, ms2_cand_str_list):
        existing = ms1_by_formula.get(formula)
        if existing is not None:
            existing.exp_ms2_sum_int = max(existing.exp_ms2_sum_int or 0.0,
                                           candidate.exp_ms2_sum_int or 0.0)
    return ms1_cand_list.copy() + [cf for cf, formula in zip(ms2_cand_list, ms2_cand_str_list)
                                   if formula not in ms1_by_formula]


def _fill_in_db_existence(ms1_cand_list: List[CandidateFormula], ms2_cand_list: List[CandidateFormula],
                          ms1_cand_str_list: List[str], ms2_cand_str_list: List[str]) -> List[CandidateFormula]:
    """
    Fill in DB existence for MS2 candidate formulas.
    :param ms1_cand_list: candidate formula list from MS1 mz search
    :param ms2_cand_list: candidate formula list from MS2 interrogation
    :param ms1_cand_str_list: candidate formula string list from MS1 mz search
    :param ms2_cand_str_list: candidate formula string list from MS2 interrogation
    :return: ms2 candidate formula list with db_existed filled in
    """
    ms1_formulas = set(ms1_cand_str_list)
    for candidate, formula in zip(ms2_cand_list, ms2_cand_str_list):
        if formula in ms1_formulas:
            candidate.db_existed = True

    return ms2_cand_list


def _retain_top_cand_form(cf_list: List[CandidateFormula], ms1_tol: float, ms1_iso_available: bool,
                          ms2_available: bool, top_n: int) -> List[CandidateFormula]:
    """
    Retain top candidate formulas by explained MS2 intensity, then by mz difference.
    :param cf_list: candidate formula list
    :param ms1_tol: MS1 tolerance
    :param ms1_iso_available: whether MS1 isotope data is available
    :param ms2_available: whether MS2 data is available
    :param top_n: number of top candidate formulas to retain
    :return: retained candidate formula list
    """
    if len(cf_list) <= top_n:
        return cf_list
    else:
        if ms1_iso_available:
            # sort candidate list by logp mz difference * 0.05 + ms1_iso_sim
            cf_list = sorted(cf_list, key=lambda x: (_calc_log_p_norm(x.mz_error, ms1_tol / 3) * 0.05 +
                                                     x.ms1_isotope_similarity), reverse=True)
        else:
            if ms2_available:
                # sort candidate list by mz_error_log_p + 4 * exp_frag_int_pnt
                cf_list = sorted(cf_list, key=lambda x: (_calc_log_p_norm(x.mz_error, ms1_tol / 3) + 4 * x.exp_ms2_sum_int),
                                 reverse=True)
            else:
                # sort candidate list by abs mz_error, ascending
                cf_list = sorted(cf_list, key=lambda x: abs(x.mz_error), reverse=False)

        return cf_list[:top_n]


@njit(cache=True)
def _form_array_equal(arr1: np.array, arr2: np.array) -> bool:
    """
    check whether two formula arrays are equal
    :param arr1: 12-dim array
    :param arr2: 12-dim array
    :return: True if equal, False otherwise
    """
    return True if np.equal(arr1, arr2).all() else False


def assign_subformula_cand_form(mf: MetaFeature, ppm: bool, ms2_tol: float) -> MetaFeature:
    """
    Assign subformula to all candidate formulas in a MetaFeature object.
    :param mf: MetaFeature object
    :param ppm: whether to use ppm as the unit of tolerance
    :param ms2_tol: mz tolerance for fragment ions / neutral losses
    :return: MetaFeature object
    """

    for k, cf in enumerate(mf.candidate_formula_list):
        # Locate only compositions near observed peaks when the Cartesian
        # product would be large. The bounded matcher retains the exhaustive
        # implementation's arithmetic, filters and tie ordering.
        count = 1
        for upper in cf.charged_formula.array:
            count *= int(upper) + 1
        if count > 50000:
            mf.candidate_formula_list[k] = _assign_targeted_explanation(mf, cf, ppm, ms2_tol)
            continue
        # enumerate all subformulas
        subform_arr = enumerate_subformula(cf.charged_formula.array)

        # mono mass
        # Explanations below represent singly charged fragment ions, even when
        # the precursor carries more than one charge.
        fragment_charge = 1 if mf.adduct.charge > 0 else -1
        mass_arr = _calc_subform_mass(subform_arr, fragment_charge)
        # assign ms2 explanation
        mf.candidate_formula_list[k] = _assign_ms2_explanation(mf, cf, cf.charged_formula.array, subform_arr, mass_arr,
                                                               ppm, ms2_tol)

    return mf


def _assign_targeted_explanation(mf, cf, ppm, ms2_tol):
    from msbuddy._subformula import closest_subformulas_f64

    processed = mf.ms2_processed
    targets = processed.mz_array
    tolerances = np.asarray(targets, dtype=np.float64) * ms2_tol * 1e-6 if ppm else np.full(len(targets), ms2_tol)
    charge = 1 if mf.adduct.pos_mode else -1
    ms2_raw = getattr(mf, '_ms2_pooled', None) or mf.ms2_raw
    raw_targets = ms2_raw.mz_array[processed.idx_array]
    allow_low_op = bool(
        cf.db_existed
        and (
            (cf.formula.array[10] > 0 and cf.formula.array[9] < 2 * cf.formula.array[10])
            or (
                cf.charged_formula is not None
                and cf.charged_formula.array[10] > 0
                and cf.charged_formula.array[9] < 2 * cf.charged_formula.array[10]
            )
        )
    )
    found, formulas, masses = closest_subformulas_f64(
        cf.charged_formula.array, targets, tolerances, raw_targets, charge,
        -0.5, allow_low_op,
    )
    if not np.any(found):
        return cf
    explanations = []
    for i in np.flatnonzero(found):
        explanation = FragExplanation(processed.idx_array[i],
                                     Formula._from_array(formulas[i], charge, masses[i]),
                                     Formula._from_array(cf.charged_formula.array - formulas[i], 0))
        explanations.append(explanation)
    space = CandidateSpace(cf.formula.array, cf.charged_formula.array, frag_exp_ls=explanations)
    isotope_tolerance = max(ms2_tol * mf.mz * 1e-6 if ppm else ms2_tol, .02)
    result = space.refine_explanation(mf, isotope_tolerance)
    result.ms1_isotope_similarity = cf.ms1_isotope_similarity
    result.formula_feature_array = cf.formula_feature_array
    result.exp_ms2_sum_int = cf.exp_ms2_sum_int
    result.db_existed = cf.db_existed
    return result


@njit(cache=True)
def _calc_subform_mass(subform_arr: np.array, adduct_charge: int) -> np.array:
    """
    Calculate mass of each subformula.
    :param subform_arr: 2D array, each row is a subformula array
    :param adduct_charge: adduct charge
    :return: 1D array, mass of each subformula
    """
    mass_arr = np.empty(subform_arr.shape[0], dtype=np.float32)
    ele_mass_arr = np.array([12.000000, 1.007825, 78.918336, 34.968853, 18.998403, 126.904473, 38.963707, 14.003074,
                             22.989769, 15.994915, 30.973762, 31.972071], dtype=np.float32)
    for i in range(subform_arr.shape[0]):
        # Accumulate in the same float32 order without allocating a temporary
        # product array for every enumerated subformula.
        mass = np.float32(0)
        for j in range(subform_arr.shape[1]):
            mass += subform_arr[i, j] * ele_mass_arr[j]
        mass_arr[i] = mass - np.float32(adduct_charge * 0.0005486)
    return mass_arr


@njit(cache=True)
def _dbe_subform_filter(subform_arr: np.array, cutoff: float) -> np.array:
    """
    Filter subformulas by DBE.
    :param subform_arr: 2D array, each row is a subformula array
    :return: boolean array
    """
    dbe_arr = subform_arr[:, 0] + 1 - (subform_arr[:, 1] + subform_arr[:, 4] + subform_arr[:, 3] + subform_arr[:, 2]
                                       + subform_arr[:, 5] + subform_arr[:, 8] + subform_arr[:, 6]) / 2 + \
              (subform_arr[:, 7] + subform_arr[:, 10]) / 2
    dbe_bool_arr = dbe_arr >= cutoff
    return dbe_bool_arr


@njit(cache=True)
def _senior_subform_filter(subform_arr: np.array, pos_mode: bool = False) -> np.array:
    """
    Filter subformulas by SENIOR rules.
    :param subform_arr: 2D array, each row is a subformula array
    :param pos_mode: whether fragments are positive-mode cations (+1 valence bonus)
    :return: boolean array
    """
    senior_1_1_arr = 6 * subform_arr[:, 11] + 5 * subform_arr[:, 10] + 4 * subform_arr[:, 0] + \
                     3 * subform_arr[:, 7] + 2 * subform_arr[:, 9] + subform_arr[:, 1] + subform_arr[:, 4] + \
                     subform_arr[:, 3] + subform_arr[:, 2] + subform_arr[:, 5] + subform_arr[:, 8] + subform_arr[:, 6]
    if pos_mode:
        senior_1_1_arr = senior_1_1_arr + 1
    senior_2_arr = np.sum(subform_arr, axis=1)
    senior_bool_arr = (senior_1_1_arr >= 2 * (senior_2_arr - 1))

    return senior_bool_arr


@njit(cache=True)
def _valid_subform_check(subform_arr: np.array, pre_charged_arr: np.array,
                         allow_low_op: bool = False) -> np.array:
    """
    Check whether a subformula (frag and loss) is valid. e.g., 'C2', 'N4', 'P2'; O >= 2*P
    :param subform_arr: 2D array, each row is a subformula array
    :param pre_charged_arr: 1D precursor charged array
    :param allow_low_op: whether to allow O < 2*P fragments/losses (e.g. DB-backed low-O/P precursors)
    :return: boolean array
    """
    # for frag or loss
    frag_atom_sum = np.sum(subform_arr, axis=1)
    loss_form_arr = pre_charged_arr - subform_arr
    loss_atom_sum = np.sum(loss_form_arr, axis=1)
    invalid_bool_arr = (frag_atom_sum == subform_arr[:, 0]) | (frag_atom_sum == subform_arr[:, 7]) | \
                       (frag_atom_sum == subform_arr[:, 10]) | (loss_atom_sum == loss_form_arr[:, 0]) | \
                       (loss_atom_sum == loss_form_arr[:, 7]) | (loss_atom_sum == loss_form_arr[:, 10])

    if not allow_low_op:
        # O >= 2*P if P > 0
        invalid_o_p_frag_bool_arr = (subform_arr[:, 9] < 2 * subform_arr[:, 10]) & (subform_arr[:, 10] > 0)
        invalid_o_p_loss_bool_arr = (loss_form_arr[:, 9] < 2 * loss_form_arr[:, 10]) & (loss_form_arr[:, 10] > 0)
        invalid_bool_arr = invalid_bool_arr | invalid_o_p_frag_bool_arr | invalid_o_p_loss_bool_arr

    return ~invalid_bool_arr


def _assign_ms2_explanation(mf: MetaFeature, cf: CandidateFormula, pre_charged_arr: np.array,
                            subform_arr: np.array, mass_arr: np.array,
                            ppm: bool, ms2_tol: float) -> CandidateFormula:
    """
    Assign MS2 explanation to a candidate formula.
    :param mf: MetaFeature object
    :param cf: CandidateFormula object
    :param pre_charged_arr: precursor charged array
    :param subform_arr: 2D array, each row is a subformula array
    :param mass_arr: 1D array, mass of each subformula
    :param ppm: whether to use ppm as the unit of tolerance
    :param ms2_tol: mz tolerance for fragment ions / neutral losses
    :return: CandidateFormula object
    """
    candidate_space = None
    ion_mode_int = 1 if mf.adduct.pos_mode else -1
    allow_low_op = bool(
        cf.db_existed
        and (
            (cf.formula.array[10] > 0 and cf.formula.array[9] < 2 * cf.formula.array[10])
            or (
                cf.charged_formula is not None
                and cf.charged_formula.array[10] > 0
                and cf.charged_formula.array[9] < 2 * cf.charged_formula.array[10]
            )
        )
    )
    for i in range(len(mf.ms2_processed.mz_array)):
        # retrieve all indices of mass within tolerance
        this_ms2_tol = ms2_tol if not ppm else ms2_tol * mf.ms2_processed.mz_array[i] * 1e-6
        idx_list = np.where(abs(mf.ms2_processed.mz_array[i] - mass_arr) <= this_ms2_tol)[0]

        if len(idx_list) == 0:
            continue

        # retrieve all subformulas within tolerance
        this_subform_arr = subform_arr[idx_list, :]
        this_mass = mass_arr[idx_list]

        # dbe filter (DBE >= -0.5)
        bool_arr_1 = _dbe_subform_filter(this_subform_arr, -0.5)

        # SENIOR rules filter, a soft version
        bool_arr_2 = _senior_subform_filter(this_subform_arr, mf.adduct.pos_mode)

        # valid subformula check
        bool_arr_3 = _valid_subform_check(this_subform_arr, pre_charged_arr, allow_low_op)

        # combine filters
        bool_arr = bool_arr_1 & bool_arr_2 & bool_arr_3
        this_subform_arr = this_subform_arr[bool_arr, :]
        this_mass = this_mass[bool_arr]

        # if no valid subformula, skip
        if this_subform_arr.shape[0] == 0:
            continue

        frag_exp = FragExplanation(mf.ms2_processed.idx_array[i],
                                   Formula._from_array(this_subform_arr[0, :], ion_mode_int, this_mass[0]),
                                   Formula._from_array(pre_charged_arr - this_subform_arr[0, :], 0))
        # add all subformulas
        if len(this_mass) > 1:
            for j in range(1, len(this_mass)):
                frag_exp.add_frag_nl(Formula._from_array(this_subform_arr[j, :], ion_mode_int, this_mass[j]),
                                     Formula._from_array(pre_charged_arr - this_subform_arr[j, :], 0))

        if candidate_space is None:
            # create CandidateSpace object
            candidate_space = CandidateSpace(cf.formula.array, pre_charged_arr, frag_exp_ls=[frag_exp])
        else:
            candidate_space.add_frag_exp(frag_exp)

    # if no MS2 explanation, return original candidate formula
    if not candidate_space:
        return cf

    # refine MS2 explanation
    ms2_iso_tol = ms2_tol if not ppm else ms2_tol * mf.mz * 1e-6
    ms2_iso_tol = max(ms2_iso_tol, 0.02)
    candidate_form = candidate_space.refine_explanation(mf, ms2_iso_tol)

    # copy other attributes
    candidate_form.ms1_isotope_similarity = cf.ms1_isotope_similarity
    candidate_form.formula_feature_array = cf.formula_feature_array
    candidate_form.exp_ms2_sum_int = cf.exp_ms2_sum_int
    candidate_form.db_existed = cf.db_existed

    return candidate_form


_ASSIGN_SUBFORMULA_DB_CACHE = None


def _is_db_backed_low_op(
    form_arr: np.ndarray, pos_mode: bool, pre_charged_arr: Union[np.ndarray, None] = None
) -> bool:
    """Return True if a low-O/P precursor exists in the local default formula_db."""
    global _ASSIGN_SUBFORMULA_DB_CACHE
    neutral_low_op = bool(form_arr[10] > 0 and form_arr[9] < 2 * form_arr[10])
    charged_low_op = bool(
        pre_charged_arr is not None
        and pre_charged_arr[10] > 0
        and pre_charged_arr[9] < 2 * pre_charged_arr[10]
    )
    if not (neutral_low_op or charged_low_op):
        return False
    try:
        if _ASSIGN_SUBFORMULA_DB_CACHE is None:
            from msbuddy._database import load_database
            from msbuddy.load import get_data_files
            db_info = get_data_files().get('formula_db')
            if not db_info or not db_info['exists']:
                return False
            basic_db, halogen_db = load_database(db_info['path'])
            _ASSIGN_SUBFORMULA_DB_CACHE = {
                'basic_db_mass': basic_db[0],
                'basic_db_formula': basic_db[1],
                'basic_db_idx': basic_db[2],
                'halogen_db_mass': halogen_db[0],
                'halogen_db_formula': halogen_db[1],
                'halogen_db_idx': halogen_db[2],
                'common_loss_db': np.empty((0, 12), dtype=np.int16),
                'common_frag_db': np.empty((0, 12), dtype=np.int16),
            }
        from msbuddy.query import check_formula_existence
        db_ok, _ = check_formula_existence(form_arr, pos_mode, False, _ASSIGN_SUBFORMULA_DB_CACHE)
        return bool(db_ok)
    except Exception:
        return False


def assign_subformula(ms2_mz: List, precursor_formula, adduct: str,
                      ms2_tol: float = 10, ppm: bool = True,
                      dbe_cutoff: float = 0.0,
                      allow_low_op: Union[bool, None] = None) -> List[SubformulaResult]:
    """
    Assign subformulas to MS2 peaks as singly charged ions. Radical ions are considered.
    :param ms2_mz: MS2 m/z list
    :param precursor_formula: uncharged formula string or element-count mapping
    :param adduct: adduct string, e.g., [M+H]+
    :param ms2_tol: MS2 tolerance
    :param ppm: whether MS2 tolerance is in ppm
    :param dbe_cutoff: float, DBE cutoff
    :param allow_low_op: whether to allow O < 2*P fragments/losses (None auto-enables for DB-backed low-O/P precursors)
    :return: a list of SubformulaResult objects
    """
    composition = read_formula(precursor_formula) if isinstance(precursor_formula, str) else precursor_formula
    form_arr = _composition_to_array(composition)

    # convert adduct to array
    valid_adduct, pos_mode = check_adduct(adduct)
    if not valid_adduct:
        raise ValueError("Invalid adduct string.")
    ion = Adduct(adduct, pos_mode, report_invalid=True)
    ion_mode_int = 1 if pos_mode else -1

    # enumerate all subformulas
    pre_charged_arr = form_arr.astype(np.int64) * ion.m + ion.net_formula.array.astype(np.int64)
    if np.any(pre_charged_arr < 0) or np.any(pre_charged_arr > np.iinfo(np.int16).max):
        raise ValueError('The adduct produces invalid precursor element counts.')
    if len(ms2_mz) == 0:
        return []
    allow_low_op_resolved = (
        _is_db_backed_low_op(form_arr, pos_mode, pre_charged_arr)
        if allow_low_op is None
        else bool(allow_low_op)
    )
    pre_charged_arr = pre_charged_arr.astype(np.int16)
    subform_arr = enumerate_subformula(pre_charged_arr)

    # mono mass
    mass_arr = _calc_subform_mass(subform_arr, ion_mode_int)

    # assign ms2 explanation
    out_list = []
    for k, mz in enumerate(ms2_mz):
        # retrieve all indices of mass within tolerance
        this_ms2_tol = ms2_tol if not ppm else ms2_tol * mz * 1e-6
        idx_list = np.where(abs(mz - mass_arr) <= this_ms2_tol)[0]

        if len(idx_list) == 0:
            out_list.append(SubformulaResult(k, []))
            continue

        # retrieve all subformulas within tolerance
        this_subform_arr = subform_arr[idx_list, :]
        this_mass = mass_arr[idx_list]

        # dbe filter (DBE >= dbe_cutoff)
        bool_arr_1 = _dbe_subform_filter(this_subform_arr, dbe_cutoff)

        # SENIOR rules filter, a soft version
        bool_arr_2 = _senior_subform_filter(this_subform_arr, pos_mode)

        # valid subformula check
        bool_arr_3 = _valid_subform_check(this_subform_arr, pre_charged_arr, allow_low_op_resolved)

        # combine filters
        bool_arr = bool_arr_1 & bool_arr_2 & bool_arr_3
        this_subform_arr = this_subform_arr[bool_arr, :]
        this_mass = this_mass[bool_arr]

        # if no valid subformula, skip
        if this_subform_arr.shape[0] == 0:
            out_list.append(SubformulaResult(k, []))
            continue

        # create SubformulaResult object
        subform_list = []
        for j in range(this_subform_arr.shape[0]):
            form = Formula._from_array(this_subform_arr[j, :], ion_mode_int, this_mass[j])
            subform_list.append(FormulaResult(form.__str__(), form.mass, mz))
        out_list.append(SubformulaResult(k, subform_list))

    return out_list
