# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""
File: base.py
Author: Shipei Xing
Email: sxing@fudan.edu.cn
GitHub: Philipbear
Description: base classes for msbuddy
"""

import logging
import re
from typing import Mapping, Union, Tuple, List, Sequence, Optional

import numpy as np
from chemparse import parse_formula
from numba import njit

from msbuddy.utils import (SUPPORTED_ELEMENTS, _array_to_composition,
                           _composition_to_array, _validate_elements, form_arr_to_str, read_formula)

mass_i = 1.0033548  # mass of neutron
mass_e = 0.0005486  # mass of electron
_ADDUCT_TERM_PATTERN = re.compile(r'([+-])(\d*)([A-Za-z][A-Za-z0-9]*)')
_ADDUCT_ALIASES = (
    ('IsoProp', 'C3H8O'), ('DMSO', 'C2H6OS'), ('ACN', 'C2H3N'),
    ('TFA', 'CF3COOH'), ('HFA', 'HCOOH'), ('Hac', 'CH3COOH'),
    ('HAc', 'CH3COOH'), ('HAC', 'CH3COOH'), ('MeOH', 'CH4O'),
    ('FA', 'HCOOH'), ('Ac', 'CH3COO'), ('ac', 'CH3COO'), ('AC', 'CH3COO'),
)


def _expand_adduct_aliases(string):
    for alias, formula in _ADDUCT_ALIASES:
        string = string.replace(alias, formula)
    return string


def _validate_adduct_elements(string):
    """Reject unsupported elements in supplied adduct terms, including aliases."""
    if not isinstance(string, str):
        return
    expanded = _expand_adduct_aliases(string.replace(' ', ''))
    precursor = re.match(r'^\[\d*M(?=[+\-\]])', expanded)
    start = precursor.end() if precursor else max(expanded.find('[') + 1, 0)
    end = expanded.find(']', start)
    if end < 0:
        end = len(expanded)
    _validate_elements(re.findall(r'[A-Z][a-z]?', expanded[start:end]))

logging.basicConfig(level=logging.WARNING)


class Formula:
    """A molecular formula defined by element counts and an optional charge."""

    alphabet = list(SUPPORTED_ELEMENTS)
    mass_arr = np.array([12.000000, 1.007825, 78.918336, 34.968853, 18.998403, 126.904473, 38.963707, 14.003074,
                         22.989769, 15.994915, 30.973762, 31.972071], dtype=np.float32)

    def __init__(self,
                 composition: Mapping[str, int],
                 charge: int = 0,
                 mass: Union[float, None] = None,
                 isotope: int = 0):
        """Create a formula from a mapping such as ``{'C': 6, 'H': 12, 'O': 6}``."""
        self._init_from_array(_composition_to_array(composition), charge, mass, isotope)

    @classmethod
    def from_string(cls, formula: str, charge: int = 0):
        """Create a formula from a molecular formula string."""
        return cls(read_formula(formula), charge=charge)

    @classmethod
    def _from_array(cls, array, charge: int, mass: Union[float, None] = None, isotope: int = 0):
        """Construct from trusted internal arrays, including signed adduct changes."""
        instance = cls.__new__(cls)
        instance._init_from_array(array, charge, mass, isotope)
        return instance

    def _init_from_array(self, array, charge, mass, isotope):
        self.array = np.int16(array)
        self.charge = charge
        self.dbe = calc_formula_dbe(np.asarray(array))
        self.isotope = isotope

        # fill in mass directly from formula database, otherwise calculate
        if mass is None:
            self.mass = calc_formula_mass(np.float32(array), charge, isotope)
        else:
            self.mass = mass

    @property
    def composition(self) -> dict:
        """A new dictionary containing the nonzero element counts."""
        return _array_to_composition(self.array)

    def __bool__(self):
        # if all elements are 0, then return False
        return bool(np.any(self.array))

    def __str__(self) -> str:
        if not self:
            return 'Null'
        return form_arr_to_str(self.array)


@njit(cache=True)
def calc_formula_dbe(arr):
    """
    calculate dbe of a formula
    :return: dbe
    """
    # ["C", "H", "Br", "Cl", "F", "I", "K", "N", "Na", "O", "P", "S"]
    # DBE: C + 1 - (H + F + Cl + Br + I + Na + K)/2 + (N + P)/2
    dbe = arr[0] + 1 - (arr[1] + arr[4] + arr[3] + arr[2] + arr[5] + arr[8] + arr[6]) / 2 + (arr[7] + arr[10]) / 2
    return dbe


@njit(cache=True)
def calc_formula_mass(array, charge, isotope):
    """
    calculate monoisotopic mass of a formula, charge adjusted
    :return: mass
    """
    ele_mass_arr = np.array([12.000000, 1.007825, 78.918336, 34.968853, 18.998403, 126.904473, 38.963707, 14.003074,
                             22.989769, 15.994915, 30.973762, 31.972071], dtype=np.float32)
    if charge == 0:
        mass = float(np.sum(array * ele_mass_arr) + isotope * mass_i)
    else:
        mass = float((np.sum(array * ele_mass_arr) - charge * mass_e + isotope * mass_i) / abs(charge))
    return mass


@njit(cache=True)
def senior_rules(form_arr: np.array) -> bool:
    """
    Filter formulas by SENIOR rules.
    :param form_arr: 1D array
    :return: bool
    """
    senior_1_1_arr = 6 * form_arr[11] + 5 * form_arr[10] + 4 * form_arr[0] + 3 * form_arr[7] + 2 * form_arr[9] + \
                     form_arr[1] + form_arr[4] + form_arr[3] + form_arr[2] + form_arr[5] + form_arr[8] + form_arr[6]
    senior_2_arr = np.sum(form_arr)
    return senior_1_1_arr >= 2 * (senior_2_arr - 1)


class Spectrum:
    def __init__(self, mz_array: np.array, int_array: np.array):
        """
        :param mz_array: np.array
        :param int_array: np.array
        """
        # convert to np array
        with np.errstate(over='ignore'):
            mz_array = np.array(mz_array, dtype=np.float32)
            int_array = np.array(int_array, dtype=np.float32)

        # mz_array and int_array must have the same length
        if len(mz_array) != len(int_array):
            raise ValueError("mz_array and int_array must have the same length")

        # sort by mz_array
        idx = np.argsort(mz_array)
        self.mz_array = np.float32(mz_array[idx])
        self.int_array = np.float32(int_array[idx])

    def __str__(self) -> str:
        return f"Spectrum(mz={self.mz_array}, int={self.int_array})"

    def __bool__(self):
        return self.mz_array.size != 0

    def __len__(self):
        return self.mz_array.size


class Adduct:
    """
    Adduct class
    :attr string: str
    :attr pos_mode: bool
    :attr charge: int
    :attr m: int
    :attr net_formula: Formula
    :attr loss_formula: Formula, the sum loss formula within the adduct
    """

    # for example, [M+H-H2O]+ has loss formula H2O; [M+Na]+ has no loss formula;
    # [M - 2H2O - Cl] - has loss formula H4O2Cl

    def __init__(self,
                 string: Union[str, None],
                 pos_mode: bool,
                 report_invalid: bool = False):
        """
        :param string: adduct string, e.g. [M+H]+
        :param pos_mode: True for positive mode, False for negative mode
        """
        if string is None:
            self.string = "[M+H]+" if pos_mode else "[M-H]-"
        else:
            self.string = string.replace(" ", "")

        self.pos_mode = pos_mode
        _validate_adduct_elements(self.string)

        if self._check_common():
            pass
        elif self._check_valid_style():
            self._exchange()
            if self._check_valid_character():
                try:
                    self._calc_m()
                    self._calc_charge()
                except (IndexError, ValueError):
                    self._invalid(string, report_invalid)
                    return
                if self.m <= 0 or self.charge == 0 or (self.charge > 0) != self.pos_mode:
                    self._invalid(string, report_invalid)
                    return
                try:
                    self._calc_loss_and_net_formula(report_invalid)
                except (IndexError, TypeError, ValueError, OverflowError):
                    self._invalid(string, report_invalid)
            else:
                self._invalid(string, report_invalid)
        else:
            self._invalid(string, report_invalid)

    def __str__(self):
        return f"{self.string}; charge: {self.charge}; m: {self.m}"

    def _check_valid_style(self) -> bool:
        """
        check whether the adduct string is valid
        :return: True for valid, False for invalid
        """
        if self.string.count(']') == 1 and self.string.count('[') == 1 and 'M' in self.string:
            if ("+" in self.string[len(self.string) - 1] and self.pos_mode) \
                    or ("-" in self.string[len(self.string) - 1] and not self.pos_mode):
                return True
        return False

    # return true for valid characters in the string (except the common abbr.)
    def _check_valid_character(self) -> bool:
        valid_elements = {"-", "+", "C", "H", "Br", "Cl", "F", "I", "K", "N", "Na", "O", "P", "S"}

        m_index = self.string.index('M')
        right_index = self.string.index(']')
        segment = self.string[m_index + 1: right_index]

        i = 0
        while i < len(segment):
            # Check for two-character elements
            if i < len(segment) - 1 and segment[i:i + 2] in valid_elements:
                i += 2
            # Check for one-character elements and digits
            elif segment[i] in valid_elements or segment[i].isdigit():
                i += 1
            else:
                return False
        return True

    # return default value for invalid adduct
    def _invalid(self, string, report_invalid: bool = False):
        if report_invalid:
            raise ValueError("Adduct cannot be parsed: " + string)
        else:
            if self.pos_mode:
                logging.warning("Adduct cannot be parsed: " + string + ", set to [M+H]+")
                self.string = "[M+H]+"
                self.charge = +1
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
            else:
                logging.warning("Adduct cannot be parsed: " + string + ", set to [M-H]-")
                self.string = "[M-H]-"
                self.charge = -1
                self.loss_formula = Formula._from_array(array=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
                self.net_formula = Formula._from_array(array=[0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
            self.m = 1

    def _check_common(self) -> bool:
        if self.pos_mode and self.string in ['[M+H]+', '[M+NH4]+', '[M+Na]+', '[M+K]+', '[M+H-H2O]+', '[M-H2O+H]+']:
            self.charge = +1
            self.m = 1
            if self.string == '[M+H]+':
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
            elif self.string == '[M+NH4]+':
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 4, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], charge=0)
            elif self.string == '[M+Na]+':
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], charge=0)
            elif self.string == '[M+K]+':
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], charge=0)
            else:
                self.loss_formula = Formula._from_array(array=[0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], charge=0)
                self.net_formula = Formula._from_array(array=[0, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0], charge=0)
            return True
        elif (not self.pos_mode) and self.string in ['[M-H]-', '[M+Cl]-', '[M+Br]-', '[M-H2O-H]-', '[M-H-H2O]-']:
            self.charge = -1
            self.m = 1
            if self.string == '[M-H]-':
                self.loss_formula = Formula._from_array(array=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
                self.net_formula = Formula._from_array(array=[0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
            elif self.string == '[M+Cl]-':
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
            elif self.string == '[M+Br]-':
                self.loss_formula = None
                self.net_formula = Formula._from_array(array=[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], charge=0)
            else:
                self.loss_formula = Formula._from_array(array=[0, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], charge=0)
                self.net_formula = Formula._from_array(array=[0, -3, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0], charge=0)
            return True
        return False

    def _calc_charge(self):
        suffix = self.string.split(']', 1)[1]
        if re.fullmatch(r'\d*[+-]', suffix) is None:
            raise ValueError('Invalid adduct charge')
        magnitude = int(suffix[:-1]) if suffix[:-1] else 1
        self.charge = magnitude if suffix[-1] == '+' else -magnitude

    def _calc_m(self):
        idx = self.string.index('M')
        if not self.string.startswith('[') or idx > self.string.index(']'):
            raise ValueError('Invalid adduct multiplier')
        multiplier = self.string[1:idx]
        if multiplier and not multiplier.isdigit():
            raise ValueError('Invalid adduct multiplier')
        self.m = int(multiplier) if multiplier else 1

    # exchange adduct name
    def _exchange(self):
        self.string = _expand_adduct_aliases(self.string)

    def _calc_loss_and_net_formula(self, report_invalid: bool = False):
        """Parse each signed adduct term and apply its own multiplier."""
        expression = self.string[self.string.index('M') + 1:self.string.index(']')]
        element_indices = {element: index for index, element in enumerate(Formula.alphabet)}
        add_array = np.zeros(12, dtype=np.int64)
        loss_array = np.zeros(12, dtype=np.int64)
        max_atom_count = np.iinfo(np.int16).max
        position = 0

        while position < len(expression):
            match = _ADDUCT_TERM_PATTERN.match(expression, position)
            if match is None:
                self._invalid(self.string, report_invalid)
                return
            sign, multiplier_str, formula_str = match.groups()
            multiplier = int(multiplier_str) if multiplier_str else 1
            parsed = parse_formula(formula_str)
            if multiplier <= 0 or not parsed:
                self._invalid(self.string, report_invalid)
                return

            target = add_array if sign == '+' else loss_array
            has_atoms = False
            for element, count in parsed.items():
                if element not in element_indices or count < 0 or count != int(count):
                    self._invalid(self.string, report_invalid)
                    return
                amount = int(count) * multiplier
                index = element_indices[element]
                if amount + int(target[index]) > max_atom_count:
                    self._invalid(self.string, report_invalid)
                    return
                target[index] += amount
                has_atoms = has_atoms or amount > 0
            if not has_atoms:
                self._invalid(self.string, report_invalid)
                return
            position = match.end()

        if position == 0:
            self._invalid(self.string, report_invalid)
            return
        self.net_formula = Formula._from_array(array=add_array - loss_array, charge=0)
        self.loss_formula = Formula._from_array(array=loss_array, charge=0)


def check_adduct(adduct_str: str) -> Tuple[bool, bool]:
    """
    given an adduct string, check whether it is valid, and determine its ion mode
    :param adduct_str: adduct string
    :return: (valid, pos_mode)
    """
    # check whether the adduct string is valid
    adduct_str = adduct_str.replace(" ", "")
    # check '[' and ']' and 'M'
    if adduct_str.count(']') != 1 or adduct_str.count('[') != 1 or 'M' not in adduct_str:
        return False, False
    # check sign after ']'
    if adduct_str[len(adduct_str) - 1] not in ['+', '-']:
        return False, False

    # ion mode
    pos_mode = True if adduct_str[len(adduct_str) - 1] == '+' else False
    return True, pos_mode


class ProcessedMS1:
    """
    Processed MS1 class
    :attr mz_tol: float
    :attr ppm: bool
    :attr idx_array: np.array, for retrieving raw indices of peaks, record raw indices of selected peaks e.g., [3,5,6]
    :attr mz_array: np.array
    :attr int_array: np.array
    """

    def __init__(self, mz: float, raw_spec: Spectrum, charge: int,
                 mz_tol: float, ppm: bool,
                 isotope_bin_mztol: float, max_isotope_cnt: int):
        if raw_spec:
            self.mz_tol = mz_tol
            self.ppm = ppm
            self._find_ms1_isotope(mz, raw_spec, charge, isotope_bin_mztol, max_isotope_cnt)
        else:
            self.idx_array = np.array([], dtype=int)
            self.mz_array = np.array([], dtype=np.float32)
            self.int_array = np.array([], dtype=np.float32)

    def __bool__(self):
        return self.mz_array.size != 0

    def __str__(self) -> str:
        return f"ProcessedMS1(idx={self.idx_array}, mz={self.mz_array}, int={self.int_array})"

    def __len__(self):
        return self.mz_array.size

    def _find_ms1_isotope(self, mz: float, raw_spec: Spectrum, charge: int,
                          isotope_bin_mztol: float, max_isotope_cnt: int):
        """
        find the MS1 isotope pattern from MS1 raw spectrum, record all peaks (could have multiple peaks in one bin)
        :param mz: precursor mz
        :param raw_spec: raw ms1 spectrum
        :param charge: precursor charge
        :param isotope_bin_mztol: isotope bin m/z tolerance
        :param max_isotope_cnt: maximum isotope count
        :return: idx array, mz array, int array
        """

        tmp_mz_diff = mz * self.mz_tol * 1e-6 if self.ppm else self.mz_tol

        # Peaks with nonpositive or nonfinite intensity cannot contribute an
        # isotope pattern. Keep raw indices for reporting after filtering.
        valid_idx = np.flatnonzero(np.isfinite(raw_spec.mz_array) &
                                   np.isfinite(raw_spec.int_array) &
                                   (raw_spec.mz_array > 0) & (raw_spec.int_array > 0))
        valid_mz = raw_spec.mz_array[valid_idx]

        # find the closest peak to the precursor mz
        m0_found, idx = _find_m0(mz, valid_mz, tmp_mz_diff)
        if not m0_found:
            self.idx_array = np.array([])
            self.mz_array = np.array([], dtype=np.float32)
            self.int_array = np.array([], dtype=np.float32)
            return

        # fill in M0
        idx = valid_idx[idx]
        self.idx_array = np.array([idx])
        self.mz_array = np.array([raw_spec.mz_array[idx]])
        self.int_array = np.array([raw_spec.int_array[idx]])

        # find other isotope peaks
        idx_arr = valid_idx[_find_iso_peaks(mz, valid_mz, charge, isotope_bin_mztol, max_isotope_cnt)]

        self.idx_array = np.concatenate((self.idx_array, idx_arr))
        self.mz_array = np.concatenate((self.mz_array, raw_spec.mz_array[idx_arr]))
        self.int_array = np.concatenate((self.int_array, raw_spec.int_array[idx_arr]))


def _find_m0(mz: float, mz_array: np.array, mz_diff: float) -> Tuple[bool, int]:
    """
    find ms1 isotope M0 peak (for class ProcessedMS1)
    :param mz: float
    :param mz_array: np.array
    :param mz_diff: float
    :return: bool (M0 found) & index of the closest peak to the precursor mz
    """
    m0_found = False
    idx = 0
    tmp_mz_diff = mz_diff
    for k, m in enumerate(mz_array):
        if abs(m - mz) <= tmp_mz_diff:
            m0_found = True
            idx = k
            tmp_mz_diff = abs(m - mz)
    return m0_found, idx


def _find_iso_peaks(mz: float, mz_arr: np.array, charge: int,
                    isotope_bin_mztol: float, max_isotope_cnt: int) -> np.array:
    """
    find ms1 isotope M1, M2, ... peaks (for class ProcessedMS1)
    :param mz: float
    :param mz_arr: np.array
    :param charge: int
    :param isotope_bin_mztol: float
    :param max_isotope_cnt: int
    :return: idx array, mz array, int array
    """
    idx_array = np.array([], dtype=int)
    tmp_mz = mz
    for k in range(max_isotope_cnt - 1):
        tmp_mz += mass_i / abs(charge)
        found = False
        for j, m in enumerate(mz_arr):
            if abs(m - tmp_mz) <= isotope_bin_mztol:
                found = True
                idx_array = np.append(idx_array, j)
        if not found:
            break
    return idx_array


class ProcessedMS2:
    """
    Processed MS2 class
    :attr mz_tol: float
    :attr ppm: bool
    :attr idx_array: np.array, for retrieving raw indices of peaks, record raw indices of selected peaks e.g., [3,5,6]
    :attr mz_array: np.array
    :attr int_array: np.array
    """

    def __init__(self, mz: float, raw_spec: Spectrum,
                 mz_tol: float, ppm: bool,
                 rel_int_denoise_cutoff: float,
                 top_n_per_50_da: int,
                 charge: int = 1):
        if raw_spec:
            self.mz_tol = mz_tol
            self.ppm = ppm
            self._preprocess(mz, raw_spec, rel_int_denoise_cutoff, top_n_per_50_da, charge)
        else:
            self.idx_array = np.array([], dtype=int)
            self.mz_array = np.array([], dtype=np.float32)
            self.int_array = np.array([], dtype=np.float32)

    def __bool__(self):
        return self.mz_array.size != 0

    def __str__(self) -> str:
        return f"ProcessedMS2(idx={self.idx_array}, mz={self.mz_array}, int={self.int_array})"

    def __len__(self):
        return len(self.mz_array)

    def _preprocess(self, mz: float, raw_spec: Spectrum,
                    rel_int_denoise_cutoff: float, top_n_per_50_da: int, charge: int):
        """
        preprocess MS2 spectrum, denoise (optional), de-precursor
        :param mz: precursor mz
        :param raw_spec: raw ms2 spectrum
        :param rel_int_denoise_cutoff: relative intensity cutoff
        :param top_n_per_50_da: max fragment count reserved for every 50 Da
        :return: fill self.idx_array, self.mz_array, self.int_array
        """

        # de-precursor
        if len(raw_spec.mz_array) > 0:
            self._deprecursor(mz, raw_spec, charge)

        # denoise
        if len(self.mz_array) > 0:
            self._denoise(rel_int_denoise_cutoff)

        # keep top_n_per_50_da peaks in each 50 Da
        if len(self.mz_array) > 0:
            self._keep_top_n_per_50_da(top_n_per_50_da)

        # top n fragment
        if len(self.mz_array) > 0:
            top_n_frag = _calc_top_n_frag(mz)
            if len(self.mz_array) > top_n_frag:
                idx = np.argsort(self.int_array)
                reserved_idx = self.int_array >= self.int_array[idx[-top_n_frag]]
                self.idx_array = self.idx_array[reserved_idx]
                self.mz_array = self.mz_array[reserved_idx]
                self.int_array = self.int_array[reserved_idx]

    def _denoise(self, rel_int_denoise_cutoff: float):
        """
        denoise MS2 spectrum
        :param rel_int_denoise_cutoff: relative intensity cutoff
        :return: fill self.idx_array, self.mz_array, self.int_array
        """

        # sort by intensity, increasing
        idx = np.argsort(self.int_array)
        sorted_int = self.int_array[idx]

        final_int_threshold = rel_int_denoise_cutoff * sorted_int[-1]

        # refill self.idx_array, self.mz_array, self.int_array
        reserved_idx = self.int_array >= final_int_threshold
        self.idx_array = self.idx_array[reserved_idx]
        self.mz_array = self.mz_array[reserved_idx]
        self.int_array = self.int_array[reserved_idx]

    def _deprecursor(self, mz: float, raw_spec: Spectrum, charge: int):
        """
        de-precursor
        :param mz: precursor mz
        :return: fill self.idx_array, self.mz_array, self.int_array
        """

        # Singly charged fragments can have a larger m/z than a multiply
        # charged precursor. Retain them below the precursor's total mass,
        # while still excluding the precursor and its nearby isotopes.
        mz_tol = mz * self.mz_tol * 1e-6 if self.ppm else self.mz_tol
        fragment = raw_spec.mz_array < (mz - 1.5 - mz_tol)
        if abs(charge) > 1:
            fragment |= ((raw_spec.mz_array > mz + 1.5 + mz_tol) &
                         (raw_spec.mz_array < mz * abs(charge) - 1.5 - mz_tol))
        idx = (np.isfinite(raw_spec.mz_array) & np.isfinite(raw_spec.int_array) &
               (raw_spec.mz_array > 0) & (raw_spec.int_array > 0) &
               fragment)

        self.idx_array = np.arange(len(raw_spec.mz_array))[idx]
        self.mz_array = raw_spec.mz_array[idx]
        self.int_array = raw_spec.int_array[idx]

    def _keep_top_n_per_50_da(self, top_n_per_50_da: int):
        """
        keep top_n_per_50_da peaks in each 50 Da
        :param top_n_per_50_da: max fragment count reserved for every 50 Da
        :return: fill self.idx_array, self.mz_array, self.int_array
        """
        if top_n_per_50_da <= 1:
            return

        bool_arr = ms2_denoise(mz_arr=self.mz_array, int_arr=self.int_array, top_n=top_n_per_50_da)
        self.idx_array = self.idx_array[bool_arr]
        self.mz_array = self.mz_array[bool_arr]
        self.int_array = self.int_array[bool_arr]

    def normalize_intensity(self, method: str = 'sum'):
        """
        normalize intensity
        :param method: 'sum' or 'max'
        :return: fill self.int_array
        """
        if method == 'sum':
            self.int_array = self.int_array / np.sum(self.int_array)
        elif method == 'max':
            self.int_array = self.int_array / np.max(self.int_array)


@njit(cache=True)
def ms2_denoise(mz_arr, int_arr, top_n=6, per_mass_range=50):
    """
    keep top_n peaks in each per_mass_range
    """
    group_arr = mz_arr // per_mass_range
    bool_arr = np.array([True] * len(int_arr))

    for group in np.unique(group_arr):
        group_idx = np.where(group_arr == group)[0]
        if len(group_idx) > top_n:
            int_threshold = np.sort(int_arr[group_idx])[-top_n]
            bool_arr[group_idx] = int_arr[group_idx] >= int_threshold

    return bool_arr


def _calc_top_n_frag(pre_mz: float) -> int:
    """
    calculate top n frag No., a linear function of precursor m/z (for class ProcessedMS2)
    :param pre_mz: precursor m/z
    :param max_frag_reserved: max fragment count reserved
    :return: top n frag No. (int)
    """
    top_n = int(20 + 0.05 * pre_mz)
    return top_n


class MS2Explanation:
    """
    MS2Explanation class, used for storing MS2 explanation.
    """

    def __init__(self, idx_array: np.array,
                 explanation_list: List[Union[Formula, None]]):
        self.idx_array = idx_array  # indices of peaks in MS2 spectrum
        self.explanation_list = explanation_list  # List[Formula], isotope peaks are included

    def __str__(self):
        out_str = ""
        for i in range(len(self.idx_array)):
            out_str += "idx: {}, formula: {}\n".format(self.idx_array[i], str(self.explanation_list[i]))
        return out_str

    def __len__(self):
        return len(self.idx_array)

    def __bool__(self):
        return len(self) > 0


class CandidateFormula:
    """
    CandidateFormula is a class for storing a candidate formula. It's used in MetaFeature.candidate_formula_list.
    precursor formula in CandidateFormula is a neutral formula
    """

    def __init__(self, formula: Formula,
                 charged_formula: Union[Formula, None] = None,
                 mz_error: Union[float, None] = None,
                 exp_ms2_sum_int: Union[float, None] = None,
                 ms2_raw_explanation: Union[MS2Explanation, None] = None,
                 db_existed: bool = False,
                 optimal_formula: bool = False,
                 ms2_refined_explanation: Union[MS2Explanation, None] = None):
        self.formula = formula  # neutral formula
        self.charged_formula = charged_formula  # charged formula
        self.mz_error = mz_error  # mz error in ppm or Da, depending on config
        self.estimated_prob = None  # estimated probability (ML score, not normalized)
        self.normed_estimated_prob = None  # coherent posterior mass; may sum to less than one across candidates
        self.estimated_fdr = None  # expected false fraction of this query's candidate prefix
        self.formula_feature_array = None  # formula feature array
        self.ms1_isotope_similarity = None
        self.exp_ms2_sum_int = exp_ms2_sum_int  # sum of MS2 intensity of peaks explained (during bottom-up search)
        self._ms2_raw_explanation = ms2_raw_explanation  # ms2 explanation during subformula assignment
        self._ms2_raw_explanation_lazy = None  # optional (idx_array, frag_arrs, charge) for lazy materialization
        self.db_existed = db_existed  # whether this formula is in the formula database
        self.adduct = None  # optional Adduct populated in adduct="auto" or v2 mode

    @property
    def ms2_raw_explanation(self):
        if self._ms2_raw_explanation is None and self._ms2_raw_explanation_lazy is not None:
            idx_arr, frag_arrs, charge = self._ms2_raw_explanation_lazy
            if isinstance(charge, (int, np.integer)):
                q_val = int(charge)
                explanation_list = [Formula._from_array(row.copy(), q_val) for row in frag_arrs]
            else:
                explanation_list = [Formula._from_array(row.copy(), int(q)) for row, q in zip(frag_arrs, charge)]
            self._ms2_raw_explanation = MS2Explanation(
                idx_array=idx_arr,
                explanation_list=explanation_list,
            )
            self._ms2_raw_explanation_lazy = None
        return self._ms2_raw_explanation

    @ms2_raw_explanation.setter
    def ms2_raw_explanation(self, value):
        self._ms2_raw_explanation = value
        self._ms2_raw_explanation_lazy = None
        # self.optimal_formula = optimal_formula
        # self.ms2_refined_explanation = ms2_refined_explanation  # re-annotate frags using global optim.

    @property
    def posterior_error_probability(self):
        """Estimated error for this candidate, including absent-formula mass."""
        if self.normed_estimated_prob is None:
            return None
        return 1. - self.normed_estimated_prob

    def __str__(self):
        cf_str = form_arr_to_str(self.formula.array) + \
                 "  est_prob: " + str(self.estimated_prob) + "  est_fdr: " + str(self.estimated_fdr)
        if self.ms2_raw_explanation:
            cf_str += " ms2_raw_exp: " + str(len(self.ms2_raw_explanation))

        return cf_str


def pool_ms2_spectra(
    spectra: Sequence[Spectrum],
    ppm: bool = True,
    ms2_tol: float = 10.0,
) -> Optional[Spectrum]:
    """Pool multiple MS2 spectra by merging nearby peaks without per-scan normalization."""
    non_empty = [s for s in spectra if s is not None and len(s) > 0]
    if not non_empty:
        return None
    if len(non_empty) == 1:
        return non_empty[0]

    mzs = np.concatenate([np.asarray(s.mz_array, dtype=np.float64) for s in non_empty])
    ints = np.concatenate([np.asarray(s.int_array, dtype=np.float64) for s in non_empty])
    valid = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
    mzs = mzs[valid]
    ints = ints[valid]
    if len(mzs) == 0:
        return None

    order = np.argsort(mzs, kind='stable')
    mzs = mzs[order]
    ints = ints[order]

    merged_mzs: List[float] = []
    merged_ints: List[float] = []
    cur_sum_w_mz = float(mzs[0]) * float(ints[0])
    cur_sum_int = float(ints[0])
    cur_mz = float(mzs[0])

    tol_val = max(float(ms2_tol), 0.0)
    for idx in range(1, len(mzs)):
        mz_i = float(mzs[idx])
        int_i = float(ints[idx])
        tol_da = min(0.02, cur_mz * tol_val * 1e-6 if ppm else tol_val)
        if mz_i - cur_mz <= tol_da:
            cur_sum_w_mz += mz_i * int_i
            cur_sum_int += int_i
            cur_mz = cur_sum_w_mz / cur_sum_int
        else:
            merged_mzs.append(cur_mz)
            merged_ints.append(cur_sum_int)
            cur_sum_w_mz = mz_i * int_i
            cur_sum_int = int_i
            cur_mz = mz_i
    merged_mzs.append(cur_mz)
    merged_ints.append(cur_sum_int)
    return Spectrum(merged_mzs, merged_ints)


class MetaFeature:
    """
    MetaFeature class, used for storing a metabolic feature.
    """

    def __init__(self,
                 identifier: Union[str, int],
                 mz: float,
                 charge: int,
                 rt: Union[float, None] = None,  # retention time in seconds
                 adduct: Union[str, None] = None,
                 ms1: Union[Spectrum, None] = None,
                 ms2: Union[Spectrum, Sequence[Spectrum], None] = None,
                 instrument: Union[str, None] = None,
                 collision_energy=None,
                 collision_energy_unit: Union[str, None] = None):
        """
        Instantiate a new MetaFeature object.
        :param identifier: identifier (str or int)
        :param mz: precursor m/z (float)
        :param charge: precursor charge (int)
        :param rt: retention time in seconds (float)
        :param adduct: adduct string, e.g., "[M+H]+" (str)
        :param ms1: MS1 spectrum (Spectrum class)
        :param ms2: MS2 spectrum (Spectrum class or sequence of Spectrum)
        :param instrument: optional orbitrap or tof acquisition family (qtof and timstof map to tof)
        :param collision_energy: optional energy with explicit units in its string or collision_energy_unit
        :param collision_energy_unit: ev or nce; unspecified numeric units are masked
        """
        if isinstance(charge, (bool, np.bool_)):
            raise ValueError("Charge must be a nonzero integer.")
        if charge == 0:
            raise ValueError("Charge cannot be 0.")
        try:
            integer_charge = int(charge)
            if charge != integer_charge:
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Charge must be a nonzero integer.") from exc
        charge = integer_charge
        if isinstance(mz, (bool, np.bool_, str)):
            raise ValueError("Precursor m/z must be a positive finite number.")
        try:
            mz_float = float(mz)
        except (TypeError, ValueError) as exc:
            raise ValueError("Precursor m/z must be a positive finite number.") from exc
        if not np.isfinite(mz_float) or mz_float <= 0:
            raise ValueError("Precursor m/z must be a positive finite number.")
        self.identifier = identifier
        self.mz = mz_float
        self.rt = rt
        from msbuddy._acquisition import instrument_family, collision_energy as normalize_energy
        self.instrument = instrument_family(instrument)
        self.collision_energy, self.collision_energy_unit = normalize_energy(collision_energy, collision_energy_unit)

        pos_mode = charge > 0
        self.adduct_auto = False
        if isinstance(adduct, str) and adduct.strip().lower() == 'auto':
            self.adduct_auto = True
            if abs(charge) == 1:
                placeholder = '[M+H]+' if pos_mode else '[M-H]-'
            else:
                magnitude = abs(charge)
                sign = '+' if pos_mode else '-'
                placeholder = f'[M{sign}{magnitude}H]{magnitude}{sign}'
            self.adduct = Adduct(placeholder, pos_mode)
        else:
            if adduct is None and abs(charge) > 1:
                magnitude = abs(charge)
                sign = '+' if pos_mode else '-'
                adduct = f'[M{sign}{magnitude}H]{magnitude}{sign}'
            if adduct is not None:
                if not isinstance(adduct, str):
                    raise TypeError('adduct must be a string or None.')
                _validate_adduct_elements(adduct)
                valid_adduct, adduct_pos_mode = check_adduct(adduct)
                if valid_adduct and adduct_pos_mode != pos_mode:
                    raise ValueError(
                        f'Adduct {adduct!r} polarity disagrees with charge {charge}.'
                    )
            self.adduct = Adduct(adduct, pos_mode)  # type: Adduct
            if self.adduct.charge != charge:
                logging.warning('Reported charge %s differs from adduct %s (charge %s); using the adduct charge.',
                                charge, self.adduct.string, self.adduct.charge)

        self.ms1_raw = ms1
        self.ms1_processed = None  # type: ProcessedMS1 or None
        self.ms2_spectra: List[Spectrum] = []
        self.ms2_ce_list: List[Optional[float]] = []
        self._ms2_pooled: Optional[Spectrum] = None
        if ms2 is None:
            self.ms2_raw = None
        elif isinstance(ms2, Spectrum):
            if len(ms2) > 0:
                self.ms2_spectra = [ms2]
                self.ms2_ce_list = [self.collision_energy]
            self.ms2_raw = ms2
        elif isinstance(ms2, Sequence) and not isinstance(ms2, (str, bytes)):
            items = [s for s in ms2 if s is not None]
            if any(not isinstance(s, Spectrum) for s in items):
                raise TypeError("ms2 sequence elements must be Spectrum instances.")
            non_empty = [s for s in items if len(s) > 0]
            self.ms2_spectra = non_empty
            self.ms2_ce_list = [self.collision_energy] * len(non_empty)
            if not non_empty:
                self.ms2_raw = None
            elif len(non_empty) == 1:
                self.ms2_raw = non_empty[0]
            else:
                self.ms2_raw = pool_ms2_spectra(non_empty)
        else:
            raise TypeError("ms2 must be a Spectrum, a sequence of Spectrum objects, or None.")
        self.ms2_processed = None  # type: ProcessedMS2 or None
        self.candidate_formula_list = None  # Union[List[CandidateFormula], None]

    def _effective_ms2_raw(self, ppm: bool = True, ms2_tol: float = 10.0) -> Optional[Spectrum]:
        spectra = [s for s in getattr(self, 'ms2_spectra', ()) if s is not None and len(s) > 0]
        if len(spectra) > 1:
            return pool_ms2_spectra(spectra, ppm=ppm, ms2_tol=ms2_tol)
        if len(spectra) == 1 and self.ms2_raw is None:
            return spectra[0]
        return self.ms2_raw

    def __str__(self):
        mf_str = "mz " + str(self.mz) + "  adduct " + self.adduct.string
        if self.candidate_formula_list:
            mf_str += "  cf count: " + str(len(self.candidate_formula_list))
        else:
            mf_str += "  cf count: 0"
        return mf_str

    def data_preprocess(self, ppm: bool, ms1_tol: float, ms2_tol: float,
                        isotope_bin_mztol: float, max_isotope_cnt: int,
                        rel_int_denoise_cutoff: float,
                        top_n_per_50_da: int):
        """
        Data preprocessing.
        :param ppm: whether to use ppm as m/z tolerance
        :param ms1_tol: m/z tolerance for MS1, used for MS1 isotope pattern
        :param ms2_tol: m/z tolerance for MS2, used for MS2 data
        :param isotope_bin_mztol: m/z tolerance for isotope bin, used for MS1 isotope pattern
        :param max_isotope_cnt: maximum isotope count, used for MS1 isotope pattern
        :param rel_int_denoise_cutoff: relative intensity cutoff for MS2 denoise
        :param top_n_per_50_da: max fragment count reserved for every 50 Da
        :return: fill in ms1_processed and ms2_processed for each metaFeature
        """
        if self.ms1_raw:
            self.ms1_processed = ProcessedMS1(self.mz, self.ms1_raw,
                                              self.adduct.charge,
                                              ms1_tol, ppm, isotope_bin_mztol, max_isotope_cnt)
        else:
            self.ms1_processed = None
        effective_ms2 = self._effective_ms2_raw(ppm, ms2_tol)
        non_empty_cnt = len([s for s in getattr(self, 'ms2_spectra', ()) if s is not None and len(s) > 0])
        if non_empty_cnt > 1:
            self._ms2_pooled = effective_ms2
            self.ms2_raw = effective_ms2
        else:
            self._ms2_pooled = None
            if self.ms2_raw is None and effective_ms2 is not None:
                self.ms2_raw = effective_ms2
        if effective_ms2:
            self.ms2_processed = ProcessedMS2(self.mz, effective_ms2,
                                              ms2_tol, ppm, rel_int_denoise_cutoff, top_n_per_50_da,
                                              charge=self.adduct.charge)
        else:
            self.ms2_processed = None

    def summarize_result(self) -> dict:
        """
        Summarize the annotation result for a MetaFeature.
        :return: dict
        """
        result = {'identifier': self.identifier, 'mz': self.mz, 'rt': self.rt, 'adduct': self.adduct.string,
                  'formula_rank_1': None, 'estimated_fdr': None, 'posterior_error_probability': None,
                  'formula_rank_2': None, 'formula_rank_3': None,
                  'formula_rank_4': None, 'formula_rank_5': None}

        if self.candidate_formula_list:
            result['formula_rank_1'] = form_arr_to_str(self.candidate_formula_list[0].formula.array)
            result['estimated_fdr'] = self.candidate_formula_list[0].estimated_fdr
            result['posterior_error_probability'] = self.candidate_formula_list[0].posterior_error_probability
            if len(self.candidate_formula_list) > 1:
                result['formula_rank_2'] = form_arr_to_str(self.candidate_formula_list[1].formula.array)
            if len(self.candidate_formula_list) > 2:
                result['formula_rank_3'] = form_arr_to_str(self.candidate_formula_list[2].formula.array)
            if len(self.candidate_formula_list) > 3:
                result['formula_rank_4'] = form_arr_to_str(self.candidate_formula_list[3].formula.array)
            if len(self.candidate_formula_list) > 4:
                result['formula_rank_5'] = form_arr_to_str(self.candidate_formula_list[4].formula.array)
        return result
