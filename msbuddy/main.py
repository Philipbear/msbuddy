# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""
File: main.py
Author: Shipei Xing
Email: sxing@fudan.edu.cn
GitHub: Philipbear
Description: main class for msbuddy
"""

import logging
import pathlib
import sys
from collections.abc import Mapping
from multiprocessing import Pool, TimeoutError as PoolTimeoutError, cpu_count
from numbers import Integral
from types import MappingProxyType
from typing import Iterable, Tuple, Union, List

import numpy as np
import pandas as pd
from tqdm import tqdm

from msbuddy.base import MetaFeature, Adduct, check_adduct, senior_rules
from msbuddy.cand import gen_candidate_formula, assign_subformula_cand_form
from msbuddy.export import write_batch_results_cmd
from msbuddy.load import init_db, init_ml_models, load_usi, load_mgf
from msbuddy.ml import predict_formula_probability, calc_fdr
from msbuddy.query import query_neutral_mass, query_precursor_mass
from msbuddy.utils import SUPPORTED_ELEMENTS, _validate_elements, form_arr_to_str, FormulaResult

logging.basicConfig(level=logging.WARNING)

# Worker processes receive their own read-only database references.
shared_data_dict = None

_DEFAULT_ELEMENT_RANGES = {
    'C': (0, 150), 'H': (0, 300), 'Br': (0, 10), 'Cl': (0, 15),
    'F': (0, 80), 'I': (0, 10), 'K': (0, 0), 'N': (0, 30),
    'Na': (0, 0), 'O': (0, 50), 'P': (0, 10), 'S': (0, 15),
}
_HALOGENS = ('Br', 'Cl', 'F', 'I')


def _normalize_element_ranges(element_ranges, halogen):
    if element_ranges is None:
        element_ranges = {}
    if not isinstance(element_ranges, Mapping):
        raise TypeError('element_ranges must map element symbols to (minimum, maximum) pairs.')
    _validate_elements(element_ranges)
    ranges = dict(_DEFAULT_ELEMENT_RANGES)
    for element, bounds in element_ranges.items():
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(f'Range for {element} must be a (minimum, maximum) pair.')
        lower, upper = bounds
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
               for value in (lower, upper)):
            raise ValueError(f'Range for {element} must contain integers.')
        if lower < 0 or upper > np.iinfo(np.int16).max or lower > upper:
            raise ValueError(f'Range for {element} must satisfy 0 <= minimum <= maximum <= 32767.')
        if element in _HALOGENS and not halogen and (lower, upper) != (0, 0):
            raise ValueError(f'Set halogen=True to specify a nonzero {element} range.')
        ranges[element] = (int(lower), int(upper))
    if not halogen:
        for element in _HALOGENS:
            ranges[element] = (0, 0)
    return ranges


class MsbuddyConfig:
    """
    msbuddy configuration class
    """

    def __init__(self,
                 ms_instr: str = None,
                 ppm: bool = True,
                 ms1_tol: float = 5,
                 ms2_tol: float = 10,
                 halogen: bool = True,
                 parallel: bool = False,
                 n_cpu: int = -1,
                 timeout_secs: float = 300,
                 batch_size: int = 1000,
                 element_ranges: Mapping = None,
                 isotope_bin_mztol: float = 0.02, max_isotope_cnt: int = 4,
                 rel_int_denoise_cutoff: float = 0.01,
                 top_n_per_50_da: int = 6,
                 data_dir=None,
                 data_files=None,
                 max_candidates=None,
                 use_spectral: bool = True):
        """
        :param ms_instr: orbitrap, tof, fticr, or None; qtof and timstof are aliases for tof
        :param ppm: whether ppm is used for m/z tolerance
        :param ms1_tol: MS1 m/z tolerance
        :param ms2_tol: MS2 m/z tolerance
        :param halogen: include F, Cl, Br and I by default; set False only when prior
            knowledge rules out halogens, setting their ranges to (0, 0)
        :param parallel: whether to use parallel processing
        :param n_cpu: number of CPU cores used for parallel processing; if -1, all available cores will be used
        :param timeout_secs: timeout in seconds
        :param batch_size: batch size for formula annotation; a larger batch size takes more memory
        :param element_ranges: mapping of element symbols to inclusive (minimum, maximum) counts;
            unspecified elements retain their defaults
        :param isotope_bin_mztol: m/z tolerance for isotope bin, used for MS1 isotope pattern
        :param max_isotope_cnt: maximum isotope count, used for MS1 isotope pattern
        :param rel_int_denoise_cutoff: relative intensity cutoff, used for MS2 denoise
        :param top_n_per_50_da: top n peaks to keep in each 50 Da, used for MS2 denoise
        :param data_dir: directory containing the msbuddy database and model files
        :param data_files: optional mapping of common_db, formula_db, ml_model, or ml_compatibility to custom file paths
        :param max_candidates: optional candidate budget; by default use the model's
            recommended budget, or 350 with legacy models
        :param use_spectral: use the compact CPU spectral ranker when supported by the loaded bundle
        """
        aliases = {'orbitrap': 'orbitrap', 'fticr': 'fticr', 'tof': 'tof',
                   'qtof': 'tof', 'timstof': 'tof'}
        if ms_instr is None or ms_instr == 'None':
            self.ms_instr = None
            self.ppm = ppm
            self.ms1_tol = ms1_tol
            self.ms2_tol = ms2_tol
        elif isinstance(ms_instr, str) and ms_instr.lower() in aliases:
            self.ms_instr = aliases[ms_instr.lower()]
            self.ppm = True
            if self.ms_instr == 'orbitrap':
                self.ms1_tol = 5
                self.ms2_tol = 10
            elif self.ms_instr == 'fticr':
                self.ms1_tol = 2
                self.ms2_tol = 5
            else:
                self.ms1_tol = 10
                self.ms2_tol = 20
        else:
            raise ValueError("Invalid MS instrument. Please choose from 'orbitrap', 'fticr', 'tof' and None.")

        if not isinstance(use_spectral, bool):
            raise ValueError('use_spectral must be True or False.')
        self.use_spectral = use_spectral

        self.db_mode = 0 if not halogen else 1
        self.parallel = parallel
        if n_cpu > cpu_count() or n_cpu <= 0:
            self.n_cpu = cpu_count()
            if self.parallel:
                logging.info(f"Processing core number is set to {self.n_cpu}.")
        else:
            self.n_cpu = int(n_cpu)

        if timeout_secs <= 0:
            logging.warning("Timeout is set to 300 seconds.")
            self.timeout_secs = 300
        else:
            self.timeout_secs = timeout_secs
        self._requested_timeout_secs = self.timeout_secs
        if self.parallel:
            self.timeout_secs += 30  # add 30 seconds for db initialization

        if batch_size <= 1:
            self.batch_size = 1000
            logging.warning(f"Batch size is set to {self.batch_size}.")
        else:
            self.batch_size = int(batch_size)

        self._element_ranges = _normalize_element_ranges(element_ranges, halogen)
        self._user_element_ranges = {element: self._element_ranges[element]
                                     for element in (element_ranges or {})}
        self.ele_lower = np.array([self._element_ranges[element][0] for element in SUPPORTED_ELEMENTS], dtype=np.int16)
        self.ele_upper = np.array([self._element_ranges[element][1] for element in SUPPORTED_ELEMENTS], dtype=np.int16)

        # check valid param set
        if isotope_bin_mztol <= 0:
            self.isotope_bin_mztol = 0.02
            logging.warning(f"Isotope bin m/z tolerance is set to {self.isotope_bin_mztol}.")
        else:
            self.isotope_bin_mztol = isotope_bin_mztol

        if max_isotope_cnt < 1:
            self.max_isotope_cnt = 4
            logging.warning(f"Maximum isotope count is set to {self.max_isotope_cnt}.")
        else:
            self.max_isotope_cnt = int(max_isotope_cnt)

        if rel_int_denoise_cutoff < 0 or rel_int_denoise_cutoff >= 1:
            self.rel_int_denoise_cutoff = 0.0
            logging.warning(f"Relative intensity denoise cutoff is set to {self.rel_int_denoise_cutoff}.")
        else:
            self.rel_int_denoise_cutoff = rel_int_denoise_cutoff

        if top_n_per_50_da < 1:
            self.top_n_per_50_da = 6
            logging.warning(f"Top n peaks per 50 Da is set to {self.top_n_per_50_da}.")
        else:
            self.top_n_per_50_da = int(top_n_per_50_da)

        self.data_dir = (pathlib.Path(data_dir).expanduser()
                         if data_dir is not None else None)
        self.data_files = (None if data_files is None
                           else dict(data_files))
        if max_candidates is not None:
            from operator import index
            try:
                if isinstance(max_candidates, (bool, np.bool_)):
                    raise TypeError
                max_candidates = index(max_candidates)
            except TypeError as exc:
                raise ValueError('max_candidates must be an integer between 1 and 10000.') from exc
            if not 1 <= max_candidates <= 10000:
                raise ValueError('max_candidates must be an integer between 1 and 10000.')
        self.max_candidates = max_candidates

    @property
    def element_ranges(self):
        """Read-only effective element limits, including defaults."""
        return MappingProxyType(self._element_ranges)


class Msbuddy:
    """
    msbuddy main class
    msbuddy data is List[MetaFeature]; MetaFeature is a class defined in base/MetaFeature.py
    """
    def __init__(self, config: Union[MsbuddyConfig, None] = None):

        tqdm.write("msbuddy: molecular formula annotation for MS-based small molecule analysis.")

        if config is None:
            self.config = MsbuddyConfig()  # default configuration
        else:
            self.config = config  # customized configuration

        self._dependencies = init_db(
            data_dir=self.config.data_dir,
            data_files=self.config.data_files)  # database initialization

        self.data = None  # List[MetabolicFeature]

    def update_config(self, **kwargs):
        """Update selected settings while preserving the remaining configuration."""
        current = self.config
        settings = {name: getattr(current, name) for name in (
            'ppm', 'ms1_tol', 'ms2_tol', 'parallel', 'n_cpu', 'batch_size',
            'isotope_bin_mztol', 'max_isotope_cnt', 'rel_int_denoise_cutoff',
            'top_n_per_50_da', 'data_dir', 'data_files', 'max_candidates')}
        settings.update(halogen=bool(current.db_mode),
                        timeout_secs=current._requested_timeout_secs,
                        element_ranges=current._user_element_ranges,
                        use_spectral=getattr(current, 'use_spectral', True))
        settings.update(kwargs)
        updated = MsbuddyConfig(**settings)
        if 'ms_instr' not in kwargs:
            # Preserve the metadata hint without reapplying its preset over
            # an explicit tolerance update.
            updated.ms_instr = getattr(current, 'ms_instr', None)
        dependencies = self._dependencies
        if (updated.data_dir != current.data_dir
                or updated.data_files != current.data_files):
            dependencies = init_db(data_dir=updated.data_dir, data_files=updated.data_files)
        self.config, self._dependencies = updated, dependencies

    def load_usi(self, usi_list: Union[str, List[str]],
                 adduct_list: Union[None, str, List[str]] = None):
        self.data = load_usi(usi_list, adduct_list)

    def load_mgf(self, file_path):
        self.data = load_mgf(file_path)

    def add_data(self, data: Union[MetaFeature, Iterable[MetaFeature]]) -> None:
        """Append one MetaFeature or an iterable of features to the loaded data."""
        features = [data] if isinstance(data, MetaFeature) else list(data)
        if any(not isinstance(feature, MetaFeature) for feature in features):
            raise TypeError('data must contain only MetaFeature objects.')
        if getattr(self, 'data', None) is None:
            self.data = []
        self.data.extend(features)

    def clear_data(self):
        """
        clear loaded data
        :return: None
        """
        self.data = None

    def _preprocess_and_generate_candidate_formula(self, batch_start_idx: int = 0, batch_end_idx: int = None):
        """
        preprocess data and generate candidate formula space
        :param batch_start_idx: start index of batch
        :param batch_end_idx: end index of batch
        :return: None. Update self.data
        """

        def _preprocess_and_gen_cand_nonparallel(meta_feature: MetaFeature, ps: MsbuddyConfig) -> MetaFeature:
            """
            a wrapper function for data preprocessing and candidate formula space generation
            :param meta_feature: MetaFeature object
            :param ps: Buddy parameter set
            :return: MetaFeature object
            """
            mf = _generate_candidate_formula(meta_feature, ps, self._dependencies)
            return mf

        batch_data = self.data[batch_start_idx:batch_end_idx]
        modified_mf_ls = []  # modified metabolic feature list, containing annotated results

        # data preprocessing and candidate space generation
        if self.config.parallel:
            # Ranking happens in the parent process. In spawn-based pools,
            # sending the models to every candidate worker needlessly copies
            # hundreds of megabytes per worker.
            worker_data = {key: value for key, value in self._dependencies.items()
                           if not key.startswith(('model_', 'platt_', 'calibration_'))
                           and key != 'legacy_dependencies'}
            with Pool(processes=int(self.config.n_cpu), initializer=_init_pool,
                      initargs=(worker_data,)) as pool:
                async_results = [pool.apply_async(_preprocess_and_gen_cand_parallel,
                                                  (mf, self.config)) for mf in batch_data]
                # Initialize tqdm progress bar
                pbar = tqdm(total=len(batch_data), colour="green", desc="Candidate space generation",
                            file=sys.stdout)
                for i, async_result in enumerate(async_results):
                    pbar.update(1)  # Update tqdm progress bar
                    try:
                        modified_mf = async_result.get(timeout=self.config.timeout_secs)
                        modified_mf_ls.append(modified_mf)
                    except PoolTimeoutError:
                        mf = batch_data[i]
                        logging.warning("Timed out processing spectrum %s, mz=%s, rt=%s; skipped.",
                                        mf.identifier, mf.mz, mf.rt)
                        mf.candidate_formula_list = []
                        modified_mf_ls.append(mf)
                    except Exception:
                        mf = batch_data[i]
                        logging.exception("Failed to process spectrum %s, mz=%s, rt=%s; skipped.",
                                          mf.identifier, mf.mz, mf.rt)
                        mf.candidate_formula_list = []
                        modified_mf_ls.append(mf)
            pbar.close()  # Close tqdm progress bar
            del async_results
        else:
            # Normal loop; per-spectrum timeouts are available in parallel mode.
            for mf in tqdm(batch_data, file=sys.stdout, colour="green", desc="Candidate space generation"):
                try:
                    modified_mf = _preprocess_and_gen_cand_nonparallel(mf, self.config)
                    modified_mf_ls.append(modified_mf)
                except Exception:
                    logging.exception("Failed to process spectrum %s, mz=%s, rt=%s; skipped.",
                                      mf.identifier, mf.mz, mf.rt)
                    mf.candidate_formula_list = []
                    modified_mf_ls.append(mf)

        # update data
        self.data[batch_start_idx:batch_end_idx] = modified_mf_ls
        del modified_mf_ls

    def _assign_subformula_annotation(self, batch_start_idx: int = 0, batch_end_idx: int = None):
        """
        assign subformula annotation for loaded data, no timeout implemented
        :param batch_start_idx: start index of batch
        :param batch_end_idx: end index of batch
        :return: None. Update self.data
        """
        batch_data = self.data[batch_start_idx:batch_end_idx]
        modified_mf_ls = []  # modified metabolic feature list

        if self.config.parallel:
            with Pool(processes=int(self.config.n_cpu)) as pool:
                async_results = [pool.apply_async(_gen_subformula,
                                                  (mf, self.config)) for mf in batch_data]

                pbar = tqdm(total=len(batch_data), colour="green", desc="Subformula assignment: ", file=sys.stdout)
                for i, async_result in enumerate(async_results):
                    pbar.update(1)  # Update tqdm progress bar
                    modified_mf = async_result.get()
                    modified_mf_ls.append(modified_mf)
            pbar.close()  # Close tqdm progress bar
            del async_results
        else:
            # normal loop
            for mf in tqdm(batch_data, desc="Subformula assignment: ", file=sys.stdout, colour="green"):
                modified_mf = _gen_subformula(mf, self.config)
                modified_mf_ls.append(modified_mf)

        # update data
        self.data[batch_start_idx:batch_end_idx] = modified_mf_ls
        del modified_mf_ls

    def annotate_formula(self):
        """
        annotate formula for loaded data
        pipeline: preprocessing -> candidate generation and selection ->
        subformula annotation -> learned ranking -> uncertainty estimation
        :return: None. Update self.data
        """
        if not self.data:
            raise ValueError("No data loaded.")

        self._dependencies = init_ml_models(
            self._dependencies,
            data_dir=self.config.data_dir,
            data_files=self.config.data_files)  # ml models initialization

        n_batch = self._annotate_formula_prepare()

        # loop over batches
        for n in range(n_batch):
            self._annotate_formula_main_batch(n, n_batch)

        tqdm.write("Job finished.")

    def annotate_formula_cmd(self, output_path: pathlib.Path, write_details: bool = False):
        """
        annotate formula for loaded data, command line version
        write out summary results to a csv file, clear computed data after annotation to save memory
        :param output_path: output path
        :param write_details: whether to write out detailed results
        :return: None
        """
        if not self.data:
            raise ValueError("No data loaded.")

        self._dependencies = init_ml_models(
            self._dependencies,
            data_dir=self.config.data_dir,
            data_files=self.config.data_files)  # ml models initialization

        n_batch = self._annotate_formula_prepare()

        output_path.mkdir(parents=True, exist_ok=True)

        result_summary_batches = []

        # loop over batches
        for n in range(n_batch):
            start_idx, end_idx = self._annotate_formula_main_batch(n, n_batch)
            tqdm.write("Writing batch results...")
            result_summary_df = write_batch_results_cmd(self.data, output_path, write_details,
                                                        start_idx, end_idx)
            result_summary_batches.append(result_summary_df)
            # clear computed data to save memory, convert to None of the same size
            self.data[start_idx:end_idx] = [None] * (end_idx - start_idx)

        tqdm.write("Writing summary results to tsv file...")
        result_summary_df_all = pd.concat(result_summary_batches, ignore_index=True, axis=0)
        # Pool only after every processing chunk has completed. A q-value must
        # not depend on the internal annotation batch size.
        from msbuddy.confidence import estimate_batch_fdr
        probabilities = [None if pd.isna(value) else 1. - float(value)
                         for value in result_summary_df_all['posterior_error_probability']]
        result_summary_df_all['batch_q_value'] = estimate_batch_fdr(probabilities).q_values
        result_summary_df_all.to_csv(output_path / 'msbuddy_result_summary.tsv', sep="\t", index=False)
        self.data = None

    def _annotate_formula_prepare(self) -> int:
        """
        prepare for formula annotation
        :return: batch number
        """
        if not self.data:
            raise ValueError("No data loaded.")

        cnt_pre = len(self.data)
        mz_upper = 5000 if self._dependencies.get('model_v2_loaded') else 1500
        self.data = [mf for mf in self.data if 1 < mf.mz < mz_upper]
        cnt_post = len(self.data)
        if cnt_pre != cnt_post:
            tqdm.write(f"{cnt_pre - cnt_post} spectra with precursor mz <= 1 or >= {mz_upper} are removed.")

        if not self.data:
            raise ValueError("No data loaded.")
        query_str = f"{len(self.data)} queries loaded." if len(self.data) > 1 else "1 query loaded."
        tqdm.write(query_str)

        if self.config.parallel:
            # parallel processing
            tqdm.write(f"Parallel processing with {self.config.n_cpu} processes.")

        # batches
        n_batch = int(np.ceil(len(self.data) / self.config.batch_size))
        batch_str = f"{n_batch} batches in total." if n_batch > 1 else "1 batch in total."
        tqdm.write(batch_str)

        return n_batch

    def _annotate_formula_main_batch(self, n: int, n_batch: int) -> Tuple[int, int]:
        """
        annotate formula for batch data N
        :param n: batch number
        :param n_batch: total batch number
        :return: start index and end index of batch
        """
        tqdm.write(f"Batch {n + 1}/{n_batch}:")
        # get batch data
        start_idx, end_idx = _get_batch(self.data, self.config.batch_size, n)

        if self._dependencies.get('model_v2_loaded') and self.config.use_spectral:
            from msbuddy._v2_engine import annotate_batch_v2
            batch = self.data[start_idx:end_idx]

            def _has_ms2(mf):
                eff = mf._effective_ms2_raw(self.config.ppm, self.config.ms2_tol) if hasattr(mf, '_effective_ms2_raw') else mf.ms2_raw
                if not eff:
                    return False
                mzs = np.asarray(eff.mz_array, dtype=np.float64)
                ints = np.asarray(eff.int_array, dtype=np.float64)
                abs_q = max(1, abs(int(mf.adduct.charge)))
                prec_mz = float(mf.mz)
                keep = (
                    np.isfinite(mzs) & np.isfinite(ints)
                    & (mzs > 0.0) & (ints > 0.0)
                    & (mzs < prec_mz * float(abs_q) - 0.5)
                )
                if abs_q > 1:
                    keep &= ~((mzs >= prec_mz - 0.5) & (mzs <= prec_mz + 4.5))
                return bool(np.any(keep))

            v2_items = [mf for mf in batch if _has_ms2(mf)]
            other_idx = [i for i, mf in enumerate(batch) if not _has_ms2(mf)]
            if v2_items:
                annotate_batch_v2(v2_items, self.config, self._dependencies)
            if other_idx:
                if ('model_ms1_ms2' not in self._dependencies
                        and 'model_ms1_v2' not in self._dependencies
                        and 'model_compatibility_files' in self._dependencies):
                    from msbuddy.load import init_compatibility_models
                    init_compatibility_models(self._dependencies)
                ms1_v2_idx = ([i for i in other_idx if not _has_ms2(batch[i])]
                              if 'model_ms1_v2' in self._dependencies else [])
                ms1_v2_set = set(ms1_v2_idx)
                legacy_idx = [i for i in other_idx if i not in ms1_v2_set]
                if ms1_v2_idx:
                    from msbuddy._ms1_v2_engine import annotate_batch_ms1_v2
                    annotate_batch_ms1_v2([batch[i] for i in ms1_v2_idx], self.config, self._dependencies)
                if legacy_idx:
                    # Handle legacy compatibility bundles
                    orig_data = self.data
                    try:
                        self.data = [batch[i] for i in legacy_idx]
                        self._preprocess_and_generate_candidate_formula(0, len(self.data))
                        self._assign_subformula_annotation(0, len(self.data))
                        if 'model_ms1_ms2' in self._dependencies or 'model_compatibility_files' in self._dependencies:
                            predict_formula_probability(self.data, 0, len(self.data), self.config, self._dependencies)
                            calc_fdr(self.data, 0, len(self.data))
                        for pos_i, orig_i in enumerate(legacy_idx):
                            updated_mf = self.data[pos_i]
                            orig_data[start_idx + orig_i] = updated_mf
                            batch[orig_i] = updated_mf
                    finally:
                        self.data = orig_data
            return start_idx, end_idx

        if (self._dependencies.get('model_v2_loaded')
                and 'model_ms1_ms2' not in self._dependencies
                and 'model_compatibility_files' in self._dependencies):
            from msbuddy.load import init_compatibility_models
            init_compatibility_models(self._dependencies)

        # data preprocessing and candidate space generation
        self._preprocess_and_generate_candidate_formula(start_idx, end_idx)

        # assign subformula annotation
        self._assign_subformula_annotation(start_idx, end_idx)

        tqdm.write("Candidate formula ranking...")
        predict_formula_probability(self.data, start_idx, end_idx, self.config, self._dependencies)

        # FDR calculation
        calc_fdr(self.data, start_idx, end_idx)

        return start_idx, end_idx

    def get_summary(self) -> List[dict]:
        """
        summarize results
        :return: a list of dictionary containing result summary
        """
        if not self.data:
            raise ValueError("No data loaded.")

        result_summary_list = []
        for mf in self.data:
            result_summary_list.append(mf.summarize_result())

        for result, q_value in zip(result_summary_list, self.estimate_batch_fdr().q_values):
            result['batch_q_value'] = q_value

        return result_summary_list

    def estimate_batch_fdr(self, fdr_threshold: float = 0.05):
        """Estimate top-1 batch error after annotating the full loaded collection.

        This does not change candidate rankings or per-query confidence. The
        estimates require calibrated probabilities and are not an automatic
        frequentist guarantee under distribution shift.
        """
        from msbuddy.confidence import estimate_batch_fdr
        if not self.data or any(feature is None for feature in self.data):
            raise ValueError('Annotated data must be available; call annotate_formula first.')
        probabilities = []
        for feature in self.data:
            candidates = feature.candidate_formula_list or []
            if not candidates:
                probabilities.append(None)
                continue
            probability = candidates[0].normed_estimated_prob
            if probability is None:
                raise ValueError('Candidates have no calibrated probabilities; call annotate_formula first.')
            probabilities.append(probability)
        return estimate_batch_fdr(probabilities, fdr_threshold)

    def mass_to_formula(self, mass: float, mass_tol: float = 10., ppm: bool = True,
                        halogen: bool = True, dbe_cutoff: float = 0.0,
                        integer_dbe: bool = True) -> List[FormulaResult]:
        """
        convert mass to formula, return list of formula strings
        :param mass: target mass, should be <1500 Da
        :param mass_tol: mass tolerance
        :param ppm: whether mass_tol is in ppm
        :param halogen: include F, Cl, Br and I by default; set False only when prior
            knowledge rules out halogens
        :param dbe_cutoff: double bond equivalent cutoff
        :param integer_dbe: whether to return only integer DBE
        :return: list of FormulaResult objects
        """
        formulas = query_neutral_mass(mass, mass_tol, ppm, halogen, self._dependencies)

        if integer_dbe:
            out = [FormulaResult(form_arr_to_str(f.array), f.mass, mass) for f in formulas
                   if f.dbe >= dbe_cutoff and f.dbe % 1 == 0 and senior_rules(f.array)]
        else:
            out = [FormulaResult(form_arr_to_str(f.array), f.mass, mass) for f in formulas
                   if f.dbe >= dbe_cutoff and senior_rules(f.array)]

        # sort by absolute mass error, ascending
        out.sort(key=lambda x: abs(x.mass_error))

        return out

    def mz_to_formula(self, mz: float, adduct: str = '[M+H]+',
                      mz_tol: float = 10., ppm: bool = True, halogen: bool = True,
                      dbe_cutoff: float = 0.0, integer_dbe: bool = True) -> List[FormulaResult]:
        """
        convert mz to formula, return list of formula strings
        :param mz: target mz, should be <1500 Da
        :param adduct: adduct string
        :param mz_tol: mz tolerance
        :param ppm: whether mz_tol is in ppm
        :param halogen: include F, Cl, Br and I by default; set False only when prior
            knowledge rules out halogens
        :param dbe_cutoff: double bond equivalent cutoff
        :param integer_dbe: whether to return only integer DBE
        :return: list of FormulaResult objects
        """
        valid_adduct, pos_mode = check_adduct(adduct)
        if not valid_adduct:
            raise ValueError("Invalid adduct string.")

        # query
        ion = Adduct(adduct, pos_mode, report_invalid=True)

        if halogen:
            formulas, _ = query_precursor_mass(mz, ion, mz_tol, ppm, 1, self._dependencies)
        else:
            formulas, _ = query_precursor_mass(mz, ion, mz_tol, ppm, 0, self._dependencies)

        if integer_dbe:
            out = [FormulaResult(form_arr_to_str(f.array),
                                 (f.mass * ion.m + ion.net_formula.mass - ion.charge * 0.00054858) / abs(ion.charge),
                                 mz) for f in formulas if f.dbe >= dbe_cutoff and f.dbe % 1 == 0 and senior_rules(f.array)]
        else:
            out = [FormulaResult(form_arr_to_str(f.array),
                                 (f.mass * ion.m + ion.net_formula.mass - ion.charge * 0.00054858) / abs(ion.charge),
                                 mz) for f in formulas if f.dbe >= dbe_cutoff and senior_rules(f.array)]

        # sort by absolute mass error, ascending
        out.sort(key=lambda x: abs(x.mass_error))
        return out


def _get_batch(data: List[MetaFeature], batch_size: int, n: int):
    """
    get batch data
    :param data: data list
    :param batch_size: batch size
    :param n: batch number
    :return: batch data
    """
    start_idx = n * batch_size
    end_idx = min((n + 1) * batch_size, len(data))
    return start_idx, end_idx


def _init_pool(the_dict):
    """
    initialize pool for parallel processing
    :param the_dict: global dictionary containing shared data
    :return: None
    """
    global shared_data_dict
    shared_data_dict = the_dict


def _preprocess_and_gen_cand_parallel(meta_feature: MetaFeature, ps: MsbuddyConfig) -> MetaFeature:
    """
    a wrapper function for data preprocessing and candidate formula space generation
    :param meta_feature: MetaFeature object
    :param ps: MsbuddyConfig object
    :return: MetaFeature object
    """
    mf = _generate_candidate_formula(meta_feature, ps, shared_data_dict)
    return mf


def _gen_subformula(mf: MetaFeature, ps: MsbuddyConfig) -> MetaFeature:
    """
    a wrapper function for subformula generation
    :param mf: MetaFeature object
    :param ps: MsbuddyConfig object
    :return: MetaFeature object
    """
    if not mf.ms2_processed:
        return mf

    if not mf.candidate_formula_list:
        return mf

    return assign_subformula_cand_form(mf, ps.ppm, ps.ms2_tol)


def _generate_candidate_formula(mf: MetaFeature, ps: MsbuddyConfig, global_dict) -> MetaFeature:
    """
    preprocess data and generate candidate formula space
    :param mf: MetaFeature object
    :param ps: MsbuddyConfig object
    :param global_dict: global dictionary containing shared data
    :return: MetaFeature object
    """
    # data preprocessing
    mf.data_preprocess(ps.ppm, ps.ms1_tol, ps.ms2_tol, ps.isotope_bin_mztol, ps.max_isotope_cnt,
                       ps.rel_int_denoise_cutoff, ps.top_n_per_50_da)
    # generate candidate formula space
    selection = {'candidate_limit': ps.max_candidates} if getattr(ps, 'max_candidates', None) is not None else {}
    gen_candidate_formula(mf, ps.ppm, ps.ms1_tol, ps.ms2_tol, ps.db_mode, ps.ele_lower, ps.ele_upper,
                          ps.max_isotope_cnt, global_dict, **selection)
    return mf


if __name__ == '__main__':
    import time

    start = time.time()

    msb_config = MsbuddyConfig(ms_instr='orbitrap',  # supported: "tof", "orbitrap" and "fticr"
                               halogen=True, parallel=True, n_cpu=10)

    msb_engine = Msbuddy(msb_config)

    msb_engine.load_mgf(pathlib.Path(__file__).resolve().parents[1] / 'demo' / 'input_file.mgf')

    # annotate molecular formula
    msb_engine.annotate_formula()

    end = time.time()
    print(end - start)

    # retrieve the annotation result summary
    result = msb_engine.get_summary()

    print(result)
    form_top1 = [r['formula_rank_1'] for r in result]
    form_est_fdr = [r['estimated_fdr'] for r in result]
    print(form_top1)
    print(form_est_fdr)
