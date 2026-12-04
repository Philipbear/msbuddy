"""Regression tests for msbuddy 2.1.1 bug fixes (output-invariant on paper benchmarks)."""

import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import msbuddy.main_cmd as main_cmd
from msbuddy import Formula, MetaFeature, Msbuddy, MsbuddyConfig, Spectrum
from msbuddy._fast_db import MASS_E, build_query_meta_60, general_chemistry_summary_numba
from msbuddy._spectral import encode as spectral_encode
from msbuddy._v2_engine import (
    _get_v2_runtime,
    _select_shortlist_indices,
    build_formula_features_v3,
    featurize_peaks_v2,
    featurize_peaks_v21,
)
from msbuddy.base import Adduct, CandidateFormula
from msbuddy.export import write_batch_results_cmd
from msbuddy.load import load_mgf


def _theo_mz(formula_str: str, adduct_str: str) -> float:
    f = Formula.from_string(formula_str, 0)
    ion = Adduct(adduct_str, adduct_str.endswith('+'), report_invalid=True)
    return float((f.mass * ion.m + ion.net_formula.mass - ion.charge * MASS_E) / abs(ion.charge))


class TestV211Regressions(unittest.TestCase):
    # ------------------------------------------------------------------
    # Bug 2: Multi-spectrum ms2_raw / _ms2_pooled index sync + _spectral
    # ------------------------------------------------------------------
    def test_multiscan_mgf_and_api_sync_ms2_raw_with_explanation_indices(self):
        pmz = _theo_mz('C8H10N4O2', '[M+H]+')
        f1 = float(Formula.from_string('C6H8N3O', 1).mass)
        f2 = float(Formula.from_string('C5H8N3', 1).mass)
        f3 = float(Formula.from_string('C4H6N3', 1).mass)

        mgf_text = f"""\
BEGIN IONS
TITLE=sync_mgf
PEPMASS={pmz:.6f}
CHARGE=1+
MSLEVEL=2
77.7777 10.0
END IONS
BEGIN IONS
TITLE=sync_mgf
PEPMASS={pmz:.6f}
CHARGE=1+
MSLEVEL=2
{f1:.6f} 100.0
{f2:.6f} 70.0
END IONS
BEGIN IONS
TITLE=sync_mgf
PEPMASS={pmz:.6f}
CHARGE=1+
MSLEVEL=2
{f3:.6f} 80.0
END IONS
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'sync.mgf'
            p.write_text(mgf_text, encoding='utf-8')
            loaded = load_mgf(str(p))

        mf_mgf = loaded[0]
        # Before annotation, load_mgf keeps scan 1 in ms2_raw for backward compatibility
        self.assertEqual(len(mf_mgf.ms2_raw), 1)
        self.assertEqual(len(mf_mgf.ms2_spectra), 3)

        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy.add_data([mf_mgf])
        buddy.annotate_formula()

        # After annotation, ms2_raw and _ms2_pooled are synced with all explanation/processed indices
        self.assertIsNotNone(mf_mgf._ms2_pooled)
        self.assertIs(mf_mgf.ms2_raw, mf_mgf._ms2_pooled)
        self.assertEqual(len(mf_mgf.ms2_raw), 4)
        top1 = mf_mgf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), 'C8H10N4O2')
        self.assertIsNotNone(top1.ms2_raw_explanation)
        for idx, frag in zip(top1.ms2_raw_explanation.idx_array, top1.ms2_raw_explanation.explanation_list):
            obs_mz = float(mf_mgf.ms2_raw.mz_array[int(idx)])
            self.assertLess(abs(obs_mz - float(frag.mass)), 0.01)
        for idx in mf_mgf.ms2_processed.idx_array:
            self.assertGreaterEqual(int(idx), 0)
            self.assertLess(int(idx), len(mf_mgf.ms2_raw))

        # API multi-spectrum with wider Dalton tolerance merges peaks that stayed separate at 10 ppm
        s_a = Spectrum([f1, f2], [100.0, 50.0])
        s_b = Spectrum([f1 + 0.015, f3], [60.0, 80.0])  # +15 mDa (~109 ppm): unmerged at 10 ppm, merged at 0.02/0.05 Da
        mf_da = MetaFeature('sync_da', pmz, 1, adduct='[M+H]+', ms2=[s_a, s_b])
        self.assertEqual(len(mf_da.ms2_raw), 4)  # default 10 ppm pool in __init__

        buddy_da = Msbuddy(MsbuddyConfig(ppm=False, ms1_tol=0.01, ms2_tol=0.05, parallel=False))
        buddy_da.add_data([mf_da])
        buddy_da.annotate_formula()
        self.assertIs(mf_da.ms2_raw, mf_da._ms2_pooled)
        self.assertEqual(len(mf_da.ms2_raw), 3)  # f1 and f1+0.015 merged under 0.05 Da!
        top1_da = mf_da.candidate_formula_list[0]
        self.assertIsNotNone(top1_da.ms2_raw_explanation)
        for idx in top1_da.ms2_raw_explanation.idx_array:
            self.assertLess(int(idx), len(mf_da.ms2_raw))

        # Raw ms2_spectra stay untouched so re-preprocessing at a tighter tolerance unmerges cleanly
        mf_da.data_preprocess(True, 5.0, 5.0, 0.02, 4, 0.01, 6)
        self.assertEqual(len(mf_da.ms2_raw), 4)

        # Legacy _spectral.encode reads _ms2_pooled when present
        mf_spec = MetaFeature('spec_pool', pmz, 1, adduct='[M+H]+', ms2=Spectrum([77.7], [10.0]))
        mf_spec._ms2_pooled = Spectrum([f1, f2], [100.0, 70.0])
        spec_arr, meta_arr = spectral_encode(mf_spec, default_instrument='orbitrap')
        self.assertAlmostEqual(float(meta_arr[-1]), 2.0 / 512.0, places=6)
        self.assertGreater(float(spec_arr[0].sum()), 1.0)

    # ------------------------------------------------------------------
    # Bug 3: ppm=False Dalton mode in Stage-1 twins, prec_iso, query_meta
    # ------------------------------------------------------------------
    def test_dalton_mode_respected_in_stage1_featurizers_and_query_meta(self):
        prec_mz = 300.0
        # 20 mDa offset on fragment 37Cl twin (~164 ppm) & 25 mDa offset on precursor 37Cl twin (~83 ppm)
        mzs = np.array([120.0, 120.0 + 1.9970499 + 0.020, prec_mz, prec_mz + 1.9970499 + 0.025], dtype=np.float64)
        ints = np.array([100.0, 32.0, 90.0, 30.0], dtype=np.float64)

        pf_wide, _, _, _, _, _, _, prec_wide, obs_wide, _ = featurize_peaks_v21(
            mzs, ints, prec_mz, ms2_tol_ppm=20.0, abs_charge=1, ppm=False, ms2_tol=0.05,
        )
        pf_tight, _, _, _, _, _, _, prec_tight, obs_tight, _ = featurize_peaks_v21(
            mzs, ints, prec_mz, ms2_tol_ppm=20.0, abs_charge=1, ppm=False, ms2_tol=0.005,
        )
        # Channel 38 is 37Cl fragment twin; prec_iso[3] is 37Cl precursor twin
        self.assertGreater(float(pf_wide[0, 38]), 0.1)
        self.assertEqual(float(pf_tight[0, 38]), 0.0)
        self.assertGreater(float(prec_wide[3]), 0.1)
        self.assertEqual(float(prec_tight[3]), 0.0)
        self.assertGreater(float(obs_wide[0, 3]), 0.5)
        self.assertEqual(float(obs_tight[0, 3]), 0.0)

        # featurize_peaks_v2 (legacy fv=4/5) also honors ppm=False
        pf2_wide, _, _, _, _, _ = featurize_peaks_v2(
            mzs, ints, prec_mz, ms2_tol_ppm=20.0, abs_charge=1, ppm=False, ms2_tol=0.05,
        )
        pf2_tight, _, _, _, _, _ = featurize_peaks_v2(
            mzs, ints, prec_mz, ms2_tol_ppm=20.0, abs_charge=1, ppm=False, ms2_tol=0.005,
        )
        self.assertGreater(float(pf2_wide[0, 38]), 0.1)
        self.assertEqual(float(pf2_tight[0, 38]), 0.0)

        # general_chemistry_summary_numba & build_query_meta_60 honor ppm=False
        # Neutral loss H2O (18.010565) with +0.025 Da error + 37Cl pair diff with +0.025 Da error
        mzs_q = np.array([120.0, 120.0 + 1.997050 + 0.025, prec_mz - 18.010565 + 0.025], dtype=np.float64)
        ints_q = np.array([100.0, 32.0, 80.0], dtype=np.float64)
        s_wide = general_chemistry_summary_numba(mzs_q, ints_q, prec_mz, 1, 20.0, False, 0.05)
        s_tight = general_chemistry_summary_numba(mzs_q, ints_q, prec_mz, 1, 20.0, False, 0.005)
        self.assertGreater(float(s_wide[10]), 0.0)   # H2O loss hit
        self.assertEqual(float(s_tight[10]), 0.0)
        self.assertGreater(float(s_wide[25]), 0.0)   # 37Cl pair twin hit
        self.assertEqual(float(s_tight[25]), 0.0)

        ion = Adduct('[M+H]+', True, report_invalid=True)
        qm_wide = build_query_meta_60(
            mzs_q, ints_q, prec_mz, ion.net_formula.array.astype(np.float32),
            1, 1, float(ion.net_formula.mass), zero_mdef=True, ppm=False, ms2_tol=0.05,
        )
        qm_tight = build_query_meta_60(
            mzs_q, ints_q, prec_mz, ion.net_formula.array.astype(np.float32),
            1, 1, float(ion.net_formula.mass), zero_mdef=True, ppm=False, ms2_tol=0.005,
        )
        self.assertGreater(float(qm_wide[28 + 10]), 0.0)
        self.assertEqual(float(qm_tight[28 + 10]), 0.0)

    # ------------------------------------------------------------------
    # Bug 4: Fragmentless / precursor-only MS/MS routes to MS1/mass engine
    # ------------------------------------------------------------------
    def test_fragmentless_ms2_routes_to_ms1_engine_not_ms2_engine(self):
        pmz = _theo_mz('C8H10N4O2', '[M+H]+')
        ms1 = Spectrum([pmz, pmz + 1.003355], [100.0, 9.0])
        f1 = float(Formula.from_string('C6H8N3O', 1).mass)

        pmz_z2 = _theo_mz('C20H24N2O2', '[M+2H]2+')
        ms1_z2 = Spectrum([pmz_z2, pmz_z2 + 0.501677], [100.0, 22.0])

        mf_prec_only = MetaFeature('prec_only', pmz, 1, adduct='[M+H]+',
                                   ms1=ms1, ms2=Spectrum([pmz, pmz + 1.003355], [100.0, 9.0]))
        mf_nonpos = MetaFeature('nonpos', pmz, 1, adduct='[M+H]+',
                                ms1=ms1, ms2=Spectrum([f1, 100.0], [0.0, float('nan')]))
        mf_z2_prec = MetaFeature('z2_prec_only', pmz_z2, 2,
                                 ms1=ms1_z2, ms2=Spectrum([pmz_z2, pmz_z2 + 1.0, pmz_z2 * 2.0], [100.0, 20.0, 10.0]))
        mf_real = MetaFeature('real_ms2', pmz, 1, adduct='[M+H]+',
                              ms1=ms1, ms2=Spectrum([f1], [100.0]))
        mf_no_ms2 = MetaFeature('no_ms2', pmz, 1, adduct='[M+H]+', ms1=ms1, ms2=None)

        routed_v2 = []
        routed_ms1 = []
        import msbuddy._ms1_v2_engine as ms1_eng
        import msbuddy._v2_engine as v2_eng

        orig_v2 = v2_eng.annotate_batch_v2
        orig_ms1 = ms1_eng.annotate_batch_ms1_v2

        def spy_v2(items, *args, **kwargs):
            routed_v2.extend(mf.identifier for mf in items)
            return orig_v2(items, *args, **kwargs)

        def spy_ms1(items, *args, **kwargs):
            routed_ms1.extend(mf.identifier for mf in items)
            return orig_ms1(items, *args, **kwargs)

        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy.add_data([mf_prec_only, mf_nonpos, mf_z2_prec, mf_real, mf_no_ms2])
        with patch.object(v2_eng, 'annotate_batch_v2', side_effect=spy_v2), \
             patch.object(ms1_eng, 'annotate_batch_ms1_v2', side_effect=spy_ms1):
            buddy.annotate_formula()

        self.assertEqual(routed_v2, ['real_ms2'])
        self.assertEqual(set(routed_ms1), {'prec_only', 'nonpos', 'z2_prec_only', 'no_ms2'})

        # Precursor-only MS/MS produces exact same top-1 formula & probability as ms2=None
        self.assertEqual(str(mf_prec_only.candidate_formula_list[0].formula),
                         str(mf_no_ms2.candidate_formula_list[0].formula))
        self.assertAlmostEqual(mf_prec_only.candidate_formula_list[0].estimated_prob,
                               mf_no_ms2.candidate_formula_list[0].estimated_prob, places=10)
        self.assertFalse(mf_prec_only.ms2_processed)
        self.assertIsNone(mf_prec_only.candidate_formula_list[0].ms2_raw_explanation)

    # ------------------------------------------------------------------
    # Bug 5: FormulaEncoderV3 DBE includes neutral Na and K
    # ------------------------------------------------------------------
    def test_formula_encoder_dbe_includes_neutral_na_and_k(self):
        # SUPPORTED_ELEMENTS = ["C", "H", "Br", "Cl", "F", "I", "K", "N", "Na", "O", "P", "S"]
        arr = np.vstack([
            Formula.from_string('C2H4O2', 0).array,    # DBE = 1.0
            Formula.from_string('C2H3NaO2', 0).array,  # DBE = 1.0 (monovalent Na)
            Formula.from_string('C2H3KO2', 0).array,   # DBE = 1.0 (monovalent K)
            Formula.from_string('C8H10N4O2', 0).array, # DBE = 6.0 (Na=K=0)
        ]).astype(np.int16)
        am5 = np.zeros((4, 5), dtype=np.float32)
        feats = build_formula_features_v3(arr, am5)
        # Column 22 is dbe / 20.0 (12 log_c + 10 hetero_ratios)
        np.testing.assert_allclose(feats[:, 22] * 20.0, [1.0, 1.0, 1.0, 6.0], atol=1e-6)

    # ------------------------------------------------------------------
    # Bug 6: Shortlist bundle defaults & max_candidates <= 2 edge case
    # ------------------------------------------------------------------
    def test_select_shortlist_indices_and_small_max_candidates(self):
        primary = np.array([1.0, 9.0, 2.0, 8.0, 3.0, 7.0], dtype=np.float64)
        combined = np.array([6.0, 1.0, 5.0, 2.0, 4.0, 3.0], dtype=np.float64)

        # prot_n == 0 (happens when max_candidates in (1, 2))
        sel1 = _select_shortlist_indices(primary, combined, limit=1, n_protect=0)
        self.assertEqual(list(sel1), [0])
        sel2 = _select_shortlist_indices(primary, combined, limit=2, n_protect=0)
        self.assertEqual(set(sel2.tolist()), {0, 2})

        # need == 0 (all protected) and n_protect > limit
        sel_all_prot = _select_shortlist_indices(primary, combined, limit=2, n_protect=2)
        self.assertEqual(set(sel_all_prot.tolist()), {1, 3})
        sel_over_prot = _select_shortlist_indices(primary, combined, limit=2, n_protect=10)
        self.assertEqual(set(sel_over_prot.tolist()), {1, 3})

        # End-to-end max_candidates=1 and max_candidates=2 on a rich candidate pool
        pmz = _theo_mz('C16H22N2O4', '[M+H]+')
        frag = float(Formula.from_string('C10H12NO2', 1).mass)
        for cap in (1, 2):
            with self.subTest(max_candidates=cap):
                mf = MetaFeature(f'cap_{cap}', pmz, 1, adduct='[M+H]+',
                                 ms2=Spectrum([frag], [100.0]))
                buddy = Msbuddy(MsbuddyConfig(ms_instr='tof', max_candidates=cap, parallel=False))
                buddy.add_data([mf])
                buddy.annotate_formula()
                self.assertEqual(len(mf.candidate_formula_list), cap)
                self.assertTrue(all(math.isfinite(c.estimated_prob) for c in mf.candidate_formula_list))

        # Custom bundle shortlist k_max / n_protect are read into runtime cache
        from msbuddy.load import init_db, init_ml_models
        gd = init_ml_models(init_db())
        custom_spec = dict(gd['model_v2'])
        custom_spec['shortlist'] = {'k_max': 12, 'n_protect': 4, 'll_w': 0.35, 'cl_w': 0.25}
        gd_custom = dict(gd, model_v2=custom_spec, model_v2_cache={})
        rt = _get_v2_runtime(gd_custom)
        self.assertEqual(rt['shortlist_k_max'], 12)
        self.assertEqual(rt['shortlist_n_protect'], 4)

    # ------------------------------------------------------------------
    # Bug 7: CLI halogen conflict + Na/K flags, mz removal log, MASS_E
    # ------------------------------------------------------------------
    def test_cli_no_halogen_conflict_and_na_k_flags(self):
        def run_cli(arguments):
            with tempfile.TemporaryDirectory() as directory, \
                 patch.object(sys, 'argv', ['msbuddy', *arguments, '--output', directory]), \
                 patch('msbuddy.main_cmd.MsbuddyConfig') as config, \
                 patch('msbuddy.main_cmd.Msbuddy', return_value=MagicMock()):
                main_cmd.main()
                return config.call_args.kwargs

        # Conflict: --no-halogen with nonzero halogen bound must exit with code 2
        for bad_args in (
            ['--mgf', 'in.mgf', '--no-halogen', '--f-max', '5'],
            ['--mgf', 'in.mgf', '--no-halogen', '--cl-min', '1'],
            ['--mgf', 'in.mgf', '--no-halogen', '--br-max', '2'],
            ['--mgf', 'in.mgf', '--no-halogen', '--i-max', '1'],
        ):
            with self.subTest(bad_args=bad_args), patch.object(sys, 'stderr'), self.assertRaises(SystemExit) as cm:
                run_cli(bad_args)
            self.assertEqual(cm.exception.code, 2)

        # Explicit zero bound with --no-halogen is permitted
        zero_ok = run_cli(['--mgf', 'in.mgf', '--no-halogen', '--f-max', '0'])
        self.assertFalse(zero_ok['halogen'])
        self.assertEqual(zero_ok['element_ranges']['F'], (0, 0))

        # Neutral Na and K flags (modern and legacy spellings)
        cur = run_cli(['--mgf', 'in.mgf', '--na-min', '0', '--na-max', '2', '--k-min', '0', '--k-max', '1'])
        leg = run_cli(['-mgf', 'in.mgf', '-na_min', '0', '-na_max', '2', '-k_min', '0', '-k_max', '1'])
        self.assertEqual(cur['element_ranges']['Na'], (0, 2))
        self.assertEqual(cur['element_ranges']['K'], (0, 1))
        self.assertEqual(cur, leg)

    def test_precursor_mz_removal_message_and_export_mass_e_precision(self):
        # Precursor mz <= 1 or >= 5000 log message accuracy
        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy._dependencies['model_v2_loaded'] = True
        buddy.data = [
            MetaFeature('too_low', 0.5, 1),
            MetaFeature('too_high', 5000.0, 1),
            MetaFeature('valid', 195.0877, 1),
        ]
        buf = io.StringIO()
        with patch('msbuddy.main.tqdm.write', side_effect=lambda s: buf.write(s + '\n')):
            buddy._annotate_formula_prepare()
        out = buf.getvalue()
        self.assertIn('2 spectra with precursor mz <= 1 or >= 5000 are removed.', out)
        self.assertEqual([mf.identifier for mf in buddy.data], ['valid'])

        # export.py uses exact MASS_E (0.00054858), not rounded 0.0005486
        f = Formula.from_string('C6H12O6', 0)
        ion = Adduct('[M+2H]2+', True, report_invalid=True)
        exact_mz = (f.mass * ion.m + ion.net_formula.mass - ion.charge * MASS_E) / abs(ion.charge)
        mf = MetaFeature('exact_e', exact_mz, 2, adduct='[M+2H]2+')
        cf = CandidateFormula(formula=f, charged_formula=Formula.from_string('C6H14O6', 2))
        cf.adduct = ion
        cf.estimated_prob = 0.99
        cf.normed_estimated_prob = 0.99
        cf.estimated_fdr = 0.01
        mf.candidate_formula_list = [cf]
        with tempfile.TemporaryDirectory() as td:
            write_batch_results_cmd([mf], Path(td), True, 0, 1)
            folder = next(Path(td).iterdir())
            df = pd.read_csv(folder / 'formula_results.tsv', sep='\t')
        self.assertEqual(float(df.iloc[0]['mz_error_ppm']), 0.0)


if __name__ == '__main__':
    unittest.main()
