"""Unit and integration regression tests for M2.1 defaults, element bounds, exact lookup, and rules."""

import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from msbuddy import Formula, MetaFeature, Msbuddy, MsbuddyConfig, Spectrum
from msbuddy._fast_db import (
    ELEM_MASSES_F64,
    _formula_valid_precursor,
    compute_ms2_evidence_fast,
    compute_ms2_evidence_fast_v3,
    formula_exists_exact,
    generate_candidates_fast_numba,
    get_fast_store,
    mass_exists_fast,
    pack_common_key,
)
from msbuddy._subformula import closest_subformulas, closest_subformulas_f64
from msbuddy.base import CandidateFormula, MS2Explanation, calc_formula_mass
from msbuddy.cand import (
    _gen_candidate_formula_from_ms2,
    _gen_candidate_formula_from_mz,
    _valid_subform_check,
    assign_subformula,
    assign_subformula_cand_form,
)
from msbuddy.load import init_db
from msbuddy.ml import _gen_ms2_feature
from msbuddy.query import (
    check_common_frag,
    check_formula_existence,
    common_frag_from_array,
    convert_neutral,
)
from msbuddy.utils import SUPPORTED_ELEMENTS, read_formula

DATA_DIR = Path(__file__).resolve().parent.parent / 'msbuddy' / 'data'
FORMULA_DB_V1 = DATA_DIR / 'formula_db_v1.0.msbdb'
COMMON_DB_V1 = DATA_DIR / 'common_db_v1.0.msbdb'
ML_V200 = DATA_DIR / 'ml_v2.0.0.joblib'


class TestM21DefaultsAndBounds(unittest.TestCase):
    def test_prior_free_and_adduct_defaults(self):
        self.assertNotIn('prior_mode', inspect.signature(MsbuddyConfig.__init__).parameters)
        self.assertNotIn('prior_mode', inspect.signature(Msbuddy.__init__).parameters)
        with self.assertRaises(TypeError):
            MsbuddyConfig(prior_mode='biology')

        cfg = MsbuddyConfig()
        self.assertEqual(cfg.db_mode, 1)
        self.assertTrue(cfg.ppm)
        self.assertEqual(cfg.ms1_tol, 5)
        self.assertEqual(cfg.ms2_tol, 10)

        mf_pos = MetaFeature('pos', 300.1, 1)
        self.assertFalse(mf_pos.adduct_auto)
        self.assertEqual(mf_pos.adduct.string, '[M+H]+')

        mf_neg = MetaFeature('neg', 300.1, -1)
        self.assertFalse(mf_neg.adduct_auto)
        self.assertEqual(mf_neg.adduct.string, '[M-H]-')

        mf_pos2 = MetaFeature('pos2', 300.1, 2)
        self.assertEqual(mf_pos2.adduct.string, '[M+2H]2+')

        mf_neg2 = MetaFeature('neg2', 300.1, -2)
        self.assertEqual(mf_neg2.adduct.string, '[M-2H]2-')

        mf_explicit = MetaFeature('na', 300.1, 1, adduct='[M+Na]+')
        self.assertFalse(mf_explicit.adduct_auto)
        self.assertEqual(mf_explicit.adduct.string, '[M+Na]+')

        mf_auto = MetaFeature('auto', 300.1, 1, adduct='auto')
        self.assertTrue(mf_auto.adduct_auto)

    def test_default_element_ranges_across_api_cli_and_nextflow(self):
        expected = {
            'C': (0, 150), 'H': (0, 300), 'Br': (0, 10), 'Cl': (0, 15),
            'F': (0, 80), 'I': (0, 10), 'K': (0, 0), 'N': (0, 30),
            'Na': (0, 0), 'O': (0, 50), 'P': (0, 10), 'S': (0, 15),
        }
        cfg = MsbuddyConfig()
        self.assertEqual(dict(cfg.element_ranges), expected)

        from msbuddy import main_cmd
        with patch.object(sys, 'argv', ['msbuddy', '--mgf', 'in.mgf', '-o', 'out']), \
             patch('msbuddy.main_cmd.MsbuddyConfig') as mock_cfg, \
             patch('msbuddy.main_cmd.Msbuddy', return_value=MagicMock()):
            main_cmd.main()
            cli_kwargs = mock_cfg.call_args.kwargs
        self.assertTrue(cli_kwargs['halogen'])
        for elem in ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'):
            self.assertEqual(cli_kwargs['element_ranges'][elem], expected[elem])

        import main_nextflow
        with patch.object(sys, 'argv', ['main_nextflow', '-input', 'in.mgf']), \
             patch('main_nextflow.MsbuddyConfig') as mock_nf_cfg, \
             patch('main_nextflow.Msbuddy', return_value=MagicMock()), \
             patch('os.path.exists', return_value=True):
            main_nextflow.main()
            nf_kwargs = mock_nf_cfg.call_args.kwargs
        self.assertTrue(nf_kwargs['halogen'])
        for elem in ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'):
            self.assertEqual(nf_kwargs['element_ranges'][elem], expected[elem])


class TestM21ChemicalRulesAndExactLookup(unittest.TestCase):
    def test_formula_valid_precursor_allow_low_op_flag(self):
        cfg = MsbuddyConfig()
        lower = np.asarray(cfg.ele_lower, dtype=np.int16)
        upper = np.asarray(cfg.ele_upper, dtype=np.int16)
        loss = np.zeros(12, dtype=np.int16)

        tppo = Formula(read_formula('C18H15OP'), 0).array.astype(np.int16)
        self.assertTrue(_formula_valid_precursor(tppo, lower, upper, loss, False, True))
        self.assertFalse(_formula_valid_precursor(tppo, lower, upper, loss, False, False))

        non_db_p3 = Formula(read_formula('C31H41O2P3'), 0).array.astype(np.int16)
        self.assertFalse(_formula_valid_precursor(non_db_p3, lower, upper, loss, False, False))

    def test_formula_exists_exact_rejects_mass_collision_across_dtypes(self):
        real = Formula(read_formula('C2H8O2P2'), 0)
        decoy = Formula(read_formula('C3H2N4S'), 0)
        self.assertLess(abs(real.mass - decoy.mass), 1e-4)

        masses = np.array([real.mass], dtype=np.float64)
        idx = np.searchsorted(masses, np.arange(5000) / 10.0).astype(np.int64)
        for dtype in (np.int16, np.int32, np.int64):
            forms = np.array([real.array], dtype=dtype)
            self.assertTrue(formula_exists_exact(forms, masses, idx, real.array.astype(dtype), real.mass, 1e-4))
            self.assertFalse(formula_exists_exact(forms, masses, idx, decoy.array.astype(dtype), decoy.mass, 1e-4))

    def test_check_formula_existence_synthetic_float64_high_mass(self):
        class _LazySliceView:
            def __init__(self, arr: np.ndarray):
                self._arr = arr

            def __len__(self):
                return len(self._arr)

            def __getitem__(self, item):
                return self._arr[item]

        # All three exceed 1e-4 Da under float32 calc_formula_mass vs float64 ELEM_MASSES_F64
        targets = (
            ('C27H18ClF2N5O2S', 549.083780, True),
            ('C37H71NO2S', 593.520550, False),
            ('C42H9F78O4P', 2089.899281, True),
        )
        basic_forms = np.array([Formula.from_string(s).array for s, _, is_hal in targets if not is_hal], dtype=np.int32)
        basic_masses = np.asarray(basic_forms, dtype=np.float64) @ ELEM_MASSES_F64
        basic_order = np.argsort(basic_masses)
        basic_forms = basic_forms[basic_order]
        basic_masses = basic_masses[basic_order]

        hal_forms = np.array([Formula.from_string(s).array for s, _, is_hal in targets if is_hal], dtype=np.int32)
        hal_masses = np.asarray(hal_forms, dtype=np.float64) @ ELEM_MASSES_F64
        hal_order = np.argsort(hal_masses)
        hal_forms = hal_forms[hal_order]
        hal_masses = hal_masses[hal_order]

        bins = np.arange(15000) / 10.0
        gd_base = {
            'basic_db_mass': basic_masses,
            'basic_db_idx': np.searchsorted(basic_masses, bins).astype(np.int64),
            'halogen_db_mass': hal_masses,
            'halogen_db_idx': np.searchsorted(hal_masses, bins).astype(np.int64),
            'common_loss_db': np.empty((0, 12), dtype=np.int16),
            'common_frag_db': np.empty((0, 12), dtype=np.int16),
        }
        gd_lazy = dict(
            gd_base,
            basic_db_formula=_LazySliceView(basic_forms),
            halogen_db_formula=_LazySliceView(hal_forms),
        )
        gd_ndarray = dict(
            gd_base,
            basic_db_formula=basic_forms,
            halogen_db_formula=hal_forms,
        )
        gd_fast = dict(gd_ndarray, _fast_store=get_fast_store(dict(gd_ndarray)))

        for s, expected_mass, _ in targets:
            f = Formula.from_string(s)
            f64_mass = float(np.asarray(f.array, dtype=np.float64) @ ELEM_MASSES_F64)
            self.assertAlmostEqual(f64_mass, expected_mass, places=6)
            self.assertGreater(abs(float(f.mass) - f64_mass), 1e-4)
            for label, gd_obj in (('lazy', gd_lazy), ('ndarray', gd_ndarray), ('fast', gd_fast)):
                with self.subTest(formula=s, backend=label):
                    arr_copy = f.array.copy()
                    db_ok, cm_ok = check_formula_existence(arr_copy, True, False, gd_obj)
                    self.assertTrue(db_ok)
                    self.assertFalse(cm_ok)
                    np.testing.assert_array_equal(arr_copy, f.array)

    def test_compute_ms2_evidence_fast_exact_lookup_vs_14arg_fallback(self):
        # C2H6O4P2 (155.974134, DBE=1) vs C3N4O2S (155.974197, DBE=6): true neutral mass collision (< 1e-4 Da), both O >= 2*P
        c1 = Formula(read_formula('C2H6O4P2'), 0)
        c2 = Formula(read_formula('C3N4O2S'), 0)
        self.assertLess(abs(c1.mass - c2.mass), 1e-4)
        b_mass = np.array([18.010565, c1.mass], dtype=np.float64)
        b_idx = np.searchsorted(b_mass, np.arange(3000) / 10.0).astype(np.int64)
        b_form = np.stack([
            Formula(read_formula('H2O'), 0).array.astype(np.int16),
            c1.array.astype(np.int16),
        ], axis=0)
        h_mass = np.empty(0, dtype=np.float64)
        h_idx = np.zeros(3000, dtype=np.int64)
        h_form = np.empty((0, 12), dtype=np.int16)

        pre_c1 = c1.array.astype(np.int16).copy(); pre_c1[1] += 2; pre_c1[9] += 1
        pre_c2 = c2.array.astype(np.int16).copy(); pre_c2[1] += 2; pre_c2[9] += 1
        ch_c1 = pre_c1.copy(); ch_c1[1] += 1
        ch_c2 = pre_c2.copy(); ch_c2[1] += 1
        c_neut = np.stack([pre_c1, pre_c2], axis=0)
        c_ch = np.stack([ch_c1, ch_c2], axis=0)

        pmzs = np.array([c1.mass + 1.007276], dtype=np.float32)
        pints = np.array([1.0], dtype=np.float32)
        cl_keys = np.sort(np.array([pack_common_key(Formula(read_formula('H2O'), 0).array.astype(np.int16))], dtype=np.uint64))
        cf_db = np.array([
            Formula(read_formula('PO3'), 0).array.astype(np.int16),
            Formula(read_formula('CF3'), 0).array.astype(np.int16),
        ], dtype=np.int16)

        # 14-arg fallback (mass-only): both c1 and c2 get f_db=True (col 2 == 1.0)
        f24_fb, _, _ = compute_ms2_evidence_fast(
            c_neut, c_ch, pmzs, pints, 1, 1, False, 0.001,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_db,
        )
        f48_fb, _, _ = compute_ms2_evidence_fast_v3(
            c_neut, c_ch, pmzs, pints, 1, 1, False, 0.001,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_db,
        )
        self.assertEqual(float(f24_fb[0, 2]), 1.0)
        self.assertEqual(float(f24_fb[1, 2]), 1.0)
        self.assertEqual(float(f48_fb[1, 2]), 1.0)

        # Exact 12-elem mode: c1 gets f_db=1.0, c2 gets f_db=0.0
        f24_ex, _, _ = compute_ms2_evidence_fast(
            c_neut, c_ch, pmzs, pints, 1, 1, False, 0.001,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_db,
            b_form=b_form, h_form=h_form,
        )
        f48_ex, _, _ = compute_ms2_evidence_fast_v3(
            c_neut, c_ch, pmzs, pints, 1, 1, False, 0.001,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_db,
            b_form=b_form, h_form=h_form,
        )
        self.assertEqual(float(f24_ex[0, 2]), 1.0)
        self.assertEqual(float(f24_ex[1, 2]), 0.0)
        self.assertEqual(float(f48_ex[0, 2]), 1.0)
        self.assertEqual(float(f48_ex[1, 2]), 0.0)

    def test_closest_subformulas_f64_dbe_minus_half_and_f32_backward_compat(self):
        pre = Formula(read_formula('C25H51N2O6S'), 1).array.astype(np.int16)
        frag_mz = calc_formula_mass(Formula(read_formula('C2H8NO3S'), 1).array, 1, 0)
        targets = np.array([frag_mz], dtype=np.float64)
        tols = np.array([0.0005], dtype=np.float64)

        found_f64, forms_f64, masses_f64 = closest_subformulas_f64(pre, targets, tols, targets, 1)
        self.assertTrue(bool(found_f64[0]))
        self.assertEqual(Formula._from_array(forms_f64[0], 1).__str__(), 'C2H8NO3S')
        self.assertEqual(masses_f64.dtype, np.float64)

        # Legacy float32 closest_subformulas keeps min_dbe=0.0
        found_f32, _, masses_f32 = closest_subformulas(pre, targets.astype(np.float32), tols, targets.astype(np.float32), 1)
        self.assertFalse(bool(found_f32[0]))
        self.assertEqual(masses_f32.dtype, np.float32)

    def test_exhaustive_and_targeted_and_stitched_dbe_minus_half(self):
        # Exhaustive path (count <= 50000): C4H10N2O3S [M+H]+ -> C2H8NO3S+ (dbe = -0.5)
        mf = MetaFeature('exh', Formula(read_formula('C4H10N2O3S'), 0).mass + 1.007276, 1,
                         ms2=Spectrum([calc_formula_mass(Formula(read_formula('C2H8NO3S'), 1).array, 1, 0)], [100.0]))
        mf.data_preprocess(False, 0.01, 0.01, 0.02, 4, 0.01, 6)
        cf = CandidateFormula(
            formula=Formula(read_formula('C4H10N2O3S'), 0),
            charged_formula=Formula(read_formula('C4H11N2O3S'), 1),
            exp_ms2_sum_int=1.0,
            db_existed=True,
        )
        mf.candidate_formula_list = [cf]
        out_mf = assign_subformula_cand_form(mf, ppm=False, ms2_tol=0.01)
        self.assertIsNotNone(out_mf.candidate_formula_list[0].ms2_raw_explanation)
        self.assertEqual(str(out_mf.candidate_formula_list[0].ms2_raw_explanation.explanation_list[0]), 'C2H8NO3S')

        # Legacy MS2 stitching accepts frag.dbe == -0.5 (C2H8NO3S+ + C2H2 -> C4H10N2O3S)
        c_frag = Formula(read_formula('C2H8NO3S'), 1)
        n_loss = Formula(read_formula('C2H2'), 0)
        pre_mz = c_frag.mass + n_loss.mass
        mf_stitch = MetaFeature('stitch', pre_mz, 1, ms2=Spectrum([c_frag.mass], [100.0]))
        mf_stitch.data_preprocess(False, 0.01, 0.01, 0.02, 4, 0.01, 6)
        cfg = MsbuddyConfig()
        cands, strs = _gen_candidate_formula_from_ms2(
            mf_stitch, False, 0.01, 0.01,
            np.asarray(cfg.ele_lower), np.asarray(cfg.ele_upper), 0, {},
            fragment_query=lambda m, frag, *a, **kw: [c_frag] if frag else [n_loss],
        )
        self.assertIn('C4H9NO3S', strs)

    def test_pfas_h_guard_and_common_frag_db_c_guard(self):
        cf3_pos = Formula(read_formula('CF3'), 1).array.astype(np.int16)
        cf3_copy = cf3_pos.copy()
        out = convert_neutral(cf3_copy, True)
        self.assertEqual(int(out[1]), 0)

        # common_frag_from_array checks C exact match
        frag_db = np.array([
            Formula(read_formula('F'), 0).array.astype(np.int16),
            Formula(read_formula('PO3'), 0).array.astype(np.int16),
            Formula(read_formula('CF3'), 0).array.astype(np.int16),
            Formula(read_formula('C6H10O5'), 0).array.astype(np.int16),
        ], dtype=np.int16)
        self.assertTrue(common_frag_from_array(Formula(read_formula('PO3'), 0).array.astype(np.int16), frag_db))
        self.assertTrue(common_frag_from_array(Formula(read_formula('CF3'), 0).array.astype(np.int16), frag_db))
        self.assertTrue(common_frag_from_array(Formula(read_formula('C6H11O5'), 0).array.astype(np.int16), frag_db))
        self.assertFalse(common_frag_from_array(Formula(read_formula('C2F3'), 0).array.astype(np.int16), frag_db))

        # compute_ms2_evidence_fast* with C==0 fragment must NOT match C>0 common_frag_db row (CF3 vs F3)
        # Precursor C2H2F4 -> fragment F3+ (C=0, H=0, F=3) would spuriously match CF3 if C==0 wasn't guarded!
        pre_n = Formula(read_formula('C2H2F4'), 0).array.astype(np.int16)
        pre_c = pre_n.copy(); pre_c[1] += 1
        f3_mz = float(Formula(read_formula('F3'), 1).mass)
        b_mass = np.array([18.010565], dtype=np.float64)
        b_idx = np.searchsorted(b_mass, np.arange(3000) / 10.0).astype(np.int64)
        h_mass = np.array([Formula(read_formula('CF2'), 0).mass], dtype=np.float64)
        h_idx = np.searchsorted(h_mass, np.arange(3000) / 10.0).astype(np.int64)
        cl_keys = np.empty(0, dtype=np.uint64)
        # common_frag_db has ONLY CF3 (C=1, F=3) — no F3 (C=0, F=3)
        cf_only_cf3 = np.array([Formula(read_formula('CF3'), 0).array.astype(np.int16)], dtype=np.int16)
        f24, bf24, bfd24 = compute_ms2_evidence_fast(
            pre_n[None, :], pre_c[None, :],
            np.array([f3_mz], dtype=np.float32), np.array([1.0], dtype=np.float32),
            1, 1, False, 0.05,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_only_cf3,
            b_form=np.array([Formula(read_formula('H2O'), 0).array.astype(np.int16)], dtype=np.int16),
            h_form=np.array([Formula(read_formula('CF2'), 0).array.astype(np.int16)], dtype=np.int16),
        )
        f48, _, _ = compute_ms2_evidence_fast_v3(
            pre_n[None, :], pre_c[None, :],
            np.array([f3_mz], dtype=np.float32), np.array([1.0], dtype=np.float32),
            1, 1, False, 0.05,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_only_cf3,
            b_form=np.array([Formula(read_formula('H2O'), 0).array.astype(np.int16)], dtype=np.int16),
            h_form=np.array([Formula(read_formula('CF2'), 0).array.astype(np.int16)], dtype=np.int16),
        )
        self.assertTrue(np.all(np.isfinite(f24)))
        self.assertTrue(np.all(np.isfinite(f48)))
        if bfd24[0, 0]:
            # If F3+ was assigned as subformula, cm_f_cnt (col 8) must be 0.0 because CF3 has C=1 != 0
            self.assertEqual(float(f24[0, 8]), 0.0)
            self.assertEqual(float(f48[0, 8]), 0.0)

        # Also test H-free CF3+ directly via compute_ms2_evidence_fast* (no H underflow)
        pfas_n = Formula(read_formula('C3HF7O2'), 0).array.astype(np.int16)
        pfas_c = pfas_n.copy(); pfas_c[1] += 1
        cf3_mz = float(Formula(read_formula('CF3'), 1).mass)
        f24_pfas, _, bfd_pfas = compute_ms2_evidence_fast(
            pfas_n[None, :], pfas_c[None, :],
            np.array([cf3_mz], dtype=np.float32), np.array([1.0], dtype=np.float32),
            1, 1, False, 0.01,
            b_mass, b_idx, h_mass, h_idx, cl_keys, cf_only_cf3,
        )
        self.assertTrue(bool(bfd_pfas[0, 0]))
        self.assertTrue(np.all(np.isfinite(f24_pfas)))

    def test_valid_subform_check_and_ms2_explanation_allow_low_op(self):
        pre_neut = Formula.from_string('C54H45O2P3', 0)
        pre_ch = Formula.from_string('C54H46O2P3', 1)
        frag_strs = ('C18H16P', 'C18H16OP', 'C36H30OP2')
        sub_arr = np.stack([Formula.from_string(s, 1).array.astype(np.int16) for s in frag_strs], axis=0)
        pre_arr = pre_ch.array.astype(np.int16)

        # 2-arg backward compatibility and allow_low_op=False reject O < 2*P fragments/losses
        self.assertFalse(bool(np.any(_valid_subform_check(sub_arr, pre_arr))))
        self.assertFalse(bool(np.any(_valid_subform_check(sub_arr, pre_arr, False))))
        # allow_low_op=True accepts valid DB-backed O < 2*P fragments/losses
        self.assertTrue(bool(np.all(_valid_subform_check(sub_arr, pre_arr, True))))

        # _assign_ms2_explanation via assign_subformula_cand_form respects cf.db_existed
        frag_mzs = [float(np.asarray(Formula.from_string(s, 1).array, dtype=np.float64) @ ELEM_MASSES_F64 - 0.00054858)
                    for s in frag_strs]
        pre_mz = float(np.asarray(pre_neut.array, dtype=np.float64) @ ELEM_MASSES_F64 + 1.007276)

        mf_db = MetaFeature('op3_db', pre_mz, 1, ms2=Spectrum(frag_mzs, [45.0, 75.0, 100.0]))
        mf_db.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
        mf_db.candidate_formula_list = [
            CandidateFormula(formula=pre_neut, charged_formula=pre_ch, exp_ms2_sum_int=1.0, db_existed=True)
        ]
        assign_subformula_cand_form(mf_db, ppm=True, ms2_tol=10.0)
        exp_db = mf_db.candidate_formula_list[0].ms2_raw_explanation
        self.assertIsNotNone(exp_db)
        self.assertEqual(len(exp_db), 3)

        mf_nodb = MetaFeature('op3_nodb', pre_mz, 1, ms2=Spectrum(frag_mzs, [45.0, 75.0, 100.0]))
        mf_nodb.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
        mf_nodb.candidate_formula_list = [
            CandidateFormula(formula=pre_neut, charged_formula=pre_ch, exp_ms2_sum_int=0.0, db_existed=False)
        ]
        assign_subformula_cand_form(mf_nodb, ppm=True, ms2_tol=10.0)
        self.assertIsNone(mf_nodb.candidate_formula_list[0].ms2_raw_explanation)


@unittest.skipUnless(FORMULA_DB_V1.is_file() and COMMON_DB_V1.is_file(), 'Local v1.0 DB files not present')
class TestM21WithV1Databases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gd = init_db(data_files={
            'formula_db': 'formula_db_v1.0.msbdb',
            'common_db': 'common_db_v1.0.msbdb',
        })
        cls.store = get_fast_store(dict(cls.gd))

    def test_check_formula_existence_exact_radical_and_pfas_no_mutation(self):
        # Exact 12-elem check on LazyArray (gd) and FastFormulaStore (gd_fast)
        gd_fast = dict(self.gd)
        gd_fast['_fast_store'] = self.store
        real = Formula.from_string('C2H8O2P2')
        # Synthetic collision DB containing ONLY C2H8O2P2 at C2H8O2P2's mass (C3H2N4S collides within 1e-4 Da)
        decoy = Formula.from_string('C3H2N4S')
        self.assertLess(abs(real.mass - decoy.mass), 1e-4)
        gd_coll = {
            'basic_db_mass': np.array([real.mass], dtype=np.float64),
            'basic_db_formula': np.array([real.array], dtype=np.int32),
            'basic_db_idx': np.searchsorted(np.array([real.mass]), np.arange(15000) / 10.0).astype(np.int64),
            'halogen_db_mass': np.empty(0, dtype=np.float64),
            'halogen_db_formula': np.empty((0, 12), dtype=np.int32),
            'halogen_db_idx': np.zeros(15000, dtype=np.int64),
            'common_loss_db': self.gd['common_loss_db'],
            'common_frag_db': self.gd['common_frag_db'],
        }
        r_ok, _ = check_formula_existence(real.array, True, False, gd_coll)
        d_ok, _ = check_formula_existence(decoy.array, True, False, gd_coll)
        self.assertTrue(r_ok)
        self.assertFalse(d_ok)

        for label, d in (('lazy', self.gd), ('fast', gd_fast)):
            with self.subTest(backend=label):
                r_orig = real.array.copy()
                d_orig = decoy.array.copy()
                r_ok, _ = check_formula_existence(r_orig, True, False, d)
                d_ok, _ = check_formula_existence(d_orig, True, False, d)
                self.assertTrue(r_ok)
                self.assertTrue(d_ok)
                np.testing.assert_array_equal(r_orig, real.array)
                np.testing.assert_array_equal(d_orig, decoy.array)

        # Odd-DBE radical ions
        for rad_str in ('C4H8', 'C4H4O', 'C10H8'):
            rad = Formula.from_string(rad_str)
            self.assertEqual(rad.dbe % 2.0, 1.0)
            ok, _ = check_formula_existence(rad.array, True, True, self.gd)
            self.assertTrue(ok, f'Radical {rad_str} failed DB existence')

        # H-free PFAS positive-mode fragment does not mutate or underflow H
        cf3 = Formula.from_string('CF3')
        cf3_orig = cf3.array.copy()
        check_formula_existence(cf3.array, True, True, self.gd)
        np.testing.assert_array_equal(cf3.array, cf3_orig)

        # Common fragments across C=0 and C>0
        for frag in ('PO3', 'H2PO4', 'HSO4', 'CF3', 'C2F5', 'C6H11O5', 'F', 'HF'):
            self.assertTrue(check_common_frag(Formula.from_string(frag), self.gd), frag)

    def test_check_formula_existence_high_mass_float64_precision(self):
        gd_fast = dict(self.gd)
        gd_fast['_fast_store'] = self.store

        high_mass_formulas = (
            'C27H18ClF2N5O2S',
            'C37H71NO2S',
            'C79H102N8O34P4S2',
            'C91H102Cl3N13O28S2',
            'C42H9F78O4P',
        )
        for f_str in high_mass_formulas:
            f = Formula.from_string(f_str)
            for label, d in (('lazy', self.gd), ('fast', gd_fast)):
                for frag in (False, True):
                    for pos_mode in (True, False):
                        with self.subTest(formula=f_str, backend=label, frag=frag, pos_mode=pos_mode):
                            arr = f.array.copy()
                            db_ok, _ = check_formula_existence(arr, pos_mode, frag, d)
                            self.assertTrue(db_ok)
                            np.testing.assert_array_equal(arr, f.array)

        # Ionized/salt-adduct fragment forms with frag=True (neutralization + Na/K->H)
        for neut_str, frag_str, pos_mode in (
            ('C37H71NO2S', 'C37H72NO2S', True),
            ('C37H71NO2S', 'C37H70NO2S', False),
            ('C37H71NO2S', 'C37H71NNaO2S', True),
            ('C37H71NO2S', 'C37H71KNO2S', True),
            ('C27H18ClF2N5O2S', 'C27H19ClF2N5O2S', True),
        ):
            frag_f = Formula.from_string(frag_str)
            for label, d in (('lazy', self.gd), ('fast', gd_fast)):
                with self.subTest(parent=neut_str, frag=frag_str, backend=label):
                    arr = frag_f.array.copy()
                    db_ok, _ = check_formula_existence(arr, pos_mode, True, d)
                    self.assertTrue(db_ok)
                    np.testing.assert_array_equal(arr, frag_f.array)

        # High-mass collision rejection (< 1e-4 Da) on both lazy and _fast_store
        collision_pairs = (
            ('C10H21N2O18P3', 'C11H15N6O16PS', False),
            ('C34H11F13N4O4S2', 'C33H17F13O6P2S', True),
        )
        for real_str, decoy_str, is_halogen in collision_pairs:
            real_f = Formula.from_string(real_str)
            decoy_f = Formula.from_string(decoy_str)
            real_m64 = float(np.asarray(real_f.array, dtype=np.float64) @ ELEM_MASSES_F64)
            decoy_m64 = float(np.asarray(decoy_f.array, dtype=np.float64) @ ELEM_MASSES_F64)
            self.assertLess(abs(real_m64 - decoy_m64), 1e-4)
            masses = self.store.halogen_mass if is_halogen else self.store.basic_mass
            idx = self.store.halogen_idx if is_halogen else self.store.basic_idx
            self.assertTrue(bool(mass_exists_fast(masses, idx, decoy_m64, 1e-4)))
            for label, d in (('lazy', self.gd), ('fast', gd_fast)):
                with self.subTest(real=real_str, decoy=decoy_str, backend=label):
                    self.assertTrue(check_formula_existence(real_f.array.copy(), True, False, d)[0])
                    self.assertFalse(check_formula_existence(decoy_f.array.copy(), True, False, d)[0])

        # Legacy _gen_ms2_feature (msbuddy/ml.py) on C39H75NO3S [M+H]+ with fragment C37H72NO2S+
        pre_neut = Formula.from_string('C39H75NO3S', 0)
        pre_ch = Formula.from_string('C39H76NO3S', 1)
        frag_ion = Formula.from_string('C37H72NO2S', 1)
        pre_mz = float(np.asarray(pre_neut.array, dtype=np.float64) @ ELEM_MASSES_F64) + 1.007276
        frag_mz = float(np.asarray(frag_ion.array, dtype=np.float64) @ ELEM_MASSES_F64) - 0.00054858
        mf = MetaFeature('high_mass_ms2_feat', pre_mz, 1, ms2=Spectrum([frag_mz], [100.0]))
        mf.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
        cf = CandidateFormula(
            formula=pre_neut,
            charged_formula=pre_ch,
            exp_ms2_sum_int=1.0,
            db_existed=True,
        )
        cf.ms2_raw_explanation = MS2Explanation(
            idx_array=np.array([0], dtype=np.int64),
            explanation_list=[frag_ion],
        )
        feat = _gen_ms2_feature(mf, cf, pre_neut.dbe, pre_neut.array[1] / pre_neut.array[0], True, 10.0, self.gd)
        self.assertEqual(float(feat[2]), 1.0)
        self.assertEqual(float(feat[5]), 1.0)

    def test_o_lt_2p_db_vs_denovo_in_fast_and_legacy_engines(self):
        cfg = MsbuddyConfig()
        lower = np.asarray(cfg.ele_lower, dtype=np.int16)
        upper = np.asarray(cfg.ele_upper, dtype=np.int16)
        adduct = MetaFeature('t', 100.0, 1).adduct

        # DB-backed C18H15OP passes generate_candidates_fast_numba & _gen_candidate_formula_from_mz
        tppo = Formula.from_string('C18H15OP')
        tppo_mz = float(tppo.mass + adduct.net_formula.mass - adduct.charge * 0.00054858)
        c_arr, c_db, _, _ = generate_candidates_fast_numba(
            tppo_mz,
            np.array([Formula.from_string('C12H10OP').mass + 1.007276], dtype=np.float64),
            np.array([100.0], dtype=np.float64),
            True, 5.0, 10.0,
            adduct.net_formula.array.astype(np.int16), int(adduct.m), int(adduct.charge),
            float(adduct.net_formula.mass), np.zeros(12, dtype=np.int16), False,
            lower, upper, 1,
            self.store.basic_mass, self.store.basic_form, self.store.basic_idx,
            self.store.halogen_mass, self.store.halogen_form, self.store.halogen_idx,
        )
        hits = [i for i in range(len(c_arr)) if np.array_equal(c_arr[i], tppo.array.astype(np.int16))]
        self.assertEqual(len(hits), 1)
        self.assertEqual(int(c_db[hits[0]]), 1)

        mf_tppo = MetaFeature('tppo', tppo_mz, 1)
        mz_cands, mz_strs = _gen_candidate_formula_from_mz(mf_tppo, True, 5.0, lower, upper, 1, self.gd)
        self.assertIn('C18H15OP', mz_strs)

        # Non-DB C31H41O2P3 (O < 2*P) must NOT be invented de novo
        p3 = Formula.from_string('C31H41O2P3')
        p3_mz = float(p3.mass + adduct.net_formula.mass - adduct.charge * 0.00054858)
        f1_mz = float(Formula.from_string('C20H25O2P2').mass + 1.007276)
        c_arr_p3, c_db_p3, _, _ = generate_candidates_fast_numba(
            p3_mz,
            np.array([f1_mz], dtype=np.float64),
            np.array([100.0], dtype=np.float64),
            True, 5.0, 10.0,
            adduct.net_formula.array.astype(np.int16), int(adduct.m), int(adduct.charge),
            float(adduct.net_formula.mass), np.zeros(12, dtype=np.int16), False,
            lower, upper, 1,
            self.store.basic_mass, self.store.basic_form, self.store.basic_idx,
            self.store.halogen_mass, self.store.halogen_form, self.store.halogen_idx,
        )
        p3_hits = [i for i in range(len(c_arr_p3)) if np.array_equal(c_arr_p3[i], p3.array.astype(np.int16))]
        self.assertEqual(p3_hits, [])

    def test_fast_db_ms2_stitching_db_backed_low_op_gt800da_and_assign_subformula(self):
        cfg = MsbuddyConfig()
        lower = np.asarray(cfg.ele_lower, dtype=np.int16)
        upper = np.asarray(cfg.ele_upper, dtype=np.int16)
        adduct = MetaFeature('t', 100.0, 1).adduct

        # DB-backed >800 Da O < 2*P precursors retain cand_int > 0 via ht_slot lookup
        cases = (
            ('C56H68NOP', ('C42H41NOP', 'C30H26OP', 'C18H16P'), np.array([100.0, 75.0, 45.0])),
            ('C54H45O2P3', ('C36H30OP2', 'C18H16OP', 'C18H16P'), np.array([100.0, 75.0, 45.0])),
        )
        for pre_str, frag_strs, frag_ints in cases:
            pre = Formula.from_string(pre_str)
            pre_mz = float(np.asarray(pre.array, dtype=np.float64) @ ELEM_MASSES_F64 + 1.007276)
            f_mzs = np.array(
                [float(np.asarray(Formula.from_string(s, 1).array, dtype=np.float64) @ ELEM_MASSES_F64 - 0.00054858)
                 for s in frag_strs],
                dtype=np.float64,
            )
            c_arr, c_db, c_int, _ = generate_candidates_fast_numba(
                pre_mz, f_mzs, frag_ints, True, 5.0, 10.0,
                adduct.net_formula.array.astype(np.int16), int(adduct.m), int(adduct.charge),
                float(adduct.net_formula.mass), np.zeros(12, dtype=np.int16), False,
                lower, upper, 1,
                self.store.basic_mass, self.store.basic_form, self.store.basic_idx,
                self.store.halogen_mass, self.store.halogen_form, self.store.halogen_idx,
            )
            hits = [i for i in range(len(c_arr)) if np.array_equal(c_arr[i], pre.array.astype(np.int16))]
            self.assertEqual(len(hits), 1, pre_str)
            self.assertEqual(int(c_db[hits[0]]), 1, pre_str)
            self.assertGreater(float(c_int[hits[0]]), 0.99, f'{pre_str} lost MS2 cand_int')

        # Non-DB >800 Da O < 2*P formula C52H48O2P4 must STILL be excluded even when frag+NL are both in DB
        nondb = Formula.from_string('C52H48O2P4')
        nondb_mz = float(np.asarray(nondb.array, dtype=np.float64) @ ELEM_MASSES_F64 + 1.007276)
        stitch_frag_mz = float(np.asarray(Formula.from_string('C36H31OP2', 1).array, dtype=np.float64) @ ELEM_MASSES_F64 - 0.00054858)
        c_arr_nd, _, _, _ = generate_candidates_fast_numba(
            nondb_mz, np.array([stitch_frag_mz], dtype=np.float64), np.array([100.0], dtype=np.float64),
            True, 5.0, 10.0,
            adduct.net_formula.array.astype(np.int16), int(adduct.m), int(adduct.charge),
            float(adduct.net_formula.mass), np.zeros(12, dtype=np.int16), False,
            lower, upper, 1,
            self.store.basic_mass, self.store.basic_form, self.store.basic_idx,
            self.store.halogen_mass, self.store.halogen_form, self.store.halogen_idx,
        )
        nd_hits = [i for i in range(len(c_arr_nd)) if np.array_equal(c_arr_nd[i], nondb.array.astype(np.int16))]
        self.assertEqual(nd_hits, [])

        # Public assign_subformula auto-allows DB-backed C54H45O2P3, blocks explicit allow_low_op=False & non-DB C31H41O2P3
        op3_mzs = [float(np.asarray(Formula.from_string(s, 1).array, dtype=np.float64) @ ELEM_MASSES_F64 - 0.00054858)
                   for s in ('C18H16P', 'C18H16OP', 'C36H30OP2')]
        res_auto = assign_subformula(op3_mzs, 'C54H45O2P3', '[M+H]+', ms2_tol=10.0, ppm=True, dbe_cutoff=-0.5)
        self.assertEqual([[f.formula for f in r.formulas] for r in res_auto],
                         [['C18H16P'], ['C18H16OP'], ['C36H30OP2']])
        res_strict = assign_subformula(op3_mzs, 'C54H45O2P3', '[M+H]+', ms2_tol=10.0, ppm=True,
                                       dbe_cutoff=-0.5, allow_low_op=False)
        self.assertEqual([[f.formula for f in r.formulas] for r in res_strict], [[], [], []])
        res_nondb = assign_subformula(
            [float(np.asarray(Formula.from_string('C20H25OP2', 1).array, dtype=np.float64) @ ELEM_MASSES_F64 - 0.00054858)],
            'C31H41O2P3', '[M+H]+', ms2_tol=10.0, ppm=True, dbe_cutoff=-0.5,
        )
        self.assertEqual([f.formula for f in res_nondb[0].formulas], [])

    @unittest.skipUnless(ML_V200.is_file(), 'Local ml_v2.0.0.joblib not present')
    def test_ml_v200_backward_compat_end_to_end_tppo(self):
        buddy = Msbuddy(MsbuddyConfig(data_files={
            'formula_db': 'formula_db_v1.0.msbdb',
            'common_db': 'common_db_v1.0.msbdb',
            'ml_model': 'ml_v2.0.0.joblib',
        }))
        tppo = Formula.from_string('C18H15OP')
        tppo_mz = float(tppo.mass + 1.007276)
        mf = MetaFeature(
            'tppo_e2e',
            tppo_mz,
            1,
            ms2=Spectrum(
                [
                    Formula.from_string('C12H10OP').mass + 1.007276,
                    Formula.from_string('C6H5').mass + 1.007276,
                ],
                [100.0, 40.0],
            ),
        )
        buddy.add_data(mf)
        buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertIn('C18H15OP', [str(c.formula) for c in cands])


if __name__ == '__main__':
    unittest.main()
