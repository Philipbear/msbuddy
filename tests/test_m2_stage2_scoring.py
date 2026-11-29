"""Comprehensive unit tests for M2.2 Stage-2 physicochemical scoring upgrades."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import unittest

import numpy as np

from msbuddy import Formula, MetaFeature, MsbuddyConfig
from msbuddy._fast_db import (
    ELEM_MASSES_F64,
    ISO_DM_BR81,
    ISO_DM_C13,
    ISO_DM_CL37,
    ISO_DM_S34,
    MASS_E,
    MS2_V21_DIM,
    MS2_V21_FEATURE_NAMES,
    FastFormulaStore,
    _build_common_key_table,
    calc_isotope_envelope_numba,
    common_key_weight_lookup_fast,
    compute_ms2_evidence_fast_v4,
    extract_ms2_peak_isotope_obs,
    pack_common_key,
)
from msbuddy._subformula import _valid_v21, closest_subformulas_f64, top_m_subformulas_f64
from msbuddy.base import calc_formula_mass
from msbuddy.load import init_db
from msbuddy.utils import read_formula

DATA_DIR = Path(__file__).resolve().parent.parent / 'msbuddy' / 'data'
FORMULA_DB_V1 = DATA_DIR / 'formula_db_v1.0.msbdb'
COMMON_DB_V1 = DATA_DIR / 'common_db_v1.0.msbdb'


def _farr(s: str) -> np.ndarray:
    return Formula(read_formula(s), 0).array.astype(np.int16)


def _mini_db(neutrals):
    """Build sorted minimal (basic/halogen) DB arrays for exact 12-element tests."""
    b_rows = []
    h_rows = []
    for f in neutrals:
        arr = _farr(f) if isinstance(f, str) else np.asarray(f, dtype=np.int16)
        if arr[2] + arr[3] + arr[4] + arr[5] > 0:
            h_rows.append(arr)
        else:
            b_rows.append(arr)

    def _pack(rows):
        if not rows:
            m = np.empty(0, dtype=np.float64)
            fa = np.empty((0, 12), dtype=np.int16)
            idx = np.zeros(20000, dtype=np.int64)
            return m, fa, idx
        fa = np.stack(rows, axis=0)
        m = fa.astype(np.float64) @ ELEM_MASSES_F64
        order = np.argsort(m)
        m = np.ascontiguousarray(m[order], dtype=np.float64)
        fa = np.ascontiguousarray(fa[order], dtype=np.int16)
        idx = np.searchsorted(m, np.arange(20000) / 10.0).astype(np.int64)
        return m, fa, idx

    bm, bf, bi = _pack(b_rows)
    hm, hf, hi = _pack(h_rows)
    return bm, bf, bi, hm, hf, hi


class TestTopMSubformulasF64(unittest.TestCase):
    def test_valid_v21_ion_senior_and_negative_mode_guards(self):
        pre_pos = _farr('C10H26N2O4')
        for ok_str in ('NH4', 'H3O', 'CH5'):
            self.assertTrue(_valid_v21(_farr(ok_str), pre_pos, 1, 1, -0.5, False), ok_str)
        for bad_str in ('CH6', 'H4O'):
            self.assertFalse(_valid_v21(_farr(bad_str), pre_pos, 1, 1, -0.5, False), bad_str)

        pre_s = _farr('C10H24N2O4S')
        self.assertTrue(_valid_v21(_farr('C2H8NO3S'), pre_s, 1, 1, -0.5, False))
        self.assertFalse(_valid_v21(_farr('CH6S'), pre_s, 1, 1, -0.5, False))

        pre_f = _farr('C8H2F15O2')
        self.assertTrue(_valid_v21(_farr('CF3'), pre_f, 1, 1, -0.5, False))
        # Negative mode hypervalent / carbanion artifacts rejected
        self.assertFalse(_valid_v21(_farr('CF5'), pre_f, -1, 1, -0.5, False))
        self.assertFalse(_valid_v21(_farr('C2H7'), pre_pos, -1, 1, -0.5, False))

        # 2+ saturated diamine [M+2H]2+ (dbe = -1.0)
        pre_2p = _farr('C10H26N2')
        self.assertTrue(_valid_v21(pre_2p, _farr('C12H28N2O'), 1, 2, -0.5, False))

        # Low O/P precursor: C18H15OP -> C12H10OP+ requires allow_low_op=True
        pre_tppo = _farr('C18H16OP')
        frag_tppo = _farr('C12H10OP')
        self.assertFalse(_valid_v21(frag_tppo, pre_tppo, 1, 1, -0.5, False))
        self.assertTrue(_valid_v21(frag_tppo, pre_tppo, 1, 1, -0.5, True))

    def test_top_m_return_contract_sorting_multicharge_and_neg_parity(self):
        # 1. Negative mode max_m=1 parity with closest_subformulas_f64
        pre_neg = _farr('C10H16N2O4')
        f_a = _farr('C6H9N2O2')
        f_b = _farr('C4H5O2')
        targets = np.array([
            calc_formula_mass(f_a, -1, 0),
            calc_formula_mass(f_b, -1, 0),
            999.9,
        ], dtype=np.float64)
        tols = np.array([0.002, 0.002, 0.002], dtype=np.float64)
        f_ref, forms_ref, masses_ref = closest_subformulas_f64(pre_neg, targets, tols, targets, -1)
        cnts, forms, masses, errs, dbes, fqs = top_m_subformulas_f64(
            pre_neg, targets, tols, targets, -1, max_m=1, min_dbe=-0.5, allow_low_op=False
        )
        self.assertEqual(cnts.dtype, np.int16)
        self.assertEqual(forms.dtype, np.int16)
        self.assertEqual(masses.dtype, np.float64)
        self.assertEqual(errs.dtype, np.float64)
        self.assertEqual(dbes.dtype, np.float64)
        self.assertEqual(fqs.dtype, np.int8)
        self.assertEqual(forms.shape, (3, 1, 12))
        np.testing.assert_array_equal(cnts > 0, f_ref)
        for i in range(2):
            np.testing.assert_array_equal(forms[i, 0], forms_ref[i])
            self.assertAlmostEqual(float(masses[i, 0]), float(masses_ref[i]), places=10)
            self.assertEqual(int(fqs[i, 0]), -1)
        self.assertEqual(int(cnts[2]), 0)
        self.assertEqual(float(errs[2, 0]), 0.0)

        # 2. Multi-charge [M+2H]2+ discovers both z=1 and z=2 fragments
        pre_2p = _farr('C20H32N4O4')
        z1_frag = _farr('C15H23N3O3')
        z2_frag = _farr('C18H28N4O3')
        mz_z1 = calc_formula_mass(z1_frag, 1, 0)
        mz_z2 = calc_formula_mass(z2_frag, 2, 0)
        t2 = np.array([mz_z1, mz_z2], dtype=np.float64)
        tol2 = np.array([0.002, 0.002], dtype=np.float64)
        cnt2, f2, m2, e2, d2, q2 = top_m_subformulas_f64(pre_2p, t2, tol2, t2, 2, max_m=5)
        self.assertGreaterEqual(int(cnt2[0]), 1)
        self.assertGreaterEqual(int(cnt2[1]), 1)
        self.assertEqual(int(q2[0, 0]), 1)
        self.assertEqual(int(q2[1, 0]), 2)
        np.testing.assert_array_equal(f2[0, 0], z1_frag)
        np.testing.assert_array_equal(f2[1, 0], z2_frag)

        # 3. Sorted ascending errors for max_m=5 with wide tolerance
        pre_amb = _farr('C20H30N4O6')
        t_amb = np.array([250.14], dtype=np.float64)
        tol_amb = np.array([0.20], dtype=np.float64)
        cnt_a, _, _, err_a, _, _ = top_m_subformulas_f64(pre_amb, t_amb, tol_amb, t_amb, 1, max_m=5)
        c0 = int(cnt_a[0])
        self.assertGreater(c0, 1)
        self.assertLessEqual(c0, 5)
        self.assertTrue(np.all(np.diff(err_a[0, :c0]) >= 0.0))
        if c0 < 5:
            self.assertTrue(np.all(err_a[0, c0:] == 0.0))


class TestWeightedCommonDbAndFastStore(unittest.TestCase):
    def test_build_common_key_table_max_dedup_and_oob_guard(self):
        h2o = _farr('H2O')
        oob = np.array([200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int16)
        cf3 = _farr('CF3')
        arr = np.stack([h2o, h2o, oob, cf3], axis=0)
        weights = np.array([0.25, 0.85, 0.99, 0.55], dtype=np.float32)

        keys, kw = _build_common_key_table(arr, weights)
        self.assertEqual(len(keys), 2)
        self.assertAlmostEqual(float(common_key_weight_lookup_fast(h2o, keys, kw)), 0.85, places=6)
        self.assertAlmostEqual(float(common_key_weight_lookup_fast(cf3, keys, kw)), 0.55, places=6)
        self.assertEqual(float(common_key_weight_lookup_fast(oob, keys, kw)), 0.0)
        self.assertEqual(float(common_key_weight_lookup_fast(_farr('CH4'), keys, kw)), 0.0)

        # None weights fallback -> 1.0
        gd = {
            'basic_db_mass': np.empty(0, dtype=np.float64),
            'basic_db_idx': np.zeros(10, dtype=np.int64),
            'basic_db_formula': np.empty((0, 12), dtype=np.int16),
            'halogen_db_mass': np.empty(0, dtype=np.float64),
            'halogen_db_idx': np.zeros(10, dtype=np.int64),
            'halogen_db_formula': np.empty((0, 12), dtype=np.int16),
            'common_frag_db': np.stack([cf3], axis=0),
            'common_loss_db': np.stack([h2o], axis=0),
        }
        store = FastFormulaStore(gd)
        self.assertAlmostEqual(float(common_key_weight_lookup_fast(cf3, store.common_frag_keys, store.common_frag_key_weights)), 1.0)
        self.assertAlmostEqual(float(common_key_weight_lookup_fast(h2o, store.common_loss_keys, store.common_loss_key_weights)), 1.0)

    @unittest.skipUnless(FORMULA_DB_V1.is_file() and COMMON_DB_V1.is_file(), 'Local v1.0 DB files not present')
    def test_v1_common_db_store_lookup_c0_and_cgt0(self):
        gd = init_db(data_files={
            'formula_db': 'formula_db_v1.0.msbdb',
            'common_db': 'common_db_v1.0.msbdb',
        })
        store = FastFormulaStore(gd)
        self.assertEqual(len(store.common_loss_keys), 16522)
        self.assertEqual(len(store.common_frag_keys), 12110)

        for frag_str in ('HO3P', 'H2O4S', 'F', 'HF', 'CF3', 'C2F5', 'C6H10O5'):
            w = float(common_key_weight_lookup_fast(
                _farr(frag_str), store.common_frag_keys, store.common_frag_key_weights
            ))
            self.assertGreater(w, 0.0, frag_str)
            self.assertLessEqual(w, 1.0, frag_str)

        for loss_str in ('H2O', 'CO2', 'HF'):
            w = float(common_key_weight_lookup_fast(
                _farr(loss_str), store.common_loss_keys, store.common_loss_key_weights
            ))
            self.assertGreater(w, 0.0, loss_str)
            self.assertLessEqual(w, 1.0, loss_str)


class TestStage2V4Kernel(unittest.TestCase):
    def test_schema_contract_and_empty_inputs(self):
        self.assertEqual(MS2_V21_DIM, 74)
        self.assertEqual(len(MS2_V21_FEATURE_NAMES), 74)
        self.assertEqual(len(set(MS2_V21_FEATURE_NAMES)), 74)

        bm, bf, bi, hm, hf, hi = _mini_db(['H2O'])
        empty_k = np.empty(0, dtype=np.uint64)
        empty_w = np.empty(0, dtype=np.float32)

        # K == 0
        f0, bf0, bfd0, bc0 = compute_ms2_evidence_fast_v4(
            np.empty((0, 12), dtype=np.int16), np.empty((0, 12), dtype=np.int16),
            np.array([100.0]), np.array([1.0]), 1, 1, 1, _farr('H'), True, 10.0,
            bm, bf, bi, hm, hf, hi, empty_k, empty_w, empty_k, empty_w,
        )
        self.assertEqual(f0.shape, (0, 74))
        self.assertEqual(bf0.shape, (0, 1, 12))
        self.assertEqual(bfd0.shape, (0, 1))
        self.assertEqual(bc0.shape, (0, 1))

        # n_valid_peaks == 0
        cn = _farr('C6H12O6')[None, :]
        cc = _farr('C6H13O6')[None, :]
        fn0, _, bfd_n0, _ = compute_ms2_evidence_fast_v4(
            cn, cc, np.empty(0), np.empty(0), 0, 1, 1, _farr('H'), True, 10.0,
            bm, bf, bi, hm, hf, hi, empty_k, empty_w, empty_k, empty_w,
            ms2_iso_window_open=0.75,
        )
        self.assertEqual(fn0.shape, (1, 74))
        self.assertFalse(bool(bfd_n0[0, 0]))
        self.assertAlmostEqual(float(fn0[0, 73]), 0.75, places=5)

    def test_weighted_common_frag_strict_separation_and_low_op(self):
        # Verify C>0 fragment only in common_loss_keys does NOT count as common_fragment
        bm, bf, bi, hm, hf, hi = _mini_db(['C12H10OP', 'C18H15OP', 'C6H6'])
        pre_n = _farr('C18H15OP')[None, :]
        pre_c = _farr('C18H16OP')[None, :]
        tppo_frag_mz = calc_formula_mass(_farr('C12H10OP'), 1, 0)
        # Put C6H6 ONLY in common_loss_keys, NOT in common_frag_keys
        cl_k, cl_w = _build_common_key_table(np.stack([_farr('C6H6')], axis=0), np.array([0.9], dtype=np.float32))
        cf_k, cf_w = _build_common_key_table(np.stack([_farr('C12H9OP')], axis=0), np.array([0.72], dtype=np.float32))

        pmzs = np.array([tppo_frag_mz], dtype=np.float64)
        pints = np.array([100.0], dtype=np.float64)

        # cand_db = 0 (de novo) must NOT explain low-O/P C12H10OP+
        f_dn, _, bfd_dn, _ = compute_ms2_evidence_fast_v4(
            pre_n, pre_c, pmzs, pints, 1, 1, 1, _farr('H'), False, 0.005,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w, cand_db=None,
        )
        self.assertFalse(bool(bfd_dn[0, 0]))

        # cand_db = 1 explains C12H10OP+, neutralizes to C12H9OP, hits common_frag_keys (0.72) & C6H6 loss (0.9)
        f_db, bf_db, bfd_db, _ = compute_ms2_evidence_fast_v4(
            pre_n, pre_c, pmzs, pints, 1, 1, 1, _farr('H'), False, 0.005,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w, cand_db=np.array([1], dtype=np.int8),
        )
        self.assertTrue(bool(bfd_db[0, 0]))
        np.testing.assert_array_equal(bf_db[0, 0], _farr('C12H10OP'))
        self.assertAlmostEqual(float(f_db[0, 51]), 0.72, places=5)  # w_cm_f_int_pct
        self.assertAlmostEqual(float(f_db[0, 52]), 0.90, places=5)  # w_cm_nl_int_pct
        self.assertAlmostEqual(float(f_db[0, 56]), 0.72, places=5)  # w_cm_f_max
        self.assertAlmostEqual(float(f_db[0, 57]), 0.90, places=5)  # w_cm_nl_max

        # Verify C>0 fragment present only in common_loss_keys gives cm_f_cnt_pct == 0.0
        pre_n2 = _farr('C12H16O6')[None, :]
        pre_c2 = _farr('C12H17O6')[None, :]
        c6h7_mz = calc_formula_mass(_farr('C6H7'), 1, 0)
        f_sep, _, bfd_sep, _ = compute_ms2_evidence_fast_v4(
            pre_n2, pre_c2, np.array([c6h7_mz]), np.array([1.0]), 1, 1, 1, _farr('H'), False, 0.005,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        self.assertTrue(bool(bfd_sep[0, 0]))
        self.assertEqual(float(f_sep[0, 8]), 0.0)   # cm_f_cnt_pct
        self.assertEqual(float(f_sep[0, 51]), 0.0)  # w_cm_f_int_pct

    def test_top_m_dag_disambiguates_over_closer_mass_decoy(self):
        # Construct precursor C12H20N2O6 -> peak 0: C10H15O4+ (anchor)
        # peak 1 near m/z of C10H13O3+ (= anchor - H2O):
        # Find an alternative subformula within 0.003 Da that is slightly closer to peak 1 than C10H13O3+
        pre_n = _farr('C12H20N2O6')
        pre_c = _farr('C12H21N2O6')
        anchor = _farr('C10H15O4')
        chain_child = _farr('C10H13O3')  # anchor - H2O
        mz_anchor = calc_formula_mass(anchor, 1, 0)
        mz_child = calc_formula_mass(chain_child, 1, 0)

        # Enumerate subformulas near mz_child within 0.03 Da to locate a genuine competing subformula
        cnt_p, f_p, m_p, _, _, _ = top_m_subformulas_f64(
            pre_c, np.array([mz_child]), np.array([0.03]), np.array([mz_child]), 1, max_m=5
        )
        # Pick another subformula of pre_c distinct from chain_child
        alt_idx = None
        for r in range(int(cnt_p[0])):
            if not np.array_equal(f_p[0, r], chain_child):
                alt_idx = r
                break
        self.assertIsNotNone(alt_idx)
        alt_f = f_p[0, alt_idx]
        alt_mz = float(m_p[0, alt_idx])
        # Place observed peak 1 0.2 mDa closer to alt_mz than mz_child, while both are within tol_1
        mid_mz = 0.5 * (mz_child + alt_mz)
        obs_mz_1 = mid_mz + (0.0001 if alt_mz > mz_child else -0.0001)
        tol_1 = abs(obs_mz_1 - mz_child) + 0.002

        # Ensure alt_f is NOT connected to anchor via common loss and is NOT in DB,
        # while H2O IS in common_loss_keys and chain_child/anchor are in DB.
        bm, bf, bi, hm, hf, hi = _mini_db(['H2O', 'C10H14O4', 'C10H12O3'])
        cl_k, cl_w = _build_common_key_table(np.stack([_farr('H2O')], axis=0), np.array([1.0], dtype=np.float32))
        cf_k, cf_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)

        # Also include decoy precursor candidates (no O) that cannot explain O-rich peaks to test Pool-IDF
        decoy_n = _farr('C12H24N6')
        decoy_c = _farr('C12H25N6')
        decoy2_n = _farr('C14H24N4')
        decoy2_c = _farr('C14H25N4')

        pmzs = np.array([obs_mz_1, mz_anchor], dtype=np.float64)
        pints = np.array([80.0, 100.0], dtype=np.float64)
        # Use Da tolerance large enough to cover both alt_mz and mz_child
        feats, bfrags, bfound, _ = compute_ms2_evidence_fast_v4(
            np.stack([pre_n, decoy_n, decoy2_n], axis=0),
            np.stack([pre_c, decoy_c, decoy2_c], axis=0),
            pmzs, pints, 2, 1, 1, _farr('H'), False, tol_1,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            cand_db=np.array([1, 1, 1], dtype=np.int8), top_m=5,
        )
        self.assertTrue(bool(bfound[0, 0]))
        self.assertTrue(bool(bfound[0, 1]))
        # DAG must pick chain_child (r>0) over alt_f (r=0) on peak 0
        np.testing.assert_array_equal(bfrags[0, 0], chain_child)
        np.testing.assert_array_equal(bfrags[0, 1], anchor)
        self.assertGreater(float(feats[0, 48]), 0.0)  # dag_score_gain > 0
        self.assertGreater(float(feats[0, 49]), 0.0)  # dag_ambig_resolved_frac > 0
        self.assertGreater(float(feats[0, 50]), 0.0)  # dag_ambig_peak_frac > 0
        self.assertGreater(float(feats[0, 58]), 0.0)  # w_sub_cm_score > 0
        self.assertGreater(float(feats[0, 59]), 0.0)  # w_dag_cm_int_sup > 0
        self.assertGreater(float(feats[0, 28]), 0.0)  # idf_exp

    def test_dimer_monomer_aware_scoring_and_monomer_zero_invariant(self):
        bm, bf, bi, hm, hf, hi = _mini_db(['H2O', 'C10H14O3'])
        cl_k, cl_w = _build_common_key_table(np.stack([_farr('H2O')], axis=0), np.array([1.0], dtype=np.float32))
        cf_k, cf_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)

        m_neut = _farr('C10H14O3')
        for adduct_str, charge, net_str in (('[2M+H]+', 1, 'H'), ('[2M+Na]+', 1, 'Na'), ('[2M-H]-', -1, '')):
            net = _farr(net_str) if net_str else np.array([0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int16)
            dimer_ch = (2 * m_neut + net).astype(np.int16)
            mono_ion = (m_neut + net).astype(np.int16)
            sub_ion = mono_ion.copy()
            sub_ion[1] -= 2
            sub_ion[9] -= 1  # mono - H2O

            pmzs = np.array([
                calc_formula_mass(sub_ion, charge, 0),
                calc_formula_mass(mono_ion, charge, 0),
            ], dtype=np.float64)
            pints = np.array([40.0, 100.0], dtype=np.float64)

            feats, _, bfound, _ = compute_ms2_evidence_fast_v4(
                m_neut[None, :], dimer_ch[None, :], pmzs, pints, 2,
                charge, 2, net, True, 10.0,
                bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            )
            self.assertTrue(bool(bfound[0, 0]) and bool(bfound[0, 1]), adduct_str)
            self.assertEqual(float(feats[0, 62]), 1.0, adduct_str)              # dimer_mono_match_flag
            self.assertGreater(float(feats[0, 63]), 0.5, adduct_str)            # dimer_mono_int_frac
            self.assertAlmostEqual(float(feats[0, 64]), 1.0, places=5, msg=adduct_str)  # dimer_submono_int_frac
            self.assertEqual(float(feats[0, 65]), 0.0, adduct_str)              # dimer_supermono_int_frac
            self.assertGreater(float(feats[0, 66]), 0.5, adduct_str)            # dimer_mono_dag_sup

            # Isobaric M'=2M with adduct_m == 1 must return exact 0.0 on all 5 dimer cols
            m_double = (2 * m_neut).astype(np.int16)
            feats_m1, _, _, _ = compute_ms2_evidence_fast_v4(
                m_double[None, :], dimer_ch[None, :], pmzs, pints, 2,
                charge, 1, net, True, 10.0,
                bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            )
            np.testing.assert_array_equal(feats_m1[0, 62:67], np.zeros(5, dtype=np.float32))

        # Supermonomer fragment test (> mono_ion)
        net_h = _farr('H')
        dimer_h = (2 * m_neut + net_h).astype(np.int16)
        super_ion = (m_neut + _farr('C3H5O')).astype(np.int16)
        feats_sup, _, bfd_sup, _ = compute_ms2_evidence_fast_v4(
            m_neut[None, :], dimer_h[None, :],
            np.array([calc_formula_mass(super_ion, 1, 0)]), np.array([100.0]), 1,
            1, 2, net_h, True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        self.assertTrue(bool(bfd_sup[0, 0]))
        self.assertEqual(float(feats_sup[0, 62]), 0.0)
        self.assertEqual(float(feats_sup[0, 64]), 0.0)
        self.assertAlmostEqual(float(feats_sup[0, 65]), 1.0, places=5)

    def test_1da_isolation_invariant_13c_leakage_and_full_window_isotope_ll(self):
        bm, bf, bi, hm, hf, hi = _mini_db(['C10H11ClO2', 'C12H15NO2'])
        cl_k, cl_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)
        cf_k, cf_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)

        # Cl-containing vs non-Cl decoy of nearly identical mass (C10H12ClO2+ vs C10H15NO3? No, exact fragment test)
        cl_frag = _farr('C10H12ClO2')
        cl_pre_n = _farr('C12H14ClNO3')
        cl_pre_c = _farr('C12H15ClNO3')
        br_frag = _farr('C8H9BrO')
        br_pre_n = _farr('C10H11BrO2')
        br_pre_c = _farr('C10H12BrO2')
        s_frag = _farr('C8H9O2S')
        s_pre_n = _farr('C10H11O3S')
        s_pre_c = _farr('C10H12O3S')
        # Non-halogen CHO candidate matching cl_frag mass within 10 ppm (let's craft isobaric CHNO)
        # C10H12ClO2 (199.05258) vs C13H11O2 (199.0759) -> use same m/z peak with Cl vs non-Cl cand
        decoy_n = _farr('C12H14ClNO3')  # placeholder, we'll compare directly with C13H11O2 on C13H11O2+Cl?
        # Better: C9H11ClO2 (186.04476) vs C10H14O3+ -> let's test Cl vs non-Cl separately and together!
        # Exact isobar within 0.002 Da: C7H7ClNO+ (156.02107) vs C10H6NO+ (156.044) - use tol=0.03 Da
        f_cl = _farr('C7H7ClNO')
        f_no = _farr('C10H6NO')
        mz_cl = calc_formula_mass(f_cl, 1, 0)
        pre_cl_n = _farr('C9H9ClNO2'); pre_cl_c = _farr('C9H10ClNO2')
        pre_no_n = _farr('C12H8NO2'); pre_no_c = _farr('C12H9NO2')

        # Case A: ~1 Da isolation with spurious noise peaks far from isotope offsets
        kept_mzs = np.array([mz_cl], dtype=np.float64)
        kept_ints = np.array([100.0], dtype=np.float64)
        raw_mzs_1da = np.array([mz_cl - 1.37, mz_cl, mz_cl + 0.42, mz_cl + 1.55], dtype=np.float64)
        raw_ints_1da = np.array([5.0, 100.0, 4.0, 6.0], dtype=np.float64)
        obs_1da, win_1da = extract_ms2_peak_isotope_obs(
            kept_mzs, kept_ints, raw_mzs_1da, raw_ints_1da, mz_cl + 60.0, abs_charge=1, ppm=True, ms2_tol=10.0
        )
        self.assertEqual(win_1da, 0.0)
        np.testing.assert_array_equal(obs_1da, np.zeros((1, 7), dtype=np.float32))

        feats_1da, _, bfd_1da, _ = compute_ms2_evidence_fast_v4(
            np.stack([pre_cl_n, br_pre_n, s_pre_n], axis=0),
            np.stack([pre_cl_c, br_pre_c, s_pre_c], axis=0),
            np.array([mz_cl, calc_formula_mass(br_frag, 1, 0), calc_formula_mass(s_frag, 1, 0)]),
            np.array([100.0, 80.0, 60.0]),
            3, 1, 1, _farr('H'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            peak_iso_obs=np.zeros((3, 7), dtype=np.float32), ms2_iso_window_open=0.0,
        )
        self.assertTrue(bool(bfd_1da[0, 0]))
        np.testing.assert_array_equal(feats_1da[:, 67:74], np.zeros((3, 7), dtype=np.float32))

        # Case B: 1.5-2.0 Da isolation leaking 13C M+1 only (zero M+2 twin anywhere) -> ZERO M+2 penalty!
        dp_cl, sh_cl = calc_isotope_envelope_numba(f_cl)
        raw_mzs_13c = np.array([mz_cl, mz_cl + sh_cl[1]], dtype=np.float64)
        raw_ints_13c = np.array([100.0, 100.0 * dp_cl[1] / dp_cl[0]], dtype=np.float64)
        obs_13c, win_13c = extract_ms2_peak_isotope_obs(
            kept_mzs, kept_ints, raw_mzs_13c, raw_ints_13c, mz_cl + 60.0, abs_charge=1, ppm=True, ms2_tol=10.0
        )
        self.assertEqual(float(obs_13c[0, 0]), 1.0)
        self.assertEqual(float(obs_13c[0, 3]), 0.0)
        self.assertGreater(win_13c, 0.0)
        feats_13c, _, _, _ = compute_ms2_evidence_fast_v4(
            pre_cl_n[None, :], pre_cl_c[None, :],
            kept_mzs, kept_ints, 1, 1, 1, _farr('H'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            peak_iso_obs=obs_13c, ms2_iso_window_open=win_13c,
        )
        self.assertEqual(float(feats_13c[0, 68]), 0.0)  # ms2_iso_ll_cl37 == 0.0
        self.assertEqual(float(feats_13c[0, 69]), 0.0)  # ms2_iso_ll_br81 == 0.0
        self.assertEqual(float(feats_13c[0, 70]), 0.0)  # ms2_iso_ll_s34 == 0.0

        # Case C: Full-window 37Cl, 81Br, 34S discrimination vs non-halogen/non-S decoys
        for frag_f, prec_n, prec_c, iso_col in (
            (f_cl, pre_cl_n, pre_cl_c, 68),
            (br_frag, br_pre_n, br_pre_c, 69),
            (s_frag, s_pre_n, s_pre_c, 70),
        ):
            dp_e, sh_e = calc_isotope_envelope_numba(frag_f)
            mz_e = calc_formula_mass(frag_f, 1, 0)
            rm = np.array([mz_e, mz_e + sh_e[1], mz_e + sh_e[2]], dtype=np.float64)
            ri = np.array([100.0, 100.0 * dp_e[1] / dp_e[0], 100.0 * dp_e[2] / dp_e[0]], dtype=np.float64)
            obs_e, win_e = extract_ms2_peak_isotope_obs(
                np.array([mz_e]), np.array([100.0]), rm, ri, mz_e + 60.0, 1, True, 10.0
            )
            self.assertEqual(float(obs_e[0, 3]), 1.0)
            self.assertGreaterEqual(win_e, 0.99)
            # Non-Cl/Br/S decoy sharing C,H,O mass approx (use 0.05 Da tol with f_no-like composition)
            dec_f = _farr('C12H16O3')
            dec_n = _farr('C14H18O4')
            dec_c = _farr('C14H19O4')
            # Match peak at mz_e within 0.05 Da? Better: check same peak against f_no when mz_e == mz_cl
            feats_e, _, bfd_e, _ = compute_ms2_evidence_fast_v4(
                prec_n[None, :], prec_c[None, :],
                np.array([mz_e]), np.array([100.0]), 1, 1, 1, _farr('H'), True, 10.0,
                bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
                peak_iso_obs=obs_e, ms2_iso_window_open=win_e,
            )
            self.assertTrue(bool(bfd_e[0, 0]))
            self.assertGreater(float(feats_e[0, iso_col]), 0.5)
            self.assertGreater(float(feats_e[0, 71]), 0.5)  # ms2_iso_ll_total
            self.assertAlmostEqual(float(feats_e[0, 72]), 1.0, places=5)

            # Decoy lacking Cl/Br/S evaluated on a synthetic Cl-twin peak via obs_e
            f_dec, _, _, _ = compute_ms2_evidence_fast_v4(
                dec_n[None, :], dec_c[None, :],
                np.array([calc_formula_mass(dec_f, 1, 0)]), np.array([100.0]), 1,
                1, 1, _farr('H'), True, 10.0,
                bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
                peak_iso_obs=obs_e, ms2_iso_window_open=win_e,
            )
            self.assertLess(float(f_dec[0, iso_col]), 0.0)
            self.assertLess(float(f_dec[0, 71]), float(feats_e[0, 71]))

        # Case D: m2_window_proven == True (another peak has M+2 twin), missing M+2 on intense Cl peak penalized
        obs_proven = np.zeros((2, 7), dtype=np.float32)
        obs_proven[0, 3] = 1.0
        obs_proven[0, 4] = 0.32
        obs_proven[0, 6] = 1.0
        # Peak 1 is intense (irel=1.0) Cl fragment with NO M+2 twin!
        feats_miss, _, _, _ = compute_ms2_evidence_fast_v4(
            pre_cl_n[None, :], pre_cl_c[None, :],
            np.array([calc_formula_mass(_farr('C2H4O'), 1, 0), mz_cl]),
            np.array([10.0, 100.0]), 2, 1, 1, _farr('H'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            peak_iso_obs=obs_proven, ms2_iso_window_open=1.0,
        )
        self.assertLess(float(feats_miss[0, 68]), 0.0)

    def test_multicharge_dbe_minus_half_determinism_and_nogil_threads(self):
        bm, bf, bi, hm, hf, hi = _mini_db(['H2O', 'C2H7NO3S'])
        cl_k, cl_w = _build_common_key_table(np.stack([_farr('H2O')], axis=0), np.array([1.0], dtype=np.float32))
        cf_k, cf_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)

        # [M+2H]2+ with z=1 (> prec_mz) and z=2 fragments + dbe=-0.5 fragment C2H8NO3S+
        pre_n = _farr('C20H32N4O6S')
        pre_c = _farr('C20H34N4O6S')
        f_z1 = _farr('C2H8NO3S')   # dbe = -0.5, z = +1
        f_z2 = _farr('C18H28N4O5S')  # z = +2
        pmzs = np.array([calc_formula_mass(f_z1, 1, 0), calc_formula_mass(f_z2, 2, 0)], dtype=np.float64)
        pints = np.array([40.0, 60.0], dtype=np.float64)

        f1, bf1, bfd1, bc1 = compute_ms2_evidence_fast_v4(
            pre_n[None, :], pre_c[None, :], pmzs, pints, 2,
            2, 1, _farr('H2'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        f2, bf2, bfd2, bc2 = compute_ms2_evidence_fast_v4(
            pre_n[None, :], pre_c[None, :], pmzs, pints, 2,
            2, 1, _farr('H2'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(bf1, bf2)
        np.testing.assert_array_equal(bfd1, bfd2)
        np.testing.assert_array_equal(bc1, bc2)
        self.assertTrue(np.all(np.isfinite(f1)))
        self.assertEqual(int(bc1[0, 0]), 1)
        self.assertEqual(int(bc1[0, 1]), 2)
        self.assertAlmostEqual(float(f1[0, 60]), 0.60, places=5)  # multicharge_frag_zgt1_int_frac
        self.assertAlmostEqual(float(f1[0, 61]), 0.40, places=5)  # dbe_minus_half_int_frac

        # Warm-up & 8-thread nogil concurrency smoke test
        rng = np.random.default_rng(123)
        pre_big = _farr('C30H54N4O10S')
        t_big = np.linspace(120.0, 580.0, 24, dtype=np.float64) + rng.normal(0.0, 1e-4, 24)
        tol_big = t_big * 1e-5
        top_m_subformulas_f64(pre_big, t_big, tol_big, t_big, 1, max_m=5)

        def _worker(_idx):
            c_out, _, _, _, _, _ = top_m_subformulas_f64(pre_big, t_big, tol_big, t_big, 1, max_m=5)
            fv_out, _, _, _ = compute_ms2_evidence_fast_v4(
                pre_n[None, :], pre_c[None, :], pmzs, pints, 2,
                2, 1, _farr('H2'), True, 10.0,
                bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
            )
            return int(c_out.sum()), float(fv_out.sum())

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_worker, range(8)))
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(results), 8)
        self.assertEqual(len(set(results)), 1)
        self.assertLess(elapsed, 10.0)

    def test_rad_frac_z_ge_2_even_electron_and_radical(self):
        bm, bf, bi, hm, hf, hi = _mini_db(['H2O'])
        cl_k, cl_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)
        cf_k, cf_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)

        pre_n = _farr('C20H32N4O6S')
        pre_c = _farr('C20H34N4O6S')
        even_z2 = _farr('C18H28N4O5S')  # [C18H26N4O5S+2H]2+, dbe = 7.0, z = +2 -> even-electron
        rad_z2 = _farr('C18H27N4O5S')   # [C18H25N4O5S+2H]2+., dbe = 7.5, z = +2 -> radical

        f_even, _, bfd_e, bc_e = compute_ms2_evidence_fast_v4(
            pre_n[None, :], pre_c[None, :],
            np.array([calc_formula_mass(even_z2, 2, 0)], dtype=np.float64),
            np.array([100.0], dtype=np.float64),
            1, 2, 1, _farr('H2'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        self.assertTrue(bool(bfd_e[0, 0]))
        self.assertEqual(int(bc_e[0, 0]), 2)
        self.assertEqual(float(f_even[0, 16]), 0.0)  # rad_frac == 0.0

        f_rad, _, bfd_r, bc_r = compute_ms2_evidence_fast_v4(
            pre_n[None, :], pre_c[None, :],
            np.array([calc_formula_mass(rad_z2, 2, 0)], dtype=np.float64),
            np.array([100.0], dtype=np.float64),
            1, 2, 1, _farr('H2'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        self.assertTrue(bool(bfd_r[0, 0]))
        self.assertEqual(int(bc_r[0, 0]), 2)
        self.assertEqual(float(f_rad[0, 16]), 1.0)  # rad_frac == 1.0

    def test_edge_guards_nan_kept_mzs_nvalid_clamp_and_single_subformula_defs(self):
        # 1. Single-definition AST check on msbuddy/_subformula.py
        sub_path = Path(__file__).resolve().parent.parent / 'msbuddy' / '_subformula.py'
        tree = ast.parse(sub_path.read_text(encoding='utf-8'))
        top_defs = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(
            top_defs,
            ['_valid', '_earlier', 'closest_subformulas', 'closest_subformulas_f64', '_valid_v21', 'top_m_subformulas_f64'],
        )
        self.assertEqual(len(top_defs), len(set(top_defs)))

        # 2. NaN in kept_mzs must be safely skipped by extract_ms2_peak_isotope_obs
        f_cl = _farr('C7H7ClNO')
        mz_cl = calc_formula_mass(f_cl, 1, 0)
        dp, sh = calc_isotope_envelope_numba(f_cl)
        kept_mzs = np.array([np.nan, mz_cl], dtype=np.float64)
        kept_ints = np.array([50.0, 100.0], dtype=np.float64)
        raw_mzs = np.array([mz_cl, mz_cl + sh[1], mz_cl + sh[2]], dtype=np.float64)
        raw_ints = np.array([100.0, 100.0 * dp[1] / dp[0], 100.0 * dp[2] / dp[0]], dtype=np.float64)
        obs, win_open = extract_ms2_peak_isotope_obs(
            kept_mzs, kept_ints, raw_mzs, raw_ints, mz_cl + 60.0, abs_charge=1, ppm=True, ms2_tol=10.0
        )
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(np.isfinite(win_open))
        np.testing.assert_array_equal(obs[0], np.zeros(7, dtype=np.float32))
        self.assertEqual(float(obs[1, 3]), 1.0)

        # 3. n_valid_peaks > len(peak_mzs) must be safely clamped in compute_ms2_evidence_fast_v4
        bm, bf, bi, hm, hf, hi = _mini_db(['H2O'])
        cl_k, cl_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)
        cf_k, cf_w = _build_common_key_table(np.empty((0, 12), dtype=np.int16), None)
        pre_n = _farr('C9H9ClNO2')[None, :]
        pre_c = _farr('C9H10ClNO2')[None, :]
        feats, bfrags, bfound, bqs = compute_ms2_evidence_fast_v4(
            pre_n, pre_c, np.array([mz_cl], dtype=np.float64), np.array([100.0], dtype=np.float64),
            99, 1, 1, _farr('H'), True, 10.0,
            bm, bf, bi, hm, hf, hi, cl_k, cl_w, cf_k, cf_w,
        )
        self.assertEqual(bfrags.shape, (1, 1, 12))
        self.assertEqual(bfound.shape, (1, 1))
        self.assertEqual(bqs.shape, (1, 1))
        self.assertEqual(float(feats[0, 21]), 1.0)
        self.assertTrue(bool(bfound[0, 0]))

    def test_large_non_halogen_c50_13c2_rejection(self):
        # C50H81O10+ has theoretical 13C2 M+2 ratio ~0.171; must NOT be mislabeled 81Br at 15 ppm
        c50 = _farr('C50H81O10')
        mz50 = calc_formula_mass(c50, 1, 0)
        dp, sh = calc_isotope_envelope_numba(c50)
        self.assertGreater(float(dp[2] / dp[0]), 0.15)
        raw_mzs = np.array([mz50, mz50 + sh[1], mz50 + sh[2]], dtype=np.float64)
        raw_ints = np.array([100.0, 100.0 * dp[1] / dp[0], 100.0 * dp[2] / dp[0]], dtype=np.float64)
        obs, _ = extract_ms2_peak_isotope_obs(
            np.array([mz50], dtype=np.float64), np.array([100.0], dtype=np.float64),
            raw_mzs, raw_ints, mz50 + 50.0, abs_charge=1, ppm=True, ms2_tol=15.0,
        )
        self.assertEqual(float(obs[0, 0]), 1.0)  # M+1 13C detected
        self.assertEqual(float(obs[0, 3]), 0.0)  # M+2 13C2 rejected (not 81Br)
        self.assertEqual(float(obs[0, 6]), 0.0)  # m2_kind == 0.0


if __name__ == '__main__':
    unittest.main()
