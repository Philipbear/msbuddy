"""Tier 5 white-box adversarial and bug-remediation regression tests (T5-01 through T5-18)."""

import math
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import msbuddy.load as msb_load
import msbuddy.main_cmd as msb_main_cmd
from msbuddy import (
    MetaFeature,
    Msbuddy,
    MsbuddyConfig,
    Spectrum,
    assign_subformula,
    estimate_batch_fdr,
)
from msbuddy._calibration import feature_context
from msbuddy._fast_db import build_query_meta_60
from msbuddy._v2_engine import build_ms2_cal_context, calibrated_ms2_log_odds
from msbuddy.base import Adduct, CandidateFormula, Formula, pool_ms2_spectra
from msbuddy.cand import assign_subformula_cand_form
from msbuddy.load import load_mgf
from tests.e2e import helpers


class TestTier5BugRemediation(unittest.TestCase):
    """T5-01 through T5-08: regression tests for all 6 confirmed white-box bugs."""

    def test_t5_01_adduct_auto_write_details_mz_error_ppm(self):
        """T5-01: write_details=True with adduct='auto' computes mz_error_ppm per cf.adduct."""
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        features = [
            helpers.make_feature(
                "auto_na",
                "C8H10N4O2",
                adduct_str="[M+Na]+",
                adduct_param="auto",
                charge=1,
                ms1_isotopes=True,
                fragments=[("C6H7N3ONa", 1, 100.0), ("C5H6N3Na", 1, 60.0)],
            ),
            helpers.make_feature(
                "auto_dimer",
                "C8H10N4O2",
                adduct_str="[2M+H]+",
                adduct_param="auto",
                charge=1,
                ms1_isotopes=True,
                fragments=[("C8H11N4O2", 1, 100.0), ("C6H8N3O", 1, 55.0)],
            ),
            helpers.make_feature(
                "auto_cl",
                "C8H10N4O2",
                adduct_str="[M+Cl]-",
                adduct_param="auto",
                charge=-1,
                ms1_isotopes=True,
                fragments=[("C8H9N4O2", -1, 100.0), ("Cl", -1, 50.0)],
            ),
        ]
        buddy.add_data(features)

        expected_cols = [
            "rank",
            "formula",
            "ms1_isotope_similarity",
            "mz_error_ppm",
            "explained_ms2_peak",
            "total_valid_ms2_peak",
            "estimated_prob",
            "normalized_estimated_prob",
            "estimated_fdr",
            "posterior_error_probability",
            "ms2_explanation_idx",
            "ms2_explanation",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            buddy.annotate_formula_cmd(out_dir, write_details=True)
            summary_rows = helpers.parse_summary_tsv(out_dir / "msbuddy_result_summary.tsv")
            self.assertEqual(len(summary_rows), 3)

            for ident in ("auto_na", "auto_dimer", "auto_cl"):
                det_dir = helpers.find_detail_dir(out_dir, ident)
                rows = helpers.parse_formula_results_tsv(det_dir / "formula_results.tsv")
                self.assertGreater(len(rows), 1)
                self.assertEqual(list(rows[0].keys()), expected_cols)
                for row in rows:
                    err_ppm = abs(float(row["mz_error_ppm"]))
                    self.assertLessEqual(
                        err_ppm,
                        10.0,
                        f"{ident} rank={row['rank']} formula={row['formula']} had mz_error_ppm={row['mz_error_ppm']}",
                    )

    def test_t5_02_ms1_v2_single_hypothesis_adduct_auto(self):
        """T5-02: MS1-only / mass-only adduct='auto' updates mf.adduct even when len(hyps) == 1."""
        buddy = Msbuddy(helpers.make_config(ppm=True, ms1_tol=0.5, ms2_tol=1.0, halogen=False))
        mf_c10 = MetaFeature(
            "single_c10",
            helpers.calc_ion_mz("C10H16N2O3S", "[M+Na]+"),
            1,
            adduct="auto",
            ms2=None,
        )
        mf_c3 = MetaFeature(
            "single_c3",
            helpers.calc_ion_mz("C3H7NO2", "[M+Na]+"),
            1,
            adduct="auto",
            ms2=None,
        )
        buddy.add_data([mf_c10, mf_c3])
        buddy.annotate_formula()
        summary = buddy.get_summary()

        for idx, mf in enumerate((mf_c10, mf_c3)):
            self.assertTrue(mf.candidate_formula_list)
            top1 = mf.candidate_formula_list[0]
            self.assertEqual(top1.adduct.string, "[M+Na]+")
            self.assertEqual(mf.adduct.string, "[M+Na]+")
            self.assertEqual(summary[idx]["adduct"], "[M+Na]+")

    def test_t5_03_targeted_subformula_db_low_op_fallback_and_non_db_guard(self):
        """T5-03: Targeted >50k fallback allows O<2P iff db_existed=True, blocking non-DB O<2P."""
        pmz_db = helpers.calc_ion_mz("C8H25N7O2P2S2", "[M+H]+")
        frag_mz = helpers.calc_exact_mass("C2H13N7O2P2S2", 1)

        # Direct unit check of assign_subformula_cand_form on >50000 Cartesian product
        pre_neutral = Formula.from_string("C8H25N7O2P2S2", 0)
        pre_charged = Formula.from_string("C8H26N7O2P2S2", 1)
        prod_count = 1
        for cnt in pre_charged.array:
            prod_count *= int(cnt) + 1
        self.assertGreater(prod_count, 50000)

        mf_db = MetaFeature("low_op_db", pmz_db, 1, adduct="[M+H]+", ms2=Spectrum([frag_mz], [100.0]))
        mf_db.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
        mf_db.candidate_formula_list = [
            CandidateFormula(formula=pre_neutral, charged_formula=pre_charged, db_existed=True)
        ]
        assign_subformula_cand_form(mf_db, True, 10.0)
        exp_db = mf_db.candidate_formula_list[0].ms2_raw_explanation
        self.assertIsNotNone(exp_db)
        self.assertEqual(len(exp_db), 1)
        self.assertEqual(str(exp_db.explanation_list[0]), "C2H13N7O2P2S2")

        # Negative control on the same >50k formula with db_existed=False
        mf_non_db = MetaFeature("low_op_nondb", pmz_db, 1, adduct="[M+H]+", ms2=Spectrum([frag_mz], [100.0]))
        mf_non_db.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
        mf_non_db.candidate_formula_list = [
            CandidateFormula(formula=pre_neutral, charged_formula=pre_charged, db_existed=False)
        ]
        assign_subformula_cand_form(mf_non_db, True, 10.0)
        self.assertIsNone(mf_non_db.candidate_formula_list[0].ms2_raw_explanation)

        # Additional non-DB negative control: C31H41O2P3 (O=2 < 2*P=6, prod > 50k)
        non_db_neutral = Formula.from_string("C31H41O2P3", 0)
        non_db_charged = Formula.from_string("C31H42O2P3", 1)
        non_db_frag_mz = helpers.calc_exact_mass("C25H37O2P3", 1)
        mf_non_db2 = MetaFeature(
            "non_db_p3",
            helpers.calc_ion_mz("C31H41O2P3", "[M+H]+"),
            1,
            adduct="[M+H]+",
            ms2=Spectrum([non_db_frag_mz], [100.0]),
        )
        mf_non_db2.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
        mf_non_db2.candidate_formula_list = [
            CandidateFormula(formula=non_db_neutral, charged_formula=non_db_charged, db_existed=False)
        ]
        assign_subformula_cand_form(mf_non_db2, True, 10.0)
        self.assertIsNone(mf_non_db2.candidate_formula_list[0].ms2_raw_explanation)

        # Full use_spectral=False pipeline with max_candidates=200
        buddy_leg = Msbuddy(helpers.make_config(ms_instr="orbitrap", use_spectral=False, max_candidates=200))
        mf_full = helpers.make_feature(
            "low_op_full",
            "C8H25N7O2P2S2",
            "[M+H]+",
            ms1_isotopes=True,
            fragments=[("C2H13N7O2P2S2", 1, 100.0)],
        )
        buddy_leg.add_data(mf_full)
        buddy_leg.annotate_formula()
        hits = [cf for cf in mf_full.candidate_formula_list if str(cf.formula) == "C8H25N7O2P2S2"]
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0].db_existed)
        self.assertIsNotNone(hits[0].ms2_raw_explanation)
        self.assertEqual(len(hits[0].ms2_raw_explanation), 1)
        self.assertEqual(str(hits[0].ms2_raw_explanation.explanation_list[0]), "C2H13N7O2P2S2")

    def test_t5_04_duplicate_mz_and_dense_spectrum_raw_idx_map(self):
        """T5-04: raw_idx_map resolves duplicate-m/z trace vs intense peaks and >64-peak spectra."""
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        f1 = helpers.calc_exact_mass("C6H8N3O", 1)
        f2 = helpers.calc_exact_mass("C5H8N3", 1)
        pmz = helpers.calc_ion_mz("C8H10N4O2", "[M+H]+")

        dup_spec = Spectrum([f1, f1, f2], [0.01, 100.0, 60.0])
        mf_dup = MetaFeature("dup_mz", pmz, 1, adduct="[M+H]+", ms2=dup_spec)

        # >64 peaks: 3 true fragments + 72 weak/moderate background peaks below pmz - 0.5
        rng = np.random.default_rng(42)
        bg_mzs = np.linspace(55.1234, pmz - 1.8, 72)
        bg_ints = rng.uniform(0.2, 8.0, size=72)
        true_mzs = [
            helpers.calc_exact_mass("C6H8N3O", 1),
            helpers.calc_exact_mass("C5H7N3", 1),
            helpers.calc_exact_mass("C7H10N4O", 1),
        ]
        true_ints = [100.0, 75.0, 50.0]
        dense_spec = Spectrum(np.concatenate([bg_mzs, true_mzs]), np.concatenate([bg_ints, true_ints]))
        self.assertEqual(len(dense_spec), 75)
        mf_dense = helpers.make_feature("dense_75", "C8H10N4O2", "[M+H]+", ms1_isotopes=True)
        mf_dense.ms2_raw = dense_spec
        mf_dense.ms2_spectra = [dense_spec]
        mf_dense.ms2_ce_list = [None]

        buddy.add_data([mf_dup, mf_dense])
        buddy.annotate_formula()

        top_dup = mf_dup.candidate_formula_list[0]
        self.assertEqual(str(top_dup.formula), "C8H10N4O2")
        exp_dup = top_dup.ms2_raw_explanation
        self.assertIsNotNone(exp_dup)
        self.assertEqual(len(exp_dup), 2)
        kept_ints = mf_dup.ms2_raw.int_array[exp_dup.idx_array]
        self.assertTrue(np.all(kept_ints >= 50.0), f"Mapped to trace peak: ints={kept_ints}")
        self.assertAlmostEqual(float(np.sum(kept_ints)), 160.0, places=3)
        ctx = feature_context(mf_dup, np.array([1.0] * len(mf_dup.candidate_formula_list)))
        self.assertGreaterEqual(float(ctx[4]), 0.99)

        top_dense = mf_dense.candidate_formula_list[0]
        self.assertEqual(str(top_dense.formula), "C8H10N4O2")
        exp_dense = top_dense.ms2_raw_explanation
        self.assertIsNotNone(exp_dense)
        self.assertGreaterEqual(len(exp_dense), 3)
        for idx, frag in zip(exp_dense.idx_array, exp_dense.explanation_list):
            obs_mz = float(mf_dense.ms2_raw.mz_array[int(idx)])
            obs_int = float(mf_dense.ms2_raw.int_array[int(idx)])
            self.assertTrue(math.isfinite(obs_mz) and obs_mz > 0.0)
            self.assertTrue(math.isfinite(obs_int) and obs_int > 0.0)
            tol_da = obs_mz * 10.0 * 1e-6
            self.assertLessEqual(abs(obs_mz - float(frag.mass)), tol_da + 1e-5)

    def test_t5_05_spectrum_float32_overflow_no_runtime_warning(self):
        """T5-05: Extreme values >=1e39 in Spectrum emit zero RuntimeWarnings and run cleanly."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s1 = Spectrum([50.0, 80.0], [1e39, 100.0])
            s2 = Spectrum([1e39, 80.0], [100.0, 100.0])
            pmz = helpers.calc_ion_mz("C8H10N4O2", "[M+H]+")
            mf = MetaFeature("extreme_1e39", pmz, 1, adduct="[M+H]+", ms1=s1, ms2=s2)
            buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
            buddy.add_data(mf)
            buddy.annotate_formula()

        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])
        self.assertTrue(np.isinf(s1.int_array[0]))
        self.assertTrue(np.isinf(s2.mz_array[1]))
        self.assertTrue(mf.candidate_formula_list)
        self.assertTrue(math.isfinite(mf.candidate_formula_list[0].estimated_prob))

    def test_t5_06_build_query_meta_60_nonfinite_and_nonpositive_precursor_mz(self):
        """T5-06: build_query_meta_60 handles nan/inf/-inf/0/-10 precursor_mz with finite output."""
        mzs = np.array([100.0, 138.066], dtype=np.float64)
        ints = np.array([50.0, 100.0], dtype=np.float64)
        net_arr = np.zeros(12, dtype=np.float32)
        net_arr[1] = 1.0
        for bad_pmz in (float("nan"), float("inf"), float("-inf"), 0.0, -10.0):
            meta = build_query_meta_60(mzs, ints, bad_pmz, net_arr, 1, 1, 1.007276)
            self.assertEqual(meta.shape, (60,))
            self.assertTrue(np.all(np.isfinite(meta)), f"Non-finite meta for precursor_mz={bad_pmz}")

    def test_t5_07_metafeature_rejects_bool_charge(self):
        """T5-07: MetaFeature rejects Python bool and numpy.bool_ charge values."""
        for bool_charge in (True, False, np.bool_(True), np.bool_(False)):
            with self.assertRaises(ValueError):
                MetaFeature("bool_charge", 200.0, bool_charge)

    def test_t5_08_load_mgf_malformed_charge_pepmass_eof(self):
        """T5-08: load_mgf parses CHARGE=+/-/empty, rejects invalid CHARGE & empty PEPMASS, handles EOF."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            good_mgf = root / "charges.mgf"
            good_mgf.write_text(
                "\n".join([
                    "BEGIN IONS",
                    "TITLE=bare_plus",
                    "PEPMASS=195.0877",
                    "CHARGE=+",
                    "138.066 100.0",
                    "END IONS",
                    "",
                    "BEGIN IONS",
                    "TITLE=bare_minus",
                    "PEPMASS=193.0731",
                    "CHARGE=-",
                    "136.050 100.0",
                    "END IONS",
                    "",
                    "BEGIN IONS",
                    "TITLE=empty_charge",
                    "PEPMASS=195.0877",
                    "CHARGE=",
                    "IONMODE=NEGATIVE",
                    "138.066 100.0",
                    "END IONS",
                ]) + "\n",
                encoding="utf-8",
            )
            feats = load_mgf(str(good_mgf))
            self.assertEqual(len(feats), 3)
            self.assertEqual(feats[0].adduct.charge, 1)
            self.assertEqual(feats[1].adduct.charge, -1)
            self.assertEqual(feats[2].adduct.charge, -1)

            bad_charge_mgf = root / "bad_charge.mgf"
            bad_charge_mgf.write_text(
                "BEGIN IONS\nTITLE=bad_q\nPEPMASS=195.0877\nCHARGE=abc\n138.066 100.0\nEND IONS\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_mgf(str(bad_charge_mgf))

            bad_pepmass_mgf = root / "empty_pepmass.mgf"
            bad_pepmass_mgf.write_text(
                "BEGIN IONS\nTITLE=empty_pm\nPEPMASS=\nCHARGE=1+\n138.066 100.0\nEND IONS\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_mgf(str(bad_pepmass_mgf))

            empty_mgf = root / "empty.mgf"
            empty_mgf.write_text("", encoding="utf-8")
            self.assertEqual(load_mgf(str(empty_mgf)), [])

            unclosed_mgf = root / "unclosed.mgf"
            unclosed_mgf.write_text(
                "BEGIN IONS\nTITLE=unclosed\nPEPMASS=195.0877\nCHARGE=1+\n138.066 100.0\n",
                encoding="utf-8",
            )
            self.assertEqual(load_mgf(str(unclosed_mgf)), [])


class TestTier5AdversarialCoverage(unittest.TestCase):
    """T5-09 through T5-18: adversarial coverage across dimers, |z|>=2, pooling, FDR, CLI, and boundary guards."""

    def test_t5_09_dimer_trimer_and_adduct_auto_cross_adduct(self):
        """T5-09: Multimer adducts [2M+2H]2+, [3M+H]+, [2M+HCOO]-, [2M-2H2O+H]+, and auto [2M+Na]+."""
        self.assertEqual(Adduct("[2M+2H]2+", True).m, 2)
        self.assertEqual(Adduct("[2M+2H]2+", True).charge, 2)
        self.assertEqual(Adduct("[3M+H]+", True).m, 3)
        self.assertEqual(Adduct("[2M+HCOO]-", False).m, 2)
        self.assertEqual(Adduct("[2M-2H2O+H]+", True).m, 2)

        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        f_d22 = helpers.make_feature(
            "dimer_2m2h",
            "C8H10N4O2",
            adduct_str="[2M+2H]2+",
            charge=2,
            fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 50.0)],
        )
        f_t31 = helpers.make_feature(
            "trimer_3mh",
            "C8H10N4O2",
            adduct_str="[3M+H]+",
            charge=1,
            fragments=[("C8H11N4O2", 1, 100.0), ("C6H8N3O", 1, 50.0)],
        )
        f_d2f = helpers.make_feature(
            "dimer_hcoo",
            "C12H22O11",
            adduct_str="[2M+HCOO]-",
            charge=-1,
            fragments=[("C12H21O11", -1, 100.0), ("C6H9O5", -1, 40.0)],
        )
        f_d2w = helpers.make_feature(
            "dimer_loss",
            "C24H40O5",
            adduct_str="[2M-2H2O+H]+",
            charge=1,
            fragments=[("C24H39O4", 1, 100.0), ("C24H37O3", 1, 60.0)],
        )
        f_auto_2na = helpers.make_feature(
            "auto_2m_na",
            "C8H10N4O2",
            adduct_str="[2M+Na]+",
            adduct_param="auto",
            charge=1,
            fragments=[("C8H10N4O2Na", 1, 100.0), ("C6H7N3ONa", 1, 50.0)],
        )
        buddy.add_data([f_d22, f_t31, f_d2f, f_d2w, f_auto_2na])
        buddy.annotate_formula()

        self.assertEqual(str(f_d22.candidate_formula_list[0].formula), "C8H10N4O2")
        self.assertEqual(str(f_t31.candidate_formula_list[0].formula), "C8H10N4O2")
        self.assertEqual(str(f_d2f.candidate_formula_list[0].formula), "C12H22O11")
        self.assertEqual(str(f_d2w.candidate_formula_list[0].formula), "C24H40O5")

        top_auto = f_auto_2na.candidate_formula_list[0]
        self.assertEqual(f_auto_2na.adduct.string, top_auto.adduct.string)
        adduct_hits = [
            (str(cf.formula), cf.adduct.string) for cf in f_auto_2na.candidate_formula_list[:5]
        ]
        self.assertIn(("C8H10N4O2", "[2M+Na]+"), adduct_hits)

    def test_t5_10_multiply_charged_non_protonated_and_z3_adduct_auto(self):
        """T5-10: |z|>=2 non-protonated adducts & z=+-3 with adduct='auto'."""
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        f_hna = helpers.make_feature(
            "z2_hna_auto",
            "C20H24N2O2",
            adduct_str="[M+H+Na]2+",
            adduct_param="auto",
            charge=2,
            fragments=[("C10H12NO", 1, 100.0), ("C9H10N", 1, 50.0)],
        )
        f_2na = helpers.make_feature(
            "z2_2na",
            "C20H24N2O2",
            adduct_str="[M+2Na]2+",
            charge=2,
            fragments=[("C10H12NO", 1, 100.0), ("C9H10N", 1, 50.0)],
        )
        f_z3_pos = helpers.make_feature(
            "z3_pos_auto",
            "C24H30N6O4",
            adduct_str="[M+3H]3+",
            adduct_param="auto",
            charge=3,
            fragments=[("C12H16N3O2", 1, 100.0), ("C10H12NO", 1, 50.0)],
        )
        f_z3_neg = helpers.make_feature(
            "z3_neg_auto",
            "C24H30N6O12",
            adduct_str="[M-3H]3-",
            adduct_param="auto",
            charge=-3,
            fragments=[("C12H14N3O6", -1, 100.0), ("C8H8NO4", -1, 50.0)],
        )
        buddy.add_data([f_hna, f_2na, f_z3_pos, f_z3_neg])
        buddy.annotate_formula()

        expected = [
            (f_hna, "C20H24N2O2", "[M+H+Na]2+"),
            (f_2na, "C20H24N2O2", "[M+2Na]2+"),
            (f_z3_pos, "C24H30N6O4", "[M+3H]3+"),
            (f_z3_neg, "C24H30N6O12", "[M-3H]3-"),
        ]
        for mf, exp_formula, exp_adduct in expected:
            top1 = mf.candidate_formula_list[0]
            self.assertEqual(str(top1.formula), exp_formula)
            self.assertEqual(top1.adduct.string, exp_adduct)
            self.assertEqual(mf.adduct.string, exp_adduct)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 2)
            self.assertTrue(math.isfinite(top1.estimated_prob))

    def test_t5_11_multi_spectrum_pooling_corner_cases(self):
        """T5-11: Multi-spectrum pooling handles empty/nonfinite/z=2 scans and tol=0 Da."""
        pmz_caf = helpers.calc_ion_mz("C8H10N4O2", "[M+H]+")
        pmz_z2 = helpers.calc_ion_mz("C20H24N2O2", "[M+2H]2+")

        s_above = Spectrum([pmz_z2 * 2.0 + 10.0], [100.0])
        s_prec_z2 = Spectrum([pmz_z2, pmz_z2 + 1.003355], [100.0, 20.0])
        s_valid_z2 = Spectrum(
            [helpers.calc_exact_mass("C10H12NO", 1), helpers.calc_exact_mass("C9H10N", 1)],
            [100.0, 60.0],
        )

        mf_empty_list = MetaFeature("empty_list", pmz_caf, 1, ms2=[])
        mf_empty_specs = MetaFeature("empty_specs", pmz_caf, 1, ms2=[Spectrum([], []), Spectrum([], [])])
        mf_nonfin = MetaFeature(
            "nonfin_specs",
            pmz_caf,
            1,
            ms2=[Spectrum([float("nan")], [100.0]), Spectrum([100.0], [float("inf")])],
        )
        mf_single_wrap = MetaFeature(
            "single_wrap",
            pmz_caf,
            1,
            ms2=[Spectrum([helpers.calc_exact_mass("C6H8N3O", 1)], [100.0])],
        )
        mf_empty_plus_good = MetaFeature(
            "empty_plus_good",
            pmz_caf,
            1,
            ms2=[Spectrum([], []), Spectrum([helpers.calc_exact_mass("C6H8N3O", 1)], [100.0])],
        )
        mf_z2_mixed = MetaFeature(
            "z2_mixed_scans",
            pmz_z2,
            2,
            adduct="[M+2H]2+",
            ms2=[s_above, s_prec_z2, s_valid_z2],
        )

        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        buddy.add_data([
            mf_empty_list,
            mf_empty_specs,
            mf_nonfin,
            mf_single_wrap,
            mf_empty_plus_good,
            mf_z2_mixed,
        ])
        buddy.annotate_formula()

        for mf in (mf_empty_list, mf_empty_specs, mf_nonfin, mf_single_wrap, mf_empty_plus_good):
            self.assertEqual(str(mf.candidate_formula_list[0].formula), "C8H10N4O2")
            self.assertTrue(math.isfinite(mf.candidate_formula_list[0].estimated_prob))
        self.assertEqual(str(mf_z2_mixed.candidate_formula_list[0].formula), "C20H24N2O2")
        self.assertGreaterEqual(mf_z2_mixed.candidate_formula_list[0].estimated_prob, 0.90)

        pooled_zero_tol = pool_ms2_spectra([s_valid_z2, s_valid_z2], ppm=False, ms2_tol=0.0)
        self.assertEqual(len(pooled_zero_tol), 2)

    def test_t5_12_isolation_window_br_cl_s_and_da_mode(self):
        """T5-12: ~1 Da (ms2_isotopes=False) vs full window (True) in Da mode with Br+Cl and S."""
        buddy = Msbuddy(helpers.make_config(ppm=False, ms1_tol=0.005, ms2_tol=0.01))
        for ms2_iso in (False, True):
            f_brcl = helpers.make_feature(
                f"brcl_{ms2_iso}",
                "C8H6BrClO2",
                "[M-H]-",
                ms1_isotopes=True,
                fragments=[("C7H6BrCl", -1, 100.0), ("C7H5BrClO", -1, 50.0)],
                ms2_isotopes=ms2_iso,
            )
            f_brs = helpers.make_feature(
                f"brs_{ms2_iso}",
                "C16H19BrN2O3S",
                "[M+H]+",
                ms1_isotopes=True,
                fragments=[("C10H12BrNO2S", 1, 100.0), ("C6H8N", 1, 50.0)],
                ms2_isotopes=ms2_iso,
            )
            buddy.clear_data()
            buddy.add_data([f_brcl, f_brs])
            buddy.annotate_formula()

            self.assertEqual(str(f_brcl.candidate_formula_list[0].formula), "C8H6BrClO2")
            self.assertEqual(str(f_brs.candidate_formula_list[0].formula), "C16H19BrN2O3S")
            self.assertGreater(f_brcl.candidate_formula_list[0].estimated_prob, 0.70)
            self.assertGreater(f_brs.candidate_formula_list[0].estimated_prob, 0.70)

    def test_t5_13_cli_and_parallel_parity_mixed_batch(self):
        """T5-13: Serial vs parallel parity on mixed 8-query batch, plus --use-da, tof -p, and --csv."""
        def _build_mixed_batch():
            q_ms2 = helpers.make_feature(
                "m_ms2",
                "C8H10N4O2",
                "[M+H]+",
                ms1_isotopes=True,
                fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)],
            )
            q_ms1 = helpers.make_feature("m_ms1", "C10H16N2O3S", "[M+H]+", ms1_isotopes=True, fragments=None)
            q_mass = MetaFeature("m_mass", helpers.calc_ion_mz("C9H8O4", "[M-H]-"), -1, adduct="[M-H]-")
            q_z2 = helpers.make_feature(
                "m_z2",
                "C20H24N2O2",
                "[M+2H]2+",
                charge=2,
                fragments=[("C10H12NO", 1, 100.0), ("C9H10N", 1, 50.0)],
            )
            q_dimer = helpers.make_feature(
                "m_dimer",
                "C8H10N4O2",
                "[2M+Na]+",
                charge=1,
                fragments=[("C8H10N4O2Na", 1, 100.0), ("C6H7N3ONa", 1, 50.0)],
            )
            q_auto = helpers.make_feature(
                "m_auto",
                "C8H10N4O2",
                adduct_str="[M+Na]+",
                adduct_param="auto",
                charge=1,
                fragments=[("C6H7N3ONa", 1, 100.0), ("C5H6N3Na", 1, 50.0)],
            )
            s_ce10 = helpers.make_ms2_spectrum([("C6H8N3O", 1, 100.0)])
            s_ce40 = helpers.make_ms2_spectrum([("C5H7N3", 1, 90.0), ("C4H5N2", 1, 40.0)])
            q_pool = MetaFeature(
                "m_pool",
                helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
                1,
                adduct="[M+H]+",
                ms2=[s_ce10, s_ce40],
            )
            q_zero = MetaFeature("m_zero", 1234.9999, 1, adduct="[M+H]+", ms2=Spectrum([120.0], [100.0]))
            return [q_ms2, q_ms1, q_mass, q_z2, q_dimer, q_auto, q_pool, q_zero]

        for use_spectral in (True, False):
            b_ser = Msbuddy(MsbuddyConfig(ms_instr="orbitrap", parallel=False, batch_size=3, use_spectral=use_spectral))
            b_par = Msbuddy(MsbuddyConfig(ms_instr="orbitrap", parallel=True, n_cpu=2, batch_size=3, use_spectral=use_spectral))
            d_ser = _build_mixed_batch()
            d_par = _build_mixed_batch()
            b_ser.add_data(d_ser)
            b_par.add_data(d_par)
            b_ser.annotate_formula()
            b_par.annotate_formula()

            sum_ser = b_ser.get_summary()
            sum_par = b_par.get_summary()
            for r_s, r_p, mf_s, mf_p in zip(sum_ser, sum_par, b_ser.data, b_par.data):
                self.assertEqual(r_s["adduct"], r_p["adduct"])
                self.assertEqual(
                    [r_s[f"formula_rank_{k}"] for k in range(1, 6)],
                    [r_p[f"formula_rank_{k}"] for k in range(1, 6)],
                )
                if r_s["posterior_error_probability"] is not None:
                    self.assertLessEqual(abs(r_s["posterior_error_probability"] - r_p["posterior_error_probability"]), 1e-8)
                if r_s["batch_q_value"] is not None:
                    self.assertLessEqual(abs(r_s["batch_q_value"] - r_p["batch_q_value"]), 1e-8)
                if mf_s.candidate_formula_list:
                    self.assertLessEqual(
                        abs(mf_s.candidate_formula_list[0].estimated_prob - mf_p.candidate_formula_list[0].estimated_prob),
                        1e-8,
                    )

        # CLI --use-da and --ms-instr tof -p
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = helpers.write_mgf(
                root / "cli_mixed.mgf",
                [
                    {
                        "title": "caf_cli",
                        "pepmass": helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
                        "charge": "1+",
                        "mslevel": 2,
                        "peaks": helpers.make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 50.0)]),
                    }
                ],
            )
            out_da = root / "out_da"
            res_da = helpers.run_cli([
                "--mgf", str(mgf_path),
                "-o", str(out_da),
                "--use-da",
                "--ms1-tol", "0.005",
                "--ms2-tol", "0.01",
            ])
            self.assertEqual(res_da.returncode, 0, res_da.stderr)
            rows_da = helpers.parse_summary_tsv(out_da / "msbuddy_result_summary.tsv")
            self.assertEqual(rows_da[0]["formula_rank_1"], "C8H10N4O2")

            out_tof = root / "out_tof"
            res_tof = helpers.run_cli([
                "--mgf", str(mgf_path),
                "-o", str(out_tof),
                "--ms-instr", "tof",
                "-p", "--n-cpu", "2",
            ])
            self.assertEqual(res_tof.returncode, 0, res_tof.stderr)
            rows_tof = helpers.parse_summary_tsv(out_tof / "msbuddy_result_summary.tsv")
            self.assertEqual(rows_tof[0]["formula_rank_1"], "C8H10N4O2")

            # CLI --csv 2-col with duplicate USIs and blank adduct (offline HTTP transport stub only)
            import json
            fake_payload = json.dumps({
                "precursor_mz": helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "precursor_charge": 1,
                "peaks": helpers.make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
            })
            usi1 = "mzspec:GNPS:TASK-t5:accession=CCMSLIB00000000001"
            usi2 = "mzspec:GNPS:TASK-t5:accession=CCMSLIB00000000002"
            csv_path = helpers.write_usi_csv(
                root / "dups.csv",
                [(usi1, "[M+H]+"), (usi1, "[M+H]+"), (usi2, "")],
                header=("usi", "adduct"),
            )
            out_csv = root / "out_csv"
            with patch.object(msb_load, "get", return_value=SimpleNamespace(text=fake_payload)), patch.object(
                sys,
                "argv",
                ["msbuddy", "--csv", str(csv_path), "-o", str(out_csv), "--ms-instr", "orbitrap"],
            ):
                msb_main_cmd.main()
            rows_csv = helpers.parse_summary_tsv(out_csv / "msbuddy_result_summary.tsv")
            self.assertEqual(len(rows_csv), 2)
            self.assertEqual([r["formula_rank_1"] for r in rows_csv], ["C8H10N4O2", "C8H10N4O2"])

    def test_t5_14_low_fdr_stage4_and_batch_fdr_edge_cases(self):
        """T5-14: 1% FDR rejects scrambled-MS2 decoy; calibrated_ms2_log_odds & estimate_batch_fdr edge inputs."""
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        strong = helpers.make_feature(
            "strong",
            "C8H10N4O2",
            "[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0), ("C7H10N4O", 1, 40.0)],
        )
        weak = helpers.make_feature(
            "weak",
            "C14H18N2O5",
            "[M+H]+",
            ms1_isotopes=False,
            fragments=[("C6H6N", 1, 100.0)],
        )
        scrambled_decoy = MetaFeature(
            "scrambled_decoy",
            helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
            1,
            adduct="[M+H]+",
            ms2=Spectrum([61.1234, 77.2345, 93.3456], [100.0, 80.0, 60.0]),
        )
        buddy.add_data([strong, weak, scrambled_decoy])
        buddy.annotate_formula()

        fdr_01 = buddy.estimate_batch_fdr(fdr_threshold=0.01)
        self.assertTrue(fdr_01.selected[0])
        self.assertFalse(fdr_01.selected[2])
        self.assertGreater(fdr_01.q_values[2], 0.01)

        # Direct Stage-4 log-odds finiteness under extreme score configurations
        cal = buddy._dependencies["model_v2"]["stage4_calibrator"]
        for scores in (np.array([100.0, -100.0]), np.array([-100.0]), np.array([0.0, 0.0, 0.0])):
            abs_ppm = np.zeros(len(scores), dtype=np.float64)
            ctx = build_ms2_cal_context(scores, abs_ppm, 5.0, len(scores), 250.0, 1, False, 0, None, 0.5)
            out = calibrated_ms2_log_odds(scores, ctx, cal)
            self.assertTrue(np.all(np.isfinite(out)))

        # estimate_batch_fdr generator / float32 / single / zero / all-None edge cases
        gen_res = estimate_batch_fdr((np.float32(p) for p in (0.99, 0.99, 0.50)), fdr_threshold=0.05)
        self.assertEqual(gen_res.selected, (True, True, False))

        one_res = estimate_batch_fdr([0.98], fdr_threshold=0.05)
        self.assertEqual(one_res.selected, (True,))
        self.assertAlmostEqual(one_res.q_values[0], 0.02, places=6)

        zero_res = estimate_batch_fdr([0.0, 0.0], fdr_threshold=0.05)
        self.assertEqual(zero_res.selected, (False, False))

        none_res = estimate_batch_fdr([None, None], fdr_threshold=0.05)
        self.assertEqual(none_res.eligible_count, 0)
        self.assertEqual(none_res.selected_count, 0)
        self.assertEqual(none_res.q_values, (None, None))

    def test_t5_15_mass_to_formula_above_1500_and_update_config_interactions(self):
        """T5-15: mass_to_formula/mz_to_formula >1500 Da tail and Msbuddy.update_config interactions."""
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))

        m_high = helpers.calc_exact_mass("C150H194", 0)  # 1995.52 Da > 1500 Da index boundary
        res_mass_high = buddy.mass_to_formula(m_high, mass_tol=5.0, ppm=True, halogen=False)
        self.assertIn("C150H194", [r.formula for r in res_mass_high])

        mz_high = helpers.calc_ion_mz("C150H194", "[M+H]+")
        res_mz_high = buddy.mz_to_formula(mz_high, adduct="[M+H]+", mz_tol=5.0, ppm=True, halogen=False)
        self.assertIn("C150H194", [r.formula for r in res_mz_high])

        m_glycan = helpers.calc_exact_mass("C36H62O31", 0)  # 990.33 Da
        res_glycan = buddy.mass_to_formula(m_glycan, mass_tol=5.0, ppm=True)
        self.assertIn("C36H62O31", [r.formula for r in res_glycan])

        # update_config interactions
        buddy.update_config(ms1_tol=2.0)
        self.assertEqual(buddy.config.ms_instr, "orbitrap")
        self.assertEqual(buddy.config.ms1_tol, 2.0)
        self.assertEqual(buddy.config.ms2_tol, 10)

        buddy.update_config(halogen=False)
        self.assertEqual(buddy.config.db_mode, 0)
        for hal in ("Br", "Cl", "F", "I"):
            self.assertEqual(buddy.config.element_ranges[hal], (0, 0))

        buddy.update_config(ms_instr="fticr")
        self.assertEqual(buddy.config.ms_instr, "fticr")
        self.assertEqual(buddy.config.ms1_tol, 2)
        self.assertEqual(buddy.config.ms2_tol, 5)

    def test_t5_16_only_above_precursor_ms2_peaks_nv_zero_fallback(self):
        """T5-16: MS2 containing only peaks > pmz (passes _has_ms2, n_v==0 after deprecursor) succeeds."""
        pmz = helpers.calc_ion_mz("C8H10N4O2", "[M+H]+")
        mf = MetaFeature("above_prec_only", pmz, 1, adduct="[M+H]+", ms2=Spectrum([pmz + 50.0], [100.0]))
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        buddy.add_data(mf)
        buddy.annotate_formula()

        self.assertTrue(mf.candidate_formula_list)
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C8H10N4O2")
        self.assertEqual(top1.exp_ms2_sum_int, 0.0)
        self.assertIsNone(top1.ms2_raw_explanation)
        self.assertTrue(math.isfinite(top1.estimated_prob))

    def test_t5_17_metafeature_mz_type_rejection_and_normalization(self):
        """T5-17: MetaFeature rejects bool/np.bool_/str mz and normalizes int/np.float32/float to Python float."""
        for bad_mz in (True, False, np.bool_(True), np.bool_(False), "195.0877", "abc", ""):
            with self.assertRaises(ValueError):
                MetaFeature("bad_mz", bad_mz, 1)

        mf_int = MetaFeature("int_mz", 195, 1)
        self.assertIs(type(mf_int.mz), float)
        self.assertEqual(mf_int.mz, 195.0)

        pmz_caf = helpers.calc_ion_mz("C8H10N4O2", "[M+H]+")
        mf_f32 = MetaFeature(
            "f32_mz",
            np.float32(pmz_caf),
            1,
            adduct="[M+H]+",
            ms2=helpers.make_ms2_spectrum([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
        )
        self.assertIs(type(mf_f32.mz), float)

        mf_f64 = MetaFeature(
            "f64_mz",
            float(pmz_caf),
            1,
            adduct="[M+H]+",
            ms2=helpers.make_ms2_spectrum([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
        )
        self.assertIs(type(mf_f64.mz), float)

        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        buddy.add_data([mf_int, mf_f32, mf_f64])
        buddy.annotate_formula()
        self.assertEqual(str(mf_f32.candidate_formula_list[0].formula), "C8H10N4O2")
        self.assertEqual(str(mf_f64.candidate_formula_list[0].formula), "C8H10N4O2")
        self.assertTrue(math.isfinite(mf_f32.candidate_formula_list[0].estimated_prob))

    def test_t5_18_db_equal_op_precursor_o_losing_adduct_and_non_db_guard(self):
        """T5-18: DB-backed O==2*P precursors under [M-H2O+H]+ explain O<2*P fragments; non-DB stays blocked."""
        adduct = Adduct("[M-H2O+H]+", True)
        buddy = Msbuddy(MsbuddyConfig(ms_instr="orbitrap"))

        for pre_str, frag_str in (("C6H11O2P", "C5H8OP"), ("C2H5O2P", "CH2OP")):
            # Full Msbuddy v2.1 pipeline (exercises _fast_db allow_low_op_k)
            buddy.clear_data()
            mf_full = helpers.make_feature(
                f"db_{pre_str}",
                pre_str,
                "[M-H2O+H]+",
                ms1_isotopes=True,
                fragments=[(frag_str, 1, 100.0)],
            )
            buddy.add_data(mf_full)
            buddy.annotate_formula()
            hits = [cf for cf in mf_full.candidate_formula_list if str(cf.formula) == pre_str]
            self.assertEqual(len(hits), 1, f"Expected DB candidate {pre_str} under [M-H2O+H]+")
            self.assertTrue(hits[0].db_existed)
            self.assertIsNotNone(hits[0].ms2_raw_explanation)
            self.assertGreaterEqual(len(hits[0].ms2_raw_explanation), 1)
            self.assertIn(frag_str, [str(x) for x in hits[0].ms2_raw_explanation.explanation_list])

            # Direct assign_subformula_cand_form check (db_existed=True vs db_existed=False)
            pre_neutral = Formula.from_string(pre_str, 0)
            pre_charged = Formula._from_array(pre_neutral.array + adduct.net_formula.array, 1)
            frag_mz = helpers.calc_exact_mass(frag_str, 1)
            pmz = helpers.calc_ion_mz(pre_str, "[M-H2O+H]+")

            mf_cand_db = MetaFeature(
                f"cand_db_{pre_str}", pmz, 1, adduct="[M-H2O+H]+", ms2=Spectrum([frag_mz], [100.0])
            )
            mf_cand_db.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
            mf_cand_db.candidate_formula_list = [
                CandidateFormula(formula=pre_neutral, charged_formula=pre_charged, db_existed=True)
            ]
            assign_subformula_cand_form(mf_cand_db, True, 10.0)
            exp_db = mf_cand_db.candidate_formula_list[0].ms2_raw_explanation
            self.assertIsNotNone(exp_db)
            self.assertEqual([str(x) for x in exp_db.explanation_list], [frag_str])

            mf_cand_nondb = MetaFeature(
                f"cand_nondb_{pre_str}", pmz, 1, adduct="[M-H2O+H]+", ms2=Spectrum([frag_mz], [100.0])
            )
            mf_cand_nondb.data_preprocess(True, 5.0, 10.0, 0.02, 4, 0.01, 6)
            mf_cand_nondb.candidate_formula_list = [
                CandidateFormula(formula=pre_neutral, charged_formula=pre_charged, db_existed=False)
            ]
            assign_subformula_cand_form(mf_cand_nondb, True, 10.0)
            self.assertIsNone(mf_cand_nondb.candidate_formula_list[0].ms2_raw_explanation)

        # Full-pipeline non-DB O==2*P [M-H2O+H]+ negative control (C29H49N2O2P is not in formula_db_v1.0)
        buddy.clear_data()
        mf_nondb_full = helpers.make_feature(
            "nondb_ctrl",
            "C29H49N2O2P",
            "[M-H2O+H]+",
            ms1_isotopes=True,
            fragments=[("C20H35N2OP", 1, 100.0)],
        )
        buddy.add_data(mf_nondb_full)
        buddy.annotate_formula()
        nondb_hits = [cf for cf in mf_nondb_full.candidate_formula_list if str(cf.formula) == "C29H49N2O2P"]
        self.assertEqual(len(nondb_hits), 1)
        self.assertFalse(nondb_hits[0].db_existed)
        self.assertIsNone(nondb_hits[0].ms2_raw_explanation)

        # Public assign_subformula DB-backed O==2*P with O-losing adducts vs non-DB rejection
        db_public_cases = (
            ("C6H11O2P", "[M-H2O+H]+", "C5H8OP", 1),
            ("C6H11O2P", "[M-2H2O+H]+", "C4H4P", 1),
            ("C6H11O2P", "[M-H2O-H]-", "C2H2OP", -1),
            ("C6H11O2P", "[2M-2H2O+H]+", "C6H10OP", 1),
            ("C2H5O2P", "[M-H2O+H]+", "CH2OP", 1),
            ("C2H5O2P", "[2M-2H2O+H]+", "C2H4OP", 1),
        )
        for pre_str, adduct_str, frag_str, frag_q in db_public_cases:
            frag_mz = helpers.calc_exact_mass(frag_str, frag_q)
            res_auto = assign_subformula(
                [frag_mz],
                pre_str,
                adduct_str,
                ms2_tol=10.0,
                ppm=True,
                dbe_cutoff=-0.5,
                allow_low_op=None,
            )
            self.assertEqual(
                [f.formula for f in res_auto[0].formulas],
                [frag_str],
                f"Expected public assign_subformula to accept DB {pre_str} {adduct_str} -> {frag_str}",
            )
            res_strict = assign_subformula(
                [frag_mz],
                pre_str,
                adduct_str,
                ms2_tol=10.0,
                ppm=True,
                dbe_cutoff=-0.5,
                allow_low_op=False,
            )
            self.assertEqual([f.formula for f in res_strict[0].formulas], [])

        nondb_frag_mz = helpers.calc_exact_mass("C20H35N2OP", 1)
        res_nondb = assign_subformula(
            [nondb_frag_mz],
            "C29H49N2O2P",
            "[M-H2O+H]+",
            ms2_tol=10.0,
            ppm=True,
            dbe_cutoff=-0.5,
            allow_low_op=None,
        )
        self.assertEqual([f.formula for f in res_nondb[0].formulas], [])


if __name__ == "__main__":
    unittest.main()
