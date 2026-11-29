"""Tier 1 E2E feature tests for E2E-F7 (~1 Da MS2 isotopes), E2E-F8 (|z|>=2 & pooling), E2E-F9 (calibration/FDR), and E2E-F10 (CLI/I/O)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msbuddy.load as msb_load
import msbuddy.main_cmd as msb_main_cmd
from msbuddy import MetaFeature, Msbuddy, estimate_batch_fdr

from tests.e2e.helpers import (
    calc_exact_mass,
    calc_ion_mz,
    find_detail_dir,
    make_config,
    make_feature,
    make_fragment_peaks,
    make_isotope_envelope,
    make_ms2_spectrum,
    make_spectrum,
    parse_formula_results_tsv,
    parse_preprocessed_tsv,
    parse_summary_tsv,
    run_cli,
    write_mgf,
    write_usi_csv,
)


class TestTier1IsolationWindowIsotopes(unittest.TestCase):
    """E2E-F7: ~1 Da isolation-window MS2 (no isotope penalty) vs full isotope window."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f7_1da_window_chlorinated_no_frag_isotopes(self):
        mf = make_feature(
            "f7_cl_1da",
            "C10H12ClNO2",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[
                ("C9H9ClNO", 1, 100.0),
                ("C7H6ClO", 1, 70.0),
                ("C7H6Cl", 1, 45.0),
            ],
            ms2_isotopes=False,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C10H12ClNO2")
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f7_1da_window_brominated_no_frag_isotopes(self):
        mf = make_feature(
            "f7_br_1da",
            "C8H8BrNO",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[
                ("C7H7BrN", 1, 100.0),
                ("C6H5BrN", 1, 65.0),
                ("C6H4Br", 1, 40.0),
            ],
            ms2_isotopes=False,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C8H8BrNO")
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)

    def test_f7_1da_window_sulfur_no_frag_isotopes(self):
        mf = make_feature(
            "f7_s_1da",
            "C10H14N2O2S",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[
                ("C10H13N2OS", 1, 100.0),
                ("C7H7O2S", 1, 70.0),
                ("C6H7N2S", 1, 50.0),
            ],
            ms2_isotopes=False,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C10H14N2O2S")
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)

    def test_f7_1da_window_carbon_rich_no_frag_isotopes(self):
        mf = make_feature(
            "f7_c24_1da",
            "C24H30O4",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[
                ("C18H21O3", 1, 100.0),
                ("C14H15O2", 1, 70.0),
                ("C10H11O", 1, 45.0),
            ],
            ms2_isotopes=False,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C24H30O4")
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)

    def test_f7_full_window_isotopes_preserve_or_boost_confidence(self):
        specs = [
            (
                "C10H12ClNO2",
                [("C9H9ClNO", 1, 100.0), ("C7H6ClO", 1, 70.0), ("C7H6Cl", 1, 45.0)],
            ),
            (
                "C8H8BrNO",
                [("C7H7BrN", 1, 100.0), ("C6H5BrN", 1, 65.0), ("C6H4Br", 1, 40.0)],
            ),
        ]
        for formula_str, frags in specs:
            narrow_mf = make_feature(
                f"f7_narrow_{formula_str}",
                formula_str,
                adduct_str="[M+H]+",
                ms1_isotopes=False,
                fragments=frags,
                ms2_isotopes=False,
            )
            full_mf = make_feature(
                f"f7_full_{formula_str}",
                formula_str,
                adduct_str="[M+H]+",
                ms1_isotopes=True,
                fragments=frags,
                ms2_isotopes=True,
            )
            self.buddy.clear_data()
            self.buddy.add_data([narrow_mf, full_mf])
            self.buddy.annotate_formula()

            narrow_top = narrow_mf.candidate_formula_list[0]
            full_top = full_mf.candidate_formula_list[0]
            self.assertEqual(str(narrow_top.formula), formula_str)
            self.assertEqual(str(full_top.formula), formula_str)
            self.assertGreaterEqual(full_top.ms1_isotope_similarity, 0.90)
            self.assertGreaterEqual(full_top.normed_estimated_prob, 0.95)
            self.assertGreaterEqual(
                full_top.normed_estimated_prob,
                narrow_top.normed_estimated_prob - 0.02,
            )

    def test_f7_ms1_isotopes_plus_1da_ms2_no_penalty(self):
        mf = make_feature(
            "f7_ms1_iso_1da_ms2",
            "C10H12ClNO2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[
                ("C9H9ClNO", 1, 100.0),
                ("C7H6ClO", 1, 70.0),
                ("C7H6Cl", 1, 45.0),
            ],
            ms2_isotopes=False,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C10H12ClNO2")
        self.assertGreaterEqual(top1.ms1_isotope_similarity, 0.90)
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.90)


class TestTier1MultiplyChargedAndPooling(unittest.TestCase):
    """E2E-F8: |z| >= 2 multiply charged precursors & multi-spectrum pooling."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f8_doubly_charged_positive_m_plus_2h_with_high_mz_fragments(self):
        mf = make_feature(
            "f8_z2_pos",
            "C20H24N2O2",
            adduct_str="[M+2H]2+",
            adduct_param=None,
            charge=2,
            ms1_isotopes=True,
            fragments=[
                ("C9H8N", 1, 60.0),      # < precursor m/z (~163.1)
                ("C10H10N", 1, 75.0),    # < precursor m/z
                ("C19H23N2O", 1, 100.0), # > precursor m/z (~295.18)
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C20H24N2O2")
        self.assertIsNotNone(top1.adduct)
        self.assertEqual(top1.adduct.string, "[M+2H]2+")
        self.assertGreater(top1.exp_ms2_sum_int, 0.0)
        self.assertIsNotNone(top1.ms2_raw_explanation)
        self.assertGreaterEqual(len(top1.ms2_raw_explanation), 2)

    def test_f8_doubly_charged_negative_m_minus_2h(self):
        mf = make_feature(
            "f8_z2_neg",
            "C16H20N2O6",
            adduct_str="[M-2H]2-",
            adduct_param=None,
            charge=-2,
            ms1_isotopes=True,
            fragments=[
                ("C7H6NO2", -1, 70.0),    # < precursor m/z (~167.06)
                ("C14H15N2O4", -1, 100.0), # > precursor m/z (~275.10)
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C16H20N2O6")
        self.assertIsNotNone(top1.adduct)
        self.assertEqual(top1.adduct.string, "[M-2H]2-")
        self.assertGreater(top1.exp_ms2_sum_int, 0.0)

    def test_f8_triply_charged_positive_m_plus_3h(self):
        mf = make_feature(
            "f8_z3_pos",
            "C30H48N6O6",
            adduct_str="[M+3H]3+",
            adduct_param=None,
            charge=3,
            ms1_isotopes=True,
            fragments=[
                ("C7H10NO2", 1, 60.0),
                ("C15H24N3O3", 1, 90.0),
                ("C20H33N4O4", 1, 100.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C30H48N6O6")
        self.assertIsNotNone(top1.adduct)
        self.assertEqual(top1.adduct.string, "[M+3H]3+")
        self.assertGreater(top1.exp_ms2_sum_int, 0.0)

    def test_f8_doubly_charged_ms1_only_inference(self):
        mf = make_feature(
            "f8_z2_ms1_only",
            "C20H24N2O2",
            adduct_str="[M+2H]2+",
            adduct_param=None,
            charge=2,
            ms1_isotopes=True,
            fragments=None,
        )
        self.assertEqual(mf.adduct.string, "[M+2H]2+")
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C20H24N2O2")
        self.assertIsNotNone(top1.adduct)
        self.assertEqual(top1.adduct.string, "[M+2H]2+")

    def test_f8_mgf_multi_ce_same_identifier_pooling(self):
        precursor_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        ms1_peaks = make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4)
        records = [
            {
                "title": "caffeine_multi_ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "peaks": ms1_peaks,
            },
            {
                "title": "caffeine_multi_ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "10 eV",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0)]),
            },
            {
                "title": "caffeine_multi_ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "20 eV",
                "peaks": make_fragment_peaks([("C5H7N3", 1, 80.0)]),
            },
            {
                "title": "caffeine_multi_ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "40 eV",
                "peaks": make_fragment_peaks([("C4H5N2O", 1, 60.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "multi_ce.mgf", records)
            self.buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(self.buddy.data), 1)
            self.buddy.annotate_formula()
            top1 = self.buddy.data[0].candidate_formula_list[0]
            self.assertEqual(str(top1.formula), "C8H10N4O2")
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 2)

    def test_f8_api_multi_spectrum_pooling_merges_complementary_ms2(self):
        precursor_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        ms1_spec = make_spectrum(
            make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4)
        )
        spec_10ev = make_ms2_spectrum([("C6H8N3O", 1, 100.0)])
        spec_20ev = make_ms2_spectrum([("C5H7N3", 1, 80.0)])
        spec_40ev = make_ms2_spectrum([("C4H5N2O", 1, 60.0)])
        try:
            mf = MetaFeature(
                "caf_pool",
                precursor_mz,
                1,
                ms1=ms1_spec,
                ms2=[spec_10ev, spec_20ev, spec_40ev],
            )
            self.buddy.add_data(mf)
            self.buddy.annotate_formula()
        except (TypeError, AttributeError) as exc:
            self.fail(f"API multi-spectrum MS2 pooling is not supported: {exc}")

        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C8H10N4O2")
        self.assertGreater(top1.exp_ms2_sum_int, 0.0)
        self.assertIsNotNone(top1.ms2_raw_explanation)
        self.assertGreaterEqual(len(top1.ms2_raw_explanation), 2)


class TestTier1CalibratedPosteriorAndBatchFdr(unittest.TestCase):
    """E2E-F9: calibrated posterior probabilities and batch FDR."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f9_candidate_posterior_fields_and_coherence(self):
        mf = make_feature(
            "f9_coherence",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0)],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        probs = []
        for cand in cands:
            self.assertIsNotNone(cand.estimated_prob)
            self.assertIsNotNone(cand.normed_estimated_prob)
            self.assertIsNotNone(cand.posterior_error_probability)
            self.assertIsNotNone(cand.estimated_fdr)
            self.assertGreaterEqual(cand.normed_estimated_prob, 0.0)
            self.assertLessEqual(cand.normed_estimated_prob, 1.0)
            self.assertAlmostEqual(
                cand.posterior_error_probability,
                1.0 - cand.normed_estimated_prob,
                places=9,
            )
            probs.append(cand.normed_estimated_prob)

        self.assertLessEqual(sum(probs), 1.0 + 1e-9)
        for i in range(len(probs) - 1):
            self.assertGreaterEqual(probs[i], probs[i + 1] - 1e-12)
        self.assertAlmostEqual(cands[0].estimated_fdr, cands[0].posterior_error_probability, places=9)

    def test_f9_calibrated_confidence_separates_true_hit_from_low_evidence_query(self):
        strong_mf = make_feature(
            "f9_strong",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C6H8N3O", 1, 100.0),
                ("C5H7N3", 1, 70.0),
                ("C4H5N2O", 1, 45.0),
            ],
        )
        ms1_only_mf = make_feature(
            "f9_ms1_only",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=None,
        )
        self.buddy.add_data([strong_mf, ms1_only_mf])
        self.buddy.annotate_formula()
        strong_top = strong_mf.candidate_formula_list[0]
        weak_top = ms1_only_mf.candidate_formula_list[0]
        self.assertGreater(strong_top.normed_estimated_prob, weak_top.normed_estimated_prob)
        self.assertLess(strong_top.posterior_error_probability, weak_top.posterior_error_probability)

    def test_f9_engine_estimate_batch_fdr_and_get_summary_consistency(self):
        f1 = make_feature(
            "f9_q1",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0)],
        )
        f2 = make_feature(
            "f9_q2",
            "C9H11NO2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C8H10N", 1, 100.0), ("C7H7", 1, 45.0)],
        )
        f3 = make_feature(
            "f9_q3",
            "C12H22O11",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[("C6H10NaO5", 1, 100.0), ("C6H12NaO6", 1, 75.0)],
        )
        f_empty = MetaFeature("f9_empty", 1.5, 1)
        self.buddy.add_data([f1, f2, f3, f_empty])
        self.buddy.annotate_formula()

        fdr_res = self.buddy.estimate_batch_fdr(fdr_threshold=0.05)
        self.assertEqual(fdr_res.eligible_count, 3)
        self.assertIsNone(fdr_res.q_values[3])
        self.assertFalse(fdr_res.selected[3])

        summary = self.buddy.get_summary()
        self.assertEqual(len(summary), 4)
        for idx in range(3):
            self.assertAlmostEqual(summary[idx]["batch_q_value"], fdr_res.q_values[idx], places=9)
            self.assertAlmostEqual(
                summary[idx]["posterior_error_probability"],
                fdr_res.posterior_error_probabilities[idx],
                places=9,
            )
        self.assertIsNone(summary[3]["batch_q_value"])
        self.assertIsNone(summary[3]["posterior_error_probability"])

    def test_f9_estimate_batch_fdr_permutation_and_tie_invariance(self):
        probs = [0.99, 0.90, 0.90, 0.90]
        res_a = estimate_batch_fdr(probs, fdr_threshold=0.06)
        res_b = estimate_batch_fdr([0.90, 0.99, 0.90, 0.90], fdr_threshold=0.06)

        self.assertEqual(res_a.eligible_count, 4)
        self.assertEqual(res_a.selected_count, res_b.selected_count)
        self.assertEqual(res_a.q_values[1], res_a.q_values[2])
        self.assertEqual(res_a.q_values[2], res_a.q_values[3])
        self.assertEqual(res_a.selected[1], res_a.selected[2])
        self.assertEqual(res_a.selected[2], res_a.selected[3])
        self.assertAlmostEqual(res_a.q_values[0], res_b.q_values[1], places=12)
        self.assertAlmostEqual(res_a.q_values[1], res_b.q_values[0], places=12)

    def test_f9_batch_q_value_invariant_to_batch_size(self):
        def _build_queries():
            return [
                make_feature(
                    "q1",
                    "C8H10N4O2",
                    adduct_str="[M+H]+",
                    ms1_isotopes=True,
                    fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0)],
                ),
                make_feature(
                    "q2",
                    "C9H11NO2",
                    adduct_str="[M+H]+",
                    ms1_isotopes=True,
                    fragments=[("C8H10N", 1, 100.0), ("C7H7", 1, 50.0)],
                ),
                make_feature(
                    "q3",
                    "C12H22O11",
                    adduct_str="[M+Na]+",
                    ms1_isotopes=True,
                    fragments=[("C6H10NaO5", 1, 100.0)],
                ),
                make_feature(
                    "q4",
                    "C11H12Cl2N2O5",
                    adduct_str="[M-H]-",
                    ms1_isotopes=True,
                    fragments=[("C11H10Cl2NO5", -1, 100.0)],
                ),
            ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_bs2 = Path(tmpdir) / "bs2"
            out_bs10 = Path(tmpdir) / "bs10"

            buddy_bs2 = Msbuddy(make_config(batch_size=2))
            buddy_bs2.add_data(_build_queries())
            buddy_bs2.annotate_formula_cmd(out_bs2, write_details=False)

            buddy_bs10 = Msbuddy(make_config(batch_size=10))
            buddy_bs10.add_data(_build_queries())
            buddy_bs10.annotate_formula_cmd(out_bs10, write_details=False)

            rows_bs2 = parse_summary_tsv(out_bs2 / "msbuddy_result_summary.tsv")
            rows_bs10 = parse_summary_tsv(out_bs10 / "msbuddy_result_summary.tsv")
            self.assertEqual(len(rows_bs2), 4)
            self.assertEqual(len(rows_bs10), 4)
            for r2, r10 in zip(rows_bs2, rows_bs10):
                self.assertEqual(r2["identifier"], r10["identifier"])
                self.assertAlmostEqual(
                    float(r2["batch_q_value"]), float(r10["batch_q_value"]), places=9
                )

    def test_f9_unmatched_ms2_has_lower_confidence_than_explained_ms2(self):
        explained_mf = make_feature(
            "f9_explained",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0)],
        )
        unmatched_mf = MetaFeature(
            "f9_unmatched",
            calc_ion_mz("C8H10N4O2", "[M+H]+"),
            1,
            adduct="[M+H]+",
            ms1=make_spectrum(
                make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4)
            ),
            ms2=make_spectrum([(77.7777, 100.0), (88.8888, 80.0)]),
        )
        self.buddy.add_data([explained_mf, unmatched_mf])
        self.buddy.annotate_formula()

        exp_top = explained_mf.candidate_formula_list[0]
        unm_top = unmatched_mf.candidate_formula_list[0]
        self.assertGreater(exp_top.exp_ms2_sum_int, 0.0)
        self.assertEqual(unm_top.exp_ms2_sum_int, 0.0)
        self.assertLess(unm_top.normed_estimated_prob, 1.0)
        self.assertLess(unm_top.normed_estimated_prob, exp_top.normed_estimated_prob)
        self.assertGreater(unm_top.posterior_error_probability, exp_top.posterior_error_probability)


class TestTier1CliAndOutputs(unittest.TestCase):
    """E2E-F10: CLI (msbuddy.main_cmd), .mgf/.csv I/O, TSV exports & parallel parity."""

    def test_f10_cli_mgf_to_summary_tsv_with_ms_instr_and_halogen(self):
        records = [
            {
                "title": "caf_pos",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "peaks": make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "caf_pos",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
            },
            {
                "title": "cl_neg",
                "pepmass": calc_ion_mz("C11H12Cl2N2O5", "[M-H]-"),
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "peaks": make_isotope_envelope("C11H12Cl2N2O5", adduct_str="[M-H]-", max_peaks=4),
            },
            {
                "title": "cl_neg",
                "pepmass": calc_ion_mz("C11H12Cl2N2O5", "[M-H]-"),
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "peaks": make_fragment_peaks(
                    [("C11H10Cl2NO5", -1, 100.0), ("C9H9Cl2N2O3", -1, 60.0)]
                ),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = write_mgf(root / "input.mgf", records)
            out_dir = root / "out"
            proc = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_dir), "--ms-instr", "orbitrap", "--halogen"]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Job finished.", proc.stdout)

            summary_path = out_dir / "msbuddy_result_summary.tsv"
            self.assertTrue(summary_path.is_file())
            rows = parse_summary_tsv(summary_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                list(rows[0].keys()),
                [
                    "identifier",
                    "mz",
                    "rt",
                    "adduct",
                    "formula_rank_1",
                    "estimated_fdr",
                    "posterior_error_probability",
                    "formula_rank_2",
                    "formula_rank_3",
                    "formula_rank_4",
                    "formula_rank_5",
                    "batch_q_value",
                ],
            )
            self.assertEqual(rows[0]["formula_rank_1"], "C8H10N4O2")
            self.assertEqual(rows[1]["formula_rank_1"], "C11H12Cl2N2O5")

    def test_f10_cli_details_flag_writes_per_feature_tsvs(self):
        records = [
            {
                "title": "caf_det",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 123.45,
                "peaks": make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "caf_det",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 123.45,
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = write_mgf(root / "details.mgf", records)
            out_dir = root / "out_details"
            proc = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_dir), "-d", "--ms-instr", "orbitrap"]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            detail_dir = find_detail_dir(out_dir, "caf_det")
            self.assertTrue(detail_dir.name.endswith("_rt_123.45"))

            formula_rows = parse_formula_results_tsv(detail_dir / "formula_results.tsv")
            self.assertGreater(len(formula_rows), 0)
            self.assertIn("normalized_estimated_prob", formula_rows[0])
            self.assertEqual(formula_rows[0]["formula"], "C8H10N4O2")

            ms1_rows = parse_preprocessed_tsv(detail_dir / "ms1_preprocessed.tsv")
            ms2_rows = parse_preprocessed_tsv(detail_dir / "ms2_preprocessed.tsv")
            self.assertGreaterEqual(len(ms1_rows), 2)
            self.assertEqual(len(ms2_rows), 2)
            self.assertEqual(list(ms1_rows[0].keys()), ["raw_idx", "mz", "intensity"])

    def test_f10_cli_default_output_directory_and_version_flag(self):
        ver_proc = run_cli(["--version"])
        self.assertEqual(ver_proc.returncode, 0, ver_proc.stderr)
        self.assertTrue(ver_proc.stdout.strip().startswith("msbuddy "))

        records = [
            {
                "title": "caf_def_out",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "auto_out.mgf", records)
            proc = run_cli(["--mgf", str(mgf_path), "--ms-instr", "orbitrap"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            expected_summary = mgf_path.parent / "msbuddy_output" / "msbuddy_result_summary.tsv"
            self.assertTrue(expected_summary.is_file())
            rows = parse_summary_tsv(expected_summary)
            self.assertEqual(rows[0]["formula_rank_1"], "C8H10N4O2")

    def test_f10_cli_parallel_flag_matches_serial_summary(self):
        records = [
            {
                "title": "f_caf",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
            },
            {
                "title": "f_phe",
                "pepmass": calc_ion_mz("C9H11NO2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "peaks": make_fragment_peaks([("C8H10N", 1, 100.0), ("C7H7", 1, 45.0)]),
            },
            {
                "title": "f_ibu",
                "pepmass": calc_ion_mz("C13H18O2", "[M-H]-"),
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "peaks": make_fragment_peaks([("C12H17", -1, 100.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = write_mgf(root / "par.mgf", records)
            out_ser = root / "serial"
            out_par = root / "parallel"

            proc_ser = run_cli(["--mgf", str(mgf_path), "-o", str(out_ser), "--ms-instr", "orbitrap"])
            proc_par = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_par), "--ms-instr", "orbitrap", "-p", "--n-cpu", "2"]
            )
            self.assertEqual(proc_ser.returncode, 0, proc_ser.stderr)
            self.assertEqual(proc_par.returncode, 0, proc_par.stderr)

            rows_ser = parse_summary_tsv(out_ser / "msbuddy_result_summary.tsv")
            rows_par = parse_summary_tsv(out_par / "msbuddy_result_summary.tsv")
            self.assertEqual(len(rows_ser), len(rows_par))
            for rs, rp in zip(rows_ser, rows_par):
                for col in (
                    "identifier",
                    "formula_rank_1",
                    "formula_rank_2",
                    "formula_rank_3",
                    "formula_rank_4",
                    "formula_rank_5",
                ):
                    self.assertEqual(rs[col], rp[col])
                for num_col in ("estimated_fdr", "posterior_error_probability", "batch_q_value"):
                    self.assertAlmostEqual(float(rs[num_col]), float(rp[num_col]), places=8)

    def test_f10_api_parallel_true_parity_with_parallel_false(self):
        def _build_batch():
            return [
                make_feature(
                    "p_pos",
                    "C8H10N4O2",
                    adduct_str="[M+H]+",
                    ms1_isotopes=True,
                    fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0)],
                ),
                make_feature(
                    "p_neg",
                    "C11H12Cl2N2O5",
                    adduct_str="[M-H]-",
                    ms1_isotopes=True,
                    fragments=[("C11H10Cl2NO5", -1, 100.0)],
                ),
                make_feature(
                    "p_ms1",
                    "C9H11NO2",
                    adduct_str="[M+H]+",
                    ms1_isotopes=True,
                    fragments=None,
                ),
                make_feature(
                    "p_auto",
                    "C12H22O11",
                    adduct_str="[M+NH4]+",
                    adduct_param="auto",
                    charge=1,
                    ms1_isotopes=True,
                    fragments=[("C12H23O11", 1, 100.0), ("C6H11O5", 1, 75.0)],
                ),
                make_feature(
                    "p_z2",
                    "C20H24N2O2",
                    adduct_str="[M+2H]2+",
                    adduct_param=None,
                    charge=2,
                    ms1_isotopes=True,
                    fragments=[("C9H8N", 1, 60.0), ("C19H23N2O", 1, 100.0)],
                ),
            ]

        ser_buddy = Msbuddy(make_config(parallel=False))
        ser_buddy.add_data(_build_batch())
        ser_buddy.annotate_formula()
        ser_summary = ser_buddy.get_summary()

        par_buddy = Msbuddy(make_config(parallel=True, n_cpu=2))
        par_buddy.add_data(_build_batch())
        par_buddy.annotate_formula()
        par_summary = par_buddy.get_summary()

        self.assertEqual(len(ser_summary), len(par_summary))
        for rs, rp in zip(ser_summary, par_summary):
            self.assertEqual(rs["identifier"], rp["identifier"])
            self.assertEqual(rs["adduct"], rp["adduct"])
            for k in range(1, 6):
                self.assertEqual(rs[f"formula_rank_{k}"], rp[f"formula_rank_{k}"])
            self.assertAlmostEqual(
                rs["posterior_error_probability"], rp["posterior_error_probability"], places=8
            )
            self.assertAlmostEqual(rs["batch_q_value"], rp["batch_q_value"], places=8)

    def test_f10_cli_csv_usi_list_parsing_and_invocation(self):
        fake_payload = json.dumps(
            {
                "precursor_mz": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "precursor_charge": 1,
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)]),
            }
        )
        usi = "mzspec:GNPS:TASK-e2e-mock:accession=CCMSLIB00000000001"
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = write_usi_csv(
                root / "usi_list.csv",
                [(usi, "[M+H]+")],
                header=("usi", "adduct"),
                bom=True,
            )
            out_dir = root / "usi_out"
            with patch.object(
                msb_load, "get", return_value=SimpleNamespace(text=fake_payload)
            ) as mock_get, patch.object(
                sys,
                "argv",
                ["msbuddy", "--csv", str(csv_path), "-o", str(out_dir), "--ms-instr", "orbitrap"],
            ):
                msb_main_cmd.main()

            mock_get.assert_called_once()
            rows = parse_summary_tsv(out_dir / "msbuddy_result_summary.tsv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["identifier"], usi)
            self.assertEqual(rows[0]["adduct"], "[M+H]+")
            self.assertEqual(rows[0]["formula_rank_1"], "C8H10N4O2")


if __name__ == "__main__":
    unittest.main()
