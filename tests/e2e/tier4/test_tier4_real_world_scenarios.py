"""Tier 4 real-world end-user and CLI scenario E2E tests covering E2E-F1..E2E-F10."""

import math
import tempfile
import unittest
from pathlib import Path

from msbuddy import MetaFeature, Msbuddy, assign_subformula, estimate_batch_fdr
from msbuddy.base import Formula
from msbuddy.load import init_db
from msbuddy.query import check_formula_existence, query_neutral_mass

from tests.e2e import helpers


class TestTier4Scenario1PfasScreening(unittest.TestCase):
    """Scenario 1: Pos/neg PFAS environmental screening batch (E2E-F1, F2, F3, F7, F9)."""

    @classmethod
    def setUpClass(cls):
        cls.pfas_specs = [
            (
                "pfas_pfoa",
                "C8HF15O2",
                "[M-H]-",
                [("C7F15", -1, 100.0), ("C3F7", -1, 45.0), ("C2F5", -1, 30.0), ("CF3", -1, 15.0)],
            ),
            (
                "pfas_pfna",
                "C9HF17O2",
                "[M-H]-",
                [("C8F17", -1, 100.0), ("C4F9", -1, 45.0), ("C3F7", -1, 35.0), ("C2F5", -1, 20.0)],
            ),
            (
                "pfas_pfda",
                "C10HF19O2",
                "[M-H]-",
                [("C9F19", -1, 100.0), ("C5F11", -1, 40.0), ("C3F7", -1, 35.0), ("C2F5", -1, 20.0)],
            ),
            (
                "pfas_pfos",
                "C8HF17O3S",
                "[M-H]-",
                [("FO3S", -1, 100.0), ("O3S", -1, 80.0), ("C8F17", -1, 35.0), ("C3F7", -1, 25.0)],
            ),
            (
                "pfas_pfhxs",
                "C6HF13O3S",
                "[M-H]-",
                [("FO3S", -1, 100.0), ("O3S", -1, 75.0), ("C6F13", -1, 30.0), ("C3F7", -1, 25.0)],
            ),
            (
                "pfas_62fts",
                "C8H5F13O3S",
                "[M-H]-",
                [
                    ("C8H3F12O3S", -1, 100.0),
                    ("HO3S", -1, 60.0),
                    ("C8H2F11O3S", -1, 40.0),
                    ("O3S", -1, 25.0),
                ],
            ),
            (
                "pfas_f53b",
                "C8HClF16O4S",
                "[M-H]-",
                [("C6ClF12O", -1, 100.0), ("FO3S", -1, 50.0), ("O3S", -1, 35.0)],
            ),
            (
                "pfas_62ftab",
                "C15H19F13N2O4S",
                "[M+H]+",
                [
                    ("C13H16F13N2O2S", 1, 100.0),
                    ("C12H13F13NO2S", 1, 65.0),
                    ("C6F13", 1, 45.0),
                    ("C5H11N2O2", 1, 45.0),
                ],
            ),
            (
                "pfas_napfhxsa",
                "C11H13F13N2O2S",
                "[M+H]+",
                [("C9H6F13NO2S", 1, 100.0), ("C5H13N2", 1, 60.0), ("C6F13", 1, 45.0)],
            ),
        ]

    def test_scenario1_pfas_pos_neg_screening_default_halogen_and_1da_ms2(self):
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        self.assertEqual(buddy.config.db_mode, 1)
        self.assertFalse(hasattr(buddy.config, "prior_mode"))
        self.assertEqual(buddy.config.ms1_tol, 5)
        self.assertEqual(buddy.config.ms2_tol, 10)

        features = [
            helpers.make_feature(
                ident,
                formula_str,
                adduct_str=adduct_str,
                ms1_isotopes=True,
                max_ms1_peaks=4,
                fragments=frags,
                ms2_isotopes=False,
                mz_jitter_ppm=0.2,
                seed=idx * 10,
            )
            for idx, (ident, formula_str, adduct_str, frags) in enumerate(self.pfas_specs)
        ]

        buddy.add_data(features)
        buddy.annotate_formula()

        for mf, (ident, expected_formula, _, _) in zip(features, self.pfas_specs):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates returned for {ident}")
            for cand in cands:
                helpers.assert_no_dbe_or_senior_invalid(cand.formula)

            top1 = cands[0]
            self.assertEqual(
                str(top1.formula),
                expected_formula,
                f"{ident}: expected Top-1 {expected_formula}, got {top1.formula}",
            )
            self.assertTrue(top1.db_existed, f"{ident}: expected db_existed=True")
            self.assertIsNotNone(top1.ms1_isotope_similarity)
            self.assertGreaterEqual(top1.ms1_isotope_similarity, 0.90)
            self.assertIsNotNone(top1.exp_ms2_sum_int)
            self.assertGreaterEqual(
                top1.exp_ms2_sum_int,
                0.95,
                f"{ident}: exp_ms2_sum_int={top1.exp_ms2_sum_int} < 0.95",
            )
            self.assertIsNotNone(top1.normed_estimated_prob)
            self.assertGreaterEqual(
                top1.normed_estimated_prob,
                0.85,
                f"{ident}: normed_estimated_prob={top1.normed_estimated_prob} < 0.85",
            )

        summary = buddy.get_summary()
        fdr_res = buddy.estimate_batch_fdr(fdr_threshold=0.05)
        self.assertEqual(fdr_res.eligible_count, 9)
        self.assertEqual(fdr_res.selected_count, 9)
        self.assertEqual(len(summary), 9)
        for idx, row in enumerate(summary):
            self.assertIsNotNone(fdr_res.q_values[idx])
            self.assertLessEqual(fdr_res.q_values[idx], 0.05)
            self.assertAlmostEqual(row["batch_q_value"], fdr_res.q_values[idx], places=9)

    def test_scenario1_pfas_chlorinated_f53b_1da_vs_full_isotope_window_no_penalty(self):
        pair_specs = [
            (
                "f53b",
                "C8HClF16O4S",
                "[M-H]-",
                [("C6ClF12O", -1, 100.0), ("FO3S", -1, 50.0), ("O3S", -1, 35.0)],
            ),
            (
                "62fts",
                "C8H5F13O3S",
                "[M-H]-",
                [
                    ("C8H3F12O3S", -1, 100.0),
                    ("HO3S", -1, 60.0),
                    ("C8H2F11O3S", -1, 40.0),
                    ("O3S", -1, 25.0),
                ],
            ),
        ]

        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        features = []
        expected_by_id = {}
        for label, formula_str, adduct_str, frags in pair_specs:
            for ms2_iso in (False, True):
                mode = "full" if ms2_iso else "1da"
                ident = f"pfas_{label}_{mode}"
                expected_by_id[ident] = formula_str
                features.append(
                    helpers.make_feature(
                        ident,
                        formula_str,
                        adduct_str=adduct_str,
                        ms1_isotopes=True,
                        max_ms1_peaks=4,
                        fragments=frags,
                        ms2_isotopes=ms2_iso,
                        max_ms2_iso_peaks=3,
                        mz_jitter_ppm=0.0,
                    )
                )

        buddy.add_data(features)
        buddy.annotate_formula()

        top_by_id = {}
        for mf in features:
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            top_by_id[mf.identifier] = top1
            self.assertEqual(str(top1.formula), expected_by_id[mf.identifier])
            self.assertIsNotNone(top1.normed_estimated_prob)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.90)
            self.assertIsNotNone(top1.exp_ms2_sum_int)
            if mf.identifier.endswith("_1da"):
                self.assertGreaterEqual(
                    top1.exp_ms2_sum_int,
                    0.95,
                    f"{mf.identifier}: exp_ms2_sum_int={top1.exp_ms2_sum_int} < 0.95",
                )
            else:
                self.assertGreaterEqual(
                    top1.exp_ms2_sum_int,
                    0.80,
                    f"{mf.identifier}: exp_ms2_sum_int={top1.exp_ms2_sum_int} < 0.80",
                )
                self.assertIsNotNone(top1.ms2_raw_explanation)
                self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)

        for label, _, _, _ in pair_specs:
            narrow_top = top_by_id[f"pfas_{label}_1da"]
            full_top = top_by_id[f"pfas_{label}_full"]
            self.assertGreaterEqual(
                full_top.normed_estimated_prob,
                narrow_top.normed_estimated_prob - 0.02,
            )


class TestTier4Scenario2HighMassBiomolecules(unittest.TestCase):
    """Scenario 2: High-mass (>800 Da) lipid, glycan & natural-product batch (E2E-F1, F3, F4, F9)."""

    @classmethod
    def setUpClass(cls):
        cls.high_mass_specs = [
            (
                "hm_cl72_4",
                "C81H152O17P2",
                "[M-H]-",
                [("C18H33O2", -1, 100.0), ("C21H39O6P", -1, 60.0), ("C42H79O10P", -1, 45.0)],
            ),
            (
                "hm_tg84_1",
                "C87H164O6",
                "[M+NH4]+",
                [("C57H107O4", 1, 100.0), ("C55H103O4", 1, 70.0), ("C29H55O", 1, 45.0)],
            ),
            (
                "hm_malto7",
                "C42H72O36",
                "[M+Na]+",
                [("C36H62O31Na", 1, 100.0), ("C30H52O26Na", 1, 75.0), ("C24H42O21Na", 1, 50.0)],
            ),
            (
                "hm_malto8",
                "C48H82O41",
                "[M+Na]+",
                [("C42H72O36Na", 1, 100.0), ("C36H62O31Na", 1, 75.0), ("C30H52O26Na", 1, 50.0)],
            ),
            (
                "hm_csa",
                "C62H111N11O12",
                "[M+H]+",
                [("C62H109N11O11", 1, 100.0), ("C56H100N10O11", 1, 70.0), ("C50H89N9O10", 1, 45.0)],
            ),
            (
                "hm_rapa",
                "C51H79NO13",
                "[M+Na]+",
                [("C51H77NO12Na", 1, 100.0), ("C34H53NO9Na", 1, 60.0), ("C19H31O5Na", 1, 40.0)],
            ),
            (
                "hm_amphb",
                "C47H73NO17",
                "[M+H]+",
                [
                    ("C47H72NO16", 1, 100.0),
                    ("C41H61O13", 1, 75.0),
                    ("C41H59O12", 1, 60.0),
                    ("C6H14NO4", 1, 55.0),
                ],
            ),
            (
                "hm_vanco",
                "C66H75Cl2N9O24",
                "[M+H]+",
                [("C60H65Cl2N9O20", 1, 100.0), ("C53H52Cl2N8O17", 1, 75.0), ("C7H14NO3", 1, 50.0)],
            ),
            (
                "hm_n22_pep",
                "C44H96N22O8",
                "[M+H]+",
                [
                    ("C38H85N18O7", 1, 100.0),
                    ("C32H73N14O6", 1, 75.0),
                    ("C26H61N10O5", 1, 50.0),
                    ("C18H43N12", 1, 45.0),
                    ("C6H15N4O2", 1, 40.0),
                ],
            ),
        ]

    def test_scenario2_high_mass_batch_fticr_default_bounds_recall_and_accuracy(self):
        buddy = Msbuddy(helpers.make_config(ms_instr="fticr"))
        self.assertEqual(buddy.config.element_ranges["C"], (0, 150))
        self.assertEqual(buddy.config.element_ranges["H"], (0, 300))
        self.assertEqual(buddy.config.element_ranges["N"], (0, 30))
        self.assertEqual(buddy.config.element_ranges["O"], (0, 50))

        features = [
            helpers.make_feature(
                ident,
                formula_str,
                adduct_str=adduct_str,
                ms1_isotopes=True,
                max_ms1_peaks=4,
                fragments=frags,
                ms2_isotopes=False,
                mz_jitter_ppm=0.2,
                seed=100 + idx * 10,
            )
            for idx, (ident, formula_str, adduct_str, frags) in enumerate(self.high_mass_specs)
        ]

        buddy.add_data(features)
        buddy.annotate_formula()

        for mf, (ident, expected_formula, _, _) in zip(features, self.high_mass_specs):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {ident}")
            for cand in cands:
                helpers.assert_no_dbe_or_senior_invalid(cand.formula)

            cand_formulas = [str(c.formula) for c in cands]
            self.assertIn(
                expected_formula,
                cand_formulas,
                f"{ident}: {expected_formula} missing from candidate recall",
            )
            top1 = cands[0]
            self.assertEqual(
                str(top1.formula),
                expected_formula,
                f"{ident}: expected Top-1 {expected_formula}, got {top1.formula}",
            )
            self.assertTrue(top1.db_existed)
            self.assertIsNotNone(top1.ms1_isotope_similarity)
            self.assertGreaterEqual(top1.ms1_isotope_similarity, 0.90)
            self.assertIsNotNone(top1.normed_estimated_prob)
            self.assertGreater(top1.normed_estimated_prob, 0.0)
            self.assertLessEqual(top1.normed_estimated_prob, 1.0)

        fdr = buddy.estimate_batch_fdr(0.05)
        summary = buddy.get_summary()
        self.assertEqual(fdr.eligible_count, 9)
        self.assertEqual(len(summary), 9)
        for idx, row in enumerate(summary):
            self.assertIsNotNone(fdr.q_values[idx])
            self.assertLessEqual(row["batch_q_value"], 0.05)
            self.assertAlmostEqual(row["batch_q_value"], fdr.q_values[idx], places=9)

    def test_scenario2_high_mass_batch_orbitrap_default_bounds_recall_and_top1(self):
        subset_specs = [spec for spec in self.high_mass_specs if spec[0] != "hm_n22_pep"]
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        self.assertEqual(buddy.config.element_ranges["C"], (0, 150))
        self.assertEqual(buddy.config.element_ranges["H"], (0, 300))
        self.assertEqual(buddy.config.element_ranges["N"], (0, 30))
        self.assertEqual(buddy.config.element_ranges["O"], (0, 50))

        features = [
            helpers.make_feature(
                ident,
                formula_str,
                adduct_str=adduct_str,
                ms1_isotopes=True,
                max_ms1_peaks=4,
                fragments=frags,
                ms2_isotopes=False,
                mz_jitter_ppm=0.5,
                seed=200 + idx * 10,
            )
            for idx, (ident, formula_str, adduct_str, frags) in enumerate(subset_specs)
        ]

        buddy.add_data(features)
        buddy.annotate_formula()

        for mf, (ident, expected_formula, _, _) in zip(features, subset_specs):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {ident}")
            cand_formulas = [str(c.formula) for c in cands]
            self.assertIn(expected_formula, cand_formulas)
            top1 = cands[0]
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertTrue(top1.db_existed)
            self.assertIsNotNone(top1.ms1_isotope_similarity)
            self.assertGreaterEqual(top1.ms1_isotope_similarity, 0.90)

        fdr = buddy.estimate_batch_fdr(0.05)
        summary = buddy.get_summary()
        self.assertEqual(fdr.eligible_count, 8)
        self.assertEqual(len(summary), 8)
        for idx, row in enumerate(summary):
            self.assertIsNotNone(row["batch_q_value"])
            self.assertLessEqual(row["batch_q_value"], 0.05)
            self.assertAlmostEqual(row["batch_q_value"], fdr.q_values[idx], places=9)


class TestTier4Scenario3MultiCePooledBatchFdr(unittest.TestCase):
    """Scenario 3: Multi-CE pooled metabolomics batch with Batch FDR (E2E-F2, F7, F8, F9)."""

    @classmethod
    def setUpClass(cls):
        cls.pooled_specs = [
            (
                "s3_isoq_pool",
                "C21H20O12",
                "[M-H]-",
                -1,
                [("C21H17O11", -1, 35.0), ("C15H9O7", -1, 100.0)],
                [("C14H7O6", -1, 60.0)],
                [("C7H3O4", -1, 75.0), ("C8H3O5", -1, 45.0)],
            ),
            (
                "s3_smx_pool",
                "C10H11N3O3S",
                "[M+H]+",
                1,
                [("C4H7N2O", 1, 70.0)],
                [("C6H6NO2S", 1, 100.0)],
                [("C6H6N", 1, 65.0), ("C6H6NO", 1, 40.0)],
            ),
            (
                "s3_apapg_pool",
                "C14H17NO8",
                "[M-H]-",
                -1,
                [("C8H8NO2", -1, 100.0)],
                [("C6H7O6", -1, 70.0)],
                [("C5H5O3", -1, 65.0), ("C6H6NO", -1, 55.0)],
            ),
            (
                "s3_atz_pool",
                "C8H14ClN5",
                "[M+H]+",
                1,
                [("C5H9ClN5", 1, 100.0)],
                [("C4H7ClN3", 1, 60.0), ("C3H5ClN5", 1, 45.0)],
                [("C2H2N3", 1, 35.0)],
            ),
            (
                "s3_gsh_pool",
                "C10H17N3O6S",
                "[M+H]+",
                1,
                [("C10H16N3O5S", 1, 40.0)],
                [("C5H11N2O3S", 1, 100.0), ("C5H8NO3", 1, 60.0)],
                [("C3H6NO2S", 1, 55.0), ("C2H6NS", 1, 35.0)],
            ),
        ]

    def build_pooled_feature(self, ident, formula_str, adduct_str, charge, frags_10, frags_20, frags_40):
        precursor_mz = helpers.calc_ion_mz(formula_str, adduct_str)
        ms1_spec = helpers.make_spectrum(
            helpers.make_isotope_envelope(formula_str, adduct_str=adduct_str, max_peaks=4)
        )
        spec_10 = helpers.make_ms2_spectrum(frags_10, include_isotopes=False)
        spec_20 = helpers.make_ms2_spectrum(frags_20, include_isotopes=False)
        spec_40 = helpers.make_ms2_spectrum(frags_40, include_isotopes=False)
        return MetaFeature(
            ident,
            precursor_mz,
            charge,
            adduct=adduct_str,
            ms1=ms1_spec,
            ms2=[spec_10, spec_20, spec_40],
        )

    def test_scenario3_api_multi_ce_pooling_improves_confidence_and_batch_fdr(self):
        buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
        pooled_features = [self.build_pooled_feature(*spec) for spec in self.pooled_specs]

        s3_isoq_10ev = helpers.make_feature(
            "s3_isoq_10ev",
            "C21H20O12",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[("C21H17O11", -1, 100.0)],
            ms2_isotopes=False,
        )
        s3_gsh_10ev = helpers.make_feature(
            "s3_gsh_10ev",
            "C10H17N3O6S",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[("C10H16N3O5S", 1, 100.0)],
            ms2_isotopes=False,
        )
        s3_noisy_neg = MetaFeature(
            "s3_noisy_neg",
            helpers.calc_ion_mz("C21H20O12", "[M-H]-"),
            -1,
            adduct="[M-H]-",
            ms1=helpers.make_spectrum(
                helpers.make_isotope_envelope(
                    "C21H20O12", adduct_str="[M-H]-", max_peaks=1, include_isotopes=False
                )
            ),
            ms2=helpers.make_spectrum([(77.7777, 100.0), (88.8888, 75.0), (133.3333, 55.0)]),
        )
        s3_noisy_pos = MetaFeature(
            "s3_noisy_pos",
            helpers.calc_ion_mz("C18H22N4O6", "[M+H]+"),
            1,
            adduct="[M+H]+",
            ms1=helpers.make_spectrum(
                helpers.make_isotope_envelope(
                    "C18H22N4O6", adduct_str="[M+H]+", max_peaks=1, include_isotopes=False
                )
            ),
            ms2=helpers.make_spectrum([(77.7777, 100.0), (111.1111, 80.0), (222.7777, 60.0)]),
        )
        s3_ms1_only = helpers.make_feature(
            "s3_ms1_only",
            "C20H24N2O6",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=1,
            fragments=None,
        )
        s3_empty = MetaFeature("s3_empty", 1.5, 1)

        all_features = pooled_features + [
            s3_isoq_10ev,
            s3_gsh_10ev,
            s3_noisy_neg,
            s3_noisy_pos,
            s3_ms1_only,
            s3_empty,
        ]

        try:
            buddy.add_data(all_features)
            buddy.annotate_formula()
        except (TypeError, AttributeError) as exc:
            self.fail(f"API multi-spectrum MS2 pooling is not supported: {exc}")

        for mf in all_features[:-1]:
            for cand in mf.candidate_formula_list or []:
                helpers.assert_no_dbe_or_senior_invalid(cand.formula)

        # (a) Multi-CE pooling completeness
        pool_by_id = {}
        for mf, (ident, expected_formula, _, _, _, _, _) in zip(pooled_features, self.pooled_specs):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {ident}")
            top1 = cands[0]
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertIsNotNone(top1.exp_ms2_sum_int)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 4)
            pool_by_id[ident] = top1

        # (b) Confidence improvement over single-CE
        isoq_10ev_top1 = s3_isoq_10ev.candidate_formula_list[0]
        gsh_10ev_top1 = s3_gsh_10ev.candidate_formula_list[0]
        self.assertGreaterEqual(
            pool_by_id["s3_isoq_pool"].normed_estimated_prob,
            isoq_10ev_top1.normed_estimated_prob,
        )
        self.assertGreater(
            len(pool_by_id["s3_isoq_pool"].ms2_raw_explanation),
            len(isoq_10ev_top1.ms2_raw_explanation),
        )
        self.assertGreater(
            pool_by_id["s3_gsh_pool"].normed_estimated_prob,
            gsh_10ev_top1.normed_estimated_prob,
        )

        # (c) Calibrated Batch FDR ordering, monotonicity, null handling, and permutation invariance
        self.assertEqual(s3_empty.candidate_formula_list or [], [])
        summary = buddy.get_summary()
        fdr = buddy.estimate_batch_fdr(fdr_threshold=0.05)

        self.assertEqual(fdr.eligible_count, 10)
        self.assertIsNone(fdr.q_values[-1])
        self.assertFalse(fdr.selected[-1])
        self.assertIsNone(summary[-1]["batch_q_value"])
        self.assertIsNone(summary[-1]["posterior_error_probability"])

        row_by_id = {row["identifier"]: row for row in summary}
        noisy_neg_top1 = s3_noisy_neg.candidate_formula_list[0]
        noisy_pos_top1 = s3_noisy_pos.candidate_formula_list[0]
        self.assertEqual(noisy_neg_top1.exp_ms2_sum_int, 0.0)
        self.assertEqual(noisy_pos_top1.exp_ms2_sum_int, 0.0)

        for ident, _, _, _, _, _, _ in self.pooled_specs:
            pool_q = row_by_id[ident]["batch_q_value"]
            pool_top1 = pool_by_id[ident]
            self.assertLessEqual(pool_q, 0.01)
            self.assertLess(pool_q, row_by_id["s3_noisy_neg"]["batch_q_value"])
            self.assertLess(pool_q, row_by_id["s3_noisy_pos"]["batch_q_value"])
            self.assertLess(noisy_neg_top1.normed_estimated_prob, pool_top1.normed_estimated_prob)
            self.assertLess(noisy_pos_top1.normed_estimated_prob, pool_top1.normed_estimated_prob)

        for idx in range(10):
            self.assertAlmostEqual(summary[idx]["batch_q_value"], fdr.q_values[idx], places=9)

        eligible = [
            (row["posterior_error_probability"], row["batch_q_value"])
            for row in summary[:10]
        ]
        for pep_i, q_i in eligible:
            for pep_j, q_j in eligible:
                if pep_i <= pep_j:
                    self.assertLessEqual(q_i, q_j + 1e-12)

        probs = [
            None if not mf.candidate_formula_list else mf.candidate_formula_list[0].normed_estimated_prob
            for mf in all_features
        ]
        rev_fdr = estimate_batch_fdr(list(reversed(probs)), fdr_threshold=0.05)
        for orig_q, rev_q in zip(fdr.q_values, reversed(rev_fdr.q_values)):
            if orig_q is None:
                self.assertIsNone(rev_q)
            else:
                self.assertAlmostEqual(orig_q, rev_q, places=12)

    def test_scenario3_mgf_multi_ce_pooling_end_to_end_and_batch_fdr(self):
        target_specs = self.pooled_specs[:4]
        records = []
        for ident, formula_str, adduct_str, charge, f10, f20, f40 in target_specs:
            precursor_mz = helpers.calc_ion_mz(formula_str, adduct_str)
            ionmode = "POSITIVE" if charge > 0 else "NEGATIVE"
            records.append(
                {
                    "title": ident,
                    "pepmass": precursor_mz,
                    "charge": charge,
                    "mslevel": 1,
                    "ionmode": ionmode,
                    "adduct": adduct_str,
                    "peaks": helpers.make_isotope_envelope(
                        formula_str, adduct_str=adduct_str, max_peaks=4
                    ),
                }
            )
            for ce_label, frags in (("10 eV", f10), ("20 eV", f20), ("40 eV", f40)):
                records.append(
                    {
                        "title": ident,
                        "pepmass": precursor_mz,
                        "charge": charge,
                        "mslevel": 2,
                        "ionmode": ionmode,
                        "adduct": adduct_str,
                        "collision_energy": ce_label,
                        "peaks": helpers.make_fragment_peaks(frags, include_isotopes=False),
                    }
                )

        noisy_specs = [
            (
                "s3_noisy_neg",
                "C21H20O12",
                "[M-H]-",
                -1,
                "NEGATIVE",
                [(77.7777, 100.0), (88.8888, 75.0), (133.3333, 55.0)],
            ),
            (
                "s3_noisy_pos",
                "C18H22N4O6",
                "[M+H]+",
                1,
                "POSITIVE",
                [(77.7777, 100.0), (111.1111, 80.0), (222.7777, 60.0)],
            ),
        ]
        for ident, formula_str, adduct_str, charge, ionmode, noise_peaks in noisy_specs:
            precursor_mz = helpers.calc_ion_mz(formula_str, adduct_str)
            records.append(
                {
                    "title": ident,
                    "pepmass": precursor_mz,
                    "charge": charge,
                    "mslevel": 1,
                    "ionmode": ionmode,
                    "adduct": adduct_str,
                    "peaks": helpers.make_isotope_envelope(
                        formula_str, adduct_str=adduct_str, max_peaks=1, include_isotopes=False
                    ),
                }
            )
            records.append(
                {
                    "title": ident,
                    "pepmass": precursor_mz,
                    "charge": charge,
                    "mslevel": 2,
                    "ionmode": ionmode,
                    "adduct": adduct_str,
                    "collision_energy": "20 eV",
                    "peaks": noise_peaks,
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = helpers.write_mgf(Path(tmpdir) / "scenario3_multi_ce.mgf", records)
            buddy = Msbuddy(helpers.make_config(ms_instr="orbitrap"))
            buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(buddy.data), 6)

            buddy.annotate_formula()
            feat_by_id = {mf.identifier: mf for mf in buddy.data}
            row_by_id = {row["identifier"]: row for row in buddy.get_summary()}

            noisy_neg_top1 = feat_by_id["s3_noisy_neg"].candidate_formula_list[0]
            noisy_pos_top1 = feat_by_id["s3_noisy_pos"].candidate_formula_list[0]
            self.assertEqual(noisy_neg_top1.exp_ms2_sum_int, 0.0)
            self.assertEqual(noisy_pos_top1.exp_ms2_sum_int, 0.0)

            for ident, expected_formula, _, _, _, _, _ in target_specs:
                top1 = feat_by_id[ident].candidate_formula_list[0]
                self.assertEqual(str(top1.formula), expected_formula)
                self.assertIsNotNone(top1.ms2_raw_explanation)
                self.assertGreaterEqual(
                    len(top1.ms2_raw_explanation),
                    4,
                    f"{ident}: expected >= 4 pooled MS2 peaks, got {len(top1.ms2_raw_explanation)}",
                )
                self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
                self.assertLessEqual(row_by_id[ident]["batch_q_value"], 0.01)
                self.assertLess(
                    row_by_id[ident]["batch_q_value"],
                    row_by_id["s3_noisy_neg"]["batch_q_value"],
                )
                self.assertLess(
                    row_by_id[ident]["batch_q_value"],
                    row_by_id["s3_noisy_pos"]["batch_q_value"],
                )
                self.assertLess(noisy_neg_top1.normed_estimated_prob, top1.normed_estimated_prob)
                self.assertLess(noisy_pos_top1.normed_estimated_prob, top1.normed_estimated_prob)


class TestTier4Scenario4AdductAutoMixedDimers(unittest.TestCase):
    """Scenario 4: Unknown-adduct (adduct='auto') mixed-adduct + dimer batch (E2E-F4, F6, F9)."""

    def test_scenario4_adduct_auto_mixed_adduct_and_dimer_batch(self):
        specs = [
            (
                "sc4_pos_mh",
                "C8H10N4O2",
                "[M+H]+",
                1,
                [("C6H8N3O", 1, 100.0), ("C5H8N3", 1, 65.0), ("C4H6N3", 1, 40.0)],
            ),
            (
                "sc4_pos_mna",
                "C15H12O5",
                "[M+Na]+",
                1,
                [("C9H8O4Na", 1, 100.0), ("C8H6O3Na", 1, 60.0), ("C7H4O4Na", 1, 45.0)],
            ),
            (
                "sc4_pos_mnh4",
                "C12H22O11",
                "[M+NH4]+",
                1,
                [
                    ("C12H23O11", 1, 100.0),
                    ("C12H21O10", 1, 75.0),
                    ("C6H13O6", 1, 60.0),
                    ("C6H11O5", 1, 50.0),
                ],
            ),
            (
                "sc4_pos_2mh",
                "C24H40O5",
                "[2M+H]+",
                1,
                [("C24H41O5", 1, 100.0), ("C24H39O4", 1, 75.0), ("C24H37O3", 1, 45.0)],
            ),
            (
                "sc4_neg_mh",
                "C14H14O3",
                "[M-H]-",
                -1,
                [("C13H13O", -1, 100.0), ("C13H11O", -1, 55.0), ("C11H9O", -1, 40.0)],
            ),
            (
                "sc4_neg_hcoo",
                "C6H12O6",
                "[M+HCOO]-",
                -1,
                [
                    ("C6H11O6", -1, 100.0),
                    ("C3H5O3", -1, 60.0),
                    ("C4H7O4", -1, 45.0),
                    ("CHO2", -1, 35.0),
                ],
            ),
        ]

        features = [
            helpers.make_feature(
                ident,
                formula_str,
                adduct_str=adduct_str,
                charge=charge,
                adduct_param="auto",
                ms1_isotopes=True,
                max_ms1_peaks=4,
                fragments=frags,
                ms2_isotopes=False,
            )
            for ident, formula_str, adduct_str, charge, frags in specs
        ]

        buddy = Msbuddy(helpers.make_config())
        buddy.add_data(features)
        buddy.annotate_formula()

        for mf, (ident, expected_formula, expected_adduct, _, _) in zip(features, specs):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {ident}")
            top1 = cands[0]
            self.assertEqual(
                str(top1.formula),
                expected_formula,
                f"{ident}: expected Top-1 {expected_formula}, got {top1.formula}",
            )
            self.assertIsNotNone(top1.adduct)
            self.assertEqual(mf.adduct.string, top1.adduct.string)

            if ident == "sc4_neg_hcoo":
                self.assertIn(mf.adduct.string, ("[M+HCOO]-", "[M+CH2O2-H]-", "[M+HCOOH-H]-"))
                self.assertEqual(str(mf.adduct.net_formula), "CHO2")
                self.assertEqual(mf.adduct.charge, -1)
            else:
                self.assertEqual(mf.adduct.string, expected_adduct)

            if ident == "sc4_pos_2mh":
                self.assertEqual(mf.adduct.m, 2)

            prob_sum = 0.0
            for cand in cands:
                helpers.assert_no_dbe_or_senior_invalid(cand.formula)
                self.assertIsNotNone(cand.adduct)
                self.assertIsNotNone(cand.normed_estimated_prob)
                self.assertGreaterEqual(cand.normed_estimated_prob, 0.0)
                self.assertLessEqual(cand.normed_estimated_prob, 1.0)
                self.assertIsNotNone(cand.posterior_error_probability)
                self.assertAlmostEqual(
                    cand.posterior_error_probability,
                    1.0 - cand.normed_estimated_prob,
                    places=9,
                )
                prob_sum += cand.normed_estimated_prob
            self.assertLessEqual(prob_sum, 1.0 + 1e-9)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.50)

        fdr_res = buddy.estimate_batch_fdr(fdr_threshold=0.05)
        summary = buddy.get_summary()
        self.assertEqual(fdr_res.eligible_count, 6)
        self.assertEqual(len(summary), 6)
        for idx, (row, mf) in enumerate(zip(summary, features)):
            self.assertIsNotNone(row["batch_q_value"])
            self.assertGreaterEqual(row["batch_q_value"], 0.0)
            self.assertLessEqual(row["batch_q_value"], 1.0)
            self.assertAlmostEqual(row["batch_q_value"], fdr_res.q_values[idx], places=9)
            self.assertEqual(row["adduct"], mf.adduct.string)


class TestTier4Scenario5CliMgfWorkflow(unittest.TestCase):
    """Scenario 5: CLI end-to-end MGF workflow with -d/--details and -p --n-cpu 2 (E2E-F3, F4, F10)."""

    def test_scenario5_cli_mgf_end_to_end_multi_mode_details_and_parallel(self):
        expected_rows = [
            ("sc5_pfos_neg", "C8HF17O3S", "[M-H]-"),
            ("sc5_chloramphenicol_neg", "C11H12Cl2N2O5", "[M-H]-"),
            ("sc5_lipid_800plus", "C82H154O10", "[M+H]+"),
            ("sc5_glycan_800plus", "C48H82O41", "[M+Na]+"),
            ("sc5_cholic_dimer", "C24H40O5", "[2M+H]+"),
            ("sc5_caf_multice", "C8H10N4O2", "[M+H]+"),
        ]

        records = [
            {
                "title": "sc5_pfos_neg",
                "pepmass": helpers.calc_ion_mz("C8HF17O3S", "[M-H]-"),
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "rt": 412.34,
                "peaks": helpers.make_isotope_envelope("C8HF17O3S", adduct_str="[M-H]-", max_peaks=4),
            },
            {
                "title": "sc5_pfos_neg",
                "pepmass": helpers.calc_ion_mz("C8HF17O3S", "[M-H]-"),
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "rt": 412.34,
                "collision_energy": "30 eV",
                "peaks": helpers.make_fragment_peaks(
                    [("FO3S", -1, 100.0), ("O3S", -1, 75.0), ("C8F17", -1, 40.0)],
                    include_isotopes=False,
                ),
            },
            {
                "title": "sc5_chloramphenicol_neg",
                "pepmass": helpers.calc_ion_mz("C11H12Cl2N2O5", "[M-H]-"),
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "rt": 285.12,
                "peaks": helpers.make_isotope_envelope(
                    "C11H12Cl2N2O5", adduct_str="[M-H]-", max_peaks=4
                ),
            },
            {
                "title": "sc5_chloramphenicol_neg",
                "pepmass": helpers.calc_ion_mz("C11H12Cl2N2O5", "[M-H]-"),
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "rt": 285.12,
                "collision_energy": "20 eV",
                "peaks": helpers.make_fragment_peaks(
                    [("C11H10Cl2NO5", -1, 100.0), ("C9H9Cl2N2O3", -1, 65.0), ("C6H4NO2", -1, 45.0)],
                    include_isotopes=False,
                ),
            },
            {
                "title": "sc5_lipid_800plus",
                "pepmass": helpers.calc_ion_mz("C82H154O10", "[M+H]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 618.45,
                "peaks": helpers.make_isotope_envelope("C82H154O10", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "sc5_lipid_800plus",
                "pepmass": helpers.calc_ion_mz("C82H154O10", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 618.45,
                "collision_energy": "35 eV",
                "peaks": helpers.make_fragment_peaks(
                    [("C55H103O6", 1, 100.0), ("C37H69O4", 1, 70.0), ("C27H51O4", 1, 45.0)],
                    include_isotopes=False,
                ),
            },
            {
                "title": "sc5_glycan_800plus",
                "pepmass": helpers.calc_ion_mz("C48H82O41", "[M+Na]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[M+Na]+",
                "rt": 105.67,
                "peaks": helpers.make_isotope_envelope("C48H82O41", adduct_str="[M+Na]+", max_peaks=4),
            },
            {
                "title": "sc5_glycan_800plus",
                "pepmass": helpers.calc_ion_mz("C48H82O41", "[M+Na]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+Na]+",
                "rt": 105.67,
                "collision_energy": "40 eV",
                "peaks": helpers.make_fragment_peaks(
                    [("C42H72O36Na", 1, 100.0), ("C36H62O31Na", 1, 80.0), ("C30H52O26Na", 1, 55.0)],
                    include_isotopes=False,
                ),
            },
            {
                "title": "sc5_cholic_dimer",
                "pepmass": helpers.calc_ion_mz("C24H40O5", "[2M+H]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[2M+H]+",
                "rt": 530.89,
                "peaks": helpers.make_isotope_envelope("C24H40O5", adduct_str="[2M+H]+", max_peaks=4),
            },
            {
                "title": "sc5_cholic_dimer",
                "pepmass": helpers.calc_ion_mz("C24H40O5", "[2M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[2M+H]+",
                "rt": 530.89,
                "collision_energy": "20 eV",
                "peaks": helpers.make_fragment_peaks(
                    [("C24H41O5", 1, 100.0), ("C24H39O4", 1, 75.0), ("C24H37O3", 1, 45.0)],
                    include_isotopes=False,
                ),
            },
            {
                "title": "sc5_caf_multice",
                "pepmass": helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 180.50,
                "peaks": helpers.make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "sc5_caf_multice",
                "pepmass": helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 180.50,
                "collision_energy": "10 eV",
                "peaks": helpers.make_fragment_peaks([("C6H8N3O", 1, 100.0)], include_isotopes=False),
            },
            {
                "title": "sc5_caf_multice",
                "pepmass": helpers.calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "rt": 180.50,
                "collision_energy": "40 eV",
                "peaks": helpers.make_fragment_peaks(
                    [("C5H8N3", 1, 80.0), ("C4H6N3", 1, 55.0)],
                    include_isotopes=False,
                ),
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = helpers.write_mgf(root / "scenario5_batch.mgf", records)
            out_dir = root / "out"
            proc = helpers.run_cli(
                [
                    "--mgf",
                    str(mgf_path),
                    "-o",
                    str(out_dir),
                    "-d",
                    "--details",
                    "-p",
                    "--n-cpu",
                    "2",
                    "--ms-instr",
                    "orbitrap",
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Job finished.", proc.stdout)

            summary_path = out_dir / "msbuddy_result_summary.tsv"
            self.assertTrue(summary_path.is_file())
            rows = helpers.parse_summary_tsv(summary_path)
            self.assertEqual(len(rows), 6)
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

            row_by_id = {row["identifier"]: row for row in rows}
            for ident, expected_formula, expected_adduct in expected_rows:
                self.assertIn(ident, row_by_id)
                row = row_by_id[ident]
                self.assertEqual(row["adduct"], expected_adduct)
                self.assertEqual(row["formula_rank_1"], expected_formula)
                for num_col in ("estimated_fdr", "posterior_error_probability", "batch_q_value"):
                    val = float(row[num_col])
                    self.assertTrue(math.isfinite(val))
                    self.assertGreaterEqual(val, 0.0)
                    self.assertLessEqual(val, 1.0)

                detail_dir = helpers.find_detail_dir(out_dir, ident)
                fr_rows = helpers.parse_formula_results_tsv(detail_dir / "formula_results.tsv")
                self.assertGreaterEqual(len(fr_rows), 1)
                self.assertEqual(fr_rows[0]["rank"], "1")
                self.assertEqual(fr_rows[0]["formula"], expected_formula)
                self.assertLessEqual(abs(float(fr_rows[0]["mz_error_ppm"])), 5.0)
                self.assertGreaterEqual(int(fr_rows[0]["explained_ms2_peak"]), 2)

                ms1_rows = helpers.parse_preprocessed_tsv(detail_dir / "ms1_preprocessed.tsv")
                ms2_rows = helpers.parse_preprocessed_tsv(detail_dir / "ms2_preprocessed.tsv")
                self.assertEqual(list(ms1_rows[0].keys()), ["raw_idx", "mz", "intensity"])
                self.assertEqual(list(ms2_rows[0].keys()), ["raw_idx", "mz", "intensity"])
                self.assertGreaterEqual(len(ms1_rows), 2)
                self.assertEqual(
                    len(ms2_rows),
                    3,
                    f"{ident}: expected 3 preprocessed MS2 peaks, got {len(ms2_rows)}",
                )


class TestTier4Scenario6RulesMultiChargeRadicals(unittest.TestCase):
    """Scenario 6: Organophosphate (O<2P), |z|>=2, radical & dbe=-0.5 ammonium mixture (E2E-F5, F7, F8, F9)."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()

    def test_scenario6_organophosphate_multicharge_radical_ammonium_mixture(self):
        specs = [
            (
                "sc6_tppo",
                "C18H15OP",
                "[M+H]+",
                1,
                "[M+H]+",
                [("C12H10OP", 1, 100.0), ("C12H8", 1, 55.0), ("C6H5", 1, 40.0)],
            ),
            (
                "sc6_tbpo",
                "C12H27OP",
                "[M+H]+",
                1,
                "[M+H]+",
                [("C8H19OP", 1, 100.0), ("C4H11OP", 1, 80.0), ("C4H9", 1, 45.0)],
            ),
            (
                "sc6_z2_pos",
                "C20H24N2O2",
                "[M+2H]2+",
                2,
                None,
                [("C9H8N", 1, 60.0), ("C10H10N", 1, 75.0), ("C19H23N2O", 1, 100.0)],
            ),
            (
                "sc6_z2_neg_sulfonate",
                "C14H14N2O6S2",
                "[M-2H]2-",
                -2,
                None,
                [("HO3S", -1, 65.0), ("C13H11N2O3S", -1, 50.0), ("C14H11N2O3S", -1, 100.0)],
            ),
            (
                "sc6_radical_frag",
                "C12H10O2",
                "[M+H]+",
                1,
                "[M+H]+",
                [("C10H8O", 1, 100.0), ("C10H8", 1, 75.0), ("C10H7O", 1, 50.0)],
            ),
            (
                "sc6_ammonium_dbe_neg_half",
                "C4H9NO4S",
                "[M+H]+",
                1,
                "[M+H]+",
                [("C2H8NO3S", 1, 100.0), ("C2H6NO2S", 1, 70.0), ("C4H8NO3S", 1, 50.0)],
            ),
        ]

        features = [
            helpers.make_feature(
                ident,
                formula_str,
                adduct_str=adduct_str,
                charge=charge,
                adduct_param=adduct_param,
                ms1_isotopes=True,
                max_ms1_peaks=4,
                fragments=frags,
                ms2_isotopes=False,
            )
            for ident, formula_str, adduct_str, charge, adduct_param, frags in specs
        ]

        feat_by_id = {mf.identifier: mf for mf in features}
        for z2_id in ("sc6_z2_pos", "sc6_z2_neg_sulfonate"):
            ms1_mz = feat_by_id[z2_id].ms1_raw.mz_array
            self.assertGreaterEqual(len(ms1_mz), 2)
            spacing = float(ms1_mz[1] - ms1_mz[0])
            self.assertGreaterEqual(spacing, 0.49)
            self.assertLessEqual(spacing, 0.51)

        buddy = Msbuddy(helpers.make_config())
        buddy.add_data(features)
        buddy.annotate_formula()

        for mf, (ident, expected_formula, expected_adduct, _, _, _) in zip(features, specs):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {ident}")
            for cand in cands:
                helpers.assert_no_dbe_or_senior_invalid(cand.formula)

            top1 = cands[0]
            self.assertEqual(
                str(top1.formula),
                expected_formula,
                f"{ident}: expected Top-1 {expected_formula}, got {top1.formula}",
            )
            self.assertTrue(top1.db_existed)
            if ident not in ("sc6_tppo", "sc6_tbpo"):
                self.assertIsNotNone(top1.exp_ms2_sum_int)
                self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.90)
                self.assertIsNotNone(top1.ms2_raw_explanation)
                self.assertIsNotNone(top1.normed_estimated_prob)
                self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)

            if ident in ("sc6_z2_pos", "sc6_z2_neg_sulfonate"):
                self.assertIsNotNone(top1.adduct)
                self.assertEqual(top1.adduct.string, expected_adduct)
                self.assertEqual(len(top1.ms2_raw_explanation), 3)

        # Specific |z| >= 2 fragment > precursor m/z survival
        z2_pos_frags = [str(f) for f in feat_by_id["sc6_z2_pos"].candidate_formula_list[0].ms2_raw_explanation.explanation_list]
        self.assertIn("C19H23N2O", z2_pos_frags)
        z2_neg_frags = [str(f) for f in feat_by_id["sc6_z2_neg_sulfonate"].candidate_formula_list[0].ms2_raw_explanation.explanation_list]
        self.assertIn("C13H11N2O3S", z2_neg_frags)
        self.assertIn("C14H11N2O3S", z2_neg_frags)

        # Specific odd-DBE radical fragment and clean v1.0 DB verification
        rad_frags = [str(f) for f in feat_by_id["sc6_radical_frag"].candidate_formula_list[0].ms2_raw_explanation.explanation_list]
        self.assertIn("C10H8O", rad_frags)
        self.assertIn("C10H8", rad_frags)
        rad_exists, _ = check_formula_existence(
            Formula.from_string("C10H8").array.copy(), pos_mode=True, frag=True, gd=self.gd
        )
        self.assertTrue(rad_exists)
        near_c10h7 = query_neutral_mass(
            helpers.calc_exact_mass("C10H7", 0), 1e-3, ppm=False, halogen=True, gd=self.gd
        )
        self.assertEqual([str(item) for item in near_c10h7 if item.dbe % 1.0 != 0.0], [])

        # Specific dbe = -0.5 S-bearing ammonium/taurine fragment annotation & public assign_subformula
        amm_mf = feat_by_id["sc6_ammonium_dbe_neg_half"]
        self.assertEqual(len(amm_mf.ms2_processed), 3)
        amm_top1 = amm_mf.candidate_formula_list[0]
        self.assertEqual(len(amm_top1.ms2_raw_explanation), 3)
        amm_frags = [str(f) for f in amm_top1.ms2_raw_explanation.explanation_list]
        self.assertIn("C2H8NO3S", amm_frags)
        self.assertIn("C2H6NO2S", amm_frags)
        self.assertIn("C4H8NO3S", amm_frags)
        sub_mzs = [
            helpers.calc_exact_mass("C2H8NO3S", 1),
            helpers.calc_exact_mass("C2H6NO2S", 1),
            helpers.calc_exact_mass("C4H8NO3S", 1),
        ]
        sub_res = assign_subformula(
            sub_mzs,
            "C4H9NO4S",
            "[M+H]+",
            ms2_tol=0.01,
            ppm=False,
            dbe_cutoff=-0.5,
        )
        self.assertEqual(len(sub_res), 3)
        self.assertIn("C2H8NO3S", [fr.formula for fr in sub_res[0].formulas])
        self.assertIn("C2H6NO2S", [fr.formula for fr in sub_res[1].formulas])
        self.assertIn("C4H8NO3S", [fr.formula for fr in sub_res[2].formulas])
        sub_res_zero = assign_subformula(
            sub_mzs,
            "C4H9NO4S",
            "[M+H]+",
            ms2_tol=0.01,
            ppm=False,
            dbe_cutoff=0.0,
        )
        self.assertEqual([fr.formula for fr in sub_res_zero[0].formulas], [])

        # Batch FDR
        fdr_res = buddy.estimate_batch_fdr(fdr_threshold=0.05)
        summary = buddy.get_summary()
        self.assertEqual(fdr_res.eligible_count, 6)
        self.assertEqual(len(summary), 6)
        for idx, row in enumerate(summary):
            self.assertIsNotNone(row["batch_q_value"])
            self.assertGreaterEqual(row["batch_q_value"], 0.0)
            self.assertLessEqual(row["batch_q_value"], 1.0)
            self.assertAlmostEqual(row["batch_q_value"], fdr_res.q_values[idx], places=9)

        # mass_to_formula O<2P support
        tppo_hits = [
            res.formula
            for res in buddy.mass_to_formula(helpers.calc_exact_mass("C18H15OP"), mass_tol=5.0, ppm=True)
        ]
        tbpo_hits = [
            res.formula
            for res in buddy.mass_to_formula(helpers.calc_exact_mass("C12H27OP"), mass_tol=5.0, ppm=True)
        ]
        self.assertIn("C18H15OP", tppo_hits)
        self.assertIn("C12H27OP", tbpo_hits)


if __name__ == "__main__":
    unittest.main()
