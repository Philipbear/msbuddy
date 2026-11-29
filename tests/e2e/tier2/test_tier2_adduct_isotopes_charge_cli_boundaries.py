"""Tier 2 E2E boundary, corner, and invalid-input tests for E2E-F4, E2E-F6, E2E-F7, E2E-F8, E2E-F9, and E2E-F10."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msbuddy.load as msb_load
import msbuddy.main_cmd as msb_main_cmd
from msbuddy import (
    Adduct,
    Formula,
    MetaFeature,
    Msbuddy,
    UnsupportedElementError,
    estimate_batch_fdr,
)
from msbuddy.base import CandidateFormula

from tests.e2e.helpers import (
    calc_ion_mz,
    find_detail_dir,
    make_config,
    make_feature,
    make_fragment_peaks,
    make_isotope_envelope,
    make_ms2_spectrum,
    make_spectrum,
    parse_formula_results_tsv,
    parse_summary_tsv,
    run_cli,
    write_mgf,
    write_usi_csv,
)


class TestTier2AdductBoundaries(unittest.TestCase):
    """E2E-F4: adduct defaults across polarities/|z|>=2, malformed fallback, charge mismatch & auto."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def _assert_top1(self, mf: MetaFeature, expected_formula: str, expected_adduct: str = None):
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands, f"candidate_formula_list is None for {mf.identifier}")
        self.assertGreater(len(cands), 0, f"No candidates returned for {mf.identifier}")
        top1 = cands[0]
        self.assertEqual(str(top1.formula), expected_formula)
        if expected_adduct is not None:
            self.assertIsNotNone(top1.adduct, f"top1.adduct is None for {mf.identifier}")
            self.assertEqual(top1.adduct.string, expected_adduct)
        return top1

    def test_f4_adduct_none_defaults_across_pos_neg_and_multicharge(self):
        cases = [
            ("C8H10N4O2", 1, "[M+H]+", {"H": 1}),
            ("C13H18O2", -1, "[M-H]-", {"H": -1}),
            ("C20H24N2O2", 2, "[M+2H]2+", {"H": 2}),
            ("C16H20N2O6", -2, "[M-2H]2-", {"H": -2}),
            ("C30H48N6O6", 3, "[M+3H]3+", {"H": 3}),
            ("C24H30N6O12", -3, "[M-3H]3-", {"H": -3}),
        ]
        for idx, (formula_str, q, expected_str, expected_net) in enumerate(cases):
            mf = make_feature(
                f"f4_none_{idx}",
                formula_str,
                adduct_str=expected_str,
                adduct_param=None,
                charge=q,
                ms1_isotopes=False,
                fragments=None,
            )
            self.assertEqual(mf.adduct.string, expected_str)
            self.assertEqual(mf.adduct.charge, q)
            self.assertEqual(mf.adduct.m, 1)
            self.assertEqual(mf.adduct.net_formula.composition, expected_net)

        z3_neg = make_feature(
            "f4_none_z3_neg_annot",
            "C24H30N6O12",
            adduct_str="[M-3H]3-",
            adduct_param=None,
            charge=-3,
            ms1_isotopes=True,
            fragments=[("C7H7N2O3", -1, 60.0), ("C16H19N4O8", -1, 100.0)],
        )
        self.buddy.add_data(z3_neg)
        self.buddy.annotate_formula()
        top1 = self._assert_top1(z3_neg, "C24H30N6O12", expected_adduct="[M-3H]3-")
        self.assertIsNotNone(top1.exp_ms2_sum_int)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f4_invalid_adduct_strings_and_unsupported_elements(self):
        for bad in ("M+H+", "[M+H]0+", "[0M+H]+", "", "[M+H"):
            with self.assertRaises(ValueError):
                self.buddy.mz_to_formula(195.087652, adduct=bad)

        for unsup in ("[M+Fe]+", "[M+Li]+", "[M+Si]+", "[M+TFA+Fe]+"):
            with self.assertRaises(UnsupportedElementError):
                self.buddy.mz_to_formula(217.069596, adduct=unsup)
            with self.assertRaises(UnsupportedElementError):
                MetaFeature("bad_el", 217.069596, 1, adduct=unsup)

    def test_f4_adduct_auto_disambiguates_sodiated_vs_protonated_and_dimer_decoys(self):
        query_a = make_feature(
            "auto_c25_na",
            "C25H42O11",
            adduct_str="[M+Na]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C19H32O6Na", 1, 100.0),
                ("C13H22O6Na", 1, 80.0),
                ("C12H20O5Na", 1, 55.0),
            ],
        )
        query_b = make_feature(
            "auto_c18_na",
            "C18H32O16",
            adduct_str="[M+Na]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C12H22O11Na", 1, 100.0),
                ("C12H20O10Na", 1, 80.0),
                ("C6H12O6Na", 1, 60.0),
                ("C6H10O5Na", 1, 40.0),
            ],
        )
        self.buddy.add_data([query_a, query_b])
        self.buddy.annotate_formula()

        for feat, expected in ((query_a, "C25H42O11"), (query_b, "C18H32O16")):
            top1 = self._assert_top1(feat, expected, expected_adduct="[M+Na]+")
            self.assertEqual(feat.adduct.string, "[M+Na]+")
            self.assertIsNotNone(top1.exp_ms2_sum_int)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f4_malformed_adduct_fallback_vs_report_invalid(self):
        malformed_cases = [
            ("[M+H]0+", True, "[M+H]+"),
            ("[M-H]0-", False, "[M-H]-"),
            ("[M-H]-", True, "[M+H]+"),
            ("[M+H]+", False, "[M-H]-"),
            ("[M++H]+", True, "[M+H]+"),
        ]
        for adduct_str, pos_mode, expected_fb in malformed_cases:
            fb = Adduct(adduct_str, pos_mode, report_invalid=False)
            self.assertEqual(fb.string, expected_fb)
            self.assertEqual(fb.m, 1)
            self.assertEqual(fb.charge, 1 if pos_mode else -1)
            with self.assertRaises(ValueError):
                Adduct(adduct_str, pos_mode, report_invalid=True)

        mf_fb = MetaFeature(
            "mf_fb",
            calc_ion_mz("C8H10N4O2", "[M+H]+"),
            1,
            adduct="[M+H]0+",
            ms1=make_spectrum(
                make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4)
            ),
            ms2=make_ms2_spectrum([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 60.0)]),
        )
        self.assertEqual(mf_fb.adduct.string, "[M+H]+")
        self.buddy.add_data(mf_fb)
        self.buddy.annotate_formula()
        self._assert_top1(mf_fb, "C8H10N4O2", expected_adduct="[M+H]+")

    def test_f4_charge_mismatch_uses_adduct_charge(self):
        with self.assertLogs(level="WARNING") as log_ctx:
            mf_pos = make_feature(
                "mismatch_pos",
                "C8H10N4O2",
                adduct_str="[M+H]+",
                charge=2,
                ms1_isotopes=True,
                fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)],
            )
            mf_neg = make_feature(
                "mismatch_neg",
                "C16H20N2O6",
                adduct_str="[M-2H]2-",
                charge=-1,
                ms1_isotopes=True,
                fragments=[("C7H6NO2", -1, 70.0), ("C14H15N2O4", -1, 100.0)],
            )
        self.assertTrue(any("differs from adduct" in msg for msg in log_ctx.output))
        self.assertEqual(mf_pos.adduct.charge, 1)
        self.assertEqual(mf_neg.adduct.charge, -2)

        self.buddy.add_data([mf_pos, mf_neg])
        self.buddy.annotate_formula()
        self._assert_top1(mf_pos, "C8H10N4O2", expected_adduct="[M+H]+")
        neg_top1 = self._assert_top1(mf_neg, "C16H20N2O6", expected_adduct="[M-2H]2-")
        self.assertIsNotNone(neg_top1.exp_ms2_sum_int)
        self.assertGreaterEqual(neg_top1.exp_ms2_sum_int, 0.95)

    def test_f4_adduct_alias_expansion_and_auto_case_whitespace(self):
        alias_cases = [
            ("[M+FA-H]-", False, "[M+HCOOH-H]-", {"C": 1, "H": 1, "O": 2}),
            ("[M+HAc-H]-", False, "[M+CH3COOH-H]-", {"C": 2, "H": 3, "O": 2}),
            ("[M+ACN+H]+", True, "[M+C2H3N+H]+", {"C": 2, "H": 4, "N": 1}),
            ("[M+DMSO+H]+", True, "[M+C2H6OS+H]+", {"C": 2, "H": 7, "O": 1, "S": 1}),
            ("[M+TFA-H]-", False, "[M+CF3COOH-H]-", {"C": 2, "F": 3, "O": 2}),
        ]
        for raw_str, pos_mode, expected_str, expected_net in alias_cases:
            ad = Adduct(raw_str, pos_mode, report_invalid=True)
            self.assertEqual(ad.string, expected_str)
            self.assertEqual(ad.net_formula.composition, expected_net)

        mf_auto = make_feature(
            "auto_ws",
            "C12H22O11",
            adduct_str="[M+Cl]-",
            adduct_param=" AUTO ",
            charge=-1,
            ms1_isotopes=True,
            fragments=[
                ("C12H21O11", -1, 100.0),
                ("C6H11O6", -1, 70.0),
                ("C6H9O5", -1, 50.0),
            ],
        )
        self.assertTrue(mf_auto.adduct_auto)
        self.buddy.add_data(mf_auto)
        self.buddy.annotate_formula()
        self._assert_top1(mf_auto, "C12H22O11", expected_adduct="[M+Cl]-")
        self.assertEqual(mf_auto.adduct.string, "[M+Cl]-")


class TestTier2DimerBoundaries(unittest.TestCase):
    """E2E-F6: monomer-aware dimer boundaries, exact isobaric ties, >1500 Da & invalid multipliers."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def _assert_top1(self, mf: MetaFeature, expected_formula: str):
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands, f"candidate_formula_list is None for {mf.identifier}")
        self.assertGreater(len(cands), 0, f"No candidates returned for {mf.identifier}")
        top1 = cands[0]
        self.assertEqual(str(top1.formula), expected_formula)
        return top1

    def test_f6_2m_plus_h_monomer_peaks_break_exact_isobaric_tie_vs_monomer_decoy(self):
        mf = make_feature(
            "f6_tie_pos",
            "C12H16O4",
            adduct_str="[2M+H]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C12H17O4", 1, 100.0),
                ("C10H11O3", 1, 60.0),
                ("C8H9O2", 1, 40.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = self._assert_top1(mf, "C12H16O4")
        self.assertEqual(mf.adduct.string, "[2M+H]+")
        self.assertEqual(mf.adduct.m, 2)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f6_2m_minus_h_monomer_peaks_break_exact_isobaric_tie_vs_monomer_decoy(self):
        mf = make_feature(
            "f6_tie_neg",
            "C12H16O4",
            adduct_str="[2M-H]-",
            adduct_param="auto",
            charge=-1,
            ms1_isotopes=True,
            fragments=[
                ("C12H15O4", -1, 100.0),
                ("C10H11O3", -1, 55.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = self._assert_top1(mf, "C12H16O4")
        self.assertEqual(mf.adduct.string, "[2M-H]-")
        self.assertEqual(mf.adduct.m, 2)
        self.assertEqual(mf.adduct.charge, -1)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f6_2m_neutral_loss_vs_no_monomer_fragments_scoring_contrast(self):
        mf_with_mono = make_feature(
            "f6_with_mono",
            "C12H16O4",
            adduct_str="[2M+H]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[("C12H17O4", 1, 100.0), ("C10H11O3", 1, 60.0)],
        )
        mf_no_mono = make_feature(
            "f6_no_mono",
            "C12H16O4",
            adduct_str="[2M+H]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[("C20H25O7", 1, 100.0), ("C18H21O6", 1, 65.0)],
        )
        self.buddy.add_data([mf_with_mono, mf_no_mono])
        self.buddy.annotate_formula()

        with_top = self._assert_top1(mf_with_mono, "C12H16O4")
        self.assertEqual(mf_with_mono.adduct.string, "[2M+H]+")

        no_mono_cands = mf_no_mono.candidate_formula_list
        self.assertIsNotNone(no_mono_cands)
        self.assertGreater(len(no_mono_cands), 0)
        dimer_cands = [
            c
            for c in no_mono_cands
            if str(c.formula) == "C12H16O4"
            and c.adduct is not None
            and c.adduct.string == "[2M+H]+"
        ]
        self.assertGreater(len(dimer_cands), 0)
        self.assertIsNotNone(with_top.normed_estimated_prob)
        self.assertIsNotNone(dimer_cands[0].normed_estimated_prob)
        self.assertGreater(with_top.normed_estimated_prob, dimer_cands[0].normed_estimated_prob)

    def test_f6_2m_plus_na_and_2m_plus_nh4_high_mz_boundary_above_1500da(self):
        mf_na = make_feature(
            "f6_2m_na_2003",
            "C36H62O31",
            adduct_str="[2M+Na]+",
            ms1_isotopes=True,
            fragments=[("C36H62O31Na", 1, 100.0), ("C18H32O16Na", 1, 65.0)],
        )
        mf_nh4 = make_feature(
            "f6_2m_nh4_1998",
            "C36H62O31",
            adduct_str="[2M+NH4]+",
            ms1_isotopes=True,
            fragments=[("C36H66NO31", 1, 100.0), ("C36H63O31", 1, 70.0)],
        )
        for mf in (mf_na, mf_nh4):
            self.assertGreater(mf.mz, 1500.0)
            self.assertLess(mf.mz, 5000.0)

        self.buddy.add_data([mf_na, mf_nh4])
        self.buddy.annotate_formula()
        for mf in (mf_na, mf_nh4):
            top1 = self._assert_top1(mf, "C36H62O31")
            self.assertEqual(mf.adduct.m, 2)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f6_2m_plus_na_and_2m_plus_nh4_tight_fticr_boundary(self):
        fticr_buddy = Msbuddy(make_config(ms_instr="fticr"))
        mf_na = make_feature(
            "f6_fticr_na",
            "C24H40O5",
            adduct_str="[2M+Na]+",
            ms1_isotopes=True,
            fragments=[("C24H40O5Na", 1, 100.0), ("C24H38O4Na", 1, 65.0)],
            mz_jitter_ppm=1.0,
            seed=11,
        )
        mf_nh4 = make_feature(
            "f6_fticr_nh4",
            "C24H40O5",
            adduct_str="[2M+NH4]+",
            ms1_isotopes=True,
            fragments=[("C24H44NO5", 1, 100.0), ("C24H41O5", 1, 75.0)],
            mz_jitter_ppm=1.0,
            seed=12,
        )
        fticr_buddy.add_data([mf_na, mf_nh4])
        fticr_buddy.annotate_formula()
        for mf in (mf_na, mf_nh4):
            top1 = self._assert_top1(mf, "C24H40O5")
            self.assertIsNotNone(top1.mz_error)
            self.assertLessEqual(abs(top1.mz_error), 2.0)
            self.assertEqual(mf.adduct.m, 2)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f6_invalid_dimer_strings_and_zero_multiplier(self):
        for bad_mult in ("[0M+H]+", "[2M+H]0+"):
            with self.assertRaises(ValueError):
                Adduct(bad_mult, pos_mode=True, report_invalid=True)
            with self.assertRaises(ValueError):
                self.buddy.mz_to_formula(393.1544, adduct=bad_mult)
            fb = Adduct(bad_mult, pos_mode=True, report_invalid=False)
            self.assertEqual(fb.string, "[M+H]+")
            self.assertEqual(fb.m, 1)
            self.assertEqual(fb.charge, 1)

        for bad_syntax in ("[-1M+H]+", "[2.5M+H]+", "[M*2+H]+"):
            with self.assertRaises(UnsupportedElementError):
                Adduct(bad_syntax, pos_mode=True, report_invalid=True)
            with self.assertRaises(UnsupportedElementError):
                Adduct(bad_syntax, pos_mode=True, report_invalid=False)
            with self.assertRaises(UnsupportedElementError):
                self.buddy.mz_to_formula(393.1544, adduct=bad_syntax)


class TestTier2IsolationWindowBoundaries(unittest.TestCase):
    """E2E-F7: ~1 Da isolation-window MS2 vs full isotope window boundaries."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def _assert_top1(self, mf: MetaFeature, expected_formula: str):
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands, f"candidate_formula_list is None for {mf.identifier}")
        self.assertGreater(len(cands), 0, f"No candidates returned for {mf.identifier}")
        top1 = cands[0]
        self.assertEqual(str(top1.formula), expected_formula)
        return top1

    def test_f7_1da_cl2_s_molecule_not_penalized_against_non_halogenated_decoys(self):
        mf_cl2s = make_feature(
            "f7_cl2s",
            "C14H16Cl2N2O4S",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[
                ("C14H15Cl2N2O3S", 1, 100.0),
                ("C10H10Cl2NO2S", 1, 70.0),
                ("C7H5Cl2", 1, 45.0),
            ],
            ms2_isotopes=False,
        )
        mf_cl2 = make_feature(
            "f7_cl2",
            "C12H14Cl2O3",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[
                ("C10H11Cl2O2", 1, 100.0),
                ("C8H7Cl2O", 1, 60.0),
                ("C7H5Cl2", 1, 40.0),
            ],
            ms2_isotopes=False,
        )
        self.buddy.add_data([mf_cl2s, mf_cl2])
        self.buddy.annotate_formula()

        for feat, expected in ((mf_cl2s, "C14H16Cl2N2O4S"), (mf_cl2, "C12H14Cl2O3")):
            top1 = self._assert_top1(feat, expected)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f7_1da_ms2_with_spurious_noise_peaks(self):
        peaks = make_fragment_peaks([("C10H11Cl2O2", 1, 100.0), ("C8H7Cl2O", 1, 60.0)]) + [
            (101.1234, 15.0),
            (133.4567, 12.0),
            (177.7777, 10.0),
        ]
        mf = MetaFeature(
            "f7_1da_noisy",
            calc_ion_mz("C12H14Cl2O3", "[M+H]+"),
            1,
            adduct="[M+H]+",
            ms1=None,
            ms2=make_spectrum(peaks),
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = self._assert_top1(mf, "C12H14Cl2O3")
        self.assertGreater(top1.exp_ms2_sum_int, 0.70)
        self.assertLess(top1.exp_ms2_sum_int, 0.95)
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)

    def test_f7_full_window_ms1_ms2_isotopes_strictly_boosts_confidence_over_1da(self):
        frags = [("C10H12BrN2O", 1, 100.0), ("C6H8NO2S", 1, 55.0)]
        narrow_mf = make_feature(
            "f7_br_narrow",
            "C16H19BrN2O3S",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=frags,
            ms2_isotopes=False,
        )
        full_mf = make_feature(
            "f7_br_full",
            "C16H19BrN2O3S",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=frags,
            ms2_isotopes=True,
        )
        self.buddy.add_data([narrow_mf, full_mf])
        self.buddy.annotate_formula()

        narrow_top = self._assert_top1(narrow_mf, "C16H19BrN2O3S")
        full_top = self._assert_top1(full_mf, "C16H19BrN2O3S")
        self.assertIsNotNone(full_top.ms1_isotope_similarity)
        self.assertGreaterEqual(full_top.ms1_isotope_similarity, 0.90)
        self.assertGreaterEqual(full_top.normed_estimated_prob, 0.95)
        self.assertGreater(
            full_top.normed_estimated_prob,
            narrow_top.normed_estimated_prob + 0.05,
        )

    def test_f7_zero_peak_ms2_spectrum_falls_back_to_ms1_isotope_and_mass(self):
        empty_ms2 = make_feature(
            "f7_empty_ms2",
            "C12H14Cl2O3",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[],
            ms2_isotopes=False,
        )
        none_ms2 = make_feature(
            "f7_none_ms2",
            "C12H14Cl2O3",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=None,
            ms2_isotopes=False,
        )
        self.buddy.add_data([empty_ms2, none_ms2])
        self.buddy.annotate_formula()

        empty_top = self._assert_top1(empty_ms2, "C12H14Cl2O3")
        none_top = self._assert_top1(none_ms2, "C12H14Cl2O3")
        self.assertEqual(empty_top.exp_ms2_sum_int, 0.0)
        self.assertEqual(none_top.exp_ms2_sum_int, 0.0)
        self.assertGreaterEqual(empty_top.ms1_isotope_similarity, 0.95)
        self.assertGreaterEqual(none_top.ms1_isotope_similarity, 0.95)
        self.assertAlmostEqual(
            empty_top.normed_estimated_prob, none_top.normed_estimated_prob, places=6
        )

    def test_f7_extreme_halogen_counts_br2_and_cl3_under_1da_ms2(self):
        br2 = make_feature(
            "f7_br2_1da",
            "C14H14Br2O2",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[("C12H11Br2O", 1, 100.0), ("C8H7Br2", 1, 60.0)],
            ms2_isotopes=False,
        )
        cl3 = make_feature(
            "f7_cl3_1da",
            "C12H10Cl3NO2",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[("C10H9Cl3N", 1, 100.0), ("C7H4Cl3", 1, 55.0)],
            ms2_isotopes=False,
        )
        self.buddy.add_data([br2, cl3])
        self.buddy.annotate_formula()
        for feat, expected in ((br2, "C14H14Br2O2"), (cl3, "C12H10Cl3NO2")):
            top1 = self._assert_top1(feat, expected)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f7_negative_mode_1da_chlorinated_no_frag_isotopes(self):
        mf = make_feature(
            "f7_neg_cl2_1da",
            "C11H12Cl2N2O5",
            adduct_str="[M-H]-",
            ms1_isotopes=False,
            fragments=[("C11H10Cl2NO5", -1, 100.0), ("C9H9Cl2N2O3", -1, 60.0)],
            ms2_isotopes=False,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = self._assert_top1(mf, "C11H12Cl2N2O5")
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)


class TestTier2MultiplyChargedAndPoolingBoundaries(unittest.TestCase):
    """E2E-F8: |z|>=2 de-precursor boundaries, invalid charge/mz, bounds & MGF multi-scan pooling."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def _assert_top1(self, mf: MetaFeature, expected_formula: str):
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands, f"candidate_formula_list is None for {mf.identifier}")
        self.assertGreater(len(cands), 0, f"No candidates returned for {mf.identifier}")
        top1 = cands[0]
        self.assertEqual(str(top1.formula), expected_formula)
        return top1

    def test_f8_doubly_charged_high_mz_fragments_and_2mz_deprecursor_boundary(self):
        mz = calc_ion_mz("C20H24N2O2", "[M+2H]2+")
        frag_peaks = make_fragment_peaks(
            [("C9H8N", 1, 60.0), ("C19H23N2O", 1, 100.0)]
        )
        ms2 = make_spectrum(frag_peaks + [(mz, 90.0), (2.0 * mz, 85.0)])
        mf = MetaFeature(
            "f8_z2_bounds",
            mz,
            2,
            ms1=make_spectrum(
                make_isotope_envelope("C20H24N2O2", adduct_str="[M+2H]2+", max_peaks=4)
            ),
            ms2=ms2,
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()

        self.assertIsNotNone(mf.ms2_processed)
        self.assertEqual(len(mf.ms2_processed), 2)
        top1 = self._assert_top1(mf, "C20H24N2O2")
        self.assertIsNotNone(top1.adduct)
        self.assertEqual(top1.adduct.string, "[M+2H]2+")
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
        self.assertIsNotNone(top1.ms2_raw_explanation)
        self.assertEqual(len(top1.ms2_raw_explanation), 2)

    def test_f8_invalid_charges_and_nonfinite_mz_raise_value_error(self):
        for bad_charge in (0, 1.5, -2.5, float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                MetaFeature("bad_charge", 200.0, bad_charge)

        for bad_mz in (0.0, -100.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                MetaFeature("bad_mz", bad_mz, 1)

    def test_f8_precursor_mz_bounds_below_1_and_at_5000_filtered_out(self):
        self.buddy.add_data([MetaFeature("at_1", 1.0, 1), MetaFeature("at_5000", 5000.0, 1)])
        with self.assertRaises(ValueError) as ctx:
            self.buddy.annotate_formula()
        self.assertIn("No data loaded", str(ctx.exception))

        self.buddy.clear_data()
        valid_caf = make_feature(
            "valid_caf",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0)],
        )
        self.buddy.add_data(
            [MetaFeature("at_1", 1.0, 1), valid_caf, MetaFeature("at_5000", 5000.0, 1)]
        )
        self.buddy.annotate_formula()
        self.assertEqual(len(self.buddy.data), 1)
        self._assert_top1(self.buddy.data[0], "C8H10N4O2")

    def test_f8_mgf_noisy_first_scan_pooled_with_rich_scans(self):
        precursor_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        records = [
            {
                "title": "caf_noisy_pool",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "peaks": make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "caf_noisy_pool",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "10 eV",
                "peaks": [(77.7777, 10.0)],
            },
            {
                "title": "caf_noisy_pool",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "20 eV",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 70.0)]),
            },
            {
                "title": "caf_noisy_pool",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "40 eV",
                "peaks": make_fragment_peaks([("C4H5N2O", 1, 80.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "noisy_first_pool.mgf", records)
            self.buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(self.buddy.data), 1)
            self.buddy.annotate_formula()
            top1 = self._assert_top1(self.buddy.data[0], "C8H10N4O2")
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.50)
            self.assertLess(top1.exp_ms2_sum_int, 0.99)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)

    def test_f8_mgf_empty_first_scan_pooled_with_rich_scan(self):
        precursor_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        records = [
            {
                "title": "caf_empty_first",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "peaks": make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "caf_empty_first",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "10 eV",
                "peaks": [],
            },
            {
                "title": "caf_empty_first",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "20 eV",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0)]),
            },
            {
                "title": "caf_empty_first",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "30 eV",
                "peaks": make_fragment_peaks([("C5H7N3", 1, 65.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "empty_first_pool.mgf", records)
            self.buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(self.buddy.data), 1)
            self.buddy.annotate_formula()
            top1 = self._assert_top1(self.buddy.data[0], "C8H10N4O2")
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 2)

    def test_f8_mgf_multi_ce_four_scans_same_identifier_pooling(self):
        precursor_mz = calc_ion_mz("C9H11NO2", "[M+H]+")
        records = [
            {
                "title": "phe_4ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "peaks": make_isotope_envelope("C9H11NO2", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "phe_4ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "10 eV",
                "peaks": make_fragment_peaks([("C8H10N", 1, 100.0)]),
            },
            {
                "title": "phe_4ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "20 eV",
                "peaks": make_fragment_peaks([("C8H8NO", 1, 80.0)]),
            },
            {
                "title": "phe_4ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "30 eV",
                "peaks": make_fragment_peaks([("C7H7", 1, 70.0)]),
            },
            {
                "title": "phe_4ce",
                "pepmass": precursor_mz,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "40 eV",
                "peaks": make_fragment_peaks([("C6H6N", 1, 60.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "phe_4ce.mgf", records)
            self.buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(self.buddy.data), 1)
            self.buddy.annotate_formula()
            top1 = self._assert_top1(self.buddy.data[0], "C9H11NO2")
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.90)


class TestTier2ConfidenceAndFdrBoundaries(unittest.TestCase):
    """E2E-F9: Batch FDR boundary thresholds, tie grouping, None handling & invalid inputs."""

    def test_f9_estimate_batch_fdr_threshold_zero_one_and_invalid_inputs(self):
        res0 = estimate_batch_fdr([1.0, 0.99, 0.80], fdr_threshold=0.0)
        self.assertEqual(res0.selected, (True, False, False))
        self.assertEqual(res0.selected_count, 1)
        self.assertEqual(res0.estimated_fdr, 0.0)

        res1 = estimate_batch_fdr([0.90, 0.10, None], fdr_threshold=1.0)
        self.assertEqual(res1.selected, (True, True, False))
        self.assertEqual(res1.selected_count, 2)
        self.assertEqual(res1.eligible_count, 2)

        for bad_thresh in (-0.01, 1.01, True, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                estimate_batch_fdr([0.9, 0.8], fdr_threshold=bad_thresh)

        for bad_probs in (
            "0.9",
            [True],
            [-0.01],
            [1.01],
            [float("nan")],
            [float("inf")],
        ):
            with self.assertRaises(ValueError):
                estimate_batch_fdr(bad_probs, fdr_threshold=0.05)

    def test_f9_estimate_batch_fdr_ties_never_split_across_threshold(self):
        probs = [0.99, 0.92, 0.92, 0.92, 0.50]
        res_05 = estimate_batch_fdr(probs, fdr_threshold=0.05)
        self.assertEqual(res_05.selected, (True, False, False, False, False))
        self.assertEqual(res_05.selected_count, 1)

        res_exact = estimate_batch_fdr(probs, fdr_threshold=0.0625)
        self.assertEqual(res_exact.selected, (True, True, True, True, False))
        self.assertEqual(res_exact.selected_count, 4)
        self.assertAlmostEqual(res_exact.q_values[1], 0.0625, places=12)
        self.assertAlmostEqual(res_exact.q_values[2], 0.0625, places=12)
        self.assertAlmostEqual(res_exact.q_values[3], 0.0625, places=12)

    def test_f9_none_and_empty_candidate_lists_preserved_as_unselected(self):
        direct = estimate_batch_fdr([None, 0.98, None, 0.90], fdr_threshold=0.05)
        self.assertIsNone(direct.q_values[0])
        self.assertIsNone(direct.q_values[2])
        self.assertEqual(direct.selected, (False, True, False, False))
        self.assertEqual(direct.eligible_count, 2)

        buddy = Msbuddy(make_config())
        q_ok = make_feature(
            "q_ok",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0)],
        )
        q_zero = MetaFeature("q_zero", 1.5, 1)
        buddy.add_data([q_ok, q_zero])
        buddy.annotate_formula()

        fdr_res = buddy.estimate_batch_fdr(fdr_threshold=0.05)
        self.assertIsNone(fdr_res.q_values[1])
        self.assertFalse(fdr_res.selected[1])
        self.assertEqual(fdr_res.eligible_count, 1)

        summary = buddy.get_summary()
        self.assertIsNone(summary[1]["batch_q_value"])

    def test_f9_batch_q_value_invariant_across_batch_sizes_and_batch_size_1_fallback(self):
        self.assertEqual(make_config(batch_size=1).batch_size, 1000)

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
                MetaFeature("q_zero", 1.5, 1),
            ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            rows_by_bs = {}
            for bs in (2, 3, 5):
                out_dir = root / f"bs_{bs}"
                buddy = Msbuddy(make_config(batch_size=bs))
                buddy.add_data(_build_queries())
                buddy.annotate_formula_cmd(out_dir, write_details=False)
                rows = parse_summary_tsv(out_dir / "msbuddy_result_summary.tsv")
                self.assertEqual(len(rows), 5)
                rows_by_bs[bs] = rows

            ref_rows = rows_by_bs[5]
            for bs in (2, 3):
                for row, ref in zip(rows_by_bs[bs], ref_rows):
                    self.assertEqual(row["identifier"], ref["identifier"])
                    if row["identifier"] == "q_zero":
                        self.assertEqual(row["batch_q_value"], "")
                        self.assertEqual(ref["batch_q_value"], "")
                    else:
                        self.assertAlmostEqual(
                            float(row["batch_q_value"]),
                            float(ref["batch_q_value"]),
                            places=9,
                        )

    def test_f9_unannotated_engine_and_uncalibrated_candidates_raise_value_error(self):
        buddy = Msbuddy(make_config())
        with self.assertRaises(ValueError):
            buddy.get_summary()
        with self.assertRaises(ValueError):
            buddy.estimate_batch_fdr()

        buddy.data = []
        with self.assertRaises(ValueError):
            buddy.get_summary()
        with self.assertRaises(ValueError):
            buddy.estimate_batch_fdr()

        with tempfile.TemporaryDirectory() as tmpdir:
            buddy.clear_data()
            buddy.add_data(
                make_feature(
                    "q_cmd",
                    "C8H10N4O2",
                    adduct_str="[M+H]+",
                    ms1_isotopes=True,
                    fragments=[("C6H8N3O", 1, 100.0)],
                )
            )
            buddy.annotate_formula_cmd(Path(tmpdir) / "out", write_details=False)
            with self.assertRaises(ValueError):
                buddy.get_summary()
            with self.assertRaises(ValueError):
                buddy.estimate_batch_fdr()

        mf = MetaFeature("uncal", calc_ion_mz("C8H10N4O2", "[M+H]+"), 1)
        mf.candidate_formula_list = [CandidateFormula(Formula.from_string("C8H10N4O2"))]
        buddy.clear_data()
        buddy.add_data(mf)
        with self.assertRaises(ValueError):
            buddy.get_summary()
        with self.assertRaises(ValueError):
            buddy.estimate_batch_fdr()

    def test_f9_estimate_batch_fdr_all_none_or_empty_iterable(self):
        for probs in ([], [None, None, None]):
            res = estimate_batch_fdr(probs)
            self.assertEqual(res.eligible_count, 0)
            self.assertEqual(res.selected_count, 0)
            self.assertEqual(res.expected_false_discoveries, 0.0)
            self.assertEqual(res.estimated_fdr, 0.0)
            self.assertTrue(all(q is None for q in res.q_values))
            self.assertTrue(all(s is False for s in res.selected))
            serialized = json.dumps(res.to_dict())
            self.assertIsInstance(serialized, str)


class TestTier2CliAndIoBoundaries(unittest.TestCase):
    """E2E-F10: CLI & I/O error paths, rejected formats, default flags & empty-candidate exports."""

    def test_f10_cli_mgf_missing_pepmass_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = root / "no_pepmass.mgf"
            mgf_path.write_text(
                "BEGIN IONS\nTITLE=missing_pepmass\nCHARGE=1+\nMSLEVEL=2\n100.0 50.0\nEND IONS\n",
                encoding="utf-8",
            )
            proc = run_cli(["--mgf", str(mgf_path), "-o", str(root / "out")])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("No precursor mz found", proc.stderr)

    def test_f10_cli_unsupported_msp_and_tsv_inputs_rejected(self):
        """Verify CLI arg parsing rejects --msp, --mgf rejects MSP syntax, and non-USI TSV passed to --csv loads zero valid USIs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            msp_path = root / "bad.msp"
            msp_path.write_text("Name: Test\nPrecursorMZ: 195.0877\n138.066 100\n", encoding="utf-8")

            tsv_path = root / "bad.tsv"
            tsv_path.write_text("col_a\tcol_b\nnot_a_usi_1\tplaceholder\n", encoding="utf-8")

            p_msp = run_cli(["--msp", str(msp_path), "-o", str(root / "out_a")])
            self.assertEqual(p_msp.returncode, 2)

            p_mgf_msp = run_cli(["--mgf", str(msp_path), "-o", str(root / "out_b")])
            self.assertNotEqual(p_mgf_msp.returncode, 0)
            self.assertIn("Error", p_mgf_msp.stderr)

            # Non-USI TSV content passed to --csv yields zero valid USIs and raises ValueError("No data loaded.").
            with patch.object(
                msb_load,
                "get",
                return_value=SimpleNamespace(text='{"error": "invalid"}'),
            ), patch.object(
                sys,
                "argv",
                ["msbuddy", "--csv", str(tsv_path), "-o", str(root / "out_c")],
            ):
                with self.assertRaises(ValueError) as ctx:
                    msb_main_cmd.main()
                self.assertIn("No data loaded", str(ctx.exception))

    def test_f10_cli_usi_without_output_and_no_input_exit_nonzero(self):
        p_usi = run_cli(["--usi", "mzspec:GNPS:TASK-e2e:accession=CCMSLIB00000000001"])
        self.assertNotEqual(p_usi.returncode, 0)
        self.assertIn("Please specify the output path.", p_usi.stderr)

        p_empty = run_cli([])
        self.assertNotEqual(p_empty.returncode, 0)
        self.assertIn("Please specify the output path.", p_empty.stderr)

    def test_f10_cli_empty_and_header_only_csv_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            empty_csv = root / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")

            hdr_only = write_usi_csv(root / "hdr_only.csv", [], header=("usi", "adduct"))

            p_empty = run_cli(["--csv", str(empty_csv), "-o", str(root / "out_empty")])
            self.assertNotEqual(p_empty.returncode, 0)
            self.assertIn("empty", p_empty.stderr.lower())

            p_hdr = run_cli(["--csv", str(hdr_only), "-o", str(root / "out_hdr")])
            self.assertNotEqual(p_hdr.returncode, 0)
            self.assertIn("no usis", p_hdr.stderr.lower())

    def test_f10_cli_default_halogen_enabled_without_flag_vs_no_halogen(self):
        records = [
            {
                "title": "br_pos_default",
                "pepmass": calc_ion_mz("C16H19BrN2O3S", "[M+H]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "peaks": make_isotope_envelope("C16H19BrN2O3S", adduct_str="[M+H]+", max_peaks=4),
            },
            {
                "title": "br_pos_default",
                "pepmass": calc_ion_mz("C16H19BrN2O3S", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "[M+H]+",
                "peaks": make_fragment_peaks(
                    [("C10H12BrN2O", 1, 100.0), ("C6H8NO2S", 1, 55.0)]
                ),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_dir = root / "input_dir"
            mgf_path = write_mgf(mgf_dir / "br_pos.mgf", records)
            out_nohal = root / "out_nohal"

            # Without -o, CLI auto-creates <mgf.parent>/msbuddy_output/msbuddy_result_summary.tsv
            p_def = run_cli(["--mgf", str(mgf_path), "--ms-instr", "orbitrap"])
            self.assertEqual(p_def.returncode, 0, p_def.stderr)
            default_summary = mgf_dir / "msbuddy_output" / "msbuddy_result_summary.tsv"
            self.assertTrue(default_summary.is_file(), f"Missing default CLI output at {default_summary}")
            rows_def = parse_summary_tsv(default_summary)
            self.assertEqual(rows_def[0]["formula_rank_1"], "C16H19BrN2O3S")

            p_nohal = run_cli(
                [
                    "--mgf",
                    str(mgf_path),
                    "-o",
                    str(out_nohal),
                    "--ms-instr",
                    "orbitrap",
                    "--no-halogen",
                ]
            )
            self.assertEqual(p_nohal.returncode, 0, p_nohal.stderr)
            rows_nohal = parse_summary_tsv(out_nohal / "msbuddy_result_summary.tsv")
            rank1 = rows_nohal[0]["formula_rank_1"]
            self.assertNotEqual(rank1, "C16H19BrN2O3S")
            if rank1:
                comp = Formula.from_string(rank1).composition
                for hal in ("F", "Cl", "Br", "I"):
                    self.assertEqual(comp.get(hal, 0), 0)

            p_compat = run_cli(["--download-compatibility"])
            self.assertEqual(p_compat.returncode, 2)
            self.assertIn("--download-data", p_compat.stderr)

            p_bad_mc = run_cli(
                [
                    "--mgf",
                    str(mgf_path),
                    "-o",
                    str(root / "out_bad_mc"),
                    "--max-candidates",
                    "0",
                ]
            )
            self.assertNotEqual(p_bad_mc.returncode, 0)

    def test_f10_cli_details_zero_candidate_feature_writes_na_row(self):
        records = [
            {
                "title": "zero_cand",
                "pepmass": 1.5,
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "peaks": [(1.1, 10.0)],
            },
            {
                "title": "ok_cand",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+H]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "peaks": make_fragment_peaks([("C6H8N3O", 1, 100.0)]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mgf_path = write_mgf(root / "zero_cand.mgf", records)
            out_dir = root / "out_details"
            proc = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_dir), "-d", "--ms-instr", "orbitrap"]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            summary_rows = parse_summary_tsv(out_dir / "msbuddy_result_summary.tsv")
            self.assertEqual(len(summary_rows), 2)
            zero_row = summary_rows[0]
            self.assertEqual(zero_row["identifier"], "zero_cand")
            self.assertEqual(zero_row["formula_rank_1"], "")
            self.assertEqual(zero_row["estimated_fdr"], "NA")
            self.assertEqual(zero_row["posterior_error_probability"], "")
            self.assertEqual(zero_row["batch_q_value"], "")

            detail_dir = find_detail_dir(out_dir, "zero_cand")
            formula_rows = parse_formula_results_tsv(detail_dir / "formula_results.tsv")
            self.assertEqual(len(formula_rows), 1)
            expected_cols = (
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
            )
            self.assertEqual(list(formula_rows[0].keys()), list(expected_cols))
            for col in expected_cols:
                self.assertEqual(formula_rows[0][col], "NA", f"Expected 'NA' for {col}")


if __name__ == "__main__":
    unittest.main()
