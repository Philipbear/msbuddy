"""Tier 2 E2E boundary, corner, and invalid-input tests for E2E-F1, E2E-F2, E2E-F3, and E2E-F5."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from msbuddy import (
    Formula,
    MetaFeature,
    Msbuddy,
    MsbuddyConfig,
    UnsupportedElementError,
    assign_subformula,
)
from msbuddy.base import CandidateFormula, senior_rules
from msbuddy.cand import assign_subformula_cand_form
from msbuddy.load import init_db
from msbuddy.query import (
    check_common_frag,
    check_common_nl,
    check_formula_existence,
    query_neutral_mass,
)

from tests.e2e.helpers import (
    assert_no_dbe_or_senior_invalid,
    calc_dbe,
    calc_exact_mass,
    calc_ion_mz,
    check_senior_rules,
    make_config,
    make_feature,
    make_fragment_peaks,
    make_isotope_envelope,
    make_ms2_spectrum,
    make_spectrum,
    parse_summary_tsv,
    run_cli,
    write_mgf,
)


class TestTier2FormulaDbBoundaries(unittest.TestCase):
    """E2E-F1: formula_db v1.0 mass/element boundaries, >800 Da, PFAS, and glycan extremes."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def _assert_top1_formula(self, mf: MetaFeature, expected_formula: str, *, require_db: bool = True):
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands, f"candidate_formula_list is None for {mf.identifier}")
        self.assertGreater(len(cands), 0, f"No candidates returned for {mf.identifier}")
        top1 = cands[0]
        self.assertEqual(str(top1.formula), expected_formula)
        if require_db:
            self.assertTrue(top1.db_existed)
        return top1

    def test_f1_small_organics_below_100_da(self):
        small_cases = [
            ("C2H6O", 46.041865),
            ("C2H4O2", 60.021129),
            ("C2H5NO2", 75.032028),
            ("C3H7NO2", 89.047678),
        ]
        for formula_str, exact_mass in small_cases:
            hits = self.buddy.mass_to_formula(exact_mass, mass_tol=5.0, ppm=True)
            self.assertGreater(len(hits), 0, f"No mass_to_formula hits for {formula_str}")
            self.assertEqual(hits[0].formula, formula_str)
            self.assertLess(abs(hits[0].mass_error_ppm), 1.0)
            for hit in hits:
                assert_no_dbe_or_senior_invalid(hit.formula)

        mz_hits = self.buddy.mz_to_formula(
            calc_ion_mz("C2H5NO2", "[M+H]+"), adduct="[M+H]+", mz_tol=5.0, ppm=True
        )
        self.assertGreater(len(mz_hits), 0)
        self.assertEqual(mz_hits[0].formula, "C2H5NO2")
        self.assertLess(abs(mz_hits[0].mass_error_ppm), 1.0)

        glycine = make_feature(
            "f1_glycine_sub100",
            "C2H5NO2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("CH4N", 1, 100.0), ("C2H4NO", 1, 40.0)],
        )
        alanine = make_feature(
            "f1_alanine_sub100",
            "C3H7NO2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C2H6N", 1, 100.0), ("C3H6NO", 1, 35.0)],
        )
        self.buddy.add_data([glycine, alanine])
        self.buddy.annotate_formula()

        for feat, expected in ((glycine, "C2H5NO2"), (alanine, "C3H7NO2")):
            top1 = self._assert_top1_formula(feat, expected)
            self.assertIsNotNone(top1.exp_ms2_sum_int)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f1_mass_le_zero_and_extreme_mz_boundaries(self):
        self.assertEqual(self.buddy.mass_to_formula(0.0), [])
        self.assertEqual(self.buddy.mass_to_formula(-10.0), [])
        self.assertEqual(self.buddy.mz_to_formula(0.0, "[M+H]+"), [])
        self.assertEqual(self.buddy.mz_to_formula(-5.0, "[M-H]-"), [])

        for bad_mz in (0.0, -1.0):
            with self.assertRaises(ValueError):
                MetaFeature("invalid_mz", bad_mz, 1)

        lo = MetaFeature("mz_below_1", 0.9, 1)
        hi = MetaFeature("mz_above_5000", 5000.1, 1)
        self.buddy.add_data([lo, hi])
        with self.assertRaises(ValueError) as ctx:
            self.buddy.annotate_formula()
        self.assertIn("No data loaded", str(ctx.exception))

    def test_f1_c81_and_1500da_index_straddle_boundary(self):
        c81 = make_feature(
            "f1_c81_boundary",
            "C81H154O6",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C55H103O6", 1, 100.0), ("C27H51O4", 1, 55.0)],
        )
        below_1500 = make_feature(
            "f1_1495_boundary",
            "C86H142O20",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C80H133O15", 1, 100.0), ("C74H123O10", 1, 65.0)],
        )
        above_1500 = make_feature(
            "f1_1506_boundary",
            "C52H82O50",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C46H73O45", 1, 100.0), ("C40H63O40", 1, 65.0)],
        )
        self.buddy.add_data([c81, below_1500, above_1500])
        self.buddy.annotate_formula()

        for feat, expected in (
            (c81, "C81H154O6"),
            (below_1500, "C86H142O20"),
            (above_1500, "C52H82O50"),
        ):
            self._assert_top1_formula(feat, expected, require_db=True)

    def test_f1_default_upper_bounds_c150_and_o50_inclusive(self):
        c150 = make_feature(
            "f1_c150_upper",
            "C150H194",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C148H191", 1, 100.0),
                ("C146H189", 1, 80.0),
                ("C140H181", 1, 70.0),
                ("C120H155", 1, 60.0),
            ],
        )
        o50 = make_feature(
            "f1_o50_upper",
            "C60H102O50",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C54H93O45", 1, 100.0), ("C48H83O40", 1, 70.0)],
        )
        self.buddy.add_data([c150, o50])
        self.buddy.annotate_formula()

        self._assert_top1_formula(c150, "C150H194", require_db=True)
        self._assert_top1_formula(o50, "C60H102O50", require_db=True)

    def test_f1_outside_default_bounds_c151_and_o51_excluded_unless_widened(self):
        c151_frags = [
            ("C149H183", 1, 100.0),
            ("C147H181", 1, 80.0),
            ("C141H173", 1, 70.0),
            ("C121H149", 1, 60.0),
        ]
        c151_default = make_feature(
            "f1_c151_default",
            "C151H186",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=c151_frags,
        )
        o51_default = make_feature(
            "f1_o51_default",
            "C60H102O51",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C54H93O46", 1, 100.0), ("C48H83O41", 1, 70.0)],
        )
        self.buddy.add_data([c151_default, o51_default])
        self.buddy.annotate_formula()

        default_cands_c = c151_default.candidate_formula_list or []
        self.assertNotIn("C151H186", [str(c.formula) for c in default_cands_c])
        for cand in default_cands_c:
            self.assertLessEqual(cand.formula.composition.get("C", 0), 150)

        default_cands_o = o51_default.candidate_formula_list or []
        self.assertNotIn("C60H102O51", [str(c.formula) for c in default_cands_o])
        for cand in default_cands_o:
            self.assertLessEqual(cand.formula.composition.get("O", 0), 50)

        wide_c_buddy = Msbuddy(make_config(element_ranges={"C": (0, 155)}))
        c151_wide = make_feature(
            "f1_c151_wide",
            "C151H186",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=c151_frags,
        )
        wide_c_buddy.add_data(c151_wide)
        wide_c_buddy.annotate_formula()
        self._assert_top1_formula(c151_wide, "C151H186", require_db=True)

        wide_o_buddy = Msbuddy(make_config(element_ranges={"O": (0, 55)}))
        o51_wide = make_feature(
            "f1_o51_wide",
            "C60H102O51",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C54H93O46", 1, 100.0), ("C48H83O41", 1, 70.0)],
        )
        wide_o_buddy.add_data(o51_wide)
        wide_o_buddy.annotate_formula()
        self._assert_top1_formula(o51_wide, "C60H102O51", require_db=True)

    def test_f1_pfas_high_fluorine_count_boundary(self):
        self.assertEqual(self.buddy.config.element_ranges["F"], (0, 80))

        f21 = make_feature(
            "f1_pfas_f21",
            "C11HF21O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C10F21", -1, 100.0), ("C3F7", -1, 45.0)],
        )
        f78 = make_feature(
            "f1_pfas_f78",
            "C40H2F78O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C39HF78", -1, 100.0), ("C10F21", -1, 50.0)],
        )
        self.buddy.add_data([f21, f78])
        self.buddy.annotate_formula()
        self._assert_top1_formula(f21, "C11HF21O2", require_db=True)
        self._assert_top1_formula(f78, "C40H2F78O2", require_db=True)

        narrow_f_buddy = Msbuddy(make_config(element_ranges={"F": (0, 20)}))
        f19 = make_feature(
            "f1_pfas_f19",
            "C10HF19O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C9F19", -1, 100.0), ("C3F7", -1, 45.0)],
        )
        f21_narrow = make_feature(
            "f1_pfas_f21_excluded",
            "C11HF21O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C10F21", -1, 100.0), ("C3F7", -1, 45.0)],
        )
        narrow_f_buddy.add_data([f19, f21_narrow])
        narrow_f_buddy.annotate_formula()
        self._assert_top1_formula(f19, "C10HF19O2", require_db=True)
        narrow_cands = f21_narrow.candidate_formula_list or []
        self.assertGreater(len(narrow_cands), 0)
        self.assertNotIn("C11HF21O2", [str(c.formula) for c in narrow_cands])
        for cand in narrow_cands:
            self.assertLessEqual(cand.formula.composition.get("F", 0), 20)

        tight_f77_buddy = Msbuddy(make_config(element_ranges={"F": (0, 77)}))
        f78_narrow = make_feature(
            "f1_pfas_f78_excluded",
            "C40H2F78O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C39HF78", -1, 100.0), ("C10F21", -1, 50.0)],
        )
        tight_f77_buddy.add_data(f78_narrow)
        tight_f77_buddy.annotate_formula()
        f78_narrow_cands = f78_narrow.candidate_formula_list or []
        self.assertGreater(len(f78_narrow_cands), 0)
        self.assertNotIn("C40H2F78O2", [str(c.formula) for c in f78_narrow_cands])
        for cand in f78_narrow_cands:
            self.assertLessEqual(cand.formula.composition.get("F", 0), 77)


class TestTier2CommonDbBoundaries(unittest.TestCase):
    """E2E-F2: common_db v1.0 continuous weights, polarity independence, and PFAS/glycan bounds."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f2_common_db_stores_continuous_weights_not_binary(self):
        loss_db = self.gd["common_loss_db"]
        frag_db = self.gd["common_frag_db"]
        loss_weights = np.asarray(self.gd["common_loss_weights"], dtype=np.float64)
        frag_weights = np.asarray(self.gd["common_frag_weights"], dtype=np.float64)

        self.assertEqual(len(loss_weights), len(loss_db))
        self.assertEqual(len(frag_weights), len(frag_db))
        self.assertTrue(np.all(np.isfinite(loss_weights)))
        self.assertTrue(np.all(np.isfinite(frag_weights)))
        self.assertTrue(np.all(loss_weights >= 0.0))
        self.assertTrue(np.all(frag_weights >= 0.0))

        self.assertGreater(len(np.unique(loss_weights)), 5)
        self.assertGreater(len(np.unique(frag_weights)), 5)
        self.assertLess(float(np.min(loss_weights)), float(np.max(loss_weights)))
        self.assertLess(float(np.min(frag_weights)), float(np.max(frag_weights)))

    def test_f2_competing_candidates_differentiated_by_common_losses(self):
        for common_nl in ("C6H10O5", "C6H12O6"):
            self.assertTrue(check_common_nl(Formula.from_string(common_nl), self.gd))
        for uncommon_nl in ("C7H14S2", "C7H16OS2"):
            self.assertFalse(check_common_nl(Formula.from_string(uncommon_nl), self.gd))

        mz_mid = 0.5 * (
            calc_ion_mz("C15H18O9", "[M+H]+") + calc_ion_mz("C16H22O4S2", "[M+H]+")
        )
        mf = MetaFeature(
            "f2_compete_nl",
            mz_mid,
            1,
            adduct="[M+H]+",
            ms1=make_spectrum([(mz_mid, 100.0)]),
            ms2=make_ms2_spectrum([("C9H9O4", 1, 100.0), ("C9H7O3", 1, 70.0)]),
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()

        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands)
        self.assertGreater(len(cands), 0)
        by_formula = {str(c.formula): c for c in cands}
        self.assertIn("C15H18O9", by_formula)
        self.assertIn("C16H22O4S2", by_formula)

        cand_common = by_formula["C15H18O9"]
        cand_uncommon = by_formula["C16H22O4S2"]
        self.assertGreaterEqual(cand_common.exp_ms2_sum_int, 0.99)
        self.assertGreaterEqual(cand_uncommon.exp_ms2_sum_int, 0.99)
        self.assertEqual(str(cands[0].formula), "C15H18O9")
        self.assertIsNotNone(cand_common.normed_estimated_prob)
        self.assertIsNotNone(cand_uncommon.normed_estimated_prob)
        self.assertGreater(cand_common.normed_estimated_prob, cand_uncommon.normed_estimated_prob)

    def test_f2_common_frag_and_nl_empty_and_uncommon_both_polarities(self):
        zero_arr = np.zeros(12, dtype=np.int16)
        for pos_mode in (True, False):
            for frag_flag in (True, False):
                db_existed, common_bool = check_formula_existence(
                    zero_arr.copy(), pos_mode=pos_mode, frag=frag_flag, gd=self.gd
                )
                self.assertFalse(db_existed)
                self.assertFalse(common_bool)

        for uncommon_nl in ("C3H2ClBr", "CF4", "C7H10O9", "C7H5N5O3"):
            f = Formula.from_string(uncommon_nl)
            self.assertFalse(check_common_nl(f, self.gd), uncommon_nl)
            for pos_mode in (True, False):
                _, common_bool = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=False, gd=self.gd
                )
                self.assertFalse(common_bool, f"{uncommon_nl} pos_mode={pos_mode}")

        for uncommon_frag in ("C2H2ClBr", "C8H6N6O2", "C3F5Cl"):
            f = Formula.from_string(uncommon_frag)
            self.assertFalse(check_common_frag(f, self.gd), uncommon_frag)
            for pos_mode in (True, False):
                _, common_bool = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=True, gd=self.gd
                )
                self.assertFalse(common_bool, f"{uncommon_frag} pos_mode={pos_mode}")

        for universal in ("H2O", "CO2", "SO3", "PO3", "HSO4"):
            f = Formula.from_string(universal)
            for frag_flag in (True, False):
                _, pos_common = check_formula_existence(
                    f.array.copy(), pos_mode=True, frag=frag_flag, gd=self.gd
                )
                _, neg_common = check_formula_existence(
                    f.array.copy(), pos_mode=False, frag=frag_flag, gd=self.gd
                )
                self.assertEqual(pos_common, neg_common, f"{universal} frag={frag_flag}")

    def test_f2_pfas_loss_and_fragment_boundaries_pos_and_neg(self):
        for pfas_nl in ("HF", "CF2", "C2F4"):
            f = Formula.from_string(pfas_nl)
            self.assertTrue(check_common_nl(f, self.gd), pfas_nl)
            for pos_mode in (True, False):
                _, common_bool = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=False, gd=self.gd
                )
                self.assertTrue(common_bool, f"PFAS NL {pfas_nl} pos_mode={pos_mode}")

        for pfas_frag in ("F", "HF", "CF3", "C2F5"):
            f = Formula.from_string(pfas_frag)
            self.assertTrue(check_common_frag(f, self.gd), pfas_frag)
            for pos_mode in (True, False):
                _, common_bool = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=True, gd=self.gd
                )
                self.assertTrue(common_bool, f"PFAS frag {pfas_frag} pos_mode={pos_mode}")

        for decoy in ("CF4", "C2F6"):
            f = Formula.from_string(decoy)
            self.assertFalse(check_common_nl(f, self.gd), decoy)
            self.assertFalse(check_common_frag(f, self.gd), decoy)

        mf = make_feature(
            "f2_pfas_c10_decanoate",
            "C10HF19O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C9F19", -1, 100.0), ("C9F17", -1, 65.0), ("C8F15", -1, 40.0)],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands)
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C10HF19O2")
        self.assertGreaterEqual(cands[0].exp_ms2_sum_int, 0.95)

    def test_f2_glycan_loss_and_na_k_conversion_boundaries(self):
        for gly_nl in ("C6H10O5", "C5H8O4", "C8H13NO5", "C6H8O6", "C6H9NaO5", "C6H9KO5"):
            f = Formula.from_string(gly_nl)
            self.assertTrue(check_common_nl(f, self.gd), gly_nl)
            for pos_mode in (True, False):
                _, common_bool = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=False, gd=self.gd
                )
                self.assertTrue(common_bool, f"Glycan NL {gly_nl} pos_mode={pos_mode}")

        for gly_frag in ("C6H11O5", "C6H10NaO5", "C6H10KO5"):
            f = Formula.from_string(gly_frag)
            self.assertTrue(check_common_frag(f, self.gd), gly_frag)
            for pos_mode in (True, False):
                _, common_bool = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=True, gd=self.gd
                )
                self.assertTrue(common_bool, f"Glycan frag {gly_frag} pos_mode={pos_mode}")

        decoy = Formula.from_string("C7H10O9")
        self.assertFalse(check_common_nl(decoy, self.gd))
        self.assertFalse(check_common_frag(decoy, self.gd))

        mf = make_feature(
            "f2_raffinose_na_glycan",
            "C18H32O16",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[("C12H22NaO11", 1, 100.0), ("C6H11O5", 1, 60.0)],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands)
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C18H32O16")
        self.assertIsNotNone(cands[0].normed_estimated_prob)
        self.assertGreaterEqual(cands[0].normed_estimated_prob, 0.85)


class TestTier2ConfigAndToleranceBoundaries(unittest.TestCase):
    """E2E-F3: prior-free policy, instrument tolerances, element ranges & CLI halogen boundaries."""

    def test_f3_ms1_tolerance_just_inside_vs_just_outside_orbitrap_fticr_and_da(self):
        exact_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        ms2 = make_ms2_spectrum([("C6H8N3O", 1, 100.0)])

        orbitrap_buddy = Msbuddy(make_config(ms_instr="orbitrap"))
        for delta_ppm in (4.90, -4.90):
            mz = exact_mz * (1.0 + delta_ppm * 1e-6)
            mf = MetaFeature(
                f"orb_in_{delta_ppm}",
                mz,
                1,
                adduct="[M+H]+",
                ms1=make_spectrum([(mz, 100.0)]),
                ms2=ms2,
            )
            orbitrap_buddy.clear_data()
            orbitrap_buddy.add_data(mf)
            orbitrap_buddy.annotate_formula()
            self.assertIn(
                "C8H10N4O2",
                [str(c.formula) for c in (mf.candidate_formula_list or [])],
                f"Expected C8H10N4O2 inside 5 ppm at {delta_ppm} ppm",
            )

        for delta_ppm in (5.10, -5.10):
            mz = exact_mz * (1.0 + delta_ppm * 1e-6)
            mf = MetaFeature(
                f"orb_out_{delta_ppm}",
                mz,
                1,
                adduct="[M+H]+",
                ms1=make_spectrum([(mz, 100.0)]),
                ms2=ms2,
            )
            orbitrap_buddy.clear_data()
            orbitrap_buddy.add_data(mf)
            orbitrap_buddy.annotate_formula()
            self.assertNotIn(
                "C8H10N4O2",
                [str(c.formula) for c in (mf.candidate_formula_list or [])],
                f"Expected C8H10N4O2 excluded outside 5 ppm at {delta_ppm} ppm",
            )

        fticr_buddy = Msbuddy(make_config(ms_instr="fticr"))
        for delta_ppm, expected_in in ((1.90, True), (2.10, False)):
            mz = exact_mz * (1.0 + delta_ppm * 1e-6)
            mf = MetaFeature(
                f"fticr_{delta_ppm}",
                mz,
                1,
                adduct="[M+H]+",
                ms1=make_spectrum([(mz, 100.0)]),
                ms2=ms2,
            )
            fticr_buddy.clear_data()
            fticr_buddy.add_data(mf)
            fticr_buddy.annotate_formula()
            cands = [str(c.formula) for c in (mf.candidate_formula_list or [])]
            if expected_in:
                self.assertIn("C8H10N4O2", cands)
            else:
                self.assertNotIn("C8H10N4O2", cands)

        da_buddy = Msbuddy(make_config(ppm=False, ms1_tol=0.005, ms2_tol=0.01))
        for delta_da, expected_in in ((0.0049, True), (0.0051, False)):
            mz = exact_mz + delta_da
            mf = MetaFeature(
                f"da_{delta_da}",
                mz,
                1,
                adduct="[M+H]+",
                ms1=make_spectrum([(mz, 100.0)]),
                ms2=ms2,
            )
            da_buddy.clear_data()
            da_buddy.add_data(mf)
            da_buddy.annotate_formula()
            cands = [str(c.formula) for c in (mf.candidate_formula_list or [])]
            if expected_in:
                self.assertIn("C8H10N4O2", cands)
            else:
                self.assertNotIn("C8H10N4O2", cands)

        exact_neutral = calc_exact_mass("C8H10N4O2", charge=0)
        in_hits = orbitrap_buddy.mass_to_formula(
            exact_neutral * (1.0 + 4.99e-6), mass_tol=5.0, ppm=True
        )
        out_hits = orbitrap_buddy.mass_to_formula(
            exact_neutral * (1.0 + 5.01e-6), mass_tol=5.0, ppm=True
        )
        self.assertIn("C8H10N4O2", [h.formula for h in in_hits])
        self.assertNotIn("C8H10N4O2", [h.formula for h in out_hits])

    def test_f3_ms2_tolerance_just_inside_vs_just_outside(self):
        precursor_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        frag_mz = calc_exact_mass("C6H8N3O", charge=1)
        buddy = Msbuddy(make_config(ms_instr="orbitrap"))

        mf_in = MetaFeature(
            "f3_ms2_in",
            precursor_mz,
            1,
            adduct="[M+H]+",
            ms1=make_spectrum([(precursor_mz, 100.0)]),
            ms2=make_spectrum([(frag_mz * (1.0 - 9.50e-6), 100.0)]),
        )
        mf_out = MetaFeature(
            "f3_ms2_out",
            precursor_mz,
            1,
            adduct="[M+H]+",
            ms1=make_spectrum([(precursor_mz, 100.0)]),
            ms2=make_spectrum([(frag_mz * (1.0 - 10.50e-6), 100.0)]),
        )
        buddy.add_data([mf_in, mf_out])
        buddy.annotate_formula()

        cands_in = mf_in.candidate_formula_list
        self.assertIsNotNone(cands_in)
        self.assertGreater(len(cands_in), 0)
        by_f_in = {str(c.formula): c for c in cands_in}
        self.assertIn("C8H10N4O2", by_f_in)
        self.assertIsNotNone(by_f_in["C8H10N4O2"].ms2_raw_explanation)
        self.assertIn(
            "C6H8N3O",
            [str(f) for f in by_f_in["C8H10N4O2"].ms2_raw_explanation.explanation_list],
        )

        cands_out = mf_out.candidate_formula_list
        self.assertIsNotNone(cands_out)
        self.assertGreater(len(cands_out), 0)
        by_f_out = {str(c.formula): c for c in cands_out}
        self.assertIn("C8H10N4O2", by_f_out)
        self.assertIsNone(by_f_out["C8H10N4O2"].ms2_raw_explanation)

        frag_ca = calc_exact_mass("C24H39O4", charge=1)
        sub_in = assign_subformula(
            [frag_ca * (1.0 + 9.50e-6)], "C24H40O5", "[M+H]+", ms2_tol=10.0, ppm=True
        )
        sub_out = assign_subformula(
            [frag_ca * (1.0 + 10.50e-6)], "C24H40O5", "[M+H]+", ms2_tol=10.0, ppm=True
        )
        self.assertEqual([fr.formula for fr in sub_in[0].formulas], ["C24H39O4"])
        self.assertEqual([fr.formula for fr in sub_out[0].formulas], [])

    def test_f3_invalid_ms_instr_use_spectral_and_update_config(self):
        for bad_instr in ("maldi", "orbitrap_xl", "", 123):
            with self.assertRaises(ValueError):
                MsbuddyConfig(ms_instr=bad_instr)

        self.assertEqual(make_config(ms_instr="ORBITRAP").ms_instr, "orbitrap")
        self.assertEqual(make_config(ms_instr="TimSTOF").ms_instr, "tof")
        self.assertIsNone(make_config(ms_instr="None").ms_instr)

        for bad_spectral in (1, "true", None):
            with self.assertRaises(ValueError):
                MsbuddyConfig(use_spectral=bad_spectral)

        buddy = Msbuddy(make_config(ms_instr="orbitrap"))
        buddy.update_config(ms1_tol=2)
        self.assertEqual(buddy.config.ms_instr, "orbitrap")
        self.assertEqual(buddy.config.ms1_tol, 2)
        self.assertEqual(buddy.config.ms2_tol, 10)

        with self.assertRaises(TypeError):
            buddy.update_config(unknown_param=1)

    def test_f3_halogen_false_conflicts_and_element_ranges_validation(self):
        for conflict in ({"Cl": (0, 1)}, {"F": (0, 5)}, {"Br": (1, 2)}, {"I": (0, 1)}):
            with self.assertRaises(ValueError):
                MsbuddyConfig(halogen=False, element_ranges=conflict)

        zero_f_cfg = MsbuddyConfig(halogen=False, element_ranges={"F": (0, 0)})
        self.assertEqual(zero_f_cfg.db_mode, 0)
        for hal in ("F", "Cl", "Br", "I"):
            self.assertEqual(zero_f_cfg.element_ranges[hal], (0, 0))

        with self.assertRaises(TypeError):
            MsbuddyConfig(element_ranges=[("C", (0, 10))])

        with self.assertRaises(UnsupportedElementError):
            MsbuddyConfig(element_ranges={"Fe": (0, 1)})

        for bad_ranges in (
            {"C": (0,)},
            {"C": (False, 10)},
            {"C": (0.0, 10)},
            {"C": (-1, 10)},
            {"C": (10, 5)},
            {"C": (0, 32768)},
        ):
            with self.assertRaises(ValueError):
                MsbuddyConfig(element_ranges=bad_ranges)

        cfg = make_config()
        with self.assertRaises(TypeError):
            cfg.element_ranges["C"] = (0, 1)

    def test_f3_max_candidates_boundaries_and_prior_mode_rejected(self):
        self.assertEqual(make_config(max_candidates=1).max_candidates, 1)
        self.assertEqual(make_config(max_candidates=10000).max_candidates, 10000)

        for bad_mc in (0, -1, 10001, True, False, 1.5, "10"):
            with self.assertRaises(ValueError):
                MsbuddyConfig(max_candidates=bad_mc)

        with self.assertRaises(TypeError):
            MsbuddyConfig(prior_mode="biology")
        with self.assertRaises(TypeError):
            Msbuddy(prior_mode="biology")
        buddy = Msbuddy(make_config())
        with self.assertRaises(TypeError):
            buddy.update_config(prior_mode="biology")

    def test_f3_cli_halogen_default_omitted_vs_no_halogen_and_conflict(self):
        records = [
            {
                "title": "cl_cli_default",
                "pepmass": calc_ion_mz("C11H12Cl2N2O5", "[M-H]-"),
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "adduct": "[M-H]-",
                "peaks": make_isotope_envelope("C11H12Cl2N2O5", adduct_str="[M-H]-", max_peaks=4),
            },
            {
                "title": "cl_cli_default",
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
            mgf_path = write_mgf(root / "cl_hal.mgf", records)
            out_default = root / "out_default"
            out_nohal = root / "out_nohal"
            out_conflict = root / "out_conflict"

            proc_default = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_default), "--ms-instr", "orbitrap"]
            )
            self.assertEqual(proc_default.returncode, 0, proc_default.stderr)
            rows_default = parse_summary_tsv(out_default / "msbuddy_result_summary.tsv")
            self.assertEqual(rows_default[0]["formula_rank_1"], "C11H12Cl2N2O5")

            proc_nohal = run_cli(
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
            self.assertEqual(proc_nohal.returncode, 0, proc_nohal.stderr)
            rows_nohal = parse_summary_tsv(out_nohal / "msbuddy_result_summary.tsv")
            rank1 = rows_nohal[0]["formula_rank_1"]
            self.assertNotEqual(rank1, "C11H12Cl2N2O5")
            if rank1:
                comp = Formula.from_string(rank1).composition
                for hal in ("F", "Cl", "Br", "I"):
                    self.assertEqual(comp.get(hal, 0), 0)

            proc_conflict = run_cli(
                [
                    "--mgf",
                    str(mgf_path),
                    "-o",
                    str(out_conflict),
                    "--halogen",
                    "--no-halogen",
                ]
            )
            self.assertEqual(proc_conflict.returncode, 2)
            self.assertIn("not allowed with argument", proc_conflict.stderr)


class TestTier2PhysicochemicalRuleBoundaries(unittest.TestCase):
    """E2E-F5: O<2P DB support, exact 12-elem lookup, dbe>=-0.5, %1.0 radical, SENIOR rules."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f5_o_lt_2p_boundary_o_eq_2p_minus_1_and_zero_o_db_backed(self):
        for formula_str in ("C14H15OP", "C18H15P"):
            db_hits = [
                str(f)
                for f in query_neutral_mass(
                    calc_exact_mass(formula_str, charge=0), 1e-4, ppm=False, halogen=True, gd=self.gd
                )
            ]
            self.assertIn(formula_str, db_hits)

        f_o1 = make_feature(
            "f5_o_eq_1_p_1",
            "C14H15OP",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C12H10OP", 1, 100.0), ("C6H5", 1, 45.0)],
        )
        f_o0 = make_feature(
            "f5_o_eq_0_p_1",
            "C18H15P",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C12H10P", 1, 100.0), ("C6H5", 1, 45.0)],
        )
        self.buddy.add_data([f_o1, f_o0])
        self.buddy.annotate_formula()

        for feat, expected in ((f_o1, "C14H15OP"), (f_o0, "C18H15P")):
            cands = feat.candidate_formula_list
            self.assertIsNotNone(cands)
            self.assertGreater(len(cands), 0, f"No candidates for {expected}")
            self.assertEqual(str(cands[0].formula), expected)
            self.assertTrue(cands[0].db_existed)

    def test_f5_o_lt_2p_non_db_formula_rejected(self):
        non_db_str = "C29H39O2P3"
        non_db_mass = calc_exact_mass(non_db_str, charge=0)
        db_hits = [
            str(f)
            for f in query_neutral_mass(non_db_mass, 1e-4, ppm=False, halogen=True, gd=self.gd)
        ]
        self.assertNotIn(non_db_str, db_hits)
        self.assertGreaterEqual(len(db_hits), 1)

        mf = make_feature(
            "f5_non_db_c29",
            non_db_str,
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C20H25O2P2", 1, 100.0), ("C9H15P", 1, 80.0)],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()

        cands = mf.candidate_formula_list
        self.assertIsNotNone(cands)
        self.assertGreater(len(cands), 0)
        for cand in cands:
            self.assertNotEqual(str(cand.formula), non_db_str)
            comp = cand.formula.composition
            if comp.get("P", 0) > 0 and comp.get("O", 0) < 2 * comp["P"]:
                self.assertTrue(
                    cand.db_existed,
                    f"Non-DB O<2P formula {cand.formula} must be rejected",
                )

    def test_f5_check_formula_existence_exact_12elem_valid_dbe_collision_rejected(self):
        real = Formula.from_string("C5H6O6P2")
        decoy = Formula.from_string("C6N4O4S")
        assert_no_dbe_or_senior_invalid(real)
        assert_no_dbe_or_senior_invalid(decoy)
        self.assertLess(abs(float(real.mass) - float(decoy.mass)), 1e-4)

        for pos_mode in (True, False):
            real_exists, _ = check_formula_existence(
                real.array.copy(), pos_mode=pos_mode, frag=False, gd=self.gd
            )
            decoy_exists, _ = check_formula_existence(
                decoy.array.copy(), pos_mode=pos_mode, frag=False, gd=self.gd
            )
            self.assertTrue(real_exists, f"C5H6O6P2 should exist (pos_mode={pos_mode})")
            self.assertFalse(decoy_exists, f"Near-isobaric C6N4O4S must not exist (pos_mode={pos_mode})")

    def test_f5_dbe_minus_half_allowed_vs_minus_one_half_rejected(self):
        mz_half = calc_exact_mass("C2H8NO3S", charge=1)
        mz_minus_1_5 = calc_exact_mass("CH8NS", charge=1)
        self.assertAlmostEqual(calc_dbe("C2H8NO3S"), -0.5)
        self.assertAlmostEqual(calc_dbe("CH8NS"), -1.5)

        res_neg_half = assign_subformula(
            [mz_half, mz_minus_1_5], "C10H24N2O4S", "[M+H]+", ms2_tol=0.0002, ppm=False, dbe_cutoff=-0.5
        )
        self.assertEqual([fr.formula for fr in res_neg_half[0].formulas], ["C2H8NO3S"])
        self.assertEqual([fr.formula for fr in res_neg_half[1].formulas], [])

        res_neg_1_5 = assign_subformula(
            [mz_half, mz_minus_1_5], "C10H24N2O4S", "[M+H]+", ms2_tol=0.0002, ppm=False, dbe_cutoff=-1.5
        )
        self.assertEqual([fr.formula for fr in res_neg_1_5[0].formulas], ["C2H8NO3S"])
        self.assertEqual([fr.formula for fr in res_neg_1_5[1].formulas], ["CH8NS"])

        res_zero = assign_subformula(
            [mz_half, mz_minus_1_5], "C10H24N2O4S", "[M+H]+", ms2_tol=0.0002, ppm=False, dbe_cutoff=0.0
        )
        self.assertEqual([fr.formula for fr in res_zero[0].formulas], [])
        self.assertEqual([fr.formula for fr in res_zero[1].formulas], [])

        mf = make_feature(
            "f5_dbe_cand_form",
            "C10H24N2O4S",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[("C2H8NO3S", 1, 100.0), ("CH8NS", 1, 80.0)],
        )
        mf.data_preprocess(False, 0.0002, 0.0002, 0.02, 4, 0.01, 6)
        cf = CandidateFormula(
            formula=Formula.from_string("C10H24N2O4S"),
            charged_formula=Formula.from_string("C10H25N2O4S", charge=1),
            exp_ms2_sum_int=1.0,
            db_existed=True,
        )
        mf.candidate_formula_list = [cf]
        annotated_mf = assign_subformula_cand_form(mf, ppm=False, ms2_tol=0.0002)
        assigned_cf = annotated_mf.candidate_formula_list[0]
        self.assertIsNotNone(assigned_cf.ms2_raw_explanation)
        assigned_strs = [str(f) for f in assigned_cf.ms2_raw_explanation.explanation_list]
        self.assertEqual(assigned_strs, ["C2H8NO3S"])
        self.assertNotIn("CH8NS", assigned_strs)

    def test_f5_odd_integer_radical_dbe_1_and_3_vs_half_integer_dbe_0_5(self):
        for odd_radical in ("C2H4", "C4H8", "C5H6O"):
            f = Formula.from_string(odd_radical)
            self.assertIn(f.dbe, (1.0, 3.0))
            for pos_mode in (True, False):
                db_existed, _ = check_formula_existence(
                    f.array.copy(), pos_mode=pos_mode, frag=True, gd=self.gd
                )
                self.assertTrue(db_existed, f"{odd_radical} pos_mode={pos_mode}")
            for sign in (-1, 1):
                comp = dict(f.composition)
                comp["H"] = comp["H"] + sign
                shifted_mass = calc_exact_mass(comp, charge=0)
                near_hits = query_neutral_mass(
                    shifted_mass, 1e-3, ppm=False, halogen=True, gd=self.gd
                )
                invalid_non_int = [str(item) for item in near_hits if item.dbe % 1.0 != 0.0]
                self.assertEqual(
                    invalid_non_int,
                    [],
                    f"Non-integer DBE rows near {odd_radical} (H{sign:+d}): {invalid_non_int}",
                )

        even_f = Formula.from_string("C6H6")
        self.assertEqual(even_f.dbe, 4.0)
        for pos_mode in (True, False):
            db_existed, _ = check_formula_existence(
                even_f.array.copy(), pos_mode=pos_mode, frag=True, gd=self.gd
            )
            self.assertTrue(db_existed)

        c2h6n_mass = calc_exact_mass("C2H6N", charge=0)
        self.assertAlmostEqual(calc_dbe("C2H6N"), 0.5)
        self.assertEqual(
            self.buddy.mass_to_formula(c2h6n_mass, 1e-4, ppm=False, integer_dbe=True), []
        )
        self.assertEqual(
            self.buddy.mass_to_formula(c2h6n_mass, 1e-4, ppm=False, integer_dbe=False), []
        )

        sub_05 = assign_subformula(
            [calc_exact_mass("C2H6N", charge=1)],
            "C4H11NO2",
            "[M+H]+",
            ms2_tol=0.005,
            ppm=False,
            dbe_cutoff=0.5,
        )
        sub_10 = assign_subformula(
            [calc_exact_mass("C2H6N", charge=1)],
            "C4H11NO2",
            "[M+H]+",
            ms2_tol=0.005,
            ppm=False,
            dbe_cutoff=1.0,
        )
        self.assertIn("C2H6N", [fr.formula for fr in sub_05[0].formulas])
        self.assertEqual([fr.formula for fr in sub_10[0].formulas], [])

    def test_f5_senior_rules_boundary_valid_vs_invalid(self):
        for valid_s in ("CH4", "C2H4"):
            self.assertTrue(senior_rules(Formula.from_string(valid_s).array))
            self.assertTrue(check_senior_rules(valid_s))

        for invalid_s in ("CH5", "H4", "C2H7"):
            self.assertFalse(senior_rules(Formula.from_string(invalid_s).array))
            self.assertFalse(check_senior_rules(invalid_s))

        for bad_db_probe in ("H4", "CH5"):
            probe_mass = calc_exact_mass(bad_db_probe, charge=0)
            self.assertEqual(self.buddy.mass_to_formula(probe_mass, 0.01, ppm=False), [])
            hits = query_neutral_mass(probe_mass, 0.01, ppm=False, halogen=True, gd=self.gd)
            for hit in hits:
                assert_no_dbe_or_senior_invalid(hit)


if __name__ == "__main__":
    unittest.main()
