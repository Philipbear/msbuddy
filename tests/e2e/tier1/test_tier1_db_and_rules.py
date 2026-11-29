"""Tier 1 E2E feature tests for E2E-F1 (formula_db v1.0), E2E-F2 (common_db v1.0), and E2E-F5 (physicochemical rules)."""

import unittest

from msbuddy import MetaFeature, Msbuddy, assign_subformula
from msbuddy.base import CandidateFormula, Formula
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
    calc_exact_mass,
    make_config,
    make_feature,
)


class TestTier1FormulaDbCoverage(unittest.TestCase):
    """E2E-F1: formula_db v1.0 validity, >800 Da, PFAS, and glycan coverage."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f1_db_contains_no_dbe_or_senior_invalid_formulas(self):
        probe_masses = [
            4.0313,
            6.0470,
            22.0219,
            36.0375,
            37.0328,
            180.0634,
            413.9737,
            990.3275,
        ]
        for mass in probe_masses:
            hits = query_neutral_mass(mass, 0.05, ppm=False, halogen=True, gd=self.gd)
            for formula in hits:
                assert_no_dbe_or_senior_invalid(formula)

    def test_f1_over_800da_triglyceride_annotation(self):
        mf = make_feature(
            "f1_tg_52_3",
            "C55H104O6",
            adduct_str="[M+NH4]+",
            ms1_isotopes=True,
            fragments=[
                ("C37H69O4", 1, 100.0),
                ("C19H35O2", 1, 60.0),
                ("C18H33O", 1, 45.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C55H104O6")
        self.assertTrue(top1.db_existed)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f1_over_800da_c_gt_80_lipid_default_bounds(self):
        mf = make_feature(
            "f1_c82_lipid",
            "C82H154O10",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C55H103O6", 1, 100.0),
                ("C37H69O4", 1, 70.0),
                ("C27H51O4", 1, 40.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C82H154O10")
        self.assertTrue(top1.db_existed)

    def test_f1_over_800da_glycan_o_gt_30_default_bounds(self):
        mf = make_feature(
            "f1_glycan_o41",
            "C48H82O41",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[
                ("C42H72O36Na", 1, 100.0),
                ("C36H62O31Na", 1, 80.0),
                ("C30H52O26Na", 1, 55.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C48H82O41")
        self.assertTrue(top1.db_existed)

    def test_f1_pfas_carboxylate_and_sulfonate_neg_mode(self):
        pfoa = make_feature(
            "f1_pfoa",
            "C8HF15O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[
                ("C7F15", -1, 100.0),
                ("C3F7", -1, 45.0),
                ("C2F5", -1, 30.0),
            ],
        )
        pfos = make_feature(
            "f1_pfos",
            "C8HF17O3S",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[
                ("FO3S", -1, 100.0),
                ("O3S", -1, 75.0),
                ("C8F17", -1, 35.0),
            ],
        )
        self.buddy.add_data([pfoa, pfos])
        self.buddy.annotate_formula()
        for feat, expected in ((pfoa, "C8HF15O2"), (pfos, "C8HF17O3S")):
            cands = feat.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {expected}")
            self.assertEqual(str(cands[0].formula), expected)
            self.assertTrue(cands[0].db_existed)
            self.assertGreaterEqual(cands[0].exp_ms2_sum_int, 0.95)

    def test_f1_glycan_trisaccharide_coverage(self):
        mf = make_feature(
            "f1_raffinose",
            "C18H32O16",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[
                ("C12H22O11Na", 1, 100.0),
                ("C6H12O6Na", 1, 70.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C18H32O16")
        self.assertTrue(top1.db_existed)
        self.assertIsNotNone(top1.ms1_isotope_similarity)
        self.assertGreaterEqual(top1.ms1_isotope_similarity, 0.90)


class TestTier1CommonDbPolarityAndWeights(unittest.TestCase):
    """E2E-F2: common_db v1.0 polarity-independent & weighted fragments/losses."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f2_common_nl_universal_polarity_independent(self):
        for nl in ("H2O", "CO2", "CO", "NH3", "SO3", "HF"):
            formula = Formula.from_string(nl)
            self.assertTrue(check_common_nl(formula, self.gd), f"check_common_nl failed for {nl}")
            for pos_mode in (True, False):
                _, is_common = check_formula_existence(
                    formula.array.copy(), pos_mode=pos_mode, frag=False, gd=self.gd
                )
                self.assertTrue(
                    is_common,
                    f"check_formula_existence common_nl failed for {nl} pos_mode={pos_mode}",
                )

    def test_f2_common_nl_pfas_coverage(self):
        for nl in ("HF", "CF2", "C2F4"):
            self.assertTrue(
                check_common_nl(Formula.from_string(nl), self.gd),
                f"Expected PFAS neutral loss {nl} in common_db v1.0",
            )

    def test_f2_common_nl_glycan_coverage(self):
        for nl in ("C6H10O5", "C5H8O4", "C8H13NO5"):
            self.assertTrue(
                check_common_nl(Formula.from_string(nl), self.gd),
                f"Expected glycan neutral loss {nl} in common_db v1.0",
            )

    def test_f2_common_frag_pfas_glycan_and_inorganic(self):
        for frag in ("PO3", "H2PO4", "HSO4", "CF3", "C2F5", "C6H11O5", "F", "HF"):
            self.assertTrue(
                check_common_frag(Formula.from_string(frag), self.gd),
                f"Expected common fragment {frag} in common_db v1.0",
            )

    def test_f2_polarity_independent_glycoside_annotation(self):
        pos_mf = make_feature(
            "f2_gly_pos",
            "C12H16O7",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C6H7O2", 1, 100.0)],
        )
        neg_mf = make_feature(
            "f2_gly_neg",
            "C12H16O7",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[("C6H5O2", -1, 100.0)],
        )
        self.buddy.add_data([pos_mf, neg_mf])
        self.buddy.annotate_formula()
        for feat, label in ((pos_mf, "pos"), (neg_mf, "neg")):
            cands = feat.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates in {label}")
            self.assertEqual(str(cands[0].formula), "C12H16O7")
            self.assertGreaterEqual(cands[0].exp_ms2_sum_int, 0.90)

    def test_f2_common_loss_vs_exotic_loss_ranking(self):
        self.assertTrue(check_common_nl(Formula.from_string("C6H10O5"), self.gd))
        self.assertFalse(check_common_nl(Formula.from_string("C3H2ClBr"), self.gd))
        mf = make_feature(
            "f2_common_vs_exotic",
            "C12H16O7",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[
                ("C6H5O2", -1, 100.0),   # loss C6H10O5
                ("C12H13O6", -1, 60.0),  # loss H2O
                ("C11H15O5", -1, 40.0),  # loss CO2
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C12H16O7")
        self.assertGreaterEqual(cands[0].normed_estimated_prob, 0.80)


class TestTier1PhysicochemicalRules(unittest.TestCase):
    """E2E-F5: O<2P DB relaxation, exact 12-elem lookup, dbe>=-0.5, %1.0 radical."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f5_o_lt_2p_triphenylphosphine_oxide_db_backed(self):
        mf = make_feature(
            "f5_tppo",
            "C18H15OP",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C12H10OP", 1, 100.0),
                ("C12H8", 1, 50.0),
                ("C6H5", 1, 35.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C18H15OP")
        self.assertTrue(cands[0].db_existed)

    def test_f5_o_lt_2p_tributylphosphine_oxide_db_backed(self):
        mf = make_feature(
            "f5_tbpo",
            "C12H27OP",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C8H19OP", 1, 100.0),
                ("C4H11OP", 1, 80.0),
                ("C4H9", 1, 45.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C12H27OP")
        self.assertTrue(cands[0].db_existed)

    def test_f5_check_formula_existence_exact_12elem_rejects_collision(self):
        real_formula = Formula.from_string("C13H10N4O4S2")
        decoy_formula = Formula.from_string("C12H16O6P2S")
        assert_no_dbe_or_senior_invalid(real_formula)
        assert_no_dbe_or_senior_invalid(decoy_formula)
        self.assertLess(abs(real_formula.mass - decoy_formula.mass), 1e-4)

        mass_window_hits = [
            str(item)
            for item in query_neutral_mass(
                float(decoy_formula.mass), 1e-4, ppm=False, halogen=False, gd=self.gd
            )
        ]
        self.assertIn("C13H10N4O4S2", mass_window_hits)

        real_exists, _ = check_formula_existence(
            real_formula.array.copy(), pos_mode=True, frag=False, gd=self.gd
        )
        decoy_exists, _ = check_formula_existence(
            decoy_formula.array.copy(), pos_mode=True, frag=False, gd=self.gd
        )
        self.assertTrue(real_exists)
        self.assertFalse(decoy_exists)

    def test_f5_subformula_dbe_minus_half_targeted_and_public(self):
        frag_mz = calc_exact_mass("C2H8NO3S", charge=1)
        mf = make_feature(
            "f5_dbe_neg_half",
            "C25H50N2O6S",
            adduct_str="[M+H]+",
            ms1_isotopes=False,
            fragments=[("C2H8NO3S", 1, 100.0)],
        )
        mf.data_preprocess(False, 0.01, 0.01, 0.02, 4, 0.01, 6)
        cf = CandidateFormula(
            formula=Formula.from_string("C25H50N2O6S"),
            charged_formula=Formula.from_string("C25H51N2O6S", charge=1),
            exp_ms2_sum_int=1.0,
            db_existed=True,
        )
        mf.candidate_formula_list = [cf]
        annotated_mf = assign_subformula_cand_form(mf, ppm=False, ms2_tol=0.01)
        assigned_cf = annotated_mf.candidate_formula_list[0]
        self.assertIsNotNone(assigned_cf.ms2_raw_explanation)
        assigned_strs = [str(f) for f in assigned_cf.ms2_raw_explanation.explanation_list]
        self.assertEqual(assigned_strs, ["C2H8NO3S"])

        pub_res = assign_subformula(
            [frag_mz],
            "C25H50N2O6S",
            "[M+H]+",
            ms2_tol=0.01,
            ppm=False,
            dbe_cutoff=-0.5,
        )
        self.assertEqual(len(pub_res), 1)
        self.assertIn("C2H8NO3S", [fr.formula for fr in pub_res[0].formulas])

    def test_f5_check_formula_existence_odd_dbe_radical(self):
        for formula_str in ("C4H8", "C4H4O", "C10H8"):
            f = Formula.from_string(formula_str)
            self.assertEqual(f.dbe % 2.0, 1.0, f"Expected odd DBE for {formula_str}")
            db_existed, _ = check_formula_existence(
                f.array.copy(), pos_mode=True, frag=True, gd=self.gd
            )
            self.assertTrue(db_existed, f"Expected odd-DBE radical {formula_str} to exist")

            # Verify no invalid dbe % 1 != 0 entry exists near the (M - H) mass
            # so v0.4.0 invalid DB rows cannot mask a `% 2 == 0` radical bug.
            mh_comp = dict(f.composition)
            mh_comp["H"] -= 1
            mh_mass = float(Formula(mh_comp, charge=0).mass)
            near_mh = query_neutral_mass(
                mh_mass, 1e-3, ppm=False, halogen=True, gd=self.gd
            )
            invalid_non_int = [str(item) for item in near_mh if item.dbe % 1.0 != 0.0]
            self.assertEqual(
                invalid_non_int,
                [],
                f"Invalid non-integer DBE entries found near M-H of {formula_str}: {invalid_non_int}",
            )

    def test_f5_o_lt_2p_non_db_formula_not_invented(self):
        non_db_str = "C31H41O2P3"
        non_db_mass = calc_exact_mass(non_db_str, charge=0)
        db_hits = [
            str(item)
            for item in query_neutral_mass(non_db_mass, 1e-4, ppm=False, halogen=True, gd=self.gd)
        ]
        self.assertNotIn(non_db_str, db_hits)

        mf = make_feature(
            "f5_non_db_o_lt_2p",
            non_db_str,
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C20H25O2P2", 1, 100.0),
                ("C11H17P", 1, 80.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        for cand in cands:
            self.assertNotEqual(str(cand.formula), non_db_str)
            comp = cand.formula.composition
            if comp.get("P", 0) > 0 and comp.get("O", 0) < 2 * comp["P"]:
                self.assertTrue(
                    cand.db_existed,
                    f"Non-DB O<2P candidate {cand.formula} must not be invented",
                )


if __name__ == "__main__":
    unittest.main()
