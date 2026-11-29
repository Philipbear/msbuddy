"""Tier 3 E2E pairwise combination tests covering E2E-F1 through E2E-F10."""

import inspect
import tempfile
import unittest
from pathlib import Path

from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig, assign_subformula
from msbuddy.base import Formula
from msbuddy.load import init_db
from msbuddy.query import check_common_frag, check_common_nl, check_formula_existence, query_neutral_mass

from tests.e2e.helpers import (
    assert_no_dbe_or_senior_invalid,
    calc_dbe,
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
)


class TestTier3PairwiseCoreCombinations(unittest.TestCase):
    """Tier 3 pairwise combinations #1-#7 across E2E-F1..E2E-F8."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_pair01_f1_f3_over_800da_lipid_and_glycan_default_config(self):
        cfg = make_config()
        self.assertFalse(hasattr(cfg, "prior_mode"))
        self.assertEqual(cfg.db_mode, 1)
        self.assertIs(inspect.signature(MsbuddyConfig.__init__).parameters["halogen"].default, True)
        for hal in ("F", "Cl", "Br", "I"):
            self.assertGreater(cfg.element_ranges[hal][1], 0)
        self.assertEqual(cfg.element_ranges["C"], (0, 150))
        self.assertEqual(cfg.element_ranges["H"], (0, 300))
        self.assertEqual(cfg.element_ranges["N"], (0, 30))
        self.assertEqual(cfg.element_ranges["O"], (0, 50))

        buddy = Msbuddy(cfg)
        lipid = make_feature(
            "p1_lipid_c84",
            "C84H162O6",
            adduct_str="[M+NH4]+",
            ms1_isotopes=True,
            fragments=[
                ("C55H105O4", 1, 100.0),
                ("C29H57O2", 1, 60.0),
                ("C27H53O", 1, 40.0),
            ],
        )
        glycan = make_feature(
            "p1_glycan_o35",
            "C42H70O35",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[
                ("C36H60O30Na", 1, 100.0),
                ("C30H50O25Na", 1, 75.0),
                ("C24H40O20Na", 1, 50.0),
            ],
        )
        self.assertGreater(lipid.mz, 800.0)
        self.assertGreater(glycan.mz, 800.0)

        buddy.add_data([lipid, glycan])
        buddy.annotate_formula()

        for mf, expected_formula in ((lipid, "C84H162O6"), (glycan, "C42H70O35")):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates returned for {mf.identifier}")
            top1 = cands[0]
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertTrue(top1.db_existed)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.80)

    def test_pair02_f1_f7_over_800da_pfas_and_chlorinated_1da_ms2(self):
        pfas = make_feature(
            "p2_pfas800_1da",
            "C16HF31O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[
                ("C15F31", -1, 100.0),
                ("C8F17", -1, 50.0),
                ("C3F7", -1, 35.0),
            ],
            ms2_isotopes=False,
        )
        cl_narrow = make_feature(
            "p2_cl800_1da",
            "C42H58Cl2O14",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[
                ("C24H34ClO7", 1, 100.0),
                ("C18H26ClO5", 1, 70.0),
                ("C12H16ClO3", 1, 45.0),
            ],
            ms2_isotopes=False,
        )
        cl_full = make_feature(
            "p2_cl800_full",
            "C42H58Cl2O14",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[
                ("C24H34ClO7", 1, 100.0),
                ("C18H26ClO5", 1, 70.0),
                ("C12H16ClO3", 1, 45.0),
            ],
            ms2_isotopes=True,
        )
        self.assertGreater(pfas.mz, 800.0)
        self.assertGreater(cl_narrow.mz, 800.0)

        self.buddy.add_data([pfas, cl_narrow, cl_full])
        self.buddy.annotate_formula()

        pfas_cands = pfas.candidate_formula_list or []
        self.assertGreater(len(pfas_cands), 0)
        pfas_top = pfas_cands[0]
        self.assertEqual(str(pfas_top.formula), "C16HF31O2")
        self.assertTrue(pfas_top.db_existed)
        self.assertGreaterEqual(pfas_top.exp_ms2_sum_int, 0.95)
        self.assertGreaterEqual(pfas_top.normed_estimated_prob, 0.90)

        narrow_cands = cl_narrow.candidate_formula_list or []
        self.assertGreater(len(narrow_cands), 0)
        cl_narrow_top = narrow_cands[0]
        self.assertEqual(str(cl_narrow_top.formula), "C42H58Cl2O14")
        self.assertTrue(cl_narrow_top.db_existed)
        self.assertGreaterEqual(cl_narrow_top.exp_ms2_sum_int, 0.95)
        self.assertGreaterEqual(cl_narrow_top.normed_estimated_prob, 0.85)
        for competitor in narrow_cands[1:]:
            self.assertLess(competitor.normed_estimated_prob, cl_narrow_top.normed_estimated_prob)

        full_cands = cl_full.candidate_formula_list or []
        self.assertGreater(len(full_cands), 0)
        cl_full_top = full_cands[0]
        self.assertEqual(str(cl_full_top.formula), "C42H58Cl2O14")
        self.assertGreaterEqual(
            cl_full_top.normed_estimated_prob,
            cl_narrow_top.normed_estimated_prob - 0.05,
        )

    def test_pair03_f2_f4_common_db_polarity_independent_with_adduct_auto(self):
        for nl_str in ("C6H10O5", "CH2O2"):
            nl_formula = Formula.from_string(nl_str)
            self.assertTrue(check_common_nl(nl_formula, self.gd))
            for pos_mode in (True, False):
                _, in_common = check_formula_existence(
                    nl_formula.array.copy(),
                    pos_mode=pos_mode,
                    frag=False,
                    gd=self.gd,
                )
                self.assertTrue(in_common, f"{nl_str} missing in common_db for pos_mode={pos_mode}")

        rutin_h = make_feature(
            "p3_rutin_h",
            "C27H30O16",
            adduct_str="[M+H]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C21H21O12", 1, 100.0),
                ("C15H11O7", 1, 85.0),
            ],
        )
        rutin_na = make_feature(
            "p3_rutin_na",
            "C27H30O16",
            adduct_str="[M+Na]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C21H20O12Na", 1, 100.0),
                ("C15H10O7Na", 1, 70.0),
                ("C12H20O9Na", 1, 45.0),
            ],
        )
        m5_hcoo = make_feature(
            "p3_m5_hcoo",
            "C30H52O26",
            adduct_str="[M+HCOO]-",
            adduct_param="auto",
            charge=-1,
            ms1_isotopes=True,
            fragments=[
                ("C30H51O26", -1, 100.0),
                ("C24H41O21", -1, 75.0),
                ("C18H31O16", -1, 50.0),
            ],
        )

        self.buddy.add_data([rutin_h, rutin_na, m5_hcoo])
        self.buddy.annotate_formula()

        expectations = (
            (rutin_h, "C27H30O16", {"[M+H]+"}),
            (rutin_na, "C27H30O16", {"[M+Na]+"}),
            (m5_hcoo, "C30H52O26", {"[M+HCOO]-", "[M+CH2O2-H]-", "[M+HCOOH-H]-"}),
        )
        for mf, expected_formula, valid_adducts in expectations:
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            self.assertIsNotNone(mf.adduct)
            self.assertIn(mf.adduct.string, valid_adducts)
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertTrue(top1.db_existed)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_pair04_f4_f6_adduct_auto_dimer_vs_monomer_decoy(self):
        caf_dimer = make_feature(
            "p4_caf_2mh",
            "C8H10N4O2",
            adduct_str="[2M+H]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C8H11N4O2", 1, 100.0),
                ("C6H8N3O", 1, 55.0),
                ("C5H8N3", 1, 35.0),
            ],
        )
        trp_dimer = make_feature(
            "p4_trp_2mh",
            "C11H12N2O2",
            adduct_str="[2M+H]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C11H13N2O2", 1, 100.0),
                ("C11H10NO2", 1, 65.0),
                ("C10H11N2", 1, 40.0),
            ],
        )
        res_dimer = make_feature(
            "p4_res_2m_h",
            "C14H12O3",
            adduct_str="[2M-H]-",
            adduct_param="auto",
            charge=-1,
            ms1_isotopes=True,
            fragments=[
                ("C14H11O3", -1, 100.0),
                ("C12H9O2", -1, 45.0),
            ],
        )

        self.buddy.add_data([caf_dimer, trp_dimer, res_dimer])
        self.buddy.annotate_formula()

        cases = (
            (caf_dimer, "C8H10N4O2", "[2M+H]+", "C16H20N8O4"),
            (trp_dimer, "C11H12N2O2", "[2M+H]+", "C22H24N4O4"),
            (res_dimer, "C14H12O3", "[2M-H]-", "C28H24O6"),
        )
        for mf, expected_formula, expected_adduct, decoy_formula in cases:
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            self.assertIsNotNone(mf.adduct)
            self.assertEqual(mf.adduct.m, 2)
            self.assertEqual(mf.adduct.string, expected_adduct)
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
            for cand in cands:
                if str(cand.formula) == decoy_formula:
                    self.assertGreater(top1.normed_estimated_prob, cand.normed_estimated_prob)

    def test_pair05_f5_f7_o_lt_2p_organophosphate_1da_ms2(self):
        cl3op = make_feature(
            "p5_cl3op_1da",
            "C18H12Cl3OP",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[
                ("C12H8Cl2OP", 1, 100.0),
                ("C12H9Cl2", 1, 60.0),
                ("C6H4Cl", 1, 40.0),
            ],
            ms2_isotopes=False,
        )
        tpps = make_feature(
            "p5_tpps_1da",
            "C18H15PS",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=[
                ("C12H10PS", 1, 100.0),
                ("C12H10P", 1, 65.0),
                ("C6H5S", 1, 40.0),
            ],
            ms2_isotopes=False,
        )

        self.buddy.add_data([cl3op, tpps])
        self.buddy.annotate_formula()

        for mf, expected_formula in ((cl3op, "C18H12Cl3OP"), (tpps, "C18H15PS")):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertTrue(top1.db_existed)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.70)

    def test_pair06_f5_f8_dbe_minus_half_subformula_and_doubly_charged(self):
        self.assertEqual(calc_dbe("C3H11N2"), -0.5)
        self.assertEqual(calc_dbe("C7H20N3"), -0.5)

        spermine = make_feature(
            "p6_spermine_z2",
            "C10H26N4",
            adduct_str="[M+2H]2+",
            adduct_param=None,
            charge=2,
            ms1_isotopes=True,
            fragments=[
                ("C3H11N2", 1, 100.0),
                ("C7H20N3", 1, 80.0),
                ("C7H17N2", 1, 50.0),
            ],
        )
        self.buddy.add_data(spermine)
        self.buddy.annotate_formula()

        self.assertIsNotNone(spermine.adduct)
        self.assertEqual(spermine.adduct.string, "[M+2H]2+")
        cands = spermine.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        top1 = cands[0]
        self.assertEqual(str(top1.formula), "C10H26N4")
        self.assertIsNotNone(top1.adduct)
        self.assertEqual(top1.adduct.string, "[M+2H]2+")
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
        self.assertIsNotNone(top1.ms2_raw_explanation)
        self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)

        pub_res = assign_subformula(
            [calc_exact_mass("C3H11N2", 1), calc_exact_mass("C7H20N3", 1)],
            "C10H26N4",
            "[M+2H]2+",
            ms2_tol=10,
            ppm=True,
            dbe_cutoff=-0.5,
        )
        self.assertEqual(len(pub_res), 2)
        self.assertIn("C3H11N2", [fr.formula for fr in pub_res[0].formulas])
        self.assertIn("C7H20N3", [fr.formula for fr in pub_res[1].formulas])

    def test_pair07_f3_f8_fticr_orbitrap_presets_z2_multi_ce_pooling(self):
        prec_mz = calc_ion_mz("C28H44N4O8", "[M+2H]2+")
        ms1_peaks_fticr = make_spectrum(
            make_isotope_envelope("C28H44N4O8", adduct_str="[M+2H]2+", max_peaks=4),
            mz_jitter_ppm=1.0,
            seed=11,
        )
        mgf_records = [
            {
                "title": "p7_fticr_z2_pool",
                "pepmass": prec_mz,
                "charge": "2+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "peaks": list(zip(ms1_peaks_fticr.mz_array, ms1_peaks_fticr.int_array)),
            },
            {
                "title": "p7_fticr_z2_pool",
                "pepmass": prec_mz,
                "charge": "2+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "10 eV",
                "peaks": make_fragment_peaks([("C21H34N3O6", 1, 100.0)], mz_jitter_ppm=1.0, seed=12),
            },
            {
                "title": "p7_fticr_z2_pool",
                "pepmass": prec_mz,
                "charge": "2+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "20 eV",
                "peaks": make_fragment_peaks([("C16H27N2O4", 1, 85.0)], mz_jitter_ppm=1.0, seed=13),
            },
            {
                "title": "p7_fticr_z2_pool",
                "pepmass": prec_mz,
                "charge": "2+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "collision_energy": "40 eV",
                "peaks": make_fragment_peaks([("C7H12NO2", 1, 60.0)], mz_jitter_ppm=1.0, seed=14),
            },
        ]

        fticr_buddy = Msbuddy(make_config(ms_instr="fticr"))
        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "p7_fticr_z2_pool.mgf", mgf_records)
            fticr_buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(fticr_buddy.data), 1)
            fticr_buddy.annotate_formula()
        fticr_feat = fticr_buddy.data[0]

        orb_buddy = Msbuddy(make_config(ms_instr="orbitrap"))
        ms1_spec_orb = make_spectrum(
            make_isotope_envelope("C28H44N4O8", adduct_str="[M+2H]2+", max_peaks=4),
            mz_jitter_ppm=2.0,
            seed=21,
        )
        try:
            mf_orb = MetaFeature(
                "p7_orb_z2_pool",
                prec_mz,
                2,
                ms1=ms1_spec_orb,
                ms2=[
                    make_ms2_spectrum([("C21H34N3O6", 1, 100.0)], mz_jitter_ppm=2.0, seed=22),
                    make_ms2_spectrum([("C16H27N2O4", 1, 85.0)], mz_jitter_ppm=2.0, seed=23),
                    make_ms2_spectrum([("C7H12NO2", 1, 60.0)], mz_jitter_ppm=2.0, seed=24),
                ],
            )
            orb_buddy.add_data(mf_orb)
            orb_buddy.annotate_formula()
        except (TypeError, AttributeError) as exc:
            self.fail(f"API multi-spectrum pooling with orbitrap preset not supported: {exc}")

        for label, feat in (("fticr_mgf", fticr_feat), ("orbitrap_api", mf_orb)):
            cands = feat.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {label}")
            top1 = cands[0]
            self.assertEqual(str(top1.formula), "C28H44N4O8")
            self.assertIsNotNone(top1.adduct)
            self.assertEqual(top1.adduct.string, "[M+2H]2+")
            self.assertGreater(top1.exp_ms2_sum_int, 0.0)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)


class TestTier3PairwiseCalibrationCliAndDbCombinations(unittest.TestCase):
    """Tier 3 pairwise combinations #8-#14 across E2E-F1..E2E-F10."""

    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_pair08_multiply_charged_cl_s_ion_1da_vs_full_isotopes(self):
        frags = [
            ("C12H15ClN2O2", 1, 100.0),
            ("C12H15ClN2O2S", 1, 80.0),
            ("C10H11ClN2OS", 1, 75.0),
            ("C20H19Cl2N4O2S", 1, 55.0),
        ]
        narrow_mf = make_feature(
            "p8_z2_1da",
            "C24H28Cl2N4O4S",
            adduct_str="[M+2H]2+",
            adduct_param=None,
            charge=2,
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=frags,
            ms2_isotopes=False,
        )
        full_mf = make_feature(
            "p8_z2_full",
            "C24H28Cl2N4O4S",
            adduct_str="[M+2H]2+",
            adduct_param=None,
            charge=2,
            ms1_isotopes=True,
            max_ms1_peaks=4,
            fragments=frags,
            ms2_isotopes=True,
            max_ms2_iso_peaks=3,
        )

        self.buddy.add_data([narrow_mf, full_mf])
        self.buddy.annotate_formula()

        narrow_cands = narrow_mf.candidate_formula_list or []
        full_cands = full_mf.candidate_formula_list or []
        self.assertGreater(len(narrow_cands), 0)
        self.assertGreater(len(full_cands), 0)

        narrow_top = narrow_cands[0]
        full_top = full_cands[0]
        for top1 in (narrow_top, full_top):
            self.assertEqual(str(top1.formula), "C24H28Cl2N4O4S")
            self.assertIsNotNone(top1.adduct)
            self.assertEqual(top1.adduct.string, "[M+2H]2+")
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.90)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)
            self.assertGreaterEqual(top1.ms1_isotope_similarity, 0.90)

        self.assertGreaterEqual(narrow_top.normed_estimated_prob, 0.70)
        self.assertGreaterEqual(full_top.normed_estimated_prob, 0.90)
        self.assertGreaterEqual(
            full_top.normed_estimated_prob,
            narrow_top.normed_estimated_prob - 0.02,
        )

    def test_pair09_dimer_batch_calibrated_posterior_and_batch_fdr(self):
        d1 = make_feature(
            "p9_d1_2mh",
            "C10H12ClNO2",
            adduct_str="[2M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C10H13ClNO2", 1, 100.0),
                ("C9H9ClNO", 1, 60.0),
                ("C7H6ClO", 1, 40.0),
            ],
        )
        d2 = make_feature(
            "p9_d2_2mna",
            "C9H11NO2",
            adduct_str="[2M+Na]+",
            ms1_isotopes=True,
            fragments=[
                ("C9H11NO2Na", 1, 100.0),
                ("C8H10N", 1, 65.0),
            ],
        )
        d3 = make_feature(
            "p9_d3_2m_h",
            "C15H12O6",
            adduct_str="[2M-H]-",
            ms1_isotopes=True,
            fragments=[
                ("C15H11O6", -1, 100.0),
                ("C9H7O4", -1, 55.0),
            ],
        )
        d4_ms1 = make_feature(
            "p9_d4_ms1_only",
            "C8H10N4O2",
            adduct_str="[2M+H]+",
            ms1_isotopes=True,
            fragments=None,
        )
        d5_unmatched = MetaFeature(
            "p9_d5_unmatched",
            calc_ion_mz("C12H16O4", "[2M+H]+"),
            1,
            adduct="[2M+H]+",
            ms1=make_spectrum(make_isotope_envelope("C12H16O4", adduct_str="[2M+H]+", max_peaks=4)),
            ms2=make_spectrum([(77.7777, 100.0), (88.8888, 80.0)]),
        )

        batch = [d1, d2, d3, d4_ms1, d5_unmatched]
        self.buddy.add_data(batch)
        self.buddy.annotate_formula()
        fdr_res = self.buddy.estimate_batch_fdr(fdr_threshold=0.05)
        summary = self.buddy.get_summary()

        self.assertEqual(fdr_res.eligible_count, 5)
        self.assertEqual(len(summary), 5)

        strong_expectations = (
            (0, d1, "C10H12ClNO2"),
            (1, d2, "C9H11NO2"),
            (2, d3, "C15H12O6"),
        )
        strong_probs = []
        strong_peps = []
        strong_qs = []
        for idx, mf, expected_formula in strong_expectations:
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            self.assertIsNotNone(mf.adduct)
            self.assertEqual(mf.adduct.m, 2)
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.85)
            self.assertTrue(fdr_res.selected[idx])
            self.assertLessEqual(summary[idx]["batch_q_value"], 0.05)
            strong_probs.append(top1.normed_estimated_prob)
            strong_peps.append(top1.posterior_error_probability)
            strong_qs.append(summary[idx]["batch_q_value"])

        for idx, mf in ((3, d4_ms1), (4, d5_unmatched)):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            self.assertEqual(top1.exp_ms2_sum_int, 0.0)
            self.assertLess(top1.normed_estimated_prob, min(strong_probs))
            self.assertGreater(top1.posterior_error_probability, max(strong_peps))
            self.assertGreaterEqual(summary[idx]["batch_q_value"], max(strong_qs))

        for idx, mf in enumerate(batch):
            top1 = mf.candidate_formula_list[0]
            self.assertAlmostEqual(
                top1.posterior_error_probability,
                1.0 - top1.normed_estimated_prob,
                places=9,
            )
            self.assertAlmostEqual(summary[idx]["batch_q_value"], fdr_res.q_values[idx], places=9)

    def test_pair10_multi_ce_pooled_batch_and_batch_fdr(self):
        pool_specs = [
            (
                "pool_caf",
                "C8H10N4O2",
                [("C6H8N3O", 1, 100.0)],
                [("C5H7N3", 1, 80.0)],
                [("C4H5N2O", 1, 60.0)],
            ),
            (
                "pool_phe",
                "C9H11NO2",
                [("C8H10N", 1, 100.0)],
                [("C7H7", 1, 75.0)],
                [("C6H6N", 1, 45.0)],
            ),
            (
                "pool_trp",
                "C11H12N2O2",
                [("C11H10NO2", 1, 100.0)],
                [("C10H11N2", 1, 70.0)],
                [("C9H8N", 1, 50.0)],
            ),
        ]

        # Part A: MGF multi-CE pooling + Batch FDR
        mgf_records = []
        for ident, formula_str, ce10, ce20, ce40 in pool_specs:
            prec_mz = calc_ion_mz(formula_str, "[M+H]+")
            ms1_peaks = make_isotope_envelope(formula_str, adduct_str="[M+H]+", max_peaks=4)
            mgf_records.append(
                {
                    "title": ident,
                    "pepmass": prec_mz,
                    "charge": "1+",
                    "mslevel": 1,
                    "ionmode": "POSITIVE",
                    "peaks": ms1_peaks,
                }
            )
            for ce_label, frags in (("10 eV", ce10), ("20 eV", ce20), ("40 eV", ce40)):
                mgf_records.append(
                    {
                        "title": ident,
                        "pepmass": prec_mz,
                        "charge": "1+",
                        "mslevel": 2,
                        "ionmode": "POSITIVE",
                        "collision_energy": ce_label,
                        "peaks": make_fragment_peaks(frags),
                    }
                )

        unmatched_mz = calc_ion_mz("C8H10N4O2", "[M+H]+")
        unmatched_ms1 = make_isotope_envelope("C8H10N4O2", adduct_str="[M+H]+", max_peaks=4)
        mgf_records.extend(
            [
                {
                    "title": "pool_unmatched",
                    "pepmass": unmatched_mz,
                    "charge": "1+",
                    "mslevel": 1,
                    "ionmode": "POSITIVE",
                    "peaks": unmatched_ms1,
                },
                {
                    "title": "pool_unmatched",
                    "pepmass": unmatched_mz,
                    "charge": "1+",
                    "mslevel": 2,
                    "ionmode": "POSITIVE",
                    "collision_energy": "20 eV",
                    "peaks": [(77.7777, 100.0), (88.8888, 80.0)],
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            mgf_path = write_mgf(Path(tmpdir) / "multi_ce_batch.mgf", mgf_records)
            self.buddy.load_mgf(str(mgf_path))
            self.assertEqual(len(self.buddy.data), 4)
            self.buddy.annotate_formula()
            fdr_mgf = self.buddy.estimate_batch_fdr(fdr_threshold=0.05)
            summary_mgf = self.buddy.get_summary()

        self.assert_pooled_batch_fdr_results(
            self.buddy.data,
            [row[1] for row in pool_specs],
            fdr_mgf,
            summary_mgf,
            mode_label="MGF",
        )

        # Part B: Python API MetaFeature(..., ms2=[spec_10, spec_20, spec_40]) + Batch FDR
        api_buddy = Msbuddy(make_config())
        try:
            api_features = []
            for ident, formula_str, ce10, ce20, ce40 in pool_specs:
                prec_mz = calc_ion_mz(formula_str, "[M+H]+")
                ms1_spec = make_spectrum(
                    make_isotope_envelope(formula_str, adduct_str="[M+H]+", max_peaks=4)
                )
                api_features.append(
                    MetaFeature(
                        ident,
                        prec_mz,
                        1,
                        ms1=ms1_spec,
                        ms2=[
                            make_ms2_spectrum(ce10),
                            make_ms2_spectrum(ce20),
                            make_ms2_spectrum(ce40),
                        ],
                    )
                )
            api_features.append(
                MetaFeature(
                    "pool_unmatched",
                    unmatched_mz,
                    1,
                    ms1=make_spectrum(unmatched_ms1),
                    ms2=make_spectrum([(77.7777, 100.0), (88.8888, 80.0)]),
                )
            )
            api_buddy.add_data(api_features)
            api_buddy.annotate_formula()
            fdr_api = api_buddy.estimate_batch_fdr(fdr_threshold=0.05)
            summary_api = api_buddy.get_summary()
        except (TypeError, AttributeError) as exc:
            self.fail(f"API multi-spectrum pooling not supported: {exc}")

        self.assert_pooled_batch_fdr_results(
            api_buddy.data,
            [row[1] for row in pool_specs],
            fdr_api,
            summary_api,
            mode_label="API",
        )

    def assert_pooled_batch_fdr_results(self, features, expected_formulas, fdr_res, summary, mode_label):
        self.assertEqual(len(features), 4)
        self.assertEqual(len(summary), 4)
        unmatched_cands = features[3].candidate_formula_list or []
        self.assertGreater(len(unmatched_cands), 0, f"{mode_label}: no candidates for pool_unmatched")
        unmatched_top = unmatched_cands[0]

        for idx, expected_formula in enumerate(expected_formulas):
            cands = features[idx].candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"{mode_label}: no candidates for index {idx}")
            top1 = cands[0]
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertIsNotNone(top1.ms2_raw_explanation)
            self.assertGreaterEqual(
                len(top1.ms2_raw_explanation),
                2,
                f"{mode_label}: complementary CE scans were not pooled for {expected_formula}",
            )
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.85)
            self.assertTrue(fdr_res.selected[idx])
            self.assertLessEqual(summary[idx]["batch_q_value"], 0.05)
            self.assertGreater(top1.normed_estimated_prob, unmatched_top.normed_estimated_prob)
            self.assertLess(top1.posterior_error_probability, unmatched_top.posterior_error_probability)
            self.assertLessEqual(summary[idx]["batch_q_value"], summary[3]["batch_q_value"])

        for idx in range(4):
            self.assertAlmostEqual(summary[idx]["batch_q_value"], fdr_res.q_values[idx], places=9)

    def test_pair11_cli_mgf_qtof_default_halogen_and_details(self):
        pfos_mz = calc_ion_mz("C8HF17O3S", "[M-H]-") * (1.0 - 3e-6)
        pfos_ms1 = [(mz * (1.0 - 3e-6), intensity) for mz, intensity in make_isotope_envelope("C8HF17O3S", adduct_str="[M-H]-", max_peaks=4)]
        pfos_ms2 = make_fragment_peaks(
            [("FO3S", -1, 100.0), ("O3S", -1, 75.0), ("C8F17", -1, 35.0)],
            mz_jitter_ppm=14.0,
            seed=11,
        )

        chl_mz = calc_ion_mz("C11H12Cl2N2O5", "[M-H]-") * (1.0 + 3e-6)
        chl_ms1 = [(mz * (1.0 + 3e-6), intensity) for mz, intensity in make_isotope_envelope("C11H12Cl2N2O5", adduct_str="[M-H]-", max_peaks=4)]
        chl_ms2 = make_fragment_peaks(
            [("C11H10Cl2NO5", -1, 100.0), ("C9H9Cl2N2O3", -1, 60.0)],
            mz_jitter_ppm=14.0,
            seed=12,
        )

        records = [
            {
                "title": "pfos_qtof",
                "pepmass": pfos_mz,
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "rt": 312.5,
                "peaks": pfos_ms1,
            },
            {
                "title": "pfos_qtof",
                "pepmass": pfos_mz,
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "rt": 312.5,
                "peaks": pfos_ms2,
            },
            {
                "title": "chl_qtof",
                "pepmass": chl_mz,
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "rt": 245.1,
                "peaks": chl_ms1,
            },
            {
                "title": "chl_qtof",
                "pepmass": chl_mz,
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "rt": 245.1,
                "peaks": chl_ms2,
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mgf_path = write_mgf(tmp / "qtof_halogen.mgf", records)
            out_dir = tmp / "out_qtof"
            proc = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_dir), "--ms-instr", "qtof", "-d"],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Job finished.", proc.stdout)

            rows = parse_summary_tsv(out_dir / "msbuddy_result_summary.tsv")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["formula_rank_1"], "C8HF17O3S")
            self.assertEqual(rows[1]["formula_rank_1"], "C11H12Cl2N2O5")
            self.assertEqual(rows[0]["adduct"], "[M-H]-")
            self.assertEqual(rows[1]["adduct"], "[M-H]-")

            det_pfos = find_detail_dir(out_dir, "pfos_qtof")
            det_chl = find_detail_dir(out_dir, "chl_qtof")
            self.assertTrue(det_pfos.name.endswith("_rt_312.5"))
            self.assertTrue(det_chl.name.endswith("_rt_245.1"))

            pfos_res = parse_formula_results_tsv(det_pfos / "formula_results.tsv")
            chl_res = parse_formula_results_tsv(det_chl / "formula_results.tsv")
            self.assertGreater(len(pfos_res), 0)
            self.assertGreater(len(chl_res), 0)
            self.assertEqual(pfos_res[0]["formula"], "C8HF17O3S")
            self.assertEqual(pfos_res[0]["explained_ms2_peak"], "3")
            self.assertEqual(pfos_res[0]["total_valid_ms2_peak"], "3")
            self.assertLessEqual(abs(float(pfos_res[0]["mz_error_ppm"])), 10.0)

            self.assertEqual(chl_res[0]["formula"], "C11H12Cl2N2O5")
            self.assertEqual(chl_res[0]["explained_ms2_peak"], "2")
            self.assertEqual(chl_res[0]["total_valid_ms2_peak"], "2")
            self.assertLessEqual(abs(float(chl_res[0]["mz_error_ppm"])), 10.0)

            self.assertGreaterEqual(len(parse_preprocessed_tsv(det_pfos / "ms1_preprocessed.tsv")), 2)
            self.assertEqual(len(parse_preprocessed_tsv(det_pfos / "ms2_preprocessed.tsv")), 3)
            self.assertGreaterEqual(len(parse_preprocessed_tsv(det_chl / "ms1_preprocessed.tsv")), 2)
            self.assertEqual(len(parse_preprocessed_tsv(det_chl / "ms2_preprocessed.tsv")), 2)

    def test_pair12_cli_mgf_adduct_auto_and_mixed_parallel_parity(self):
        records = [
            {
                "title": "auto_caf_na",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+Na]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "auto",
                "peaks": make_isotope_envelope("C8H10N4O2", adduct_str="[M+Na]+", max_peaks=4),
            },
            {
                "title": "auto_caf_na",
                "pepmass": calc_ion_mz("C8H10N4O2", "[M+Na]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "auto",
                "peaks": make_fragment_peaks([("C6H7N3ONa", 1, 100.0), ("C5H6N3Na", 1, 60.0)]),
            },
            {
                "title": "auto_suc_nh4",
                "pepmass": calc_ion_mz("C12H22O11", "[M+NH4]+"),
                "charge": "1+",
                "mslevel": 1,
                "ionmode": "POSITIVE",
                "adduct": "auto",
                "peaks": make_isotope_envelope("C12H22O11", adduct_str="[M+NH4]+", max_peaks=4),
            },
            {
                "title": "auto_suc_nh4",
                "pepmass": calc_ion_mz("C12H22O11", "[M+NH4]+"),
                "charge": "1+",
                "mslevel": 2,
                "ionmode": "POSITIVE",
                "adduct": "auto",
                "peaks": make_fragment_peaks(
                    [("C12H23O11", 1, 100.0), ("C6H11O5", 1, 80.0), ("C6H13O6", 1, 55.0)]
                ),
            },
            {
                "title": "auto_man_cl",
                "pepmass": calc_ion_mz("C6H14O6", "[M+Cl]-"),
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "adduct": "auto",
                "peaks": make_isotope_envelope("C6H14O6", adduct_str="[M+Cl]-", max_peaks=4),
            },
            {
                "title": "auto_man_cl",
                "pepmass": calc_ion_mz("C6H14O6", "[M+Cl]-"),
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "adduct": "auto",
                "peaks": make_fragment_peaks([("C6H13O6", -1, 100.0), ("C3H7O3", -1, 50.0)]),
            },
            {
                "title": "exp_glc_hcoo",
                "pepmass": calc_ion_mz("C6H12O6", "[M+HCOO]-"),
                "charge": "1-",
                "mslevel": 1,
                "ionmode": "NEGATIVE",
                "adduct": "[M+HCOO]-",
                "peaks": make_isotope_envelope("C6H12O6", adduct_str="[M+HCOO]-", max_peaks=4),
            },
            {
                "title": "exp_glc_hcoo",
                "pepmass": calc_ion_mz("C6H12O6", "[M+HCOO]-"),
                "charge": "1-",
                "mslevel": 2,
                "ionmode": "NEGATIVE",
                "adduct": "[M+HCOO]-",
                "peaks": make_fragment_peaks([("C6H11O6", -1, 100.0), ("C3H5O3", -1, 50.0)]),
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mgf_path = write_mgf(tmp / "mixed_adduct.mgf", records)
            out_ser = tmp / "out_serial"
            out_par = tmp / "out_parallel"

            proc_ser = run_cli(
                ["--mgf", str(mgf_path), "-o", str(out_ser), "--ms-instr", "orbitrap"],
            )
            proc_par = run_cli(
                [
                    "--mgf",
                    str(mgf_path),
                    "-o",
                    str(out_par),
                    "--ms-instr",
                    "orbitrap",
                    "-p",
                    "--n-cpu",
                    "2",
                ],
            )
            self.assertEqual(proc_ser.returncode, 0, proc_ser.stderr)
            self.assertEqual(proc_par.returncode, 0, proc_par.stderr)

            rows_ser = parse_summary_tsv(out_ser / "msbuddy_result_summary.tsv")
            rows_par = parse_summary_tsv(out_par / "msbuddy_result_summary.tsv")
            self.assertEqual(len(rows_ser), 4)
            self.assertEqual(len(rows_par), 4)

            expected = [
                ("auto_caf_na", "[M+Na]+", "C8H10N4O2"),
                ("auto_suc_nh4", "[M+NH4]+", "C12H22O11"),
                ("auto_man_cl", "[M+Cl]-", "C6H14O6"),
                ("exp_glc_hcoo", "[M+HCOO]-", "C6H12O6"),
            ]
            for idx, (exp_id, exp_adduct, exp_formula) in enumerate(expected):
                rs = rows_ser[idx]
                rp = rows_par[idx]
                self.assertEqual(rs["identifier"], exp_id)
                self.assertEqual(rs["adduct"], exp_adduct)
                self.assertEqual(rs["formula_rank_1"], exp_formula)
                self.assertEqual(rp["identifier"], rs["identifier"])
                self.assertEqual(rp["adduct"], rs["adduct"])
                for rank_idx in range(1, 6):
                    col = f"formula_rank_{rank_idx}"
                    self.assertEqual(rp[col], rs[col])
                for float_col in ("estimated_fdr", "posterior_error_probability", "batch_q_value"):
                    self.assertAlmostEqual(float(rp[float_col]), float(rs[float_col]), places=8)

    def test_pair13_over_800da_glycan_and_o_lt_2p_exact_12elem_lookup(self):
        # 1. >800 Da glycan and O<2P organophosphate mass/mz queries + DB hygiene
        for formula_str, adduct_str in (
            ("C36H62O31", "[M+Na]+"),
            ("C54H45O2P3", "[M+H]+"),
            ("C60H50O2P4", "[M+H]+"),
        ):
            neutral_mass = calc_exact_mass(formula_str, 0)
            ion_mz = calc_ion_mz(formula_str, adduct_str)
            self.assertGreater(neutral_mass, 800.0)

            mass_hits = [fr.formula for fr in self.buddy.mass_to_formula(neutral_mass, mass_tol=5, ppm=True)]
            mz_hits = [
                fr.formula
                for fr in self.buddy.mz_to_formula(ion_mz, adduct=adduct_str, mz_tol=5, ppm=True)
            ]
            self.assertIn(formula_str, mass_hits)
            self.assertIn(formula_str, mz_hits)

            db_window_hits = query_neutral_mass(neutral_mass, 0.01, ppm=False, halogen=True, gd=self.gd)
            for hit in db_window_hits:
                assert_no_dbe_or_senior_invalid(hit)

        # 2. Exact 12-element DB lookup rejects <1e-4 Da mass collision
        for db_formula in ("C53H42N4P2S", "C54H45O2P3", "C60H50O2P4", "C36H62O31"):
            exists, _ = check_formula_existence(
                Formula.from_string(db_formula).array.copy(),
                pos_mode=True,
                frag=False,
                gd=self.gd,
            )
            self.assertTrue(exists, f"{db_formula} should exist in formula_db")

        colliding_non_db = Formula.from_string("C52H48O2P4")
        colliding_db = Formula.from_string("C53H42N4P2S")
        self.assertLess(abs(colliding_non_db.mass - colliding_db.mass), 1e-4)
        decoy_exists, _ = check_formula_existence(
            colliding_non_db.array.copy(),
            pos_mode=True,
            frag=False,
            gd=self.gd,
        )
        self.assertFalse(decoy_exists)

        # 3. Full annotation on >800 Da O<2P DB-backed formula in dense candidate window
        op_nop = make_feature(
            "p13_nop",
            "C56H68NOP",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C42H41NOP", 1, 100.0),
                ("C30H26OP", 1, 75.0),
                ("C18H16P", 1, 45.0),
            ],
        )
        self.buddy.add_data(op_nop)
        self.buddy.annotate_formula()
        cands = op_nop.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C56H68NOP")
        self.assertTrue(cands[0].db_existed)

    def test_pair14_weighted_common_db_pfas_glycan_1da_neg_mode(self):
        for frag_str in ("CF3", "C2F5", "C6H11O5", "O3S", "HSO4"):
            self.assertTrue(
                check_common_frag(Formula.from_string(frag_str), self.gd),
                f"Expected common fragment {frag_str} in common_db",
            )
        for nl_str in ("HF", "CF2", "C2F4", "SO3", "CO2", "C6H10O5", "C5H8O4", "C8H13NO5"):
            self.assertTrue(
                check_common_nl(Formula.from_string(nl_str), self.gd),
                f"Expected common neutral loss {nl_str} in common_db",
            )

        p14_pfoa = make_feature(
            "p14_pfoa",
            "C8HF15O2",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            ms2_isotopes=False,
            fragments=[
                ("C7F15", -1, 100.0),
                ("C3F7", -1, 55.0),
                ("C2F5", -1, 40.0),
                ("CF3", -1, 30.0),
            ],
        )
        p14_pfos = make_feature(
            "p14_pfos",
            "C8HF17O3S",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            ms2_isotopes=False,
            fragments=[
                ("FO3S", -1, 100.0),
                ("O3S", -1, 75.0),
                ("C8F17", -1, 40.0),
                ("CF3", -1, 25.0),
            ],
        )
        p14_lacnac = make_feature(
            "p14_lacnac",
            "C14H25NO11",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            ms2_isotopes=False,
            fragments=[
                ("C8H14NO6", -1, 100.0),
                ("C6H11O6", -1, 80.0),
                ("C6H9O5", -1, 45.0),
            ],
        )
        p14_raffinose = make_feature(
            "p14_raffinose",
            "C18H32O16",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            ms2_isotopes=False,
            fragments=[
                ("C12H21O11", -1, 100.0),
                ("C6H11O6", -1, 75.0),
                ("C6H9O5", -1, 50.0),
            ],
        )

        features = [p14_pfoa, p14_pfos, p14_lacnac, p14_raffinose]
        self.buddy.add_data(features)
        self.buddy.annotate_formula()

        expected = ("C8HF15O2", "C8HF17O3S", "C14H25NO11", "C18H32O16")
        for mf, expected_formula in zip(features, expected):
            cands = mf.candidate_formula_list or []
            self.assertGreater(len(cands), 0, f"No candidates for {mf.identifier}")
            top1 = cands[0]
            self.assertEqual(str(top1.formula), expected_formula)
            self.assertIsNotNone(top1.adduct)
            self.assertEqual(top1.adduct.string, "[M-H]-")
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
            self.assertGreaterEqual(top1.normed_estimated_prob, 0.85)


if __name__ == "__main__":
    unittest.main()
