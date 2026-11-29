"""Tier 1 E2E feature tests for E2E-F3 (config/policy), E2E-F4 (adducts), and E2E-F6 (dimers)."""

import inspect
import unittest

from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig

from tests.e2e.helpers import (
    make_config,
    make_feature,
    run_cli,
)


class TestTier1ConfigAndPolicy(unittest.TestCase):
    """E2E-F3: prior-free policy, instrument presets & expanded default bounds."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f3_prior_free_no_prior_mode_on_config_or_engine(self):
        cfg_sig = inspect.signature(MsbuddyConfig.__init__)
        eng_sig = inspect.signature(Msbuddy.__init__)
        self.assertNotIn("prior_mode", cfg_sig.parameters)
        self.assertNotIn("prior_mode", eng_sig.parameters)

        cfg = make_config()
        self.assertFalse(hasattr(cfg, "prior_mode"))
        self.assertFalse(hasattr(self.buddy, "prior_mode"))
        with self.assertRaises(TypeError):
            MsbuddyConfig(prior_mode="biology")

    def test_f3_halogen_enabled_by_default_and_annotates_chlorinated_compound(self):
        cfg = make_config()
        self.assertEqual(cfg.db_mode, 1)
        self.assertGreater(cfg.element_ranges["F"][1], 0)
        self.assertGreater(cfg.element_ranges["Cl"][1], 0)
        self.assertGreater(cfg.element_ranges["Br"][1], 0)
        self.assertGreater(cfg.element_ranges["I"][1], 0)

        mf = make_feature(
            "f3_chloramphenicol",
            "C11H12Cl2N2O5",
            adduct_str="[M-H]-",
            ms1_isotopes=True,
            fragments=[
                ("C11H10Cl2NO5", -1, 100.0),
                ("C9H9Cl2N2O3", -1, 60.0),
                ("C6H4NO2", -1, 45.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C11H12Cl2N2O5")

    def test_f3_instrument_presets_fticr_orbitrap_tof_aliases(self):
        fticr = make_config(ms_instr="fticr")
        self.assertEqual((fticr.ms_instr, fticr.ppm, fticr.ms1_tol, fticr.ms2_tol), ("fticr", True, 2, 5))

        orbitrap = make_config(ms_instr="orbitrap")
        self.assertEqual((orbitrap.ms_instr, orbitrap.ppm, orbitrap.ms1_tol, orbitrap.ms2_tol), ("orbitrap", True, 5, 10))

        for alias in ("tof", "qtof", "timstof"):
            cfg = make_config(ms_instr=alias)
            self.assertEqual((cfg.ms_instr, cfg.ppm, cfg.ms1_tol, cfg.ms2_tol), ("tof", True, 10, 20))

        default_cfg = make_config()
        self.assertEqual((default_cfg.ms_instr, default_cfg.ppm, default_cfg.ms1_tol, default_cfg.ms2_tol), (None, True, 5, 10))

        fticr_buddy = Msbuddy(fticr)
        mf = make_feature(
            "f3_nicotine_fticr",
            "C10H14N2",
            adduct_str="[M+H]+",
            ms1_isotopes=True,
            fragments=[("C8H9N", 1, 100.0), ("C5H6N", 1, 55.0)],
            mz_jitter_ppm=1.0,
            seed=7,
        )
        fticr_buddy.add_data(mf)
        fticr_buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C10H14N2")

    def test_f3_default_element_ranges_expanded_bounds(self):
        ranges = MsbuddyConfig().element_ranges
        self.assertEqual(ranges["C"], (0, 150))
        self.assertEqual(ranges["H"], (0, 300))
        self.assertEqual(ranges["N"], (0, 30))
        self.assertEqual(ranges["O"], (0, 50))

        proc = run_cli(["--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Default: 150", proc.stdout)
        self.assertIn("Default: 300", proc.stdout)
        self.assertIn("Default: 30", proc.stdout)
        self.assertIn("Default: 50", proc.stdout)

    def test_f3_default_config_annotates_high_carbon_lipid_above_80_carbons(self):
        mf = make_feature(
            "f3_c90_lipid",
            "C90H174O6",
            adduct_str="[M+NH4]+",
            ms1_isotopes=True,
            fragments=[
                ("C57H109O4", 1, 100.0),
                ("C33H63O", 1, 60.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C90H174O6")

    def test_f3_default_config_annotates_high_oxygen_glycan_above_30_oxygens(self):
        mf = make_feature(
            "f3_o31_glycan",
            "C36H62O31",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[
                ("C18H32NaO16", 1, 100.0),
                ("C12H22NaO11", 1, 70.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(str(cands[0].formula), "C36H62O31")


class TestTier1AdductHandling(unittest.TestCase):
    """E2E-F4: adduct defaults (None -> [M+H]+/[M-H]-), explicit adducts, and 'auto'."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f4_adduct_none_defaults_to_protonated_and_deprotonated(self):
        pos_mf = make_feature(
            "f4_pos_none",
            "C8H10N4O2",
            adduct_str="[M+H]+",
            adduct_param=None,
            charge=1,
            ms1_isotopes=True,
            fragments=[("C6H8N3O", 1, 100.0), ("C5H7N3", 1, 55.0)],
        )
        neg_mf = make_feature(
            "f4_neg_none",
            "C13H18O2",
            adduct_str="[M-H]-",
            adduct_param=None,
            charge=-1,
            ms1_isotopes=True,
            fragments=[("C12H17", -1, 100.0)],
        )
        self.assertEqual(pos_mf.adduct.string, "[M+H]+")
        self.assertEqual(neg_mf.adduct.string, "[M-H]-")

        self.buddy.add_data([pos_mf, neg_mf])
        self.buddy.annotate_formula()
        self.assertEqual(str(pos_mf.candidate_formula_list[0].formula), "C8H10N4O2")
        self.assertEqual(str(neg_mf.candidate_formula_list[0].formula), "C13H18O2")

    def test_f4_explicit_positive_adducts_na_and_nh4(self):
        na_mf = make_feature(
            "f4_glc_na",
            "C6H12O6",
            adduct_str="[M+Na]+",
            ms1_isotopes=True,
            fragments=[("C6H10NaO5", 1, 100.0), ("C4H8NaO4", 1, 60.0)],
        )
        nh4_mf = make_feature(
            "f4_sucrose_nh4",
            "C12H22O11",
            adduct_str="[M+NH4]+",
            ms1_isotopes=True,
            fragments=[
                ("C12H23O11", 1, 100.0),
                ("C6H11O5", 1, 75.0),
                ("C6H13O6", 1, 50.0),
            ],
        )
        self.buddy.add_data([na_mf, nh4_mf])
        self.buddy.annotate_formula()

        na_top = na_mf.candidate_formula_list[0]
        self.assertEqual(str(na_top.formula), "C6H12O6")
        self.assertEqual(na_top.adduct.string, "[M+Na]+")

        nh4_top = nh4_mf.candidate_formula_list[0]
        self.assertEqual(str(nh4_top.formula), "C12H22O11")
        self.assertEqual(nh4_top.adduct.string, "[M+NH4]+")

    def test_f4_explicit_negative_adducts_cl_and_hcoo(self):
        cl_mf = make_feature(
            "f4_glc_cl",
            "C6H12O6",
            adduct_str="[M+Cl]-",
            ms1_isotopes=True,
            fragments=[("C6H11O6", -1, 100.0), ("C3H5O3", -1, 55.0)],
        )
        hcoo_mf = make_feature(
            "f4_glc_hcoo",
            "C6H12O6",
            adduct_str="[M+HCOO]-",
            ms1_isotopes=True,
            fragments=[
                ("C6H11O6", -1, 100.0),
                ("C3H5O3", -1, 50.0),
                ("C2H3O2", -1, 35.0),
            ],
        )
        self.buddy.add_data([cl_mf, hcoo_mf])
        self.buddy.annotate_formula()

        cl_top = cl_mf.candidate_formula_list[0]
        self.assertEqual(str(cl_top.formula), "C6H12O6")
        self.assertEqual(cl_top.adduct.string, "[M+Cl]-")

        hcoo_top = hcoo_mf.candidate_formula_list[0]
        self.assertEqual(str(hcoo_top.formula), "C6H12O6")
        self.assertEqual(hcoo_top.adduct.string, "[M+HCOO]-")

    def test_f4_adduct_auto_identifies_sodiated_positive_ion(self):
        mf = make_feature(
            "f4_auto_na",
            "C8H10N4O2",
            adduct_str="[M+Na]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C6H7N3ONa", 1, 100.0),
                ("C5H6N3Na", 1, 60.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(mf.adduct.string, "[M+Na]+")
        self.assertEqual(str(cands[0].formula), "C8H10N4O2")

    def test_f4_adduct_auto_identifies_ammonium_positive_ion(self):
        mf = make_feature(
            "f4_auto_nh4",
            "C12H22O11",
            adduct_str="[M+NH4]+",
            adduct_param="auto",
            charge=1,
            ms1_isotopes=True,
            fragments=[
                ("C12H23O11", 1, 100.0),
                ("C6H11O5", 1, 80.0),
                ("C6H13O6", 1, 55.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(mf.adduct.string, "[M+NH4]+")
        self.assertEqual(str(cands[0].formula), "C12H22O11")

    def test_f4_adduct_auto_identifies_chloride_negative_ion(self):
        mf = make_feature(
            "f4_auto_cl",
            "C6H14O6",
            adduct_str="[M+Cl]-",
            adduct_param="auto",
            charge=-1,
            ms1_isotopes=True,
            fragments=[
                ("C6H13O6", -1, 100.0),
                ("C3H7O3", -1, 50.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        cands = mf.candidate_formula_list or []
        self.assertGreater(len(cands), 0)
        self.assertEqual(mf.adduct.string, "[M+Cl]-")
        self.assertEqual(str(cands[0].formula), "C6H14O6")


class TestTier1DimerAnnotation(unittest.TestCase):
    """E2E-F6: monomer-aware dimer (adduct.m >= 2) annotation."""

    @classmethod
    def setUpClass(cls):
        cls.buddy = Msbuddy(make_config())

    def setUp(self):
        self.buddy.clear_data()

    def test_f6_dimer_2m_plus_h_caffeine(self):
        mf = make_feature(
            "f6_2m_h_caf",
            "C8H10N4O2",
            adduct_str="[2M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C8H11N4O2", 1, 100.0),  # [M+H]+ (NL = M)
                ("C6H8N3O", 1, 60.0),
                ("C5H7N3", 1, 35.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C8H10N4O2")
        self.assertEqual(mf.adduct.m, 2)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
        self.assertIsNotNone(top1.ms2_raw_explanation)
        self.assertGreaterEqual(len(top1.ms2_raw_explanation), 2)

    def test_f6_dimer_2m_plus_na_phenylalanine(self):
        mf = make_feature(
            "f6_2m_na_phe",
            "C9H11NO2",
            adduct_str="[2M+Na]+",
            ms1_isotopes=True,
            fragments=[
                ("C9H11NO2Na", 1, 100.0),  # [M+Na]+ (NL = M)
                ("C8H10N", 1, 65.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C9H11NO2")
        self.assertEqual(mf.adduct.m, 2)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f6_dimer_2m_minus_h_neg_mode(self):
        mf = make_feature(
            "f6_2m_minus_h_phe",
            "C9H11NO2",
            adduct_str="[2M-H]-",
            ms1_isotopes=True,
            fragments=[
                ("C9H10NO2", -1, 100.0),  # [M-H]- (NL = M)
                ("C9H7O2", -1, 50.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C9H11NO2")
        self.assertEqual(mf.adduct.m, 2)
        self.assertEqual(mf.adduct.charge, -1)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)

    def test_f6_dimer_2m_plus_nh4_and_2m_plus_k(self):
        nh4_mf = make_feature(
            "f6_2m_nh4_phe",
            "C9H11NO2",
            adduct_str="[2M+NH4]+",
            ms1_isotopes=True,
            fragments=[
                ("C9H15N2O2", 1, 100.0),  # [M+NH4]+
                ("C9H12NO2", 1, 70.0),    # [M+H]+
                ("C8H10N", 1, 45.0),
            ],
        )
        k_mf = make_feature(
            "f6_2m_k_phe",
            "C9H11NO2",
            adduct_str="[2M+K]+",
            ms1_isotopes=True,
            fragments=[
                ("C9H11NO2K", 1, 100.0),  # [M+K]+
                ("C8H10N", 1, 50.0),
            ],
        )
        self.buddy.add_data([nh4_mf, k_mf])
        self.buddy.annotate_formula()
        self.assertEqual(str(nh4_mf.candidate_formula_list[0].formula), "C9H11NO2")
        self.assertEqual(str(k_mf.candidate_formula_list[0].formula), "C9H11NO2")

    def test_f6_dimer_monomer_evidence_beats_nonmonomer_fragments(self):
        mf = make_feature(
            "f6_monomer_evidence",
            "C12H16O4",
            adduct_str="[2M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C12H17O4", 1, 100.0),  # [M+H]+ (NL = C12H16O4)
                ("C10H11O3", 1, 60.0),
                ("C8H9O2", 1, 40.0),
            ],
        )
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C12H16O4")
        self.assertGreaterEqual(top1.normed_estimated_prob, 0.80)

    def test_f6_dimer_high_mass_over_800da_cholic_acid(self):
        mf = make_feature(
            "f6_cholic_acid_dimer",
            "C24H40O5",
            adduct_str="[2M+H]+",
            ms1_isotopes=True,
            fragments=[
                ("C24H41O5", 1, 100.0),  # [M+H]+
                ("C24H39O4", 1, 75.0),   # [M-H2O+H]+
                ("C24H37O3", 1, 45.0),   # [M-2H2O+H]+
            ],
        )
        self.assertGreater(mf.mz, 800.0)
        self.buddy.add_data(mf)
        self.buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), "C24H40O5")
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)


if __name__ == "__main__":
    unittest.main()
