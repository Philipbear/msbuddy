"""Tests for v1.0 database schema, weighted common_db backward compatibility, and DB integrity."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from msbuddy._database import load_common_database, load_database, write_database
from msbuddy._fast_db import ELEM_MASSES_F64, _dbe_12, pack_common_key
from msbuddy.base import Formula
from msbuddy.load import init_db

DATA_DIR = Path(__file__).resolve().parents[1] / 'msbuddy' / 'data'
FORMULA_DB_V1 = DATA_DIR / 'formula_db_v1.0.msbdb'
COMMON_DB_V1 = DATA_DIR / 'common_db_v1.0.msbdb'
FORMULA_DB_V04 = DATA_DIR / 'formula_db_v0.4.0.msbdb'
COMMON_DB_V04 = DATA_DIR / 'common_db_v0.4.0.msbdb'

PACK_LIMITS = np.array([127, 255, 31, 31, 63, 31, 15, 63, 15, 63, 15, 15], dtype=np.int64)


def _row_set(arr: np.ndarray) -> set:
    return {tuple(int(x) for x in row) for row in arr}


class WeightedCommonDatabaseTests(unittest.TestCase):
    def test_weighted_common_db_roundtrip_and_backward_compatibility(self):
        cl = np.array([[0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                       [1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)
        cf = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1],
                       [1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)
        cl_w = np.array([0.95, 0.42], dtype=np.float32)
        cf_w = np.array([0.61, 0.78], dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            v1_path = Path(directory) / 'common_v1.msbdb'
            write_database(
                v1_path,
                {
                    'common_loss': cl,
                    'common_fragment': cf,
                    'common_loss_weights': cl_w,
                    'common_fragment_weights': cf_w,
                },
                role='common',
                block_rows=1,
            )

            # Default load_database() preserves 2-element list backward compatibility
            legacy_view = load_database(v1_path)
            self.assertIsInstance(legacy_view, list)
            self.assertEqual(len(legacy_view), 2)
            np.testing.assert_array_equal(legacy_view[0], cl)
            np.testing.assert_array_equal(legacy_view[1], cf)

            # include_weights=True and load_common_database() return 4-tuple
            cl2, cf2, cl_w2, cf_w2 = load_database(v1_path, include_weights=True)
            cl3, cf3, cl_w3, cf_w3 = load_common_database(v1_path)
            for res in ((cl2, cf2, cl_w2, cf_w2), (cl3, cf3, cl_w3, cf_w3)):
                np.testing.assert_array_equal(res[0], cl)
                np.testing.assert_array_equal(res[1], cf)
                self.assertEqual(res[2].dtype, np.float32)
                self.assertEqual(res[3].dtype, np.float32)
                self.assertEqual(res[2].tobytes(), cl_w.tobytes())
                self.assertEqual(res[3].tobytes(), cf_w.tobytes())
                self.assertFalse(res[2].flags.writeable)
                self.assertFalse(res[3].flags.writeable)

            # Legacy 2-array common_db synthesizes uniform float32 ones
            v0_path = Path(directory) / 'common_v0.msbdb'
            write_database(v0_path, {'common_loss': cl, 'common_fragment': cf}, role='common', block_rows=1)
            cl_v0, cf_v0, cl_w_v0, cf_w_v0 = load_common_database(v0_path)
            np.testing.assert_array_equal(cl_v0, cl)
            np.testing.assert_array_equal(cf_v0, cf)
            np.testing.assert_array_equal(cl_w_v0, np.ones(2, dtype=np.float32))
            np.testing.assert_array_equal(cf_w_v0, np.ones(2, dtype=np.float32))
            self.assertEqual(cl_w_v0.dtype, np.float32)
            self.assertFalse(cl_w_v0.flags.writeable)

    def test_malformed_common_db_arrays_and_weights_are_rejected(self):
        cl = np.array([[0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]], dtype=np.int32)
        cf = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1]], dtype=np.int32)
        good_w = np.array([0.5], dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            # Missing paired weight array
            partial = Path(directory) / 'partial.msbdb'
            write_database(
                partial,
                {'common_loss': cl, 'common_fragment': cf, 'common_loss_weights': good_w},
                role='common',
            )
            with self.assertRaisesRegex(ValueError, 'Invalid common database arrays'):
                load_database(partial)

            # Extra array
            extra = Path(directory) / 'extra.msbdb'
            write_database(
                extra,
                {
                    'common_loss': cl,
                    'common_fragment': cf,
                    'common_loss_weights': good_w,
                    'common_fragment_weights': good_w,
                    'unexpected': good_w,
                },
                role='common',
            )
            with self.assertRaisesRegex(ValueError, 'Invalid common database arrays'):
                load_database(extra)

            # Length mismatch, NaN, Inf, float32 overflow, negative, integer dtype, 2D weights
            bad_cases = [
                np.array([0.5, 0.6], dtype=np.float32),
                np.array([np.nan], dtype=np.float32),
                np.array([np.inf], dtype=np.float32),
                np.array([1e100], dtype=np.float64),
                np.array([-0.1], dtype=np.float32),
                np.array([1], dtype=np.int32),
                np.array([[0.5]], dtype=np.float32),
            ]
            for idx, bad_w in enumerate(bad_cases):
                bad_path = Path(directory) / f'bad_{idx}.msbdb'
                write_database(
                    bad_path,
                    {
                        'common_loss': cl,
                        'common_fragment': cf,
                        'common_loss_weights': bad_w,
                        'common_fragment_weights': good_w,
                    },
                    role='common',
                )
                with self.subTest(idx=idx), self.assertRaisesRegex(ValueError, 'Invalid common database weight arrays'):
                    load_common_database(bad_path)

            # Negative formula count
            neg_cl = cl.copy()
            neg_cl[0, 0] = -1
            neg_path = Path(directory) / 'neg_formula.msbdb'
            write_database(neg_path, {'common_loss': neg_cl, 'common_fragment': cf}, role='common')
            with self.assertRaisesRegex(ValueError, 'Invalid common formula arrays'):
                load_database(neg_path)

    def test_init_db_loads_weights_for_weighted_and_legacy_common_db(self):
        n_rows = 300
        cl = np.zeros((n_rows, 12), dtype=np.int32)
        cl[:, 0] = np.arange(1, n_rows + 1, dtype=np.int32)
        cl[:, 1] = np.arange(2, 2 * n_rows + 2, 2, dtype=np.int32)
        cf = cl.copy()
        cl_w = np.linspace(0.1, 1.0, n_rows, dtype=np.float32)
        cf_w = np.linspace(0.2, 0.9, n_rows, dtype=np.float32)

        f_mass = np.array([18.010565], dtype=np.float64)
        f_form = np.array([[0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]], dtype=np.int32)
        f_idx = np.searchsorted(f_mass, np.arange(15000) / 10.0).astype(np.int64)

        with tempfile.TemporaryDirectory() as directory:
            fdb_path = Path(directory) / 'fdb.msbdb'
            cdb_w_path = Path(directory) / 'cdb_w.msbdb'
            cdb_legacy_path = Path(directory) / 'cdb_legacy.msbdb'

            write_database(
                fdb_path,
                {
                    'basic_mass': f_mass,
                    'basic_formula': f_form,
                    'basic_index': f_idx,
                    'halogen_mass': np.empty(0, dtype=np.float64),
                    'halogen_formula': np.empty((0, 12), dtype=np.int32),
                    'halogen_index': np.zeros(15000, dtype=np.int64),
                },
                role='formula',
            )
            write_database(
                cdb_w_path,
                {
                    'common_loss': cl,
                    'common_fragment': cf,
                    'common_loss_weights': cl_w,
                    'common_fragment_weights': cf_w,
                },
                role='common',
                block_rows=50,
            )
            write_database(
                cdb_legacy_path,
                {'common_loss': cl, 'common_fragment': cf},
                role='common',
                block_rows=50,
            )

            gd_w = init_db(data_files={'formula_db': fdb_path, 'common_db': cdb_w_path})
            self.assertEqual(gd_w['common_loss_weights'].dtype, np.float32)
            self.assertEqual(gd_w['common_frag_weights'].dtype, np.float32)
            np.testing.assert_allclose(gd_w['common_loss_weights'], cl_w)
            np.testing.assert_allclose(gd_w['common_frag_weights'], cf_w)

            gd_l = init_db(data_files={'formula_db': fdb_path, 'common_db': cdb_legacy_path})
            np.testing.assert_array_equal(gd_l['common_loss_weights'], np.ones(n_rows, dtype=np.float32))
            np.testing.assert_array_equal(gd_l['common_frag_weights'], np.ones(n_rows, dtype=np.float32))


@unittest.skipUnless(FORMULA_DB_V1.is_file() and COMMON_DB_V1.is_file(), 'Local v1.0 DB files not present')
class DatabaseV1IntegrityTests(unittest.TestCase):
    def test_formula_db_v1_clean_and_complete(self):
        (bm, bf, bi), (hm, hf, hi) = load_database(FORMULA_DB_V1)
        self.assertEqual(len(bi), 15000)
        self.assertEqual(len(hi), 15000)
        self.assertEqual(bf.dtype, np.int32)
        self.assertEqual(hf.dtype, np.int32)
        self.assertEqual(bm.dtype, np.float64)
        self.assertEqual(hm.dtype, np.float64)
        self.assertFalse(np.any(bm[1:] < bm[:-1]))
        self.assertFalse(np.any(hm[1:] < hm[:-1]))
        self.assertFalse(np.any(bi[1:] < bi[:-1]))
        self.assertFalse(np.any(hi[1:] < hi[:-1]))

        bf_arr = np.asarray(bf[:])
        hf_arr = np.asarray(hf[:])

        # Verify halogen separation
        self.assertTrue(np.all((bf_arr[:, 2] + bf_arr[:, 3] + bf_arr[:, 4] + bf_arr[:, 5]) == 0))
        self.assertTrue(np.all((hf_arr[:, 2] + hf_arr[:, 3] + hf_arr[:, 4] + hf_arr[:, 5]) > 0))

        o_lt_2p_total = 0
        for name, mass, arr in (('basic', bm, bf_arr), ('halogen', hm, hf_arr)):
            with self.subTest(group=name):
                arr64 = arr.astype(np.int64)
                atoms = arr64.sum(axis=1)
                self.assertTrue(np.all(atoms > 0))
                self.assertTrue(np.all(arr64[:, 6] == 0))
                self.assertTrue(np.all(arr64[:, 8] == 0))
                dbe2 = 2 * arr64[:, 0] + 2 - (arr64[:, 1] + arr64[:, 2] + arr64[:, 3] + arr64[:, 4] + arr64[:, 5]) + (arr64[:, 7] + arr64[:, 10])
                senior = (
                    6 * arr64[:, 11] + 5 * arr64[:, 10] + 4 * arr64[:, 0] + 3 * arr64[:, 7] + 2 * arr64[:, 9]
                    + arr64[:, 1] + arr64[:, 2] + arr64[:, 3] + arr64[:, 4] + arr64[:, 5]
                )
                self.assertTrue(np.all(dbe2 >= 0))
                self.assertTrue(np.all((dbe2 % 2) == 0))
                self.assertTrue(np.all(senior >= 2 * (atoms - 1)))

                # Exact rounded mass parity
                expected_mass = np.round(arr.astype(np.float64) @ ELEM_MASSES_F64, 6)
                np.testing.assert_array_equal(mass, expected_mass)
                o_lt_2p_total += int(((arr64[:, 10] > 0) & (arr64[:, 9] < 2 * arr64[:, 10])).sum())

        # O < 2*P valid rows are retained
        self.assertGreater(o_lt_2p_total, 90000)

        # Verify key PFAS and previously missing glycans exist
        basic_set = _row_set(bf_arr)
        halo_set = _row_set(hf_arr)
        for glycan in ('C23H35NO21', 'C26H39NO24', 'C29H47NO25', 'C31H50N2O25', 'C37H60N2O29'):
            tup = tuple(int(x) for x in Formula.from_string(glycan).array)
            self.assertIn(tup, basic_set, f'Missing glycan {glycan}')
        for pfas in ('C8HF15O2', 'C8HF17O3S', 'C6HF11O3', 'C8H2F17NO2S', 'C8H5F13O3S'):
            tup = tuple(int(x) for x in Formula.from_string(pfas).array)
            self.assertIn(tup, halo_set, f'Missing PFAS {pfas}')

    def test_common_db_v1_weighted_and_clean(self):
        cl, cf, cl_w, cf_w = load_common_database(COMMON_DB_V1)
        self.assertEqual(cl.dtype, np.int32)
        self.assertEqual(cf.dtype, np.int32)
        self.assertEqual(cl_w.dtype, np.float32)
        self.assertEqual(cf_w.dtype, np.float32)
        self.assertEqual(len(cl), len(cl_w))
        self.assertEqual(len(cf), len(cf_w))
        self.assertGreater(len(cl), 1000)
        self.assertGreater(len(cf), 1000)

        # Finite, strictly positive weights in (0, 1]
        self.assertTrue(np.all(np.isfinite(cl_w)) and np.all(cl_w > 0) and np.all(cl_w <= 1.0))
        self.assertTrue(np.all(np.isfinite(cf_w)) and np.all(cf_w > 0) and np.all(cf_w <= 1.0))

        # No duplicates and pack_common_key bounds respected
        for name, arr in (('common_loss', cl), ('common_fragment', cf)):
            with self.subTest(table=name):
                self.assertEqual(len(np.unique(arr, axis=0)), len(arr))
                self.assertTrue(np.all(arr >= 0))
                self.assertTrue(np.all(arr <= PACK_LIMITS))
                self.assertTrue(np.all(arr[:, 6] == 0))
                self.assertTrue(np.all(arr[:, 8] == 0))
                self.assertTrue(np.all(arr.sum(axis=1) > 0))
                # Verify pack_common_key produces unique keys
                keys = {int(pack_common_key(row.astype(np.int16))) for row in arr}
                self.assertEqual(len(keys), len(arr))

        # Check key PFAS and glycan motifs
        cl_set = _row_set(cl)
        cf_set = _row_set(cf)
        for motif in ('CF2', 'C2F4', 'C2HF3O2', 'CF3', 'C2F5', 'C3F7', 'HF', 'SO3',
                      'C6H10O5', 'C8H13NO5', 'C11H17NO8', 'C6H10O4', 'H2O'):
            tup = tuple(int(x) for x in Formula.from_string(motif).array)
            self.assertTrue(tup in cl_set or tup in cf_set, f'Missing motif {motif}')
        for nl_motif in ('H4O2', 'H2F2', 'H3F3'):
            tup = tuple(int(x) for x in Formula.from_string(nl_motif).array)
            self.assertIn(tup, cl_set, f'Missing multi-molecule NL {nl_motif}')
        # Unphysical dbe<0 baseline halides purged and common_fragment has 0 dbe<0 rows
        for row in cf:
            self.assertGreaterEqual(_dbe_12(row.astype(np.int16)), 0.0)
        for row in cl:
            dbe = _dbe_12(row.astype(np.int16))
            if dbe < 0.0:
                self.assertEqual(dbe % 1.0, 0.0)
        for bad_nl in ('H2F', 'H2Cl', 'H2I'):
            tup = tuple(int(x) for x in Formula.from_string(bad_nl).array)
            self.assertNotIn(tup, cl_set)

        # init_db loads v1.0 cleanly
        gd = init_db(data_files={'formula_db': FORMULA_DB_V1, 'common_db': COMMON_DB_V1})
        self.assertEqual(len(gd['common_loss_weights']), len(cl))
        self.assertEqual(len(gd['common_frag_weights']), len(cf))
        self.assertEqual(gd['common_loss_weights'].dtype, np.float32)
        self.assertEqual(gd['common_frag_weights'].dtype, np.float32)


if __name__ == '__main__':
    unittest.main()
