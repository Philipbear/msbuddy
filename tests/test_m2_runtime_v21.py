import hashlib
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np

from msbuddy import Formula, MetaFeature, Msbuddy, MsbuddyConfig, Spectrum, assign_subformula
from msbuddy._calibration import calibrated_probabilities, feature_context
from msbuddy._fast_db import (
    ELEM_MASSES_F64,
    MASS_E,
    MS2_V21_DIM,
    QUERY_META_60_DIM,
    build_query_meta_60,
    general_chemistry_summary_numba,
    generate_candidates_fast_numba,
    get_fast_store,
)
from msbuddy._v2_engine import (
    ADDUCT_HEAD_CLASSES,
    ADDUCT_HEAD_DIM,
    CAL_CTX_DIM,
    CAND_V21_DIM,
    CL_DIM,
    CROSS_ADDUCT_FEAT_DIM,
    FUSION_CTX_DIM,
    PEAK_EMB_DIM,
    PEAK_V21_DIM,
    POOL_V21_DIM,
    PREC_ISO_DIM,
    SPEC_CTX_V21_DIM,
    _sha256_np_dict,
    annotate_batch_v2,
    build_ms2_cal_context,
    calibrated_ms2_log_odds,
    extract_adduct_meta5,
    extract_adduct_meta5_v21,
    featurize_peaks_v2,
    featurize_peaks_v21,
    validate_v2_bundle,
)
from msbuddy.base import Adduct, CandidateFormula, pool_ms2_spectra
from msbuddy.load import init_db, init_ml_models, load_mgf
from msbuddy.ml import _gen_ms2_feature
from msbuddy.utils import read_formula


# ---------------------------------------------------------------------------
# Minimal pure-Python ONNX ModelProto wire encoder (runs in real onnxruntime)
# ---------------------------------------------------------------------------
def _pb_varint(n: int) -> bytes:
    out = bytearray()
    n = int(n)
    if n < 0:
        n &= (1 << 64) - 1
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _pb_key(field_no: int, wire_type: int) -> bytes:
    return _pb_varint((field_no << 3) | wire_type)


def _pb_int(field_no: int, val: int) -> bytes:
    return _pb_key(field_no, 0) + _pb_varint(val)


def _pb_bytes(field_no: int, data: bytes) -> bytes:
    return _pb_key(field_no, 2) + _pb_varint(len(data)) + data


def _pb_str(field_no: int, text: str) -> bytes:
    return _pb_bytes(field_no, text.encode('utf-8'))


def _onnx_tensor(name: str, arr: np.ndarray) -> bytes:
    dtype_map = {
        np.dtype('float32'): 1,
        np.dtype('int64'): 7,
        np.dtype('bool'): 9,
    }
    arr = np.ascontiguousarray(arr)
    parts = [_pb_int(1, int(d)) for d in arr.shape]
    parts.append(_pb_int(2, dtype_map[arr.dtype]))
    parts.append(_pb_str(8, name))
    parts.append(_pb_bytes(9, arr.tobytes()))
    return b''.join(parts)


def _onnx_valinfo(name: str, elem_type: int, dims) -> bytes:
    dim_bytes = []
    for d in dims:
        dim_bytes.append(_pb_bytes(1, _pb_int(1, d) if isinstance(d, int) else _pb_str(2, str(d))))
    shape = b''.join(dim_bytes)
    tensor_type = _pb_int(1, elem_type) + _pb_bytes(2, shape)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _onnx_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_int(3, val) + _pb_int(20, 2)


def _onnx_attr_ints(name: str, vals) -> bytes:
    packed = b''.join(_pb_varint(v) for v in vals)
    return _pb_str(1, name) + _pb_bytes(7, packed) + _pb_int(20, 7)


def _onnx_node(op_type: str, inputs, outputs, attrs=()) -> bytes:
    parts = [_pb_str(1, x) for x in inputs] + [_pb_str(2, y) for y in outputs] + [_pb_str(4, op_type)]
    parts.extend(_pb_bytes(5, a) for a in attrs)
    return b''.join(parts)


def _onnx_model(nodes, initializers, inputs, outputs, name: str = 'test_graph') -> bytes:
    g = (
        b''.join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, name)
        + b''.join(_pb_bytes(5, t) for t in initializers)
        + b''.join(_pb_bytes(11, vi) for vi in inputs)
        + b''.join(_pb_bytes(12, vi) for vi in outputs)
    )
    return _pb_int(1, 8) + _pb_bytes(7, g) + _pb_bytes(8, _pb_int(2, 17))


def _build_synthetic_v21_bundle(adduct_bias: np.ndarray = None) -> dict:
    """Construct a valid format_version=6 (IC-3) bundle with real ONNX + LightGBM artifacts."""
    rng = np.random.default_rng(2026)

    # 1. Stage-0 ONNX
    w_pe = np.zeros((PEAK_V21_DIM, PEAK_EMB_DIM), dtype=np.float32)
    w_pe[0, 0] = 0.25
    w_pe[33, 1] = 0.5  # sqrt(irel)
    w_ep_qm = np.zeros((QUERY_META_60_DIM, 34), dtype=np.float32)
    w_ep_pf = np.zeros((PEAK_V21_DIM, 34), dtype=np.float32)
    w_ep_pf[33, 0] = 0.05
    w_pr_qm = np.zeros((QUERY_META_60_DIM, 3), dtype=np.float32)
    w_z_pf = np.zeros((PEAK_V21_DIM, CL_DIM), dtype=np.float32)
    w_z_pf[0, 0] = 0.1
    w_z_pi = np.zeros((PREC_ISO_DIM, CL_DIM), dtype=np.float32)
    w_z_pi[0, 1] = 0.2
    w_ad_pi = np.zeros((PREC_ISO_DIM, ADDUCT_HEAD_DIM), dtype=np.float32)
    if adduct_bias is None:
        adduct_bias = np.zeros(ADDUCT_HEAD_DIM, dtype=np.float32)
        adduct_bias[0] = 2.0  # favor [M+H]+ by default
    ax1 = np.array([1], dtype=np.int64)
    ax2 = np.array([2], dtype=np.int64)
    s0_nodes = [
        _onnx_node('MatMul', ['peak_feats', 'w_pe'], ['peak_embs']),
        _onnx_node('Cast', ['peak_mask'], ['pm_f'], [_onnx_attr_int('to', 1)]),
        _onnx_node('Unsqueeze', ['pm_f', 'ax2'], ['pm_f3']),
        _onnx_node('Mul', ['peak_feats', 'pm_f3'], ['pf_masked']),
        _onnx_node('ReduceSum', ['pf_masked', 'ax1'], ['pf_sum'], [_onnx_attr_int('keepdims', 0)]),
        _onnx_node('MatMul', ['query_meta', 'w_ep_qm'], ['ep1']),
        _onnx_node('MatMul', ['pf_sum', 'w_ep_pf'], ['ep2']),
        _onnx_node('Add', ['ep1', 'ep2'], ['elem_params']),
        _onnx_node('MatMul', ['query_meta', 'w_pr_qm'], ['props']),
        _onnx_node('MatMul', ['pf_sum', 'w_z_pf'], ['z1']),
        _onnx_node('MatMul', ['prec_iso', 'w_z_pi'], ['z2']),
        _onnx_node('Add', ['z1', 'z2'], ['z_spec_cl']),
        _onnx_node('MatMul', ['prec_iso', 'w_ad_pi'], ['ad_p']),
        _onnx_node('Add', ['ad_p', 'b_ad'], ['adduct_logits']),
    ]
    s0_inits = [
        _onnx_tensor('w_pe', w_pe),
        _onnx_tensor('ax1', ax1),
        _onnx_tensor('ax2', ax2),
        _onnx_tensor('w_ep_qm', w_ep_qm),
        _onnx_tensor('w_ep_pf', w_ep_pf),
        _onnx_tensor('w_pr_qm', w_pr_qm),
        _onnx_tensor('w_z_pf', w_z_pf),
        _onnx_tensor('w_z_pi', w_z_pi),
        _onnx_tensor('w_ad_pi', w_ad_pi),
        _onnx_tensor('b_ad', adduct_bias.astype(np.float32)),
    ]
    s0_inputs = [
        _onnx_valinfo('peak_feats', 1, ['B', 'N', PEAK_V21_DIM]),
        _onnx_valinfo('peak_mzs', 1, ['B', 'N']),
        _onnx_valinfo('peak_mask', 9, ['B', 'N']),
        _onnx_valinfo('prec_iso', 1, ['B', PREC_ISO_DIM]),
        _onnx_valinfo('query_meta', 1, ['B', QUERY_META_60_DIM]),
    ]
    s0_outputs = [
        _onnx_valinfo('elem_params', 1, ['B', 34]),
        _onnx_valinfo('props', 1, ['B', 3]),
        _onnx_valinfo('z_spec_cl', 1, ['B', CL_DIM]),
        _onnx_valinfo('adduct_logits', 1, ['B', ADDUCT_HEAD_DIM]),
        _onnx_valinfo('peak_embs', 1, ['B', 'N', PEAK_EMB_DIM]),
    ]
    s0_bytes = _onnx_model(s0_nodes, s0_inits, s0_inputs, s0_outputs, 'stage0_v21')

    # 2. FormulaEncoderV3 numpy weights
    fenc_np = {
        'in_proj.0.weight': rng.normal(scale=0.05, size=(16, 32)).astype(np.float32),
        'in_proj.0.bias': np.zeros(16, dtype=np.float32),
        'in_proj.1.weight': np.ones(16, dtype=np.float32),
        'in_proj.1.bias': np.zeros(16, dtype=np.float32),
        'res1.0.weight': rng.normal(scale=0.05, size=(16, 16)).astype(np.float32),
        'res1.0.bias': np.zeros(16, dtype=np.float32),
        'res1.1.weight': np.ones(16, dtype=np.float32),
        'res1.1.bias': np.zeros(16, dtype=np.float32),
        'res1.4.weight': rng.normal(scale=0.05, size=(16, 16)).astype(np.float32),
        'res1.4.bias': np.zeros(16, dtype=np.float32),
        'res2.0.weight': rng.normal(scale=0.05, size=(16, 16)).astype(np.float32),
        'res2.0.bias': np.zeros(16, dtype=np.float32),
        'res2.1.weight': np.ones(16, dtype=np.float32),
        'res2.1.bias': np.zeros(16, dtype=np.float32),
        'res2.4.weight': rng.normal(scale=0.05, size=(16, 16)).astype(np.float32),
        'res2.4.bias': np.zeros(16, dtype=np.float32),
        'out_norm.weight': np.ones(16, dtype=np.float32),
        'out_norm.bias': np.zeros(16, dtype=np.float32),
        'out_proj.weight': rng.normal(scale=0.05, size=(CL_DIM, 16)).astype(np.float32),
        'out_proj.bias': np.zeros(CL_DIM, dtype=np.float32),
    }

    # 3. Stage-3 Reranker ONNX (with Candidate x Peak attention inputs)
    w_cf = np.zeros((CAND_V21_DIM, 1), dtype=np.float32)
    w_cf[81, 0] = 6.0  # exp_int_pct
    w_cf[87, 0] = 2.0  # db_fnl_int_pct
    w_cf[45, 0] = 2.0  # sub_db
    w_cf[48, 0] = 2.0  # mass_gauss
    w_he = np.zeros((PEAK_EMB_DIM, 1), dtype=np.float32)
    w_he[0, 0] = 0.05
    w_null = np.zeros((POOL_V21_DIM, 1), dtype=np.float32)
    b_null_t = np.array([[-2.5]], dtype=np.float32)
    # Also touch cand_mask, z_spec, cand_peak_unexp, peak_mask lightly so ONNX keeps all inputs
    w_cm_z = np.zeros((1, 1), dtype=np.float32)
    w_zs = np.zeros((SPEC_CTX_V21_DIM, 1), dtype=np.float32)
    s3_nodes = [
        _onnx_node('MatMul', ['cand_feats', 'w_cf'], ['sc_cf']),
        _onnx_node('MatMul', ['cand_peak_exp', 'peak_embs'], ['h_exp']),
        _onnx_node('MatMul', ['cand_peak_unexp', 'peak_embs'], ['h_unexp']),
        _onnx_node('Add', ['h_exp', 'h_unexp'], ['h_comb']),
        _onnx_node('MatMul', ['h_comb', 'w_he'], ['sc_he']),
        _onnx_node('Add', ['sc_cf', 'sc_he'], ['sc_3d']),
        _onnx_node('Squeeze', ['sc_3d', 'ax2'], ['sc_2d']),
        _onnx_node('Cast', ['cand_mask'], ['cm_f'], [_onnx_attr_int('to', 1)]),
        _onnx_node('Mul', ['sc_2d', 'cm_f'], ['sc_masked']),
        _onnx_node('Cast', ['peak_mask'], ['pmk_f'], [_onnx_attr_int('to', 1)]),
        _onnx_node('ReduceSum', ['pmk_f', 'ax1'], ['pmk_sum'], [_onnx_attr_int('keepdims', 1)]),
        _onnx_node('Mul', ['pmk_sum', 'w_cm_z'], ['pmk_zero']),
        _onnx_node('MatMul', ['pool_feats', 'w_null'], ['nl1']),
        _onnx_node('MatMul', ['z_spec', 'w_zs'], ['nl2']),
        _onnx_node('Add', ['nl1', 'nl2'], ['nl3']),
        _onnx_node('Add', ['nl3', 'b_null_t'], ['nl4']),
        _onnx_node('Add', ['nl4', 'pmk_zero'], ['nl_out']),
        _onnx_node('Concat', ['sc_masked', 'nl_out'], ['logits'], [_onnx_attr_int('axis', 1)]),
    ]
    s3_inits = [
        _onnx_tensor('w_cf', w_cf),
        _onnx_tensor('w_he', w_he),
        _onnx_tensor('w_null', w_null),
        _onnx_tensor('b_null_t', b_null_t),
        _onnx_tensor('w_cm_z', w_cm_z),
        _onnx_tensor('w_zs', w_zs),
        _onnx_tensor('ax1', ax1),
        _onnx_tensor('ax2', ax2),
    ]
    s3_inputs = [
        _onnx_valinfo('cand_feats', 1, ['B', 'K', CAND_V21_DIM]),
        _onnx_valinfo('cand_mask', 9, ['B', 'K']),
        _onnx_valinfo('pool_feats', 1, ['B', POOL_V21_DIM]),
        _onnx_valinfo('z_spec', 1, ['B', SPEC_CTX_V21_DIM]),
        _onnx_valinfo('cand_peak_exp', 1, ['B', 'K', 'N']),
        _onnx_valinfo('cand_peak_unexp', 1, ['B', 'K', 'N']),
        _onnx_valinfo('peak_embs', 1, ['B', 'N', PEAK_EMB_DIM]),
        _onnx_valinfo('peak_mask', 9, ['B', 'N']),
    ]
    s3_outputs = [_onnx_valinfo('logits', 1, ['B', 'K_plus_1'])]
    s3_bytes = _onnx_model(s3_nodes, s3_inits, s3_inputs, s3_outputs, 'stage3_v21')

    # 4. Top-8 Diff ONNX
    w_t8 = np.zeros((CAND_V21_DIM, 1), dtype=np.float32)
    w_t8[81, 0] = 0.5  # reward exp_int_pct
    w_t8_el = np.zeros((12, 1), dtype=np.float32)
    w_t8_zs = np.zeros((SPEC_CTX_V21_DIM, 1), dtype=np.float32)
    t8_nodes = [
        _onnx_node('MatMul', ['top8_cand_feats', 'w_t8'], ['d_cf']),
        _onnx_node('MatMul', ['top8_elem_counts', 'w_t8_el'], ['d_el']),
        _onnx_node('Add', ['d_cf', 'd_el'], ['d_3d']),
        _onnx_node('Squeeze', ['d_3d', 'ax2'], ['d_2d']),
        _onnx_node('MatMul', ['z_spec', 'w_t8_zs'], ['d_zs']),
        _onnx_node('Add', ['d_2d', 'd_zs'], ['d_z']),
        _onnx_node('Mul', ['top8_base_scores', 'w_zero'], ['bs_z']),
        _onnx_node('Add', ['d_z', 'bs_z'], ['d_all']),
        _onnx_node('Cast', ['top8_mask'], ['m_f'], [_onnx_attr_int('to', 1)]),
        _onnx_node('Mul', ['d_all', 'm_f'], ['top8_deltas']),
    ]
    t8_inits = [
        _onnx_tensor('w_t8', w_t8),
        _onnx_tensor('w_t8_el', w_t8_el),
        _onnx_tensor('w_t8_zs', w_t8_zs),
        _onnx_tensor('w_zero', np.array([0.0], dtype=np.float32)),
        _onnx_tensor('ax2', ax2),
    ]
    t8_inputs = [
        _onnx_valinfo('top8_cand_feats', 1, ['B', 8, CAND_V21_DIM]),
        _onnx_valinfo('top8_elem_counts', 1, ['B', 8, 12]),
        _onnx_valinfo('top8_base_scores', 1, ['B', 8]),
        _onnx_valinfo('top8_mask', 9, ['B', 8]),
        _onnx_valinfo('z_spec', 1, ['B', SPEC_CTX_V21_DIM]),
    ]
    t8_outputs = [_onnx_valinfo('top8_deltas', 1, ['B', 8])]
    t8_bytes = _onnx_model(t8_nodes, t8_inits, t8_inputs, t8_outputs, 'stage3_top8_diff')

    # 5. Cross-adduct joint reranker ONNX
    w_ca = np.zeros((CROSS_ADDUCT_FEAT_DIM, 1), dtype=np.float32)
    w_ca[4, 0] = 1.0  # reward ms2_exp
    ca_nodes = [
        _onnx_node('MatMul', ['cross_feats', 'w_ca'], ['c_3d']),
        _onnx_node('Squeeze', ['c_3d', 'ax2'], ['c_2d']),
        _onnx_node('Cast', ['cross_mask'], ['cm_f'], [_onnx_attr_int('to', 1)]),
        _onnx_node('Mul', ['c_2d', 'cm_f'], ['cross_deltas']),
    ]
    ca_inits = [_onnx_tensor('w_ca', w_ca), _onnx_tensor('ax2', ax2)]
    ca_inputs = [
        _onnx_valinfo('cross_feats', 1, ['B', 'M', CROSS_ADDUCT_FEAT_DIM]),
        _onnx_valinfo('cross_mask', 9, ['B', 'M']),
    ]
    ca_outputs = [_onnx_valinfo('cross_deltas', 1, ['B', 'M'])]
    ca_bytes = _onnx_model(ca_nodes, ca_inits, ca_inputs, ca_outputs, 'cross_adduct')

    # 6. Real LightGBM Booster with 237 features (CAND_V21_DIM + POOL_V21_DIM)
    X_train = rng.uniform(0.0, 1.0, size=(512, CAND_V21_DIM + POOL_V21_DIM)).astype(np.float32)
    y_train = (4.0 * X_train[:, 81] + 2.0 * X_train[:, 45] + 1.5 * X_train[:, 48]).astype(np.float32)
    ds = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
    booster = lgb.train(
        {'objective': 'regression', 'num_leaves': 7, 'min_data_in_leaf': 10, 'verbose': -1, 'seed': 42},
        ds,
        num_boost_round=8,
    )
    lgb_txt = booster.model_to_string()

    bundle = {
        'format_version': 6,
        'version': '2.1.0-test',
        'variant': 'public',
        'peak_feat_dim': PEAK_V21_DIM,
        'prec_iso_dim': PREC_ISO_DIM,
        'peak_emb_dim': PEAK_EMB_DIM,
        'adduct_head_classes': ADDUCT_HEAD_CLASSES,
        'adduct_head_dim': ADDUCT_HEAD_DIM,
        'cand_feat_dim': CAND_V21_DIM,
        'pool_feat_dim': POOL_V21_DIM,
        'query_meta_dim': QUERY_META_60_DIM,
        'cl_dim': CL_DIM,
        'spec_ctx_dim': SPEC_CTX_V21_DIM,
        'shortlist': {'k_max': 80, 'n_protect': 24, 'll_w': 0.35, 'cl_w': 0.25},
        'feat_center': np.zeros(CAND_V21_DIM, dtype=np.float32),
        'feat_scale': np.ones(CAND_V21_DIM, dtype=np.float32),
        'logit_scale': 14.0,
        'stage0_encoder_onnx': s0_bytes,
        'stage0_encoder_sha256': hashlib.sha256(s0_bytes).hexdigest(),
        'formula_enc_np': fenc_np,
        'formula_enc_sha256': _sha256_np_dict(fenc_np),
        'stage3_reranker_onnx': s3_bytes,
        'stage3_reranker_sha256': hashlib.sha256(s3_bytes).hexdigest(),
        'stage3_top8_diff_onnx': t8_bytes,
        'stage3_top8_diff_sha256': hashlib.sha256(t8_bytes).hexdigest(),
        'top8_diff_alpha': 0.25,
        'stage3_lgb_txt': lgb_txt,
        'stage3_lgb_sha256': hashlib.sha256(lgb_txt.encode('utf-8')).hexdigest(),
        'stage3_fusion': {
            'mode': 'context_gated',
            'w_nn': 0.5,
            'lgb_scale': 1.0,
            'fusion_ctx_dim': FUSION_CTX_DIM,
            'context_center': np.zeros(FUSION_CTX_DIM, dtype=np.float64),
            'context_scale': np.ones(FUSION_CTX_DIM, dtype=np.float64),
            'context_clip': 6.0,
            'w_nn_coefficients': np.array([0.0] + [0.05] * FUSION_CTX_DIM, dtype=np.float64),
            'w_nn_bounds': (0.2, 0.8),
        },
        'stage4_calibrator': {
            'cal_ctx_dim': CAL_CTX_DIM,
            'context_center': np.zeros(CAL_CTX_DIM, dtype=np.float64),
            'context_scale': np.ones(CAL_CTX_DIM, dtype=np.float64),
            'context_clip': 6.0,
            'null_coefficients': np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64),
            'temperature_coefficients': np.array([0.0] * (CAL_CTX_DIM + 1), dtype=np.float64),
        },
        'cross_adduct_reranker': {
            'cross_adduct_feat_dim': CROSS_ADDUCT_FEAT_DIM,
            'cross_adduct_onnx': ca_bytes,
            'cross_adduct_sha256': hashlib.sha256(ca_bytes).hexdigest(),
            's0_adduct_weight': 0.3,
            'cross_adduct_weight': 0.5,
            'adduct_log_priors': {'[M+H]+': 0.0, '[M+Na]+': -1.0, '[M-H]-': 0.0},
        },
        'calibration': {'temp': 1.0, 'b_null': -2.0},
    }
    return bundle


def _calc_mz(formula_str: str, adduct_str: str) -> float:
    f = Formula.from_string(formula_str)
    ion = Adduct(adduct_str, adduct_str.endswith('+'), report_invalid=True)
    return float((f.mass * ion.m + ion.net_formula.mass - ion.charge * MASS_E) / abs(ion.charge))


class TestM2RuntimeV21(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gd = init_db()
        cls.gd_ml = init_ml_models(dict(cls.gd))
        cls.store = get_fast_store(cls.gd)

    # ------------------------------------------------------------------
    # 1. Unified |z| >= 2 (+2, -2, +3, explicit, default, auto)
    # ------------------------------------------------------------------
    def test_multicharge_z_ge_2_stitching_chem_summary_and_end_to_end(self):
        # C20H24N2O2 [M+2H]2+ with singly charged fragment C19H23N2O+ > precursor m/z
        pmz_pos2 = _calc_mz('C20H24N2O2', '[M+2H]2+')
        f1 = float(Formula.from_string('C9H8N', 1).mass)
        f2 = float(Formula.from_string('C10H10N', 1).mass)
        f3 = float(Formula.from_string('C19H23N2O', 1).mass)  # > pmz_pos2!
        self.assertGreater(f3, pmz_pos2)

        ms2_pos2 = Spectrum([f1, f2, f3], [60.0, 75.0, 100.0])
        ion_pos2 = Adduct('[M+2H]2+', True, report_invalid=True)
        c_arr, _, c_int, _ = generate_candidates_fast_numba(
            pmz_pos2,
            np.array([f1, f2, f3], dtype=np.float64),
            np.array([60.0, 75.0, 100.0], dtype=np.float64),
            True, 5.0, 10.0,
            ion_pos2.net_formula.array.astype(np.int16), int(ion_pos2.m), int(ion_pos2.charge),
            float(ion_pos2.net_formula.mass), np.zeros(12, dtype=np.int16), False,
            np.zeros(12, dtype=np.int16), np.array([150, 300, 10, 15, 80, 10, 0, 30, 0, 50, 10, 15], dtype=np.int16),
            1,
            self.store.basic_mass, self.store.basic_form, self.store.basic_idx,
            self.store.halogen_mass, self.store.halogen_form, self.store.halogen_idx,
        )
        c20_arr = Formula.from_string('C20H24N2O2').array.astype(np.int16)
        match_rows = np.where(np.all(c_arr == c20_arr[None, :], axis=1))[0]
        self.assertGreater(len(match_rows), 0)
        self.assertGreater(float(c_int[match_rows[0]]), 0.0)

        chem2 = general_chemistry_summary_numba(
            np.array([f1, f2, f3], dtype=np.float64),
            np.array([60.0, 75.0, 100.0], dtype=np.float64),
            pmz_pos2, 2, 10.0,
        )
        self.assertGreater(float(chem2[0]), 0.0)
        self.assertGreater(float(chem2[1]), 0.15)  # f3 > pmz_pos2 contributed to weighted mz

        # End-to-end with default (adduct=None), explicit -2, +3, and adduct='auto'
        pmz_neg2 = _calc_mz('C14H14N2O6S2', '[M-2H]2-')
        nf1 = float(Formula.from_string('HO3S', -1).mass)
        nf2 = float(Formula.from_string('C13H11N2O3S', -1).mass)
        nf3 = float(Formula.from_string('C14H11N2O3S', -1).mass)
        ms2_neg2 = Spectrum([nf1, nf2, nf3], [65.0, 50.0, 100.0])

        pmz_pos3 = _calc_mz('C24H30N6O4', '[M+3H]3+')
        tf1 = float(Formula.from_string('C12H15N3O2', 1).mass)
        ms2_pos3 = Spectrum([tf1], [100.0])

        mf_pos2_def = MetaFeature('z2_def', pmz_pos2, 2, ms2=ms2_pos2)
        mf_neg2_exp = MetaFeature('z2_neg', pmz_neg2, -2, adduct='[M-2H]2-', ms2=ms2_neg2)
        mf_pos2_auto = MetaFeature('z2_auto', pmz_pos2, 2, adduct='auto', ms2=ms2_pos2)
        mf_pos3_def = MetaFeature('z3_def', pmz_pos3, 3, ms2=ms2_pos3)

        cfg = MsbuddyConfig(ms_instr='orbitrap', parallel=False)
        buddy = Msbuddy(cfg)
        buddy.add_data([mf_pos2_def, mf_neg2_exp, mf_pos2_auto, mf_pos3_def])
        buddy.annotate_formula()

        for mf, exp_str in (
            (mf_pos2_def, 'C20H24N2O2'),
            (mf_neg2_exp, 'C14H14N2O6S2'),
            (mf_pos2_auto, 'C20H24N2O2'),
        ):
            self.assertTrue(mf.candidate_formula_list, msg=mf.identifier)
            top1 = mf.candidate_formula_list[0]
            self.assertEqual(str(top1.formula), exp_str, msg=mf.identifier)
            self.assertEqual(len(top1.ms2_raw_explanation), 3, msg=mf.identifier)
            self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.99, msg=mf.identifier)

        self.assertEqual(mf_pos2_auto.adduct.string, '[M+2H]2+')
        self.assertTrue(mf_pos3_def.candidate_formula_list)
        self.assertEqual(mf_pos3_def.adduct.string, '[M+3H]3+')

    # ------------------------------------------------------------------
    # 2. parallel=True vs parallel=False parity + legacy_idx slice writeback
    # ------------------------------------------------------------------
    def test_parallel_true_parity_and_legacy_slice_writeback(self):
        def _make_batch():
            pmz_pos = _calc_mz('C8H10N4O2', '[M+H]+')
            pmz_neg = _calc_mz('C11H12Cl2N2O5', '[M-H]-')
            pmz_ms1 = _calc_mz('C9H11NO2', '[M+H]+')
            pmz_auto = _calc_mz('C12H22O11', '[M+NH4]+')
            pmz_z2 = _calc_mz('C20H24N2O2', '[M+2H]2+')
            return [
                MetaFeature('p_pos', pmz_pos, 1, adduct='[M+H]+',
                            ms1=Spectrum([pmz_pos, pmz_pos + 1.003355], [100.0, 9.0]),
                            ms2=Spectrum([float(Formula.from_string('C6H8N3O', 1).mass),
                                          float(Formula.from_string('C5H7N3', 1).mass)], [100.0, 60.0])),
                MetaFeature('p_neg', pmz_neg, -1, adduct='[M-H]-',
                            ms1=Spectrum([pmz_neg, pmz_neg + 1.99705], [100.0, 64.0]),
                            ms2=Spectrum([float(Formula.from_string('C11H10Cl2NO5', -1).mass)], [100.0])),
                MetaFeature('p_ms1', pmz_ms1, 1, adduct='[M+H]+',
                            ms1=Spectrum([pmz_ms1, pmz_ms1 + 1.003355], [100.0, 10.0])),
                MetaFeature('p_auto', pmz_auto, 1, adduct='auto',
                            ms1=Spectrum([pmz_auto, pmz_auto + 1.003355], [100.0, 13.0]),
                            ms2=Spectrum([float(Formula.from_string('C12H23O11', 1).mass),
                                          float(Formula.from_string('C6H11O5', 1).mass)], [100.0, 75.0])),
                MetaFeature('p_z2', pmz_z2, 2,
                            ms1=Spectrum([pmz_z2, pmz_z2 + 0.501677], [100.0, 22.0]),
                            ms2=Spectrum([float(Formula.from_string('C9H8N', 1).mass),
                                          float(Formula.from_string('C19H23N2O', 1).mass)], [60.0, 100.0])),
            ]

        b_ser = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        b_ser.add_data(_make_batch())
        b_ser.annotate_formula()
        s_ser = b_ser.get_summary()

        b_par = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=True, n_cpu=2))
        b_par.add_data(_make_batch())
        b_par.annotate_formula()
        s_par = b_par.get_summary()

        self.assertEqual(len(s_ser), len(s_par))
        for rs, rp in zip(s_ser, s_par):
            self.assertEqual(rs['identifier'], rp['identifier'])
            self.assertEqual(rs['adduct'], rp['adduct'])
            for k in range(1, 6):
                self.assertEqual(rs[f'formula_rank_{k}'], rp[f'formula_rank_{k}'])
            self.assertAlmostEqual(rs['posterior_error_probability'], rp['posterior_error_probability'], places=8)
            self.assertAlmostEqual(rs['batch_q_value'], rp['batch_q_value'], places=8)

        # Also verify legacy_idx parallel=True writeback directly (use_spectral=False -> legacy_idx)
        b_leg = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=True, n_cpu=2, use_spectral=False))
        b_leg.add_data(_make_batch()[:2])
        b_leg.annotate_formula()
        for mf in b_leg.data:
            self.assertIsNotNone(mf.candidate_formula_list)
            self.assertGreater(len(mf.candidate_formula_list), 0)

    # ------------------------------------------------------------------
    # 3. Multi-spectrum MetaFeature(..., ms2=[...]) & MGF pooling + legacy reads
    # ------------------------------------------------------------------
    def test_multi_spectrum_and_mgf_pooling_preserves_raw_intensities_and_legacy_reads(self):
        pmz = _calc_mz('C8H10N4O2', '[M+H]+')
        f1 = float(Formula.from_string('C6H8N3O', 1).mass)
        f2 = float(Formula.from_string('C5H8N3', 1).mass)
        f3 = float(Formula.from_string('C4H6N3', 1).mass)

        s1 = Spectrum([77.7777], [10.0])  # weak noise scan
        s2 = Spectrum([f1, f2], [100.0, 70.0])
        s3 = Spectrum([f2, f3], [30.0, 80.0])

        pooled = pool_ms2_spectra([s1, s2, s3])
        self.assertIsNotNone(pooled)
        # f2 (100+?) merged: 70 + 30 = 100 without per-scan max-normalization!
        idx_noise = int(np.argmin(np.abs(pooled.mz_array - 77.7777)))
        self.assertAlmostEqual(float(pooled.int_array[idx_noise]), 10.0, places=3)
        idx_f2 = int(np.argmin(np.abs(pooled.mz_array - f2)))
        self.assertAlmostEqual(float(pooled.int_array[idx_f2]), 100.0, places=3)

        mf_api = MetaFeature('api_pool', pmz, 1, adduct='[M+H]+', ms2=[s1, s2, s3])
        self.assertEqual(len(mf_api.ms2_spectra), 3)
        self.assertEqual(len(mf_api.ms2_raw), 4)

        mgf_text = f"""\
BEGIN IONS
TITLE=mgf_pool
PEPMASS={pmz:.6f}
CHARGE=1+
MSLEVEL=2
COLLISION_ENERGY=10 eV
77.7777 10.0
END IONS
BEGIN IONS
TITLE=mgf_pool
PEPMASS={pmz:.6f}
CHARGE=1+
MSLEVEL=2
COLLISION_ENERGY=20 eV
{f1:.6f} 100.0
{f2:.6f} 70.0
END IONS
BEGIN IONS
TITLE=mgf_pool
PEPMASS={pmz:.6f}
CHARGE=1+
MSLEVEL=2
COLLISION_ENERGY=40 eV
{f3:.6f} 80.0
END IONS
"""
        with tempfile.TemporaryDirectory() as td:
            mgf_path = Path(td) / 'pool.mgf'
            mgf_path.write_text(mgf_text, encoding='utf-8')
            loaded = load_mgf(str(mgf_path))
        self.assertEqual(len(loaded), 1)
        mf_mgf = loaded[0]
        # ms2_raw preserves scan 1 (load_mgf compatibility) while ms2_spectra collects all 3 scans
        self.assertEqual(len(mf_mgf.ms2_raw), 1)
        self.assertEqual(len(mf_mgf.ms2_spectra), 3)
        self.assertIsNone(mf_mgf.collision_energy)

        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy.add_data([mf_api, mf_mgf])
        buddy.annotate_formula()
        for mf in (mf_api, mf_mgf):
            top1 = mf.candidate_formula_list[0]
            self.assertEqual(str(top1.formula), 'C8H10N4O2')
            self.assertGreaterEqual(len(top1.ms2_raw_explanation), 3)
            self.assertGreater(top1.exp_ms2_sum_int, 0.90)
            self.assertLess(top1.exp_ms2_sum_int, 0.99)
            # Legacy feature/calibration reads use _ms2_pooled without IndexError
            ms2_f_leg = _gen_ms2_feature(mf, top1, top1.charged_formula.dbe, 1.0, True, 10.0, self.gd_ml)
            self.assertEqual(ms2_f_leg.shape, (24,))
            ctx_leg = feature_context(mf, np.array([0.8] * len(mf.candidate_formula_list)))
            self.assertEqual(ctx_leg.shape, (9,))

    # ------------------------------------------------------------------
    # 4. DBE = -0.5 propagation into ms2_raw_explanation & exp_ms2_sum_int
    # ------------------------------------------------------------------
    def test_dbe_minus_half_propagation_and_assign_subformula_cutoff(self):
        pmz = _calc_mz('C4H9NO4S', '[M+H]+')
        m1 = float(Formula.from_string('C2H8NO3S', 1).mass)  # DBE = -0.5
        m2 = float(Formula.from_string('C2H6NO2S', 1).mass)
        m3 = float(Formula.from_string('C4H8NO3S', 1).mass)
        mf = MetaFeature(
            'amm', pmz, 1, adduct='[M+H]+',
            ms1=Spectrum([pmz, pmz + 1.003355], [100.0, 5.5]),
            ms2=Spectrum([m1, m2, m3], [100.0, 70.0, 50.0]),
        )
        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy.add_data([mf])
        buddy.annotate_formula()
        top1 = mf.candidate_formula_list[0]
        self.assertEqual(str(top1.formula), 'C4H9NO4S')
        self.assertEqual(len(top1.ms2_raw_explanation), 3)
        frags = [str(x) for x in top1.ms2_raw_explanation.explanation_list]
        self.assertIn('C2H8NO3S', frags)
        self.assertGreaterEqual(top1.exp_ms2_sum_int, 0.95)
        self.assertEqual(assign_subformula([m1], 'C4H9NO4S', '[M+H]+', dbe_cutoff=0.0)[0].formulas, [])

    # ------------------------------------------------------------------
    # 5. extract_adduct_meta5_v21 & zero_mdef=True vs fv=5 parity
    # ------------------------------------------------------------------
    def test_extract_adduct_meta5_v21_and_zero_mdef(self):
        mzs = np.array([120.05], dtype=np.float64)
        ints = np.array([100.0], dtype=np.float64)
        for adduct_str in ('[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[2M+Na]+', '[M+2H]2+'):
            ion = Adduct(adduct_str, True, report_invalid=True)
            qm_v5 = build_query_meta_60(
                mzs, ints, 300.1234, ion.net_formula.array.astype(np.float32),
                int(ion.charge), int(ion.m), float(ion.net_formula.mass), zero_mdef=False,
            )
            qm_v6 = build_query_meta_60(
                mzs, ints, 300.1234, ion.net_formula.array.astype(np.float32),
                int(ion.charge), int(ion.m), float(ion.net_formula.mass), zero_mdef=True,
            )
            self.assertNotEqual(float(qm_v5[16]), 0.0)
            self.assertEqual(float(qm_v6[16]), 0.0)

            am5 = extract_adduct_meta5_v21(qm_v6)
            expected = np.array([
                float(ion.charge),
                float(ion.m) / 2.0,
                1.0 if ion.net_formula.array[8] > 0 else 0.0,
                1.0 if ion.net_formula.array[6] > 0 else 0.0,
                1.0 if ion.net_formula.array[7] > 0 else 0.0,
            ], dtype=np.float32)
            np.testing.assert_allclose(am5, expected, atol=1e-6, err_msg=adduct_str)

        # Legacy fv=5 parity check
        qm_leg = np.zeros(QUERY_META_60_DIM, dtype=np.float32)
        qm_leg[15] = 1.0
        qm_leg[16] = 0.5
        np.testing.assert_allclose(extract_adduct_meta5(qm_leg)[:2], [1.0, 0.5], atol=1e-6)

    # ------------------------------------------------------------------
    # 6. featurize_peaks_v21: pre-Top-64 twin preservation, prec_iso, |z|>=2
    # ------------------------------------------------------------------
    def test_featurize_peaks_v21_pre_top64_twins_prec_iso_and_z_ge_2(self):
        # Build 70 fragments: rank-1 base peak at 120.0 + 68 decoys (ints 50..18) + rank-70 37Cl twin at 121.99705 (int 1.0)
        # Plus precursor M0=300.0 and M+2=301.99705
        mzs = [120.0] + [130.0 + i * 1.5 for i in range(68)] + [121.99705, 300.0, 301.99705]
        ints = [100.0] + [50.0 - 0.4 * i for i in range(68)] + [0.5, 80.0, 26.0]
        pf, pm, pi, pmask, mzs_k, ints_k, n_v, prec_iso, peak_iso_obs, win_open = featurize_peaks_v21(
            np.array(mzs), np.array(ints), 300.0, ms2_tol_ppm=20.0, abs_charge=1, ppm=True, ms2_tol=10.0,
        )
        self.assertEqual(pf.shape, (64, PEAK_V21_DIM))
        self.assertEqual(prec_iso.shape, (PREC_ISO_DIM,))
        self.assertEqual(mzs_k.dtype, np.float64)
        self.assertEqual(ints_k.dtype, np.float64)
        self.assertEqual(n_v, 64)
        # Rank-70 twin at 121.99705 was dropped from Top-64, yet channel 38 (37Cl) on peak 120.0 is > 0!
        self.assertFalse(np.any(np.abs(mzs_k - 121.99705) < 0.01))
        self.assertGreater(float(pf[0, 38]), 0.0)
        self.assertGreater(float(prec_iso[0]), 0.5)  # has_prec_m0
        self.assertGreater(float(prec_iso[3]), 0.1)  # 37Cl on precursor
        self.assertGreater(win_open, 0.0)
        self.assertGreater(float(peak_iso_obs[0, 3]), 0.5)

        # |z| >= 2 peak window: keeps fragments > precursor_mz up to prec*2 - 0.5 while dropping [prec-0.5, prec+4.5]
        mzs_z2 = np.array([100.0, 150.0, 151.003355, 250.0, 300.0], dtype=np.float64)
        ints_z2 = np.array([50.0, 80.0, 20.0, 90.0, 10.0], dtype=np.float64)
        _, _, _, _, mzs_z2_k, _, nv_z2, prec_iso_z2, _, _ = featurize_peaks_v21(
            mzs_z2, ints_z2, 150.0, abs_charge=2,
        )
        self.assertEqual(nv_z2, 2)
        np.testing.assert_allclose(mzs_z2_k, [100.0, 250.0], atol=1e-6)
        self.assertGreater(float(prec_iso_z2[0]), 0.5)

    # ------------------------------------------------------------------
    # 7. Synthetic format_version == 6 (IC-3) end-to-end runtime & validation
    # ------------------------------------------------------------------
    def test_synthetic_fv6_bundle_validation_and_runtime_e2e(self):
        bundle = _build_synthetic_v21_bundle()
        validate_v2_bundle(bundle)

        # Reject variant != 'public'
        with self.assertRaisesRegex(ValueError, 'public'):
            validate_v2_bundle(dict(bundle, variant='nist'))
        # Reject wrong LightGBM feature count (and malformed lgb string)
        rng_bad = np.random.default_rng(1)
        bad_ds = lgb.Dataset(rng_bad.normal(size=(16, 10)).astype(np.float32), label=np.zeros(16, dtype=np.float32))
        bad_lgb = lgb.train({'objective': 'regression', 'num_leaves': 3, 'min_data_in_leaf': 2, 'verbose': -1},
                            bad_ds, num_boost_round=1).model_to_string()
        with self.assertRaisesRegex(ValueError, '237'):
            validate_v2_bundle(dict(bundle, stage3_lgb_txt=bad_lgb,
                                      stage3_lgb_sha256=hashlib.sha256(bad_lgb.encode('utf-8')).hexdigest()))
        with self.assertRaises(ValueError):
            validate_v2_bundle(dict(bundle, stage3_lgb_txt='not-a-lgb-model',
                                      stage3_lgb_sha256=hashlib.sha256(b'not-a-lgb-model').hexdigest()))

        gd_v6 = dict(self.gd)
        gd_v6['model_v2'] = bundle
        gd_v6['model_v2_loaded'] = True
        gd_v6['model_v2_cache'] = {}
        gd_v6['model_feature_version'] = 6

        cfg = MsbuddyConfig(ms_instr='orbitrap', parallel=False)

        # Multi-spectrum pooling + DBE=-0.5 + |z|=2 + adduct='auto' in fv=6
        pmz_amm = _calc_mz('C4H9NO4S', '[M+H]+')
        s_a = Spectrum([float(Formula.from_string('C2H8NO3S', 1).mass)], [100.0])
        s_b = Spectrum([float(Formula.from_string('C2H6NO2S', 1).mass),
                        float(Formula.from_string('C4H8NO3S', 1).mass)], [70.0, 50.0])
        mf_amm = MetaFeature('v6_amm', pmz_amm, 1, adduct='[M+H]+', ms2=[s_a, s_b])

        pmz_z2 = _calc_mz('C20H24N2O2', '[M+2H]2+')
        mf_z2 = MetaFeature(
            'v6_z2', pmz_z2, 2,
            ms2=Spectrum([float(Formula.from_string('C9H8N', 1).mass),
                          float(Formula.from_string('C19H23N2O', 1).mass)], [60.0, 100.0]),
        )

        pmz_auto = _calc_mz('C8H10N4O2', '[M+H]+')
        mf_auto = MetaFeature(
            'v6_auto', pmz_auto, 1, adduct='auto',
            ms2=Spectrum([float(Formula.from_string('C6H8N3O', 1).mass),
                          float(Formula.from_string('C5H7N3', 1).mass)], [100.0, 60.0]),
        )

        annotate_batch_v2([mf_amm, mf_z2, mf_auto], cfg, gd_v6)

        self.assertEqual(str(mf_amm.candidate_formula_list[0].formula), 'C4H9NO4S')
        self.assertEqual(len(mf_amm.candidate_formula_list[0].ms2_raw_explanation), 3)
        self.assertGreater(mf_amm.candidate_formula_list[0].exp_ms2_sum_int, 0.9)

        self.assertEqual(str(mf_z2.candidate_formula_list[0].formula), 'C20H24N2O2')
        self.assertEqual(len(mf_z2.candidate_formula_list[0].ms2_raw_explanation), 2)
        self.assertEqual(mf_z2.candidate_formula_list[0].ms2_raw_explanation.explanation_list[0].charge, 1)

        self.assertTrue(mf_auto.candidate_formula_list)
        self.assertEqual(mf_auto.adduct.string, '[M+H]+')
        self.assertEqual(str(mf_auto.candidate_formula_list[0].formula), 'C8H10N4O2')

        # Single-spectrum equivalence check (M=1 vs M=2 identical scans)
        mf_single = MetaFeature('s1', pmz_amm, 1, adduct='[M+H]+', ms2=s_b)
        mf_dup = MetaFeature('s2', pmz_amm, 1, adduct='[M+H]+', ms2=[s_b, s_b])
        annotate_batch_v2([mf_single, mf_dup], cfg, gd_v6)
        self.assertAlmostEqual(
            mf_single.candidate_formula_list[0].normed_estimated_prob,
            mf_dup.candidate_formula_list[0].normed_estimated_prob,
            places=5,
        )

    # ------------------------------------------------------------------
    # 8. ml_v2.1.0 default & ml_v2.0.0 (fv == 5) backward compatibility
    # ------------------------------------------------------------------
    def test_ml_v200_backward_compatibility_and_fv6_calibration_helpers(self):
        self.assertEqual(self.gd_ml.get('model_feature_version'), 6)
        self.assertEqual(self.gd_ml['model_v2'].get('variant'), 'public')
        pmz = _calc_mz('C8H10N4O2', '[M+H]+')
        mf = MetaFeature(
            'v6_caf', pmz, 1, adduct='[M+H]+',
            ms1=Spectrum([pmz, pmz + 1.003355], [100.0, 9.0]),
            ms2=Spectrum([float(Formula.from_string('C6H8N3O', 1).mass),
                          float(Formula.from_string('C5H7N3', 1).mass)], [100.0, 60.0]),
        )
        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy.add_data([mf])
        buddy.annotate_formula()
        self.assertEqual(str(mf.candidate_formula_list[0].formula), 'C8H10N4O2')
        self.assertGreater(mf.candidate_formula_list[0].normed_estimated_prob, 0.8)

        ml_v200 = Path(__file__).resolve().parent.parent / 'msbuddy' / 'data' / 'ml_v2.0.0.joblib'
        if ml_v200.is_file():
            gd_v5 = init_ml_models(dict(self.gd), data_files={'ml_model': 'ml_v2.0.0.joblib'})
            self.assertEqual(gd_v5.get('model_feature_version'), 5)
            mf_v5 = MetaFeature(
                'v5_caf', pmz, 1, adduct='[M+H]+',
                ms1=Spectrum([pmz, pmz + 1.003355], [100.0, 9.0]),
                ms2=Spectrum([float(Formula.from_string('C6H8N3O', 1).mass),
                              float(Formula.from_string('C5H7N3', 1).mass)], [100.0, 60.0]),
            )
            buddy_v5 = Msbuddy(MsbuddyConfig(
                ms_instr='orbitrap',
                parallel=False,
                data_files={'ml_model': 'ml_v2.0.0.joblib'},
            ))
            buddy_v5.add_data([mf_v5])
            buddy_v5.annotate_formula()
            self.assertEqual(str(mf_v5.candidate_formula_list[0].formula), 'C8H10N4O2')
            self.assertGreater(mf_v5.candidate_formula_list[0].normed_estimated_prob, 0.8)

        # Stage-4 9-d context-conditional calibrator sensitivity to index 8 (top_exp_ms2_int)
        cal = {
            'context_center': np.zeros(CAL_CTX_DIM, dtype=np.float64),
            'context_scale': np.ones(CAL_CTX_DIM, dtype=np.float64),
            'context_clip': 6.0,
            'null_coefficients': np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0], dtype=np.float64),
            'temperature_coefficients': np.zeros(CAL_CTX_DIM + 1, dtype=np.float64),
        }
        sc = np.array([2.0, 1.0], dtype=np.float64)
        ctx_no_exp = build_ms2_cal_context(sc, np.array([1.0, 2.0]), 5.0, 20, 300.0, 1, False, 0, None, 0.0)
        ctx_full_exp = build_ms2_cal_context(sc, np.array([1.0, 2.0]), 5.0, 20, 300.0, 1, False, 0, None, 1.0)
        lo_no = calibrated_ms2_log_odds(sc, ctx_no_exp, cal)
        lo_full = calibrated_ms2_log_odds(sc, ctx_full_exp, cal)
        self.assertGreater(float(lo_full[0]), float(lo_no[0]) + 2.5)

    def test_default_v10_v210_offline_load_and_sha256(self):
        from msbuddy.load import DATA_FILES, current_db_version, current_model_version

        self.assertEqual(current_db_version, 'v1.0')
        self.assertEqual(current_model_version, 'v2.1.0')
        self.assertEqual(DATA_FILES['common_db']['filename'], 'common_db_v1.0.msbdb')
        self.assertEqual(DATA_FILES['formula_db']['filename'], 'formula_db_v1.0.msbdb')
        self.assertEqual(DATA_FILES['ml_model']['filename'], 'ml_v2.1.0.joblib')
        self.assertEqual(
            DATA_FILES['common_db']['url'],
            'https://github.com/Philipbear/msbuddy/releases/download/'
            'msbuddy_database_v1.0/common_db_v1.0.msbdb',
        )
        self.assertEqual(
            DATA_FILES['formula_db']['url'],
            'https://github.com/Philipbear/msbuddy/releases/download/'
            'msbuddy_database_v1.0/formula_db_v1.0.msbdb',
        )
        self.assertEqual(
            DATA_FILES['ml_model']['url'],
            'https://github.com/Philipbear/msbuddy/releases/download/'
            'msbuddy_data_v2.1.0/ml_v2.1.0.joblib',
        )
        self.assertEqual(
            DATA_FILES['common_db']['sha256'],
            '49e8738b9638af4a51ddc5a09bff40d955a1a57d5734d98656aff17d3b43946f',
        )
        self.assertEqual(
            DATA_FILES['formula_db']['sha256'],
            '6c4e1ad341716e024c989d3084144cbe6e6a76d98899412955c719b22cf2fa5e',
        )
        self.assertEqual(
            DATA_FILES['ml_model']['sha256'],
            '338e96459d460b397bc41ab8dbb83b8186e1cb692b76a52de03cf255f084792e',
        )
        with patch('msbuddy.load.download') as mock_dl:
            gd = init_ml_models(init_db())
        mock_dl.assert_not_called()
        self.assertEqual(gd['model_feature_version'], 6)
        self.assertEqual(gd['model_bundle_version'], '2.1.0')
        self.assertEqual(gd['model_v2']['variant'], 'public')

    def test_nonfinite_ms2_intensity_and_mz_no_warnings_or_crash(self):
        from msbuddy._v2_engine import element_ll_numpy

        pmz = _calc_mz('C8H10N4O2', '[M+H]+')
        f1 = float(Formula.from_string('C6H8N3O', 1).mass)
        f2 = float(Formula.from_string('C5H7N3', 1).mass)
        features = [
            MetaFeature('inf_int', pmz, 1, adduct='[M+H]+',
                        ms2=Spectrum([f1, f2], [100.0, float('inf')])),
            MetaFeature('nan_int', pmz, 1, adduct='[M+H]+',
                        ms2=Spectrum([f1, f2], [100.0, float('nan')])),
            MetaFeature('nan_mz', pmz, 1, adduct='[M+H]+',
                        ms2=Spectrum([float('nan'), f2], [100.0, 100.0])),
            MetaFeature('all_nonfinite', pmz, 1, adduct='[M+H]+',
                        ms2=Spectrum([40.0, 70.0], [float('inf'), float('nan')])),
            MetaFeature('multi_nonfinite', pmz, 1, adduct='[M+H]+',
                        ms2=[
                            Spectrum([40.0, 70.0], [float('inf'), float('nan')]),
                            Spectrum([f1, f2], [100.0, 60.0]),
                        ]),
        ]
        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))
        buddy.add_data(features)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            buddy.annotate_formula()
            buddy.estimate_batch_fdr()
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [], [str(w.message) for w in runtime_warns])

        for mf in features:
            self.assertGreater(len(mf.candidate_formula_list), 0, mf.identifier)
            for cf in mf.candidate_formula_list:
                self.assertTrue(math.isfinite(cf.normed_estimated_prob))
                self.assertGreaterEqual(cf.normed_estimated_prob, 0.0)
                self.assertLessEqual(cf.normed_estimated_prob, 1.0)
                if cf.ms2_raw_explanation is not None and mf.ms2_raw is not None:
                    for idx in cf.ms2_raw_explanation.idx_array:
                        self.assertTrue(math.isfinite(float(mf.ms2_raw.mz_array[int(idx)])))
                        self.assertTrue(math.isfinite(float(mf.ms2_raw.int_array[int(idx)])))

        # Direct unit checks on element_ll_numpy & general_chemistry_summary_numba
        ep_bad = np.full(34, float('nan'), dtype=np.float32)
        ep_bad[4] = float('inf')
        ep_bad[5] = float('-inf')
        counts = np.array([[8, 10, 0, 0, 0, 0, 0, 4, 0, 2, 0, 0]], dtype=np.int16)
        with warnings.catch_warnings(record=True) as caught_ll:
            warnings.simplefilter('always')
            ll, res = element_ll_numpy(ep_bad, counts)
        self.assertEqual([w for w in caught_ll if issubclass(w.category, RuntimeWarning)], [])
        self.assertTrue(np.all(np.isfinite(ll)))
        self.assertTrue(np.all(np.isfinite(res)))

        summ = general_chemistry_summary_numba(
            np.array([float('nan'), 110.0, 138.066], dtype=np.float64),
            np.array([100.0, float('inf'), 50.0], dtype=np.float64),
            pmz, 1, 20.0,
        )
        self.assertTrue(np.all(np.isfinite(summ)))
        summ_bad_prec = general_chemistry_summary_numba(
            np.array([110.0], dtype=np.float64),
            np.array([50.0], dtype=np.float64),
            float('nan'), 1, 20.0,
        )
        self.assertTrue(np.all(summ_bad_prec == 0.0))

    def test_senior_subform_filter_pos_mode_and_targeted_f64_parity(self):
        from msbuddy._subformula import closest_subformulas_f64
        from msbuddy.cand import _senior_subform_filter
        from msbuddy.utils import read_formula

        c3h11n2 = Formula(read_formula('C3H11N2'), 1).array.astype(np.int16)
        c7h20n3 = Formula(read_formula('C7H20N3'), 1).array.astype(np.int16)
        ch6 = Formula(read_formula('CH6'), 1).array.astype(np.int16)  # DBE = -1.0, invalid even in pos
        arr = np.vstack([c3h11n2, c7h20n3, ch6])

        # 1-arg compatibility (defaults to pos_mode=False)
        np.testing.assert_array_equal(_senior_subform_filter(arr), [False, False, False])
        np.testing.assert_array_equal(_senior_subform_filter(arr, False), [False, False, False])
        np.testing.assert_array_equal(_senior_subform_filter(arr, True), [True, True, False])

        # assign_subformula for [M+2H]2+ with dbe_cutoff=-0.5
        m_c3 = float(Formula.from_string('C3H11N2', 1).mass)
        m_c7 = float(Formula.from_string('C7H20N3', 1).mass)
        res = assign_subformula([m_c3, m_c7], 'C10H26N4', '[M+2H]2+', ms2_tol=10.0, ppm=True, dbe_cutoff=-0.5)
        self.assertIn('C3H11N2', [f.formula for f in res[0].subform_list])
        self.assertIn('C7H20N3', [f.formula for f in res[1].subform_list])

        # Targeted float64 matcher parity (used when Cartesian count > 50,000)
        precursor = Formula(read_formula('C10H28N4')).array.astype(np.int16)
        targets = np.array([m_c3, m_c7], dtype=np.float64)
        tols = targets * 10e-6
        found_pos, forms_pos, _ = closest_subformulas_f64(precursor, targets, tols, targets, 1)
        self.assertTrue(np.all(found_pos))
        np.testing.assert_array_equal(forms_pos[0], c3h11n2)
        np.testing.assert_array_equal(forms_pos[1], c7h20n3)

        found_neg, _, _ = closest_subformulas_f64(precursor, targets, tols, targets, -1)
        self.assertFalse(np.any(found_neg))


if __name__ == '__main__':
    unittest.main()
