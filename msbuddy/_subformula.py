"""Bounded, mass-targeted matching with the legacy numerical conventions."""

import numpy as np
from numba import njit


_MASS_E = 0.00054858
_MASSES = np.array([12.000000, 1.007825, 78.918336, 34.968853,
                    18.998403, 126.904473, 38.963707, 14.003074,
                    22.989769, 15.994915, 30.973762, 31.972071], dtype=np.float32)
_MASSES_F64 = np.array([12.000000, 1.007825, 78.918336, 34.968853,
                        18.998403, 126.904473, 38.963707, 14.003074,
                        22.989769, 15.994915, 30.973762, 31.972071], dtype=np.float64)
_ORDER_NO_H = np.array([5, 2, 6, 3, 11, 10, 8, 4, 9, 7, 0], dtype=np.int64)


@njit(cache=True, nogil=True)
def _valid(fragment, precursor, min_dbe: float = 0.0, val_bonus: int = 0, allow_low_op: bool = False):
    atoms = 0
    loss_atoms = 0
    valences = 0
    for i in range(12):
        atoms += fragment[i]
        loss_atoms += precursor[i] - fragment[i]
    if (atoms == fragment[0] or atoms == fragment[7] or atoms == fragment[10]
            or loss_atoms == precursor[0] - fragment[0]
            or loss_atoms == precursor[7] - fragment[7]
            or loss_atoms == precursor[10] - fragment[10]):
        return False
    if not allow_low_op:
        if fragment[10] > 0 and fragment[9] < 2 * fragment[10]:
            return False
        if precursor[10] > fragment[10] and precursor[9] - fragment[9] < 2 * (precursor[10] - fragment[10]):
            return False
    dbe = fragment[0] + 1 - (fragment[1] + fragment[4] + fragment[3] + fragment[2] + fragment[5] + fragment[8] + fragment[6]) / 2 + (fragment[7] + fragment[10]) / 2
    if dbe < min_dbe:
        return False
    valences = (6 * fragment[11] + 5 * fragment[10] + 4 * fragment[0]
                + 3 * fragment[7] + 2 * fragment[9] + fragment[1]
                + fragment[4] + fragment[3] + fragment[2] + fragment[5]
                + fragment[8] + fragment[6])
    return valences + val_bonus >= 2 * (atoms - 1)


@njit(cache=True, nogil=True)
def _earlier(fragment, previous):
    # The exhaustive enumerator increments carbon fastest. Preserve its tie
    # ordering without calculating a possibly overflowing mixed-radix index.
    for j in range(11, -1, -1):
        if fragment[j] != previous[j]:
            return fragment[j] < previous[j]
    return False


@njit(cache=True, nogil=True)
def closest_subformulas(precursor, targets, tolerances, raw_targets, charge):
    """Return the closest valid subformula per target, without a Cartesian array.

    Conservative double-precision bounds locate possible compositions. The
    final inclusion, mass, distance and tie checks reproduce the float32
    arithmetic and chemical filters used by the exhaustive implementation.
    """
    count = len(targets)
    found = np.zeros(count, dtype=np.bool_)
    formulas = np.zeros((count, 12), dtype=np.int16)
    masses = np.zeros(count, dtype=np.float32)
    order = np.empty(11, dtype=np.int64)
    depth_count = 0
    for i in np.argsort(-_MASSES):
        if i != 1 and precursor[i] > 0:
            order[depth_count] = i
            depth_count += 1
    remaining = np.zeros(depth_count + 1, dtype=np.float64)
    for d in range(depth_count - 1, -1, -1):
        i = order[d]
        remaining[d] = remaining[d + 1] + float(_MASSES[i]) * int(precursor[i])
    hydrogen_max = int(precursor[1])
    hydrogen_mass = float(_MASSES[1])
    electron = np.float32(charge * 0.0005486)
    # The standard floating-point accumulation bound is gamma_n * sum(abs(x)).
    # A larger bound also covers per-element products and the final subtraction.
    maximum_mass = remaining[0] + hydrogen_max * hydrogen_mass
    rounding_guard = max(0.00001, maximum_mass * 32 * np.finfo(np.float32).eps)
    for peak in range(count):
        target = np.float32(targets[peak])
        tolerance = np.float32(tolerances[peak])
        lower = float(target) + float(electron) - float(tolerance) - rounding_guard
        upper = float(target) + float(electron) + float(tolerance) + rounding_guard
        partial = np.zeros(depth_count + 1, dtype=np.float64)
        values = np.zeros(depth_count, dtype=np.int64)
        limits = np.zeros(depth_count, dtype=np.int64)
        fresh = np.ones(depth_count + 1, dtype=np.bool_)
        fragment = np.zeros(12, dtype=np.int16)
        best_error = np.inf
        depth = 0
        while depth >= 0:
            if depth == depth_count:
                h_min = max(0, int(np.ceil((lower - partial[depth]) / hydrogen_mass)))
                h_max = min(hydrogen_max, int(np.floor((upper - partial[depth]) / hydrogen_mass)))
                for h in range(h_min, h_max + 1):
                    fragment[1] = h
                    mass = np.float32(0)
                    for j in range(12):
                        mass += fragment[j] * _MASSES[j]
                    mass = np.float32(mass - electron)
                    if abs(np.float32(target - mass)) > tolerance or not _valid(fragment, precursor, 0.0):
                        continue
                    error = abs(np.float32(np.float32(raw_targets[peak]) - mass))
                    if error < best_error or (error == best_error and _earlier(fragment, formulas[peak])):
                        best_error = error
                        found[peak] = True
                        formulas[peak] = fragment
                        masses[peak] = mass
                depth -= 1
                if depth >= 0:
                    values[depth] += 1
                continue
            element = order[depth]
            weight = float(_MASSES[element])
            if fresh[depth]:
                rest = remaining[depth + 1] + hydrogen_max * hydrogen_mass
                values[depth] = max(0, int(np.ceil((lower - partial[depth] - rest) / weight)))
                limits[depth] = min(int(precursor[element]), int(np.floor((upper - partial[depth]) / weight)))
                fresh[depth] = False
            if values[depth] > limits[depth]:
                fragment[element] = 0
                fresh[depth] = True
                depth -= 1
                if depth >= 0:
                    values[depth] += 1
                continue
            fragment[element] = values[depth]
            partial[depth + 1] = partial[depth] + values[depth] * weight
            depth += 1
            fresh[depth] = True
    return found, formulas, masses


@njit(cache=True, nogil=True)
def closest_subformulas_f64(precursor, targets, tolerances, raw_targets, charge,
                            min_dbe: float = -0.5, allow_low_op: bool = False):
    """Return the closest valid subformula per target using float64 masses and min_dbe."""
    count = len(targets)
    found = np.zeros(count, dtype=np.bool_)
    formulas = np.zeros((count, 12), dtype=np.int16)
    masses = np.zeros(count, dtype=np.float64)
    order = np.empty(11, dtype=np.int64)
    depth_count = 0
    for i in np.argsort(-_MASSES_F64):
        if i != 1 and precursor[i] > 0:
            order[depth_count] = i
            depth_count += 1
    remaining = np.zeros(depth_count + 1, dtype=np.float64)
    for d in range(depth_count - 1, -1, -1):
        i = order[d]
        remaining[d] = remaining[d + 1] + float(_MASSES_F64[i]) * int(precursor[i])
    hydrogen_max = int(precursor[1])
    hydrogen_mass = float(_MASSES_F64[1])
    electron = float(charge) * _MASS_E
    maximum_mass = remaining[0] + hydrogen_max * hydrogen_mass
    rounding_guard = max(1e-9, maximum_mass * 32.0 * np.finfo(np.float64).eps)
    for peak in range(count):
        target = float(targets[peak])
        tolerance = float(tolerances[peak])
        raw_target = float(raw_targets[peak])
        lower = target + electron - tolerance - rounding_guard
        upper = target + electron + tolerance + rounding_guard
        partial = np.zeros(depth_count + 1, dtype=np.float64)
        values = np.zeros(depth_count, dtype=np.int64)
        limits = np.zeros(depth_count, dtype=np.int64)
        fresh = np.ones(depth_count + 1, dtype=np.bool_)
        fragment = np.zeros(12, dtype=np.int16)
        best_error = np.inf
        depth = 0
        while depth >= 0:
            if depth == depth_count:
                h_min = max(0, int(np.ceil((lower - partial[depth]) / hydrogen_mass)))
                h_max = min(hydrogen_max, int(np.floor((upper - partial[depth]) / hydrogen_mass)))
                for h in range(h_min, h_max + 1):
                    fragment[1] = h
                    mass = 0.0
                    for j in range(12):
                        mass += float(fragment[j]) * _MASSES_F64[j]
                    mass = mass - electron
                    if (abs(target - mass) > tolerance
                            or not _valid(fragment, precursor, min_dbe, 1 if charge > 0 else 0, allow_low_op)):
                        continue
                    error = abs(raw_target - mass)
                    if error < best_error or (error == best_error and _earlier(fragment, formulas[peak])):
                        best_error = error
                        found[peak] = True
                        formulas[peak] = fragment
                        masses[peak] = mass
                depth -= 1
                if depth >= 0:
                    values[depth] += 1
                continue
            element = order[depth]
            weight = float(_MASSES_F64[element])
            if fresh[depth]:
                rest = remaining[depth + 1] + hydrogen_max * hydrogen_mass
                values[depth] = max(0, int(np.ceil((lower - partial[depth] - rest) / weight)))
                limits[depth] = min(int(precursor[element]), int(np.floor((upper - partial[depth]) / weight)))
                fresh[depth] = False
            if values[depth] > limits[depth]:
                fragment[element] = 0
                fresh[depth] = True
                depth -= 1
                if depth >= 0:
                    values[depth] += 1
                continue
            fragment[element] = values[depth]
            partial[depth + 1] = partial[depth] + values[depth] * weight
            depth += 1
            fresh[depth] = True
    return found, formulas, masses


@njit(cache=True, nogil=True)
def _valid_v21(
    fragment,
    precursor,
    charge_sign: int,
    abs_frag_q: int,
    min_dbe: float = -0.5,
    allow_low_op: bool = False,
) -> bool:
    atoms = 0
    loss_atoms = 0
    for i in range(12):
        atoms += fragment[i]
        loss_atoms += precursor[i] - fragment[i]
    if (atoms == fragment[0] or atoms == fragment[7] or atoms == fragment[10]
            or loss_atoms == precursor[0] - fragment[0]
            or loss_atoms == precursor[7] - fragment[7]
            or loss_atoms == precursor[10] - fragment[10]):
        return False
    if not allow_low_op:
        if fragment[10] > 0 and fragment[9] < 2 * fragment[10]:
            return False
        if precursor[10] > fragment[10] and precursor[9] - fragment[9] < 2 * (precursor[10] - fragment[10]):
            return False
    dbe = (
        float(fragment[0]) + 1.0
        - 0.5 * float(fragment[1] + fragment[4] + fragment[3] + fragment[2] + fragment[5] + fragment[8] + fragment[6])
        + 0.5 * float(fragment[7] + fragment[10])
    )
    eff_min_dbe = min_dbe * float(abs_frag_q) if (charge_sign > 0 and abs_frag_q > 1) else min_dbe
    if dbe < eff_min_dbe:
        return False
    valences = (
        6 * fragment[11] + 5 * fragment[10] + 4 * fragment[0]
        + 3 * fragment[7] + 2 * fragment[9] + fragment[1]
        + fragment[4] + fragment[3] + fragment[2] + fragment[5]
        + fragment[8] + fragment[6]
    )
    val_bonus = abs_frag_q if charge_sign > 0 else 0
    return valences + val_bonus >= 2 * (atoms - 1)


@njit(cache=True, nogil=True)
def top_m_subformulas_f64(
    precursor,
    targets,
    tolerances,
    raw_targets,
    charge,
    max_m=5,
    min_dbe=-0.5,
    allow_low_op=False,
):
    """Return top-m valid subformulas per target in float64 precision across {1, abs(charge)}."""
    count = len(targets)
    m_cap = max(1, int(max_m))
    counts = np.zeros(count, dtype=np.int16)
    formulas = np.zeros((count, m_cap, 12), dtype=np.int16)
    masses = np.zeros((count, m_cap), dtype=np.float64)
    errors = np.zeros((count, m_cap), dtype=np.float64)
    dbes = np.zeros((count, m_cap), dtype=np.float64)
    frag_charges = np.zeros((count, m_cap), dtype=np.int8)

    if count == 0:
        return counts, formulas, masses, errors, dbes, frag_charges

    charge_sign = 1 if charge >= 0 else -1
    abs_q = abs(int(charge))
    if abs_q < 1:
        abs_q = 1
    n_q = 2 if abs_q > 1 else 1

    order = np.empty(11, dtype=np.int64)
    depth_count = 0
    for idx in range(11):
        i = _ORDER_NO_H[idx]
        if precursor[i] > 0:
            order[depth_count] = i
            depth_count += 1

    remaining = np.zeros(depth_count + 1, dtype=np.float64)
    for d in range(depth_count - 1, -1, -1):
        i = order[d]
        remaining[d] = remaining[d + 1] + float(_MASSES_F64[i]) * int(precursor[i])

    hydrogen_max = max(0, int(precursor[1]))
    hydrogen_mass = float(_MASSES_F64[1])
    maximum_mass = remaining[0] + hydrogen_max * hydrogen_mass
    rounding_guard = max(1e-9, maximum_mass * 32.0 * np.finfo(np.float64).eps)

    partial = np.zeros(depth_count + 1, dtype=np.float64)
    values = np.zeros(depth_count, dtype=np.int64)
    limits = np.zeros(depth_count, dtype=np.int64)
    fresh = np.ones(depth_count + 1, dtype=np.bool_)
    fragment = np.zeros(12, dtype=np.int16)

    for peak in range(count):
        target = float(targets[peak])
        tolerance = float(tolerances[peak])
        raw_target = float(raw_targets[peak])

        for qi in range(n_q):
            q_abs = 1 if qi == 0 else abs_q
            q_signed = charge_sign * q_abs
            electron = float(q_signed) * _MASS_E
            lower = (target - tolerance) * float(q_abs) + electron - rounding_guard
            upper = (target + tolerance) * float(q_abs) + electron + rounding_guard
            if lower > maximum_mass or upper < 0.0:
                continue

            partial[0] = 0.0
            fresh[0] = True
            for j in range(12):
                fragment[j] = 0
            depth = 0
            while depth >= 0:
                if depth == depth_count:
                    h_min = max(0, int(np.ceil((lower - partial[depth]) / hydrogen_mass)))
                    h_max = min(hydrogen_max, int(np.floor((upper - partial[depth]) / hydrogen_mass)))
                    for h in range(h_min, h_max + 1):
                        fragment[1] = h
                        mass = 0.0
                        for j in range(12):
                            mass += float(fragment[j]) * _MASSES_F64[j]
                        mz = (mass - electron) / float(q_abs)
                        if abs(target - mz) > tolerance:
                            continue
                        if not _valid_v21(fragment, precursor, charge_sign, q_abs, min_dbe, allow_low_op):
                            continue
                        error = abs(raw_target - mz)
                        dbe = (
                            float(fragment[0]) + 1.0
                            - 0.5 * float(
                                fragment[1] + fragment[4] + fragment[3] + fragment[2]
                                + fragment[5] + fragment[8] + fragment[6]
                            )
                            + 0.5 * float(fragment[7] + fragment[10])
                        )
                        c = int(counts[peak])
                        pos = c
                        for r in range(c):
                            e_r = errors[peak, r]
                            if error < e_r:
                                pos = r
                                break
                            if error == e_r:
                                q_r = abs(int(frag_charges[peak, r]))
                                if q_abs < q_r or (q_abs == q_r and _earlier(fragment, formulas[peak, r])):
                                    pos = r
                                    break
                        if pos < m_cap:
                            end_idx = c if c < m_cap else m_cap - 1
                            for r in range(end_idx, pos, -1):
                                for j in range(12):
                                    formulas[peak, r, j] = formulas[peak, r - 1, j]
                                masses[peak, r] = masses[peak, r - 1]
                                errors[peak, r] = errors[peak, r - 1]
                                dbes[peak, r] = dbes[peak, r - 1]
                                frag_charges[peak, r] = frag_charges[peak, r - 1]
                            for j in range(12):
                                formulas[peak, pos, j] = fragment[j]
                            masses[peak, pos] = mz
                            errors[peak, pos] = error
                            dbes[peak, pos] = dbe
                            frag_charges[peak, pos] = np.int8(q_signed)
                            if c < m_cap:
                                counts[peak] = np.int16(c + 1)
                    depth -= 1
                    if depth >= 0:
                        values[depth] += 1
                    continue
                element = order[depth]
                weight = float(_MASSES_F64[element])
                if fresh[depth]:
                    rest = remaining[depth + 1] + hydrogen_max * hydrogen_mass
                    values[depth] = max(0, int(np.ceil((lower - partial[depth] - rest) / weight)))
                    limits[depth] = min(int(precursor[element]), int(np.floor((upper - partial[depth]) / weight)))
                    fresh[depth] = False
                if values[depth] > limits[depth]:
                    fragment[element] = 0
                    fresh[depth] = True
                    depth -= 1
                    if depth >= 0:
                        values[depth] += 1
                    continue
                fragment[element] = values[depth]
                partial[depth + 1] = partial[depth] + values[depth] * weight
                depth += 1
                fresh[depth] = True

    return counts, formulas, masses, errors, dbes, frag_charges
