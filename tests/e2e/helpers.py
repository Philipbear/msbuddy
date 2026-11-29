"""Shared synthetic chemistry, spectrum, CLI, and TSV helpers for msbuddy E2E tests.

This module uses only IUPAC monoisotopic atomic constants, Python standard
library utilities, NumPy, and the public ``msbuddy`` API. It never imports
private engine internals or references any holdout datasets.
"""

import csv
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from msbuddy import MetaFeature, MsbuddyConfig, Spectrum
from msbuddy.utils import read_formula

ATOMIC_MASSES: Dict[str, float] = {
    "C": 12.0,
    "H": 1.007825032,
    "N": 14.003074005,
    "O": 15.994914620,
    "F": 18.998403163,
    "P": 30.973761998,
    "S": 31.972071174,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "Na": 22.989769282,
    "K": 38.963706486,
    "I": 126.9044719,
}

ELECTRON_MASS: float = 0.000548579909
NEUTRON_MASS_13C: float = 1.003354835

# (delta_mass_da, natural_abundance) tuples relative to the monoisotopic M0 peak.
ISOTOPE_SPECS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "C": ((0.0, 0.9893), (1.003354835, 0.0107)),
    "H": ((0.0, 0.999885), (1.006276746, 0.000115)),
    "N": ((0.0, 0.99636), (0.997034893, 0.00364)),
    "O": ((0.0, 0.99757), (1.004217, 0.00038), (2.004245, 0.00205)),
    "S": ((0.0, 0.9499), (0.999387, 0.0075), (1.995796, 0.0425)),
    "Cl": ((0.0, 0.7576), (36.9659026 - 34.968852682, 0.2424)),
    "Br": ((0.0, 0.5069), (80.9162897 - 78.9183376, 0.4931)),
    "K": ((0.0, 0.932581), (1.000287, 0.000117), (1.998119, 0.067302)),
}

_ADDUCT_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("IsoProp", "C3H8O"),
    ("DMSO", "C2H6OS"),
    ("ACN", "C2H3N"),
    ("TFA", "CF3COOH"),
    ("HFA", "HCOOH"),
    ("Hac", "CH3COOH"),
    ("HAc", "CH3COOH"),
    ("HAC", "CH3COOH"),
    ("MeOH", "CH4O"),
    ("FA", "HCOOH"),
    ("Ac", "CH3COO"),
    ("ac", "CH3COO"),
    ("AC", "CH3COO"),
)
_ADDUCT_PATTERN = re.compile(r"^\[(\d*)M(.*)\]([0-9]*)([+-])$")
_ADDUCT_TERM_PATTERN = re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")
_UNSET = object()


def parse_composition(formula: Union[str, Mapping]) -> Dict[str, int]:
    """Parse a formula string or element mapping into validated integer counts."""
    if isinstance(formula, str):
        parsed = read_formula(formula)
        return {el: int(cnt) for el, cnt in parsed.items() if int(cnt) > 0}
    if isinstance(formula, Mapping):
        comp: Dict[str, int] = {}
        for el, cnt in formula.items():
            if el not in ATOMIC_MASSES:
                raise ValueError(f"Unsupported element {el!r} in composition.")
            if isinstance(cnt, (bool, np.bool_)) or not isinstance(cnt, (int, np.integer)):
                raise ValueError(f"Count for {el!r} must be an integer, got {cnt!r}.")
            int_cnt = int(cnt)
            if int_cnt < 0:
                raise ValueError(f"Negative atom count for {el!r}: {int_cnt}.")
            if int_cnt > 0:
                comp[el] = int_cnt
        return comp
    raise TypeError(f"Expected formula string or mapping, got {type(formula).__name__}.")


parse_formula_dict = parse_composition


def calc_exact_mass(composition: Union[str, Mapping[str, int]], charge: int = 0) -> float:
    """Compute exact IUPAC monoisotopic neutral mass or charged ion m/z."""
    if isinstance(charge, (bool, np.bool_)) or not isinstance(charge, (int, np.integer)):
        raise ValueError(f"Charge must be an integer, got {charge!r}.")
    comp = parse_composition(composition)
    neutral_mass = sum(ATOMIC_MASSES[el] * cnt for el, cnt in comp.items())
    q = int(charge)
    if q == 0:
        return float(neutral_mass)
    return float((neutral_mass - q * ELECTRON_MASS) / abs(q))


def _expand_adduct_aliases(adduct_str: str) -> str:
    expanded = adduct_str.replace(" ", "")
    for alias, replacement in _ADDUCT_ALIASES:
        expanded = expanded.replace(alias, replacement)
    return expanded


def _parse_adduct_spec(
    neutral_composition: Union[str, Mapping[str, int]], adduct_str: str
) -> Tuple[Dict[str, int], int, int]:
    if not isinstance(adduct_str, str):
        raise TypeError(f"Adduct must be a string, got {type(adduct_str).__name__}.")
    expanded = _expand_adduct_aliases(adduct_str)
    match = _ADDUCT_PATTERN.fullmatch(expanded)
    if match is None:
        raise ValueError(f"Invalid adduct format: {adduct_str!r}.")

    m_str, terms_str, z_str, sign_str = match.groups()
    m = int(m_str) if m_str else 1
    if m < 1:
        raise ValueError(f"Adduct multimer m must be >= 1, got {m} in {adduct_str!r}.")
    z_mag = int(z_str) if z_str else 1
    if z_mag < 1:
        raise ValueError(f"Adduct charge magnitude must be >= 1, got {z_mag} in {adduct_str!r}.")
    charge = z_mag if sign_str == "+" else -z_mag

    add_comp: Dict[str, int] = {}
    loss_comp: Dict[str, int] = {}
    pos = 0
    while pos < len(terms_str):
        term_match = _ADDUCT_TERM_PATTERN.match(terms_str, pos)
        if term_match is None:
            raise ValueError(f"Invalid adduct term at position {pos} in {adduct_str!r}.")
        term_sign, mult_str, term_formula = term_match.groups()
        mult = int(mult_str) if mult_str else 1
        if mult <= 0:
            raise ValueError(f"Adduct term multiplier must be positive in {adduct_str!r}.")
        parsed_term = parse_composition(term_formula)
        target = add_comp if term_sign == "+" else loss_comp
        for el, cnt in parsed_term.items():
            target[el] = target.get(el, 0) + cnt * mult
        pos = term_match.end()

    neutral_comp = parse_composition(neutral_composition)
    ion_comp: Dict[str, int] = {}
    all_elements = set(neutral_comp) | set(add_comp) | set(loss_comp)
    for el in all_elements:
        cnt = m * neutral_comp.get(el, 0) + add_comp.get(el, 0) - loss_comp.get(el, 0)
        if cnt < 0:
            raise ValueError(
                f"Adduct {adduct_str!r} yields negative count ({cnt}) for {el} on {neutral_comp}."
            )
        if cnt > 0:
            ion_comp[el] = cnt
    return ion_comp, charge, m


def calc_ion_mz(neutral_composition: Union[str, Mapping[str, int]], adduct_str: str) -> float:
    """Compute exact ion m/z from a neutral formula and an adduct string."""
    ion_comp, charge, _ = _parse_adduct_spec(neutral_composition, adduct_str)
    return calc_exact_mass(ion_comp, charge=charge)


def calc_dbe(composition: Union[str, Mapping[str, int]]) -> float:
    """Compute Double Bond Equivalents (DBE) for a formula composition."""
    comp = parse_composition(composition)
    monovalent = sum(comp.get(el, 0) for el in ("H", "F", "Cl", "Br", "I", "Na", "K"))
    trivalent = comp.get("N", 0) + comp.get("P", 0)
    return float(comp.get("C", 0) + 1.0 - 0.5 * monovalent + 0.5 * trivalent)


def check_senior_rules(composition: Union[str, Mapping[str, int]]) -> bool:
    """Verify SENIOR valence rules on a formula composition."""
    comp = parse_composition(composition)
    atoms = sum(comp.values())
    if atoms == 0:
        return False
    sum_valences = (
        6 * comp.get("S", 0)
        + 5 * comp.get("P", 0)
        + 4 * comp.get("C", 0)
        + 3 * comp.get("N", 0)
        + 2 * comp.get("O", 0)
        + comp.get("H", 0)
        + comp.get("F", 0)
        + comp.get("Cl", 0)
        + comp.get("Br", 0)
        + comp.get("I", 0)
        + comp.get("Na", 0)
        + comp.get("K", 0)
    )
    odd_valence_atoms = (
        comp.get("P", 0)
        + comp.get("N", 0)
        + comp.get("H", 0)
        + comp.get("F", 0)
        + comp.get("Cl", 0)
        + comp.get("Br", 0)
        + comp.get("I", 0)
        + comp.get("Na", 0)
        + comp.get("K", 0)
    )
    return (
        (sum_valences % 2 == 0)
        and (odd_valence_atoms % 2 == 0)
        and (sum_valences >= 2 * (atoms - 1))
    )


def assert_no_dbe_or_senior_invalid(formula) -> None:
    """Assert a neutral formula has integer DBE >= 0 and satisfies SENIOR rules."""
    comp = formula.composition if hasattr(formula, "composition") else parse_composition(formula)
    dbe = calc_dbe(comp)
    if dbe < 0.0:
        raise AssertionError(f"Formula {comp} has negative DBE={dbe}.")
    if dbe % 1.0 != 0.0:
        raise AssertionError(f"Formula {comp} has non-integer DBE={dbe}.")
    if not check_senior_rules(comp):
        raise AssertionError(f"Formula {comp} violates SENIOR rules.")


def make_spectrum(
    peaks: Sequence[Tuple[float, float]],
    mz_jitter_ppm: float = 0.0,
    seed: int = 0,
) -> Spectrum:
    """Construct a sorted ``msbuddy.Spectrum`` with optional bounded ppm jitter."""
    if mz_jitter_ppm < 0:
        raise ValueError(f"mz_jitter_ppm must be >= 0, got {mz_jitter_ppm}.")
    if not peaks:
        return Spectrum([], [])
    mzs = np.array([float(mz) for mz, _ in peaks], dtype=np.float64)
    ints = np.array([float(intensity) for _, intensity in peaks], dtype=np.float64)
    if mz_jitter_ppm > 0.0:
        rng = np.random.default_rng(seed)
        deltas_ppm = rng.uniform(-mz_jitter_ppm, mz_jitter_ppm, size=len(mzs))
        mzs = mzs * (1.0 + deltas_ppm * 1e-6)
    order = np.argsort(mzs)
    return Spectrum(mzs[order], ints[order])


def _convolve_iso_dists(
    probs_a: np.ndarray,
    moments_a: np.ndarray,
    probs_b: np.ndarray,
    moments_b: np.ndarray,
    max_peaks: int,
) -> Tuple[np.ndarray, np.ndarray]:
    probs_out = np.zeros(max_peaks, dtype=np.float64)
    moments_out = np.zeros(max_peaks, dtype=np.float64)
    for i in range(max_peaks):
        if probs_a[i] == 0.0 and moments_a[i] == 0.0:
            continue
        for j in range(max_peaks - i):
            if probs_b[j] == 0.0 and moments_b[j] == 0.0:
                continue
            probs_out[i + j] += probs_a[i] * probs_b[j]
            moments_out[i + j] += probs_a[i] * moments_b[j] + moments_a[i] * probs_b[j]
    return probs_out, moments_out


def _pow_iso_dist(
    single_probs: np.ndarray,
    single_moments: np.ndarray,
    count: int,
    max_peaks: int,
) -> Tuple[np.ndarray, np.ndarray]:
    res_p = np.zeros(max_peaks, dtype=np.float64)
    res_m = np.zeros(max_peaks, dtype=np.float64)
    res_p[0] = 1.0

    base_p = single_probs.copy()
    base_m = single_moments.copy()
    n = int(count)
    while n > 0:
        if n & 1:
            res_p, res_m = _convolve_iso_dists(res_p, res_m, base_p, base_m, max_peaks)
        n >>= 1
        if n > 0:
            base_p, base_m = _convolve_iso_dists(base_p, base_m, base_p, base_m, max_peaks)
    return res_p, res_m


def make_isotope_envelope(
    formula_dict: Union[str, Mapping[str, int]],
    charge: int = 1,
    adduct_str: Optional[str] = None,
    max_peaks: int = 4,
    include_isotopes: bool = True,
    base_intensity: float = 100.0,
    min_rel_intensity: float = 1e-4,
) -> List[Tuple[float, float]]:
    """Generate monoisotopic + optional natural-abundance isotope envelope peaks.

    When ``adduct_str`` is provided, ``formula_dict`` is interpreted as the neutral
    molecule and converted to the corresponding adduct ion before calculating the
    isotope pattern (e.g. including ``37Cl`` for ``[M+Cl]-``). When ``adduct_str``
    is ``None``, ``formula_dict`` is treated directly as the formula with ``charge``.
    """
    if max_peaks < 1:
        raise ValueError(f"max_peaks must be >= 1, got {max_peaks}.")
    if adduct_str is not None:
        ion_comp, eff_charge, _ = _parse_adduct_spec(formula_dict, adduct_str)
        m0_mz = calc_exact_mass(ion_comp, charge=eff_charge)
    else:
        ion_comp = parse_composition(formula_dict)
        eff_charge = int(charge)
        m0_mz = calc_exact_mass(ion_comp, charge=eff_charge)

    if not include_isotopes or max_peaks == 1:
        return [(m0_mz, float(base_intensity))]

    total_probs = np.zeros(max_peaks, dtype=np.float64)
    total_moments = np.zeros(max_peaks, dtype=np.float64)
    total_probs[0] = 1.0

    for el, count in ion_comp.items():
        if count <= 0 or el not in ISOTOPE_SPECS:
            continue
        single_p = np.zeros(max_peaks, dtype=np.float64)
        single_m = np.zeros(max_peaks, dtype=np.float64)
        for delta_mass, abundance in ISOTOPE_SPECS[el]:
            nominal = int(round(delta_mass))
            if 0 <= nominal < max_peaks:
                single_p[nominal] += abundance
                single_m[nominal] += abundance * delta_mass
        el_p, el_m = _pow_iso_dist(single_p, single_m, count, max_peaks)
        total_probs, total_moments = _convolve_iso_dists(
            total_probs, total_moments, el_p, el_m, max_peaks
        )

    m0_prob = total_probs[0]
    if m0_prob <= 0.0:
        return [(m0_mz, float(base_intensity))]

    scale = float(base_intensity) / m0_prob
    z_div = abs(eff_charge) if eff_charge != 0 else 1
    peaks: List[Tuple[float, float]] = []
    for k in range(max_peaks):
        pk_prob = total_probs[k]
        if pk_prob <= 0.0:
            continue
        if k > 0 and (pk_prob / m0_prob) < min_rel_intensity:
            continue
        avg_shift = total_moments[k] / pk_prob
        peaks.append((float(m0_mz + avg_shift / z_div), float(pk_prob * scale)))
    return peaks


def make_fragment_peaks(
    fragment_specs: Sequence[Tuple],
    include_isotopes: bool = False,
    max_iso_peaks: int = 3,
    mz_jitter_ppm: float = 0.0,
    seed: int = 0,
) -> List[Tuple[float, float]]:
    """Convert ``[(frag_formula, frag_charge, intensity), ...]`` into peak tuples."""
    if mz_jitter_ppm < 0:
        raise ValueError(f"mz_jitter_ppm must be >= 0, got {mz_jitter_ppm}.")
    peaks: List[Tuple[float, float]] = []
    for spec in fragment_specs:
        if len(spec) == 3:
            frag_formula, frag_charge, intensity = spec
        elif len(spec) == 2:
            frag_formula, intensity = spec
            frag_charge = 1
        else:
            raise ValueError(f"Expected 2- or 3-tuple fragment spec, got {spec!r}.")
        if include_isotopes:
            peaks.extend(
                make_isotope_envelope(
                    frag_formula,
                    charge=int(frag_charge),
                    max_peaks=max_iso_peaks,
                    include_isotopes=True,
                    base_intensity=float(intensity),
                )
            )
        else:
            peaks.append((calc_exact_mass(frag_formula, charge=int(frag_charge)), float(intensity)))

    if not peaks:
        return []
    mzs = np.array([mz for mz, _ in peaks], dtype=np.float64)
    ints = np.array([val for _, val in peaks], dtype=np.float64)
    if mz_jitter_ppm > 0.0:
        rng = np.random.default_rng(seed)
        deltas_ppm = rng.uniform(-mz_jitter_ppm, mz_jitter_ppm, size=len(mzs))
        mzs = mzs * (1.0 + deltas_ppm * 1e-6)
    order = np.argsort(mzs)
    return [(float(mzs[i]), float(ints[i])) for i in order]


def make_ms2_spectrum(
    fragment_specs: Sequence[Tuple],
    include_isotopes: bool = False,
    max_iso_peaks: int = 3,
    mz_jitter_ppm: float = 0.0,
    seed: int = 0,
) -> Spectrum:
    """Build an MS2 ``msbuddy.Spectrum`` from fragment specifications."""
    peaks = make_fragment_peaks(
        fragment_specs,
        include_isotopes=include_isotopes,
        max_iso_peaks=max_iso_peaks,
        mz_jitter_ppm=mz_jitter_ppm,
        seed=seed,
    )
    return make_spectrum(peaks, mz_jitter_ppm=0.0, seed=seed)


def make_config(**kwargs) -> MsbuddyConfig:
    """Construct an ``MsbuddyConfig`` with fast E2E defaults (``parallel=False``)."""
    params = {"parallel": False}
    params.update(kwargs)
    return MsbuddyConfig(**params)


def make_feature(
    identifier: Union[str, int],
    neutral_formula: Union[str, Mapping[str, int]],
    adduct_str: str = "[M+H]+",
    charge: Optional[int] = None,
    ms1_isotopes: bool = True,
    max_ms1_peaks: int = 4,
    fragments: Optional[Sequence[Tuple]] = None,
    ms2_isotopes: bool = False,
    max_ms2_iso_peaks: int = 3,
    rt: Optional[float] = None,
    instrument: Optional[str] = None,
    collision_energy=None,
    collision_energy_unit: Optional[str] = None,
    adduct_param=_UNSET,
    mz_jitter_ppm: float = 0.0,
    seed: int = 0,
) -> MetaFeature:
    """Create a synthetic ``MetaFeature`` from exact neutral formula and adduct."""
    _, parsed_charge, _ = _parse_adduct_spec(neutral_formula, adduct_str)
    eff_charge = parsed_charge if charge is None else int(charge)
    precursor_mz = calc_ion_mz(neutral_formula, adduct_str)
    actual_adduct = adduct_str if adduct_param is _UNSET else adduct_param

    ms1_spec: Optional[Spectrum] = None
    if ms1_isotopes:
        ms1_peaks = make_isotope_envelope(
            neutral_formula,
            adduct_str=adduct_str,
            max_peaks=max_ms1_peaks,
            include_isotopes=True,
        )
        ms1_spec = make_spectrum(ms1_peaks, mz_jitter_ppm=mz_jitter_ppm, seed=seed)

    ms2_spec: Optional[Spectrum] = None
    if fragments is not None:
        ms2_spec = make_ms2_spectrum(
            fragments,
            include_isotopes=ms2_isotopes,
            max_iso_peaks=max_ms2_iso_peaks,
            mz_jitter_ppm=mz_jitter_ppm,
            seed=seed + 1,
        )

    return MetaFeature(
        identifier=identifier,
        mz=precursor_mz,
        charge=eff_charge,
        rt=rt,
        adduct=actual_adduct,
        ms1=ms1_spec,
        ms2=ms2_spec,
        instrument=instrument,
        collision_energy=collision_energy,
        collision_energy_unit=collision_energy_unit,
    )


def _format_mgf_charge(charge) -> str:
    if isinstance(charge, str):
        return charge
    q = int(charge)
    if q > 0:
        return f"{q}+"
    if q < 0:
        return f"{abs(q)}-"
    return "0"


def write_mgf(path: Union[str, Path], records: Sequence[Mapping]) -> Path:
    """Write an MGF file compatible with ``msbuddy.load.load_mgf``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: List[str] = []
    for rec in records:
        lines = ["BEGIN IONS"]
        if rec.get("title") is not None:
            lines.append(f"TITLE={rec['title']}")
        lines.append(f"PEPMASS={rec['pepmass']:.6f}")
        if rec.get("charge") is not None:
            lines.append(f"CHARGE={_format_mgf_charge(rec['charge'])}")
        mslevel = rec.get("mslevel", 2)
        lines.append(f"MSLEVEL={mslevel}")
        if rec.get("ionmode") is not None:
            lines.append(f"IONMODE={rec['ionmode']}")
        if rec.get("adduct") is not None:
            lines.append(f"ADDUCT={rec['adduct']}")
        if rec.get("rt") is not None:
            lines.append(f"RTINSECONDS={rec['rt']}")
        if rec.get("instrument") is not None:
            lines.append(f"INSTRUMENT={rec['instrument']}")
        if rec.get("collision_energy") is not None:
            lines.append(f"COLLISION_ENERGY={rec['collision_energy']}")
        if rec.get("collision_energy_ev") is not None:
            lines.append(f"COLLISION_ENERGY_EV={rec['collision_energy_ev']}")
        if rec.get("collision_energy_unit") is not None:
            lines.append(f"COLLISION_ENERGY_UNIT={rec['collision_energy_unit']}")
        for mz, intensity in rec.get("peaks", ()):
            lines.append(f"{float(mz):.6f} {float(intensity):.4f}")
        lines.append("END IONS")
        blocks.append("\n".join(lines))
    out_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return out_path


def write_usi_csv(
    path: Union[str, Path],
    rows: Sequence[Sequence[str]],
    header: Optional[Sequence[str]] = ("usi", "adduct"),
    bom: bool = False,
) -> Path:
    """Write a 1- or 2-column USI CSV file with optional header and UTF-8 BOM."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if bom else "utf-8"
    with out_path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle)
        if header is not None:
            writer.writerow(list(header))
        for row in rows:
            if isinstance(row, str):
                writer.writerow([row])
            else:
                writer.writerow(list(row))
    return out_path


def cli_command() -> List[str]:
    """Resolve the msbuddy CLI command inside the active Python environment."""
    env_exe = Path(sys.executable).with_name("msbuddy")
    if env_exe.is_file():
        return [str(env_exe)]
    return [sys.executable, "-m", "msbuddy.main_cmd"]


def run_cli(
    args: Sequence[str],
    cwd: Optional[Union[str, Path]] = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess:
    """Invoke the msbuddy CLI subprocess and capture stdout/stderr."""
    cmd = cli_command() + [str(a) for a in args]
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _read_tsv(path: Union[str, Path]) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_summary_tsv(path: Union[str, Path]) -> List[Dict[str, str]]:
    """Parse ``msbuddy_result_summary.tsv`` without pandas NaN coercion."""
    return _read_tsv(path)


def parse_formula_results_tsv(path: Union[str, Path]) -> List[Dict[str, str]]:
    """Parse per-feature ``formula_results.tsv`` without pandas NaN coercion."""
    return _read_tsv(path)


def parse_preprocessed_tsv(path: Union[str, Path]) -> List[Dict[str, str]]:
    """Parse ``ms1_preprocessed.tsv`` or ``ms2_preprocessed.tsv``."""
    return _read_tsv(path)


def find_detail_dir(output_dir: Union[str, Path], identifier: Union[str, int]) -> Path:
    """Locate the per-feature detail folder written when CLI ``-d`` is enabled."""
    sanitized = str(identifier).replace("/", "").replace(":", "").replace(" ", "").strip()
    prefix = f"{sanitized}_mz_"
    matches = sorted(
        p for p in Path(output_dir).iterdir() if p.is_dir() and p.name.startswith(prefix)
    )
    if not matches:
        raise FileNotFoundError(
            f"No detail directory starting with {prefix!r} found under {output_dir}."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple detail directories matched {prefix!r} under {output_dir}: {matches}"
        )
    return matches[0]
