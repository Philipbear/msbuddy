# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""
File: load.py
Author: Shipei Xing
Email: sxing@fudan.edu.cn
GitHub: Philipbear
Description: load databases and data files
"""

import errno
import hashlib
import logging
import os
import tempfile
from json import loads as loads
from pathlib import Path
from typing import List, Union

import numpy as np
from gdown import download as download
from joblib import load as j_load
from requests import get

from msbuddy.base import Adduct, MetaFeature, Spectrum, _validate_adduct_elements
from msbuddy.utils import UnsupportedElementError

logging.basicConfig(level=logging.INFO)

current_db_version = 'v1.0'
current_model_version = 'v2.1.0'

DATA_FILES = {
    'common_db': {
        'sha256': '49e8738b9638af4a51ddc5a09bff40d955a1a57d5734d98656aff17d3b43946f',
        'filename': 'common_db_' + current_db_version + '.msbdb',
        'url': (
            'https://github.com/Philipbear/msbuddy/releases/download/'
            'msbuddy_database_' + current_db_version + '/common_db_' + current_db_version + '.msbdb'),
    },
    'formula_db': {
        'sha256': '6c4e1ad341716e024c989d3084144cbe6e6a76d98899412955c719b22cf2fa5e',
        'filename': 'formula_db_' + current_db_version + '.msbdb',
        'url': (
            'https://github.com/Philipbear/msbuddy/releases/download/'
            'msbuddy_database_' + current_db_version + '/formula_db_' + current_db_version + '.msbdb'),
    },
    'ml_model': {
        'sha256': '338e96459d460b397bc41ab8dbb83b8186e1cb692b76a52de03cf255f084792e',
        'filename': 'ml_' + current_model_version + '.joblib',
        'url': (
            'https://github.com/Philipbear/msbuddy/releases/download/'
            'msbuddy_data_' + current_model_version + '/ml_' + current_model_version + '.joblib'),
    },
    'ml_compatibility': {
        'sha256': '8b8a811971dc4eca394558501cac7c9f792e739f4c7e4ca1fd44c6faba77e3e4',
        'filename': 'ml_compatibility_v2.0.1.joblib',
        'url': ('https://github.com/Philipbear/msbuddy/releases/download/'
                'msbuddy_data_v2.0.1/ml_compatibility_v2.0.1.joblib'),
    },
}


def resolve_data_dir(data_dir=None) -> Path:
    """Resolve the data directory while preserving the original default."""
    if data_dir is not None:
        return Path(data_dir).expanduser()
    return Path(__file__).parent / 'data'


def _resolve_data_paths(data_dir=None, data_files=None) -> dict:
    """Resolve default and user-provided data file names or paths."""
    data_path = resolve_data_dir(data_dir)
    overrides = {} if data_files is None else dict(data_files)

    unknown = sorted(set(overrides) - set(DATA_FILES))
    if unknown:
        valid = ', '.join(sorted(DATA_FILES))
        raise ValueError(
            f"Unknown data_files key(s): {', '.join(unknown)}. "
            f"Valid keys are: {valid}.")

    paths = {}
    for name, info in DATA_FILES.items():
        value = overrides.get(name, info['filename'])
        if value is None:
            raise ValueError(f"data_files['{name}'] cannot be None.")

        path = Path(value).expanduser()
        if not path.is_absolute():
            path = data_path / path
        paths[name] = path

    return paths


def get_data_files(data_dir=None, data_files=None) -> dict:
    """
    Return the paths and download URLs for the files used by msbuddy.

    Values in ``data_files`` may be file names relative to ``data_dir`` or
    absolute paths. Supported keys are ``common_db``, ``formula_db`` and
    ``ml_model`` and ``ml_compatibility``. This function does not create directories or download files.
    """
    paths = _resolve_data_paths(data_dir, data_files)
    return {
        name: {
            'path': path,
            'url': DATA_FILES[name]['url'],
            'exists': path.is_file(),
        }
        for name, path in paths.items()
    }


def _permission_error(path: Path) -> PermissionError:
    return PermissionError(
        f"msbuddy could not read or write its data file:\n  {path}\n\n"
        "The default data directory is inside the installed msbuddy package "
        "for backwards compatibility. A system installation may be owned by "
        "root. Choose a writable directory using one of these options:\n\n"
        "Python:\n"
        "  from msbuddy import Msbuddy, MsbuddyConfig, download_data\n"
        "  download_data('~/msbuddy-data')\n"
        "  config = MsbuddyConfig(data_dir='~/msbuddy-data')\n"
        "  engine = Msbuddy(config)\n\n"
        "Command line:\n"
        "  msbuddy --download-data --data-dir ~/msbuddy-data\n"
        "  msbuddy --mgf input.mgf --data-dir ~/msbuddy-data")


def _missing_custom_file_error(path: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"The configured msbuddy data file is missing or incomplete:\n"
        f"  {path}\n\n"
        "Provide a compatible file at that path, remove its data_files "
        "override to use the standard filename and automatic download, or "
        "call download_data(...) to download the standard release asset to "
        "the configured path.")


def _file_is_ready(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= 10 ** 3
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise _permission_error(path) from exc
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _download_if_missing(url: str, path: Path, expected_sha256=None) -> Path:
    if _file_is_ready(path) and (expected_sha256 is None or _sha256(path) == expected_sha256):
        return path

    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Public release assets should remain readable in shared installations.
        # Retain an existing file's permissions when repairing its cache entry.
        mode = (path.stat().st_mode & 0o777) if path.exists() else 0o644
        descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.part', dir=path.parent)
        os.close(descriptor)
        temporary = Path(temporary_name)
        download(url, str(temporary))
        if not _file_is_ready(temporary):
            raise RuntimeError(f'Failed to download msbuddy data file: {path}')
        if expected_sha256 is not None and _sha256(temporary) != expected_sha256:
            raise RuntimeError(f'Downloaded msbuddy data file failed SHA-256 verification: {path}')
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise _permission_error(path) from exc
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return path


def download_data(data_dir=None, data_files=None, include_model=True, include_compatibility=False) -> dict:
    """
    Download the standard msbuddy files to the selected local paths.

    Custom file names or paths can be supplied through ``data_files``. If a
    custom file already exists, it is used as-is. If it is missing, the
    standard msbuddy release file is downloaded to that path.

    Compatibility weights are downloaded on demand for isotope-only,
    mass-only, numerical-only or unsupported spectral settings. Set
    ``include_compatibility=True`` to prepare those modes for offline use.
    """
    files = get_data_files(data_dir, data_files)
    selected = ['common_db', 'formula_db']
    if include_model:
        selected.append('ml_model')
    if include_compatibility:
        selected.append('ml_compatibility')

    for name in selected:
        if name in (data_files or {}) and _file_is_ready(files[name]['path']):
            continue
        digest = DATA_FILES[name].get('sha256')
        _download_if_missing(files[name]['url'], files[name]['path'], expected_sha256=digest)

    return {name: files[name]['path'] for name in selected}


def check_download_joblibload(url: str, path, download_missing=True, expected_sha256=None):
    """
    check if the file exists, if not, optionally download from url, and load
    :param url: url to download
    :param path: path to save
    :param download_missing: whether a missing file may be downloaded
    :return: loaded object
    """
    path = Path(path)
    if download_missing:
        path = _download_if_missing(url, path, expected_sha256=expected_sha256)
    elif not _file_is_ready(path):
        raise _missing_custom_file_error(path)

    try:
        import zipfile
        if zipfile.is_zipfile(path):
            from msbuddy._database import load_database
            return load_database(path)
        return j_load(path)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise _permission_error(path) from exc
        raise


def init_db(data_dir=None, data_files=None) -> dict:
    """
    init databases used in the project
    :return: global_dict
    """
    files = _resolve_data_paths(data_dir, data_files)
    custom_files = set(data_files or {})
    global_dict = dict()

    # load common_loss_db, common_frag_db
    global_dict['common_loss_db'], global_dict['common_frag_db'] = (
        check_download_joblibload(
            DATA_FILES['common_db']['url'], files['common_db'],
            download_missing='common_db' not in custom_files,
            expected_sha256=DATA_FILES['common_db'].get('sha256') if 'common_db' not in custom_files else None))
    import zipfile
    if files['common_db'].is_file() and zipfile.is_zipfile(files['common_db']):
        from msbuddy._database import load_common_database
        _, _, global_dict['common_loss_weights'], global_dict['common_frag_weights'] = load_common_database(
            files['common_db'])
    else:
        cl_w = np.ones(len(global_dict['common_loss_db']), dtype=np.float32)
        cf_w = np.ones(len(global_dict['common_frag_db']), dtype=np.float32)
        cl_w.flags.writeable = False
        cf_w.flags.writeable = False
        global_dict['common_loss_weights'] = cl_w
        global_dict['common_frag_weights'] = cf_w

    # formula_db
    basic_db, halogen_db = (
        check_download_joblibload(
            DATA_FILES['formula_db']['url'], files['formula_db'],
            download_missing='formula_db' not in custom_files,
            expected_sha256=DATA_FILES['formula_db'].get('sha256') if 'formula_db' not in custom_files else None))

    global_dict['basic_db_mass'], global_dict['basic_db_formula'], global_dict['basic_db_idx'] = basic_db
    global_dict['halogen_db_mass'], global_dict['halogen_db_formula'], global_dict['halogen_db_idx'] = halogen_db

    return global_dict


def init_ml_models(global_dict, data_dir=None, data_files=None) -> dict:
    """
    init ml models if not exists
    :return: global_dict
    """

    # check if ml models exist
    if 'model_ms1_ms2' in global_dict or global_dict.get('model_core_loaded') or global_dict.get('model_v2_loaded'):
        return global_dict

    files = _resolve_data_paths(data_dir, data_files)
    custom_files = set(data_files or {})

    # load ml (supports packed joblib bundles and unpacked format_version=4 bundle directories)
    if files['ml_model'].is_dir():
        from msbuddy._v2_engine import load_v2_bundle_dir
        bundle = load_v2_bundle_dir(files['ml_model'])
    else:
        bundle = check_download_joblibload(
                DATA_FILES['ml_model']['url'], files['ml_model'],
                download_missing='ml_model' not in custom_files,
                expected_sha256=DATA_FILES['ml_model'].get('sha256') if 'ml_model' not in custom_files else None)
    if isinstance(bundle, dict):
        _load_versioned_models(bundle, global_dict)
        if global_dict.get('model_core_loaded') and 'compatibility' in bundle:
            specification = bundle['compatibility']
            compatibility_path = files['ml_compatibility']
            if 'ml_model' in custom_files and 'ml_compatibility' not in custom_files:
                compatibility_path = files['ml_model'].parent / specification['filename']
            global_dict['model_compatibility_files'] = {
                'path': compatibility_path, 'url': specification['url'],
                'download_missing': 'ml_compatibility' not in custom_files,
                'expected_sha256': specification['sha256']}
        elif global_dict.get('model_v2_loaded'):
            specification = DATA_FILES['ml_compatibility']
            global_dict['model_compatibility_files'] = {
                'path': files['ml_compatibility'], 'url': specification['url'],
                'download_missing': 'ml_compatibility' not in custom_files,
                'expected_sha256': specification['sha256'] if 'ml_compatibility' not in custom_files else None}
    else:
        (global_dict['model_ms1_ms2'], global_dict['model_noms1_ms2'], global_dict['model_ms1_noms2'], global_dict[
            'model_noms1_noms2'], global_dict['platt_a_0'], global_dict['platt_b_0'], global_dict['platt_a_1'],
         global_dict['platt_b_1'], global_dict['platt_a_2'], global_dict['platt_b_2'], global_dict['platt_a_3'],
         global_dict['platt_b_3']) = bundle

    return global_dict


def _load_versioned_models(bundle, dependencies):
    if bundle.get('format_version') in (4, 5, 6):
        from msbuddy._v2_engine import validate_v2_bundle
        validate_v2_bundle(bundle)
        fv = int(bundle['format_version'])
        default_ver = '2.1.0' if fv >= 6 else '2.0.0'
        dependencies.update(
            model_v2=bundle,
            model_v2_loaded=True,
            model_v2_cache={},
            model_core_loaded=True,
            model_feature_version=fv,
            model_bundle_version=bundle.get('version', default_ver),
        )
        return
    if bundle.get('format_version') == 3:
        _load_compact_models(bundle, dependencies)
        return
    if bundle.get('format_version') != 2 or bundle.get('feature_version') != 2:
        raise ValueError('Unsupported model bundle format or feature version.')
    modes = ('joint', 'isotope', 'fragment', 'mass')
    keys = ('model_ms1_ms2', 'model_ms1_noms2', 'model_noms1_ms2', 'model_noms1_noms2')
    dimensions = (95, 71, 94, 70)
    selected = {}
    for group, (mode, key, expected) in enumerate(zip(modes, keys, dimensions)):
        model = bundle['models'][mode]
        estimator = model['model'] if isinstance(model, dict) else model
        if estimator.num_feature() != expected:
            raise ValueError('Model feature count does not match the bundle schema: ' + mode)
        if isinstance(model, dict):
            weight = float(model.get('new_weight', 1.))
            scales = [float(model.get(name, 1.)) for name in ('new_score_scale', 'legacy_score_scale')]
            if not np.all(np.isfinite([weight] + scales)) or not 0 <= weight <= 1 or min(scales) <= 0:
                raise ValueError('Invalid ranking ensemble weights or scales: ' + mode)
            if weight < 1 and model['legacy_model'].num_feature() != (53, 29, 52, 28)[group]:
                raise ValueError('Legacy ensemble feature count does not match its evidence mode.')
        calibration = bundle['calibrations'][mode]
        from msbuddy._calibration import CONTEXT_NAMES, CONDITIONAL_CONTEXT_NAMES, calibrated_probabilities
        context_names = (CONDITIONAL_CONTEXT_NAMES if calibration.get('method') == 'conditional_null_softmax'
                         else CONTEXT_NAMES)
        if tuple(calibration.get('context_names', context_names)) != context_names:
            raise ValueError('Calibration context names do not match the bundle schema.')
        calibrated_probabilities(np.array([0.]), np.zeros(len(context_names)), calibration)
        selected[key] = model
        selected['calibration_' + str(group)] = calibration
    selector = bundle['candidate_selector']
    if selector.num_feature() != 73:
        raise ValueError('Candidate selector feature count does not match its schema.')
    limits = bundle['candidate_limits']
    if len(limits) != 4 or any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10000 for n in limits):
        raise ValueError('Invalid recommended candidate limits in model bundle.')
    selected.update(model_feature_version=2, candidate_selector=selector,
                    candidate_limits=tuple(limits), model_bundle_version=bundle.get('version'))
    if 'validated_adducts' in bundle:
        from msbuddy.base import Adduct, check_adduct
        from msbuddy._candidate_selection import adduct_signature
        allowed = bundle['validated_adducts']
        if not allowed or any(not isinstance(value, str) or not check_adduct(value)[0] for value in allowed):
            raise ValueError('Invalid validated-adduct list in model bundle.')
        selected['validated_adduct_signatures'] = frozenset(
            adduct_signature(Adduct(value, value.endswith('+'), report_invalid=True)) for value in allowed)
    legacy = bundle.get('legacy_bundle')
    if legacy is not None:
        if len(legacy) != 12 or any(legacy[i].num_feature() != size
                                    for i, size in enumerate((53, 52, 29, 28))):
            raise ValueError('Invalid legacy fallback models in versioned bundle.')
        if not np.all(np.isfinite(legacy[4:])):
            raise ValueError('Invalid legacy fallback calibration parameters.')
        fallback = dict(zip(('model_ms1_ms2', 'model_noms1_ms2', 'model_ms1_noms2', 'model_noms1_noms2'), legacy[:4]))
        for group in range(4):
            fallback['platt_a_' + str(group)] = legacy[4 + 2 * group]
            fallback['platt_b_' + str(group)] = legacy[5 + 2 * group]
        selected['legacy_dependencies'] = fallback
    if 'spectral_models' in bundle:
        from msbuddy._spectral import validate
        validate(bundle['spectral_models'])
        selected['model_spectral'] = bundle['spectral_models']
        selected['model_spectral_cache'] = {}
    if 'ms1_v2' in bundle:
        from msbuddy._ms1_v2_engine import validate_ms1_v2_spec
        validate_ms1_v2_spec(bundle['ms1_v2'])
        selected['model_ms1_v2'] = bundle['ms1_v2']
        selected['model_ms1_v2_cache'] = {}
    dependencies.update(selected)


def _load_compact_models(bundle, dependencies):
    """Load the small standard path without reading compatibility estimators."""
    if bundle.get('feature_version') != 2:
        raise ValueError('Unsupported compact model evidence version.')
    from msbuddy._spectral import validate
    specification = bundle['spectral_models']
    if specification.get('schema_version') != 2:
        raise ValueError('Compact model bundle requires the shared spectral schema.')
    validate(specification)
    selector = bundle['candidate_selector']
    limits = bundle['candidate_limits']
    if selector.num_feature() != 73:
        raise ValueError('Candidate selector feature count does not match its schema.')
    if len(limits) != 4 or any(type(n) is not int or not 1 <= n <= 10000 for n in limits):
        raise ValueError('Invalid recommended candidate limits in compact model bundle.')
    from msbuddy.base import Adduct, check_adduct
    from msbuddy._candidate_selection import adduct_signature
    allowed = bundle['validated_adducts']
    if not allowed or any(not isinstance(value, str) or not check_adduct(value)[0] for value in allowed):
        raise ValueError('Invalid validated-adduct list in compact model bundle.')
    compatibility = bundle['compatibility']
    filename, digest = compatibility['filename'], compatibility['sha256']
    if (not isinstance(filename, str) or not filename or Path(filename).name != filename
            or not isinstance(digest, str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)
            or not isinstance(compatibility['url'], str) or not compatibility['url'].startswith('https://')):
        raise ValueError('Invalid compatibility model asset specification.')
    dependencies.update(
        model_core_loaded=True, model_feature_version=2,
        model_bundle_version=bundle.get('version'), candidate_selector=selector,
        candidate_limits=tuple(limits), model_spectral=specification, model_spectral_cache={},
        validated_adduct_signatures=frozenset(
            adduct_signature(Adduct(value, value.endswith('+'), report_invalid=True)) for value in allowed))


def init_compatibility_models(dependencies):
    """Fetch old evidence modes once, only when the current batch needs them."""
    if dependencies.get('model_compatibility_loaded'):
        return dependencies
    files = dependencies['model_compatibility_files']
    bundle = check_download_joblibload(**files)
    if not isinstance(bundle, dict) or bundle.get('format_version') != 2:
        raise ValueError('Invalid optional compatibility model bundle.')
    selected = {}
    _load_versioned_models(bundle, selected)
    required = ('model_ms1_ms2', 'model_ms1_noms2', 'model_noms1_ms2', 'model_noms1_noms2')
    if 'legacy_dependencies' not in selected:
        raise ValueError('Optional compatibility bundle has no legacy fallback models.')
    dependencies.update({key: selected[key] for key in required})
    dependencies.update({key: selected[key] for key in selected if key.startswith('calibration_')})
    for key in ('candidate_selector', 'candidate_limits', 'validated_adduct_signatures',
                'model_ms1_v2', 'model_ms1_v2_cache'):
        if key in selected and key not in dependencies:
            dependencies[key] = selected[key]
    dependencies['legacy_dependencies'] = selected['legacy_dependencies']
    dependencies['model_compatibility_loaded'] = True
    return dependencies


def load_mgf(file_path) -> List[MetaFeature]:
    """
    read mgf file
    :param file_path: path to mgf file
    :return: list of MetaFeature
    """
    with open(file_path, 'r') as file:
        # Keep insertion order in the result while finding matching MS1/MS2
        # entries without scanning all previously loaded features.
        meta_feature_list = []
        features_by_identifier = {}
        cnt = 0
        for line in file:
            # empty line
            _line = line.strip()  # remove leading and trailing whitespace
            if not _line or _line[0] in '#;!/':
                continue
            elif _line.startswith('BEGIN IONS'):
                # initialize a new spectrum entry
                mz_arr = []
                int_arr = []
                precursor_mz = None
                identifier = None
                charge = None
                pos_mode = None
                ms2_spec = True
                rt = None
                adduct_str = None
                instrument = None
                energy = None
                energy_unit = None
            elif _line.startswith('END IONS'):
                # create a new MetaFeature
                if precursor_mz is None:
                    raise ValueError('No precursor mz found.')
                if identifier is None:
                    identifier = cnt
                if pos_mode is None and adduct_str:
                    if adduct_str.endswith('+'):
                        pos_mode = True
                    elif adduct_str.endswith('-'):
                        pos_mode = False
                if pos_mode is None:
                    pos_mode = True
                    logging.warning('No ionization mode found for spectrum %s; assuming positive mode.', identifier)
                if charge is None:
                    charge = 1 if pos_mode else -1
                elif charge == 0:
                    charge = 1 if pos_mode else -1
                else:
                    charge = abs(charge) if pos_mode else -abs(charge)

                # if the same identifier exists, add to the existing MetaFeature
                existing = features_by_identifier.get(identifier)
                if existing is not None:
                    if ms2_spec:
                        if mz_arr:
                            spec = Spectrum(mz_arr, int_arr)
                            from msbuddy._acquisition import instrument_family, collision_energy
                            ce_val, ce_unit = collision_energy(energy, energy_unit)
                            existing.ms2_spectra.append(spec)
                            existing.ms2_ce_list.append(ce_val)
                            if existing.ms2_raw is None:
                                existing.ms2_raw = spec
                                existing.instrument = instrument_family(instrument) or existing.instrument
                                existing.collision_energy, existing.collision_energy_unit = ce_val, ce_unit
                            else:
                                existing.instrument = existing.instrument or instrument_family(instrument)
                                if (ce_val, ce_unit) != (existing.collision_energy, existing.collision_energy_unit):
                                    existing.collision_energy, existing.collision_energy_unit = None, None
                    elif ms2_spec is False and existing.ms1_raw is None:
                        existing.ms1_raw = Spectrum(mz_arr, int_arr) if mz_arr else None
                    continue
                # if the same identifier does not exist, create a new MetaFeature
                else:
                    if ms2_spec:
                        mf = MetaFeature(mz=precursor_mz,
                                         charge=charge,
                                         rt=rt,
                                         adduct=adduct_str,
                                         ms2=Spectrum(mz_arr, int_arr) if mz_arr else None,
                                         identifier=identifier, instrument=instrument,
                                         collision_energy=energy, collision_energy_unit=energy_unit)
                    else:
                        mf = MetaFeature(mz=precursor_mz,
                                         charge=charge,
                                         rt=rt,
                                         adduct=adduct_str,
                                         ms1=Spectrum(mz_arr, int_arr) if mz_arr else None,
                                         identifier=identifier, instrument=instrument)
                    meta_feature_list.append(mf)
                    features_by_identifier[identifier] = mf
                    cnt += 1
                continue
            else:
                # if line contains '=', it is a key-value pair
                if '=' in _line:
                    # split by first '=', in case of multiple '=' in the line
                    key, value = _line.split('=', 1)
                    key, value = key.strip(), value.strip()
                    # if key (into all upper case) is 'PEPMASS', it is precursor mz
                    if key.upper() in ['PEPMASS', 'PRECURSOR_MZ', 'PRECURSORMZ']:
                        # MGF PEPMASS may contain an optional precursor intensity.
                        parts = value.split()
                        if not parts:
                            raise ValueError('Invalid PEPMASS in MGF entry.')
                        precursor_mz = float(parts[0])
                    # identifier
                    elif key.upper() in ['TITLE', 'FEATURE_ID', 'SPECTRUMID', 'SPECTRUM_ID']:
                        identifier = value.strip()
                    # if key is 'CHARGE' and charge is not set, it is charge
                    elif key.upper() == 'CHARGE':
                        if not value:
                            continue
                        if value == '+':
                            pos_mode = True
                            charge = 1
                        elif value == '-':
                            pos_mode = False
                            charge = -1
                        elif value.endswith('+') or value.startswith('+'):
                            num_str = value[:-1] if value.endswith('+') else value[1:]
                            if not (num_str.isascii() and num_str.isdigit()):
                                raise ValueError(f'Invalid CHARGE in MGF entry: {value!r}')
                            pos_mode = True
                            charge = int(num_str)
                        elif value.endswith('-') or value.startswith('-'):
                            num_str = value[:-1] if value.endswith('-') else value[1:]
                            if not (num_str.isascii() and num_str.isdigit()):
                                raise ValueError(f'Invalid CHARGE in MGF entry: {value!r}')
                            pos_mode = False
                            charge = -int(num_str)
                        else:
                            if not (value.isascii() and value.isdigit()):
                                raise ValueError(f'Invalid CHARGE in MGF entry: {value!r}')
                            charge = int(value)
                    # if key is 'ION', it is adduct type
                    elif key.upper() in ['ION', 'IONTYPE', 'ION_TYPE', 'ADDUCT', 'ADDUCTTYPE', 'ADDUCT_TYPE', 'PRECURSOR_TYPE']:
                        _validate_adduct_elements(value)
                        adduct_str = value
                    # if key is 'IONMODE', it is ion mode
                    elif key.upper() in ['IONMODE', 'ION_MODE']:
                        if value.upper() in ['POSITIVE', 'POS', 'P']:
                            pos_mode = True
                        elif value.upper() in ['NEGATIVE', 'NEG', 'N']:
                            pos_mode = False
                    # if key is 'MSLEVEL', it is ms level
                    elif key.upper() == 'MSLEVEL':
                        if value == '1':
                            ms2_spec = False
                    # if key is 'RTINSECONDS', it is rt
                    elif key.upper() == 'RTINSECONDS' and value != '':
                        rt = float(value)
                    elif key.upper() == 'RTINMINUTES' and value != '':
                        rt = float(value) * 60
                    elif key.upper() in ['INSTRUMENT', 'INSTRUMENT_TYPE', 'MS_INSTRUMENT']:
                        instrument = value
                    elif key.upper() in ['COLLISION_ENERGY', 'COLLISIONENERGY', 'CE']:
                        energy = value
                    elif key.upper() in ['COLLISION_ENERGY_EV', 'COLLISIONENERGYEV']:
                        energy, energy_unit = value, 'ev'
                    elif key.upper() in ['COLLISION_ENERGY_UNIT', 'COLLISIONENERGYUNIT']:
                        energy_unit = value
                else:
                    # Some MGF files include a third peak charge or annotation.
                    parts = _line.split()
                    if len(parts) < 2:
                        raise ValueError(f'Invalid MGF peak line: {_line}')
                    this_mz, this_int = parts[:2]
                    mz_arr.append(float(this_mz))
                    int_arr.append(float(this_int))

    return meta_feature_list


def _load_usi(usi: str, adduct: Union[str, None] = None) -> MetaFeature:
    """
    Read from a USI string and return a MetaFeature object.
    The GNPS API is used to get the spectrum from the USI.
    Citation: Universal MS/MS Visualization and Retrieval with the Metabolomics Spectrum Resolver Web Service.
    Wout Bittremieux et al. doi: 10.1101/2020.05.09.085000
    :param usi: USI string
    :param adduct: adduct string
    :return: MetaFeature object
    """
    # get spectrum from USI
    url = 'https://metabolomics-usi.gnps2.org/json/?usi1=' + usi
    response = get(url, timeout=10)
    json_data = loads(response.text)

    # check if the USI is valid
    if 'error' in json_data:
        raise ValueError

    # get adduct
    if adduct == '':
        adduct = None

    # valid: dict_keys(['n_peaks', 'peaks', 'precursor_charge', 'precursor_mz', 'splash'])
    # ion mode
    charge = json_data.get('precursor_charge')
    if charge is None or charge == 0:
        if adduct is not None:
            pos_mode = str(adduct)[-1] != '-'  # use adduct if charge is 0
            charge = 1 if pos_mode else -1
        else:
            charge = 1  # default to +1
            logging.warning('Charge is 0 and adduct is not provided. Default charge +1 is used.')
    elif usi.startswith('mzspec:GNPS:GNPS-LIBRARY:accession:') and charge > 0:
        if adduct is None or adduct.lower() == 'auto':
            logging.warning('GNPS library charge for %s may be unsigned. Assuming positive polarity.', usi)
        elif adduct.endswith('-'):
            ion = Adduct(adduct, pos_mode=False, report_invalid=True)
            if ion.charge != -charge:
                raise ValueError(f'Adduct {adduct!r} disagrees with GNPS charge magnitude {charge}.')
            logging.warning('GNPS reported charge %s for %s. Using negative polarity from %s.', charge, usi, adduct)
            charge = -charge

    peaks = json_data.get('peaks')
    ms2 = None
    if peaks is not None and len(peaks) > 0:
        peaks = np.asarray(peaks, dtype=float)
        if peaks.ndim != 2 or peaks.shape[1] < 2:
            raise ValueError('USI peaks must contain m/z and intensity pairs.')
        ms2 = Spectrum(peaks[:, 0], peaks[:, 1])

    precursor_mz = float(json_data['precursor_mz'])
    if not np.isfinite(precursor_mz) or precursor_mz <= 0:
        raise ValueError('USI precursor m/z must be a positive finite number.')

    data = MetaFeature(mz=precursor_mz,
                       charge=charge,
                       adduct=adduct,
                       ms2=ms2,
                       identifier=usi)
    return data


def load_usi(usi_list: Union[str, List[str]],
             adduct_list: Union[None, str, List[str]] = None) -> List[MetaFeature]:
    """
    Read from a sequence of USI strings and return a list of MetaFeature objects.
    Invalid USI strings are discarded.
    The GNPS API is used to get the spectrum from the USI.
    Citation: Universal MS/MS Visualization and Retrieval with the Metabolomics Spectrum Resolver Web Service.
    Wout Bittremieux et al. doi: 10.1101/2020.05.09.086066.
    See https://ccms-ucsd.github.io/GNPSDocumentation/api/#experimental-or-library-spectrum-by-usi for details.
     ---------------------------------------------------------
    :param usi_list: List of USI string or a single USI string
    :param adduct_list: adduct string, e.g. [M+H]+
    :return: List of MetaFeature objects
    """

    data_list = []

    # Normalize inputs before aligning adducts and removing duplicate USIs.
    if isinstance(usi_list, str):
        usi_list = [usi_list]
    else:
        usi_list = list(usi_list)

    if adduct_list is None:
        adduct_list = [None] * len(usi_list)
    elif isinstance(adduct_list, str):
        _validate_adduct_elements(adduct_list)
        adduct_list = [adduct_list.strip()] * len(usi_list)
    else:
        adduct_list = [item.strip() if isinstance(item, str) else item for item in adduct_list]
        for adduct in adduct_list:
            _validate_adduct_elements(adduct)
        if len(adduct_list) != len(usi_list):
            logging.warning('adduct_list and usi_list must have the same length. Default adducts are used.')
            adduct_list = [None] * len(usi_list)

    usi_list = [usi.strip() for usi in usi_list]

    # retrieve indices of unique USIs from the list
    seen = {}
    unique_indices = []
    for idx, item in enumerate(usi_list):
        if item not in seen:
            seen[item] = True
            unique_indices.append(idx)
        else:
            logging.warning('Duplicate USI: ' + item + '. Only the first occurrence is used.')
    usi_list_unique = [usi_list[idx] for idx in unique_indices]
    adduct_list_unique = [adduct_list[idx] for idx in unique_indices]

    # load data
    for usi, adduct in zip(usi_list_unique, adduct_list_unique):
        try:
            data_list.append(_load_usi(usi, adduct))
        except UnsupportedElementError:
            raise
        except Exception as exc:
            logging.warning('Invalid USI: %s (%s)', usi, exc)
            continue
    return data_list
