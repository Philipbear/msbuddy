<p align="center">
  <img src="https://github.com/Philipbear/msbuddy/blob/main/logo/logo.svg" alt="msbuddy logo" height="100"/>
</p>

<p align="center">
  <a href="https://scholar.google.ca/citations?user=en0zumcAAAAJ&hl=en"><img src="https://img.shields.io/badge/maintainer-Shipei_Xing-blue" alt="Maintainer"/></a>
  <a href="https://pypi.org/project/msbuddy/"><img src="https://img.shields.io/pypi/v/msbuddy?color=green" alt="PyPI"/></a>
  <a href="https://pepy.tech/projects/msbuddy"><img src="https://static.pepy.tech/badge/msbuddy" alt="PyPI Downloads"/></a>
</p>

`msbuddy` annotates molecular formulas for small molecules from mass spectrometry data. It accepts precursor *m/z*, MS1 isotope patterns, MS/MS spectra, or combinations of these inputs in positive or negative ionization mode.

[Documentation](https://msbuddy.readthedocs.io/en/latest/) · [PyPI](https://pypi.org/project/msbuddy/) · [Changelog](changelog.md)

## Install

```bash
pip install msbuddy
```

Models and formula databases (~50 MB) download automatically on first use. Runs on CPU only (no GPU required) on Python 3.8+.

## Python quick start

### 1. Annotate an MGF file

```python
from msbuddy import Msbuddy, MsbuddyConfig

engine = Msbuddy(MsbuddyConfig(ms_instr="orbitrap"))  # also supports "tof" and "fticr"
engine.load_mgf("input_file.mgf")
engine.annotate_formula()
results = engine.get_summary()
```

Halogens (F, Cl, Br, and I) are searched by default; set `MsbuddyConfig(halogen=False)` if you want to exclude them. See the [demo MGF](demo/input_file.mgf), [quick start](https://msbuddy.readthedocs.io/en/latest/quickstart.html), and [configuration guide](https://msbuddy.readthedocs.io/en/latest/config.html) for more options.

### 2. Annotate from USIs

```python
from msbuddy import Msbuddy, MsbuddyConfig

engine = Msbuddy(MsbuddyConfig(ms_instr="orbitrap"))
engine.load_usi([
    "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036",
    "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740037",
])
engine.annotate_formula()
results = engine.get_summary()
```

### 3. Annotate spectra via Python API

```python
from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig, Spectrum

features = [
    MetaFeature(
        identifier="feature_1",
        mz=181.0707,
        charge=1,
        adduct="[M+H]+",  # optional; defaults to [M+H]+ / [M-H]-, or use "auto"
        ms1=Spectrum([181.0707, 182.0741], [100.0, 6.7]),  # optional MS1 isotope pattern
        ms2=Spectrum([109.0284, 127.0390, 145.0495, 163.0601], [30.0, 60.0, 100.0, 80.0]),
    ),
    MetaFeature(
        identifier="feature_2",
        mz=179.0561,
        charge=-1,
        ms2=Spectrum([89.0244, 101.0244, 119.0350, 161.0455], [100.0, 40.0, 70.0, 30.0]),
    ),
]

engine = Msbuddy(MsbuddyConfig(ms_instr="orbitrap"))
engine.add_data(features)
engine.annotate_formula()
results = engine.get_summary()
```

See the [API reference](https://msbuddy.readthedocs.io/en/latest/pyapi.html) for direct mass-to-formula search (`mass_to_formula`, `mz_to_formula`) and fragment subformula assignment (`assign_subformula`).

## Command line

```bash
msbuddy -mgf input_file.mgf -output results -ms orbitrap -details
```

Run `msbuddy --help` for options. See the [command-line guide](https://msbuddy.readthedocs.io/en/latest/cmdapi.html) for USIs, batch input, parallel processing, and output formats.

## Upgrading and contributing

See the [migration guide](https://msbuddy.readthedocs.io/en/latest/migration.html), [version updates](https://msbuddy.readthedocs.io/en/latest/updates.html), and [changelog](changelog.md) when upgrading. See the [development guide](https://msbuddy.readthedocs.io/en/latest/development.html) for running tests and contributing.

## Citation

S. Xing et al. BUDDY: molecular formula discovery via bottom-up MS/MS interrogation. *Nature Methods* (2023). [DOI: 10.1038/s41592-023-01850-x](https://doi.org/10.1038/s41592-023-01850-x)

## License and contact

Apache License 2.0. Contact: sxing@fudan.edu.cn.
