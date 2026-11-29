Migration guide
===============

Upgrading from 2.0 to 2.1
-------------------------

``msbuddy 2.1.0`` upgrades the formula and common fragment/loss databases to
``v1.0`` (``formula_db_v1.0.msbdb``, **22.97 MB**, 4,192,225 clean rows after
purging 83,290 DBE- and SENIOR-invalid entries; ``common_db_v1.0.msbdb``,
**0.12 MB**, polarity-independent ``common_fragment`` and ``common_loss``
tables with continuous ``float32`` log-frequency weights) and downloads the
public-only ``format_version=6`` model bundle (``ml_v2.1.0.joblib``,
**27.31 MB**; **~50.4 MB** total default download, or **~53.6 MB** combined
with the optional 3.23 MB ``ml_compatibility_v2.0.1.joblib`` bundle).

- **Strictly prior-free default policy & aligned element ceilings:** There is no
  ``prior_mode`` parameter. Halogens (``F, Cl, Br, I``) remain enabled by
  default (``halogen=True``), only instrument mass tolerances are configured
  (``orbitrap``, ``fticr``, ``tof`` with ``qtof``/``timstof`` aliases),
  omitted adducts default to ``[M+H]+`` / ``[M-H]-`` (or ``[M±|z|H]|z|±`` for
  ``|z| >= 2``), and default element bounds are aligned across the Python API,
  CLI, and Nextflow to ``C<=150``, ``H<=300``, ``N<=30``, ``O<=50``,
  ``F<=80``, ``Cl<=15``, ``Br<=10``, ``I<=10``, ``P<=10``, ``S<=15``
  (``K=0, Na=0``).
- **Native ``|z| >= 2`` MS/MS & extended ``m/z`` range:** Multiply-charged
  MS/MS queries (``|z| >= 2``), Da tolerances, and precursors up to
  ``1 < mz < 5000`` now run natively on ``ml_v2.1.0.joblib`` (searching both
  singly and multiply charged fragments ``1 <= |q_f| <= |z|``) rather than
  falling back to ``ml_compatibility_v2.0.1.joblib``. The optional
  compatibility bundle is now fetched only for MS1-only, precursor-mass-only,
  and ``use_spectral=False`` (``--no-spectral``) queries.
- **Multi-spectrum pooling & upgraded ``adduct="auto"``:** Pass a sequence of
  spectra via ``MetaFeature(..., ms2=[spec1, spec2])`` (or load MGF files with
  repeated scans sharing the same identifier) to pool MS/MS spectra across
  scans/collision energies. Passing ``adduct="auto"`` now supports both
  ``|z| == 1`` and ``|z| == 2`` precursors with a Stage-0 adduct recognition
  head and cross-adduct Stage-3 joint reranking.
- **Stage 0–4 accuracy, calibration & candidate budget:** The default
  ``max_candidates`` budget is ``80`` (protecting top physicochemical
  candidates), Stage-2 adds ``float64`` subformula DAG disambiguation
  (``dbe < -0.5``), ~1 Da isolation-aware MS2 fragment isotope scoring,
  monomer-aware dimer scoring, and DB-backed ``O < 2*P`` relaxation, and
  Stage-4 uses a 9-dimensional context-conditional ``[ABSENT]`` calibrator
  tuned for low-FDR / high-confidence Top-1 predictions.

Upgrading from 1.4 to 2.0
-------------------------

``msbuddy 2.0.0`` downloads the unified public-library model bundle
(``ml_v2.0.0.joblib``, 21.4 MB) automatically while reusing the existing
lossless ``.msbdb`` databases (``formula_db_v0.4.0.msbdb`` and
``common_db_v0.4.0.msbdb``, 18.4 MB total; ~39.8 MB combined). Existing custom
databases and earlier ``format_version=2/3/4`` or legacy model bundles remain
supported via ``data_files`` or ``--ml-model``.

- **Parallel execution:** ``parallel=True`` now uses a shared-memory thread pool
  for the unified v2.0 engine instead of duplicating database memory across
  processes.
- **Opt-in multi-adduct disambiguation:** Known adducts (or default
  ``[M+H]+`` / ``[M-H]-``) remain the default. Pass ``adduct="auto"`` on a
  singly charged ``MetaFeature`` to rank across common polarity-specific adducts
  and dimers jointly against one ``[ABSENT]`` anchor.
- **Batch FDR and delta-formula APIs:** ``estimate_batch_fdr()`` and
  ``batch_q_value`` pool top-1 posterior error across the complete loaded
  collection, and ``annotate_delta_mass()`` / ``annotate_network_delta()``
  provide signed elemental-difference annotation without requiring a model or
  database download.
- **Compatibility fallback:** MS1-only, mass-only, multiply-charged, and
  ``use_spectral=False`` queries lazily load the compact
  ``ml_compatibility_v2.0.1.joblib`` (**3.23 MB**, down from 169.8 MB in 1.3–2.0.0;
  ~43.1 MB total across all modes); use ``download_data(include_compatibility=True)``
  for offline preparation.

Upgrading from 1.4.0 to 1.4.1
-----------------------------

Use ``ms_instr="tof"`` for both QTOF and timsTOF instruments. Existing
``qtof`` and ``timstof`` inputs still work and normalize to ``tof``. Both use
10 ppm MS1 and 20 ppm MS2 tolerances. Per-query instrument metadata are also
normalized to ``tof``. The frozen spectral model now uses the same instrument
input for both, so timsTOF predictions can differ from version 1.4.0.

Upgrading from 1.2 to 1.3
-------------------------

Standard database files now use the lossless ``.msbdb`` format, and the
default model is a small shared MS2/joint bundle. New standard filenames are
downloaded automatically. Existing custom legacy databases and models remain
supported. The new format preserves every formula, index and mass bit.

Compatibility weights are fetched when needed. For offline isotope-only,
mass-only, numerical-only or unsupported spectral settings, run
``download_data(include_compatibility=True)`` or use the CLI's
``--download-data --download-compatibility`` options. The optional asset path
can be overridden with ``data_files['ml_compatibility']``.

Halogens remain enabled by default. The default fluorine range increases from
``(0, 20)`` to ``(0, 80)``; explicit bounds remain effective. If prior knowledge
rules out halogens, set ``halogen=False`` or ``--no-halogen``. Acquisition
metadata remain optional. See :ref:`update-1-3` for accuracy and confidence
checks, including the external PFAS MS2 limitation.

Changes introduced in 1.0
-------------------------

Version 1.0 changes the Python API and is not fully compatible with 0.x.
Existing scripts that use element arrays, individual element-range arguments,
or repeated calls to ``add_data`` should be updated before upgrading.

Formula compositions
--------------------

``read_formula`` now returns a dictionary instead of a fixed-order NumPy
array. Construct ``Formula`` with an element-count mapping, or use
``Formula.from_string``::

   from msbuddy import Formula, formula_to_string, read_formula

   counts = read_formula('C6H12O6')
   formula = Formula(counts, charge=0)
   same_formula = Formula.from_string('C6H12O6')
   print(formula.composition, formula_to_string(counts))

Replace the old top-level ``form_arr_to_str`` with ``formula_to_string`` and
``enumerate_subform_arr`` with ``enumerate_subformulas``. The latter returns
a lazy iterator of dictionaries, including the empty composition. It can
produce a very large number of results; use ``itertools.islice`` when only
the first few are needed.

Counts must be nonnegative integers. Supported symbols are C, H, Br, Cl, F,
I, K, N, Na, O, P, and S; ``SUPPORTED_ELEMENTS`` provides this list in code.
Unsupported symbols raise ``UnsupportedElementError``, which is a
``ValueError``. Invalid syntax and atom counts also raise errors rather than
returning ``None``. This applies to formula strings, composition dictionaries,
and element ranges. Unsupported elements in supplied adducts also raise an
error, even when there are no MS/MS peaks.

``assign_subformula`` accepts either a formula string or an element-count
mapping. Its results have descriptive ``peak_index`` and ``formulas``
properties; the existing ``idx`` and ``subform_list`` names remain available.
Both ``assign_subformula`` and ``mz_to_formula`` reject malformed adducts
instead of silently using a default.

Element ranges
--------------

Replace separate parameters such as ``c_range`` and ``o_range`` with one
mapping::

   from msbuddy import MsbuddyConfig

   config = MsbuddyConfig(element_ranges={'C': (0, 40), 'O': (1, 10)})
   halogenated = MsbuddyConfig(halogen=True, element_ranges={'Cl': (0, 2)})

Each pair is inclusive. Unspecified elements keep their defaults; K and Na
default to zero. Explicit nonzero halogen ranges require ``halogen=True``.
The existing command-line element-limit options remain available.

Halogen search defaults
-----------------------

Since 1.1.1, halogen searching defaults to ``True`` in ``MsbuddyConfig``,
``mass_to_formula`` and ``mz_to_formula``, and is enabled by default in the CLI.
Both halogen-free and halogen-containing formulas are considered. Only when
prior knowledge rules out F, Cl, Br and I should you restrict annotation with
``MsbuddyConfig(halogen=False)`` or ``--no-halogen``. For direct mass searches,
pass ``halogen=False`` to the search method under the same condition.
Existing explicit ``halogen=False`` settings continue to exclude halogens.

Adding data
-----------

``Msbuddy.add_data`` now appends a feature or an iterable of features. In 0.x
it replaced the dataset. To replace existing data, call ``clear_data`` first::

   engine.clear_data()
   engine.add_data(new_features)

``load_mgf`` and ``load_usi`` continue to replace the currently loaded data.
