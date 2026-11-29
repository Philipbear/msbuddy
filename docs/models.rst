Model settings and confidence
=============================

Version 2.1
-----------

``msbuddy 2.1`` uses a unified four-stage CPU engine packaged as a single
SHA-256-verified ``format_version=6`` (backward-compatible with
``format_version=4`` and ``format_version=5``) ``.joblib`` bundle
(``ml_v2.1.0.joblib``, **27.31 MB**, ``variant="public"``, trained on public
libraries only; CPU ONNX Runtime + LightGBM; PyTorch and CUDA are not
required; **~50.4 MB** total with the lossless ``v1.0`` databases
``formula_db_v1.0.msbdb`` [**22.97 MB**, 4,192,225 clean rows with 83,290
DBE/SENIOR-invalid entries purged] and ``common_db_v1.0.msbdb`` [**0.12 MB**,
12,110 fragments and 16,522 losses with continuous ``float32`` log-frequency
weights]):

1. **Stage 0 (Exact-Mass Spectral Transformer, Isotope Context & Adduct Head,
   ONNX)** consumes 41-dimensional peak features (including pre-Top-64
   full-spectrum ``13C``, ``37Cl``, ``81Br``, and ``34S`` isotope twin
   channels), an 8-dimensional precursor-region ``[prec-0.5, prec+4.5]``
   isotope summary token (``prec_iso``), signed and sub-mDa pairwise peak
   attention bias, 60-dimensional query metadata (fixed
   ``extract_adduct_meta5`` over ``qm[..., 0:15]`` with zeroed ``mdef``), and
   105-dimensional physical spectrum context. It outputs element-count
   distributions, global properties, a 128-d L2-normalized contrastive embedding
   ``z_spec``, and a 12-class adduct recognition head for ``adduct="auto"``,
   with richness-weighted pooling across multi-spectrum inputs.
2. **Stage 1–2 (Compiled ``nogil`` Numba Engine + ``v1.0`` Databases)**
   streams ``formula_db_v1.0.msbdb`` (4,096-row Deflate blocks) directly into
   shared-memory ``int16`` arrays, applies exact 12-element ``[lo, hi)`` row
   matching, DB-backed ``O < 2*P`` relaxation, and ``% 1.0`` radical DBE
   checks, and performs contrastive shortlisting (``DEFAULT_K_MAX = 80``,
   ``n_protect = 24``). Stage-2 computes 74-dimensional MS/MS physics
   (including Top-``m`` ``float64`` subformula fragmentation DAG disambiguation
   with ``dbe < -0.5``, continuous ``common_db`` log-frequency weights,
   monomer-aware dimer ``adduct.m >= 2`` scoring, ~1 Da isolation-window-aware
   MS2 fragment isotope log-likelihoods for ``37Cl/81Br/34S/13C`` that never
   penalize absent fragment isotopes, and multiply-charged fragment support
   ``1 <= |q_f| <= |z|``) plus analytical MS1 isotope scoring across a
   shared-memory ``ThreadPoolExecutor`` when ``parallel=True``.
3. **Stage 3–4 (Hybrid Set Reranker, Top-8 Diff Reranker & Low-FDR
   Calibration)** combines a distilled Candidate×Peak ``PureSetReranker``
   (ONNX), ``LightGBM`` LambdaRank (237 features), a deterministic Top-8
   differential reranker (ONNX, ``top8_diff_alpha=0.05``), and context-gated
   neural/GBDT fusion (``w_nn`` bounded in ``[0.15, 0.85]``), followed by a
   9-dimensional context-conditional ``[ABSENT]`` Stage-4 calibrator tuned for
   the low-FDR / high-confidence Top-1 regime.

The pipeline is strictly prior-free (no ``prior_mode``) with halogens
(``F, Cl, Br, I``) enabled by default (``halogen=True``) and zero
compound-class or PFAS-specific heuristics. Standard instrument tolerances are
``5 / 10 ppm`` (Orbitrap), ``10 / 20 ppm`` (TOF, with ``qtof`` and
``timstof`` aliases), and ``2 / 5 ppm`` (FTICR). All MS/MS queries—including
multiply-charged precursors (``|z| >= 2``), Da tolerances, multi-spectrum
pooling, and ``1 < mz < 5000``—run natively on ``ml_v2.1.0.joblib``. Only
MS1-only queries, precursor-mass-only queries, and ``use_spectral=False``
(``--no-spectral``) runs lazily load ``ml_compatibility_v2.0.1.joblib``
(**3.23 MB**, bringing the combined all-modes download to **~53.6 MB**). MS1-only
and precursor-mass-only queries run through the compiled ``ms1_v2`` engine
using shared-memory ``FastFormulaDB`` and 12-d analytical Numba isotope
features (default keep budget ``80``) with calibrated ``[ABSENT]``
posteriors, arbitrary charge/tolerance/adduct support, and opt-in
``adduct="auto"``.

Opt-in multi-adduct disambiguation (``adduct="auto"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Known-adduct annotation remains the default (omitted adducts default to
``[M+H]+`` / ``[M-H]-`` for ``|z| == 1``, or ``[M±|z|H]|z|±`` for
``|z| >= 2``). When polarity is known but the adduct form is uncertain,
passing ``adduct="auto"`` expands each query across common singly charged
adducts (``[M+H]+``, ``[M+Na]+``, ``[M+NH4]+``, ``[M+K]+``, ``[M-H2O+H]+``,
``[2M+H]+``, ``[2M+Na]+`` in positive mode; ``[M-H]-``, ``[M+Cl]-``,
``[M+CH2O2-H]-``, ``[M+C2H4O2-H]-``, ``[2M-H]-`` in negative mode) or doubly
charged adducts (``[M+2H]2+``, ``[M+H+Na]2+``, ``[M+2Na]2+``, ``[M+H+NH4]2+``
in positive mode; ``[M-2H]2-``, ``[M+Cl-H]2-``, ``[M+2Cl]2-`` in negative
mode), and ``[M±|z|H]|z|±`` for ``|z| >= 3``. In ``v2.1``, ``adduct="auto"``
combines Stage-4 per-adduct calibrated log-odds, Stage-0 12-class adduct head
log-probabilities, cross-adduct Stage-3 joint reranking (ONNX), and Bayesian
adduct prevalence log-priors before joint softmax normalization against one
shared ``[ABSENT]`` anchor. The top-ranked adduct is written back to
``MetaFeature.adduct`` (and populated on each ``CandidateFormula.adduct``).
Known-adduct queries do not apply adduct priors.

There is no hard biological-formula classifier or element-presence gate.
F, Cl, Br and I remain available for every query by default. Atom-count
predictions contribute ranking evidence without excluding candidate formulas.

See :ref:`update-2-1`, :ref:`update-2-0-1`, :ref:`update-2-0`, :ref:`update-1-4`,
and :ref:`update-1-3` for version updates and model sizes, and
:doc:`database_format` for the lossless ``v1.0`` database format.

Optional acquisition metadata
-----------------------------

``MsbuddyConfig(ms_instr=...)`` accepts ``orbitrap``, ``tof`` and ``fticr``.
Both ``qtof`` and ``timstof`` are accepted as aliases for ``tof``. It selects
the documented mass tolerances. For mixed or manually
configured inputs, ``MetaFeature(instrument=..., collision_energy=...,
collision_energy_unit=...)`` can supply a per-query instrument and energy.
Per-query metadata do not override the engine's mass tolerances.

Energy units must be explicit: ``"30 nce"``, ``"20 eV"``, or a number with
``collision_energy_unit="nce"`` or ``"ev"``. Bare numeric units are not guessed.
Ranged or stepped energies are masked. Supported MGF keys include
``INSTRUMENT_TYPE``, ``COLLISION_ENERGY`` and ``COLLISION_ENERGY_EV``.
Missing metadata remain valid inputs; instrument type is not inferred from
mass tolerance. QTOF and timsTOF metadata both use the same TOF model input.
The existing model was trained with separate indicators; the unified TOF input
uses the former QTOF indicator. Its predictions for timsTOF inputs can therefore
change, and the original per-instrument evaluation does not validate this change.

Candidate budgets
-----------------

In ``msbuddy 2.1``, both the MS/MS spectral engine (``DEFAULT_K_MAX = 80``,
with ``n_protect = 24`` protected physics-only candidates) and the ``ms1_v2``
engine (``DEFAULT_MS1_KEEP_K = 80``) default to **80** candidates per query.
When ``use_spectral=False`` (legacy compatibility mode), the mode-specific
limits for MS1+MS2, MS1-only, MS2-only and mass-only inputs remain 50, 50, 25,
and 75, respectively (and legacy ``format_version<=3`` bundles retain 350).
Override the candidate limit with ``MsbuddyConfig(max_candidates=...)`` or
``--max-candidates ...``.

Halogen formulas are enabled by default with ``halogen=True``. Both
halogen-free and halogen-containing candidates are searched for every query.
Only when prior knowledge rules out F, Cl, Br and I should you use
``MsbuddyConfig(halogen=False)`` or ``--no-halogen``. The default element
ceilings are ``C<=150, H<=300, N<=30, O<=50, F<=80, Cl<=15, Br<=10, I<=10,
P<=10, S<=15`` (``K=0, Na=0``). Explicit ``element_ranges`` and ``--f-max``
limits are respected. Count likelihoods and chemical patterns are soft ranking
inputs; no PFAS or halogen classification gate removes candidates. Formula
generation still depends on the configured element bounds and fragment/neutral-loss
database queries; a ranker cannot recover an excluded formula.

Probability and FDR interpretation
----------------------------------------

Present formulas share probability with an explicit absent-answer state.
The probabilities therefore need not sum to one across the reported formulas.
A lone weak candidate no longer becomes certain through normalization.

``estimated_fdr`` at rank N is the expected false fraction among that query's
top N formulas: one minus the sum of their calibrated probabilities divided
by N. At rank one it is a posterior error probability. Across queries, sort
top-1 calls by this error probability and average accepted values to estimate
the pooled false fraction. These estimates depend on calibration and domain
match; they are not distribution-free FDR guarantees.

Use ``engine.estimate_batch_fdr(fdr_threshold=0.05)`` after annotating the full
collection to perform this pooling. The returned ``q_values`` align with input
spectra and select the largest complete confidence prefix whose mean posterior
error is at most the threshold. Equal-confidence annotations are selected
together; spectra with no candidates have no q-value and are never selected.
``get_summary()`` and the command-line summary include ``batch_q_value`` and
``posterior_error_probability``. Command-line q-values pool all processing
batches. A q-value describes the selected collection, not the error probability
of that individual annotation. Adding or removing queries can change q-values.

Calibration for the compact models and the standard isotope-only and
mass-only compatibility modes uses a positive query-dependent temperature and
an absent-answer state. The winning formula's precursor-mass fit and observed
isotope count help adjust confidence. The positive temperature preserves the
candidate ranking. Context inputs are bounded after standardization to limit
extrapolation. Calibration is fitted on a separate formula-disjoint role.

A per-query ``estimated_fdr <= 0.05`` cutoff accepts top-1 probabilities of at
least 0.95. This is different from accepting the largest pool whose *average*
predicted error is 0.05: that pool can include less-confident individual calls.
Neither operating point provides a distribution-free FDR-control guarantee.
Validate pooled reporting, halogen-rich samples and unusual acquisition
conditions separately. Version 1.4 confidence has not been validated as
general 5% FDR control across sources; see :ref:`update-1-4`.

The ``normalized_estimated_prob`` output column is retained for compatibility.
It now preserves probability mass for an absent answer, rather than forcing
the reported candidates to sum to one. Independent legacy probabilities are
scaled down if their sum exceeds one, but weak probabilities are not inflated.

Compatibility
-------------

The unified ``v2.1`` spectral engine (``ml_v2.1.0.joblib``) handles all MS/MS
queries natively for ``1 < mz < 5000``, singly and multiply charged precursors
(``|z| >= 1``), ppm and Da tolerances, ``orbitrap`` / ``tof`` / ``fticr``
settings, multi-spectrum pooling, and ``adduct="auto"``. Standard preprocessing
uses ``max_isotope_cnt=4``, ``isotope_bin_mztol=0.02`` Da, 1% denoising, and
``top_n_per_50_da=6``.

Only MS1-only queries, precursor-mass-only queries, and explicit
``MsbuddyConfig(use_spectral=False)`` / ``--no-spectral`` runs lazily load
``ml_compatibility_v2.0.1.joblib`` (where ``use_spectral=False`` uses the
regularized compatibility rankers). Chemically equivalent adduct spellings
share the same model routing. Custom legacy model files remain supported
through ``data_files`` or ``--ml-model``.

Standard model downloads are atomic and verified against the release's
SHA-256 digest. Existing custom model files are loaded without applying the
standard asset digest. Partial ``update_config`` calls preserve unspecified
settings and retain loaded models unless their data paths change.

The original method is described in
`BUDDY <https://doi.org/10.1038/s41592-023-01850-x>`_, including the published
Supplementary Note 10 isotope simulation.
The compact spectral representation follows the large-receptive-field and
auxiliary-task approach of
`FIDDLE <https://doi.org/10.1038/s41467-025-66060-9>`_.
