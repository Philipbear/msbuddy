msbuddy changelog
=================

2.1.1 (2026-12-04)
- Software-only maintenance release keeping the frozen `v1.0` databases
  (`formula_db_v1.0.msbdb`, `common_db_v1.0.msbdb`) and `ml_v2.1.0.joblib`
  model bundle completely unchanged; all default `ppm=True` single-spectrum
  predictions are bit-for-bit identical to `2.1.0`.
- Synchronize `MetaFeature.ms2_raw` with the tolerance-matched pooled spectrum
  (`_ms2_pooled`) during preprocessing for multi-spectrum features and
  multi-scan MGF groups so `ms2_processed.idx_array` and
  `ms2_raw_explanation.idx_array` always index cleanly into `ms2_raw`; read
  `_ms2_pooled` consistently in legacy compatibility spectral encoding
  (`_spectral.py`).
- Respect Dalton mass tolerances (`ppm=False`, `ms2_tol` in Da) throughout
  Stage-1 fragment isotope twins (`featurize_peaks_v21`, `featurize_peaks_v2`),
  precursor-region isotope features (`prec_iso`), and the 32-d exact-mass
  chemistry summary (`general_chemistry_summary_numba` / `build_query_meta_60`).
- Route fragmentless / precursor-only and all-nonfinite MS/MS spectra to the
  MS1/mass-only engine (`annotate_batch_ms1_v2`) rather than the MS/MS engine.
- Include neutral monovalent `Na` and `K` counts in `build_formula_features_v3`
  DBE calculation (unchanged when `Na = K = 0`).
- Honor `shortlist` `k_max`/`n_protect` metadata from v2 model bundles when
  `max_candidates` is omitted, and guard shortlist `np.argpartition` calls for
  `max_candidates <= 2` (`n_protect == 0`) or `n_protect >= k_max`.
- Reject conflicting `--no-halogen` + nonzero halogen bound CLI combinations,
  add `--na-min`/`--na-max` and `--k-min`/`--k-max` CLI flags (with legacy
  underscore aliases), correct the precursor m/z range filter message in
  `Msbuddy._annotate_formula_prepare`, and align `export.py` electron mass
  precision to `MASS_E = 0.00054858`.

2.1.0 (2026-11-29)
- Release `msbuddy v2.1.0` with updated `v1.0` databases (`formula_db_v1.0.msbdb`,
  22.97 MB; `common_db_v1.0.msbdb`, 0.12 MB) and public-only `format_version=6`
  model bundle (`ml_v2.1.0.joblib`, 27.31 MB; **50.4 MB** total default
  download, SHA-256 verified).
- Purge 83,290 DBE- and SENIOR-invalid entries from `formula_db_v1.0.msbdb`,
  align default element ceilings across API, CLI, and Nextflow to `C<=150`,
  `H<=300`, `N<=30`, `O<=50` (and `F<=80`), and expand PFAS and glycan
  formula coverage.
- Rebuild `common_db_v1.0.msbdb` as polarity-independent empirical
  `common_fragment` and `common_loss` tables with continuous log-frequency
  weights and expanded polyfluorinated/PFAS and glycan coverage.
- Enforce a strictly prior-free default annotation policy: no `prior_mode`
  parameter, halogens (`F, Cl, Br, I`) enabled by default (`halogen=True`),
  instrument-only tolerance presets (`orbitrap`, `fticr`, `tof` with
  `qtof`/`timstof` aliases), and `[M+H]+` / `[M-H]-` default when adduct is
  omitted, while upgrading explicit `adduct="auto"` with a Stage-0 adduct
  recognition head and cross-adduct joint Stage-3 reranking.
- Apply physicochemical and numerical precision upgrades: relax `O < 2*P` for
  database-backed candidates, replace mass-only `mass_exists_fast` with exact
  12-element `[lo, hi)` row matching, update `_subformula.py` to `float64` with
  `dbe < -0.5` and Top-`m` (`m=3-5`) fast `float64` fragmentation DAG
  disambiguation, and fix `% 1.0` radical DBE checks in `_fast_db.py` and
  `query.py`.
- Add ~1 Da precursor isolation-window-aware MS2 fragment isotope
  log-likelihoods (`37Cl/81Br/34S/13C`) that avoid penalizing valid candidates
  when fragment isotope peaks are absent, plus monomer-aware dimer
  (`adduct.m >= 2`) Stage-2 scoring.
- Upgrade Stage 0–4 models (public training data only): fix
  `extract_adduct_meta5` (`qm[..., 0:15]` and zeroed `BUG_query_mdef`), add
  signed + sub-mDa pairwise peak attention bias, pre-Top-64 isotope twins,
  precursor-region `[prec-0.5, prec+4.5]` summary token, distilled Stage-0 and
  Candidate×Peak / Top-8 diff Stage-3 ONNX CPU models with context-gated
  `w_nn` fusion, and port the 9-dimensional context-conditional `[ABSENT]`
  Stage-4 calibrator tuned for low-FDR / high-confidence Top-1 predictions.
- Add native `|z| >= 2` MS/MS support, multi-spectrum feature-group pooling
  (`MetaFeature(ms2=[spec1, spec2])` and same-identifier MGF scan grouping),
  extended `mz < 5000` range for `v2` models, and adduct-aware `mz_error_ppm`
  reporting in `export.py` (`formula_results.tsv`).
- Retain `ml_compatibility_v2.0.1.joblib` (3.23 MB; 53.6 MB total when
  prefetched) strictly for MS1-only, precursor-mass-only, and
  `use_spectral=False` (`--no-spectral`) modes.

2.0.1 (2026-11-26)
- Rebuild the optional MS1-only, precursor mass-only, multiply-charged, and
  `use_spectral=False` (`--no-spectral`) compatibility bundle from public
  libraries only (`ml_compatibility_v2.0.1.joblib`, **3.23 MB** / 3.08 MiB,
  SHA-256 verified), replacing the 169.8 MB `ml_compatibility_v1.3.0.joblib`
  (**52.5× smaller**; total all-functions download reduced from 209.6 MB to
  **43.1 MB**).
- Add a compiled CPU `ms1_v2` engine (`msbuddy/_ms1_v2_engine.py`) backed by
  shared-memory `FastFormulaDB` and 12-d analytical Numba MS1 isotope features
  (intensity ratios, Gaussian isotope log-likelihood, fine-structure M+1/M+2
  mass-defect shifts, and pool-relative margins) with calibrated `[ABSENT]`
  posteriors, arbitrary charge (`|z| >= 1`), ppm/Da tolerances, and opt-in
  `adduct="auto"` support for MS1-only and precursor mass-only queries.
- Replace the oversized legacy v0.3 LightGBM fallback trees (`num_leaves=1500–2000`,
  427 MB uncompressed) with compact regularized boosters (`num_leaves=31`) for
  `--no-spectral` and multiply-charged MS/MS runs while retaining full
  `format_version=2` compatibility.
- Keep the default msbuddy 2.0 MS/MS bundle (`ml_v2.0.0.joblib`, 21.43 MB) and
  `.msbdb` formula databases (18.41 MB) completely unchanged.

2.0.0 (2026-11-26)
- Release the unified `msbuddy 2.0` four-stage CPU engine (`format_version=5`,
  backward-compatible with `format_version=4`) with the public-library default
  model bundle (`ml_v2.0.0.joblib`, 21.4 MB, SHA-256 verified): 5-objective
  Exact-Mass Spectral Transformer with joint isobaric-contrastive alignment
  (`ONNX`), two-pass compiled `nogil` Numba candidate generation + batched
  `FormulaEncoderV3` shortlisting, 48-d compiled MS/MS physics (`MS1–MS2`
  internal self-recalibration, pool-IDF discriminative peak weighting,
  subformula-nesting DAG support, and heteroatom/adduct fragment balance) +
  12-d analytical MS1 isotope engine, FiLM-conditioned `PureSetRerankerV3`
  (`ONNX`) & `LightGBM` LambdaRank hybrid trained via scaffold-clustered 5-fold
  OOF stacking, and calibrated `[ABSENT]` posteriors.
- Stream the lossless `.msbdb` formula database (`formula_db_v0.4.0.msbdb`,
  18.4 MB; 39.8 MB total default download with `ml_v2.0.0.joblib`) directly into
  contiguous `int16` arrays to eliminate transient `int64` loading spikes
  (~520 MB peak RSS) and add shared-memory `ThreadPoolExecutor` multi-threading
  (`parallel=True`) without duplicating database memory across processes.
- Retain on-demand fallback to `ml_compatibility_v1.3.0.joblib` for MS1-only,
  mass-only, multiply-charged, and `use_spectral=False` queries.
- Add opt-in multi-adduct disambiguation via `adduct="auto"` with Bayesian
  adduct prevalence log-priors for positive and negative modes (default
  known-adduct behavior and probabilities are unchanged).
- Match Stage-0 stacked `[sin, cos]` Fourier peak channel ordering between
  training and ONNX inference and add regression unit tests.
- Add separate posterior error probabilities and batch q-values (`estimate_batch_fdr`)
  for top formula annotations; pool confidence across all processing chunks,
  preserve absent-answer mass, select tied probabilities together, and clarify
  that the legacy `estimated_fdr` field describes a within-spectrum candidate prefix.
- Add signed delta-formula search (`annotate_delta_mass`) and molecular-network
  annotation propagation (`annotate_network_delta`) with separate neutral/adduct
  changes, explicit charge/multimer handling, bounded de novo delta searches,
  and multi-step transformation hypotheses.
- Add benchmark and candidate-audit tools (`benchmarks/candidate_audit.py`,
  optional MassDesk search, neutral-loss tolerance experiments, and
  formula-disjoint ranker comparisons).

1.4.1 (2026-11-16)
- Unify QTOF and timsTOF as the ``tof`` instrument family, with unchanged
  10/20 ppm tolerances. The former settings remain supported aliases.
- Normalize per-feature and MGF metadata to the same TOF family and use one
  model input while retaining compatibility with existing spectral bundles.
- Update the CLI, Nextflow wrapper, documentation, and regression coverage.
- The frozen model uses its former QTOF indicator for all TOF inputs; timsTOF
  predictions can change and the original validation does not cover this change.

1.4.0 (2026-11-16)
- Ship the compact hybrid spectral scorer selected in the 1.4 research review.
  Keep the candidate policy and optional compatibility route unchanged.
- Compress the unchanged scorer and calibration losslessly into an 8.75 MB
  standard model bundle. Repack the lossless formula database into 8,192-row
  indexed blocks with standard-library LZMA, reducing it to 18.41 MB while
  preserving every formula, index and stored mass bit.
- Reduce the standard model plus database download to 27.16 MB; the large
  compatibility weights remain an optional on-demand download.
- Report the fresh accuracy results and the external confidence limitation:
  nominal 5% FDR selections are not validated across sources, particularly
  for halogen-rich MS2 data. No general 5% FDR guarantee is claimed.

1.3.0 (2026-11-15)
- Use one shared compact MS2/joint scorer with soft count likelihoods and
  precise fragment-mass evidence; reduce the default model to 9.37 MB.
- Load older evidence-mode and compatibility weights on demand; support
  explicit offline prefetch with include_compatibility and --download-compatibility.
- Introduce lossless indexed .msbdb assets: preserve all formulas, duplicates,
  indexes and mass bits while reducing the formula database to 23.0 MB.
- Retain custom legacy databases and model bundles; verify standard downloads.
- Keep halogens enabled by default and increase the default fluorine ceiling
  to 80; respect explicit bounds and halogen=False when prior knowledge applies.
- Refit coherent confidence for the wider candidate pools, including
  isotope-only and mass-only modes, with bounded observable contexts.
- Publish frozen accuracy and error-rate comparisons, including the smaller
  external PFAS MS2 limitation, and retain the 25/50 MS2/joint candidate budgets.

1.2.0 (2026-11-14)
- Add one compact CPU spectral encoder shared by MS2 and joint MS1+MS2 ranking,
  combined with formula, mass, isotope and fragment evidence.
- Add conditional probability calibration using precursor fit and observed
  isotope count, preserving explicit absent-answer probability mass.
- Accept optional instrument and collision-energy metadata in MetaFeature and
  MGF input; mask unknown units and stepped energies.
- Add timstof configuration and use_spectral / --no-spectral selection, with
  established rankers retained outside validated compact-model settings.
- Keep halogens enabled by default and retain the recommended candidate budgets.
- Use lazy CPU ONNX Runtime inference without requiring PyTorch or CUDA.
- Clarify per-query confidence cutoffs versus pooled expected-error selection.

1.1.1 (2026-11-14)
- Include F, Cl, Br and I by default in annotation and direct mass searches.
  Set halogen=False only when prior knowledge rules out halogens.
- Add --no-halogen to exclude halogens in the CLI while retaining existing
  --halogen, -halogen and -hal flags. The Nextflow wrapper defaults to -hal 1
  and accepts -hal 0 to exclude halogens.
- Clarify the default and explicit exclusion in the README, configuration,
  command-line, Python API, model and migration documentation.
- Retain the validated 1.1.0 model bundle and calibration.

1.1.0 (2026-11-14)
- Replace the four evidence-mode ranking models and add explicit element/adduct
  features, a learned candidate selector, and validated mode-specific budgets.
- Preserve missing-answer probability mass in calibrated confidence and FDR
  estimates; avoid automatic certainty for singleton candidates.
- Add max_candidates / --max-candidates and preserve other settings when
  updating engine configuration.
- Bound fragment subformula matching without large Cartesian allocations,
  preserve large raw peak indices, and retain legacy-model compatibility.
- Verify standard model downloads with SHA-256 and atomic replacement.
- Declare LightGBM as an inference dependency and expand regression coverage.

1.0.1 (2026-11-13)
- Preserve bottom-up MS/MS intensity when merging duplicate precursor-database
  candidates, so their evidence survives the pre-ranking cutoff.
- Add regression coverage for candidate merging and retention at the
  350-candidate cutoff.

1.0.0 (2026-11-05)
- Break compatibility with 0.x formula and configuration APIs: use element-count
  mappings, the new formula helpers, and ``element_ranges``; ``add_data`` appends.
- Reject unsupported elements in formulas, adducts, and element ranges.
- Improve loading and annotation performance, and add regression tests and benchmarks.
- Fix handling of empty spectra, USIs, MGF metadata, and multiply charged precursors.
- Preserve fragment-search mass precision across NumPy 1.x and 2.x.
- MGF spectra without polarity information now warn and default to positive mode.
- Move most package metadata to pyproject.toml and use one version number throughout.
- Update the maintainer contact address.

0.3.16 (2026-08-27)
- Allow configurable data directories and file names.

0.3.15 (2026-08-22)
- Bug fix for cmd line version.

0.3.13, 0.3.14 (2026-01-27)
- Update USI loading function.

0.3.12 (2025-02-13)
-  `lightgbm` is not required if only using `mass_to_formula` and `mz_to_formula` functions.

0.3.11 (2025-02-05)
-  Include 'integer_dbe' argument in `mass_to_formula` and `mz_to_formula` functions.
-  In `mass_to_formula` and `mz_to_formula` functions, only output formulas that pass SENIOR rules.

0.3.10 (2025-02-02)
-  Include 'dbe_cutoff' argument in `mass_to_formula` and `mz_to_formula` functions.

0.3.9 (2025-01-03)
- Include 'halogen' argument in `mass_to_formula` and `mz_to_formula` functions.
- Minor updates on text output.

0.3.8 (2024-10-14)
- Update mgf loader. Add more field names for adduct loading.

0.3.7 (2024-03-19)
- Update cmd line bug.

0.3.5 / 0.3.6 (2024-01-29)
- Bug fix for MS/MS preprocessing.

0.3.4 (2024-01-29)
- Update function `load_mgf`: 'FEATURE_ID' now is added as a new identifier for metabolite features.

0.3.3 (2024-01-27)
- Bug fix for candidate formula generation (pre-ranking).

0.3.2 (2024-01-24)
- timeout_decorator package seems not working on Windows, so we remove it.

0.3.0 / 0.3.1 (2024-01-22)
- Update deep learning features & models for molecular formula annotation.
Now we use a learning-to-rank model to rank the formula candidates.
- Update MS2 preprocessing: reserve top 6 peaks (user-defined) for each 50 Da window.
- Update database source: now we use the GitHub release to manage the database source.
- Update candidate formula search, FDR estimation, ML etc.

0.2.8 / 0.2.9 (2023-12-10)
- Bug fix for load_mgf (now can load metabolite features with MS1 and MS2 spectra using the same identifier).
- Update command line version.

0.2.6 / 0.2.7 (2023-12-09)
- Update base class "Adduct".

0.2.5 (2023-11-22)
- Update MsbuddyConfig class and PreprocessedMS2 class.

0.2.4 (2023-11-09, stable version)
- Bug fixes for export results in cmd line version.
- Add version control for downloaded data (loaded DBs).

0.2.3 (2023-11-05)
- Update export: pd.Dataframe 'append' deprecated.

0.2.2 (2023-10-18)
- Add new API function 'assign_subformula'.

0.2.1 (2023-10-18)
- Bug fixes for load_mgf.
- Add mgf demo file.

0.2.0 (2023-10-15)
- Update deep learning features & models for molecular formula annotation.
- Update API function 'mass_to_formula', mass errors are output as well. Formula results are sorted by mass errors.
- Add new API function 'mz_to_formula', for charged ions. Ion type (adduct form) is required.

0.1.2 (2023-10-03)
- First release of a working version on PyPI.
