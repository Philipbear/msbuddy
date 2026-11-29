Models and Confidence
=====================

How msbuddy scores formulas
---------------------------

**msbuddy 2.1** runs a lightweight CPU pipeline trained strictly on public spectral libraries (~50 MB automatic download on first use; no GPU required):

1. **Spectral encoding:** A neural spectral encoder reads the MS/MS peaks, mass differences, and isotope clues to estimate likely elemental composition and chemical properties.
2. **Database search & MS/MS physics:** **msbuddy** searches the clean ``v1.0`` formula database (~4.19 million valid formulas) and scores candidate formulas against MS/MS fragment subformulas, neutral losses, fragment isotope patterns (designed so ~1 Da quadrupole isolation windows never penalize valid formulas when fragment isotopes are missing), dimer fragmentation, and MS1 isotope patterns when provided.
3. **Hybrid ranking & calibration:** A combined neural and gradient-boosted tree ranker orders the top candidate formulas, and a probability calibrator converts scores into well-calibrated confidence estimates tailored for high-confidence / low-FDR filtering.

**msbuddy** uses no biological or database prevalence priors—only your instrument mass tolerances and chemical/spectral evidence. Halogens (F, Cl, Br, and I) are always enabled by default (``halogen=True``).

MS1-only, precursor-mass-only, and ``--no-spectral`` runs automatically download a compact 3.2 MB fallback model bundle on demand. See :ref:`update-2-1` for release details and :doc:`database_format` if you want technical details on the ``.msbdb`` database files.

Automatic adduct selection (``adduct="auto"``)
----------------------------------------------

By default, **msbuddy** uses the adduct you supply (or assumes ``[M+H]+`` / ``[M-H]-`` when omitted). When the polarity is known but the adduct is uncertain, pass ``adduct="auto"`` to score common adducts jointly:

* **Positive mode:** ``[M+H]+``, ``[M+Na]+``, ``[M+NH4]+``, ``[M+K]+``, ``[M-H2O+H]+``, ``[2M+H]+``, ``[2M+Na]+`` (and common doubly charged adducts for 2+ ions).
* **Negative mode:** ``[M-H]-``, ``[M+Cl]-``, ``[M+CH2O2-H]-``, ``[M+C2H4O2-H]-``, ``[2M-H]-`` (and common doubly charged adducts for 2- ions).

**msbuddy** combines spectral adduct recognition, cross-adduct candidate reranking, and adduct prevalence priors, then writes the winning adduct back to ``MetaFeature.adduct``. Known-adduct queries never apply adduct priors.

Confidence scores and batch FDR
-------------------------------

Calibrated probabilities in **msbuddy** reserve probability mass for an **absent answer** (the case where the true formula is not among the candidate list). Because of this, candidate probabilities do not have to sum to 1, and a lone poor-fitting candidate will not receive an artificially high confidence score.

Two complementary metrics are reported:

* **Per-feature error probability (``posterior_error_probability``):** One minus the calibrated top-1 probability. Filtering at ``posterior_error_probability <= 0.05`` keeps only individual calls with at least 95% predicted accuracy.
* **Dataset-wide q-value (``batch_q_value``):** Computed by ``engine.estimate_batch_fdr(fdr_threshold=0.05)`` (and automatically in CLI summaries). It ranks all top-1 calls by confidence and finds the largest prefix whose *average* predicted error is at most your chosen threshold (for example, 5%).

Because a batch q-value averages error across a group of spectra, adding or removing spectra can change individual q-values. Always treat both metrics as model-based estimates rather than distribution-free statistical guarantees, and validate thresholds on unusual sample types or instruments.

Optional acquisition metadata
-----------------------------

``MsbuddyConfig(ms_instr=...)`` sets mass tolerances for ``"orbitrap"``, ``"tof"`` (``"qtof"`` and ``"timstof"`` are aliases), and ``"fticr"``. For mixed datasets, you can also attach per-feature metadata via ``MetaFeature(instrument=..., collision_energy=..., collision_energy_unit=...)`` without changing the engine's mass tolerances.

Collision energy units must be stated explicitly (for example, ``"30 nce"``, ``"20 eV"``, or a number with ``collision_energy_unit="nce"`` or ``"ev"``). Missing or stepped energies are handled gracefully.

Candidate limits and custom models
----------------------------------

By default, **msbuddy** keeps up to 80 candidates per query; override this with ``MsbuddyConfig(max_candidates=...)`` or ``--max-candidates``. Standard downloads are verified automatically by SHA-256 checksum. Custom databases and model files remain supported via ``data_files`` or ``--ml-model``.

References
----------

* Original BUDDY method: `Xing et al., Nature Methods (2023) <https://doi.org/10.1038/s41592-023-01850-x>`_.
* Spectral representation inspiration: `FIDDLE, Nature Communications (2025) <https://doi.org/10.1038/s41467-025-66060-9>`_.
