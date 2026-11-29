Python API
==========

If you are upgrading from 0.x, see :doc:`migration` for API changes introduced in 1.0. Molecular formula compositions are represented as plain Python dictionaries mapping element symbols to nonnegative integer counts.

Formula utilities
-----------------

For mass-difference and molecular-networking utilities, see :doc:`delta`.

.. function:: read_formula(formula: str)

   Parse a molecular formula string into an element-count dictionary. Supports parentheses, multipliers, and dot-separated components. Invalid syntax raises ``ValueError`` and unsupported elements raise ``UnsupportedElementError``.

   :returns: Dictionary of nonzero element counts.

.. function:: formula_to_string(composition: Mapping[str, int])

   Format an element-count dictionary as a standard formula string.

.. function:: enumerate_subformulas(composition: Mapping[str, int])

   Return a lazy iterator over all subformulas of ``composition`` (including the empty composition). Because the number of subformulas grows rapidly with atom count, use ``itertools.islice`` when inspecting a sample.

.. code-block:: python

   from itertools import islice
   from msbuddy import Formula, enumerate_subformulas, formula_to_string, read_formula

   counts = read_formula("C6H12O6")
   formula = Formula(counts)  # or Formula.from_string("C6H12O6")
   print(formula.composition, formula.mass, formula_to_string(counts))
   print(list(islice(enumerate_subformulas(counts), 5)))

Supported element symbols (``SUPPORTED_ELEMENTS``) are C, H, Br, Cl, F, I, K, N, Na, O, P, and S, with nonnegative integer counts up to 32,767.

.. function:: assign_subformula(ms2_mz, precursor_formula, adduct, ms2_tol=10, ppm=True, dbe_cutoff=0.0, allow_low_op=None)

   Assign fragment formulas to an MS/MS peak list given a precursor formula and adduct. Considers both even-electron and radical fragments and filters by chemical rules.

   :param ms2_mz: Sequence of fragment *m/z* values.
   :param precursor_formula: Neutral formula string or element-count mapping.
   :param adduct: Adduct string, such as ``"[M+H]+"``.
   :param ms2_tol: Fragment *m/z* tolerance (default: 10 ppm).
   :param ppm: If ``True``, tolerance is in ppm; if ``False``, in Da.
   :param dbe_cutoff: Minimum double bond equivalent.
   :param allow_low_op: Optional override for relaxing the ``O < 2 * P`` rule (default ``None`` relaxes automatically for database-backed precursors).
   :returns: List of :class:`msbuddy.utils.SubformulaResult` objects.

.. code-block:: python

   from msbuddy import assign_subformula

   matches = assign_subformula(
       [107.05, 149.02],
       {"C": 15, "H": 16, "O": 5},
       "[M+H]+",
       ms2_tol=0.02,
       ppm=False,
   )
   for peak in matches:
       print(peak.peak_index, [match.formula for match in peak.formulas])

Mass search functions
---------------------

Direct database searches include halogens (F, Cl, Br, I) by default; pass ``halogen=False`` only when halogens can be excluded.

.. function:: mass_to_formula(mass: float, mass_tol: float = 10, ppm: bool = True, halogen: bool = True, dbe_cutoff: float = 0.0, integer_dbe: bool = True)

   Search the formula database for neutral formulas matching ``mass``, sorted by absolute mass error.

   :param mass: Target neutral monoisotopic mass.
   :param mass_tol: Mass tolerance (default: 10 ppm).
   :param ppm: Use ppm if ``True``, Da if ``False``.
   :param halogen: Include F, Cl, Br, and I (default: ``True``).
   :param dbe_cutoff: Minimum DBE (default: 0.0).
   :param integer_dbe: Require integer DBE values (default: ``True``).
   :returns: List of :class:`msbuddy.utils.FormulaResult` objects.

.. code-block:: python

   from msbuddy import Msbuddy

   engine = Msbuddy()
   formula_list = engine.mass_to_formula(300.0000, mass_tol=10, ppm=True)
   for f in formula_list:
       print(f.formula, f.mass_error, f.mass_error_ppm)

.. function:: mz_to_formula(mz: float, adduct: str, mz_tol: float = 10, ppm: bool = True, halogen: bool = True, dbe_cutoff: float = 0.0, integer_dbe: bool = True)

   Search the formula database for formulas matching precursor ``mz`` and ``adduct``, sorted by absolute mass error.

   :param mz: Target precursor *m/z*.
   :param adduct: Adduct string, such as ``"[M+H]+"`` or ``"[M-H]-"``.
   :param mz_tol: *m/z* tolerance (default: 10 ppm).
   :param ppm: Use ppm if ``True``, Da if ``False``.
   :param halogen: Include F, Cl, Br, and I (default: ``True``).
   :param dbe_cutoff: Minimum DBE (default: 0.0).
   :param integer_dbe: Require integer DBE values (default: ``True``).
   :returns: List of :class:`msbuddy.utils.FormulaResult` objects.

.. code-block:: python

   from msbuddy import Msbuddy

   engine = Msbuddy()
   formula_list = engine.mz_to_formula(300.0000, "[M+H]+", mz_tol=10, ppm=True)
   for f in formula_list:
       print(f.formula, f.mass_error, f.mass_error_ppm)

Core classes
------------

.. class:: msbuddy.Msbuddy(config: Union[MsbuddyConfig, None] = None)

   Main formula annotation engine. Each instance maintains its own configuration and loaded data.

   :param config: Optional :class:`msbuddy.MsbuddyConfig` instance.

   .. attribute:: config

      Current :class:`msbuddy.MsbuddyConfig`.

   .. attribute:: data

      List of loaded :class:`msbuddy.base.MetaFeature` objects.

   .. method:: update_config(**kwargs)

      Update selected configuration options while keeping the rest unchanged. Databases and models reload only if ``data_dir`` or ``data_files`` changes.

   .. method:: load_usi(usi_list: Union[str, List[str]], adduct_list: Union[None, str, List[str]] = None)

      Load one or more USIs, replacing any currently loaded data.

   .. method:: load_mgf(mgf_file: str)

      Load an MGF file, replacing any currently loaded data. Repeated scans sharing an identifier are pooled automatically.

   .. method:: add_data(data)

      Append a :class:`msbuddy.base.MetaFeature` or iterable of features to ``engine.data``.

   .. method:: clear_data()

      Clear all loaded features from ``engine.data``.

   .. method:: annotate_formula()

      Run formula annotation on all loaded features, populating each feature's ``candidate_formula_list``.

   .. method:: get_summary()

      Return a list of summary dictionaries (one per feature) containing the top 5 formulas and confidence metrics.

   .. method:: estimate_batch_fdr(fdr_threshold=0.05)

      Compute dataset-wide ``q_values`` and ``selected`` flags from the calibrated top-1 probabilities of all annotated features. Returns a ``BatchFDRResult``. Call after ``annotate_formula()``.

      A standalone ``msbuddy.estimate_batch_fdr(probabilities, fdr_threshold=0.05)`` helper is also available.

.. code-block:: python

   from msbuddy import Msbuddy

   engine = Msbuddy()
   engine.load_mgf("demo.mgf")
   engine.update_config(ms_instr="fticr", timeout_secs=100)
   engine.annotate_formula()
   summary = engine.get_summary()

.. class:: msbuddy.MsbuddyConfig(ms_instr=None, ppm=True, ms1_tol=5, ms2_tol=10, halogen=True, parallel=False, n_cpu=-1, timeout_secs=300, batch_size=1000, element_ranges=None, isotope_bin_mztol=0.02, max_isotope_cnt=4, rel_int_denoise_cutoff=0.01, top_n_per_50_da=6, data_dir=None, data_files=None, max_candidates=None, use_spectral=True)

   Configuration container for :class:`msbuddy.Msbuddy`.

   :param ms_instr: Instrument type: ``"orbitrap"``, ``"tof"`` (aliases: ``"qtof"``, ``"timstof"``), ``"fticr"``, or ``None`` for custom tolerances.
   :param ppm: Use ppm tolerances if ``True``, Da if ``False`` (default: ``True``).
   :param ms1_tol: MS1 mass tolerance (default: 5 ppm).
   :param ms2_tol: MS2 mass tolerance (default: 10 ppm).
   :param halogen: Search F, Cl, Br, and I (default: ``True``).
   :param parallel: Enable multi-CPU execution (default: ``False``).
   :param n_cpu: Number of CPUs when ``parallel=True`` (``-1`` uses all available CPUs).
   :param timeout_secs: Per-query timeout in seconds (default: 300).
   :param batch_size: Features processed per batch (default: 1000).
   :param element_ranges: Optional dictionary of inclusive ``(min, max)`` atom-count limits per element.
   :param isotope_bin_mztol: MS1 isotope peak binning window in Da (default: 0.02).
   :param max_isotope_cnt: Maximum number of MS1 isotope peaks to extract (default: 4).
   :param rel_int_denoise_cutoff: Relative intensity cutoff for MS/MS denoising (default: 0.01).
   :param top_n_per_50_da: Maximum MS/MS fragments kept per 50 Da window (default: 6).
   :param data_dir: Optional directory for database and model files.
   :param data_files: Optional mapping of custom filenames/paths for ``common_db``, ``formula_db``, ``ml_model``, and ``ml_compatibility``.
   :param max_candidates: Maximum candidates retained per query (default ``None`` uses 80).
   :param use_spectral: Use the default MS/MS spectral engine (default: ``True``); set ``False`` for compatibility fallback mode.

.. code-block:: python

   from msbuddy import Msbuddy, MsbuddyConfig

   msb_config = MsbuddyConfig(
       ms_instr="orbitrap",
       element_ranges={"C": (0, 40), "Cl": (0, 2)},
       timeout_secs=100,
   )
   msb_engine = Msbuddy(msb_config)

.. class:: msbuddy.base.Spectrum(mz_array, int_array)

   Represents a mass spectrum with matching *m/z* and intensity NumPy arrays.

   :param mz_array: NumPy array of *m/z* values.
   :param int_array: NumPy array of intensity values.

   .. attribute:: mz_array

      NumPy array of *m/z* values.

   .. attribute:: int_array

      NumPy array of intensity values.

.. class:: msbuddy.base.Formula(composition, charge=0, mass=None, isotope=0)

   Represents a molecular formula.

   :param composition: Element-count dictionary with nonnegative integer values.
   :param charge: Formal charge (default: 0).
   :param mass: Optional precomputed exact mass.
   :param isotope: Isotopologue offset (0 for M+0, 1 for M+1, etc.).

   .. classmethod:: from_string(formula, charge=0)

      Create a ``Formula`` from a formula string.

   .. attribute:: composition

      Dictionary of nonzero element counts.

   .. attribute:: charge

      Integer charge.

   .. attribute:: mass

      Exact monoisotopic mass.

   .. attribute:: isotope

      Isotopologue index.

   .. attribute:: dbe

      Double bond equivalent (DBE).

.. class:: msbuddy.base.Adduct(string: Union[str, None], pos_mode: bool, report_invalid: bool = False)

   Represents an ion adduct.

   :param string: Adduct string (defaults to ``[M+H]+`` or ``[M-H]-`` when ``None``).
   :param pos_mode: ``True`` for positive mode, ``False`` for negative mode.
   :param report_invalid: Raise an error on unparseable adducts if ``True`` (otherwise falls back to the default adduct).

   .. attribute:: string

      Adduct string.

   .. attribute:: pos_mode

      Ionization polarity flag.

   .. attribute:: charge

      Signed ion charge.

   .. attribute:: m

      Multimer count (1 for monomers such as ``[M+H]+``, 2 for dimers such as ``[2M+H]+``).

   .. attribute:: net_formula

      :class:`msbuddy.base.Formula` representing the net elemental change added to ``m`` neutral molecules.

.. class:: msbuddy.base.ProcessedMS1(mz: float, raw_spec: Spectrum, charge: int, mz_tol: float, ppm: bool, isotope_bin_mztol: float, max_isotope_cnt: int)

   Extracted MS1 isotopic pattern for a precursor ion.

   .. attribute:: mz_tol

      MS1 tolerance used during extraction.

   .. attribute:: ppm

      Whether ``mz_tol`` is in ppm.

   .. attribute:: idx_array

      Indices of selected peaks in the raw spectrum.

   .. attribute:: mz_array

      *m/z* values of selected isotope peaks.

   .. attribute:: int_array

      Intensities of selected isotope peaks.

.. class:: msbuddy.base.ProcessedMS2(mz: float, raw_spec: Spectrum, mz_tol: float, ppm: bool, rel_int_denoise_cutoff: float, top_n_per_50_da: int, charge: int = 1)

   Preprocessed MS/MS spectrum (precursor removed, denoised, and windowed).

   .. attribute:: mz_tol

      MS2 tolerance.

   .. attribute:: ppm

      Whether ``mz_tol`` is in ppm.

   .. attribute:: idx_array

      Indices of retained peaks in the raw spectrum.

   .. attribute:: mz_array

      *m/z* values of retained fragments.

   .. attribute:: int_array

      Intensities of retained fragments.

   .. method:: normalize_intensity(method: str)

      Normalize intensities using ``"sum"`` or ``"max"``.

.. class:: msbuddy.base.MS2Explanation(idx_array, explanation_list: List[Union[Formula, None]])

   Fragment subformula assignments for a candidate formula.

   .. attribute:: idx_array

      Indices of explained fragment peaks.

   .. attribute:: explanation_list

      List of assigned :class:`msbuddy.base.Formula` objects (or ``None`` for unexplained peaks).

.. class:: msbuddy.base.CandidateFormula(formula: Formula, charged_formula: Union[Formula, None] = None, mz_error: Union[float, None] = None, exp_ms2_sum_int: Union[float, None] = None, ms2_raw_explanation: Union[MS2Explanation, None] = None, db_existed: bool = False, optimal_formula: bool = False, ms2_refined_explanation: Union[MS2Explanation, None] = None)

   A single ranked candidate formula for a feature.

   .. attribute:: formula

      Neutral :class:`msbuddy.base.Formula`.

   .. attribute:: charged_formula

      Charged ion :class:`msbuddy.base.Formula`.

   .. attribute:: mz_error

      Precursor *m/z* error (ppm or Da, matching config).

   .. attribute:: exp_ms2_sum_int

      Summed intensity of explained MS/MS peaks.

   .. attribute:: db_existed

      Whether the neutral formula is present in the formula database.

   .. attribute:: adduct

      :class:`msbuddy.base.Adduct` associated with this candidate.

   .. attribute:: ms1_isotope_similarity

      Similarity between theoretical and observed MS1 isotope patterns.

   .. attribute:: ms2_raw_explanation

      :class:`msbuddy.base.MS2Explanation` for this candidate.

   .. attribute:: estimated_prob

      Raw model-estimated formula probability.

   .. attribute:: normed_estimated_prob

      Calibrated formula probability (retaining probability mass for an absent answer).

   .. attribute:: posterior_error_probability

      Estimated error probability (``1 - normed_estimated_prob``).

   .. attribute:: estimated_fdr

      Within-spectrum expected false fraction through this rank (equals ``posterior_error_probability`` at rank 1).

.. function:: msbuddy.base.pool_ms2_spectra(spectra: Sequence[Spectrum], ppm: bool = True, ms2_tol: float = 10.0)

   Merge multiple MS/MS :class:`msbuddy.base.Spectrum` objects into a single centroided spectrum by intensity-weighted *m/z* averaging and summed intensities within ``ms2_tol``.

   :returns: Merged :class:`msbuddy.base.Spectrum` or ``None``.

.. class:: msbuddy.base.MetaFeature(identifier: Union[str, int], mz: float, charge: int, rt: Union[float, None] = None, adduct: Union[str, None] = None, ms1: Union[Spectrum, None] = None, ms2: Union[Spectrum, Sequence[Spectrum], None] = None, instrument=None, collision_energy=None, collision_energy_unit=None)

   Represents a metabolic feature and its spectra.

   :param identifier: Unique feature identifier.
   :param mz: Precursor *m/z*.
   :param charge: Signed precursor charge (for example, ``1``, ``-1``, ``2``).
   :param rt: Optional retention time in seconds.
   :param adduct: Optional adduct string (defaults to ``[M+H]+`` / ``[M-H]-``, or pass ``"auto"``).
   :param ms1: Optional MS1 :class:`msbuddy.base.Spectrum`.
   :param ms2: Optional MS/MS :class:`msbuddy.base.Spectrum` or list of spectra to pool.
   :param instrument: Optional per-feature instrument family (``"orbitrap"`` or ``"tof"``).
   :param collision_energy: Optional energy string with units (e.g., ``"20 eV"``, ``"30 nce"``) or numeric value with ``collision_energy_unit``.
   :param collision_energy_unit: ``"ev"`` or ``"nce"`` when ``collision_energy`` is numeric.

   .. attribute:: identifier

      Feature identifier.

   .. attribute:: mz

      Precursor *m/z*.

   .. attribute:: charge

      Signed precursor charge.

   .. attribute:: rt

      Retention time in seconds.

   .. attribute:: adduct

      :class:`msbuddy.base.Adduct` object.

   .. attribute:: ms1_raw

      Raw MS1 :class:`msbuddy.base.Spectrum`.

   .. attribute:: ms2_raw

      Raw (or pooled) MS/MS :class:`msbuddy.base.Spectrum`.

   .. attribute:: ms2_spectra

      List of input MS/MS :class:`msbuddy.base.Spectrum` objects when multiple scans are provided.

   .. attribute:: ms1_processed

      :class:`msbuddy.base.ProcessedMS1` object.

   .. attribute:: ms2_processed

      :class:`msbuddy.base.ProcessedMS2` object.

   .. attribute:: candidate_formula_list

      Ranked list of :class:`msbuddy.base.CandidateFormula` objects after annotation.

.. class:: msbuddy.utils.FormulaResult(formula: str, mass: float, t_mass: float)

   Result item returned by mass search and subformula assignment functions.

   .. attribute:: formula

      Molecular formula string.

   .. attribute:: mass

      Calculated mass or *m/z*.

   .. attribute:: target_mass

      Query mass or *m/z*.

   .. attribute:: mass_error

      Mass error in Da.

   .. attribute:: mass_error_ppm

      Mass error in ppm.

.. class:: msbuddy.utils.SubformulaResult(idx: int, subform_list: List[FormulaResult])

   Fragment subformula matches for one MS/MS peak.

   .. attribute:: peak_index

      Index of the peak in the input *m/z* list.

   .. attribute:: formulas

      List of matching :class:`msbuddy.utils.FormulaResult` objects.

   .. attribute:: idx

      Alias of ``peak_index``.

   .. attribute:: subform_list

      Alias of ``formulas``.

Additional utilities
--------------------

.. toctree::
   :maxdepth: 1

   delta
