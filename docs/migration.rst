Upgrading (Migration Guide)
===========================

Upgrading from 2.0 to 2.1
-------------------------

**msbuddy 2.1** upgrades both the formula databases (``v1.0``) and the public-library model bundle (~50 MB automatic download on first use). Existing scripts work without modification.

Key improvements:

* **Cleaner, broader formula database (``v1.0``):** Removes invalid database entries, expands default element limits (supporting larger natural products and fluorinated compounds), and uses polarity-independent empirical fragment and neutral-loss weights.
* **Stronger accuracy & calibration:** Substantial gains across >800 Da molecules, halogenated compounds, and diverse adducts, with sharper probability calibration in the high-confidence / low-FDR region.
* **Multi-spectrum pooling & upgraded ``adduct="auto"``:** Pass multiple MS/MS scans via ``MetaFeature(..., ms2=[spec1, spec2])`` or repeated MGF scans with the same identifier, and use ``adduct="auto"`` for improved automatic adduct selection.
* **Multiply charged MS/MS:** Multiply charged MS/MS spectra now run directly on the default engine without downloading separate fallback models.

Upgrading from 1.x to 2.0
-------------------------

* **Unified CPU engine:** Replaced separate legacy models with one fast CPU bundle trained on public spectral libraries.
* **Lower-memory parallelism:** ``parallel=True`` uses a shared-memory thread pool rather than duplicating database memory across processes.
* **Batch FDR & automatic adducts:** Added ``estimate_batch_fdr()`` / ``batch_q_value`` and opt-in ``adduct="auto"``.
* **Unified TOF setting:** Use ``ms_instr="tof"`` for both QTOF and timsTOF instruments (``"qtof"`` and ``"timstof"`` remain accepted aliases).

Upgrading from 0.x to 1.0+
--------------------------

Version 1.0 introduced breaking Python API changes from 0.x:

* **Formula dictionaries:** ``read_formula()`` returns a Python dictionary instead of a NumPy array; construct formulas with ``Formula(counts)`` or ``Formula.from_string("C6H12O6")``. Replace ``form_arr_to_str`` with ``formula_to_string`` and ``enumerate_subform_arr`` with ``enumerate_subformulas``.
* **Element ranges:** Replace separate ``c_range`` / ``o_range`` arguments with a single dictionary: ``MsbuddyConfig(element_ranges={"C": (0, 40), "O": (1, 10)})``.
* **Halogens enabled by default:** ``halogen=True`` is now the default across the Python API, CLI, and mass searches. Set ``halogen=False`` or ``--no-halogen`` only when halogens are known to be absent.
* **Appending data:** ``engine.add_data()`` now appends features instead of replacing them; call ``engine.clear_data()`` first if you want to start fresh. ``load_mgf()`` and ``load_usi()`` still replace loaded data.
