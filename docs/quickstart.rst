Quick Start
===========

Annotate an MGF file
--------------------

The quickest way to run **msbuddy** is to load an MGF file, pick your instrument type, and run formula annotation:

.. code-block:: python

   from msbuddy import Msbuddy, MsbuddyConfig

   msb_config = MsbuddyConfig(
       ms_instr="orbitrap",  # "orbitrap", "tof", "fticr", or None for custom tolerances
       halogen=True,         # search F, Cl, Br, and I by default
       timeout_secs=200,
   )

   msb_engine = Msbuddy(msb_config)
   msb_engine.load_mgf("input_file.mgf")
   msb_engine.annotate_formula()
   results = msb_engine.get_summary()

   for row in results:
       print(row["identifier"], row["formula_rank_1"], row["posterior_error_probability"])

.. note::
   Setting ``ms_instr`` (``"orbitrap"``, ``"tof"``, or ``"fticr"``) automatically applies recommended MS1 and MS2 mass tolerances and gives the best accuracy. See :doc:`config` for custom tolerances.

Understanding the summary output
--------------------------------

``get_summary()`` returns a list of dictionaries—one per feature—with these fields:

* ``identifier``: Feature or spectrum identifier.
* ``mz``: Precursor *m/z*.
* ``rt``: Retention time in seconds (if provided).
* ``adduct``: Adduct type used for annotation.
* ``formula_rank_1`` to ``formula_rank_5``: Top five predicted molecular formulas.
* ``posterior_error_probability``: Estimated probability that the top formula is wrong (lower is more confident).
* ``batch_q_value``: Estimated false discovery rate if you accept this annotation and all higher-confidence annotations in the dataset.
* ``estimated_fdr``: Within-spectrum expected error of the top candidate(s); at rank 1 this equals ``posterior_error_probability``.

See :doc:`models` for how confidence scores and batch FDR work.

Annotate from USIs
------------------

You can also load public spectra directly by their Universal Spectrum Identifiers (USIs):

.. code-block:: python

   msb_engine.load_usi([
       "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036",
       "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740037",
   ])

   # Optionally supply adducts (otherwise [M+H]+ / [M-H]- is assumed)
   msb_engine.load_usi(
       usi_list=[
           "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036",
           "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00000845027",
       ],
       adduct_list=["[M+H]+", "[M-H2O+H]+"],
   )

.. note::
   By default, **msbuddy** uses the adduct you provide, or assumes ``[M+H]+`` / ``[M-H]-`` when omitted. If the adduct is unknown, pass ``adduct="auto"`` to let **msbuddy** evaluate common adducts automatically. When LC-MS peak grouping has already determined the adduct, supplying that adduct directly is still recommended.

Running in parallel
-------------------

For large datasets (for example, more than 1,000 spectra), enable multi-CPU execution with ``parallel=True`` and ``n_cpu``:

.. code-block:: python

   if __name__ == "__main__":
       from msbuddy import Msbuddy, MsbuddyConfig

       msb_config = MsbuddyConfig(
           ms_instr="orbitrap",
           parallel=True,
           n_cpu=12,
       )
       msb_engine = Msbuddy(msb_config)
       msb_engine.load_mgf("input_file.mgf")
       msb_engine.annotate_formula()
       results = msb_engine.get_summary()

Keeping script code inside ``if __name__ == "__main__":`` ensures safe execution across operating systems.
