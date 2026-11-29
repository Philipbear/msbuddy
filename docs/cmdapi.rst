Command-line API
================

After installing **msbuddy** (``pip install msbuddy``), you can run formula annotation directly from the terminal.

Basic examples
--------------

Annotate an MGF file from an Orbitrap instrument in parallel using 12 CPU cores:

.. code-block:: bash

   msbuddy -mgf input_file.mgf -output results -ms orbitrap -p -n_cpu 12

If multiple MS/MS scans in the MGF file share the same feature identifier, **msbuddy** automatically groups and pools them.

Annotate a single USI (for example, from a TOF/QTOF instrument):

.. code-block:: bash

   msbuddy -usi <usi_string> -output results -ms tof

Annotate a CSV file of USIs (one USI per line in the first column; optional ``usi`` header and adduct column—see `template files <https://github.com/Philipbear/msbuddy/tree/main/demo>`_):

.. code-block:: bash

   msbuddy -csv usi_list.csv -output results -ms fticr -p -n_cpu 12

.. note::
   Setting ``-ms`` (``orbitrap``, ``tof``, or ``fticr``) is strongly recommended so **msbuddy** uses the appropriate mass tolerances.

Detailed output and halogen options
-----------------------------------

By default, **msbuddy** writes a summary table (``msbuddy_result_summary.tsv``) containing the top 5 candidate formulas, per-feature error probabilities, and dataset-wide ``batch_q_value``. Add ``-d`` (or ``--details``) to also save per-feature candidate tables, fragment subformula assignments, and cleaned spectra:

.. code-block:: bash

   msbuddy -mgf input_file.mgf -output results -ms orbitrap -p -n_cpu 12 -d

Halogens (F, Cl, Br, and I) are included by default. Add ``--no-halogen`` only when you know your sample contains no halogenated compounds:

.. code-block:: bash

   msbuddy --mgf input_file.mgf --ms-instr orbitrap --no-halogen

For MGF or CSV inputs, omitting ``-output`` writes results to ``./msbuddy_output`` next to the input file. For single USI queries, ``-output`` is required.

Common options
--------------

* ``--download-data`` / ``--download-compatibility``: Pre-download databases and models into ``--data-dir`` for offline use.
* ``--common-db``, ``--formula-db``, ``--ml-model``, ``--ml-compatibility``: Use custom database or model files.
* ``--max-candidates``: Override the default limit of 80 candidates per query.
* ``--no-spectral``: Use the non-spectral fallback scorer instead of the default MS/MS engine.

Option naming
-------------

Every flag supports both legacy single-dash spellings (such as ``-mgf``, ``-n_cpu``) and standard double-dash spellings (``--mgf``, ``--n-cpu``, ``--ms-instr``, ``--batch-size``). Single-letter shortcuts (``-o``, ``-d``, ``-p``, ``-t``) work as expected.

Run ``msbuddy --help`` to see the full list of options.
