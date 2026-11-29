Result Export
=============

Summary results in Python
-------------------------

After running ``annotate_formula()``, call ``get_summary()`` to retrieve the top 5 candidate formulas and confidence metrics for every feature:

.. code-block:: python

   results = msb_engine.get_summary()

Each row includes ``posterior_error_probability`` (the estimated chance that this individual top-1 formula is incorrect) and ``batch_q_value`` (the estimated false discovery rate across all features accepted at or above this confidence level).

To filter your dataset at a target estimated false discovery rate (for example, 5%):

.. code-block:: python

   confidence = msb_engine.estimate_batch_fdr(fdr_threshold=0.05)
   selected = [row for row, keep in zip(results, confidence.selected) if keep]

Compute ``estimate_batch_fdr()`` once over the complete dataset you plan to report rather than separately on small chunks. Features with no candidate formulas receive no q-value and are not selected. Note that these values are calibrated model estimates rather than distribution-free statistical guarantees.

Accessing all candidates
------------------------

To inspect every ranked candidate formula, iterate over ``candidate_formula_list`` on each :class:`msbuddy.base.MetaFeature`:

.. code-block:: python

   for meta_feature in msb_engine.data:
       for rank, candidate in enumerate(meta_feature.candidate_formula_list, start=1):
           print(
               f"m/z: {meta_feature.mz}  adduct: {candidate.adduct or meta_feature.adduct}"
               f"  rank: {rank}  formula: {candidate.formula}"
               f"  prob: {candidate.normed_estimated_prob:.3f}"
               f"  PEP: {candidate.posterior_error_probability:.3f}"
           )

See :class:`msbuddy.base.MetaFeature` and :class:`msbuddy.base.CandidateFormula` in :doc:`pyapi` for all available attributes.

Command-line output files
-------------------------

When using the CLI (:doc:`cmdapi`), **msbuddy** writes ``msbuddy_result_summary.tsv`` to the output directory with columns ``identifier``, ``mz``, ``rt``, ``adduct``, ``formula_rank_1``..``formula_rank_5``, ``estimated_fdr``, ``posterior_error_probability``, and ``batch_q_value``.

Adding ``--details`` (or ``-d``) also creates a subfolder per feature containing:

* ``formula_results.tsv``: All ranked candidates with adduct-aware mass error (``mz_error_ppm``), explained MS/MS peaks, probabilities, and fragment subformula assignments.
* ``ms1_preprocessed.tsv`` and ``ms2_preprocessed.tsv``: The cleaned spectra used for scoring.
