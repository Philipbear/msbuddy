Delta-mass annotation
=====================

In molecular networking, two connected spectra often differ by a small chemical transformation (such as oxidation ``+O`` or methylation ``+CH2``) or an adduct swap (such as ``-H+Na``). **msbuddy** provides two standalone utilities for interpreting these mass differences without downloading any model or formula database:

* ``annotate_delta_mass`` finds candidate elemental changes (``target - source``) matching a signed mass difference.
* ``annotate_network_delta`` takes the precursor *m/z* values and adducts of two network nodes, separates the adduct difference from the neutral molecular difference, and optionally propagates a known formula from source to target.

.. note::
   These functions enumerate mathematically possible elemental differences and suggest common chemical explanations. They do not confirm a reaction or biological relationship, and their candidate rankings are heuristic—not calibrated probabilities or FDR estimates.

Annotating a mass difference
----------------------------

.. code-block:: python

   from msbuddy import DeltaFormula, annotate_delta_mass

   exchange = DeltaFormula({"H": -1, "Na": 1})
   print(str(exchange))                 # -H+Na
   print(exchange.mass)                 # 21.98194424977 Da

   matches = annotate_delta_mass(21.98194425, tolerance=0.001)
   print(matches[0].formula)            # -H+Na
   print(matches[0].delta.composition)  # {'H': -1, 'Na': 1}
   print(matches[0].hypotheses)         # possible adduct exchange

Unlike a molecular ``Formula``, a ``DeltaFormula`` allows negative atom counts, negative masses, or zero (``"0"``). ``DeltaFormula.from_string("-H2O+O")`` simplifies signed terms automatically (giving ``"-H2"``).

The input to ``annotate_delta_mass`` is an atomic mass difference in Da (for two ions with the same charge, ``abs(charge) * (target_mz - source_mz)``). When two nodes have different adducts, charges, or multimer states, use ``annotate_network_delta`` instead.

Propagating from a known formula
--------------------------------

If you already know the source molecule's neutral formula, pass ``source_formula`` so **msbuddy** rejects changes that would remove more atoms than the source contains and computes each candidate's ``target_formula``:

.. code-block:: python

   from msbuddy import annotate_delta_mass

   matches = annotate_delta_mass(
       15.99491462,
       tolerance=0.001,
       source_formula="C10H16O2",
   )
   print(matches[0].formula)         # +O
   print(matches[0].target_formula)  # C10H16O3

Separating adduct swaps from molecular changes
----------------------------------------------

``annotate_network_delta`` converts each node's precursor *m/z* and adduct to its neutral mass, then reports both the neutral molecular difference and the adduct change (``adduct_delta``):

.. code-block:: python

   from msbuddy import annotate_network_delta

   edge = annotate_network_delta(
       source_mz=181.0706645565,
       target_mz=203.0526088063,
       source_adduct="[M+H]+",
       target_adduct="[M+Na]+",
       source_formula="C6H12O6",
       mz_tolerance=5,
       ppm=True,
   )
   best = edge[0]
   print(best.formula)          # 0 (no neutral molecular change)
   print(best.target_formula)   # C6H12O6
   print(str(edge.adduct_delta))  # -H+Na
   print(str(best.ion_delta))     # -H+Na

This handles different charges, opposite polarities, multimers (such as ``[2M+H]+``), water losses (``[M+H-H2O]+``), and radical ions (``[M]+``). Tolerance bounds from both precursors are combined conservatively; if ``source_formula`` is incompatible with ``source_mz``, a ``ValueError`` is raised. Possible ``13C`` isotope offsets are flagged separately in ``result.phenomena`` instead of being forced into elemental differences.

Search bounds and presets
-------------------------

Search is exhaustive within the configured element-change bounds:

.. list-table:: Default per-element net change limits
   :header-rows: 1
   :widths: 30 30

   * - Element
     - Inclusive range
   * - C
     - -6 to +6
   * - H
     - -18 to +18
   * - N
     - -3 to +3
   * - O
     - -6 to +6
   * - S
     - -2 to +2
   * - F
     - -12 to +12
   * - P, Cl, Br, I, Na, K
     - -1 to +1

Defaults also cap total changed atoms at ``max_changed_atoms=24`` and changed element types at ``max_changed_elements=4``. For larger multi-step transformations when you have a known ``source_formula``, pass ``preset="broad"`` (up to 40 changed atoms and 6 element types):

.. code-block:: python

   edge = annotate_network_delta(
       source_mz, target_mz, source_adduct, target_adduct,
       source_formula=known_source_formula,
       preset="broad",
   )

You can inspect ``DEFAULT_DELTA_RANGES`` and ``BROAD_DELTA_RANGES`` in ``msbuddy.delta`` or override limits with ``element_ranges``, ``max_changed_atoms``, and ``max_changed_elements``. If a search exceeds safety limits (``max_candidates=10_000`` or ``max_half_states=2_000_000``), **msbuddy** raises ``DeltaSearchSpaceError`` rather than silently truncating results.

Transformation explanations, ranking, and export
------------------------------------------------

Built-in hypotheses label common single- and multi-step net changes (``max_steps=2`` by default, configurable from 0 to 3), including oxidation, hydrogenation, methylation, hydration, acetylation, glucuronidation, sulfation, phosphorylation, glycosylation, halogen exchange, and common adduct swaps. You can also pass your own list of ``DeltaTransformation`` rules via ``transformations=...``.

By default (``ranking="rules"``), candidates are ordered by zero change first, then shortest named explanation, fewer changed atoms, and smaller mass error. When a ``source_formula`` is provided to ``annotate_network_delta``, an optional ``ranking="balanced"`` heuristic is also available. Always inspect multiple top candidates rather than treating rank 1 as certain.

To save results as plain JSON:

.. code-block:: python

   import json

   payload = edge.to_dict()
   print(json.dumps(payload, allow_nan=False))
