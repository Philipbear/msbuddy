Configuration
=============

All settings are controlled through :class:`msbuddy.MsbuddyConfig`:

.. code-block:: python

   from msbuddy import Msbuddy, MsbuddyConfig

   msb_config = MsbuddyConfig(
       ms_instr="orbitrap",  # "orbitrap", "tof", "fticr", or None
       halogen=True,         # include F, Cl, Br, and I (default)
       parallel=False,       # set True for large datasets (>1,000 features)
       n_cpu=-1,             # -1 uses all available CPUs when parallel=True
       timeout_secs=300,     # per-query timeout in seconds
       batch_size=1000,      # features per batch (CLI default: 5000)
   )

   msb_engine = Msbuddy(msb_config)

Instrument type and mass tolerance
----------------------------------

Setting ``ms_instr`` automatically selects standard mass tolerances:

* ``"orbitrap"``: 5 ppm (MS1), 10 ppm (MS2)
* ``"tof"`` (also accepts ``"qtof"`` and ``"timstof"``): 10 ppm (MS1), 20 ppm (MS2)
* ``"fticr"``: 2 ppm (MS1), 5 ppm (MS2)

To use custom tolerances instead, leave ``ms_instr=None`` and set ``ppm``, ``ms1_tol``, and ``ms2_tol`` directly:

.. code-block:: python

   msb_config = MsbuddyConfig(ppm=True, ms1_tol=10, ms2_tol=10)

Set ``ppm=False`` if your tolerances are in Daltons (Da).

Halogens and element limits
---------------------------

**msbuddy** includes halogens (F, Cl, Br, and I) by default (``halogen=True``), so you do not need to know in advance whether an unknown compound is halogenated. Only set ``halogen=False`` (or ``--no-halogen`` on the command line) when you know halogens cannot be present:

.. code-block:: python

   msb_config = MsbuddyConfig(ms_instr="orbitrap", halogen=False)

Default inclusive element ranges cover common small molecules as well as large natural products and fluorinated compounds:

* C: ``(0, 150)``, H: ``(0, 300)``, N: ``(0, 30)``, O: ``(0, 50)``
* P: ``(0, 10)``, S: ``(0, 15)``
* F: ``(0, 80)``, Cl: ``(0, 15)``, Br: ``(0, 10)``, I: ``(0, 10)``
* K: ``(0, 0)``, Na: ``(0, 0)``

To customize specific elements, pass a dictionary to ``element_ranges`` (any omitted elements keep their defaults):

.. code-block:: python

   msb_config = MsbuddyConfig(
       ms_instr="orbitrap",
       element_ranges={"C": (0, 60), "Cl": (0, 4)},
   )

Setting a nonzero halogen upper bound requires ``halogen=True``. Note that formulas outside your configured ``element_ranges`` cannot be returned.

Parallel processing
-------------------

Set ``parallel=True`` and choose ``n_cpu`` (or ``-1`` for all cores) to process large datasets faster. The default MS/MS engine shares database memory across threads to keep RAM usage low. Wrapping script entry points in ``if __name__ == "__main__":`` is still recommended for portability.

See :class:`msbuddy.MsbuddyConfig` in :doc:`pyapi` for the full list of options.
