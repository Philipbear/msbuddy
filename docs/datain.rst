Data Import
===========

**msbuddy** can load spectra from `USIs <https://doi.org/10.1101/2020.05.09.086066>`_ (``load_usi``), MGF files (``load_mgf``), or custom Python objects (:class:`msbuddy.base.MetaFeature` and :class:`msbuddy.base.Spectrum`).

Loading USIs
------------

.. function:: load_usi(usi_list: Union[str, List[str]], adduct_list: Union[None, str, List[str]] = None)

   Load one or more USI strings into ``engine.data`` (replacing any previously loaded data). Each USI becomes the feature's ``identifier``.

   :param usi_list: Single USI string or list of USI strings.
   :param adduct_list: Optional single adduct string or list of adduct strings matching ``usi_list``.
   :returns: None.

.. code-block:: python

   from msbuddy import Msbuddy

   engine = Msbuddy()

   # Single USI
   engine.load_usi("mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036")

   # Multiple USIs with explicit adducts
   engine.load_usi(
       usi_list=[
           "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036",
           "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00000845027",
       ],
       adduct_list=["[M+H]+", "[M-H2O+H]+"],
   )

GNPS library records can report an unsigned charge. For negative ions, supply
the matching adduct (e.g. ``[M-H]-``) in ``adduct_list`` or the second CSV column.
If the reported charge is positive and the adduct is omitted or set to ``auto``,
**msbuddy** assumes positive polarity and logs a warning.

Loading MGF files
-----------------

.. function:: load_mgf(mgf_file: str)

   Load spectra from an MGF file into ``engine.data`` (replacing any previously loaded data). The feature identifier is read from ``TITLE``, ``FEATURE_ID``, ``SPECTRUMID``, or ``SPECTRUM_ID``. If multiple MS/MS scans share the same identifier (for example, different collision energies of the same precursor), **msbuddy** automatically groups and pools them. See the `demo MGF file <https://github.com/Philipbear/msbuddy/tree/main/demo>`_.

   :param mgf_file: Path to the MGF file.
   :returns: None.

.. code-block:: python

   from msbuddy import Msbuddy

   engine = Msbuddy()
   engine.load_mgf("input_file.mgf")

Adduct and input handling
-------------------------

* **Default adducts:** If no adduct is specified, **msbuddy** assumes protonation/deprotonation (``[M+H]+`` in positive mode, ``[M-H]-`` in negative mode, or the corresponding multiply protonated/deprotonated form for multiply charged ions).
* **Automatic adduct selection:** Pass ``adduct="auto"`` when the adduct is unknown to let **msbuddy** compare common adducts and dimers automatically. The top-ranked adduct is saved back to ``MetaFeature.adduct``.
* **Validation:** If a supplied adduct's polarity disagrees with ``charge``, **msbuddy** raises a ``ValueError``. Unparseable adduct strings trigger a warning and fall back to the default adduct; unsupported elements raise ``UnsupportedElementError``. Nonpositive or nonfinite peak intensities are ignored automatically.

Custom Python input
-------------------

To pass spectra directly from Python, create :class:`msbuddy.base.MetaFeature` objects (requiring ``identifier``, ``mz``, and ``charge``; ``rt``, ``adduct``, ``ms1``, and ``ms2`` are optional) and append them with ``add_data()``:

.. code-block:: python

   import numpy as np
   from msbuddy import MetaFeature, Msbuddy, Spectrum

   engine = Msbuddy()

   ms1_spec = Spectrum(
       mz_array=np.array([181.0707, 182.0741]),
       int_array=np.array([100.0, 6.7]),
   )
   ms2_spec = Spectrum(
       mz_array=np.array([109.0284, 127.0390, 145.0495, 163.0601]),
       int_array=np.array([30.0, 60.0, 100.0, 80.0]),
   )

   feature = MetaFeature(
       identifier="feature_1",
       mz=181.0707,
       charge=1,
       adduct="[M+H]+",  # or "auto"
       ms1=ms1_spec,
       ms2=ms2_spec,     # also accepts a list of Spectrum objects to pool scans
   )

   engine.add_data([feature])
