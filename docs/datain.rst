Data Import
-----------

**msbuddy** provides functions to import data from `USI <https://doi.org/10.1101/2020.05.09.086066>`_ (**load_usi**) and mgf files (**load_mgf**). Custom data import can be achieved by creating :class:`msbuddy.base.MetaFeature` objects.

Built-in Data Import
====================
.. function:: load_usi (usi_list: Union[str, List[str]], adduct_list: Union[None, str, List[str]] = None)

    Read from a single USI string or a sequence of USI strings, and load the data into the ``data`` attribute of the :class:`msbuddy.Msbuddy` object. The USI string will be used as the unique identifier in `msbuddy`.

    :param usi_list: str or List[str]. A single USI string or a sequence of USI strings.
    :param adduct_list: str or List[str]. A single adduct string or a sequence of adduct strings, which will be applied to all USI strings accordingly.
    :returns: None. A list of :class:`msbuddy.base.MetaFeature` objects will be stored in the ``data`` attribute of the :class:`msbuddy.Msbuddy` object.

Example Usage:

.. code-block:: python

   from msbuddy import Msbuddy

   # instantiate a Msbuddy object
   engine = Msbuddy()

   # load a single USI
   engine.load_usi('mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036')

   # load a list of USIs
   engine.load_usi(['mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036',
                    'mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00000845027'])

   # load USIs with adducts
   engine.load_usi(usi_list=['mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00003740036',
                             'mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB00000845027'],
                   adduct_list=['[M+H]+', '[M-H2O+H]+'])


.. function:: load_mgf (mgf_file: str)

   Read a single mgf file, and load the data into the ``data`` attribute of the :class:`msbuddy.Msbuddy` object. In mgf files, the field ``TITLE``, ``FEATURE_ID``, ``SPECTRUMID`` or ``SPECTRUM_ID`` will be used as the unique identifier in `msbuddy`. Repeated MS1 or MS2 scans sharing the same identifier are automatically grouped into the same :class:`msbuddy.base.MetaFeature` (storing multiple MS/MS scans in ``ms2_spectra`` for multi-spectrum pooling). Please include one of these fields in the mgf file. See `demo mgf file <https://github.com/Philipbear/msbuddy/tree/main/demo>`_

   :param mgf_file: str. The path to the mgf file.
   :returns: None. A list of :class:`msbuddy.base.MetaFeature` objects will be stored in the ``data`` attribute of the :class:`msbuddy.Msbuddy` object.

If an adduct cannot be parsed, msbuddy logs a warning and uses ``[M+H]+`` or
``[M-H]-`` according to the ionization mode. An adduct containing an
unsupported element raises ``UnsupportedElementError`` instead. Candidate
formulas with invalid atom counts or nonpositive or nonfinite masses are
skipped with a warning.
When an adduct is omitted, the default adds or removes one proton per reported
charge, for example ``[M+2H]2+`` for charge ``2+``. Passing ``adduct="auto"``
opts into upgraded multi-adduct disambiguation in ``msbuddy 2.1`` for
``|z| == 1`` and ``|z| == 2`` precursors across common polarity-specific adducts
and dimers (combining a Stage-0 adduct head, cross-adduct Stage-3 joint
reranking, and Bayesian prevalence log-priors); the highest-ranked adduct is
written back to ``MetaFeature.adduct``. Supplying an adduct whose polarity
disagrees with ``charge`` raises a ``ValueError``; if a supplied adduct has the
same polarity but a different charge magnitude from the reported charge, msbuddy
warns and uses the adduct's charge. If an MGF spectrum supplies no polarity in
its charge, ion mode, or adduct, msbuddy warns and assumes positive mode.
Peaks with nonpositive or nonfinite intensities are ignored during processing;
an empty spectrum is treated as missing evidence for model selection.
For multiply charged precursors (``|z| >= 2``), the ``v2.1`` spectral engine
runs MS/MS annotation natively across singly and multiply charged fragments
(``1 <= |q_f| <= |z|``); legacy compatibility mode (``use_spectral=False``) and
standalone ``assign_subformula()`` restrict fragment assignment to singly
charged fragments.

Example Usage:

.. code-block:: python

   from msbuddy import Msbuddy

   # instantiate a Msbuddy object
   engine = Msbuddy()

   # load a single mgf file
   engine.load_mgf('input_file.mgf')



Custom Data Import
==================

Users can also import data from custom data sources using the :class:`msbuddy.base.MetaFeature` class and the :class:`msbuddy.base.Spectrum` class.

We first show an example of importing an MS/MS spectrum only.

.. code-block:: python

   from msbuddy import Msbuddy
   from msbuddy.base import MetaFeature, Spectrum
   import numpy as np

   # instantiate a Msbuddy object
   engine = Msbuddy()

   # create a Spectrum object
   ms2_spec = Spectrum(mz_array = np.array([100, 200, 300]),
                       int_array = np.array([1, 2, 3]))

   # create a MetaFeature object (ms2 accepts a Spectrum or a sequence of Spectra for pooling)
   metafeature = MetaFeature(identifier = 0,  # unique identifier for the MetaFeature object
                             mz = 400.00,  # precursor m/z
                             rt = None,  # retention time, can be None if not available
                             charge = 1,  # precursor charge
                             ms2 = ms2_spec)

   # add to the Msbuddy object, List[MetaFeature] is accepted
   engine.add_data([metafeature])


Note that for :class:`msbuddy.base.MetaFeature` class, the ``identifier``, ``mz`` and ``charge`` attributes are required; attributes ``rt``, ``adduct``, ``ms1`` and ``ms2`` are optional. ``ms2`` accepts either a single :class:`msbuddy.base.Spectrum` or a sequence of spectra (e.g., ``ms2=[spec1, spec2]``) for multi-spectrum pooling via ``pool_ms2_spectra``.

A more complicated example with MS1 isotope pattern, pooled MS/MS spectra, and explicit adduct or ``adduct="auto"`` is shown below:

.. code-block:: python

   from msbuddy import Msbuddy
   from msbuddy.base import MetaFeature, Spectrum
   import numpy as np

   # instantiate a Msbuddy object
   engine = Msbuddy()

   # create a Spectrum object for MS1 isotope pattern
   ms1_spec = Spectrum(mz_array = np.array([400, 401, 402]),
                       int_array = np.array([100, 20, 5]))

   # create MS/MS spectra (single Spectrum or list of Spectra for multi-spectrum pooling)
   ms2_spec_1 = Spectrum(mz_array = np.array([100, 200, 300]),
                         int_array = np.array([1, 2, 3]))
   ms2_spec_2 = Spectrum(mz_array = np.array([100, 250]),
                         int_array = np.array([2, 4]))

   # create a MetaFeature object
   metafeature = MetaFeature(identifier = 0,
                             mz = 400.00,
                             charge = 1,
                             adduct = '[M+H]+',  # or 'auto' for multi-adduct disambiguation
                             ms1 = ms1_spec,
                             ms2 = [ms2_spec_1, ms2_spec_2])

   # add to the Msbuddy object, List[MetaFeature] is accepted
   engine.add_data([metafeature])
