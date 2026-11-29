.. image:: https://github.com/Philipbear/msbuddy/blob/main/logo/logo.svg?raw=true
   :alt: msbuddy logo
   :align: center

.. image:: https://img.shields.io/badge/maintainer-Shipei_Xing-blue
   :alt: Maintainer
.. image:: https://img.shields.io/pypi/v/msbuddy?color=green
   :alt: PyPI
   :target: https://pypi.org/project/msbuddy/
.. image:: https://readthedocs.org/projects/msbuddy/badge/?version=latest
   :alt: Documentation
   :target: https://msbuddy.readthedocs.io/en/latest/?badge=latest

msbuddy
=======

`msbuddy <https://github.com/Philipbear/msbuddy>`_ annotates molecular formulas for small molecules from mass spectrometry data.

**msbuddy** works with:

* precursor *m/z* alone, or with an MS1 isotope pattern
* MS/MS spectra (single scan or multiple pooled scans)
* positive or negative ionization mode

The minimum input is a precursor *m/z* and its polarity. **msbuddy** combines bottom-up MS/MS fragmentation analysis, machine-learning ranking, and calibrated confidence scoring—all on standard CPUs without a GPU.

Source code is hosted on `GitHub <https://github.com/Philipbear/msbuddy>`_.

.. toctree::
   :caption: Contents
   :maxdepth: 1

   install
   quickstart
   config
   datain
   dataout
   cmdapi
   pyapi
   models
   migration
   updates
   development
   contact

Citation
--------

When using **msbuddy**, please cite:

* S. Xing et al. `BUDDY: molecular formula discovery via bottom-up MS/MS interrogation <https://doi.org/10.1038/s41592-023-01850-x>`_. *Nature Methods* **20**, 881–890 (2023).

Contact
-------

Shipei Xing: sxing@fudan.edu.cn

License
-------

**msbuddy** is licensed under the Apache License 2.0.
