msbuddy
=======

.. image:: https://img.shields.io/badge/maintainer-Shipei_Xing-blue
   :alt: Maintainer
.. image:: https://img.shields.io/pypi/v/msbuddy?color=green
   :alt: PyPI
   :target: https://pypi.org/project/msbuddy/
.. image:: https://readthedocs.org/projects/msbuddy/badge/?version=latest
   :alt: docs
   :target: https://msbuddy.readthedocs.io/en/latest/?badge=latest

`msbuddy <https://github.com/Philipbear/msbuddy>`_ is developed for molecular formula annotation in mass spectrometry-based small molecule analysis.

**msbuddy** is able to provide formula annotations for:

  * queries with or without MS1 isotopic pattern
  * queries with or without MS/MS spectra (including pooled multi-spectrum MS/MS inputs)
  * singly and multiply charged precursors (``|z| >= 1``) in positive or negative mode

The minimum requirement for a **msbuddy** query is a single m/z value and its ionization polarity.

.. image:: https://github.com/Philipbear/msbuddy/blob/main/logo/logo.svg?raw=true
    :alt: Alternative text
    :align: center



**msbuddy** enables candidate space shrinkage via bottom-up MS/MS interrogation, accurate formula annotation via machine learning and false discovery rate estimation.
Please refer to `our paper <https://doi.org/10.1038/s41592-023-01850-x>`_ for more details.

Source codes are available at `GitHub <https://github.com/Philipbear/msbuddy>`_.

.. toctree::
   :caption: Contents
   :maxdepth: 1

   install
   quickstart
   migration
   models
   updates
   database_format
   config
   datain
   dataout
   pyapi
   delta
   cmdapi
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

**msbuddy** is licensed under the terms of the Apache License 2.0.
