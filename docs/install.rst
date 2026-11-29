Installation
------------

**msbuddy** declares Python 3.8 or newer. The current regression suite has been
tested on Python 3.8–3.13. There are a variety of ways to install **msbuddy**.

Option 1: Using pip (recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
**msbuddy** is available on PyPI, you can install it via ``pip``:

.. code-block:: bash

   pip install msbuddy

All required runtime dependencies (including ``lightgbm>=4.0`` and ``onnxruntime`` for CPU-only inference; PyTorch and GPU/CUDA are not required) are installed automatically.


Option 2: From source
~~~~~~~~~~~~~~~~~~~~~
You can also install **msbuddy** from source:

.. code-block:: bash

   git clone https://github.com/Philipbear/msbuddy.git
   cd msbuddy
   pip install .

Option 3: From PyPI release
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Alternatively, you can download the latest release from `PyPI <https://pypi.org/project/msbuddy/#history>`_ and install it:

.. code-block:: bash

   tar -zxvf msbuddy-2.1.0.tar.gz
   cd msbuddy-2.1.0
   pip install .


Data files
~~~~~~~~~~
For backwards compatibility, **msbuddy** still uses the ``msbuddy/data`` directory beside the installed package when no data options are supplied.

For a system installation, a writable directory can instead be selected in the existing configuration object:

.. code-block:: python

   from msbuddy import Msbuddy, MsbuddyConfig

   config = MsbuddyConfig(data_dir="~/msbuddy-data")
   engine = Msbuddy(config)

Compatible files can also use different names. Relative names are resolved inside ``data_dir`` and absolute paths are used directly:

.. code-block:: python

   config = MsbuddyConfig(
       data_dir="~/msbuddy-data",
       data_files={
           "formula_db": "formula-custom.msbdb",
           "ml_model": "/shared/msbuddy/model-custom.joblib",
       },
   )

The supported keys are ``common_db``, ``formula_db``, ``ml_model`` and
``ml_compatibility``. A partial mapping is allowed; unspecified files keep
their standard names. Existing custom legacy ``.joblib`` databases remain supported.

A custom file that already exists is loaded as-is. A missing custom file raises a clear error instead of silently substituting another file. To place the standard release asset under a custom name, call ``download_data`` explicitly.

The file paths and standard download links can be inspected, or all files can be downloaded in advance:

.. code-block:: python

   from msbuddy import download_data, get_data_files

   print(get_data_files(config.data_dir, config.data_files))
   download_data(config.data_dir, config.data_files)

The default ``v1.0`` databases (``formula_db_v1.0.msbdb``, 22.97 MB;
``common_db_v1.0.msbdb``, 0.12 MB) and public-only ``v2.1.0`` model bundle
(``ml_v2.1.0.joblib``, 27.31 MB; **~50.4 MB** total) download automatically on
first use and handle all MS/MS queries natively, including multiply-charged
precursors (``|z| >= 2``), ppm or Da tolerances, and ``adduct="auto"``. The
optional compatibility bundle (``ml_compatibility_v2.0.1.joblib``, 3.23 MB;
**~53.6 MB** combined) is downloaded only on demand for MS1-only,
precursor-mass-only, or ``use_spectral=False`` (``--no-spectral``) queries, or
when loading custom non-v2 model bundles. To prepare all assets for offline use,
download them explicitly:

.. code-block:: python

   download_data(config.data_dir, config.data_files, include_compatibility=True)

The existing command-line interface provides matching options. Examples use the conventional double-dash form for descriptive option names.

Existing single-dash spellings such as ``-mgf`` remain available as aliases for backwards compatibility.

.. code-block:: bash

   msbuddy --download-data --data-dir ~/msbuddy-data
   msbuddy --download-data --download-compatibility --data-dir ~/msbuddy-data
   msbuddy --mgf input.mgf --data-dir ~/msbuddy-data \
       --formula-db formula-custom.msbdb \
       --ml-model /shared/msbuddy/model-custom.joblib

Omitting all new options preserves the original location and automatic download behavior. Permission errors name the failed path and show the writable-directory alternatives.
