Installation
============

**msbuddy** runs on CPU only (no GPU required) and supports Python 3.8 or newer.

Install with pip (recommended)
------------------------------

.. code-block:: bash

   pip install msbuddy

All required packages are installed automatically. On first use, **msbuddy** downloads its default formula databases and model bundle (~50 MB) automatically.

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/Philipbear/msbuddy.git
   cd msbuddy
   pip install .

You can also download a release archive from `PyPI <https://pypi.org/project/msbuddy/#history>`_ and install it with ``pip install .``.

Data directory and offline use
------------------------------

By default, **msbuddy** stores its downloaded databases and models inside the installed ``msbuddy/data`` folder. On shared or read-only systems, point **msbuddy** to any writable folder using ``data_dir``:

.. code-block:: python

   from msbuddy import Msbuddy, MsbuddyConfig

   config = MsbuddyConfig(data_dir="~/msbuddy-data")
   engine = Msbuddy(config)

To download assets ahead of time (for example, before running on an offline compute node), run:

.. code-block:: python

   from msbuddy import download_data, get_data_files

   print(get_data_files(config.data_dir))
   download_data(config.data_dir)

If you also run MS1-only, mass-only, or ``--no-spectral`` jobs offline, include the optional 3.2 MB fallback models with ``include_compatibility=True``:

.. code-block:: python

   download_data(config.data_dir, include_compatibility=True)

The same options are available from the command line:

.. code-block:: bash

   msbuddy --download-data --data-dir ~/msbuddy-data
   msbuddy --download-data --download-compatibility --data-dir ~/msbuddy-data

Custom databases or model files can be passed with ``data_files`` (keys: ``formula_db``, ``common_db``, ``ml_model``, ``ml_compatibility``) in Python or via ``--formula-db``, ``--common-db``, ``--ml-model``, and ``--ml-compatibility`` on the command line:

.. code-block:: python

   config = MsbuddyConfig(
       data_dir="~/msbuddy-data",
       data_files={
           "formula_db": "formula-custom.msbdb",
           "ml_model": "/shared/msbuddy/model-custom.joblib",
       },
   )

Relative filenames are resolved inside ``data_dir``, and absolute paths are used as given. If a specified custom file does not exist, **msbuddy** raises an error instead of silently falling back to another file.
