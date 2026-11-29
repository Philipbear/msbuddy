Development
===========

Project layout
--------------

The public API is exposed by ``msbuddy/__init__.py``, with modules organized by role:

* ``load.py``: Input loading (MGF, USI) and asset downloads.
* ``base.py``: Core data classes (``Formula``, ``Spectrum``, ``Adduct``, ``MetaFeature``) and multi-spectrum pooling.
* ``main.py``: High-level annotation pipeline and batching.
* ``_database.py``: Reader/writer for ``.msbdb`` formula database archives.
* ``_fast_db.py`` & ``_subformula.py``: Compiled Numba database search and MS/MS subformula scoring.
* ``_v2_engine.py`` & ``_ms1_v2_engine.py``: Default ONNX/LightGBM MS/MS engine and compiled MS1 engine.
* ``_acquisition.py``: Instrument and collision-energy metadata normalization.
* ``query.py`` & ``cand.py``: Database lookup and candidate generation.
* ``ml.py``, ``_calibration.py``, & ``confidence.py``: Fallback scoring, probability calibration, and batch FDR estimation.
* ``delta.py``: Delta-mass search and molecular-network propagation.
* ``export.py`` & ``main_cmd.py``: TSV export and CLI entry point.
* ``utils.py``: Formula parsing and subformula enumeration.

Tests live in ``tests/`` (including ``tests/e2e/``), database build helpers live in ``scripts/``, and sample data live in ``demo/``.

Running tests
-------------

From the repository root:

.. code-block:: bash

   python -m unittest discover -s tests -v

Package builds
--------------

The package version is defined in ``msbuddy/__init__.py``, with metadata in ``pyproject.toml`` (and ``setup.py`` for older build tools). Build distributions with ``python -m build``.

Technical references
--------------------

.. toctree::
   :maxdepth: 1

   database_format
