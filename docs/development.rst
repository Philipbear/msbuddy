Development
===========

Project layout
--------------

The public Python API is exposed by ``msbuddy/__init__.py``. Its entry points
load the relevant modules on demand. The main annotation workflow is organized
as follows:

* ``load.py`` reads input spectra and loads the formula databases and models.
* ``base.py`` defines formulas, spectra, adducts, multi-spectrum pooling, and metabolic features.
* ``main.py`` coordinates preprocessing, candidate generation, subformula
  assignment, ranking, and batching.
* ``_database.py`` reads and writes lossless ``.msbdb`` archives.
* ``_fast_db.py`` and ``_subformula.py`` implement compiled Numba database
  lookup, fragmentation DAG subformula assignment, and Stage-2 scoring.
* ``_v2_engine.py`` and ``_ms1_v2_engine.py`` run the ``v2.1`` ONNX/LightGBM
  spectral engine and the compiled ``ms1_v2`` engine.
* ``_acquisition.py`` normalizes instrument and collision-energy metadata.
* ``query.py`` searches the formula databases, and ``cand.py`` builds and
  refines candidate formulas.
* ``ml.py`` and ``confidence.py`` run compatibility scoring, probability
  calibration, and batch FDR estimation.
* ``delta.py`` provides signed delta-formula search and network propagation.
* ``export.py`` writes results, while ``main_cmd.py`` provides the command line.
* ``utils.py`` contains formula parsing and enumeration utilities.

The ``tests`` directory contains the regression and end-to-end test suite
(``tests/e2e/``), ``scripts`` contains reproducible database and verification
utilities, and ``demo`` provides sample input.

Tests
-----

Install the project dependencies, then run from the repository root::

   python -m unittest discover -s tests -v

The regression tests use synthetic inputs and do not download the databases or
models. A full annotation run also requires the ``v1.0`` database files,
``onnxruntime``, and ``lightgbm``, as described in the installation and
quick-start guides.

GitHub Actions are currently disabled for this repository. If Actions are
re-enabled, the ``Tests`` workflow runs only when started manually from the
Actions tab; pushes and pull requests do not trigger it. Run the regression
suite and package checks locally before publishing a release. A manual hosted
run also requires GitHub Actions to be available for the account.

Package metadata
----------------

The version is defined in ``msbuddy/__init__.py`` and used by the command line,
documentation, and package builds. Most package metadata is in
``pyproject.toml``; ``setup.py`` supplies license metadata compatible with
Python 3.8's build tools. Build the source distribution and wheel with
``python -m build``.
