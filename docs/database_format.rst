Formula database format
=======================

**msbuddy** stores its standard formula and common fragment/loss tables in compact, indexed ``.msbdb`` archives (``formula_db_v1.0.msbdb`` with ~4.19 million valid formulas, and ``common_db_v1.0.msbdb`` with common fragments, neutral losses, and empirical frequency weights).

How ``.msbdb`` files work
-------------------------

Each ``.msbdb`` file is a standard ZIP archive containing a JSON manifest (recording column types, block layout, and SHA-256 checksums) and independently compressed 4,096-row data blocks. Because the format uses Python's built-in compression and exact bit-preserving storage, decoded masses and formulas match the original tables bit-for-bit without needing any extra compression packages.

At runtime, **msbuddy** keeps only the compact mass index in memory and decodes formula blocks on demand (with a 32 MiB per-reader cache), keeping memory use low across worker threads and processes.

Using or converting custom databases
------------------------------------

Existing custom ``.joblib`` databases continue to work via ``MsbuddyConfig(data_files=...)``. To convert a trusted custom ``.joblib`` database into ``.msbdb`` format:

.. code-block:: bash

   python -m msbuddy._database formula.joblib formula.msbdb --role formula
   python -m msbuddy._database common.joblib common.msbdb --role common

Then point **msbuddy** to the converted files using ``MsbuddyConfig(data_files={"formula_db": "formula.msbdb", "common_db": "common.msbdb"})``. Unlike ``.joblib`` pickle files, reading ``.msbdb`` archives never deserializes arbitrary Python objects.
