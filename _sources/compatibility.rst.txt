Compatibility and source credits
================================

The distribution is named ``madmom-plus``; the Python import remains ``madmom``. Existing package, processor and program names remain available. Wheels and source archives include all 92 model pickle files from the pinned upstream submodule without changing their bytes.

Legacy NumPy reconstruction is limited to ``Processor.load`` and ``PickleProcessor``; it does not change global NumPy state. Signed 16-bit ``Signal`` resampling selects FFmpeg's earlier integer intermediate format to retain existing numerical results. Stereo floating-point downmix uses arithmetic averaging in both audio loaders.

Owned downbeat worker pools close after each parallel call, which prevents worker leaks but adds startup cost. A caller-supplied pool can be reused and remains open. The default is one worker.

GMM inference remains available, but GMM training uses a removed scikit-learn API and does not work with current scikit-learn.

External sources
----------------

The following upstream changes informed these repairs.

.. list-table:: Source credits
   :header-rows: 1
   :widths: 22 24 54

   * - Source
     - Author
     - Use
   * - `PR #548 <https://github.com/CPJKU/madmom/pull/548>`_
     - Chad Wagner (chadawagner)
     - Use libc.math for infinity constants
   * - `PR #532 <https://github.com/CPJKU/madmom/pull/532>`_
     - Carl Thomé
     - Include every model year
   * - `PR #559 <https://github.com/CPJKU/madmom/pull/559>`_
     - gzivdo
     - Adapt legacy NumPy loading and use setuptools Extension
   * - `PR #562 <https://github.com/CPJKU/madmom/pull/562>`_
     - Emil Zimmermann
     - Adopt continuity tolerance fix and both regression tests
   * - `PR #505 <https://github.com/CPJKU/madmom/pull/505>`_
     - Igal Cohen-Hadria
     - Adapt scoped pools; fix worker count; add caller-owned pool support
   * - `FFmpeg change <https://github.com/FFmpeg/FFmpeg/commit/3bef108fa9302844180aad8632d54e1b7be1f4a3>`_
     - Paul B Mahol
     - Reference for the changed resampling default
   * - `Issue #471 <https://github.com/CPJKU/madmom/issues/471>`_; `issue #508 <https://github.com/CPJKU/madmom/issues/508>`_
     - snownstone; fdlm
     - Fix the optional online device-list flag and stereo gain

Models use the pinned revision of `CPJKU/madmom_models <https://github.com/CPJKU/madmom_models/tree/7e3dc1b0cad499792767074d03c38b194b9b0a79>`_. Research references are in the madmom module documentation.
