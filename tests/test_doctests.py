"""Run examples from compiled modules that pytest does not discover."""

import doctest
import importlib

import numpy as np
import pytest


@pytest.mark.parametrize('module_name', [
    'madmom.audio.comb_filters', 'madmom.ml.hmm'])
def test_compiled_module_examples(module_name):
    module = importlib.import_module(module_name)
    options = dict(precision=5, edgeitems=2, suppress=True)
    if np.lib.NumpyVersion(np.__version__) >= '2.0.0':
        options['legacy'] = '1.25'
    with np.printoptions(**options):
        result = doctest.testmod(
            module, optionflags=doctest.NORMALIZE_ARRAYS |
            doctest.NORMALIZE_WHITESPACE)
    assert result.attempted > 0
    assert result.failed == 0
