# encoding: utf-8
"""
Tests for the madmom.audio.hpss module.

"""

from os.path import join

import numpy as np
import pytest

from madmom.audio.hpss import HPSS
from madmom.audio.spectrogram import Spectrogram
from . import AUDIO_PATH


@pytest.mark.parametrize('as_array', [False, True])
def test_hpss_default_inputs(as_array):
    spectrogram = Spectrogram(join(AUDIO_PATH, 'sample.wav'))
    data = np.asarray(spectrogram) if as_array else spectrogram
    harmonic, percussive = HPSS()(data)
    assert harmonic.shape == spectrogram.shape
    assert percussive.shape == spectrogram.shape
    assert np.any(harmonic > 0)
    assert np.any(percussive > 0)
    np.testing.assert_array_equal(harmonic + percussive, spectrogram)
    np.testing.assert_array_equal(harmonic * percussive,
                                  np.zeros_like(spectrogram))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masking', [.5, 1., 2.])
@pytest.mark.parametrize('silent', [True, False])
def test_hpss_soft_masks_are_finite_at_silent_bins(dtype, masking, silent):
    data = np.zeros((31, 31), dtype=dtype)
    if not silent:
        data[:] = 1
        data[7:24, 7:24] = 0
    with np.errstate(divide='raise', invalid='raise'):
        harmonic, percussive = HPSS(masking=masking)(data)
    assert np.all(np.isfinite(harmonic))
    assert np.all(np.isfinite(percussive))
    np.testing.assert_array_equal(harmonic[data == 0], 0)
    np.testing.assert_array_equal(percussive[data == 0], 0)
    np.testing.assert_allclose(harmonic + percussive, data)
