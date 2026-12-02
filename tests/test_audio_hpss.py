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
