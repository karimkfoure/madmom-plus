# encoding: utf-8
"""
Tests for the madmom.audio.cepstrogram module.

"""

from os.path import join

import numpy as np
import pytest

from madmom.audio.cepstrogram import MFCC, MFCCProcessor
from madmom.audio.signal import Signal
from madmom.audio.spectrogram import Spectrogram
from . import AUDIO_PATH


@pytest.mark.parametrize('input_type', ['spectrogram', 'filename'])
@pytest.mark.parametrize('processor', [MFCC, MFCCProcessor()])
def test_mfcc_default_inputs(input_type, processor):
    filename = join(AUDIO_PATH, 'sample.wav')
    spectrogram = Spectrogram(filename)
    inputs = {'spectrogram': spectrogram, 'filename': filename}
    result = processor(inputs[input_type])
    assert isinstance(result, MFCC)
    assert result.shape == (281, 30)
    assert np.all(np.isfinite(result))
    assert result.mul == 1.
    assert result.add == 0.
    np.testing.assert_allclose(result[0, :8],
                               [-17.179293, 22.911594, 8.593669, 6.3370914,
                                3.503079, 2.1470385, 0.33805215, 1.823125],
                               rtol=1e-5)
    np.testing.assert_allclose(result, MFCC(spectrogram))


def test_mfcc_audio_array():
    signal = Signal(join(AUDIO_PATH, 'sample.wav'))
    result = MFCC(np.asarray(signal), sample_rate=signal.sample_rate)
    np.testing.assert_allclose(result, MFCC(signal))


@pytest.mark.parametrize('scaling', ['filter', 'log', 'filter_log'])
def test_mfcc_recalculates_processed_spectrogram(scaling):
    spectrogram = Spectrogram(join(AUDIO_PATH, 'sample.wav'))
    inputs = {'filter': spectrogram.filter(), 'log': spectrogram.log(),
              'filter_log': spectrogram.filter().log()}
    with pytest.warns(UserWarning, match='filtered or scaled already'):
        result = MFCC(inputs[scaling])
    np.testing.assert_allclose(result, MFCC(spectrogram))


def test_mfcc_filterbank_instance():
    spectrogram = Spectrogram(join(AUDIO_PATH, 'sample.wav'))
    expected = MFCC(spectrogram, num_bands=20, fmin=80, fmax=8000)
    result = MFCC(spectrogram, filterbank=expected.filterbank)
    assert result.filterbank is expected.filterbank
    np.testing.assert_array_equal(result, expected)
