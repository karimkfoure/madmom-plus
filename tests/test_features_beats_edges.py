"""Regression tests for beat decoding with short or impossible inputs."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.io import wavfile

from madmom.features.beats import (
    BeatDetectionProcessor, CRFBeatDetectionProcessor, detect_beats,
)
from . import AUDIO_PATH


@pytest.mark.parametrize('kind', ['zero', 'sparse', 'short', 'empty'])
def test_crf_impossible_path(kind):
    code = """import sys
try:
    import resource
except ImportError:
    pass
else:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import numpy as np
from madmom.features.beats_crf import best_sequence
kind = sys.argv[1]
activations = np.zeros(200, dtype=np.float32)
if kind == 'sparse':
    activations[0] = 1
elif kind == 'short':
    activations = np.ones(10, dtype=np.float32)
elif kind == 'empty':
    activations = activations[:0]
path, probability = best_sequence(activations, 50, .18)
assert path.shape == (0,), (path, probability)
assert path.dtype.kind == 'i', path.dtype
assert probability == -np.inf, probability
"""
    subprocess.run([sys.executable, '-c', code, kind], check=True,
                   capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize('valid', [False, True])
def test_crf_discards_impossible_hypotheses(valid):
    processor = CRFBeatDetectionProcessor(fps=100)
    processor.tempo_estimator.process = Mock(
        return_value=np.array([[120., 1.]]))
    results = [(np.empty(0, dtype=int), -np.inf)]
    if valid:
        results.append((np.array([10, 50]), -1.))
    processor.map = lambda function, work: iter(results)
    with np.errstate(divide='raise', invalid='raise'):
        beats = processor(np.ones(200, dtype=np.float32))
    np.testing.assert_array_equal(beats, [.1, .5] if valid else [])


@pytest.mark.parametrize('use_factors', [False, True])
@pytest.mark.parametrize('tempo', [np.nan, 0., np.inf, -1.])
def test_crf_unavailable_tempo(tempo, use_factors):
    processor = CRFBeatDetectionProcessor(fps=100,
                                          use_factors=use_factors)
    processor.tempo_estimator.process = Mock(
        return_value=np.array([[tempo, 1.]]))
    processor.map = Mock(side_effect=AssertionError('decoder must not run'))
    np.testing.assert_array_equal(processor(np.ones(10)), [])
    processor.map.assert_not_called()


@pytest.mark.parametrize('length', [0, 1, 10])
def test_crf_no_tempo_activations(length):
    processor = CRFBeatDetectionProcessor(fps=100)
    np.testing.assert_array_equal(processor(np.full(length, .1)), [])


@pytest.mark.parametrize('length', [0, 1, 5, 20])
def test_detect_beats_short_input(length):
    recursion_limit = sys.getrecursionlimit()
    try:
        beats = detect_beats(np.ones(length), 50)
        assert sys.getrecursionlimit() == recursion_limit
        assert beats.dtype.kind == 'i'
        assert np.all((beats >= 0) & (beats < length))
        np.testing.assert_array_equal(beats, [0] if length else [])
    finally:
        sys.setrecursionlimit(recursion_limit)


def test_detect_beats_leaves_recursion_limit_unchanged():
    recursion_limit = sys.getrecursionlimit()
    try:
        activations = np.ones(recursion_limit + 10)
        beats = detect_beats(activations, 1)
        assert sys.getrecursionlimit() == recursion_limit
        np.testing.assert_array_equal(beats, np.arange(len(activations)))
    finally:
        sys.setrecursionlimit(recursion_limit)


@pytest.mark.parametrize('length', [0, 1, 5, 20])
def test_beat_detector_short_activations(length):
    recursion_limit = sys.getrecursionlimit()
    try:
        beats = BeatDetectionProcessor(fps=100)(np.full(length, .1))
        assert sys.getrecursionlimit() == recursion_limit
        assert np.all(np.isfinite(beats))
        assert np.all((beats >= 0) & (beats < length / 100.))
    finally:
        sys.setrecursionlimit(recursion_limit)


@pytest.mark.parametrize('program', ['BeatDetector', 'CRFBeatDetector'])
def test_beat_program_short_audio(tmp_path, program):
    sample_rate, samples = wavfile.read(str(Path(AUDIO_PATH) / 'sample.wav'))
    short_audio = tmp_path / 'short.wav'
    wavfile.write(str(short_audio), sample_rate,
                  samples[:int(sample_rate * .1)])
    output = tmp_path / 'beats.txt'
    path = Path(__file__).resolve().parent.parent / 'bin' / program
    subprocess.run([sys.executable, str(path), 'single', str(short_audio),
                    '-j', '1', '-o', str(output)], check=True,
                   capture_output=True, text=True, timeout=30)
    beats = np.array([float(value) for value in output.read_text().split()])
    assert np.all(np.isfinite(beats))
    assert np.all((beats >= 0) & (beats < .1))
    if program == 'CRFBeatDetector':
        assert not len(beats)
