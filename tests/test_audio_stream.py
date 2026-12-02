"""Tests for live audio frame layout without an audio device."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from madmom.audio.signal import Stream


@pytest.fixture
def audio(monkeypatch):
    audio = Mock()
    monkeypatch.setitem(sys.modules, 'pyaudio', SimpleNamespace(
        PyAudio=lambda: audio, paFloat32=1, paComplete=2, paContinue=3))
    return audio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stereo_frames_keep_channel_and_time_positions(audio, dtype):
    chunks = [np.array([[.25, .5], [-.25, -.5]], dtype=np.float32),
              np.array([[.75, 1.], [-.75, -1.]], dtype=np.float32)]
    audio.open.return_value.read.side_effect = [
        chunk.tobytes() for chunk in chunks]
    stream = Stream(sample_rate=8000, num_channels=2, dtype=dtype,
                    frame_size=4, hop_size=2, fps=None)
    try:
        first = next(stream)
        second = next(stream)
        np.testing.assert_array_equal(first,
                                      np.vstack([np.zeros((2, 2)), chunks[0]]))
        np.testing.assert_array_equal(second, np.vstack(chunks))
        assert first.dtype == second.dtype == dtype
        assert first.sample_rate == second.sample_rate == 8000
        assert first.start == 0
        assert second.start == 2 / 8000
        assert audio.open.return_value.read.call_count == 2
    finally:
        stream.close()


@pytest.mark.parametrize('channels', [1, 2])
def test_stream_shape_before_and_after_reading(audio, channels):
    audio.open.return_value.read.return_value = np.zeros(
        (2, channels), dtype=np.float32).tobytes()
    stream = Stream(sample_rate=8000, num_channels=channels, frame_size=4,
                    hop_size=2, fps=None)
    expected = (None, 4) if channels == 1 else (None, 4, channels)
    try:
        assert stream.shape == expected
        next(stream)
        assert stream.shape == expected
    finally:
        stream.close()


@pytest.mark.parametrize('dtype', [np.int16, np.int32, np.uint8, np.int64])
def test_integer_stream_scales_and_clips_samples(audio, dtype):
    samples = np.array([[.25, .5], [-.25, -.5], [1.5, -1.5]],
                       dtype=np.float32)
    audio.open.return_value.read.return_value = samples.tobytes()
    stream = Stream(sample_rate=8000, num_channels=2, dtype=dtype,
                    frame_size=4, hop_size=3, fps=None)
    limits = np.iinfo(dtype)
    scale = (limits.max - limits.min + 1) // 2
    offset = scale if limits.min == 0 else 0
    expected = np.array([[offset, offset],
                         [offset + scale // 4, offset + scale // 2],
                         [offset - scale // 4, offset - scale // 2],
                         [limits.max, limits.min]], dtype=dtype)
    try:
        np.testing.assert_array_equal(next(stream), expected)
    finally:
        stream.close()


def test_integer_stream_rounds_to_nearest_even(audio):
    samples = np.array([.5, 1.5, -.5, -1.5], dtype=np.float32) / 32768
    audio.open.return_value.read.return_value = samples.tobytes()
    stream = Stream(sample_rate=8000, num_channels=1, dtype=np.int16,
                    frame_size=4, hop_size=4, fps=None)
    try:
        np.testing.assert_array_equal(next(stream), [0, 2, 0, -2])
    finally:
        stream.close()
