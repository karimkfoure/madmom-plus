"""Preserve frontend customization and history across native calls."""

import copy
import pickle
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from madmom.audio._native import NativeBeatFrontend
from madmom.audio.signal import FramedSignal, FramedSignalProcessor, Signal
from madmom.audio.spectrogram import (
    FilteredSpectrogramProcessor, LogarithmicSpectrogramProcessor,
    SpectrogramDifferenceProcessor,
)
from madmom.audio.stft import ShortTimeFourierTransformProcessor
from madmom.processors import SequentialProcessor


class OffsetLogarithm(LogarithmicSpectrogramProcessor):
    def process(self, data, **kwargs):
        return super().process(data, **kwargs) + np.float32(.1)


def processors(streaming=True):
    return (
        FramedSignalProcessor(frame_size=2048, fps=100,
                              origin="stream" if streaming else "online",
                              num_frames=1 if streaming else None),
        ShortTimeFourierTransformProcessor(),
        FilteredSpectrogramProcessor(num_bands=12, fmin=30, fmax=17000,
                                      norm_filters=True),
        LogarithmicSpectrogramProcessor(mul=1, add=1),
        SpectrogramDifferenceProcessor(diff_ratio=.5, positive_diffs=True,
                                        stack_diffs=np.hstack),
    )


class TestNativeFrontendCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = str(Path(__file__).parent / "data/audio/sample.wav")
        cls.signal = Signal(path, sample_rate=44100, num_channels=1,
                            dtype=np.float32)
        cls.frames = FramedSignal(cls.signal, frame_size=2048, hop_size=441,
                                  origin="online")

    @staticmethod
    def frontends(streaming=True):
        # The reference invokes the original component processors directly.
        return (NativeBeatFrontend(processors(streaming)),
                SequentialProcessor(processors(streaming)))

    def assert_same(self, native, reference, frame=22, **kwargs):
        actual = native(self.frames[frame], **kwargs)
        expected = reference(self.frames[frame], **kwargs)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
        return actual

    def test_callable_and_subclass_replacements(self):
        for mode in ("callable", "subclass", "instance_override"):
            with self.subTest(replacement=mode):
                native, reference = self.frontends()
                for chain in (native, reference):
                    original = chain[3]
                    if mode == "callable":
                        chain[3] = (lambda data, original=original:
                                    original(data))
                    elif mode == "subclass":
                        chain[3] = OffsetLogarithm(mul=1, add=1)
                    else:
                        original.process = (
                            lambda data, original=original.process, **kwargs:
                            original(data, **kwargs) + np.float32(.1))
                self.assert_same(native, reference, reset=True)

    def test_fallback_and_native_resume_keep_history(self):
        native, reference = self.frontends()
        self.assert_same(native, reference, frame=20, reset=True)
        for chain in (native, reference):
            chain[3].mul = 2
        self.assert_same(native, reference, frame=21, reset=False)
        for chain in (native, reference):
            chain[3].mul = 1
        self.assert_same(native, reference, frame=22, reset=False)

    def test_empty_reset_keeps_original_buffer_length(self):
        native, reference = self.frontends(streaming=False)
        empty = Signal(np.empty(0, np.float32), sample_rate=44100)
        for chain in (native, reference):
            self.assertEqual(chain(empty, reset=True).shape, (0, 162))
        self.assert_same(native, reference, reset=False)
        self.assert_same(native, reference, reset=True)

    def test_keyword_fallback_and_native_resume_keep_history(self):
        native, reference = self.frontends()
        self.assert_same(native, reference, frame=20, reset=True)
        self.assert_same(native, reference, frame=21, reset=False,
                         ignored_argument=True)
        self.assert_same(native, reference, frame=22, reset=False)

    def test_filterbank_and_window_changes_keep_history(self):
        for target in ("filterbank", "window"):
            with self.subTest(target=target):
                native, reference = self.frontends()
                self.assert_same(native, reference, frame=20, reset=True)
                for chain in (native, reference):
                    if target == "filterbank":
                        chain[2].filterbank *= 2
                    else:
                        chain[1].fft_window *= 2
                result = self.assert_same(native, reference, frame=21,
                                          reset=False)
                self.assertGreater(result[:, 81:].max(), .1)

    def test_public_buffer_reset_and_edit_keep_history(self):
        for operation in ("reset", "edit", "processor_reset"):
            with self.subTest(operation=operation):
                native, reference = self.frontends()
                self.assert_same(native, reference, frame=20, reset=True)
                self.assert_same(native, reference, frame=21, reset=False)
                for chain in (native, reference):
                    if operation == "reset":
                        chain[4]._buffer.reset()
                    elif operation == "edit":
                        chain[4]._buffer.data[-1] = 0
                    else:
                        chain[4].reset()
                self.assert_same(native, reference, frame=22, reset=False)

    def test_direct_difference_call_keeps_history(self):
        native, reference = self.frontends()
        self.assert_same(native, reference, frame=20, reset=True)
        for chain in (native, reference):
            # Users can call the existing exposed component chain directly.
            process = SequentialProcessor(chain.processors[:-1])
            logged = process(self.frames[21])
            chain[4](logged, reset=False)
        self.assert_same(native, reference, frame=22, reset=False)

    def test_changed_batch_length_preserves_original_buffer_behavior(self):
        native, reference = self.frontends(streaming=False)
        for first, stop, reset in ((0, 13, True), (13, 14, False),
                                   (14, 27, False), (27, 32, False)):
            chunk = self.signal[first * 441:stop * 441]
            actual = native(chunk, reset=reset)
            expected = reference(chunk, reset=reset)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
        self.assertEqual(native[4]._buffer.buffer_length,
                         reference[4]._buffer.buffer_length)

    def test_pickle_recreates_native_state_and_resets_difference_history(self):
        native, reference = self.frontends()
        self.assert_same(native, reference, frame=20, reset=True)
        native = pickle.loads(pickle.dumps(native))
        reference = pickle.loads(pickle.dumps(reference))
        self.assert_same(native, reference, frame=21, reset=False)
        self.assert_same(native, reference, frame=22, reset=False)

    def test_invalid_window_shape_uses_original_error_path(self):
        for field in ("window", "fft_window"):
            with self.subTest(field=field):
                native, reference = self.frontends()
                for chain in (native, reference):
                    setattr(chain[1], field, np.ones(1024))
                    with self.assertRaises(ValueError):
                        chain(self.frames[20], reset=True)

    def test_custom_buffer_return_value_keeps_python_behavior(self):
        for mode in ('instance', 'subclass'):
            with self.subTest(mode=mode):
                native, reference = self.frontends()
                self.assert_same(native, reference, frame=20, reset=True)
                for chain in (native, reference):
                    buffer = chain[4]._buffer
                    if mode == 'instance':
                        original = buffer.process
                        buffer.process = (
                            lambda data, original=original, **kwargs:
                            original(data, **kwargs) + .5)
                    else:
                        class OffsetBuffer(type(buffer)):
                            def process(self, data, **kwargs):
                                return super().process(data, **kwargs) + .5
                        buffer.__class__ = OffsetBuffer
                self.assert_same(native, reference, frame=21, reset=False)

    def test_class_processor_override_keeps_python_behavior(self):
        from unittest.mock import patch

        native, reference = self.frontends()
        self.assert_same(native, reference, frame=20, reset=True)
        original = LogarithmicSpectrogramProcessor.process

        def process(self, data, **kwargs):
            return original(self, data, **kwargs) + .5

        with patch.object(LogarithmicSpectrogramProcessor, 'process', process):
            self.assert_same(native, reference, frame=21, reset=False)

    def test_custom_filterbank_keeps_python_operations(self):
        from madmom.audio.filters import LogarithmicFilterbank

        class OffsetFilterbank(LogarithmicFilterbank):
            def __array_function__(self, function, types, args, kwargs):
                result = super().__array_function__(
                    function, types, args, kwargs)
                return result + 1 if function is np.dot else result

        native, reference = self.frontends()
        self.assert_same(native, reference, frame=20, reset=True)
        for chain in (native, reference):
            chain[2].filterbank = chain[2].filterbank.view(OffsetFilterbank)
        self.assert_same(native, reference, frame=21, reset=False)


    def test_complex_and_float32_windows_keep_original_values(self):
        for cached in (False, True):
            for dtype in (np.complex128, np.float32):
                with self.subTest(cached=cached, dtype=dtype):
                    native, reference = self.frontends()
                    if cached:
                        self.assert_same(native, reference, reset=True)
                        reference[4]._buffer = copy.deepcopy(native[4]._buffer)
                    for chain in (native, reference):
                        window = np.hanning(2048).astype(dtype)
                        if dtype is np.complex128:
                            window *= 1 + 1j
                        attribute = 'fft_window' if cached else 'window'
                        setattr(chain[1], attribute, window)
                    with mock.patch.object(native._lib,
                                           'mm_frontend_process') as kernel:
                        actual = native(self.frames[21], reset=not cached)
                    expected = reference(self.frames[21], reset=not cached)
                    kernel.assert_not_called()
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual.dtype, expected.dtype)

    def test_float64_filterbank_keeps_original_dtype_and_values(self):
        for reset in (True, False):
            with self.subTest(reset=reset):
                native, reference = self.frontends()
                self.assert_same(native, reference, reset=True)
                reference[4]._buffer = copy.deepcopy(native[4]._buffer)
                for chain in (native, reference):
                    chain[2].filterbank = chain[2].filterbank.astype(
                        np.float64)
                with mock.patch.object(native._lib,
                                       'mm_frontend_process') as kernel:
                    actual = native(self.frames[21], reset=reset)
                expected = reference(self.frames[21], reset=reset)
                kernel.assert_not_called()
                self.assertEqual(actual.dtype, expected.dtype)
                if reset:
                    self.assertEqual(actual.dtype, np.float64)
                np.testing.assert_array_equal(actual, expected)

    def test_nonfinite_audio_and_history_keep_original_propagation(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                native, reference = self.frontends()
                self.assert_same(native, reference, reset=True)
                audio = self.frames[21].copy()
                audio[30] = value
                with np.errstate(invalid='ignore', divide='ignore'):
                    with mock.patch.object(native._lib,
                                           'mm_frontend_process') as kernel:
                        actual = native(audio, reset=False)
                    expected = reference(audio, reset=False)
                    kernel.assert_not_called()
                    np.testing.assert_array_equal(actual, expected)
                    for frame in range(22, 26):
                        self.assert_same(native, reference, frame=frame,
                                         reset=False)

    def test_nonfinite_configuration_keeps_original_propagation(self):
        for attribute in ('fft_window', 'filterbank'):
            for value in (np.nan, np.inf):
                with self.subTest(attribute=attribute, value=value):
                    native, reference = self.frontends()
                    self.assert_same(native, reference, reset=True)
                    reference[4]._buffer = copy.deepcopy(native[4]._buffer)
                    for chain in (native, reference):
                        owner = (chain[1] if attribute == 'fft_window'
                                 else chain[2])
                        array = getattr(owner, attribute)
                        array.flat[30] = value
                    with np.errstate(invalid='ignore', divide='ignore'):
                        with mock.patch.object(
                                native._lib, 'mm_frontend_process') as kernel:
                            actual = native(self.frames[21], reset=False)
                        expected = reference(self.frames[21], reset=False)
                    kernel.assert_not_called()
                    np.testing.assert_array_equal(actual, expected)


    def test_huge_finite_audio_keeps_original_values(self):
        native, reference = self.frontends()
        audio = Signal(np.full(2048, np.finfo(np.float32).max, np.float32),
                       sample_rate=44100)
        with np.errstate(over='ignore', invalid='ignore'):
            with mock.patch.object(native._lib,
                                   'mm_frontend_process') as kernel:
                actual = native(audio, reset=True)
            expected = reference(audio, reset=True)
            kernel.assert_not_called()
            np.testing.assert_array_equal(actual, expected)
            for frame in range(21, 25):
                self.assert_same(native, reference, frame=frame, reset=False)

    def test_negative_filterbank_keeps_original_logarithm(self):
        native, reference = self.frontends()
        self.assert_same(native, reference, reset=True)
        reference[4]._buffer = copy.deepcopy(native[4]._buffer)
        for chain in (native, reference):
            chain[2].filterbank *= -1
        with np.errstate(invalid='ignore'):
            with mock.patch.object(native._lib,
                                   'mm_frontend_process') as kernel:
                actual = native(self.frames[21], reset=False)
            expected = reference(self.frames[21], reset=False)
        kernel.assert_not_called()
        np.testing.assert_array_equal(actual, expected)

    def test_overflowing_features_keep_original_nonfinite_values(self):
        native, reference = self.frontends()
        self.assert_same(native, reference, reset=True)
        reference[4]._buffer = copy.deepcopy(native[4]._buffer)
        for chain in (native, reference):
            chain[2].filterbank[:] = np.finfo(np.float32).max
        with np.errstate(invalid='ignore', over='ignore'):
            actual = native(self.frames[21], reset=False)
            expected = reference(self.frames[21], reset=False)
            np.testing.assert_array_equal(actual, expected)
            for chain in (native, reference):
                chain[2].filterbank[:] = 0
            for frame in range(22, 26):
                self.assert_same(native, reference, frame=frame, reset=False)


    def test_custom_window_callable_runs_once_before_fallback(self):
        native, reference = self.frontends()
        calls = []

        def window(size):
            calls.append(size)
            return np.hanning(size) * (1 + 1j)

        native[1].window = reference[1].window = window
        with mock.patch.object(native._lib, 'mm_frontend_process') as kernel:
            actual = native(self.frames[21], reset=True)
        self.assertEqual(calls, [2048])
        expected = reference(self.frames[21], reset=True)
        kernel.assert_not_called()
        np.testing.assert_array_equal(actual, expected)

    def test_strided_window_keeps_exposed_cache_alias(self):
        native, reference = self.frontends()
        for chain in (native, reference):
            chain[1].window = np.ones(4096)[::2]
        self.assert_same(native, reference, reset=True)
        for chain in (native, reference):
            self.assertIs(chain[1].fft_window, chain[1].window)
            chain[1].window *= 2
        self.assert_same(native, reference, frame=21, reset=False)
