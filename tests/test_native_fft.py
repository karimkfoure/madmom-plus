"""Check native FFT magnitude across finite input scales."""

import numpy as np
import pytest

from madmom.audio._native import NativeBeatFrontend
from madmom.audio.signal import Signal

from .test_native_frontend_compat import processors


@pytest.mark.parametrize('scale', [0.0, 1e-30, 1e-20, 1.0, 1e15, 1e30])
def test_fft_magnitude_preserves_small_and_large_finite_inputs(scale):
    from madmom.processors import SequentialProcessor

    signal = Signal(
        np.asarray(np.sin(np.arange(4410) * 0.073) * scale, dtype=np.float32),
        sample_rate=44100,
    )
    actual = NativeBeatFrontend(processors(streaming=False))(signal)
    expected = SequentialProcessor(processors(streaming=False))(signal)
    # The difference columns subtract float32 log magnitudes, so their error
    # scales with the spacing of the largest log value (about 32.6 for a 1e30
    # input, where one float32 step is 3.8e-6), not with the difference.
    # Allow a few steps of that spacing; overflow or underflow would still
    # produce errors many orders larger.
    atol = max(2e-6, 4 * float(np.spacing(np.abs(expected).max())))
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=2e-5)
