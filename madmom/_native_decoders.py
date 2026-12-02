"""Array adapters for the native decoder kernels used by Python processors."""

import ctypes as ct
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _library():
    from . import _native

    library = ct.CDLL(_native.__file__)
    index = ct.POINTER(ct.c_size_t)
    for suffix, scalar in (('f32', ct.c_float), ('f64', ct.c_double)):
        function = getattr(library, 'mm_peak_picking_' + suffix)
        function.argtypes = [ct.POINTER(scalar), ct.c_size_t, scalar,
                             ct.c_size_t, ct.c_size_t,
                             ct.c_size_t, ct.c_size_t,
                             index]
        function.restype = ct.c_ssize_t
    return library


@lru_cache(maxsize=2)
def hmm_forward_address(states=False):
    """Return a kernel address for direct calls from the Cython HMM adapter."""
    function = (_library().mm_hmm_forward_states if states else
                _library().mm_hmm_forward)
    return ct.cast(function, ct.c_void_p).value


def _pointer(array, scalar):
    return array.ctypes.data_as(ct.POINTER(scalar))


def peak_picking(activations, threshold, pre_avg, post_avg, pre_max, post_max):
    """Pick finite one-dimensional float activations with zero boundaries."""
    activations = np.require(activations, requirements=['C', 'A'])
    if (activations.ndim != 1 or
            activations.dtype not in (np.float32, np.float64)):
        raise ValueError('Native peak picking requires 1D float32 or float64')
    windows = (pre_avg, post_avg, pre_max, post_max)
    if any(not isinstance(value, (int, np.integer)) or
           not 0 <= value <= np.iinfo(np.intp).max
           for value in windows):
        raise ValueError('Peak picking windows must be nonnegative integers')
    indices = np.empty(len(activations), dtype=np.uintp)
    scalar = ct.c_float if activations.dtype == np.float32 else ct.c_double
    suffix = 'f32' if activations.dtype == np.float32 else 'f64'
    function = getattr(_library(), 'mm_peak_picking_' + suffix)
    count = function(
        _pointer(activations, scalar), len(activations), threshold,
        *windows, _pointer(indices, ct.c_size_t))
    if count < 0:
        raise ValueError('Invalid peak picking input or window size')
    return indices[:count].astype(np.intp, copy=False)


def beat_events(beat_flags, first_frame, fps, max_bpm, last_beat, tempo):
    """Apply the shared DBN event interval rule and return events and state."""
    if (type(beat_flags) is not np.ndarray or
            beat_flags.dtype not in (np.bool_, np.uint8) or
            type(first_frame) is not int or
            not -(1 << 63) <= first_frame < (1 << 63) - len(beat_flags) or
            any(type(value) not in (float, int)
                for value in (fps, max_bpm, last_beat, tempo)) or
            not (0 < fps < np.inf and 0 < max_bpm < np.inf)):
        events = []
        for frame in np.nonzero(beat_flags)[0]:
            current = (frame + first_frame) / float(fps)
            if current >= last_beat + 60. / max_bpm:
                tempo = 60. / (current - last_beat)
                last_beat = current
                events.append(current)
        return np.asarray(events), last_beat, tempo
    flags = np.require(beat_flags, dtype=np.uint8, requirements=['C', 'A'])
    if flags.ndim != 1:
        raise ValueError('Beat flags must be one-dimensional')
    output = np.empty(len(flags), dtype=np.float64)
    from . import _native
    count, last, bpm = _native.mm_beat_events(
        flags, first_frame, fps, max_bpm, last_beat, tempo, output)
    return output[:count], last, bpm
