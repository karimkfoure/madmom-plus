"""Check native buffer alignment and tracker ownership."""

import copy

import numpy as np
import pytest

from madmom.native import NativeBeatTracker, export_model
from madmom.ml.hmm import (HiddenMarkovModel, ObservationModel,
                           TransitionModel)


def unaligned(values):
    values = np.asarray(values)
    result = np.ndarray(values.shape, dtype=values.dtype,
                        buffer=bytearray(values.nbytes + 1), offset=1)
    result[...] = values
    assert result.flags.c_contiguous and not result.flags.aligned
    return result


@pytest.fixture(scope='module')
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp('native-alignment') / 'online.bin'
    export_model(path)
    return path


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tracker_input_requires_aligned_float32(dtype):
    source = unaligned(np.arange(441, dtype=dtype) / 1000)
    result = NativeBeatTracker._input(source)
    assert result.flags.aligned and result.flags.c_contiguous
    np.testing.assert_array_equal(result, source.astype(np.float32))


@pytest.mark.parametrize('method,size', [('push', 441), ('features', 2048),
                                         ('network', 162)])
def test_tracker_unaligned_inputs_match_aligned(model_path, method, size):
    data = np.linspace(0, .1, size, dtype=np.float32)
    with NativeBeatTracker(model_path) as actual:
        with NativeBeatTracker(model_path) as expected:
            np.testing.assert_array_equal(
                getattr(actual, method)(unaligned(data)),
                getattr(expected, method)(data))


@pytest.mark.parametrize('copier', [copy.copy, copy.deepcopy])
@pytest.mark.parametrize('closed', [False, True])
def test_tracker_cannot_duplicate_handle_ownership(model_path, copier, closed):
    with NativeBeatTracker(model_path) as tracker:
        if closed:
            tracker.close()
        with pytest.raises(TypeError, match='cannot be copied'):
            copier(tracker)
        if not closed:
            assert tracker.push(np.zeros(1, np.float32)).shape == (1, 4)


class ArrayObservations(ObservationModel):
    def densities(self, observations):
        return observations


def hmm():
    transition = TransitionModel.from_dense(
        [0, 1, 0, 1], [0, 0, 1, 1], [.8, .2, .3, .7])
    return HiddenMarkovModel(transition, ArrayObservations(
        np.array([0, 1], np.uint32)), np.array([.6, .4]))


@pytest.mark.parametrize('method', ['forward', 'forward_states'])
@pytest.mark.parametrize('field', ['states', 'pointers', 'probabilities',
                                   'observations', 'densities', 'previous'])
def test_hmm_unaligned_arrays_and_writable_state(method, field):
    actual, reference = hmm(), hmm()
    values = np.array([[.3, .7], [.9, .1], [.4, .6]])
    if field in ('states', 'pointers', 'probabilities'):
        value = getattr(actual.transition_model, field)
        setattr(actual.transition_model, field, unaligned(value))
    elif field == 'observations':
        actual.observation_model.pointers = unaligned(
            actual.observation_model.pointers)
    elif field == 'densities':
        values = unaligned(values)
    else:
        actual._prev = unaligned(actual._prev)
    previous = actual._prev
    expected = getattr(reference, method)(np.array(values), reset=False)
    result = getattr(actual, method)(values, reset=False)
    np.testing.assert_array_equal(result, expected)
    assert actual._prev is previous
    np.testing.assert_array_equal(previous, reference._prev)
    continued = getattr(actual, method)(values[:1], reset=False)
    expected = getattr(reference, method)(np.array(values[:1]), reset=False)
    np.testing.assert_array_equal(continued, expected)
    np.testing.assert_array_equal(previous, reference._prev)


def test_hmm_density_conversion_retains_native_byte_order():
    actual, reference = hmm(), hmm()
    values = np.array([[.3, .7], [.9, .1]], dtype=np.float64)
    swapped = values.astype(values.dtype.newbyteorder('S'))
    np.testing.assert_array_equal(actual.forward(swapped),
                                   reference.forward(values))
