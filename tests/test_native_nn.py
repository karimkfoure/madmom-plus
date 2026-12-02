"""Verify native neural kernels through the unchanged public layer API."""

import gc
import pickle
import weakref
from unittest.mock import patch

import numpy as np
import pytest

try:
    from numpy.exceptions import AxisError
except ImportError:
    from numpy import AxisError

from madmom.ml.nn import NeuralNetwork
from madmom.ml.nn import _native
from madmom.ml.nn.activations import linear, relu, sigmoid, softmax, tanh
from madmom.ml.nn.layers import (
    Cell,
    FeedForwardLayer,
    Gate,
    LSTMLayer,
    RecurrentLayer,
)


def _lstm(rng, inputs=5, outputs=7, peepholes=True):
    def weights(shape):
        return (rng.standard_normal(shape) * 0.15).astype(np.float32)

    def gate():
        return Gate(
            weights((inputs, outputs)),
            weights((outputs,)),
            weights((outputs, outputs)),
            weights((outputs,)) if peepholes else None,
        )

    return LSTMLayer(
        gate(),
        gate(),
        Cell(
            weights((inputs, outputs)),
            weights((outputs,)),
            weights((outputs, outputs)),
        ),
        gate(),
    )


def _python(network, data, reset=True):
    # Disable dispatch, so this uses the retained upstream layer arithmetic.
    with patch.object(_native, 'network', return_value=None):
        return network(data, reset=reset)


def _stateful_layer(kind, size=3):
    if kind == 'lstm':
        return _lstm(np.random.default_rng(400), inputs=size, outputs=size)
    return RecurrentLayer(
        np.eye(size, dtype=np.float32),
        np.zeros(size, np.float32),
        np.eye(size, dtype=np.float32),
        activation_fn=None,
    )


@pytest.mark.parametrize('kind', ['recurrent', 'lstm'])
@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('reset', [False, True])
def test_duplicate_stateful_layer_falls_back_before_state_changes(
    kind, cached, reset
):
    actual = NeuralNetwork([_stateful_layer(kind), _stateful_layer(kind)])
    reference = NeuralNetwork([_stateful_layer(kind), _stateful_layer(kind)])
    data = np.ones((2, 3), np.float32)
    if cached:
        actual(data)
        _python(reference, data)
    actual.layers[1] = actual.layers[0]
    reference.layers[1] = reference.layers[0]
    layer = actual.layers[0]
    previous_object = layer._prev
    previous = layer._prev.copy()
    cell_object = layer._state if kind == 'lstm' else None
    cell = layer._state.copy() if kind == 'lstm' else None
    assert _native.network(actual, actual.layers, data, reset) is None
    assert layer._prev is previous_object
    np.testing.assert_array_equal(layer._prev, previous)
    if cell is not None:
        assert layer._state is cell_object
        np.testing.assert_array_equal(layer._state, cell)
    expected = _python(reference, data, reset=reset)
    np.testing.assert_allclose(
        actual(data, reset=reset), expected, atol=2e-6, rtol=2e-5
    )
    np.testing.assert_allclose(
        layer._prev, reference.layers[0]._prev, atol=2e-6, rtol=2e-5
    )
    if cell is not None:
        np.testing.assert_allclose(
            layer._state, reference.layers[0]._state, atol=2e-6, rtol=2e-5
        )


@pytest.mark.parametrize('kind', ['recurrent', 'lstm'])
@pytest.mark.parametrize('path', ['layer', 'network'])
@pytest.mark.parametrize('frames', [1, 4])
@pytest.mark.parametrize('size', [1, 3])
def test_output_and_hidden_state_share_storage_like_python(
    kind, path, frames, size
):
    actual_layer, reference_layer = (
        _stateful_layer(kind, size),
        _stateful_layer(kind, size),
    )
    actual = actual_layer if path == 'layer' else NeuralNetwork([actual_layer])
    reference = (
        reference_layer
        if path == 'layer'
        else NeuralNetwork([reference_layer])
    )
    data = np.ones((frames, size), np.float32)
    output, expected = actual(data), _python(reference, data)
    assert np.shares_memory(output, actual_layer._prev)
    assert np.shares_memory(expected, reference_layer._prev)
    output[-1] = expected[-1] = 7
    np.testing.assert_array_equal(actual_layer._prev, reference_layer._prev)
    zeros = np.zeros_like(data)
    continued = actual(zeros, reset=False)
    continued_reference = _python(reference, zeros, reset=False)
    np.testing.assert_allclose(
        continued, continued_reference, atol=2e-6, rtol=2e-5
    )
    actual_layer._prev[:] = reference_layer._prev[:] = -0.5
    np.testing.assert_array_equal(continued[-1], continued_reference[-1])
    np.testing.assert_array_equal(continued[-1], -0.5)
    np.testing.assert_allclose(
        actual(zeros, reset=False),
        _python(reference, zeros, reset=False),
        atol=2e-6,
        rtol=2e-5,
    )
    if kind == 'lstm':
        assert not np.shares_memory(output, actual_layer._state)


@pytest.mark.parametrize('kind', ['recurrent', 'lstm'])
def test_intermediate_hidden_state_keeps_python_output_storage(kind):
    def network():
        return NeuralNetwork(
            [
                _stateful_layer(kind),
                _stateful_layer(kind),
                FeedForwardLayer(
                    np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
                ),
            ]
        )

    actual, reference = network(), network()
    data = np.ones((4, 3), np.float32)
    output, expected = actual(data), _python(reference, data)
    np.testing.assert_allclose(output, expected, atol=2e-6, rtol=2e-5)
    for layer, original in zip(actual.layers[:2], reference.layers[:2]):
        assert layer._prev.base.shape == original._prev.base.shape
        assert not np.shares_memory(output, layer._prev)
        layer._prev.base[-1] = original._prev.base[-1] = 0.25
    np.testing.assert_allclose(
        actual(data, reset=False),
        _python(reference, data, reset=False),
        atol=2e-6,
        rtol=2e-5,
    )


@pytest.mark.parametrize(
    'activation', [None, linear, tanh, sigmoid, relu, softmax]
)
def test_dense_native_parity_and_mutation(activation):
    rng = np.random.default_rng(5)
    layer = FeedForwardLayer(
        rng.normal(size=(5, 7)).astype(np.float32),
        rng.normal(size=7).astype(np.float32),
        activation,
    )
    network = NeuralNetwork([layer])
    data = rng.normal(size=(13, 5)).astype(np.float32)
    expected = _python(network, data)
    assert (
        network in _native._MODELS
        or _native.network(network, [layer], data, True) is not None
    )
    np.testing.assert_allclose(network(data), expected, atol=2e-6, rtol=2e-5)
    layer.weights[0] *= 2
    np.testing.assert_allclose(
        network(data), _python(network, data), atol=2e-6, rtol=2e-5
    )
    layer.weights = layer.weights.copy(order='F')
    network(data)
    layer.weights[1] *= 2
    np.testing.assert_allclose(
        network(data), _python(network, data), atol=2e-6, rtol=2e-5
    )


@pytest.mark.parametrize('peepholes', [False, True])
def test_lstm_network_native_parity_stream_reset_and_pickle(peepholes):
    rng = np.random.default_rng(17)
    layer = _lstm(rng, peepholes=peepholes)
    network = NeuralNetwork(
        [
            layer,
            FeedForwardLayer(
                rng.normal(size=(7, 2)).astype(np.float32),
                np.zeros(2, np.float32),
                sigmoid,
            ),
        ]
    )
    data = rng.normal(size=(31, 5)).astype(np.float32)
    expected = _python(network, data)
    assert _native.network(network, network.layers, data, True) is not None
    np.testing.assert_allclose(network(data), expected, atol=2e-6, rtol=2e-5)
    states = (layer._prev.copy(), layer._state.copy())
    network.reset()
    streamed = np.vstack([network(frame, reset=False) for frame in data])
    np.testing.assert_allclose(streamed, expected, atol=2e-6, rtol=2e-5)
    np.testing.assert_array_equal(layer._prev, states[0])
    np.testing.assert_array_equal(layer._state, states[1])
    np.testing.assert_array_equal(layer.init, np.zeros(7, np.float32))
    np.testing.assert_array_equal(layer.cell_init, np.zeros(7, np.float32))
    restored = pickle.loads(pickle.dumps(network))
    np.testing.assert_array_equal(restored(data), network(data))
    assert network(data[:0]).shape == (0, 2)


def test_lstm_gate_replacement_and_strided_model_mutation():
    rng = np.random.default_rng(9)
    layer = _lstm(rng)
    network = NeuralNetwork([layer])
    data = rng.normal(size=(12, 10)).astype(np.float32)[:, ::2]
    network(data)
    layer.input_gate = _lstm(rng).input_gate
    layer.cell.weights = layer.cell.weights.copy(order='F')
    network(data)
    layer.cell.weights[:, 0] *= -2
    np.testing.assert_allclose(
        network(data), _python(network, data), atol=2e-6, rtol=2e-5
    )


def test_recurrent_native_parity_and_custom_initial_state():
    rng = np.random.default_rng(3)
    layer = RecurrentLayer(
        rng.normal(size=(5, 7)).astype(np.float32) * 0.1,
        np.zeros(7, np.float32),
        rng.normal(size=(7, 7)).astype(np.float32) * 0.1,
    )
    network = NeuralNetwork([layer])
    data = rng.normal(size=(19, 5)).astype(np.float32)
    np.testing.assert_allclose(
        network(data), _python(network, data), atol=2e-6, rtol=2e-5
    )
    initial = np.ones(7, np.float32)
    layer.reset(initial)
    expected = _python(network, data, reset=False)
    layer.reset(initial)
    np.testing.assert_allclose(
        network(data, reset=False), expected, atol=2e-6, rtol=2e-5
    )
    np.testing.assert_array_equal(initial, np.ones(7, np.float32))


def test_unsupported_custom_activation_and_float64_keep_python_behavior():
    layer = FeedForwardLayer(
        np.eye(3, dtype=np.float32),
        np.zeros(3, np.float32),
        lambda x, out: np.square(x, out=out),
    )
    data = np.ones((2, 3), np.float32)
    assert _native.network(layer, (layer,), data, False) is None
    np.testing.assert_array_equal(layer(data), data)
    layer.activation_fn = linear
    assert (
        _native.network(layer, (layer,), data.astype(np.float64), False)
        is None
    )
    assert layer(data.astype(np.float64)).dtype == np.float64


def test_layer_cache_does_not_retain_unused_models():
    layer = FeedForwardLayer(
        np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
    )
    layer(np.ones((1, 3), np.float32))
    reference = weakref.ref(layer)
    del layer
    gc.collect()
    assert reference() is None


def test_direct_layer_api_uses_native_kernels_and_preserves_old_state():
    rng = np.random.default_rng(29)
    layer = _lstm(rng)
    data = rng.normal(size=(11, 5)).astype(np.float32)
    expected = _python(NeuralNetwork([layer]), data)
    extension = _native._extension()
    with patch.object(
        extension, 'mm_nn_process_many', wraps=extension.mm_nn_process_many
    ) as binding:
        result = layer(data)
        assert binding.call_count == 1
    np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-5)
    previous = layer._prev
    previous_copy = previous.copy()
    state = layer._state
    state_copy = state.copy()
    layer(data, reset=False)
    np.testing.assert_array_equal(previous, previous_copy)
    np.testing.assert_array_equal(state, state_copy)


def test_single_frame_prediction_keeps_the_release_time_axis():
    layer = FeedForwardLayer(
        np.ones((3, 1), np.float32), np.zeros(1, np.float32)
    )
    network = NeuralNetwork([layer])
    assert network(np.zeros((1, 3), np.float32)).shape == (1,)
    assert network(np.zeros((1, 3), np.float64)).shape == (1,)
    multi = NeuralNetwork(
        [
            FeedForwardLayer(
                np.ones((3, 2), np.float32), np.zeros(2, np.float32)
            )
        ]
    )
    assert multi(np.zeros((1, 3), np.float32)).shape == (1, 2)


def test_invalid_recurrent_activation_configurations_keep_their_errors():
    data = np.zeros((2, 5), np.float32)
    lstm = _lstm(np.random.default_rng(7))
    lstm.activation_fn = None
    assert _native.network(lstm, (lstm,), data, True) is None
    with pytest.raises(TypeError):
        lstm(data)
    lstm.activation_fn = tanh
    lstm.input_gate.activation_fn = None
    assert _native.network(lstm, (lstm,), data, True) is None
    with pytest.raises(TypeError):
        lstm(data)
    recurrent = RecurrentLayer(
        np.zeros((5, 3), np.float32),
        np.zeros(3, np.float32),
        np.zeros((3, 3), np.float32),
        softmax,
    )
    assert _native.network(recurrent, (recurrent,), data, True) is None
    with pytest.raises(AxisError):
        recurrent(data)


@pytest.mark.parametrize(
    'name', ['input_gate', 'forget_gate', 'cell', 'output_gate']
)
@pytest.mark.parametrize('mode', ['instance', 'subclass', 'class'])
@pytest.mark.parametrize('cached', [False, True])
def test_custom_lstm_gates_keep_python_behavior(
    name, mode, cached, monkeypatch
):
    layer = _lstm(np.random.default_rng(42))
    network = NeuralNetwork([layer])
    data = np.random.default_rng(52).normal(size=(3, 5)).astype(np.float32)
    if cached:
        network(data)
    gate = getattr(layer, name)
    calls = []

    def activate(*args):
        calls.append(True)
        return np.zeros(7, np.float32)

    if mode == 'instance':
        gate.activate = activate
    elif mode == 'subclass':
        gate.__class__ = type(
            'CustomGate', (type(gate),), {'activate': activate}
        )
    else:
        monkeypatch.setattr(type(gate), 'activate', activate)
    expected = _python(network, data)
    calls.clear()
    np.testing.assert_allclose(network(data), expected, atol=2e-6, rtol=2e-5)
    assert calls
    assert _native.network(network, network.layers, data, True) is None


@pytest.mark.parametrize('kind', ['dense', 'recurrent', 'lstm'])
@pytest.mark.parametrize('method', ['activate', 'reset'])
@pytest.mark.parametrize('cached', [False, True])
def test_custom_layer_methods_keep_python_behavior(
    kind, method, cached, monkeypatch
):
    rng = np.random.default_rng(43)
    if kind == 'lstm':
        layer = _lstm(rng)
    elif kind == 'recurrent':
        layer = RecurrentLayer(
            np.eye(5, dtype=np.float32),
            np.zeros(5, np.float32),
            np.eye(5, dtype=np.float32),
        )
    else:
        layer = FeedForwardLayer(
            np.eye(5, dtype=np.float32), np.zeros(5, np.float32)
        )
    network = NeuralNetwork([layer])
    data = rng.normal(size=(3, 5)).astype(np.float32)
    if cached:
        network(data)
    original = getattr(type(layer), method)
    calls = []

    def custom(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(layer), method, custom)
    expected = _python(network, data)
    calls.clear()
    np.testing.assert_allclose(network(data), expected, atol=2e-6, rtol=2e-5)
    if method == 'activate' or kind != 'dense':
        assert calls
    assert _native.network(network, network.layers, data, True) is None


def test_array_subclasses_keep_python_operations():
    class OffsetArray(np.ndarray):
        def __array_finalize__(self, source):
            pass

        def __array_function__(self, function, types, args, kwargs):
            result = super().__array_function__(function, types, args, kwargs)
            return result + 1 if function is np.dot else result

    layer = FeedForwardLayer(
        np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
    )
    data = np.ones((2, 3), np.float32)
    layer(data)
    layer.weights = layer.weights.view(OffsetArray)
    expected = _python(NeuralNetwork([layer]), data)
    np.testing.assert_array_equal(layer(data), expected)
    assert _native.network(layer, (layer,), data, False) is None
    layer.weights = np.asarray(layer.weights)
    data = data.view(OffsetArray)
    np.testing.assert_array_equal(
        layer(data), _python(NeuralNetwork([layer]), data)
    )
    assert _native.network(layer, (layer,), data, False) is None


def test_gate_class_override_before_dispatch_import_keeps_python_behavior():
    import subprocess
    import sys

    script = """
import sys
from unittest.mock import patch
import numpy as np
from madmom.ml.nn import NeuralNetwork
from madmom.ml.nn.layers import Gate
from tests.test_native_nn import _lstm
sys.modules.pop('madmom.ml.nn._native', None)
import madmom.ml.nn
madmom.ml.nn.__dict__.pop('_native', None)
calls = []
Gate.activate = lambda *args: calls.append(True) or np.zeros(7, np.float32)
network = NeuralNetwork([_lstm(np.random.default_rng(42))])
data = np.ones((3, 5), np.float32)
actual = network(data)
assert calls
from madmom.ml.nn import _native
with patch.object(_native, 'network', return_value=None):
    expected = network(data)
np.testing.assert_array_equal(actual, expected)
"""
    subprocess.run([sys.executable, '-c', script], check=True)


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('kind', ['layer', 'network'])
def test_unhashable_subclasses_keep_python_behavior(kind, cached):
    class Dense(FeedForwardLayer):
        __hash__ = None

    class Network(NeuralNetwork):
        __hash__ = None

    weights = np.eye(3, dtype=np.float32)
    bias = np.zeros(3, np.float32)
    data = np.ones((2, 3), np.float32)
    if kind == 'layer':
        value = Dense(weights, bias)
        reference = NeuralNetwork([value])
    else:
        value = Network([FeedForwardLayer(weights, bias)])
        reference = value
    if cached:
        value(data)
    np.testing.assert_array_equal(value(data), _python(reference, data))


def test_cached_array_dtype_edits_keep_python_behavior():
    layer = FeedForwardLayer(
        np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
    )
    data = np.ones((2, 3), np.float32)
    layer(data)
    layer.weights.dtype = np.int32
    np.testing.assert_array_equal(
        layer(data), _python(NeuralNetwork([layer]), data)
    )


def test_25_cell_tanh_error_across_saturation_boundary():
    values = np.linspace(-12, 12, 100000, dtype=np.float32).reshape(-1, 25)
    layer = FeedForwardLayer(np.eye(25, dtype=np.float32),
                             np.zeros(25, dtype=np.float32), tanh)
    output = layer(values)
    assert np.max(np.abs(output - np.tanh(values.astype(np.float64)))) < 1e-5
