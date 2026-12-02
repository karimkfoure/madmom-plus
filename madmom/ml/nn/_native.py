"""Call native float32 kernels while retaining Python layer and model state.

The descriptor cache records model arrays and layer metadata.
It detects replaced model arrays. Writes to existing arrays remain visible.
Unsupported dtypes and activation functions use the corresponding Python
implementation because those operations do not have native kernels.
"""

from functools import lru_cache
from types import SimpleNamespace
from weakref import WeakKeyDictionary, ref

import numpy as np

from . import NeuralNetwork, activations, _NATIVE_METHODS as _NETWORK_METHODS
from ...processors import ParallelProcessor
from .layers import (
    Cell,
    FeedForwardLayer,
    Gate,
    LSTMLayer,
    RecurrentLayer,
    _NATIVE_METHODS as _LAYER_METHODS,
)


_METHODS = dict(_NETWORK_METHODS)
_METHODS.update(_LAYER_METHODS)


_FLOAT32 = np.dtype(np.float32)
_ACTIVATIONS = {
    None: 0,
    activations.linear: 0,
    activations.tanh: 1,
    np.tanh: 1,
    activations.sigmoid: 2,
    activations.relu: 3,
    activations.elu: 4,
    activations.softmax: 5,
}


@lru_cache(maxsize=1)
def _extension():
    from ... import _native

    return _native


class _Unsupported(Exception):
    pass


class _Stale(Exception):
    pass


class _Model:
    def __init__(self, layers, owner):
        self._layers = tuple(ref(layer) for layer in layers)
        self.arrays = []
        self.functions = []
        self.states = []
        self._capsule = None
        self.descriptors = []
        self.owner = ref(owner)
        if type(owner) is NeuralNetwork:
            self.methods(owner)
        previous = None
        for layer in layers:
            self.methods(layer)
            descriptor = SimpleNamespace(gates=[])
            self.descriptors.append(descriptor)
            if type(layer) is LSTMLayer:
                descriptor.kind = 2
                gates = (
                    layer.input_gate,
                    layer.forget_gate,
                    layer.cell,
                    layer.output_gate,
                )
                shape = layer.cell.weights.shape
            elif type(layer) in (FeedForwardLayer, RecurrentLayer):
                descriptor.kind = 1 if type(layer) is RecurrentLayer else 0
                gates = (layer,)
                shape = layer.weights.shape
            else:
                raise _Unsupported
            if len(shape) != 2 or not all(shape):
                raise _Unsupported
            descriptor.inputs, descriptor.outputs = shape
            if previous is not None and previous != descriptor.inputs:
                raise _Unsupported
            previous = descriptor.outputs
            try:
                descriptor.activation = _ACTIVATIONS[layer.activation_fn]
            except (KeyError, TypeError):
                raise _Unsupported
            if descriptor.kind and descriptor.activation == 5:
                raise _Unsupported
            if descriptor.kind == 2 and layer.activation_fn is None:
                raise _Unsupported
            self.functions.append(
                (ref(layer), 'activation_fn', layer.activation_fn)
            )
            for gate_index, gate in enumerate(gates):
                if descriptor.kind == 2 and (
                    type(gate) is not (Cell if gate_index == 2 else Gate)
                    or 'activate' in gate.__dict__
                ):
                    raise _Unsupported
                if descriptor.kind == 2:
                    self.methods(gate)
                target = SimpleNamespace(activation=0)
                descriptor.gates.append(target)
                self.array(gate, 'weights', shape)
                self.array(gate, 'bias', (shape[1],))
                if descriptor.kind:
                    self.array(
                        gate, 'recurrent_weights', (shape[1], shape[1])
                    )
                if descriptor.kind == 2:
                    self.array(
                        gate, 'peephole_weights', (shape[1],), optional=True
                    )
                    try:
                        target.activation = _ACTIVATIONS[gate.activation_fn]
                    except (KeyError, TypeError):
                        raise _Unsupported
                    self.functions.append(
                        (ref(gate), 'activation_fn', gate.activation_fn)
                    )
                    # Gate.activate applies its function to a vector. Softmax
                    # requires a matrix, so its existing error must remain.
                    if target.activation == 5 or gate.activation_fn is None:
                        raise _Unsupported
            if descriptor.kind:
                self.state(layer, '_prev', shape[1])
            if descriptor.kind == 2:
                self.state(layer, '_state', shape[1])

    def methods(self, owner):
        methods = _METHODS.get(type(owner))
        if methods is None:
            raise _Unsupported
        for name, expected in methods.items():
            if (
                name in owner.__dict__
                or getattr(type(owner), name) is not expected
            ):
                raise _Unsupported
            self.functions.append((ref(type(owner)), name, expected))

    def array(self, owner, name, shape, optional=False):
        original = getattr(owner, name, None)
        if not (original is None and optional) and (
            type(original) is not np.ndarray
            or original.dtype != np.float32
            or original.shape != shape
        ):
            raise _Unsupported
        self.arrays.append((ref(owner), name, original))

    def state(self, owner, name, size):
        original = getattr(owner, name)
        if (
            type(original) is not np.ndarray
            or original.dtype != np.float32
            or original.shape != (size,)
        ):
            raise _Unsupported
        self.states.append((ref(owner), name))

    def run(self, data, reset, layers=None):
        if not self.descriptors or data.shape[1] != self.descriptors[0].inputs:
            raise _Unsupported
        result = np.empty(
            (len(data), self.descriptors[-1].outputs), np.float32
        )
        data = _input(data)
        status = _extension().mm_nn_process_many(
            (self.capsule(),),
            (
                layers
                if layers is not None
                else tuple(layer() for layer in self._layers),
            ),
            data,
            (result,),
            reset,
        )
        if status is None:
            raise _Unsupported
        if status >= 0:
            raise _Stale
        return result

    def capsule(self):
        if self._capsule is None:
            self._capsule = _extension().mm_nn_configure(self, np.ndarray)
        return self._capsule


_MODELS = WeakKeyDictionary()


def _input(data):
    data = np.ascontiguousarray(data)
    return data if data.flags.aligned else data.copy()


def network(owner, layers, data, reset):
    """Return native output, or None when this model has no matching kernel."""
    if (
        type(owner)
        not in (NeuralNetwork, FeedForwardLayer, RecurrentLayer, LSTMLayer)
        or type(data) is not np.ndarray
        or data.dtype != _FLOAT32
    ):
        return None
    data = np.atleast_2d(data)
    if data.ndim != 2:
        return None
    try:
        model = _MODELS.get(owner)
        if model is None:
            model = _Model(layers, owner)
            _MODELS[owner] = model
        try:
            return model.run(data, reset, layers)
        except _Stale:
            model = _Model(layers, owner)
            _MODELS[owner] = model
            try:
                return model.run(data, reset, layers)
            except _Stale:
                return None
    except _Unsupported:
        return None


def _standard_methods(owner, cls):
    return type(owner) is cls and all(
        name not in owner.__dict__ and getattr(cls, name) is expected
        for name, expected in _METHODS[cls].items()
    )


def ensemble(parallel, data, reset):
    """Run ordinary sequential ensemble members through one buffer adapter."""
    if (
        type(data) is not np.ndarray
        or data.dtype != _FLOAT32
        or data.ndim > 2
        or parallel.map is not map
        or not _standard_methods(parallel, ParallelProcessor)
    ):
        return None
    networks = parallel.processors
    if not networks or any(
        type(item) is not NeuralNetwork for item in networks
    ):
        return None
    data = _input(np.atleast_2d(data))
    try:
        models = []
        chains = []
        for item in networks:
            model = _MODELS.get(item)
            if model is None:
                model = _Model(item.layers, item)
                _MODELS[item] = model
            if (
                not model.descriptors
                or model.descriptors[0].inputs != data.shape[1]
            ):
                return None
            models.append(model)
            chains.append(item.layers)
        for _ in range(len(models) + 1):
            results = [
                np.empty(
                    (len(data), model.descriptors[-1].outputs), np.float32
                )
                for model in models
            ]
            stale = _extension().mm_nn_process_many(
                tuple(model.capsule() for model in models),
                chains,
                data,
                results,
                reset,
            )
            if stale is None:
                return None
            if stale < 0:
                return [
                    value.ravel() if value.shape[1] == 1 else value
                    for value in results
                ]
            models[stale] = _Model(networks[stale].layers, networks[stale])
            _MODELS[networks[stale]] = models[stale]
        return None
    except _Unsupported:
        return None


def layer(owner, data, reset=False):
    """Process one layer through the same kernel used by whole networks."""
    if (
        isinstance(data, np.ndarray)
        and data.ndim == 1
        and owner.activation_fn is activations.softmax
    ):
        return None
    result = network(owner, (owner,), data, reset)
    if result is not None and isinstance(data, np.ndarray) and data.ndim == 1:
        result = result[0]
    return result
