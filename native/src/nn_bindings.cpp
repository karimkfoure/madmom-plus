/* Python buffer adapters for the shared neural kernels. */
#define PY_SSIZE_T_CLEAN
#include "madmom_nn_bindings.h"
#include "madmom_nn.h"

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NPY_TARGET_VERSION NPY_1_23_API_VERSION
#include <numpy/arrayobject.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
const char *capsule_name = "madmom.neural.v1";

struct Object {
    PyObject *value = nullptr;
    Object() = default;
    explicit Object(PyObject *object, bool borrowed = false) : value(object) {
        if (borrowed) Py_XINCREF(value);
    }
    Object(const Object&) = delete;
    Object& operator=(const Object&) = delete;
    Object(Object&& other) noexcept : value(other.value) { other.value = nullptr; }
    Object& operator=(Object&& other) noexcept {
        if (this != &other) { Py_XDECREF(value); value = other.value; other.value = nullptr; }
        return *this;
    }
    ~Object() { Py_XDECREF(value); }
};

struct Buffer {
    Py_buffer value = {};
    PyArrayObject *array = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : value(other.value), array(other.array) {
        other.array = nullptr;
    }
    ~Buffer() { Py_XDECREF(array); }
    bool get(PyObject *object, bool contiguous = false, bool writable = false) {
        if (!PyArray_CheckExact(object)) return false;
        auto *source = reinterpret_cast<PyArrayObject*>(object);
        if (PyArray_TYPE(source) != NPY_FLOAT32 || !PyArray_ISNOTSWAPPED(source) ||
            PyArray_NDIM(source) < 1 ||
            (contiguous && !PyArray_IS_C_CONTIGUOUS(source)) ||
            (writable && !PyArray_ISWRITEABLE(source))) return false;
        Py_INCREF(source);
        array = source;
        value.buf = PyArray_DATA(source);
        value.len = PyArray_NBYTES(source);
        value.ndim = PyArray_NDIM(source);
        value.shape = PyArray_DIMS(source);
        value.strides = PyArray_STRIDES(source);
        value.itemsize = sizeof(float);
        return true;
    }
};

PyObject *weak_object(PyObject *weak) {
    // All calls hold the GIL. The active processing chain keeps layers alive.
#if PY_VERSION_HEX >= 0x030D0000
    PyObject *object = nullptr;
    if (PyWeakref_GetRef(weak, &object) < 0) return nullptr;
    if (!object) return Py_None;
    Py_DECREF(object);
    return object;
#else
    return PyWeakref_GetObject(weak);
#endif
}

Object attr(PyObject *owner, const char *name) {
    Object result(PyObject_GetAttrString(owner, name));
    if (!result.value) throw std::runtime_error("Invalid neural descriptor");
    return result;
}

long number(PyObject *owner, const char *name) {
    Object value = attr(owner, name);
    const long result = PyLong_AsLong(value.value);
    if (result == -1 && PyErr_Occurred())
        throw std::runtime_error("Invalid neural descriptor dimension");
    return result;
}

Object sequence(PyObject *object) {
    Object result(PySequence_Fast(object, "Neural descriptor must be a sequence"));
    if (!result.value) throw std::runtime_error("Invalid neural descriptor sequence");
    return result;
}

struct ArrayCheck {
    Object owner, name, original;
    std::vector<Py_ssize_t> shape, strides;
    size_t layer, gate;
    const float *mm_nn_gate::*member;
};
struct FunctionCheck { Object owner, name, function; };
struct TypeCheck {
    Object owner;
    unsigned int version = 0;
    std::vector<FunctionCheck> functions;

    bool valid() {
        auto *type = reinterpret_cast<PyTypeObject*>(owner.value);
        if (version && version == type->tp_version_tag) return true;
        for (const auto &check : functions) {
            Object current(PyObject_GetAttr(owner.value, check.name.value));
            if (!current.value) { PyErr_Clear(); return false; }
            if (current.value != check.function.value) return false;
        }
        version = type->tp_version_tag;
        return true;
    }
};
struct GateCheck { Object owner, name, expected; PyTypeObject *type; };
struct State {
    Object owner, name;
    size_t size = 0, layer = 0;
    bool hidden = false;
};

struct Model {
    std::vector<Object> layers;
    std::vector<PyTypeObject*> types;
    std::vector<mm_nn_layer> descriptors;
    std::vector<ArrayCheck> arrays;
    std::vector<FunctionCheck> functions;
    std::vector<TypeCheck> method_types;
    Object owner;
    PyTypeObject *owner_type;
    std::vector<GateCheck> gates;
    std::vector<State> states;
    Object array_type;

    Model(PyObject *source, PyObject *type) : array_type(type, true) {
        owner = attr(source, "owner");
        owner_type = Py_TYPE(weak_object(owner.value));
        if (!PyType_Check(type)) throw std::runtime_error("Invalid neural array type");
        Object refs = attr(source, "_layers"), descriptor_source = attr(source, "descriptors");
        Object layer_refs = sequence(refs.value), source_layers = sequence(descriptor_source.value);
        const Py_ssize_t count = PySequence_Fast_GET_SIZE(layer_refs.value);
        if (count < 1 || count != PySequence_Fast_GET_SIZE(source_layers.value))
            throw std::runtime_error("Invalid neural layer count");
        descriptors.resize(static_cast<size_t>(count));
        Object array_source = attr(source, "arrays"), state_source = attr(source, "states");
        Object source_arrays = sequence(array_source.value), source_states = sequence(state_source.value);
        Py_ssize_t array_index = 0, state_index = 0;
        size_t previous = 0;
        for (Py_ssize_t i = 0; i < count; ++i) {
            PyObject *weak = PySequence_Fast_GET_ITEM(layer_refs.value, i);
            if (!PyWeakref_CheckRef(weak)) throw std::runtime_error("Invalid neural layer reference");
            PyObject *owner = weak_object(weak);
            if (!owner || owner == Py_None) throw std::runtime_error("Expired neural layer");
            layers.emplace_back(weak, true);
            types.push_back(Py_TYPE(owner));
            // A layer remains alive through the active chain, not this cache.
            PyObject *item = PySequence_Fast_GET_ITEM(source_layers.value, i);
            mm_nn_layer &layer = descriptors[i];
            layer.kind = static_cast<int>(number(item, "kind"));
            layer.activation = static_cast<int>(number(item, "activation"));
            const long inputs = number(item, "inputs"), outputs = number(item, "outputs");
            if (inputs < 1 || outputs < 1 || layer.kind < 0 || layer.kind > 2 ||
                layer.activation < 0 || layer.activation > 5 ||
                (previous && static_cast<size_t>(inputs) != previous))
                throw std::runtime_error("Invalid neural layer dimensions");
            layer.inputs = static_cast<size_t>(inputs);
            previous = layer.outputs = static_cast<size_t>(outputs);
            Object gate_source = attr(item, "gates");
            Object source_gates = sequence(gate_source.value);
            const int gate_count = layer.kind == 2 ? 4 : 1;
            if (PySequence_Fast_GET_SIZE(source_gates.value) != gate_count)
                throw std::runtime_error("Invalid neural gate count");
            for (int j = 0; j < gate_count; ++j) {
                mm_nn_gate &gate = layer.gates[j];
                gate.activation = static_cast<int>(number(
                    PySequence_Fast_GET_ITEM(source_gates.value, j), "activation"));
                add_array(source_arrays.value, array_index, {inputs, outputs}, i, j, &mm_nn_gate::weights);
                add_array(source_arrays.value, array_index, {outputs}, i, j, &mm_nn_gate::bias);
                if (layer.kind) add_array(source_arrays.value, array_index,
                                          {outputs, outputs}, i, j, &mm_nn_gate::recurrent);
                if (layer.kind == 2) add_array(source_arrays.value, array_index,
                                               {outputs}, i, j, &mm_nn_gate::peepholes, true);
            }
            if (layer.kind) add_state(source_states.value, state_index,
                layer.outputs, static_cast<size_t>(i), true);
            if (layer.kind == 2) {
                add_state(source_states.value, state_index, layer.outputs,
                          static_cast<size_t>(i), false);
                static const char *names[] = {"input_gate", "forget_gate", "cell", "output_gate"};
                for (const char *name : names) {
                    Object current = attr(owner, name);
                    Object expected(PyWeakref_NewRef(current.value, nullptr));
                    if (!expected.value) throw std::runtime_error("Invalid neural gate reference");
                    gates.push_back({Object(weak, true), Object(PyUnicode_InternFromString(name)),
                                     std::move(expected), Py_TYPE(current.value)});
                }
            }
        }
        if (array_index != PySequence_Fast_GET_SIZE(source_arrays.value) ||
            state_index != PySequence_Fast_GET_SIZE(source_states.value))
            throw std::runtime_error("Invalid neural descriptor buffer count");
        Object function_source = attr(source, "functions");
        Object source_functions = sequence(function_source.value);
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(source_functions.value); ++i) {
            Object check = sequence(PySequence_Fast_GET_ITEM(source_functions.value, i));
            if (PySequence_Fast_GET_SIZE(check.value) != 3 ||
                !PyWeakref_CheckRef(PySequence_Fast_GET_ITEM(check.value, 0)) ||
                !PyUnicode_Check(PySequence_Fast_GET_ITEM(check.value, 1)))
                throw std::runtime_error("Invalid neural function descriptor");
            PyObject *weak = PySequence_Fast_GET_ITEM(check.value, 0);
            PyObject *object = weak_object(weak);
            FunctionCheck item{Object(weak, true),
                Object(PySequence_Fast_GET_ITEM(check.value, 1), true),
                Object(PySequence_Fast_GET_ITEM(check.value, 2), true)};
            if (object && PyType_Check(object)) {
                auto found = std::find_if(method_types.begin(), method_types.end(),
                    [&](const TypeCheck &entry) { return entry.owner.value == object; });
                if (found == method_types.end()) {
                    method_types.push_back({Object(object, true), 0, {}});
                    found = method_types.end() - 1;
                }
                if (std::none_of(found->functions.begin(), found->functions.end(),
                        [&](const FunctionCheck &entry) {
                            return entry.name.value == item.name.value;
                        })) found->functions.push_back(std::move(item));
            } else functions.push_back(std::move(item));
        }
    }

    void add_array(PyObject *source, Py_ssize_t &index,
                   std::vector<Py_ssize_t> shape, size_t layer, size_t gate,
                   const float *mm_nn_gate::*member,
                   bool optional = false) {
        if (index >= PySequence_Fast_GET_SIZE(source))
            throw std::runtime_error("Missing neural array descriptor");
        Object item = sequence(PySequence_Fast_GET_ITEM(source, index++));
        if (PySequence_Fast_GET_SIZE(item.value) != 3)
            throw std::runtime_error("Invalid neural array descriptor");
        PyObject *weak = PySequence_Fast_GET_ITEM(item.value, 0),
                 *name = PySequence_Fast_GET_ITEM(item.value, 1),
                 *original = PySequence_Fast_GET_ITEM(item.value, 2);
        if (!PyWeakref_CheckRef(weak) || !PyUnicode_Check(name) ||
            (original == Py_None && !optional))
            throw std::runtime_error("Invalid neural array reference");
        ArrayCheck check;
        check.owner = Object(weak, true);
        check.name = Object(name, true);
        check.original = Object(original, true);
        check.shape = std::move(shape);
        check.layer = layer;
        check.gate = gate;
        check.member = member;
        if (original != Py_None) {
            Buffer view;
            if (!view.get(original) || !matches(view.value, check.shape))
                throw std::runtime_error("Invalid neural array shape or dtype");
            check.strides.assign(view.value.strides, view.value.strides + view.value.ndim);
        }
        arrays.push_back(std::move(check));
    }

    void add_state(PyObject *source, Py_ssize_t &index, size_t size,
                   size_t layer, bool hidden) {
        if (index >= PySequence_Fast_GET_SIZE(source))
            throw std::runtime_error("Missing neural state descriptor");
        Object item = sequence(PySequence_Fast_GET_ITEM(source, index++));
        if (PySequence_Fast_GET_SIZE(item.value) != 2 ||
            !PyWeakref_CheckRef(PySequence_Fast_GET_ITEM(item.value, 0)) ||
            !PyUnicode_Check(PySequence_Fast_GET_ITEM(item.value, 1)))
            throw std::runtime_error("Invalid neural state descriptor");
        states.push_back({Object(PySequence_Fast_GET_ITEM(item.value, 0), true),
                          Object(PySequence_Fast_GET_ITEM(item.value, 1), true),
                          size, layer, hidden});
    }

    static bool matches(const Py_buffer &view, const std::vector<Py_ssize_t> &shape) {
        return view.ndim == static_cast<int>(shape.size()) &&
               std::equal(shape.begin(), shape.end(), view.shape);
    }
};

struct Work {
    Model &model;
    std::vector<mm_nn_layer> descriptors;
    std::vector<Object> array_copies, state_copies;
    std::vector<Buffer> buffers;
    std::vector<Object> owners;
    std::vector<std::pair<PyObject*, Object>> dictionaries;
    std::vector<Object> outputs;
    Buffer result;
    explicit Work(Model &source) : model(source), descriptors(source.descriptors) {
        buffers.reserve(source.arrays.size());
        state_copies.reserve(source.states.size());
        owners.reserve(source.layers.size());
        dictionaries.reserve(source.layers.size() + source.gates.size() + 1);
    }

    PyObject *dictionary(PyObject *owner) {
        for (const auto &entry : dictionaries)
            if (entry.first == owner) return entry.second.value;
        Object value(PyObject_GenericGetDict(owner, nullptr));
        if (!value.value) return nullptr;
        dictionaries.emplace_back(owner, std::move(value));
        return dictionaries.back().second.value;
    }

    PyObject *member(PyObject *owner, PyObject *name) {
        PyObject *dict = dictionary(owner);
        return dict ? PyDict_GetItemWithError(dict, name) : nullptr;
    }

    bool check(PyObject *layers) {
        PyObject *network = weak_object(model.owner.value);
        if (!network || network == Py_None || Py_TYPE(network) != model.owner_type)
            return false;
        Object network_dict = attr(network, "__dict__");
        if (PyDict_GetItemString(network_dict.value, "process") ||
            PyDict_GetItemString(network_dict.value, "activate") ||
            PyDict_GetItemString(network_dict.value, "reset")) return false;
        for (auto &type : model.method_types) if (!type.valid()) return false;
        Object current = sequence(layers);
        if (PySequence_Fast_GET_SIZE(current.value) != static_cast<Py_ssize_t>(model.layers.size()))
            return false;
        for (size_t i = 0; i < model.layers.size(); ++i) {
            PyObject *owner = weak_object(model.layers[i].value);
            if (!owner || owner != PySequence_Fast_GET_ITEM(current.value, i) ||
                Py_TYPE(owner) != model.types[i]) return false;
            Object dictionary = attr(owner, "__dict__");
            if (PyDict_GetItemString(dictionary.value, "activate") ||
                PyDict_GetItemString(dictionary.value, "reset")) return false;
            owners.emplace_back(owner, true);
        }
        for (const auto &check : model.functions) {
            PyObject *owner = weak_object(check.owner.value);
            if (!owner || owner == Py_None) return false;
            PyObject *value = member(owner, check.name.value);
            if (!value) { PyErr_Clear(); return false; }
            if (value != check.function.value) return false;
        }
        for (const auto &check : model.gates) {
            PyObject *owner = weak_object(check.owner.value), *expected = weak_object(check.expected.value);
            if (!owner || owner == Py_None || !expected || expected == Py_None) return false;
            PyObject *value = member(owner, check.name.value);
            if (!value) { PyErr_Clear(); return false; }
            if (value != expected || Py_TYPE(value) != check.type) return false;
            PyObject *dict = dictionary(value);
            if (!dict || PyDict_GetItemString(dict, "activate")) return false;
        }
        for (const auto &check : model.arrays) {
            PyObject *owner = weak_object(check.owner.value);
            if (!owner || owner == Py_None) return false;
            PyObject *value = member(owner, check.name.value);
            if (!value) { PyErr_Clear(); return false; }
            if (value != check.original.value) return false;
            if (value == Py_None) continue;
            if (Py_TYPE(value) != reinterpret_cast<PyTypeObject*>(model.array_type.value))
                return false;
            buffers.emplace_back();
            Buffer &source = buffers.back();
            if (!source.get(value) || !Model::matches(source.value, check.shape) ||
                !std::equal(check.strides.begin(), check.strides.end(), source.value.strides)) {
                PyErr_Clear(); return false;
            }
            const float *data = static_cast<const float*>(source.value.buf);
            if (!PyArray_IS_C_CONTIGUOUS(source.array) ||
                reinterpret_cast<uintptr_t>(data) % alignof(float)) {
                array_copies.emplace_back(PyArray_NewCopy(source.array, NPY_CORDER));
                if (!array_copies.back().value) return false;
                data = static_cast<const float*>(PyArray_DATA(
                    reinterpret_cast<PyArrayObject*>(array_copies.back().value)));
            }
            descriptors[check.layer].gates[check.gate].*check.member = data;
        }
        return true;
    }

    bool prepare(PyObject *output, size_t frames, size_t inputs, bool reset) {
        if (descriptors.front().inputs != inputs) return false;
        if (!result.get(output, true, true) || result.value.ndim != 2 ||
            result.value.shape[0] != static_cast<Py_ssize_t>(frames) ||
            result.value.shape[1] != static_cast<Py_ssize_t>(descriptors.back().outputs) ||
            reinterpret_cast<uintptr_t>(result.value.buf) % alignof(float)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "Invalid neural output buffer");
            return false;
        }
        outputs.reserve(descriptors.size());
        for (size_t i = 0; i < descriptors.size(); ++i) {
            if (i + 1 == descriptors.size()) {
                outputs.emplace_back(output, true);
            } else {
                npy_intp shape[] = {static_cast<npy_intp>(frames),
                    static_cast<npy_intp>(descriptors[i].outputs)};
                outputs.emplace_back(PyArray_SimpleNew(2, shape, NPY_FLOAT32));
                if (!outputs.back().value) return false;
            }
        }
        if (reset && frames == 0) {
            for (const auto &owner : owners) {
                Object value(PyObject_CallMethod(owner.value, "reset", nullptr));
                if (!value.value) return false;
            }
        }
        std::vector<Buffer> sources(model.states.size());
        for (size_t i = 0; i < model.states.size(); ++i) {
            const auto &state = model.states[i];
            PyObject *owner = weak_object(state.owner.value);
            if (!owner || owner == Py_None) return false;
            // Read initial state directly. A concurrent call can publish its
            // final state between a Python reset() and a later snapshot.
            PyObject *dict = dictionary(owner);
            if (!dict) return false;
            PyObject *value = reset
                ? PyDict_GetItemString(dict, state.hidden ? "init" : "cell_init")
                : PyDict_GetItemWithError(dict, state.name.value);
            if (!value) return false;
            if (Py_TYPE(value) != reinterpret_cast<PyTypeObject*>(model.array_type.value))
                return false;
            Buffer &source = sources[i];
            if (!source.get(value) || source.value.ndim != 1 ||
                source.value.shape[0] != static_cast<Py_ssize_t>(state.size)) {
                PyErr_Clear(); return false;
            }
        }
        for (size_t i = 0; i < model.states.size(); ++i) {
            const auto &state = model.states[i];
            state_copies.emplace_back(PyArray_NewCopy(sources[i].array, NPY_CORDER));
            if (!state_copies.back().value) return false;
            float *data = static_cast<float*>(PyArray_DATA(
                reinterpret_cast<PyArrayObject*>(state_copies.back().value)));
            auto &layer = descriptors[state.layer];
            if (state.hidden) layer.hidden = data;
            else layer.cell = data;
        }
        return true;
    }

    int run(const float *input, size_t frames) {
        for (size_t i = 0; i < descriptors.size(); ++i) {
            const mm_nn_layer &layer = descriptors[i];
            float *output = static_cast<float*>(PyArray_DATA(
                reinterpret_cast<PyArrayObject*>(outputs[i].value)));
            int status;
            if (layer.kind == 0) {
                status = mm_nn_dense(input, frames, layer.inputs, layer.outputs,
                    layer.gates[0].weights, layer.gates[0].bias,
                    layer.activation, output);
            } else if (layer.kind == 1) {
                status = mm_nn_recurrent(input, frames, layer.inputs,
                    layer.outputs, layer.gates[0].weights, layer.gates[0].bias,
                    layer.gates[0].recurrent, layer.activation, layer.hidden,
                    output);
            } else {
                status = mm_nn_lstm(input, frames, layer.inputs, layer.outputs,
                    layer.gates, layer.activation, layer.hidden, layer.cell,
                    output);
            }
            if (status) return status;
            input = output;
        }
        return 0;
    }

    bool publish(size_t frames) {
        if (!frames) return true;
        for (size_t i = 0; i < model.states.size(); ++i) {
            const auto &state = model.states[i];
            PyObject *owner = weak_object(state.owner.value);
            if (!owner || owner == Py_None) return false;
            Object hidden;
            PyObject *value = state_copies[i].value;
            if (state.hidden) {
                hidden = Object(PySequence_GetItem(outputs[state.layer].value,
                                                   static_cast<Py_ssize_t>(frames - 1)));
                value = hidden.value;
            }
            if (!value || PyObject_SetAttr(owner, state.name.value, value) < 0) return false;
        }
        return true;
    }
};

Model *model(PyObject *capsule) {
    return static_cast<Model*>(PyCapsule_GetPointer(capsule, capsule_name));
}
void destroy_model(PyObject *capsule) { delete model(capsule); }

PyObject *configure(PyObject*, PyObject *args) {
    PyObject *source, *array_type;
    if (!PyArg_ParseTuple(args, "OO", &source, &array_type)) return nullptr;
    try {
        std::unique_ptr<Model> value(new Model(source, array_type));
        PyObject *result = PyCapsule_New(value.get(), capsule_name, destroy_model);
        if (result) value.release();
        return result;
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch (const std::exception &error) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject *process_many(PyObject*, PyObject *args) {
    PyObject *capsules, *layers, *input, *outputs;
    int reset;
    if (!PyArg_ParseTuple(args, "OOOOp", &capsules, &layers, &input, &outputs, &reset)) return nullptr;
    try {
        Object models = sequence(capsules), chains = sequence(layers), results = sequence(outputs);
        const Py_ssize_t count = PySequence_Fast_GET_SIZE(models.value);
        if (count < 1 || PySequence_Fast_GET_SIZE(chains.value) != count ||
            PySequence_Fast_GET_SIZE(results.value) != count) {
            PyErr_SetString(PyExc_ValueError, "Neural ensemble buffer counts differ"); return nullptr;
        }
        Buffer data;
        if (!data.get(input, true) || data.value.ndim != 2 || data.value.shape[1] < 1 ||
            reinterpret_cast<uintptr_t>(data.value.buf) % alignof(float)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "Invalid neural input buffer");
            return nullptr;
        }
        const size_t frames = data.value.shape[0];
        const size_t inputs = data.value.shape[1];
        std::vector<std::unique_ptr<Work>> work;
        std::vector<PyObject*> stateful;
        work.reserve(static_cast<size_t>(count));
        for (Py_ssize_t i = 0; i < count; ++i) {
            Model *state = model(PySequence_Fast_GET_ITEM(models.value, i));
            if (!state) return nullptr;
            work.emplace_back(new Work(*state));
            if (!work.back()->check(PySequence_Fast_GET_ITEM(chains.value, i))) {
                if (PyErr_Occurred()) return nullptr;
                return PyLong_FromSsize_t(i);
            }
            for (size_t layer = 0; layer < state->descriptors.size(); ++layer) {
                if (!state->descriptors[layer].kind) continue;
                PyObject *owner = weak_object(state->layers[layer].value);
                if (std::find(stateful.begin(), stateful.end(), owner) != stateful.end())
                    Py_RETURN_NONE;
                stateful.push_back(owner);
            }
        }
        // Validate every model before reset or arithmetic, so stale descriptors
        // can be rebuilt without consuming a frame in any ensemble member.
        for (Py_ssize_t i = 0; i < count; ++i) {
            if (!work[i]->prepare(PySequence_Fast_GET_ITEM(results.value, i),
                                  frames, inputs, reset != 0)) {
                if (PyErr_Occurred()) return nullptr;
                return PyLong_FromSsize_t(i);
            }
        }
        int status = 0;
        Py_BEGIN_ALLOW_THREADS
        for (auto &item : work) {
            status = item->run(static_cast<const float*>(data.value.buf),
                               frames);
            if (status) break;
        }
        Py_END_ALLOW_THREADS
        if (status) { PyErr_SetString(PyExc_RuntimeError, "Native neural kernel failed"); return nullptr; }
        for (auto &item : work) if (!item->publish(frames)) return nullptr;
        return PyLong_FromLong(-1);
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch (const std::exception &error) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"mm_nn_configure", configure, METH_VARARGS,
     "Create a checked neural descriptor cache without copying model weights."},
    {"mm_nn_process_many", process_many, METH_VARARGS,
     "Validate buffers, run shared neural kernels, and publish layer states."},
    {nullptr, nullptr, 0, nullptr}
};
}

int mm_nn_register(PyObject *module) {
    if (_import_array() < 0) return -1;
    return PyModule_AddFunctions(module, methods);
}
