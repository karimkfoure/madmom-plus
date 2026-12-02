Native online beat core
=======================

Python processors and the standalone C engine share frontend, neural-network, and hidden Markov model (HMM) kernels. Online beat decoding retains one posterior row instead of a frame-by-state matrix. Unsupported Python configurations use the original component implementations.

Python usage
------------

Use the existing processors for audio loading, resampling, and configurable processing::

    from madmom.features.beats import RNNBeatProcessor, DBNBeatTrackingProcessor
    activations = RNNBeatProcessor(online=True, origin='online')('audio.wav')
    beats = DBNBeatTrackingProcessor(online=True, fps=100)(activations)

Single-frame neural output retains its time axis, as in madmom 0.16.1: ``(1,)`` for one output or ``(1, N)`` for multiple outputs.

``online=True`` selects online models. ``origin='online'`` selects causal frames; the default frame origin remains unchanged. For already prepared mono float32 PCM at 44100 Hz, use the complete engine::

    from madmom.native import NativeBeatTracker
    with NativeBeatTracker(simd=True) as tracker:
        rows = tracker.push(pcm)

Each row contains time in seconds, activation, beat flag, and tempo in BPM. Empty input returns shape ``(0, 4)``. Call ``reset()`` before processing another recording.

C usage
-------

Export the installed models once::

    from madmom.native import export_model
    export_model('online.bin')

Build and install the shared and static libraries::

    cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
    cmake --build build/native --parallel 2
    cmake --install build/native --prefix build/native-install

Only ``madmom_engine.h`` defines the stable, versioned C API. The component interfaces are internal. A C client can push audio and read queued frames:

.. code-block:: c

    #include <madmom_engine.h>

    int main(void) {
        mm_engine *engine = mm_engine_create("online.bin", NULL);
        if (!engine) return 1;
        float pcm[441] = {0};
        size_t accepted = 0;
        int status = mm_engine_push(engine, pcm, 441, &accepted);
        mm_engine_frame_v1 frames[2];
        int count = mm_engine_read(engine, frames, 2);
        mm_engine_destroy(engine);
        return status != MM_ENGINE_OK || accepted != 441 || count < 0;
    }

Set ``CMAKE_PREFIX_PATH`` to the installation prefix. Use ``find_package(madmom_native 1.0 CONFIG REQUIRED)`` and link ``madmom::native`` for the shared library. For ``madmom::native_static``, enable CXX in the CMake project and set the consumer target's ``LINKER_LANGUAGE`` to ``CXX`` even if all its sources are C. The C++ linker driver supplies the runtime that the static library needs. Outside CMake, ``pkg-config --cflags --libs madmom_native`` supplies flags for the shared library.

The engine accepts chunks of at most 44100 finite samples. A frame at sample ``n`` uses samples through ``n``, with zero history before the first sample. The first frame has timestamp 0; subsequent frames are 441 samples apart. There is no capture, resampling, end padding, or flush. Chunk boundaries do not change output.

If ``MM_ENGINE_FULL`` occurs, read queued frames and retry the same chunk. If ``MM_ENGINE_CHUNK_TOO_LARGE`` occurs, split the chunk because its output exceeds the total queue capacity. A chunk of at most ``min(44100, queue_capacity * 441)`` samples fits an empty queue. Both statuses leave the input and processing state available for retry. A runtime push or decode error can change processing state; reset before reuse. Use each handle from one thread at a time. Reset clears audio history, neural state, decoder state, events, clocks, and queued frames.

Limits and numerical checks
---------------------------

The complete engine uses a fixed 2048-sample frontend and the released beat-decoder defaults. By default it uses eight float32 online networks. Reduced network counts and rounded weights can change beat events. The maximum HMM posterior is a tracker reliability value, not a calibrated music-presence probability. For 25-cell layers, the SIMD option enables paired gate projections on AVX2/FMA and AArch64 targets and a polynomial-ratio approximation for tanh. Sigmoid uses the system exponential function. The FFT uses target SIMD instructions when available.

The tests compare both public recordings with madmom 0.16.1. The fixtures retain every activation, decoded beat and peak, plus sampled feature and posterior values. The tests also compare full feature matrices and selected complete posterior rows with independent Python calculations at the same tolerances. See ``tests/data/native_0161/metadata.json`` for source revisions, hashes and tolerances.

Streaming conformance
---------------------

Run the Python and C11 comparison from the source checkout with CMake and a C11/C++17 toolchain available::

    python -m pytest tests/test_streaming_conformance.py

The test exports the eight-network model and builds a separate C executable. Both clients receive the same PCM in chunks of 1, 147, 441, and 4096 samples. The test compares frame indices, activation bits, and beat flags. A ten-frame C queue forces the client to drain the queue and retry each rejected chunk. Each client also checks replay after reset. On Linux, the test checks the process memory high-water mark during 32 replays after warm-up, with a 1 MiB allowance.

To include the standalone C test in CTest, pass the exported model to CMake::

    cmake -S native -B build/native -DMADMOM_NATIVE_TEST_ASSET="$PWD/online.bin"
    cmake --build build/native
    ctest --test-dir build/native --output-on-failure

Performance
-----------

Five paired trials compared the shared core with upstream madmom (27f032e8) on 68.5 seconds of repeated test audio. Each trial used one AMD Ryzen 9 5900X core and one BLAS thread. CPU values are median CPU seconds per audio second, excluding initialization. Memory values are peak process sizes across the trials.

.. csv-table::
    :header: "Processing mode", "CPU upstream", "CPU native", "Peak MiB upstream", "Peak MiB native"

    "Causal bulk", 0.07578, 0.00614, 480, 123
    "Frame by frame", 0.11773, 0.03892, 85, 85
