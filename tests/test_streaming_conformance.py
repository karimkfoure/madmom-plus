"""Compare the Python tracker with a separately linked C11 executable."""

from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from madmom.native import NativeBeatTracker, export_model


def pcm_signal():
    indices = np.arange(44100 + 137)
    return ((indices * 37 % 251 - 125) *
            np.where(indices % 11025 < 600, 1 / 128, 1 / 8192)).astype(np.float32)


@pytest.fixture(scope='module')
def stream(tmp_path_factory):
    cmake = shutil.which('cmake')
    if not cmake:
        pytest.skip('cross-language conformance requires CMake')
    directory = tmp_path_factory.mktemp('conformance')
    source = Path(__file__).resolve().parents[1] / 'native'
    model = str(directory / 'online.bin')
    export_model(model)
    subprocess.run([cmake, '-S', str(source), '-B', str(directory),
                    '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=ON',
                    '-DMADMOM_NATIVE_TEST_ASSET=' + model], check=True)
    subprocess.run([cmake, '--build', str(directory), '--config', 'Release',
                    '--target', 'madmom_conformance'], check=True)
    exe = 'madmom_conformance' + ('.exe' if sys.platform == 'win32' else '')
    binary, = directory.rglob(exe)
    output = directory / 'frames.txt'
    subprocess.run([binary, model, output], check=True)
    return model, pcm_signal(), np.loadtxt(output, dtype=np.uint64)


@pytest.mark.parametrize('chunk', [1, 147, 441, 4096])
def test_c_and_python_replay(stream, chunk):
    model, pcm, frames = stream
    with NativeBeatTracker(model, simd=True) as tracker:
        reference = tracker.push(pcm)
        tracker.reset()
        pieces = []
        for start in range(0, len(pcm), chunk):
            rows = tracker.push(pcm[start:start + chunk])
            if len(rows):
                pieces.append(rows)
    replay = np.concatenate(pieces)
    np.testing.assert_array_equal(replay.view(np.uint64), reference.view(np.uint64))
    np.testing.assert_array_equal(frames[:, 0], np.arange(len(replay)) * 441)
    np.testing.assert_array_equal(replay[:, 0], frames[:, 0] / 44100)
    np.testing.assert_array_equal(replay[:, 1].astype(np.float32).view(np.uint32), frames[:, 1])
    np.testing.assert_array_equal(replay[:, 2], frames[:, 2])


def check_peak_memory(model):
    def memory_kib():
        status = Path('/proc/self/status').read_text().splitlines()
        return {row.split()[0]: int(row.split()[1]) for row in status
                if row.startswith(('VmHWM:', 'VmRSS:'))}

    pcm = pcm_signal()
    with NativeBeatTracker(model, simd=True) as tracker:
        for i in range(48):
            tracker.reset()
            for start in range(0, len(pcm), 4096):
                tracker.push(pcm[start:start + 4096])
            if i == 15:
                warm = memory_kib()
        final = memory_kib()
        for key in ('VmHWM:', 'VmRSS:'):
            assert final[key] <= warm[key] + 1024, (key, warm, final)


@pytest.mark.skipif(sys.platform != 'linux', reason='uses Linux process memory statistics')
def test_python_stream_peak_memory(stream):
    # A fresh interpreter prevents an earlier test from masking RSS growth.
    model, _, _ = stream
    subprocess.run([sys.executable, '-m', 'tests.test_streaming_conformance', model],
                   cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == '__main__':
    check_peak_memory(sys.argv[1])
