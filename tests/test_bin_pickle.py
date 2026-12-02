"""Run saved processor pipelines through PickleProcessor."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from madmom.features import ActivationsProcessor
from madmom.features.onsets import OnsetPeakPickingProcessor
from madmom.io import write_events
from madmom.processors import IOProcessor


@pytest.mark.parametrize('legacy', [False, True])
def test_pickle_processor_saved_pipeline(tmp_path, legacy):
    processor = IOProcessor([
        ActivationsProcessor(mode='r', fps=100),
        OnsetPeakPickingProcessor(threshold=0.5, fps=100)], write_events)
    processor.stack = np.dstack
    payload = pickle.dumps(processor, protocol=2)
    if legacy:
        reference = np.dstack.__module__.encode('ascii') + b'\ndstack\n'
        assert reference in payload
        payload = payload.replace(reference,
                                  b'numpy.lib.shape_base\ndstack\n')
    saved_processor = tmp_path / 'processor.pkl'
    saved_processor.write_bytes(payload)
    activations = tmp_path / 'activations.npy'
    np.save(str(activations), [0, 0.8, 0, 0, 0, 0.9])
    output = tmp_path / 'onsets.txt'
    program = (Path(__file__).resolve().parent.parent /
               'bin' / 'PickleProcessor')
    subprocess.run([sys.executable, str(program), str(saved_processor),
                    'single', str(activations), '-j', '1', '-o', str(output)],
                   check=True, capture_output=True, text=True)
    np.testing.assert_allclose(np.loadtxt(str(output)), [0.01, 0.05])
