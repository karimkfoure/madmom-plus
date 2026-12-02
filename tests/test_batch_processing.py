"""Batch processing must release workers and propagate processor errors."""

import multiprocessing as mp
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from madmom.processors import process_batch


def _write_file(infile, outfile, **kwargs):
    Path(outfile).write_text(infile)


def _fail_first(infile, outfile, **kwargs):
    if infile == 'first.wav':
        raise ValueError('processing failed')
    _write_file(infile, outfile)


class _UnpickleableError(ValueError):
    def __init__(self):
        super().__init__('processing failed')
        self.callback = lambda: None


class _ReconstructionError(ValueError):
    def __init__(self):
        super().__init__('processing failed')


def _fail_serialization(infile, outfile, **kwargs):
    if infile == 'first.wav':
        raise _UnpickleableError()
    _write_file(infile, outfile)


def _fail_reconstruction(infile, outfile, **kwargs):
    if infile == 'first.wav':
        raise _ReconstructionError()
    _write_file(infile, outfile)


def _exit_worker(infile, outfile, **kwargs):
    if infile == 'first.wav':
        os._exit(7)
    _write_file(infile, outfile)


class _FailRestore:
    def __call__(self, infile, outfile, **kwargs):
        _write_file(infile, outfile)

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        raise ValueError('task reconstruction failed')


def _check_batch(case, directory):
    previous = set(mp.active_children())
    try:
        if case in ('success', 'parallel_success'):
            num_workers = 2 if case == 'parallel_success' else 1
            for _ in range(3):
                process_batch(_write_file, ['first.wav', 'second.wav'],
                              output_dir=directory, output_suffix='.txt',
                              num_workers=num_workers)
                assert not set(mp.active_children()) - previous
            assert (Path(directory) / 'first.txt').read_text() == 'first.wav'
            assert (Path(directory) / 'second.txt').read_text() == 'second.wav'
        elif case == 'backlog':
            threads = set(threading.enumerate())
            previous_fds = None
            files = ['first.wav'] + ['%d.wav' % i for i in range(30000)]
            for _ in range(3):
                with pytest.raises(ValueError, match='processing failed'):
                    process_batch(_fail_first, files, output_dir=directory,
                                  output_suffix='.txt', num_workers=1)
                assert set(threading.enumerate()) == threads
                fd_path = Path('/proc/self/fd')
                if fd_path.exists():
                    current_fds = len(list(fd_path.iterdir()))
                    if previous_fds is not None:
                        assert current_fds == previous_fds
                    previous_fds = current_fds
        else:
            processor, error, message = {
                'failure': (_fail_first, ValueError, 'processing failed'),
                'serialization': (_fail_serialization, RuntimeError,
                                  'processing failed'),
                'reconstruction': (_fail_reconstruction, RuntimeError,
                                   'processing failed'),
                'task_restore': (_FailRestore(), ValueError,
                                 'task reconstruction failed'),
                'worker_exit': (_exit_worker, RuntimeError,
                                'worker exited.*7'),
                'parallel_exit': (_exit_worker, RuntimeError,
                                  'worker exited.*7'),
            }[case]
            num_workers = 2 if case == 'parallel_exit' else 1
            with pytest.raises(error, match=message):
                process_batch(processor, ['first.wav', 'second.wav'],
                              output_dir=directory, output_suffix='.txt',
                              num_workers=num_workers)
            if case != 'parallel_exit':
                assert not (Path(directory) / 'second.txt').exists()
        assert not set(mp.active_children()) - previous
    finally:
        for child in set(mp.active_children()) - previous:
            child.terminate()
            child.join()


@pytest.mark.parametrize('case', [
    'success', 'parallel_success', 'failure', 'serialization',
    'reconstruction', 'backlog', 'task_restore', 'worker_exit',
    'parallel_exit',
])
def test_process_batch_releases_workers(tmp_path, case):
    command = ('from tests.test_batch_processing import _check_batch; '
               'import sys; _check_batch(*sys.argv[1:])')
    subprocess.run([sys.executable, '-c', command, case, str(tmp_path)],
                   check=True, capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize('num_workers', [0, -1])
def test_process_batch_rejects_no_workers(tmp_path, num_workers):
    with pytest.raises(ValueError, match='num_workers must be at least 1'):
        process_batch(_write_file, ['first.wav'], output_dir=str(tmp_path),
                      output_suffix='.txt', num_workers=num_workers)
