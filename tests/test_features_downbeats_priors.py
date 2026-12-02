# encoding: utf-8
"""Tests for optional meter priors in offline downbeat tracking."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from madmom.features.downbeats import DBNDownBeatTrackingProcessor


def ambiguous_activations():
    """Return a beat grid with identical beat and downbeat evidence."""
    data = np.full((600, 2), 1e-4)
    data[::25] = [0.45, 0.45]
    return data


class TestDownBeatMeterPriors(unittest.TestCase):

    def make_processor(self, **kwargs):
        parameters = dict(beats_per_bar=[3, 4], fps=50,
                          min_bpm=120, max_bpm=120, num_tempi=5)
        parameters.update(kwargs)
        return DBNDownBeatTrackingProcessor(**parameters)

    def test_equal_weights_preserve_exact_default_output(self):
        data = ambiguous_activations()
        expected = self.make_processor()(data)
        for weights in [[1., 1.], np.array([7., 7.]),
                        [1e308, 1e308], [1e-320, 1e-320],
                        [np.finfo(float).max] * 2,
                        [np.finfo(float).smallest_subnormal] * 2]:
            with self.subTest(weights=weights):
                with np.errstate(all='raise'):
                    weighted = self.make_processor(
                        beats_per_bar_weights=weights)
                    assert_array_equal(weighted(data), expected)
                assert_array_equal(weighted.beats_per_bar_weights, [0.5, 0.5])

    def test_extreme_positive_priors_remain_possible(self):
        data = ambiguous_activations()
        template = self.make_processor(threshold=0.)
        paths = [hmm.viterbi(data)[0] for hmm in template.hmms]
        cases = [([1e-300, 1e100], [0., -1000.], 3),
                 ([1e100, 1e-300], [-1000., 0.], 4),
                 ([0., 1e100], [0., -1000.], 4),
                 ([1e100, 0.], [-1000., 0.], 3)]
        for weights, scores, meter in cases:
            with self.subTest(weights=weights):
                expected = self.make_processor(
                    beats_per_bar=[meter], threshold=0.)(data)
                with np.errstate(all='raise'):
                    processor = self.make_processor(
                        beats_per_bar_weights=weights, threshold=0.)
                    for candidate in [processor, pickle.loads(
                            pickle.dumps(processor, protocol=2))]:
                        with patch.object(candidate.hmms[0], 'viterbi',
                                          return_value=(paths[0], scores[0])):
                            with patch.object(
                                    candidate.hmms[1], 'viterbi',
                                    return_value=(paths[1], scores[1])):
                                assert_array_equal(candidate(data), expected)

    def test_public_weight_edits_update_extreme_priors(self):
        data = ambiguous_activations()
        processor = self.make_processor(beats_per_bar_weights=[1e-300, 1e100],
                                        threshold=0.)
        paths = [hmm.viterbi(data)[0] for hmm in processor.hmms]
        expected = {meter: self.make_processor(beats_per_bar=[meter],
                                               threshold=0.)(data)
                    for meter in (3, 4)}
        with patch.object(processor.hmms[0], 'viterbi',
                          return_value=(paths[0], 0.)):
            with patch.object(processor.hmms[1], 'viterbi',
                              return_value=(paths[1], -1000.)):
                assert_array_equal(processor(data), expected[3])
                processor.beats_per_bar_weights[0] = 0.
                assert_array_equal(processor(data), expected[4])
                processor.beats_per_bar_weights = [1e-300, 1e100]
                assert_array_equal(processor(data), expected[3])
                processor.beats_per_bar_weights[:] = [0., 1.]
                assert_array_equal(processor(data), expected[4])
                processor.beats_per_bar_weights = np.array([1., 0.])
                assert_array_equal(processor(data), expected[3])
                processor.beats_per_bar_weights[:] = [0., 1.]
                assert_array_equal(processor(data), expected[4])

    def test_ambiguous_meter_obeys_preference(self):
        data = ambiguous_activations()
        for weights, meter in [([9., 1.], 3), ([1., 9.], 4)]:
            with self.subTest(weights=weights):
                processor = self.make_processor(beats_per_bar_weights=weights)
                self.assertEqual(np.max(processor(data)[:, 1]), meter)

    def test_zero_weights_exclude_meters(self):
        data = ambiguous_activations()
        for weights, meter in [([1., 0.], 3), ([0., 1.], 4)]:
            with self.subTest(weights=weights):
                excluded = self.make_processor(beats_per_bar_weights=weights)
                single = self.make_processor(beats_per_bar=[meter])
                assert_array_equal(excluded(data), single(data))

    def test_weights_do_not_alias_callers_array(self):
        supplied = np.array([2., 6.])
        processor = self.make_processor(beats_per_bar_weights=supplied)
        assert_array_equal(supplied, [2., 6.])
        supplied[:] = 0.
        assert_array_equal(processor.beats_per_bar_weights, [0.25, 0.75])

    def test_invalid_vectors_fail_before_filter_or_pool_creation(self):
        vectors = [[], [1.], [1., 2., 3.], [-1., 2.], [0., 0.],
                   [np.nan, 1.], [np.inf, 1.], [-np.inf, 1.],
                   [[1., 2.]], [[1.], [2.]], [[1.], [2., 3.]],
                   1., np.array(1.), ['invalid', 1.], [1j, 1.],
                   np.array([None, 1.], dtype=object)]
        for weights in vectors:
            with self.subTest(weights=weights):
                with patch(
                        'madmom.features.downbeats.HiddenMarkovModel') as hmm:
                    with patch('multiprocessing.Pool') as pool:
                        with self.assertRaises(ValueError):
                            self.make_processor(beats_per_bar_weights=weights)
                        hmm.assert_not_called()
                        pool.assert_not_called()

    def test_invalid_offline_replacement_fails_before_decoding(self):
        processor = self.make_processor()
        processor.beats_per_bar_weights = np.array([0., 0.])
        with patch.object(processor.hmms[0], 'viterbi') as viterbi:
            with self.assertRaises(ValueError):
                processor(ambiguous_activations())
            viterbi.assert_not_called()

    def test_offline_scores_do_not_require_equal_path_lengths(self):
        data = ambiguous_activations()
        processor = self.make_processor(beats_per_bar_weights=[3., 1.])
        expected = self.make_processor(beats_per_bar=[3])(data)
        with patch.object(processor.hmms[1], 'viterbi',
                          return_value=(np.empty(0, dtype=int), -np.inf)):
            assert_array_equal(processor(data), expected)

    def test_zero_prior_cannot_win_when_model_scores_are_infinite(self):
        data = ambiguous_activations()
        processor = self.make_processor(beats_per_bar_weights=[0., 1.],
                                        threshold=0.)
        paths = [hmm.viterbi(data)[0] for hmm in processor.hmms]
        expected = self.make_processor(beats_per_bar=[4], threshold=0.)(data)
        with patch.object(processor.hmms[0], 'viterbi',
                          return_value=(paths[0], -np.inf)):
            with patch.object(processor.hmms[1], 'viterbi',
                              return_value=(paths[1], -np.inf)):
                assert_array_equal(processor(data), expected)

    def test_legacy_positional_constructor_arguments(self):
        data = ambiguous_activations()
        processor = DBNDownBeatTrackingProcessor(
            [3, 4], 120, 120, 5, 100, 16, 0.05, True, 50)
        assert_array_equal(processor(data), self.make_processor()(data))

    def test_serialization_preserves_priors(self):
        data = ambiguous_activations()
        for weights in [[1., 9.], [0., 1.]]:
            with self.subTest(weights=weights):
                processor = self.make_processor(beats_per_bar_weights=weights)
                expected = processor(data)
                restored = pickle.loads(pickle.dumps(processor, protocol=2))
                assert_array_equal(restored.beats_per_bar_weights,
                                   processor.beats_per_bar_weights)
                assert_array_equal(restored(data), expected)

    def test_old_saved_processors_need_no_prior_attributes(self):
        data = ambiguous_activations()
        processor = self.make_processor()
        expected = processor(data)
        del processor.beats_per_bar_weights
        restored = pickle.loads(pickle.dumps(processor, protocol=2))
        assert_array_equal(restored(data), expected)

    def test_saved_processors_need_no_cached_log_prior(self):
        data = ambiguous_activations()
        processor = self.make_processor(beats_per_bar_weights=[1., 9.])
        expected = processor(data)
        del processor._meter_prior
        restored = pickle.loads(pickle.dumps(processor, protocol=2))
        assert_array_equal(restored(data), expected)


if __name__ == '__main__':
    unittest.main()
