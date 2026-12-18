"""Grid means retain independent precision and reject incompatible readings."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=1., optimize=True)]


class TestGridAggregation(unittest.TestCase):
    def setUp(self):
        self.gp = Gp.__new__(Gp)
        self.gp.results = np.full(1, np.nan)
        self.gp.variances = np.full(1, np.nan)
        self.gp.n_iter = np.zeros(1)

    def add(self, value, variance, **kwargs):
        return self.gp.gridsearch_record_observation((0,), value, variance, **kwargs)

    def test_first_reading_and_equal_precision_repeats(self):
        for n in range(1, 5):
            self.assertTrue(self.add(3., 4.))
            self.assertAlmostEqual(self.gp.results[0], 3.)
            self.assertAlmostEqual(self.gp.variances[0], 4. / n)
            self.assertEqual(self.gp.n_iter[0], n)

    def test_unequal_precisions_match_batch_weighted_mean_without_double_counting(self):
        values, variances = [10., 12., 11.], [4., 1., 9.]
        for value, variance in zip(values, variances):
            self.assertTrue(self.add(value, variance))
        weights = 1. / np.array(variances)
        self.assertAlmostEqual(self.gp.results[0], np.average(values, weights=weights))
        self.assertAlmostEqual(self.gp.variances[0], 1. / weights.sum())
        self.assertEqual(self.gp.n_iter[0], 3)

    def test_incompatible_singleton_is_replaced_and_count_resets(self):
        self.add(0., .01)
        with self.assertLogs('pse.gp', level='WARNING'):
            self.assertTrue(self.add(10., .04))
        self.assertEqual(self.gp.results[0], 10.)
        self.assertEqual(self.gp.variances[0], .04)
        self.assertEqual(self.gp.n_iter[0], 1)
        self.assertTrue(self.add(10.1, .04))
        self.assertAlmostEqual(self.gp.results[0], 10.05)
        self.assertEqual(self.gp.n_iter[0], 2)

    def test_incompatible_new_reading_is_rejected_after_two_retained_observations(self):
        self.add(0., .01)
        self.add(.1, .01)
        before = [a.copy() for a in (self.gp.results, self.gp.variances, self.gp.n_iter)]
        with self.assertLogs('pse.gp', level='WARNING'):
            self.assertFalse(self.add(10., .01))
        for actual, expected in zip((self.gp.results, self.gp.variances, self.gp.n_iter), before):
            np.testing.assert_array_equal(actual, expected)

    def test_two_sigma_boundary_is_inclusive_and_threshold_is_configurable(self):
        self.add(0., .25)
        self.assertTrue(self.add(2., .75))  # 2 * sqrt(.25 + .75)
        self.assertAlmostEqual(self.gp.results[0], .5)
        self.assertAlmostEqual(self.gp.variances[0], .1875)
        self.gp.n_iter[0] = 1
        self.gp.results[0], self.gp.variances[0] = 0., .25
        with self.assertLogs('pse.gp', level='WARNING'):
            self.assertTrue(self.add(2. + 1e-9, .75))
        self.assertEqual(self.gp.n_iter[0], 1)
        self.gp.results[0], self.gp.variances[0] = 0., .25
        with self.assertLogs('pse.gp', level='WARNING'):
            self.add(1.1, .25, compatibility_sigma=1.)
        self.assertEqual(self.gp.n_iter[0], 1)

    def test_zero_variance_has_exact_precision_and_no_division_by_zero(self):
        for first, second, expected in ((0., 1., 3.), (1., 0., 3.), (0., 0., 3.)):
            with self.subTest(variances=(first, second)):
                self.gp.n_iter[0] = 0
                self.add(3., first)
                self.add(3., second)
                self.assertEqual(self.gp.results[0], expected)
                self.assertEqual(self.gp.variances[0], 0.)
                self.assertEqual(self.gp.n_iter[0], 2)
        with self.assertLogs('pse.gp', level='WARNING'):
            self.assertFalse(self.add(3.001, 0.))

    def test_exact_reading_dominates_compatible_uncertain_reading(self):
        self.add(3., 1.)
        self.add(4., 0.)
        self.assertEqual(self.gp.results[0], 4.)
        self.assertEqual(self.gp.variances[0], 0.)
        self.add(3., 1.)
        self.assertEqual(self.gp.results[0], 4.)
        self.assertEqual(self.gp.variances[0], 0.)
        self.assertEqual(self.gp.n_iter[0], 3)

    def test_invalid_inputs_do_not_modify_statistics(self):
        self.add(3., 1.)
        for value, variance in ((np.nan, 1.), (np.inf, 1.), (3., -1.), (3., np.nan), (3., np.inf)):
            with self.subTest(value=value, variance=variance), self.assertRaises(ValueError):
                self.add(value, variance)
        for sigma in (-1., np.nan, np.inf):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                self.add(3., 1., compatibility_sigma=sigma)
        self.assertEqual(self.gp.results[0], 3.)
        self.assertEqual(self.gp.variances[0], 1.)
        self.assertEqual(self.gp.n_iter[0], 1)


class TestGridAggregationIntegration(unittest.TestCase):
    def make_gp(self, directory, cls=Gp, restart=False):
        return cls(exp_par=PARAMETERS, storage_path=directory, optimizer='grid', restart=restart)

    def test_core_and_roadmap_use_same_policy_and_complete_rejected_trials(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls.__name__), tempfile.TemporaryDirectory() as directory:
                gp = self.make_gp(directory, cls)
                gp.results_io = Mock()
                gp.plot_results = Mock()
                gp.iterations_inprogress_save_to_file = Mock()
                for n, value in enumerate((1., 1.2, 10., 1.1)):
                    with patch('builtins.print'), patch('pse.gp.logger.warning') as warning:
                        if cls is Gp:
                            gp._in_flight = {'trial': PendingTrial(np.array([0.]), 'trial')}
                            gp.measurement_results_queue.put({
                                'position': [0.], 'value': value, 'variance': .01, 'trial_id': 'trial'})
                            gp.gridsearch_collect_measurement()
                            self.assertEqual(gp._in_flight, {})
                        else:
                            gp._in_flight['trial'] = PendingTrial(np.array([0.]))
                            gp.submit_result('trial', value, .01)
                            self.assertEqual(gp._in_flight, {})
                        self.assertEqual(warning.call_count, int(n == 2))
                self.assertAlmostEqual(gp.results[0], 1.1)
                self.assertAlmostEqual(gp.variances[0], .01 / 3)
                self.assertEqual(gp.n_iter[0], 3)
                self.assertEqual(gp.results_io.call_count, 4)
                self.assertEqual(gp.plot_results.call_count, 4)

    def test_resume_preserves_mean_precision_and_count_for_future_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            gp = self.make_gp(directory)
            gp.gridsearch_record_observation((0,), 10., 4.)
            gp.gridsearch_record_observation((0,), 12., 1.)
            gp.results_io()
            loaded = self.make_gp(directory, restart=True)
            self.assertEqual(loaded.n_iter[0], 2)
            loaded.gridsearch_record_observation((0,), 11., 9.)
            weights = 1. / np.array([4., 1., 9.])
            self.assertAlmostEqual(loaded.results[0], np.average([10., 12., 11.], weights=weights))
            self.assertAlmostEqual(loaded.variances[0], 1. / weights.sum())
            self.assertEqual(loaded.n_iter[0], 3)

    def test_legacy_saved_counts_recover_only_last_remaining_reading(self):
        for missing_json in (False, True):
            with self.subTest(missing_json=missing_json), tempfile.TemporaryDirectory() as directory:
                gp = self.make_gp(directory)
                gp.results[0], gp.variances[0], gp.n_iter[0] = 3., 1., 8
                gp.results_io()
                filename = Path(directory) / 'results' / 'pse_grid_results.json'
                if missing_json:
                    filename.unlink()
                else:
                    data = json.loads(filename.read_text())
                    del data['aggregation']
                    filename.write_text(json.dumps(data))
                with self.assertLogs('pse.gp', level='WARNING'):
                    loaded = self.make_gp(directory, restart=True)
                self.assertEqual(loaded.results[0], 3.)
                self.assertEqual(loaded.variances[0], 1.)
                np.testing.assert_array_equal(loaded.n_iter, [1., 0.])
                loaded.gridsearch_record_observation((0,), 4., 1.)
                self.assertEqual(loaded.results[0], 3.5)
                self.assertEqual(loaded.variances[0], .5)
                self.assertEqual(loaded.n_iter[0], 2)

    def test_unknown_saved_aggregation_is_not_silently_reinterpreted(self):
        with tempfile.TemporaryDirectory() as directory:
            gp = self.make_gp(directory)
            gp.results_io()
            filename = Path(directory) / 'results' / 'pse_grid_results.json'
            data = json.loads(filename.read_text())
            data['aggregation'] = 'unknown_format'
            filename.write_text(json.dumps(data))

            with self.assertRaisesRegex(ValueError, 'Unsupported grid aggregation'):
                self.make_gp(directory, restart=True)


if __name__ == '__main__':
    unittest.main()
