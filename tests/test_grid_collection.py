"""Regression coverage for grid result collection outside the traversal closure."""

import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from pse.gp import Gp, PendingTrial


class TestGridCollection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.gp = Gp(
            exp_par=[
                dict(name='x', type='parameter', value=0., lower_opt=0.,
                     upper_opt=1., step_opt=1., optimize=True),
                dict(name='y', type='parameter', value=0., lower_opt=0.,
                     upper_opt=1., step_opt=.5, optimize=True),
            ],
            storage_path=directory.name, optimizer='grid', miniter=1, restart=False,
        )
        gp = self.gp
        gp.task_dict.update(cancelled=False, paused=False)
        self.effects = Mock()
        for name in ('results_io', 'plot_results', 'trials_in_flight_save_to_file',
                     'gpcam_train'):
            mock = Mock()
            setattr(gp, name, mock)
            self.effects.attach_mock(mock, name)
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)

    def result(self, position, value=7., variance=.125):
        matches = [trial_id for trial_id, trial in self.gp._in_flight.items()
                   if np.array_equal(trial.position, position)]
        try:
            indices = self.gp.gridsearch_nearest_indices(position)
            if not matches:
                matches = [trial_id for trial_id, trial in self.gp._in_flight.items()
                           if self.gp.gridsearch_nearest_indices(trial.position) == indices]
        except ValueError:
            pass
        trial_id = matches[0] if matches else self.gp.register_trial(position)
        return {'position': position, 'value': value, 'variance': variance,
                'itlabel': 'completed', 'parameter names': ['x', 'y'], 'trial_id': trial_id}

    def test_collector_retrieves_one_result_and_delegates_unchanged(self):
        gp = self.gp
        first, second = self.result([1., .5]), self.result([0., 1.])
        gp.measurement_results_queue.put(first)
        gp.measurement_results_queue.put(second)

        with patch.object(gp, 'gridsearch_process_measurement', return_value=None) as process:
            self.assertIsNone(gp.gridsearch_collect_measurement())

        process.assert_called_once_with(first)
        self.assertIs(process.call_args.args[0], first)
        self.assertIs(gp.measurement_results_queue.get_nowait(), second)
        self.assertTrue(gp.measurement_results_queue.empty())

    def test_direct_processing_weights_or_rejects_reading_without_queue_access(self):
        gp = self.gp
        gp.measurement_results_queue = Mock()
        gp.measurement_results_queue.get.side_effect = AssertionError('must not retrieve')
        gp.measurement_results_queue.empty.side_effect = AssertionError('must not inspect queue')
        gp.results[1, 1], gp.variances[1, 1], gp.n_iter[1, 1] = 10., 1., 2

        for value in (11., 100.):
            gp._in_flight = {
                'done': PendingTrial(np.array([1., .5]), 'done'),
                'pending': PendingTrial(np.array([0., 1.]), 'pending'),
            }
            with patch('pse.gp.logger.warning') as warning:
                self.assertIsNone(gp.gridsearch_process_measurement(
                    self.result([1.04, .48], np.array([value]), np.array([1.]))))
            self.assertEqual(warning.call_count, int(value == 100.))
            self.assertEqual(gp.results[1, 1], 10.5)
            self.assertEqual(gp.variances[1, 1], .5)
            self.assertEqual(gp.n_iter[1, 1], 3)
            self.assertEqual([item.itlabel for item in gp._in_flight.values()], ['pending'])
            self.assertEqual(gp.task_dict['progress'], '16.67%')
        self.assertEqual(self.effects.mock_calls, [
            call.results_io(), call.trials_in_flight_save_to_file(), call.plot_results(), call.results_io(), call.trials_in_flight_save_to_file(), call.plot_results()])

    def test_direct_processing_warns_on_nonmatch_without_queue_or_save(self):
        gp = self.gp
        gp.measurement_results_queue = Mock()

        with self.assertLogs('pse.gp', level='WARNING') as logs:
            self.assertIsNone(gp.gridsearch_process_measurement(self.result([1., .56])))
        self.assertEqual(len(logs.records), 1)
        self.assertIn('not found in grid', logs.records[0].getMessage())

        gp.measurement_results_queue.get.assert_not_called()
        gp.measurement_results_queue.empty.assert_not_called()
        self.assertEqual(self.effects.mock_calls, [])

    def test_collects_one_scalar_cell_and_preserves_other_pending_measurements(self):
        gp = self.gp
        for represent in (float, np.float64, lambda value: np.array([value])):
            with self.subTest(representation=represent):
                gp.results.fill(np.nan)
                gp.variances.fill(np.nan)
                gp.n_iter.fill(0)
                self.effects.reset_mock()
                gp._in_flight = {
                    'done': PendingTrial(np.array([1., .5]), 'done'),
                    'pending': PendingTrial(np.array([0., 1.]), 'pending'),
                }
                gp.measurement_results_queue.put(
                    self.result(np.array([1., .5]), represent(7.), represent(.125)))
                later = self.result([0., 1.], 9.)
                gp.measurement_results_queue.put(later)

                self.assertIsNone(gp.gridsearch_collect_measurement())

                expected = np.full((2, 3), np.nan)
                expected[1, 1] = 7.
                np.testing.assert_allclose(gp.results, expected)
                expected[1, 1] = .125
                np.testing.assert_allclose(gp.variances, expected)
                counts = np.zeros((2, 3), dtype=int)
                counts[1, 1] = 1
                np.testing.assert_array_equal(gp.n_iter, counts)
                self.assertEqual([item.itlabel for item in gp._in_flight.values()], ['pending'])
                self.assertIs(gp.measurement_results_queue.get_nowait(), later)
                self.assertTrue(gp.measurement_results_queue.empty())
                # One retained populated cell out of six contributes, independent
                # of its flat index or further queued results.
                self.assertEqual(gp.task_dict['progress'], '16.67%')
                self.assertEqual(self.effects.mock_calls, [call.results_io(), call.trials_in_flight_save_to_file(), call.plot_results()])

    def test_repeated_measurement_is_weighted_and_increments_count_before_save(self):
        gp = self.gp
        gp.results[1, 2] = 10.
        gp.variances[1, 2] = .5
        gp.n_iter[1, 2] = 2
        gp.measurement_results_queue.put(self.result([1., 1.], 11., .25))

        def check_saved_state():
            self.assertAlmostEqual(gp.results[1, 2], 10. + 2. / 3.)
            self.assertAlmostEqual(gp.variances[1, 2], 1. / 6.)
            self.assertEqual(gp.n_iter[1, 2], 3)
            self.assertEqual(gp.task_dict['progress'], '16.67%')

        gp.results_io.side_effect = check_saved_state

        gp.gridsearch_collect_measurement()

        self.assertEqual(self.effects.mock_calls, [call.results_io(), call.trials_in_flight_save_to_file(), call.plot_results()])

    def test_traversal_collects_delayed_result_before_visiting_first_index(self):
        gp = self.gp
        gp.results.fill(7.)
        gp.variances.fill(.125)
        gp.n_iter.fill(1)
        gp._in_flight = {'delayed': PendingTrial(np.array([1., .5]), 'delayed')}
        gp.measurement_results_queue.put(self.result([1., .5]))

        with patch.object(gp, 'gridsearch_collect_measurement',
                          wraps=gp.gridsearch_collect_measurement) as collect, \
                patch.object(gp, 'work_on_iteration') as dispatch:
            self.assertTrue(gp.gridsearch_optimization_loop())

        collect.assert_called_once_with()
        dispatch.assert_not_called()
        self.assertEqual(gp.results[1, 1], 7.)
        self.assertEqual(gp.n_iter[1, 1], 2)
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp.task_dict['progress'], '100.00%')

    def test_position_outside_tolerance_does_not_save(self):
        gp = self.gp
        gp._in_flight = {'pending': PendingTrial(np.array([1., .56]), 'pending')}
        gp.measurement_results_queue.put(self.result([1., .56]))

        with self.assertLogs('pse.gp', level='WARNING') as logs:
            self.assertIsNone(gp.gridsearch_collect_measurement())
        self.assertEqual(len(logs.records), 1)
        self.assertIn('not found in grid', logs.records[0].getMessage())

        self.assertTrue(np.isnan(gp.results).all())
        self.assertTrue(np.isnan(gp.variances).all())
        self.assertTrue((gp.n_iter == 0).all())
        self.assertEqual(len(gp._in_flight), 1)
        self.assertEqual(self.effects.mock_calls, [])


if __name__ == '__main__':
    unittest.main()
