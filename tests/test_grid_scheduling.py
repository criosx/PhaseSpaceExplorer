"""Lowest-count grid selection, persistent tie breaking, and pending completion."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp


class ImmediateThread:
    def __init__(self, target, args):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


class TestGridScheduling(unittest.TestCase):
    def make_gp(self, miniter=2, parallel=2, directory=None, restart=False):
        if directory is None:
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            directory = temporary.name
        gp = Gp(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.5, optimize=True)],
            storage_path=directory, optimizer='grid', restart=restart,
            miniter=miniter, parallel_measurements=parallel,
        )
        gp.initialize()
        gp.plot_results = Mock()
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)
        return gp

    @staticmethod
    def enqueue(gp, trial, value=1.):
        pending = gp._in_flight[trial]
        gp.measurement_results_queue.put(dict(
            trial_id=trial, position=pending.position, value=value, variance=.1,
            itlabel=pending.itlabel, **{'parameter names': ['x']},
        ))

    def test_lowest_completed_count_takes_priority_over_cursor_position(self):
        gp = self.make_gp(miniter=3)
        gp.results[:] = [1., np.nan, 1.]
        gp.n_iter[:] = [2, 0, 1]
        gp._grid_cursor = 3
        selected = gp.ask_points(n=10)
        self.assertEqual(selected['itlabels'], [1, 2, 0])
        np.testing.assert_array_equal(selected['x'], [[.5], [1.], [0.]])
        self.assertEqual(selected['next_index'], 6)
        self.assertEqual(gp._grid_cursor, 3)
        self.assertTrue(selected['exhausted'])
        self.assertFalse(selected['complete'])

    def test_cursor_breaks_equal_count_ties_across_end_without_batch_duplicates(self):
        gp = self.make_gp()
        gp._grid_cursor = 8  # Tie-breaking origin is 2, not an exhaustion boundary.
        first = gp.ask_points(n=2)
        self.assertEqual(first['itlabels'], [2, 0])
        self.assertEqual(first['next_index'], 10)
        self.assertFalse(first['exhausted'])
        all_points = gp.ask_points(n=10)
        self.assertEqual(all_points['itlabels'], [2, 0, 1])
        self.assertEqual(len(set(all_points['itlabels'])), 3)
        self.assertEqual(gp._grid_cursor, 8)
        self.assertEqual(gp.gp_iteration, 0)

    def test_pending_lowest_count_cell_is_excluded_from_available_candidates(self):
        gp = self.make_gp()
        gp.results[:] = [1., np.nan, 1.]
        gp.n_iter[:] = [1, 0, 1]
        gp.register_trial([.5])
        self.assertEqual(gp.ask_points(n=10)['itlabels'], [0, 2])
        # Pending work reserves the cell using the shared matching tolerance.
        gp.register_trial([.01])
        self.assertEqual(gp.ask_points(n=10)['itlabels'], [2])

    def test_pending_only_unavailability_and_completion_are_distinct(self):
        gp = self.make_gp()
        for point in gp.axes[0]:
            gp.register_trial([point])
        blocked = gp.ask_points(n=10)
        self.assertEqual(blocked['x'].shape, (0, 1))
        self.assertTrue(blocked['blocked'])
        self.assertTrue(blocked['exhausted'])
        self.assertFalse(blocked['complete'])
        self.assertEqual(len(gp._in_flight), 3)
        gp.results.fill(1.)
        gp.n_iter.fill(2)
        self.assertFalse(gp.ask_points()['complete'])  # Pending even if counts suffice.
        for trial in list(gp._in_flight):
            gp.complete_trial(trial)
        done = gp.ask_points(n=10)
        self.assertTrue(done['complete'])
        self.assertTrue(done['exhausted'])
        self.assertFalse(done['blocked'])
        self.assertEqual(done['next_index'], 0)

    def test_missing_result_remains_eligible_even_if_count_reaches_miniter(self):
        gp = self.make_gp()
        gp.results[:] = [1., np.nan, 1.]
        gp.n_iter.fill(2)
        self.assertEqual(gp.ask_points(n=10)['itlabels'], [1])

    def test_cursor_commits_after_worker_start_and_survives_save_failure(self):
        gp = self.make_gp()
        gp._grid_cursor = 5
        with patch('pse.gp.Thread'), \
                patch.object(gp, 'trials_in_flight_save_to_file', side_effect=OSError('save failed')):
            with self.assertRaisesRegex(OSError, 'save failed'):
                gp.work_on_iteration([0.], 0)
        self.assertEqual(gp._grid_cursor, 6)
        self.assertEqual(len(gp._in_flight), 1)  # A worker already owns this trial.

    def test_failed_registration_or_worker_start_does_not_advance_cursor(self):
        gp = self.make_gp()
        gp._grid_cursor = 5
        with patch.object(gp, 'register_trial', side_effect=ValueError('registration failed')):
            with self.assertRaisesRegex(ValueError, 'registration failed'):
                gp.work_on_iteration([0.], 0)
        self.assertEqual(gp._grid_cursor, 5)
        with patch('pse.gp.Thread') as thread:
            thread.return_value.start.side_effect = RuntimeError('start failed')
            gp.work_on_iteration([0.], 0)
        self.assertEqual(gp._grid_cursor, 5)
        self.assertEqual(gp._in_flight, {})
        self.assertFalse(gp.gridsearch_optimization_loop())

    def test_full_grid_is_measured_before_repeats_and_cursor_is_retained_on_resume(self):
        gp = self.make_gp(parallel=1)
        dispatched = []

        def measure(parameters, label, entry, queue):
            dispatched.append(label)
            entry.update(value=1., variance=.1)
            queue.put(entry)
            if len(dispatched) == 1:
                gp.task_dict['paused'] = True

        gp.do_measurement = measure
        with patch('pse.gp.Thread', ImmediateThread):
            self.assertFalse(gp.gridsearch_optimization_loop())
            self.assertEqual(gp._grid_cursor, 1)
            gp.prepare_resume()
            self.assertTrue(gp.gridsearch_optimization_loop())
        self.assertEqual(dispatched, [0, 1, 2, 0, 1, 2])
        self.assertEqual(gp._grid_cursor, 6)
        self.assertEqual(gp.gp_iteration, 0)
        np.testing.assert_array_equal(gp.n_iter, [2, 2, 2])
        self.assertEqual(gp._in_flight, {})
        self.assertFalse((Path(gp.spath) / 'results/current_iterations.pkl').exists())
        gp.do_measurement = Mock(side_effect=AssertionError('already complete'))
        self.assertTrue(gp.gridsearch_optimization_loop())
        gp.do_measurement.assert_not_called()
        self.assertEqual(gp._grid_cursor, 6)

    def test_pending_results_prevent_completion_even_with_available_capacity(self):
        for already_sufficient in (False, True):
            with self.subTest(already_sufficient=already_sufficient):
                gp = self.make_gp(miniter=1, parallel=2)
                gp.results.fill(1.)
                gp.variances.fill(.1)
                gp.n_iter.fill(1)
                if not already_sufficient:
                    gp.results[0], gp.n_iter[0] = np.nan, 0
                trial = gp.register_trial([0.])
                gp.do_measurement = Mock(side_effect=AssertionError('pending cell must not redispatch'))

                def deliver(seconds):
                    self.assertIn(trial, gp._in_flight)
                    self.assertFalse(gp.ask_points()['complete'])
                    self.enqueue(gp, trial)

                with patch('pse.gp.time.sleep', side_effect=deliver) as sleep:
                    self.assertTrue(gp.gridsearch_optimization_loop())
                sleep.assert_called_once_with(5)
                gp.do_measurement.assert_not_called()
                self.assertEqual(gp._in_flight, {})

    def test_rejected_reading_does_not_end_optimization_below_miniter(self):
        gp = self.make_gp(miniter=3)
        gp.results.fill(1.)
        gp.variances.fill(.1)
        gp.n_iter[:] = [2, 3, 3]
        values = iter([100., 1.])
        dispatched = []

        def measure(parameters, label, entry, queue):
            dispatched.append(label)
            entry.update(value=next(values), variance=.1)
            queue.put(entry)

        gp.do_measurement = measure
        with patch('pse.gp.Thread', ImmediateThread), self.assertLogs('pse.gp', level='WARNING'):
            self.assertTrue(gp.gridsearch_optimization_loop())
        self.assertEqual(dispatched, [0, 0])
        self.assertEqual(gp.n_iter[0], 3)

    def test_restart_resets_cursor_and_restores_only_uncollected_pending_trials(self):
        gp = self.make_gp(miniter=1)
        first = gp.register_trial([0.])
        pending = gp.register_trial([.5])
        gp.trials_in_flight_save_to_file()
        self.enqueue(gp, first)
        gp.gridsearch_collect_measurement()
        snapshot = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), [pending])
        gp._grid_cursor = 99
        restored = self.make_gp(miniter=1, directory=gp.spath, restart=True)
        self.assertEqual(restored._grid_cursor, 0)
        self.assertEqual(list(restored._in_flight), [pending])
        self.assertEqual(restored.ask_points(n=10)['itlabels'], [2])

    def test_pause_cancel_or_abort_never_reports_completion(self):
        for flag in ('paused', 'cancelled', 'aborted'):
            with self.subTest(flag=flag):
                gp = self.make_gp()
                gp.results.fill(1.)
                gp.n_iter.fill(2)
                if flag == 'aborted':
                    gp.measurement_aborted = True
                else:
                    gp.task_dict[flag] = True
                self.assertFalse(gp.gridsearch_optimization_loop())


if __name__ == '__main__':
    unittest.main()
