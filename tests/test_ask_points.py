"""Core suggestions preserve acquisition and finite grid traversal policies."""

import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from pse.gp import Gp
from roadmap_test_support import load_broker_worker


class TestAskPoints(unittest.TestCase):
    def make_gp(self, optimizer='grid'):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Gp(
            exp_par=[
                dict(name='x', type='parameter', value=0., lower_opt=0.,
                     upper_opt=1., step_opt=1., optimize=True),
                dict(name='y', type='parameter', value=0., lower_opt=0.,
                     upper_opt=1., step_opt=.5, optimize=True),
            ], storage_path=directory.name, optimizer=optimizer,
            miniter=2, restart=False,
        )

    def test_gpcam_preserves_full_result_bounds_and_has_no_execution_effects(self):
        gp = self.make_gp('gpcam')
        gp.gpcam_init_dataset_size = 0  # Exercise acquisition without an initial phase.
        gp.my_ae = Mock()
        gp.my_ae.ask.return_value = {'x': [[0., .5], [1., 1.]], 'metadata': object()}
        gp.gpCAMstream.loc[0] = dict(position=np.array([0., 0.]), value=1., variance=.1, trial_id='seed')
        gp._acquisition_ready = True
        gp.gp_iteration = gp.gpcam_init_dataset_size
        result = gp.ask_points(n=2, bounds=[[-1., 2.], [-2., 3.]])
        self.assertIs(result, gp.my_ae.ask.return_value)
        args = gp.my_ae.ask.call_args.kwargs
        np.testing.assert_array_equal(args['input_set'], [[-1., 2.], [-2., 3.]])
        self.assertEqual(args['n'], 2)
        self.assertEqual(args['method'], 'global')
        self.assertEqual(args['acquisition_function'], gp.acq_func)
        self.assertTrue(args['info'])
        gp.my_ae.tell.assert_not_called()
        gp.my_ae.train.assert_not_called()
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp.gp_iteration, gp.gpcam_init_dataset_size)
        gp.gp_discrete_points = [[0., 0.], [1., 1.]]
        gp.ask_points(bounds=[[-5., 5.], [-5., 5.]])
        self.assertIs(gp.my_ae.ask.call_args.kwargs['input_set'], gp.gp_discrete_points)
        gp.gp_discrete_points = None
        gp.ask_points()
        np.testing.assert_array_equal(gp.my_ae.ask.call_args.kwargs['input_set'], [[0., 1.], [0., 1.]])

    def test_grid_excludes_pending_and_suggests_without_committing_cursor(self):
        gp = self.make_gp()
        gp.results.fill(9.)
        gp.n_iter.fill(2)
        gp.results[0, 1] = np.nan
        gp.n_iter[1, 0] = 1
        trial = gp.register_trial([0., .5], itlabel=1)
        before_results, before_counts = gp.results.copy(), gp.n_iter.copy()
        gp.my_ae = Mock()
        gp._grid_cursor = 8
        with patch.object(gp, 'work_on_iteration') as dispatch, \
                patch.object(gp, 'trials_in_flight_save_to_file') as save:
            first = gp.ask_points(n=1)
            again = gp.ask_points(n=10, start_index=first['next_index'])
        np.testing.assert_array_equal(first['x'], [[1., 0.]])
        np.testing.assert_array_equal(again['x'], first['x'])
        self.assertEqual(first['indices'], [(1, 0)])
        self.assertEqual(first['itlabels'], [3])
        self.assertEqual(first['next_index'], 9)
        self.assertTrue(first['exhausted'])
        self.assertFalse(first['complete'])
        self.assertEqual(gp._grid_cursor, 8)
        self.assertEqual(list(gp._in_flight), [trial])
        self.assertEqual(gp.gp_iteration, 0)
        np.testing.assert_array_equal(gp.results, before_results)
        np.testing.assert_array_equal(gp.n_iter, before_counts)
        self.assertEqual(gp.my_ae.mock_calls, [])
        dispatch.assert_not_called()
        save.assert_not_called()

    def test_grid_ties_use_flat_cell_order_independent_of_array_storage(self):
        gp = self.make_gp()
        gp.axes = [[1., 10.], [.1, .4, .9]]
        gp.results = np.asfortranarray(gp.results)
        result = gp.ask_points(n=20)
        self.assertEqual(result['indices'], list(np.ndindex(*gp.steplist)))
        np.testing.assert_array_equal(result['x'],
            [[gp.axes[d][index[d]] for d in range(2)] for index in result['indices']])
        self.assertEqual(result['itlabels'], list(range(6)))
        self.assertTrue(result['exhausted'])
        self.assertFalse(result['complete'])

    def test_grid_loop_collects_between_suggestions_and_retains_cursor(self):
        gp = self.make_gp()
        gp.results.fill(5.)
        gp.n_iter.fill(2)
        gp.n_iter[0, 0] = 0
        gp.n_iter[0, 1] = 0
        gp.task_dict.update(cancelled=False, paused=False)
        events = Mock()

        def dispatch(position, label):
            # A completed result changes eligibility of the next cell.
            gp._grid_cursor += 1
            gp.measurement_results_queue.put('result')

        def collect():
            gp.measurement_results_queue.get_nowait()
            gp.n_iter[0, 0] = gp.n_iter[0, 1] = 2

        with patch.object(gp, 'ask_points', wraps=gp.ask_points) as ask, \
                patch.object(gp, 'work_on_iteration', side_effect=dispatch) as work, \
                patch.object(gp, 'gridsearch_collect_measurement', side_effect=collect) as receive:
            events.attach_mock(ask, 'ask')
            events.attach_mock(work, 'dispatch')
            events.attach_mock(receive, 'collect')
            self.assertTrue(gp.gridsearch_optimization_loop())
            self.assertEqual([c[0] for c in events.mock_calls], ['ask', 'dispatch', 'collect', 'ask'])
            self.assertEqual(ask.call_args_list, [call(n=1), call(n=1)])
            self.assertEqual(work.call_args.args[1], 0)
            gp.n_iter[0, 0] = 2
            ask.reset_mock()
            self.assertTrue(gp.gridsearch_optimization_loop())
            ask.assert_called_once_with(n=1)
            self.assertEqual(gp._grid_cursor, 1)

    def test_grid_loop_pause_cancel_and_abort_prevent_suggestions(self):
        for flag in ('paused', 'cancelled', 'aborted'):
            with self.subTest(flag=flag):
                gp = self.make_gp()
                gp.task_dict.update(paused=flag == 'paused', cancelled=flag == 'cancelled')
                gp.measurement_aborted = flag == 'aborted'
                with patch.object(gp, 'ask_points') as ask:
                    self.assertFalse(gp.gridsearch_optimization_loop())
                ask.assert_not_called()

    def test_grid_loop_waits_when_parallel_capacity_is_full(self):
        gp = self.make_gp()
        gp.parallel_measurements = 1
        gp.register_trial([0., 0.])
        gp.task_dict.update(paused=False, cancelled=False)

        def cancel_while_waiting(seconds):
            gp.task_dict['cancelled'] = True

        with patch.object(gp, 'ask_points') as ask, \
                patch('pse.gp.time.sleep', side_effect=cancel_while_waiting) as sleep:
            self.assertFalse(gp.gridsearch_optimization_loop())
        ask.assert_not_called()
        sleep.assert_called_once_with(5)

    def test_invalid_counts_and_grid_cursors_are_rejected(self):
        gp = self.make_gp()
        for n in (0, -1, 1.5, True):
            with self.subTest(n=n), self.assertRaises(ValueError):
                gp.ask_points(n=n)
        for cursor in (-1, .5, True):
            with self.subTest(cursor=cursor), self.assertRaises(ValueError):
                gp.ask_points(start_index=cursor)

    def test_passive_requests_delegate_to_shared_ask_points(self):
        broker = load_broker_worker()
        gp = self.make_gp()
        service = broker.PSEPointService(
            exp_par=gp.all_par, storage_path=gp.spath, restart=False,
            gpcam_init_dataset_size=1,
        )
        service.initialize()
        service.gpcam_replace_dataset([
            {'trial_id': 'observed', 'parameters': {'x': 0., 'y': 0.}, 'value': 1., 'variance': .1},
        ])
        with patch.object(service, 'ask_points', return_value={'x': [[1., .5]]}) as ask:
            trial, parameters, context = service.request_point()
        self.assertEqual(parameters, {'x': 1., 'y': .5})
        self.assertIn(trial, service._in_flight)
        self.assertEqual(context['training_set_size'], 1)
        ask.assert_called_once_with(n=1, bounds=[(0., 1.), (0., 1.)])


if __name__ == '__main__':
    unittest.main()
