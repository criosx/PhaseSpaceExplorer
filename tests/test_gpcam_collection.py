"""Regression coverage for collecting results outside the GP loop closure."""

import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from pse.gp import Gp


class TestGpCAMCollection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.gp = Gp(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.5, optimize=True)],
            storage_path=directory.name, resume=False, gpcam_iterations=4,
            train_global_every=2,
        )
        gp = self.gp
        gp.my_ae = Mock()
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.75])}
        gp.my_ae.get_hyperparameters.return_value = np.array([1., 2.])
        gp.mutual_information_gpcam = .125
        self.effects = Mock()
        for name in ('gpcam_train', 'gpcam_prediction', 'plot_results',
                     'results_io', 'iterations_inprogress_save_to_file'):
            mock = Mock()
            setattr(gp, name, mock)
            self.effects.attach_mock(mock, name)
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)

    def result(self, position, value=3.):
        return {'parameter names': ['x'], 'position': np.array([position]),
                'value': value, 'variance': .01, 'mutual information': None,
                'itlabel': len(self.gp.gpCAMstream)}

    def test_initial_collection_updates_real_data_pending_count_and_saves(self):
        gp = self.gp
        result = self.result(0.)
        gp.measurement_results_queue.put(result)
        gp.measurement_inprogress = [(None, np.array([0.]), 'done'),
                                     (None, np.array([1.]), 'pending')]

        self.assertIsNone(gp.gpcam_collect_measurement())

        self.assertTrue(gp.measurement_results_queue.empty())
        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gpCAMstream.iloc[0]['value'], 3.)
        np.testing.assert_array_equal(gp.gpCAMstream.iloc[0]['position'], [0.])
        self.assertEqual([item[2] for item in gp.measurement_inprogress], ['pending'])
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(gp.task_dict['progress'], '25.00%')
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[0.]])
        np.testing.assert_array_equal(args[1], [3.])
        np.testing.assert_array_equal(args[2], [.01])
        self.assertEqual(kwargs, {'append': False})
        self.assertEqual(self.effects.mock_calls, [
            call.results_io(), call.iterations_inprogress_save_to_file()])
        gp.my_ae.posterior_mean.assert_not_called()

    def test_initialized_collection_restores_pending_points_before_local_training(self):
        gp = self.gp
        gp.measurement_results_queue.put(self.result(0.))
        gp.measurement_inprogress = [(None, np.array([0.]), 'done'),
                                     (None, np.array([1.]), 'pending')]

        gp.gpcam_collect_measurement(gpcam_initialized=True)

        self.assertEqual(gp.my_ae.tell.call_count, 2)
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[1.]])
        np.testing.assert_array_equal(args[1], [.75])
        np.testing.assert_allclose(args[2], [gp.signal_estimate * 1e-7])
        self.assertEqual(kwargs, {'append': True})
        self.assertEqual(self.effects.mock_calls, [
            call.gpcam_train(method='local'), call.gpcam_prediction(),
            call.plot_results(), call.results_io(),
            call.iterations_inprogress_save_to_file()])
        row = gp.gpCAMstream.iloc[-1]
        self.assertEqual(row['hy0'], 1.)
        self.assertEqual(row['hy1'], 2.)
        self.assertEqual(row['mutual information'], .125)

    def test_queued_results_defer_training_and_saving_until_queue_is_drained(self):
        gp = self.gp
        gp.measurement_results_queue.put(self.result(0.))
        gp.measurement_results_queue.put(self.result(.5))

        gp.gpcam_collect_measurement(gpcam_initialized=True)

        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.task_dict['progress'], '25.00%')
        self.assertFalse(gp.skipped_global_training)
        self.assertEqual(self.effects.mock_calls, [])
        gp.my_ae.posterior_mean.assert_not_called()

        gp.gpcam_collect_measurement(gpcam_initialized=True)

        self.assertEqual(len(gp.gpCAMstream), 2)
        self.assertEqual(gp.task_dict['progress'], '50.00%')
        gp.gpcam_train.assert_called_once_with(method='global')
        gp.results_io.assert_called_once_with()
        gp.iterations_inprogress_save_to_file.assert_called_once_with()

    def test_collection_restores_multiple_pending_points_as_one_batch(self):
        gp = self.gp
        gp.measurement_results_queue.put(self.result(0.))
        gp.measurement_inprogress = [(None, np.array([0.]), 'done'),
                                     (None, np.array([.5]), 'pending1'),
                                     (None, np.array([1.]), 'pending2')]
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.25, .75])}

        gp.gpcam_collect_measurement(gpcam_initialized=True)

        gp.my_ae.posterior_mean.assert_called_once()
        np.testing.assert_array_equal(gp.my_ae.posterior_mean.call_args.args[0], [[.5], [1.]])
        self.assertEqual(gp.my_ae.tell.call_count, 2)
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[.5], [1.]])
        np.testing.assert_array_equal(args[1], [.25, .75])
        np.testing.assert_array_equal(args[2], [gp.signal_estimate * 1e-7] * 2)
        self.assertEqual(kwargs, {'append': True})
        self.assertEqual(gp.gp_iteration, 3)
        gp.gpcam_train.assert_called_once_with(method='local')

    def test_loop_adds_temporary_observation_and_trains_after_each_dispatch(self):
        gp = self.gp
        gp.gpcam_init_dataset_size = 1
        gp.parallel_measurements = 2
        gp.task_dict.update(cancelled=False, paused=False)
        gp.gpCAMstream.loc[0] = self.result(0.)
        gp.my_ae.ask.side_effect = [
            {'x': [np.array([.5]), np.array([.25])]},
            {'x': [np.array([1.]), np.array([.75])]},
        ]
        gp.iterations_inprogress_delete_file = Mock()
        events = Mock()
        events.attach_mock(gp.my_ae.ask, 'ask')
        events.attach_mock(gp.my_ae.posterior_mean, 'mean')
        events.attach_mock(gp.my_ae.tell, 'tell')
        events.attach_mock(gp.gpcam_train, 'train')

        def dispatch(point, iteration):
            gp.measurement_inprogress.append((None, point, str(iteration)))

        gp.work_on_iteration = Mock(side_effect=dispatch)
        events.attach_mock(gp.work_on_iteration, 'dispatch')

        def train(method):
            if method == 'local' and len(gp.measurement_inprogress) == 2:
                gp.task_dict['cancelled'] = True

        gp.gpcam_train.side_effect = train

        with patch('pse.gp.GPOptimizer', return_value=gp.my_ae):
            self.assertFalse(gp.gpcam_optimization_loop())

        self.assertEqual([c[0] for c in events.mock_calls], [
            'tell', 'train', 'ask', 'dispatch', 'mean', 'tell', 'train',
            'ask', 'dispatch', 'mean', 'tell', 'train'])
        self.assertEqual(gp.gpcam_train.call_args_list, [
            call(method='global'), call(method='local'), call(method='local')])
        for item in gp.my_ae.ask.call_args_list:
            self.assertEqual(item.kwargs['n'], 2)
            np.testing.assert_array_equal(item.kwargs['input_set'], [[0., 1.]])
        for item, position in zip(gp.my_ae.tell.call_args_list[1:], [.5, 1.]):
            np.testing.assert_array_equal(item.args[0], [[position]])
            self.assertEqual(item.kwargs, {'append': True})
        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gp_iteration, 3)

    def test_deferred_global_training_is_remembered_past_its_interval(self):
        gp = self.gp
        gp.gpCAMstream.loc[0] = self.result(0.)
        gp.measurement_results_queue.put(self.result(.5))
        gp.measurement_results_queue.put(self.result(1.))

        gp.gpcam_collect_measurement(gpcam_initialized=True)

        self.assertTrue(gp.skipped_global_training)
        self.assertEqual(self.effects.mock_calls, [])

        gp.gpcam_collect_measurement(gpcam_initialized=True)

        self.assertEqual(len(gp.gpCAMstream), 3)
        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertFalse(gp.skipped_global_training)


if __name__ == '__main__':
    unittest.main()
