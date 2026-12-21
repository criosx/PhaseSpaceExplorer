"""Regression coverage for collecting results outside the GP loop closure."""

import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from pse.gp import Gp, PendingTrial


class TestGpCAMCollection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.gp = Gp(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.5, optimize=True)],
            storage_path=directory.name, restart=False, gpcam_iterations=4,
            train_global_every=2,
        )
        gp = self.gp
        gp.my_ae = Mock()
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.75])}
        gp.my_ae.get_hyperparameters.return_value = np.array([1., 2.])
        gp.mutual_information_gpcam = .125
        self.effects = Mock()
        for name in ('gpcam_train', 'gpcam_prediction', 'plot_results',
                     'results_io', 'trials_in_flight_save_to_file'):
            mock = Mock()
            setattr(gp, name, mock)
            self.effects.attach_mock(mock, name)
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)

    def result(self, position, value=3.):
        matches = [trial_id for trial_id, trial in self.gp._in_flight.items()
                   if np.array_equal(trial.position, [position])]
        trial_id = matches[0] if matches else self.gp.register_trial([position])
        return {'parameter names': ['x'], 'position': np.array([position]),
                'value': value, 'variance': .01, 'mutual information': None,
                'itlabel': len(self.gp.gpCAMstream), 'trial_id': trial_id}

    def test_collector_retrieves_one_result_and_forwards_pending_check(self):
        gp = self.gp
        first, second = self.result(0.), self.result(.5)
        gp.measurement_results_queue.put(first)
        gp.measurement_results_queue.put(second)

        def process(result, has_pending_results):
            self.assertIs(result, first)
            self.assertTrue(has_pending_results())

        with patch.object(gp, 'gpcam_process_measurement', side_effect=process) as process_mock:
            self.assertIsNone(gp.gpcam_collect_measurement())

        process_mock.assert_called_once()
        self.assertIs(gp.measurement_results_queue.get_nowait(), second)
        self.assertTrue(gp.measurement_results_queue.empty())


    def test_direct_processing_updates_model_pending_progress_and_outputs_without_queue(self):
        gp = self.gp
        gp.measurement_results_queue = Mock()
        gp.measurement_results_queue.get.side_effect = AssertionError('must not retrieve')
        gp.measurement_results_queue.empty.side_effect = AssertionError('must not inspect queue')
        gp._in_flight = {
            'done': PendingTrial(np.array([0.]), 'done'),
            'pending': PendingTrial(np.array([1.]), 'pending'),
        }
        result = self.result(0.)
        gp.measurement_results_queue.put(result)

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        self.assertIsNone(gp.gpcam_process_measurement(self.result(0.)))

        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gpCAMstream.iloc[0]['value'], 3.)
        self.assertEqual([item.itlabel for item in gp._in_flight.values()], ['pending'])
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(gp.task_dict['progress'], '25.00%')
        self.assertEqual(gp.my_ae.tell.call_count, 2)
        self.assertEqual(gp.gpCAMstream.iloc[-1]['hy0'], 1.)
        self.assertEqual(self.effects.mock_calls, [
            call.gpcam_train(method='local'), call.gpcam_prediction(),
            call.plot_results(), call.results_io(), call.trials_in_flight_save_to_file()])

    def test_direct_processing_checks_deferral_after_bookkeeping_and_remembers_global_training(self):
        gp = self.gp
        gp.measurement_results_queue = Mock()
        gp.gpCAMstream.loc[0] = self.result(0.)
        gp.complete_trial(gp.gpCAMstream.iloc[0]['trial_id'])
        gp._in_flight = {
            'done': PendingTrial(np.array([.5]), 'done'),
            'pending': PendingTrial(np.array([1.]), 'pending'),
        }

        def pending_check():
            self.assertEqual(len(gp.gpCAMstream), 2)
            self.assertEqual(gp.gp_iteration, 3)
            self.assertEqual([item.itlabel for item in gp._in_flight.values()], ['pending'])
            self.assertEqual(gp.task_dict['progress'], '50.00%')
            return True

        pending = Mock(side_effect=pending_check)
        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_process_measurement(self.result(.5),
                                     has_pending_results=pending)

        pending.assert_called_once_with()
        self.assertTrue(gp.skipped_global_training)
        self.assertEqual(self.effects.mock_calls, [])
        gp.my_ae.posterior_mean.assert_not_called()

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_process_measurement(self.result(1.))

        gp.measurement_results_queue.get.assert_not_called()
        gp.measurement_results_queue.empty.assert_not_called()
        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertFalse(gp.skipped_global_training)
        self.assertEqual(gp.task_dict['progress'], '75.00%')

    def test_collector_sees_results_arriving_during_observation_recording(self):
        gp = self.gp
        gp.gpCAMstream.loc[0] = dict(position=np.array([0.]), value=1., variance=.1, trial_id='seed')
        first, second = self.result(0.), self.result(.5)
        gp.measurement_results_queue.put(first)
        record_observation = gp.gpcam_record_observation

        def record_and_receive(result, **kwargs):
            record_observation(result, **kwargs)
            gp.measurement_results_queue.put(second)

        with patch.object(gp, 'gpcam_record_observation', side_effect=record_and_receive):
            gp.gpcam_init_dataset_size = 1
            gp._acquisition_ready = True
            gp.gpcam_collect_measurement()

        self.assertEqual(len(gp.gpCAMstream), 2)
        self.assertEqual(self.effects.mock_calls, [])
        self.assertIs(gp.measurement_results_queue.get_nowait(), second)

    def test_direct_initial_processing_does_not_check_deferral_or_train(self):
        gp = self.gp
        pending = Mock(side_effect=AssertionError('initial processing must not check'))

        gp.gpcam_process_measurement(self.result(0.), has_pending_results=pending)

        pending.assert_not_called()
        self.assertEqual(self.effects.mock_calls, [
            call.results_io(), call.trials_in_flight_save_to_file()])

    def test_direct_processing_propagates_model_failure_without_saving(self):
        gp = self.gp
        gp.measurement_results_queue = Mock()
        gp.my_ae.tell.side_effect = RuntimeError('model failed')

        with self.assertRaisesRegex(RuntimeError, 'model failed'):
            gp.gpcam_init_dataset_size = 1
            gp._acquisition_ready = True
            gp.gpcam_process_measurement(self.result(0.))

        self.assertEqual(self.effects.mock_calls, [])
        gp.measurement_results_queue.get.assert_not_called()

    def test_initial_collection_updates_real_data_pending_count_and_saves(self):
        gp = self.gp
        gp._in_flight = {
            'done': PendingTrial(np.array([0.]), 'done'),
            'pending': PendingTrial(np.array([1.]), 'pending'),
        }
        result = self.result(0.)
        gp.measurement_results_queue.put(result)

        self.assertIsNone(gp.gpcam_collect_measurement())

        self.assertTrue(gp.measurement_results_queue.empty())
        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gpCAMstream.iloc[0]['value'], 3.)
        np.testing.assert_array_equal(gp.gpCAMstream.iloc[0]['position'], [0.])
        self.assertEqual([item.itlabel for item in gp._in_flight.values()], ['pending'])
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(gp.task_dict['progress'], '25.00%')
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[0.]])
        np.testing.assert_array_equal(args[1], [3.])
        np.testing.assert_array_equal(args[2], [.01])
        self.assertEqual(kwargs, {'append': False})
        self.assertEqual(self.effects.mock_calls, [
            call.results_io(), call.trials_in_flight_save_to_file()])
        gp.my_ae.posterior_mean.assert_not_called()

    def test_initialized_collection_restores_pending_points_before_local_training(self):
        gp = self.gp
        gp._in_flight = {
            'done': PendingTrial(np.array([0.]), 'done'),
            'pending': PendingTrial(np.array([1.]), 'pending'),
        }
        gp.measurement_results_queue.put(self.result(0.))

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_collect_measurement()

        self.assertEqual(gp.my_ae.tell.call_count, 2)
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[1.]])
        np.testing.assert_array_equal(args[1], [.75])
        np.testing.assert_allclose(args[2], [gp.signal_estimate * 1e-7])
        self.assertEqual(kwargs, {'append': True})
        self.assertEqual(self.effects.mock_calls, [
            call.gpcam_train(method='local'), call.gpcam_prediction(),
            call.plot_results(), call.results_io(),
            call.trials_in_flight_save_to_file()])
        row = gp.gpCAMstream.iloc[-1]
        self.assertEqual(row['hy0'], 1.)
        self.assertEqual(row['hy1'], 2.)
        self.assertEqual(row['mutual information'], .125)

    def test_queued_results_defer_training_and_saving_until_queue_is_drained(self):
        gp = self.gp
        gp.gpCAMstream.loc[0] = dict(position=np.array([0.]), value=1., variance=.1, trial_id='seed')
        gp.measurement_results_queue.put(self.result(0.))
        gp.measurement_results_queue.put(self.result(.5))

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_collect_measurement()

        self.assertEqual(len(gp.gpCAMstream), 2)
        self.assertEqual(gp.task_dict['progress'], '50.00%')
        self.assertTrue(gp.skipped_global_training)
        self.assertEqual(self.effects.mock_calls, [])
        gp.my_ae.posterior_mean.assert_not_called()

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_collect_measurement()

        self.assertEqual(len(gp.gpCAMstream), 3)
        self.assertEqual(gp.task_dict['progress'], '75.00%')
        gp.gpcam_train.assert_called_once_with(method='global')
        gp.results_io.assert_called_once_with()
        gp.trials_in_flight_save_to_file.assert_called_once_with()

    def test_collection_restores_multiple_pending_points_as_one_batch(self):
        gp = self.gp
        gp._in_flight = {
            'done': PendingTrial(np.array([0.]), 'done'),
            'pending1': PendingTrial(np.array([.5]), 'pending1'),
            'pending2': PendingTrial(np.array([1.]), 'pending2'),
        }
        gp.measurement_results_queue.put(self.result(0.))
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.25, .75])}

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_collect_measurement()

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
        gp.complete_trial(gp.gpCAMstream.iloc[0]['trial_id'])
        gp.my_ae.ask.side_effect = [
            {'x': [np.array([.5]), np.array([.25])]},
            {'x': [np.array([1.]), np.array([.75])]},
        ]
        gp.trials_in_flight_delete_file = Mock()
        events = Mock()
        events.attach_mock(gp.my_ae.ask, 'ask')
        events.attach_mock(gp.my_ae.posterior_mean, 'mean')
        events.attach_mock(gp.my_ae.tell, 'tell')
        events.attach_mock(gp.gpcam_train, 'train')

        def dispatch(point, iteration):
            gp.register_trial(point, itlabel=str(iteration))

        gp.work_on_iteration = Mock(side_effect=dispatch)
        events.attach_mock(gp.work_on_iteration, 'dispatch')

        def train(method):
            if method == 'local' and len(gp._in_flight) == 2:
                gp.task_dict['cancelled'] = True

        gp.gpcam_train.side_effect = train

        with patch('pse.gp.GPOptimizer', return_value=gp.my_ae), \
                patch.object(gp, 'ask_points', wraps=gp.ask_points) as ask:
            gp.initialize()
            self.assertFalse(gp.gpcam_optimization_loop())

        self.assertEqual(ask.call_args_list, [call(n=1), call(n=1)])
        self.assertEqual([c[0] for c in events.mock_calls], [
            'tell', 'tell', 'train', 'ask', 'dispatch', 'mean', 'tell', 'train',
            'ask', 'dispatch', 'mean', 'tell', 'train'])
        self.assertEqual(gp.gpcam_train.call_args_list, [
            call(method='global'), call(method='local'), call(method='local')])
        for item in gp.my_ae.ask.call_args_list:
            self.assertEqual(item.kwargs['n'], 1)
            np.testing.assert_array_equal(item.kwargs['input_set'], [[0., 1.]])
        for item, position in zip(gp.my_ae.tell.call_args_list[2:], [.5, 1.]):
            np.testing.assert_array_equal(item.args[0], [[position]])
            self.assertEqual(item.kwargs, {'append': True})
        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gp_iteration, 3)

    def test_deferred_global_training_is_remembered_past_its_interval(self):
        gp = self.gp
        gp.gpCAMstream.loc[0] = self.result(0.)
        gp.complete_trial(gp.gpCAMstream.iloc[0]['trial_id'])
        gp.measurement_results_queue.put(self.result(.5))
        gp.measurement_results_queue.put(self.result(1.))

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_collect_measurement()

        self.assertTrue(gp.skipped_global_training)
        self.assertEqual(self.effects.mock_calls, [])

        gp.gpcam_init_dataset_size = 1
        gp._acquisition_ready = True
        gp.gpcam_collect_measurement()

        self.assertEqual(len(gp.gpCAMstream), 3)
        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertFalse(gp.skipped_global_training)


if __name__ == '__main__':
    unittest.main()
