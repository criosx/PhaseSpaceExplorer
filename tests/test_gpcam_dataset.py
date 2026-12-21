"""Dataset replacement preserves core data loading and ROADMAP orchestration."""

import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from pse.gp import Gp, PendingTrial, GPOptimizer
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()
DATA = [
    {'parameters': {'y': 1., 'x': 0.}, 'value': 3., 'variance': .01, 'trial_id': 'first'},
    {'parameters': {'x': 1., 'y': 0.}, 'value': 4., 'variance': .02, 'trial_id': 'second'},
]


class TestGpCAMDataset(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam'):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(
            exp_par=[dict(name=name, type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=1., optimize=True)
                     for name in ('x', 'y')],
            storage_path=directory.name, restart=False, optimizer=optimizer,
            gpcam_init_dataset_size=2, train_global_every=10,
        )
        gp.task_dict.update(status='running')
        gp.my_ae = Mock()
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.75])}
        effects = Mock()
        effects.attach_mock(gp.my_ae.tell, 'tell')
        effects.attach_mock(gp.my_ae.posterior_mean, 'mean')
        for name in ('gpcam_train', 'gpcam_prediction', 'gpcam_refresh_outputs',
                     'plot_results', 'results_io', 'trials_in_flight_save_to_file'):
            mock = Mock()
            setattr(gp, name, mock)
            effects.attach_mock(mock, name)
        return gp, effects

    def test_core_replaces_real_and_temporary_data_in_one_reload(self):
        gp, effects = self.make_gp()
        gp.gpcam_init_ae()
        gp.gpcam_record_observation({
            'parameter names': ['x', 'y'], 'position': np.array([0., 0.]),
            'value': 99., 'variance': .1, 'mutual information': 5., 'itlabel': 'old',
            'trial_id': 'old',
        })
        gp.gpCAMstream['hy0'] = 8.
        gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
        gp.gpcam_phantom_tell([[1., 1.]])
        gp._in_flight = {'pending': PendingTrial(np.array([1., 1.]), 'pending')}
        optimizer = gp.my_ae

        self.assertIsNone(gp.gpcam_replace_dataset(DATA))

        self.assertIs(gp.my_ae, optimizer)
        np.testing.assert_array_equal(gp.my_ae.x_data, [[0., 1.], [1., 0.]])
        np.testing.assert_array_equal(np.asarray(gp.my_ae.y_data).reshape(-1), [3., 4.])
        np.testing.assert_allclose(np.asarray(gp.my_ae.noise_variances).reshape(-1), [.01, .02])
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(gp.gpCAMstream['parameter names'].tolist(), [['x', 'y']] * 2)
        self.assertEqual(gp.gpCAMstream['itlabel'].tolist(), [0, 1])
        self.assertTrue(gp.gpCAMstream['hy0'].isna().all())
        self.assertTrue(gp.gpCAMstream['mutual information'].isna().all())
        np.testing.assert_array_equal(gp._in_flight['pending'].position, [1., 1.])
        self.assertEqual(gp._in_flight['pending'].itlabel, 'pending')
        self.assertEqual(effects.mock_calls, [])

    def test_replacement_preserves_defaults_and_reloads_only_once(self):
        gp, effects = self.make_gp()
        gp.gp_iteration = 20
        points = [
            {'parameters': {'y': 1., 'ignored': 9.}, 'value': '3', 'trial_id': 'data-73'},
            {'value': 4, 'variance': None, 'trial_id': 'fourth'},
            {'parameters': {'x': .5}, 'value': 5, 'variance': 0., 'trial_id': 'data-75'},
            {'parameters': {'x': 1.}, 'value': 6, 'variance': '.25', 'trial_id': 'data-76'},
        ]

        gp.gpcam_replace_dataset(points)

        self.assertEqual(gp.my_ae.tell.call_count, 1)
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[0., 1.], [0., 0.], [.5, 0.], [1., 0.]])
        np.testing.assert_array_equal(args[1], [3., 4., 5., 6.])
        np.testing.assert_allclose(args[2], [gp.signal_estimate * 1e-6] * 3 + [.25])
        self.assertEqual(kwargs, {'append': False})
        self.assertEqual(gp.gp_iteration, 4)
        self.assertEqual([c[0] for c in effects.mock_calls], ['tell'])

    def test_empty_dataset_clears_real_and_temporary_optimizer_data(self):
        gp, _ = self.make_gp()
        gp.gpcam_init_ae()
        gp.gpcam_replace_dataset(DATA)
        gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
        gp.gpcam_phantom_tell([[1., 1.]])
        hyperparameters = np.array([2., .4, .6])
        gp.my_ae.set_hyperparameters(hyperparameters)
        optimizer = gp.my_ae
        bounds = gp.hyper_bounds.copy()
        columns = gp.gpCAMstream.columns.copy()

        gp.gpcam_replace_dataset([])

        self.assertTrue(gp.gpCAMstream.empty)
        self.assertTrue(gp.gpCAMstream.columns.equals(columns))
        self.assertEqual(gp.gp_iteration, 0)
        self.assertIsNot(gp.my_ae, optimizer)
        self.assertIsNone(gp.my_ae.x_data)
        self.assertIsNone(gp.my_ae.y_data)
        self.assertIsNone(gp.my_ae.noise_variances)
        np.testing.assert_array_equal(gp.my_ae.init_hyperparameters, hyperparameters)
        np.testing.assert_array_equal(gp.hyper_bounds, bounds)

    def test_repeated_empty_replacement_and_first_new_observation_start_clean(self):
        gp, _ = self.make_gp()
        gp.gpcam_init_ae()
        gp.gpcam_replace_dataset(DATA)
        gp.gpcam_replace_dataset([])
        hyperparameters = gp.my_ae.init_hyperparameters.copy()

        gp.gpcam_replace_dataset([])

        self.assertIsNone(gp.my_ae.x_data)
        self.assertEqual(gp.gp_iteration, 0)
        gp.gpcam_replace_dataset(DATA[1:])
        np.testing.assert_array_equal(gp.my_ae.x_data, [[1., 0.]])
        np.testing.assert_array_equal(np.asarray(gp.my_ae.y_data).reshape(-1), [4.])
        np.testing.assert_allclose(np.asarray(gp.my_ae.noise_variances).reshape(-1), [.02])
        np.testing.assert_array_equal(gp.my_ae.get_hyperparameters(), hyperparameters)
        self.assertEqual(gp.gp_iteration, 1)

    def test_empty_stream_refresh_clears_optimizer_and_preserves_hyperparameters(self):
        for with_data in (False, True):
            with self.subTest(with_data=with_data):
                gp, _ = self.make_gp()
                gp.gpcam_init_ae()
                hyperparameters = np.array([2., .4, .6])
                if with_data:
                    gp.gpcam_replace_dataset(DATA)
                    gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
                    gp.gpcam_phantom_tell([[1., 1.]])
                    gp.my_ae.set_hyperparameters(hyperparameters)
                else:
                    gp.my_ae.init_hyperparameters = hyperparameters.copy()
                optimizer = gp.my_ae
                bounds = gp.hyper_bounds.copy()
                gp.register_trial([1., 1.], trial_id='pending')
                gp.gpCAMstream = gp.gpCAMstream.iloc[0:0].copy()
                gp.gp_iteration = 10

                with patch.object(optimizer, 'tell', side_effect=AssertionError('empty tell')):
                    gp.gpcam_init_ae(just_gpcamstream=True)

                self.assertIsNot(gp.my_ae, optimizer)
                self.assertIsNone(gp.my_ae.x_data)
                self.assertIsNone(gp.my_ae.y_data)
                self.assertIsNone(gp.my_ae.noise_variances)
                np.testing.assert_array_equal(gp.my_ae.init_hyperparameters, hyperparameters)
                np.testing.assert_array_equal(gp.hyper_bounds, bounds)
                self.assertEqual(gp.gp_iteration, 0)
                self.assertEqual(list(gp._in_flight), ['pending'])

    def test_full_initialization_with_empty_stream_creates_optimizer_only_once(self):
        gp, _ = self.make_gp()
        with patch('pse.gp.GPOptimizer', wraps=GPOptimizer) as build:
            gp.gpcam_init_ae()
        build.assert_called_once()
        self.assertIsNone(gp.my_ae.x_data)
        self.assertEqual(gp.gp_iteration, 0)

    def test_malformed_record_preserves_partial_replacement_without_reloading(self):
        gp, effects = self.make_gp()
        gp.gpcam_replace_dataset(DATA)
        effects.reset_mock()

        with self.assertRaises(KeyError):
            gp.gpcam_replace_dataset([DATA[1], {'parameters': {}}])

        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gpCAMstream.iloc[0]['value'], 4.)
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(effects.mock_calls, [])

    def test_roadmap_restores_phantoms_then_globally_trains_predicts_and_saves(self):
        gp, effects = self.make_gp(broker_worker.PSEPointService)
        pending = {'a': np.array([.25, .5]), 'b': np.array([.5, .25])}
        gp._in_flight = {key: PendingTrial(position) for key, position in pending.items()}
        registry = gp._in_flight
        records = dict(registry)
        gp._acquisition_ready = True  # Replacement must invalidate this without forcing the update.

        def train(method):
            self.assertEqual(gp.task_dict['status'], 'retraining')
            self.assertEqual(method, 'global')

        gp.gpcam_train.side_effect = train

        with patch.object(gp, 'gpcam_update_acquisition_model', wraps=gp.gpcam_update_acquisition_model) as update:
            gp.replace_data_and_retrain(DATA)

        update.assert_called_once_with(refresh_data=False)
        self.assertIs(gp._in_flight, registry)
        self.assertEqual([c[0] for c in effects.mock_calls], [
            'tell', 'mean', 'tell', 'gpcam_train',
            'gpcam_prediction', 'plot_results', 'results_io',
            'trials_in_flight_save_to_file'])
        self.assertEqual(gp.task_dict['status'], 'running')
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(set(gp._in_flight), set(pending))
        for name in pending:
            self.assertIs(gp._in_flight[name], records[name])
            np.testing.assert_array_equal(gp._in_flight[name].position, pending[name])
        self.assertEqual(gp.my_ae.tell.call_args_list[0].kwargs, {'append': False})
        self.assertEqual(len(gp.my_ae.tell.call_args_list), 2)
        item = gp.my_ae.tell.call_args_list[1]
        np.testing.assert_array_equal(item.args[0], list(pending.values()))
        self.assertEqual(item.kwargs, {'append': True})
        gp.gpcam_refresh_outputs.assert_not_called()
        self.assertFalse(any(col.startswith('hy') for col in gp.gpCAMstream.columns))

    def test_roadmap_small_and_empty_datasets_skip_training_but_still_save(self):
        for points, status in ((points, status) for points in (DATA[:1], [])
                               for status in ('running', 'paused')):
            with self.subTest(points=points, status=status):
                gp, _ = self.make_gp(broker_worker.PSEPointService)
                gp.task_dict['status'] = status
                gp._paused = status == 'paused'
                gp._in_flight = {'pending': PendingTrial(np.array([.5, .5]))}
                registry = gp._in_flight
                pending = registry['pending']
                if not points:
                    gp.gpcam_init_ae()

                with patch.object(gp, 'gpcam_update_acquisition_model', wraps=gp.gpcam_update_acquisition_model) as update, \
                        patch.object(broker_worker.logger, 'exception') as failure:
                    gp.replace_data_and_retrain(points)

                update.assert_called_once_with(refresh_data=False)
                self.assertIs(gp._in_flight, registry)
                self.assertIs(gp._in_flight['pending'], pending)
                failure.assert_not_called()
                self.assertEqual(gp.task_dict['status'], status)
                self.assertEqual(gp._paused, status == 'paused')
                self.assertEqual(len(gp.gpCAMstream), len(points))
                self.assertEqual(gp.gp_iteration, len(points))
                self.assertIn('pending', gp._in_flight)
                if points:
                    gp.my_ae.posterior_mean.assert_not_called()
                else:
                    self.assertIsNone(gp.my_ae.x_data)
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()
                gp.gpcam_refresh_outputs.assert_not_called()
                gp.plot_results.assert_not_called()
                gp.results_io.assert_called_once_with()
                gp.trials_in_flight_save_to_file.assert_called_once_with()

    def test_roadmap_empty_retrain_preserves_pending_trials_and_accepts_late_result(self):
        gp, _ = self.make_gp(broker_worker.PSEPointService)
        gp.gpcam_init_ae()
        gp.gpcam_replace_dataset(DATA)
        gp._in_flight = {'a': PendingTrial(np.array([.25, .5])), 'b': PendingTrial(np.array([.5, .25]))}
        gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
        gp.gpcam_phantom_tell([trial.position for trial in gp._in_flight.values()])

        gp.replace_data_and_retrain([])

        self.assertIsNone(gp.my_ae.x_data)
        self.assertEqual(set(gp._in_flight), {'a', 'b'})
        self.assertEqual(gp.gp_iteration, 0)
        self.assertEqual(gp.task_dict['status'], 'running')
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()
        gp.gpcam_refresh_outputs.assert_not_called()
        gp.plot_results.assert_not_called()
        gp.results_io.assert_called_once_with()
        gp.trials_in_flight_save_to_file.assert_called_once_with()

        gp.submit_result('a', 7., .03)

        self.assertEqual(set(gp._in_flight), {'b'})
        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(gp.gpCAMstream.iloc[0]['value'], 7.)
        # Below the initial quota, retain pending identity without a phantom.
        np.testing.assert_array_equal(gp.my_ae.x_data, [[.25, .5]])
        self.assertEqual(np.asarray(gp.my_ae.y_data).reshape(-1)[0], 7.)
        gp.gpcam_train.assert_not_called()
        self.assertEqual(gp.results_io.call_count, 2)

    def test_roadmap_empty_retrain_requests_initial_point_without_stale_model(self):
        gp, _ = self.make_gp(broker_worker.PSEPointService)
        gp.gpcam_init_ae()
        gp.gpcam_replace_dataset(DATA)
        gp.replace_data_and_retrain([])

        with patch.object(gp.my_ae, 'ask', side_effect=AssertionError('must use initial sampling')):
            trial_id, parameters, context = gp.request_point()

        self.assertIn(trial_id, gp._in_flight)
        self.assertEqual(set(parameters), {'x', 'y'})
        self.assertEqual(context['training_set_size'], 0)
        self.assertIsNone(gp.my_ae.x_data)
        np.testing.assert_array_equal(gp._in_flight[trial_id].position,
                                      [parameters['x'], parameters['y']])

    def test_roadmap_training_and_output_failures_restore_status_and_save(self):
        for stage in ('gpcam_train', 'gpcam_prediction', 'plot_results'):
            with self.subTest(stage=stage):
                gp, _ = self.make_gp(broker_worker.PSEPointService)
                registry = gp._in_flight
                getattr(gp, stage).side_effect = RuntimeError(stage + ' failed')

                with self.assertLogs(broker_worker.logger, level='ERROR'):
                    gp.replace_data_and_retrain(DATA)

                self.assertEqual(gp.task_dict['status'], 'running')
                self.assertIs(gp._in_flight, registry)
                self.assertEqual(len(gp.gpCAMstream), 2)
                gp.gpcam_refresh_outputs.assert_not_called()
                gp.results_io.assert_called_once_with()
                gp.trials_in_flight_save_to_file.assert_called_once_with()

    def test_roadmap_grid_retrain_remains_no_op(self):
        gp, effects = self.make_gp(broker_worker.PSEPointService, optimizer='grid')
        gp.gpcam_replace_dataset = Mock()
        before = gp.results.copy()

        gp.replace_data_and_retrain(DATA)

        gp.gpcam_replace_dataset.assert_not_called()
        np.testing.assert_array_equal(gp.results, before)
        self.assertEqual(effects.mock_calls, [])

    def test_roadmap_reload_failure_propagates_without_training_or_saving(self):
        gp, effects = self.make_gp(broker_worker.PSEPointService)
        gp._in_flight = {'pending': PendingTrial(np.array([.5, .5]))}
        registry = gp._in_flight
        gp.my_ae.tell.side_effect = RuntimeError('reload failed')

        with self.assertRaisesRegex(RuntimeError, 'reload failed'):
            gp.replace_data_and_retrain(DATA)

        self.assertEqual([c[0] for c in effects.mock_calls], ['tell'])
        self.assertIs(gp._in_flight, registry)
        self.assertEqual(len(gp.gpCAMstream), 2)
        self.assertIn('pending', gp._in_flight)
        self.assertEqual(gp.task_dict['status'], 'running')


if __name__ == '__main__':
    unittest.main()
