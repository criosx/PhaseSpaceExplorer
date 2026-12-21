"""Restore pending snapshots before startup persistence and broker replay."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp
from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class RestartFixtures:
    def directory(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return directory.name

    def create(self, directory, cls=Gp, optimizer='gpcam', restart=False):
        return cls(exp_par=PARAMETERS, storage_path=directory, optimizer=optimizer,
                   restart=restart, gpcam_iterations=5, gpcam_init_dataset_size=2)

    def save_pending(self, directory, data=True, optimizer='gpcam'):
        gp = self.create(directory, optimizer=optimizer)
        if optimizer == 'gpcam':
            gp.gpcam_init_ae()
            if data:
                gp.gpcam_replace_dataset([{'trial_id': 'completed', 'parameters': {'x': 0.},
                                          'value': 3., 'variance': .1}])
                gp.results_io()
        gp.register_trial([.5], itlabel=4, trial_id='pending')
        gp.trials_in_flight_save_to_file()
        return gp


class TestPendingRestart(RestartFixtures, unittest.TestCase):
    def test_core_initial_restart_retains_trials_without_predictions_or_phantoms(self):
        """
        Keep pending-only and below-quota restarts in the initial sampling phase.

        :return: no return value
        """
        for data, quota in ((False, 2), (True, 2), (False, 0)):
            with self.subTest(data=data, quota=quota):
                directory = self.directory()
                self.save_pending(directory, data=data)
                snapshot = Path(directory) / 'results' / 'current_iterations.pkl'
                before = snapshot.read_bytes()
                restored = Gp(exp_par=PARAMETERS, storage_path=directory,
                              restart=True, gpcam_init_dataset_size=quota)
                with patch('pse.gp.GPOptimizer.posterior_mean') as mean, \
                        patch('pse.gp.GPOptimizer.posterior_covariance') as covariance, \
                        patch.object(restored, 'gpcam_phantom_tell', wraps=restored.gpcam_phantom_tell) as pending, \
                        patch.object(restored, 'gpcam_prediction') as predict, \
                        patch.object(restored, 'gpcam_train') as train:
                    restored.initialize()
                    model = restored.my_ae
                    restored.initialize()
                    if quota:
                        with patch.object(model, 'ask') as ask, \
                                patch('numpy.random.randint', return_value=2):
                            np.testing.assert_array_equal(restored.ask_points()['x'], [[1.]])
                        ask.assert_not_called()
                    mean.assert_not_called()
                    covariance.assert_not_called()
                    pending.assert_called_once()
                    np.testing.assert_array_equal(pending.call_args.args[0], [[.5]])
                    predict.assert_not_called()
                    train.assert_not_called()
                self.assertIs(restored.my_ae, model)
                self.assertTrue(restored._initialized)
                self.assertFalse(restored._acquisition_ready)
                self.assertEqual(restored.gp_iteration, int(data) + 1)
                self.assertEqual(list(restored._in_flight), ['pending'])
                self.assertEqual(restored._in_flight['pending'].itlabel, 4)
                self.assertEqual(len(restored.gpCAMstream), int(data))
                self.assertEqual(snapshot.read_bytes(), before)
                if data:
                    np.testing.assert_array_equal(model.x_data, [[0.]])
                else:
                    self.assertIsNone(model.x_data)

    def test_core_restores_ids_labels_and_model_state_without_double_counting(self):
        directory = self.directory()
        self.save_pending(directory)

        restored = self.create(directory, restart=True)

        self.assertEqual(set(restored._in_flight), {'pending'})
        self.assertEqual(restored._in_flight['pending'].itlabel, 4)
        np.testing.assert_array_equal(restored._in_flight['pending'].position, [.5])
        for _ in range(2):
            restored.initialize()
            self.assertEqual(restored.gp_iteration, 2)
            np.testing.assert_array_equal(restored.my_ae.x_data, [[0.]])
        # Model placeholders never become completed observations on disk.
        self.assertEqual(restored.gpCAMstream['trial_id'].tolist(), ['completed'])

    def test_restart_with_pending_only_does_not_require_saved_measurements(self):
        directory = self.directory()
        self.save_pending(directory, data=False)
        self.assertFalse((Path(directory) / 'results' / 'gpCAMstream.pkl').exists())

        restored = self.create(directory, broker.PSEPointService, restart=True)
        restored.initialize()

        self.assertEqual(set(restored._in_flight), {'pending'})
        self.assertIsNone(restored.my_ae.x_data)
        restored.notify_in_flight('pending', {'x': .5})
        with patch('numpy.random.randint', side_effect=[1, 0]):
            new_id, parameters, _ = restored.request_point()
        self.assertEqual(parameters, {'x': 0.})
        self.assertEqual(set(restored._in_flight), {'pending', new_id})
        restored.submit_result('pending', 4., .1)
        self.assertEqual(set(restored._in_flight), {new_id})
        self.assertEqual(restored.gpCAMstream['trial_id'].tolist(), ['pending'])
        np.testing.assert_array_equal(restored.my_ae.x_data, [[.5]])

    def test_grid_restore_accepts_result_before_protocol_studio_replay(self):
        directory = self.directory()
        self.save_pending(directory, optimizer='grid')

        restored = self.create(directory, broker.PSEPointService, optimizer='grid', restart=True)
        restored.initialize()
        restored.plot_results = Mock()
        restored.submit_result('pending', 4., .1)

        self.assertEqual(restored.results[1], 4.)
        self.assertEqual(restored.n_iter[1], 1)
        self.assertEqual(restored._in_flight, {})

    def test_missing_and_empty_snapshots_are_valid(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                directory = self.directory()
                gp = self.create(directory)
                gp.results_io()
                if empty:
                    gp.trials_in_flight_save_to_file()
                restored = self.create(directory, restart=True)
                self.assertEqual(restored._in_flight, {})
                self.assertEqual(restored.trials_in_flight_load_from_file(), 0)

    def test_explicit_fresh_start_does_not_restore_old_pending_work(self):
        directory = self.directory()
        self.save_pending(directory)

        fresh = self.create(directory, broker.PSEPointService, restart=False)
        fresh.initialize()

        self.assertEqual(fresh._in_flight, {})
        self.assertTrue(fresh.gpCAMstream.empty)

    def test_same_object_resume_uses_live_registry_instead_of_stale_snapshot(self):
        """
        Verify actual pause/resume retains live pending work without rereading an older snapshot.

        :return: no return value
        """
        directory = self.directory()
        gp = self.create(directory)
        gp.initialize()
        gp.register_trial([.5], trial_id='saved-pending')
        gp.trials_in_flight_save_to_file()
        snapshot = Path(directory) / 'results' / 'current_iterations.pkl'
        saved = snapshot.read_bytes()
        gp.complete_trial('saved-pending')
        live_id = gp.register_trial([1.])
        registry, finished = gp._in_flight, gp._finished_trial_ids
        queue, model, control = gp.measurement_results_queue, gp.my_ae, gp.task_dict
        gp.task_dict['paused'] = True

        with patch.object(gp, 'trials_in_flight_load_from_file',
                          side_effect=AssertionError('resume must use live registrations')):
            gp.prepare_resume()

        self.assertEqual(set(gp._in_flight), {live_id})
        self.assertIs(gp._in_flight, registry)
        self.assertIs(gp._finished_trial_ids, finished)
        self.assertIn('saved-pending', finished)
        self.assertIs(gp.measurement_results_queue, queue)
        self.assertIs(gp.my_ae, model)
        self.assertIs(gp.task_dict, control)
        self.assertEqual(snapshot.read_bytes(), saved)

    def test_stale_pending_snapshot_skips_ids_already_in_completed_stream(self):
        directory = self.directory()
        gp = self.save_pending(directory)
        filename = Path(directory) / 'results' / 'current_iterations.pkl'
        saved = pd.read_pickle(filename)
        saved.loc[len(saved)] = {'x': 0., 'trial_id': 'completed', 'storage label': None}
        saved.to_pickle(filename)

        with self.assertLogs('pse.gp', level='WARNING'):
            restored = self.create(directory, restart=True)

        self.assertEqual(set(restored._in_flight), {'pending'})
        self.assertEqual(len(restored.gpCAMstream), 1)
        self.assertEqual(len(pd.read_pickle(filename)), 2)  # Loading itself never writes.

    def test_bad_snapshot_is_not_overwritten_and_live_load_rolls_back(self):
        directory = self.directory()
        gp = self.save_pending(directory)
        filename = Path(directory) / 'results' / 'current_iterations.pkl'
        saved = pd.read_pickle(filename)
        saved.loc[len(saved)] = {'x': np.nan, 'trial_id': 'invalid', 'storage label': None}
        saved.to_pickle(filename)
        before = filename.read_bytes()
        gp._in_flight.clear()
        existing = gp.register_trial([1.])

        with self.assertRaises(ValueError):
            gp.trials_in_flight_load_from_file()
        self.assertEqual(set(gp._in_flight), {existing})
        with self.assertRaises(ValueError):
            self.create(directory, restart=True)
        self.assertEqual(filename.read_bytes(), before)


class TestBrokerPendingRestart(RestartFixtures, unittest.IsolatedAsyncioTestCase):
    async def test_bad_snapshot_prevents_ready_and_preserves_file(self):
        directory = self.directory()
        self.save_pending(directory)
        filename = Path(directory) / 'results' / 'current_iterations.pkl'
        pd.DataFrame([{'x': .5}]).to_pickle(filename)
        before = filename.read_bytes()
        worker = broker.PSEBrokerWorker()
        worker._emit = AsyncMock()

        with self.assertLogs(broker.logger, level='ERROR'):
            await worker._handle_configure({
                'campaign_id': 'bad-resume', 'parameter_space': PARAMETERS,
                'storage_path': directory, 'restart': True,
            })

        worker._emit.assert_not_awaited()
        self.assertIsNone(worker._service)
        self.assertEqual(filename.read_bytes(), before)

    async def test_configure_restores_before_rewriting_snapshot_or_announcing_ready(self):
        directory = self.directory()
        old = self.save_pending(directory)
        old.register_trial([1.], trial_id='second')
        old.trials_in_flight_save_to_file()
        worker = broker.PSEBrokerWorker()

        async def ready(key, payload):
            self.assertTrue(payload['has_service'])
            service = worker._service
            self.assertEqual(set(service._in_flight), {'pending', 'second'})
            np.testing.assert_array_equal(service.my_ae.x_data, [[0.], [.5], [1.]])
            snapshot = pd.read_pickle(Path(directory) / 'results' / 'current_iterations.pkl')
            self.assertEqual(set(snapshot['trial_id']), {'pending', 'second'})

        worker._emit = AsyncMock(side_effect=ready)
        await worker._handle_configure({
            'campaign_id': 'resumed', 'parameter_space': PARAMETERS,
            'storage_path': directory, 'restart': True, 'gpcam_init_dataset_size': 1,
        })

        worker._emit.assert_awaited_once()
        service = worker._service
        original = service._in_flight['pending']
        for _ in range(2):
            service.notify_in_flight('pending', {'x': .5})
            service.notify_in_flight('second', {'x': 1.})
        self.assertIs(service._in_flight['pending'], original)
        self.assertEqual(service._in_flight['pending'].itlabel, 4)
        self.assertIsNone(service._in_flight['second'].itlabel)
        self.assertEqual(len(service.gpCAMstream), 1)
        np.testing.assert_array_equal(service.my_ae.x_data, [[0.], [.5], [1.]])
        self.assertEqual(set(service._in_flight), {'pending', 'second'})
        with self.assertRaises(ValueError):
            service.notify_in_flight('pending', {'x': 1.})
        np.testing.assert_array_equal(service._in_flight['pending'].position, [.5])


if __name__ == '__main__':
    unittest.main()
