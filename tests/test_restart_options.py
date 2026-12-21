"""File recovery retains real observations and selectively restores pending phantoms."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp
from pse.gp_server import GpServer
from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class RestartFixtures:
    def saved_project(self, optimizer='gpcam', completed=True):
        """
        Persist a project with one pending trial and optional real observations.
        :param optimizer: (string, default "gpcam") Mode for the saved project.
        :param completed: (bool, default True) Include completed observations when True.

        :return: (Gp) Original object with isolated storage and a saved pending snapshot.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = Gp(exp_par=PARAMETERS, storage_path=directory.name, restart=False, optimizer=optimizer)
        gp.initialize()
        if completed:
            if optimizer == 'gpcam':
                gp.gpcam_replace_dataset([
                    {'trial_id': 'real', 'parameters': {'x': .5}, 'value': 3., 'variance': .2},
                    {'trial_id': 'other', 'parameters': {'x': 1.}, 'value': 2., 'variance': .4},
                ])
            else:
                gp.gridsearch_record_observation((1,), 3., .2)
                gp.gridsearch_record_observation((1,), 3.2, .2)
            gp.results_io()
        gp.register_trial([.5], trial_id='pending', itlabel=4)
        if completed and optimizer == 'gpcam':
            gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
            gp.gpcam_phantom_tell([[.5]])
            self.assertEqual(len(gp.my_ae.x_data), 3)
            self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['real', 'other'])
        gp.trials_in_flight_save_to_file()
        return gp

    def restart(self, original, cls=Gp, keep_in_flight=True):
        """
        Construct a new object from the original object's saved project.
        :param original: (Gp) Object whose storage directory should be recovered.
        :param cls: (class, default Gp) Core or passive optimizer implementation.
        :param keep_in_flight: (bool, default True) Restore saved pending registrations when True.

        :return: (Gp) Newly constructed object before model initialization.
        """
        return cls(exp_par=PARAMETERS, storage_path=original.spath, optimizer=original.optimizer,
                   restart=True, keep_in_flight=keep_in_flight, gpcam_init_dataset_size=2)


class TestRestartOptions(RestartFixtures, unittest.TestCase):
    def test_keep_or_drop_controls_model_phantoms_without_removing_real_data(self):
        """
        Verify core and passive recovery preserve real readings at pending coordinates.

        :return: no return value
        """
        for cls in (Gp, broker.PSEPointService):
            for keep in (True, False):
                with self.subTest(cls=cls.__name__, keep=keep):
                    original = self.saved_project()
                    snapshot = Path(original.spath) / 'results' / 'current_iterations.pkl'
                    observations = Path(original.spath) / 'results' / 'gpCAMstream.pkl'
                    pending_before, completed_before = snapshot.read_bytes(), observations.read_bytes()
                    restored = self.restart(original, cls, keep)
                    self.assertEqual(snapshot.read_bytes(), pending_before)
                    restored.initialize()
                    self.assertEqual(set(restored._in_flight), {'pending'} if keep else set())
                    np.testing.assert_array_equal(restored.my_ae.x_data,
                                                  [[.5], [1.], [.5]] if keep else [[.5], [1.]])
                    np.testing.assert_array_equal(restored.my_ae.y_data[:2].reshape(-1), [3., 2.])
                    self.assertEqual(restored.gpCAMstream['trial_id'].tolist(), ['real', 'other'])
                    self.assertEqual(observations.read_bytes(), completed_before)
                    if keep:
                        self.assertEqual(snapshot.read_bytes(), pending_before)
                        self.assertEqual(restored._in_flight['pending'].itlabel, 4)
                    else:
                        self.assertTrue(pd.read_pickle(snapshot).empty)
                        again = self.restart(original, cls)
                        again.initialize()
                        self.assertEqual(again._in_flight, {})
                        np.testing.assert_array_equal(again.my_ae.x_data, [[.5], [1.]])

    def test_pending_only_restart_drop_has_no_phantoms_or_occupied_capacity(self):
        """
        Verify pending-only files can be dropped without a completed GP stream.

        :return: no return value
        """
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                original = self.saved_project(completed=False)
                restored = self.restart(original, cls, keep_in_flight=False)
                restored.initialize()
                self.assertEqual(restored._in_flight, {})
                self.assertTrue(restored.gpCAMstream.empty)
                self.assertIsNone(restored.my_ae.x_data)
                self.assertEqual(restored.gp_iteration, 0)

    def test_grid_drop_retains_weighted_results_and_counts(self):
        """
        Verify dropping pending grid trials retains the saved observation statistics.

        :return: no return value
        """
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                original = self.saved_project(optimizer='grid')
                restored = self.restart(original, cls, keep_in_flight=False)
                restored.initialize()
                self.assertEqual(restored._in_flight, {})
                np.testing.assert_array_equal(restored.results, original.results)
                np.testing.assert_array_equal(restored.variances, original.variances)
                np.testing.assert_array_equal(restored.n_iter, original.n_iter)
                self.assertEqual(restored.n_iter[1], 2)

    def test_failed_model_preparation_preserves_pending_snapshot_until_retry(self):
        """
        Verify a failed restart cannot discard the pending file before model readiness.

        :return: no return value
        """
        original = self.saved_project()
        snapshot = Path(original.spath) / 'results' / 'current_iterations.pkl'
        before = snapshot.read_bytes()
        restored = self.restart(original, keep_in_flight=False)
        with patch('pse.gp.GPOptimizer', side_effect=ValueError('model failed')):
            with self.assertRaisesRegex(ValueError, 'model failed'):
                restored.initialize()
        self.assertFalse(restored._initialized)
        self.assertEqual(snapshot.read_bytes(), before)
        restored.initialize()
        self.assertTrue(pd.read_pickle(snapshot).empty)

    def test_failed_snapshot_replacement_preserves_file_and_allows_retry(self):
        """
        Verify snapshot replacement failure preserves the old file and removes temporary files.

        :return: no return value
        """
        original = self.saved_project()
        snapshot = Path(original.spath) / 'results' / 'current_iterations.pkl'
        before = snapshot.read_bytes()
        restored = self.restart(original, keep_in_flight=False)
        with patch('pse.gp.os.replace', side_effect=OSError('cannot replace snapshot')):
            with self.assertRaisesRegex(OSError, 'cannot replace snapshot'):
                restored.initialize()
        self.assertFalse(restored._initialized)
        self.assertEqual(snapshot.read_bytes(), before)
        self.assertEqual(list(snapshot.parent.glob('.current_iterations-*.tmp')), [])
        restored.initialize()
        self.assertTrue(pd.read_pickle(snapshot).empty)

    def test_fresh_start_replaces_stale_pending_snapshot_after_initialization(self):
        """
        Verify an explicitly fresh run cannot resurrect old pending work on a later restart.

        :return: no return value
        """
        original = self.saved_project()
        fresh = Gp(exp_par=PARAMETERS, storage_path=original.spath, restart=False)
        self.assertEqual(fresh._in_flight, {})
        fresh.initialize()
        self.assertTrue(fresh.gpCAMstream.empty)
        self.assertIsNone(fresh.my_ae.x_data)
        snapshot = Path(original.spath) / 'results' / 'current_iterations.pkl'
        self.assertTrue(pd.read_pickle(snapshot).empty)

    def test_restart_options_require_booleans_and_constructor_rejects_resume(self):
        """
        Verify recovery options cannot silently interpret strings or legacy resume settings.

        :return: no return value
        """
        for name in ('restart', 'keep_in_flight'):
            for value in ('false', 1, None):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, 'booleans'):
                    Gp(exp_par=PARAMETERS, **{name: value})
        with self.assertRaises(TypeError):
            Gp(exp_par=PARAMETERS, resume=True)

    def test_server_restart_after_stop_loads_saved_data_with_selected_pending_policy(self):
        """
        Verify server startup applies restart options and creates a new optimizer after stop.

        :return: no return value
        """
        original = self.saved_project()
        server = GpServer()
        client = server.app.test_client()
        previous = None
        for keep in (True, False):
            with patch.object(Gp, 'gpcam_optimization_loop', return_value=True):
                response = client.post('/start_pse', json={
                    'exp_par': PARAMETERS, 'storage_path': original.spath,
                    'restart': True, 'keep_in_flight': keep,
                    'gpcam_init_dataset_size': 2,
                })
                self.assertEqual(response.status_code, 200)
                server.p.join(timeout=5)
                self.assertFalse(server.p.is_alive())
            current = server.gpo
            self.assertIsNot(current, previous)
            self.assertEqual(len(current.gpCAMstream), 2)
            self.assertEqual(set(current._in_flight), {'pending'} if keep else set())
            self.assertEqual(len(current.my_ae.x_data), 3 if keep else 2)
            self.assertEqual(client.get('/stop_pse').text, 'PSE stopped')
            self.assertIsNone(server.gpo)
            previous = current


class TestBrokerRestartOptions(RestartFixtures, unittest.IsolatedAsyncioTestCase):
    async def test_broker_drop_is_applied_before_readiness_and_ignores_late_results(self):
        """
        Verify broker recovery drops pending phantoms and publishes the updated snapshot.

        :return: no return value
        """
        original = self.saved_project()
        worker = broker.PSEBrokerWorker()

        async def check_ready(key, payload):
            """
            Check model and persistence at the readiness publication boundary.
            :param key: (string) Published event topic.
            :param payload: (dict) Readiness event payload.

            :return: no return value
            """
            self.assertTrue(payload['has_service'])
            self.assertEqual(worker._service._in_flight, {})
            np.testing.assert_array_equal(worker._service.my_ae.x_data, [[.5], [1.]])
            snapshot = Path(original.spath) / 'results' / 'current_iterations.pkl'
            self.assertTrue(pd.read_pickle(snapshot).empty)

        worker._emit = AsyncMock(side_effect=check_ready)
        await worker._handle_configure({
            'campaign_id': 'drop-pending', 'parameter_space': PARAMETERS,
            'storage_path': original.spath, 'restart': True, 'keep_in_flight': False,
        })
        worker._emit.assert_awaited_once()
        service = worker._service
        service.submit_result('pending', 99., .1)
        self.assertEqual(service.gpCAMstream['trial_id'].tolist(), ['real', 'other'])
        np.testing.assert_array_equal(service.my_ae.x_data, [[.5], [1.]])

    async def test_invalid_restart_configuration_does_not_replace_active_service(self):
        """
        Verify ambiguous legacy flags and invalid booleans are rejected before service changes.

        :return: no return value
        """
        original = self.saved_project()
        service = self.restart(original, broker.PSEPointService)
        service.initialize()
        worker = broker.PSEBrokerWorker()
        worker._service = service
        worker._emit = AsyncMock()
        for options in ({'resume': True}, {'restart': 'false'}, {'keep_in_flight': 'false'}):
            with self.subTest(options=options), self.assertLogs(broker.logger, level='ERROR'):
                await worker._handle_configure({
                    'campaign_id': 'invalid', 'parameter_space': PARAMETERS,
                    'storage_path': original.spath, **options,
                })
            self.assertIs(worker._service, service)
        worker._emit.assert_not_awaited()
