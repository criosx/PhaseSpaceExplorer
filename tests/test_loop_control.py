"""Resume controls availability; explicit execution controls the core worker."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp
from pse.gp_server import GpServer


PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestLoopControl(unittest.TestCase):
    def prepared_server(self, optimizer='gpcam'):
        """
        Create an initialized paused optimizer with retained hardware and shared control state.
        :param optimizer: (string, default "gpcam") Optimizer mode to exercise.

        :return: (GpServer) Core server bound to a paused optimizer in temporary storage.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = Gp.create_initialized(exp_par=PARAMETERS, storage_path=directory.name,
                                   restart=False, optimizer=optimizer)
        server = GpServer()
        server.gpo = gp
        server.task_dict.update(paused=True, cancelled=False, status='paused', progress='50%')
        gp.task_dict = server.task_dict
        return server

    def test_resume_creates_no_worker_and_preserves_model_data_and_files(self):
        """
        Verify unpause is a pure control transition even with real and phantom GP observations.

        :return: no return value
        """
        server = self.prepared_server()
        gp = server.gpo
        gp.gpcam_replace_dataset([{'trial_id': 'real', 'parameters': {'x': 0.},
                                  'value': 3., 'variance': .1}])
        gp.register_trial([.5], trial_id='pending')
        gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
        gp.gpcam_phantom_tell([[.5]])
        gp.my_ae.set_hyperparameters(np.array([2., .4]))
        gp.results_io()
        gp.trials_in_flight_save_to_file()
        before = {file.name: file.read_bytes() for file in (Path(gp.spath) / 'results').iterdir()}
        model, queue, registry = gp.my_ae, gp.measurement_results_queue, gp._in_flight
        client = server.app.test_client()
        with patch('pse.gp_server.Thread') as thread, patch.object(gp, 'run') as run:
            self.assertEqual(client.post('/resume_pse', json={}).text, 'PSE resumed')
        thread.assert_not_called()
        run.assert_not_called()
        self.assertIsNone(server.p)
        self.assertFalse(server.task_dict['paused'])
        self.assertEqual(server.task_dict['progress'], '50%')
        self.assertEqual(client.get('/get_status').text, 'ready')
        self.assertIs(gp.my_ae, model)
        self.assertIs(gp.measurement_results_queue, queue)
        self.assertIs(gp._in_flight, registry)
        self.assertTrue(gp._hardware_prepared)
        np.testing.assert_array_equal(model.x_data, [[0.], [.5]])
        np.testing.assert_array_equal(model.hyperparameters, [2., .4])
        self.assertEqual(before, {file.name: file.read_bytes() for file in (Path(gp.spath) / 'results').iterdir()})

    def test_explicit_run_reuses_ready_optimizer_in_both_modes(self):
        """
        Verify Run follows Resume as a separate request without rebuilding prepared state.

        :return: no return value
        """
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                server = self.prepared_server(optimizer)
                gp, client = server.gpo, server.app.test_client()
                model = gp.my_ae
                loop_name = ('gpcam' if optimizer == 'gpcam' else 'gridsearch') + '_optimization_loop'
                with patch.object(gp, 'gp_hardware_initialization') as hardware, \
                        patch.object(gp, 'gpcam_init_ae') as build, \
                        patch.object(gp, loop_name, return_value=True) as loop:
                    client.post('/resume_pse', json={})
                    loop.assert_not_called()
                    self.assertEqual(client.post('/run_pse', json={}).text, 'PSE loop started')
                    server.p.join(timeout=5)
                self.assertFalse(server.p.is_alive())
                self.assertIs(server.gpo, gp)
                self.assertIs(gp.my_ae, model)
                hardware.assert_not_called()
                build.assert_not_called()
                loop.assert_called_once_with()
                self.assertEqual(client.get('/get_status').text, 'idle')

    def test_run_rejects_missing_cancelled_paused_uninitialized_and_configured_requests(self):
        """
        Verify execution cannot create, unpause, or reconfigure an optimizer implicitly.

        :return: no return value
        """
        missing = GpServer()
        self.assertEqual(missing.app.test_client().post('/run_pse', json={}).status_code, 400)
        for reason in ('cancelled', 'paused', 'uninitialized', 'configuration'):
            with self.subTest(reason=reason):
                server = self.prepared_server()
                client = server.app.test_client()
                client.post('/resume_pse', json={})
                payload = {}
                if reason == 'cancelled':
                    server.task_dict['cancelled'] = True
                elif reason == 'paused':
                    server.task_dict['paused'] = True
                elif reason == 'uninitialized':
                    server.gpo._initialized = False
                else:
                    payload = {'gpcam_iterations': 7}
                before = dict(server.task_dict)
                with patch('pse.gp_server.Thread') as thread:
                    self.assertEqual(client.post('/run_pse', json=payload).status_code, 400)
                thread.assert_not_called()
                self.assertEqual(server.task_dict, before)

    def test_ready_optimizer_requires_stop_before_replacement_and_can_pause_again(self):
        """
        Verify unpaused readiness retains configuration ownership without a running worker.

        :return: no return value
        """
        server = self.prepared_server()
        client, gp = server.app.test_client(), server.gpo
        client.post('/resume_pse', json={})
        response = client.post('/start_pse', json={'exp_par': PARAMETERS, 'restart': True})
        self.assertEqual(response.status_code, 400)
        self.assertIs(server.gpo, gp)
        self.assertEqual(client.get('/get_status').text, 'ready')
        self.assertEqual(client.get('/pause_pse').text, 'PSE paused')
        self.assertEqual(client.get('/get_status').text, 'paused')
        self.assertIsNone(server.p)

    def test_stop_after_resume_shuts_down_retained_hardware_without_running(self):
        """
        Verify Stop releases ready hardware when Resume has not been followed by Run.

        :return: no return value
        """
        server = self.prepared_server()
        client, gp = server.app.test_client(), server.gpo
        client.post('/resume_pse', json={})
        with patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown, \
                patch.object(gp, 'run') as run:
            self.assertEqual(client.get('/stop_pse').text, 'PSE stopped')
        shutdown.assert_called_once_with()
        run.assert_not_called()
        self.assertFalse(gp._hardware_prepared)
        self.assertIsNone(server.gpo)
        self.assertEqual(client.get('/get_status').text, 'idle')

    def test_failed_run_can_retry_without_resuming_again(self):
        """
        Verify failed thread launch preserves ready state, progress, model identity, and flags.

        :return: no return value
        """
        for failing_operation in ('construction', 'start'):
            with self.subTest(failing_operation=failing_operation):
                server = self.prepared_server()
                client, gp = server.app.test_client(), server.gpo
                client.post('/resume_pse', json={})
                model = gp.my_ae
                with patch('pse.gp_server.Thread') as thread:
                    if failing_operation == 'construction':
                        thread.side_effect = RuntimeError('cannot create worker')
                    else:
                        thread.return_value.start.side_effect = RuntimeError('cannot start worker')
                    self.assertEqual(client.post('/run_pse', json={}).status_code, 500)
                self.assertFalse(server.task_dict['paused'])
                self.assertFalse(server.task_dict['cancelled'])
                self.assertEqual(server.task_dict['progress'], '50%')
                self.assertEqual(client.get('/get_status').text, 'ready')
                self.assertIsNone(server.p)
                self.assertIs(gp.my_ae, model)
                with patch.object(gp, 'gpcam_optimization_loop', return_value=True), \
                        patch.object(gp, 'prepare_resume', side_effect=AssertionError('must not resume twice')):
                    self.assertEqual(client.post('/run_pse', json={}).status_code, 200)
                    server.p.join(timeout=5)
                self.assertFalse(server.p.is_alive())

    def test_concurrent_run_requests_start_only_one_worker(self):
        """
        Verify simultaneous execution requests cannot create duplicate workers on one optimizer.

        :return: no return value
        """
        server = self.prepared_server()
        server.app.test_client().post('/resume_pse', json={})
        entered, finish = Event(), Event()

        def loop():
            """
            Retain a live execution worker until both request responses have been checked.

            :return: (bool) True after the test releases the worker.
            """
            entered.set()
            finish.wait(timeout=5)
            return True

        def request_run():
            """
            Submit an independent HTTP execution request.

            :return: (int) HTTP response status code.
            """
            return server.app.test_client().post('/run_pse', json={}).status_code

        with patch.object(server.gpo, 'gpcam_optimization_loop', side_effect=loop) as operation:
            try:
                with ThreadPoolExecutor(max_workers=2) as requests:
                    responses = list(requests.map(lambda _: request_run(), range(2)))
                self.assertTrue(entered.wait(timeout=2))
                self.assertEqual(sorted(responses), [200, 400])
                self.assertEqual(server.app.test_client().get('/get_status').text, 'running')
                operation.assert_called_once_with()
            finally:
                finish.set()
                if server.p is not None:
                    server.p.join(timeout=5)

    def test_stop_blocks_start_until_captured_finished_worker_has_been_released(self):
        """
        Verify a finished old loop cannot let Start race ahead of its pending Stop cleanup.

        :return: no return value
        """
        server = self.prepared_server()
        client, gp = server.app.test_client(), server.gpo
        server.task_dict.update(paused=False, status='running')
        joining, finish_stop = Event(), Event()

        def delayed_join(timeout=None):
            """
            Pause Stop after the old worker finishes but before its join returns.
            :param timeout: (float or None, default None) Zero permits ordinary finished-thread cleanup.

            :return: no return value
            """
            if timeout is None:
                gp._hardware_prepared = False
                server.task_dict['status'] = 'idle'  # The exiting loop can overwrite status.
                joining.set()
                if not finish_stop.wait(timeout=5):
                    raise RuntimeError('Stop regression synchronization timed out.')

        worker = Mock(is_alive=Mock(return_value=False), join=Mock(side_effect=delayed_join))
        server.p = worker
        with ThreadPoolExecutor(max_workers=1) as requests:
            stopping = requests.submit(lambda: server.app.test_client().get('/stop_pse'))
            try:
                self.assertTrue(joining.wait(timeout=2))
                self.assertEqual(client.get('/get_status').text, 'stopping')
                with patch.object(Gp, 'run', return_value=True) as run:
                    for endpoint in ('/start_pse', '/run_pse', '/resume_pse'):
                        payload = ({'exp_par': PARAMETERS, 'storage_path': gp.spath, 'restart': False}
                                   if endpoint == '/start_pse' else {})
                        with self.subTest(endpoint=endpoint):
                            self.assertEqual(client.post(endpoint, json=payload).status_code, 409)
                    run.assert_not_called()
                self.assertEqual(client.get('/pause_pse').status_code, 409)
                self.assertEqual(client.get('/stop_pse').text, 'PSE is already stopping.')
                self.assertIs(server.gpo, gp)
                self.assertIs(server.p, worker)
                worker.join.assert_called_once_with()
            finally:
                finish_stop.set()
                response = stopping.result(timeout=5)
        self.assertEqual(response.text, 'PSE stopped')
        self.assertIsNone(server.gpo)
        self.assertIsNone(server.p)
        self.assertEqual(client.get('/get_status').text, 'idle')
        with patch.object(Gp, 'run', return_value=True):
            response = client.post('/start_pse', json={
                'exp_par': PARAMETERS, 'storage_path': gp.spath, 'restart': False,
            })
            replacement, new_worker = server.gpo, server.p
            new_worker.join(timeout=5)
        self.assertEqual(response.status_code, 200)
        self.assertIsNot(replacement, gp)
        self.assertIs(server.gpo, replacement)
        self.assertIs(server.p, new_worker)

    def test_stop_only_releases_the_optimizer_and_worker_it_captured(self):
        """
        Verify an external replacement is not shut down, cleared, or marked idle by an older Stop.

        :return: no return value
        """
        server = self.prepared_server()
        gp = server.gpo
        shutting_down, finish_stop = Event(), Event()

        def delayed_shutdown():
            """
            Hold captured-object shutdown while an extension replaces server references.

            :return: (bool) True once cleanup is permitted to finish.
            """
            shutting_down.set()
            if not finish_stop.wait(timeout=5):
                raise RuntimeError('Shutdown regression synchronization timed out.')
            return True

        replacement = Mock(_hardware_prepared=True)
        worker = Mock()
        with patch.object(gp, 'gp_hardware_shutdown', side_effect=delayed_shutdown) as shutdown, \
                ThreadPoolExecutor(max_workers=1) as requests:
            stopping = requests.submit(lambda: server.app.test_client().get('/stop_pse'))
            try:
                self.assertTrue(shutting_down.wait(timeout=2))
                # Protect against direct reference replacement by extension code as well as HTTP starts.
                with server._worker_lock:
                    server.gpo, server.p = replacement, worker
                    server.task_dict.update(status='running', cancelled=False, paused=False)
            finally:
                finish_stop.set()
                response = stopping.result(timeout=5)
        self.assertEqual(response.text, 'PSE stopped')
        self.assertIs(server.gpo, replacement)
        self.assertIs(server.p, worker)
        self.assertEqual(server.task_dict['status'], 'running')
        self.assertFalse(server.task_dict['cancelled'])
        self.assertFalse(gp._hardware_prepared)
        self.assertTrue(replacement._hardware_prepared)
        replacement.gp_hardware_shutdown.assert_not_called()
        shutdown.assert_called_once_with()

    def test_failed_ready_shutdown_retains_references_and_can_retry_stop(self):
        """
        Verify failed cleanup releases the stopping guard but retains the cancelled optimizer for retry.

        :return: no return value
        """
        for result in (False, OSError('shutdown failed')):
            with self.subTest(result=result):
                server = self.prepared_server()
                gp, client = server.gpo, server.app.test_client()
                with patch.object(gp, 'gp_hardware_shutdown') as shutdown:
                    if isinstance(result, Exception):
                        shutdown.side_effect = result
                    else:
                        shutdown.return_value = result
                    with self.assertLogs(server.app.logger, level='ERROR'):
                        self.assertEqual(client.get('/stop_pse').status_code, 500)
                self.assertIs(server.gpo, gp)
                self.assertTrue(gp._hardware_prepared)
                self.assertTrue(server.task_dict['cancelled'])
                self.assertEqual(client.get('/get_status').text, 'failure - could not stop PSE')
                with patch.object(gp, 'gp_hardware_shutdown', return_value=True):
                    self.assertEqual(client.get('/stop_pse').text, 'PSE stopped')
                self.assertIsNone(server.gpo)
                self.assertFalse(gp._hardware_prepared)
                self.assertEqual(client.get('/get_status').text, 'idle')
