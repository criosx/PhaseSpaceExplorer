"""Regression checks for the core server's thread-start extension hook."""

from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from pse.gp import Gp
from pse.gp_server import GpServer


class TestGpServerStartup(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='pse-server-test-')
        self.addCleanup(directory.cleanup)
        self.data = {
            'storage_path': directory.name,
            'restart': False,
            'exp_par': [dict(name='x', type='parameter', value=0., lower_opt=0.,
                             upper_opt=1., step_opt=.25, optimize=True)],
        }
        self.server = GpServer()
        self.client = self.server.app.test_client()

    def test_start_resume_and_explicit_run_preserve_gp_identity(self):
        # Use real GP initialization and threads, without simulated hardware waits.
        """
        Verify resume retains the optimizer without launching execution until an explicit run request.

        :return: no return value
        """
        with patch.object(Gp, 'run', autospec=True) as run:
            response = self.client.post('/start_pse', json=self.data)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, 'PSE started')
            self.server.p.join(timeout=5)
            self.assertFalse(self.server.p.is_alive())
            gp = self.server.gpo
            run.assert_called_once_with(gp, self.server.task_dict)

            gp.initialize()
            iterations = gp.gpcam_iterations
            self.client.get('/pause_pse')
            response = self.client.post('/resume_pse', json={})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, 'PSE resumed')
            self.assertIsNone(self.server.p)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(self.client.get('/get_status').text, 'ready')
            self.assertEqual(self.client.post('/run_pse', json={}).text, 'PSE loop started')
            self.server.p.join(timeout=5)
            self.assertFalse(self.server.p.is_alive())
            self.assertIs(self.server.gpo, gp)
            self.assertEqual(gp.gpcam_iterations, iterations)
            self.assertEqual(run.call_count, 2)
            run.assert_called_with(gp, self.server.task_dict)

    def test_invalid_start_returns_initialization_error_without_a_thread(self):
        self.data['exp_par'][0]['optimize'] = False
        response = self.client.post('/start_pse', json=self.data)
        self.assertEqual(response.status_code, 400)
        self.assertIn('No optimization parameters selected', response.text)
        self.assertTrue(self.server.task_dict['cancelled'])
        self.assertEqual(self.server.task_dict['progress'], '100%')
        self.assertIsNone(self.server.p)
        self.assertIsNone(self.server.gpo)

    def test_resume_returns_initialization_error_instead_of_success(self):
        """
        Verify invalid resume returns an error while retaining pause and shared control state.

        :return: no return value
        """
        self.server.gpo = Gp(**self.data)
        self.server.task_dict.update(cancelled=False, paused=True)
        self.data['exp_par'][0]['optimize'] = False
        response = self.client.post('/resume_pse', json=self.data)
        self.assertEqual(response.status_code, 400)
        self.assertIn('Resume accepts no configuration', response.text)
        self.assertFalse(self.server.task_dict['cancelled'])
        self.assertTrue(self.server.task_dict['paused'])
        self.assertIsNone(self.server.p)

    def test_subclass_thread_start_hook_is_used(self):
        class CustomServer(GpServer):
            def start_gp_thread(self, data, gpobject=None):
                self.received = data, gpobject
                return 'Custom startup'

        server = CustomServer()
        response = server.app.test_client().post('/start_pse', json={
            'client': 'Test Ackley Function', 'custom_option': 42,
        })
        self.assertEqual(response.text, 'Custom startup')
        self.assertEqual(server.received, ({'custom_option': 42}, Gp))

    def test_resume_after_cancellation_does_not_restart(self):
        self.server.task_dict.update(cancelled=True, paused=True)
        response = self.client.post('/resume_pse', json={})
        self.assertEqual(response.text, 'PSE was canceled')
        self.assertIsNone(self.server.p)

    def test_pause_while_idle_does_not_pause_the_next_start(self):
        """
        Verify idle pause cannot block a later fresh startup.

        :return: no return value
        """
        self.assertEqual(self.client.get('/pause_pse').text, 'PSE was not running.')
        self.assertFalse(self.server.task_dict['paused'])
        self.assertIsNone(self.server.gpo)

        observed = []
        with patch.object(Gp, 'run', autospec=True,
                          side_effect=lambda gp, task: observed.append(dict(task))):
            self.assertEqual(self.client.post('/start_pse', json=self.data).status_code, 200)
            self.server.p.join(timeout=5)
        self.assertEqual(len(observed), 1)
        self.assertFalse(observed[0]['paused'])
        self.assertFalse(observed[0]['cancelled'])

    def test_fresh_start_clears_stale_pause_state_without_a_gp(self):
        self.server.task_dict['paused'] = True
        with patch.object(Gp, 'run', autospec=True) as run:
            self.assertEqual(self.client.post('/start_pse', json=self.data).status_code, 200)
            self.server.p.join(timeout=5)
            run.assert_called_once()
        self.assertFalse(self.server.task_dict['paused'])

    def test_paused_run_must_be_stopped_before_a_fresh_start(self):
        with patch.object(Gp, 'run', autospec=True) as run:
            self.client.post('/start_pse', json=self.data)
            self.server.p.join(timeout=5)
            gp = self.server.gpo
            self.client.get('/pause_pse')
            self.assertIsNone(self.server.p)

            with patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
                response = self.client.post('/start_pse', json=self.data)
                self.assertEqual(response.status_code, 400)
                self.assertIn('Resume or stop', response.text)
                self.assertIs(self.server.gpo, gp)
                self.assertTrue(self.server.task_dict['paused'])
                self.assertFalse(self.server.task_dict['cancelled'])
                self.assertEqual(run.call_count, 1)
                shutdown.assert_not_called()

                self.assertEqual(self.client.get('/stop_pse').text, 'PSE stopped')
                shutdown.assert_called_once_with()

            self.assertIsNone(self.server.gpo)
            self.assertEqual(self.client.post('/start_pse', json=self.data).status_code, 200)
            self.server.p.join(timeout=5)
            self.assertIsNot(self.server.gpo, gp)
            self.assertFalse(self.server.task_dict['paused'])
            self.assertFalse(self.server.task_dict['cancelled'])
            self.assertEqual(run.call_count, 2)

    def test_finished_unpaused_run_can_be_replaced(self):
        with patch.object(Gp, 'run', autospec=True) as run:
            self.client.post('/start_pse', json=self.data)
            self.server.p.join(timeout=5)
            gp = self.server.gpo
            self.assertEqual(self.client.post('/start_pse', json=self.data).status_code, 200)
            self.server.p.join(timeout=5)
            self.assertIsNot(self.server.gpo, gp)
            self.assertEqual(run.call_count, 2)


class TestGpServerCommandLine(unittest.TestCase):
    def test_documented_port_argument_reaches_flask_as_an_integer(self):
        path = Path(__file__).resolve().parents[1] / 'pse/gp_server.py'
        with patch.object(sys, 'argv', ['pse.gp_server', '5025']), \
                patch('flask.Flask.run') as run, \
                patch('builtins.input', return_value=''), patch('builtins.print'):
            runpy.run_path(str(path), run_name='__main__')
        run.assert_called_once_with(port=5025)

    def test_usage_requests_a_port_rather_than_a_storage_directory(self):
        path = Path(__file__).resolve().parents[1] / 'pse/gp_server.py'
        with patch.object(sys, 'argv', ['pse.gp_server']), \
                patch('flask.Flask.run') as run, patch('builtins.print') as output:
            with self.assertRaises(SystemExit) as error:
                runpy.run_path(str(path), run_name='__main__')
        self.assertEqual(error.exception.code, 1)
        output.assert_called_once_with('Usage: python -m pse.gp_server <port>')
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
