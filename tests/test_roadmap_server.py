"""Check Flask server wiring without a RabbitMQ connection."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pse.gp_server import GpServer
from roadmap_test_support import load_broker_worker


class TestRoadmapServer(unittest.TestCase):
    def setUp(self):
        broker_module = ModuleType('pse.roadmap.broker_worker')
        self.worker = MagicMock()
        broker_module.PSEBrokerWorker = MagicMock(return_value=self.worker)
        broker_module.PSEPointService = MagicMock()
        self.service_factory = broker_module.PSEPointService
        broker_module.ACQUISITION_FUNCTIONS = {'variance': 'variance'}

        server_path = Path(__file__).resolve().parents[1] / 'pse/roadmap/gp_server.py'
        spec = importlib.util.spec_from_file_location('_test_roadmap_server', server_path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'pse.roadmap.broker_worker': broker_module}):
            spec.loader.exec_module(module)
        self.server_class = module.BrokerGpServer

    def test_registers_core_and_roadmap_routes_once(self):
        server = self.server_class()
        self.assertIsInstance(server, GpServer)
        routes = [rule.rule for rule in server.app.url_map.iter_rules()]
        for route in (
            '/', '/get_status', '/resume_pse', '/pause_pse', '/run_pse',
            '/start_pse', '/stop_pse', '/get_info',
        ):
            with self.subTest(route=route):
                self.assertEqual(routes.count(route), 1)

        client = server.app.test_client()
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.get('/get_status').text, 'idle')
        self.assertEqual(client.get('/get_info').json, {
            'has_service': False,
            'status': 'idle',
            'storage_path': None,
            'acquisition_functions': ['variance'],
        })
        self.assertEqual(client.get('/start_pse').status_code, 405)
        self.worker.start.assert_called_once_with()

    def test_retains_service_configured_during_broker_start(self):
        service = SimpleNamespace(task_dict={'status': 'running'}, spath='/tmp/study')
        self.worker.start.side_effect = lambda: self.worker._on_service_changed(service)

        server = self.server_class()

        self.assertIs(server.gpo, service)
        self.assertFalse(server.task_dict['cancelled'])
        self.assertTrue(server.app.test_client().get('/get_info').json['has_service'])

    def make_running_server(self):
        server = self.server_class()
        service = SimpleNamespace(
            _paused=False,
            task_dict={'status': 'running', 'paused': False},
            spath='/tmp/study',
        )
        server._sync_gpo(service)
        return server, service, server.app.test_client()

    def test_second_start_is_rejected_when_running_or_paused(self):
        server, service, client = self.make_running_server()
        for paused in (False, True):
            with self.subTest(paused=paused):
                if paused:
                    client.get('/pause_pse')
                self.assertEqual(client.post('/start_pse', json={}).status_code, 400)
                self.assertIs(server.gpo, service)
        self.service_factory.create_initialized.assert_not_called()

    def test_start_still_initializes_and_registers_a_service(self):
        server = self.server_class()
        response = server.app.test_client().post('/start_pse', json={'exp_par': []})
        self.assertEqual(response.status_code, 200)
        self.service_factory.create_initialized.assert_called_once_with(exp_par=[])
        self.worker.set_service.assert_called_once_with(
            self.service_factory.create_initialized.return_value)

    def test_pause_resume_preserves_service_and_reports_state(self):
        server, service, client = self.make_running_server()
        self.assertEqual(client.get('/pause_pse').status_code, 200)
        self.assertTrue(service._paused)
        self.assertTrue(service.task_dict['paused'])
        self.assertTrue(server.task_dict['paused'])
        self.assertEqual(client.get('/get_status').text, 'paused')
        # Outstanding results can change training status without unpausing PSE.
        service.task_dict['status'] = 'retraining'
        self.assertEqual(client.get('/get_info').json['status'], 'paused')

        response = client.post('/resume_pse', json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, 'PSE resumed')
        self.assertFalse(service._paused)
        self.assertFalse(service.task_dict['paused'])
        self.assertFalse(server.task_dict['paused'])
        self.assertIs(server.gpo, service)
        self.assertIsNone(server.p)
        self.assertEqual(client.get('/get_status').text, 'retraining')
        self.service_factory.assert_not_called()
        self.worker.set_service.assert_not_called()

    def test_passive_service_rejects_local_run_without_creating_worker(self):
        """
        Verify the inherited execution route cannot start a loop on a passive broker service.

        :return: no return value
        """
        server, service, client = self.make_running_server()
        with patch('pse.gp_server.Thread') as thread:
            response = client.post('/run_pse', json={})
        self.assertEqual(response.status_code, 409)
        self.assertIs(server.gpo, service)
        self.assertIsNone(server.p)
        self.assertFalse(service._paused)
        thread.assert_not_called()

    def test_invalid_resume_payload_does_not_unpause(self):
        server, service, client = self.make_running_server()
        client.get('/pause_pse')
        for payload in (None, [], 'invalid', {'gpcam_iterations': 7}, {'restart': True}):
            with self.subTest(payload=payload):
                response = client.post('/resume_pse', data=json.dumps(payload),
                                       content_type='application/json')
                self.assertEqual(response.status_code, 400)
                self.assertTrue(service._paused)
                self.assertTrue(server.task_dict['paused'])

    def test_resume_without_a_paused_service_does_not_start_one(self):
        server = self.server_class()
        client = server.app.test_client()
        self.assertEqual(client.post('/resume_pse', json={}).text, 'PSE was not paused.')
        server._sync_gpo(SimpleNamespace(_paused=False, task_dict={}, spath='/tmp/study'))
        self.assertEqual(client.post('/resume_pse', json={}).text, 'PSE was not paused.')
        self.service_factory.assert_not_called()


class TestRoadmapBrokerPause(unittest.IsolatedAsyncioTestCase):
    """Exercise real broker handlers and GP updates; mock only AMQP transport.

    ROADMAP pause must gate suggestions while preserving outstanding results.
    These checks do not require the optional broker packages or RabbitMQ.
    """

    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        broker = load_broker_worker()

        spec = importlib.util.spec_from_file_location(
            '_test_broker_pause_server', root / 'pse/roadmap/gp_server.py',
        )
        server_module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'pse.roadmap.broker_worker': broker}):
            spec.loader.exec_module(server_module)
        with patch.object(broker.PSEBrokerWorker, 'start'):
            self.server = server_module.BrokerGpServer()
        self.worker = self.server._broker
        self.worker._emit = AsyncMock()
        self.client = self.server.app.test_client()

        directory = tempfile.TemporaryDirectory(prefix='pse-pause-test-')
        self.addCleanup(directory.cleanup)
        self.service = broker.PSEPointService(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.25, optimize=True)],
            storage_path=directory.name, restart=False,
        )
        self.service.initialize()
        self.worker.set_service(self.service)

    async def test_pause_declines_points_and_resume_reenables_them(self):
        model = self.service.my_ae
        self.client.get('/pause_pse')
        await self.worker._handle_request_point({'campaign_id': 'study'})
        self.worker._emit.assert_not_awaited()
        self.assertEqual(self.service._in_flight, {})

        self.assertEqual(self.client.post('/resume_pse', json={}).status_code, 200)
        self.assertIs(self.service.my_ae, model)
        await self.worker._handle_request_point({'campaign_id': 'study'})
        self.worker._emit.assert_awaited_once()
        self.assertEqual(len(self.service._in_flight), 1)

    async def test_failed_replacement_clears_http_service_without_false_ready_and_can_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = {
                'campaign_id': 'replacement', 'storage_path': directory, 'restart': False,
                'parameter_space': self.service.exp_par.assign(optimize=True).to_dict(orient='records'),
                'constraints': [{'terms': {'x': 1.}, 'op': '<=', 'rhs': -1.}],
            }
            with self.assertLogs(level='WARNING'):
                await self.worker._handle_configure(payload)
                await self.worker._handle_request_point({'campaign_id': 'replacement'})
            self.assertIsNone(self.worker._service)
            self.assertIsNone(self.server.gpo)
            self.assertEqual(self.client.get('/get_status').text, 'idle')
            self.assertFalse(self.client.get('/get_info').json['has_service'])
            self.worker._emit.assert_not_awaited()

            payload['constraints'] = []
            await self.worker._handle_configure(payload)
            self.assertIs(self.server.gpo, self.worker._service)
            self.assertIsNot(self.server.gpo, self.service)
            self.assertEqual(self.client.get('/get_info').json['storage_path'], directory)
            self.worker._emit.assert_awaited_once()
            self.assertTrue(self.worker._emit.call_args.args[1]['has_service'])

    async def test_outstanding_result_updates_gp_while_paused(self):
        await self.worker._handle_request_point({})
        trial_id = next(iter(self.service._in_flight))
        self.client.get('/pause_pse')

        await self.worker._handle_submit_result({
            'trial_id': trial_id, 'value': 2.5, 'variance': .01,
        })

        self.assertNotIn(trial_id, self.service._in_flight)
        self.assertEqual(len(self.service.gpCAMstream), 1)
        self.assertEqual(self.service.gpCAMstream.iloc[0]['value'], 2.5)
        self.assertEqual(self.service.my_ae.y_data.item(), 2.5)
        self.assertTrue(self.service._paused)
        self.assertTrue(self.service.task_dict['paused'])
        self.assertEqual(self.client.get('/get_status').text, 'paused')
        saved = json.loads(
            (Path(self.service.spath) / 'results/gpCAMstream.json').read_text()
        )
        self.assertEqual(saved[0]['value'], 2.5)
        optimizer = self.service.my_ae
        self.client.post('/resume_pse', json={})
        self.assertIs(self.service.my_ae, optimizer)
        self.assertEqual(len(self.service.gpCAMstream), 1)


if __name__ == '__main__':
    unittest.main()
