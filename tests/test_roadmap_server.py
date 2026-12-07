"""Check Flask server wiring without a RabbitMQ connection."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pse.gp_server import GpServer


class TestRoadmapServer(unittest.TestCase):
    def setUp(self):
        broker_module = ModuleType('pse.roadmap.broker_worker')
        self.worker = MagicMock()
        broker_module.PSEBrokerWorker = MagicMock(return_value=self.worker)
        broker_module.PSEPointService = MagicMock()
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
            '/', '/get_status', '/resume_pse', '/pause_pse',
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


if __name__ == '__main__':
    unittest.main()
