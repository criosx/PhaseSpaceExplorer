"""Reject empty feasible spaces without registering an unconstrained service."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.25, optimize=True)]
INFEASIBLE = [{'terms': {'x': 1.}, 'op': '<=', 'rhs': -1.}]


class TestRoadmapConstraints(unittest.TestCase):
    def test_infeasible_constraints_reject_initialization_and_suggestions(self):
        cases = (
            INFEASIBLE,
            [{'terms': {'x': 1.}, 'op': '<=', 'rhs': .25},
             {'terms': {'x': 1.}, 'op': '>=', 'rhs': .75}],
        )
        for constraints in cases:
            with self.subTest(constraints=constraints), tempfile.TemporaryDirectory() as directory:
                service = broker.PSEPointService(
                    exp_par=PARAMETERS, storage_path=directory, restart=False,
                    constraints=constraints,
                )
                with self.assertRaisesRegex(ValueError, 'No feasible candidate points'):
                    service.initialize()
                self.assertEqual(service.feasible_point_count, 0)
                self.assertIsNone(service.my_ae)
                self.assertEqual(len(service.gp_discrete_points), 0)
                self.assertEqual(service.gp_evaluation_points.shape, (0, 1))
                with self.assertRaisesRegex(RuntimeError, 'initialize'):
                    service.request_point()
                self.assertEqual(service._in_flight, {})

    def test_feasible_constraints_restrict_candidate_and_evaluation_points(self):
        with tempfile.TemporaryDirectory() as directory:
            service = broker.PSEPointService(
                exp_par=PARAMETERS, storage_path=directory, restart=False,
                constraints=[{'terms': {'x': 1.}, 'op': '<=', 'rhs': .5}],
            )
            service.initialize()
            self.assertEqual(service.feasible_point_count, 3)
            np.testing.assert_array_equal(service.gp_evaluation_points, [[0.], [.25], [.5]])
            np.testing.assert_array_equal(service.gp_discrete_points, service.gp_evaluation_points)
            for _ in range(3):
                _, parameters, _ = service.request_point()
                self.assertIn(parameters['x'], (0., .25, .5))

    def test_unconstrained_service_still_initializes(self):
        with tempfile.TemporaryDirectory() as directory:
            service = broker.PSEPointService(
                exp_par=PARAMETERS, storage_path=directory, restart=False,
            )
            service.initialize()
            self.assertEqual(service.feasible_point_count, 5)
            self.assertIsNone(service.gp_discrete_points)
            self.assertIsNotNone(service.my_ae)

    def test_explicit_discrete_candidates_survive_initialization_and_restrict_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            service = broker.PSEPointService(
                exp_par=PARAMETERS, storage_path=directory, restart=False,
                gp_discrete_points=[[.25], [.75]],
            )
            service.initialize()
            np.testing.assert_array_equal(service.gp_discrete_points, [[.25], [.75]])
            _, parameters, _ = service.request_point()
            self.assertIn(parameters['x'], (.25, .75))

    def test_http_start_does_not_register_an_infeasible_service(self):
        path = Path(__file__).resolve().parents[1] / 'pse/roadmap/gp_server.py'
        spec = importlib.util.spec_from_file_location('_test_constraint_server', path)
        server_module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'pse.roadmap.broker_worker': broker}):
            spec.loader.exec_module(server_module)
        with patch.object(broker.PSEBrokerWorker, 'start'):
            server = server_module.BrokerGpServer()
        with tempfile.TemporaryDirectory() as directory:
            response = server.app.test_client().post('/start_pse', json={
                'exp_par': PARAMETERS, 'storage_path': directory,
                'restart': False, 'constraints': INFEASIBLE,
            })
        # Preserve the existing HTTP error-message convention while ensuring
        # no invalid service is installed in either the server or broker worker.
        self.assertIn('No feasible candidate points', response.text)
        self.assertIsNone(server.gpo)
        self.assertIsNone(server._broker._service)
        self.assertTrue(server.task_dict['cancelled'])


class TestBrokerConstraintConfiguration(unittest.IsolatedAsyncioTestCase):
    async def test_infeasible_configuration_never_publishes_ready_or_a_point(self):
        worker = broker.PSEBrokerWorker()
        worker._emit = AsyncMock()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertLogs(broker.logger, level='WARNING'):
                await worker._handle_configure({
                    'parameter_space': PARAMETERS, 'campaign_id': 'infeasible',
                    'storage_path': directory, 'restart': False,
                    'constraints': INFEASIBLE,
                })
                await worker._handle_request_point({'campaign_id': 'infeasible'})
        self.assertIsNone(worker._service)
        worker._emit.assert_not_awaited()


if __name__ == '__main__':
    unittest.main()
