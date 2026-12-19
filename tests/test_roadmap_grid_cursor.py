"""Point-service grid traversal has state independent of the core GP counter."""

import itertools
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [
    dict(name='x', type='parameter', value=0., lower_opt=0., upper_opt=1.,
         step_opt=1., optimize=True),
    dict(name='y', type='parameter', value=0., lower_opt=0., upper_opt=1.,
         step_opt=.5, optimize=True),
]


class TestRoadmapGridCursor(unittest.TestCase):
    def directory(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return directory.name

    def make_service(self, directory=None, optimizer='grid', restart=False):
        service = broker.PSEPointService(
            exp_par=PARAMETERS, storage_path=directory or self.directory(),
            optimizer=optimizer, restart=restart, gpcam_init_dataset_size=2,
        )
        service.initialize()
        service.plot_results = Mock()
        return service

    def test_grid_requests_stop_without_duplicate_fallback_when_all_cells_are_pending(self):
        service = self.make_service()
        service.gp_iteration = 99
        grid = list(itertools.product(*service.axes))
        for cursor, expected in enumerate(grid, start=1):
            trial_id, parameters, _ = service.request_point()
            self.assertEqual((parameters['x'], parameters['y']), expected)
            self.assertEqual(service._grid_cursor, cursor)
            self.assertIn(trial_id, service._in_flight)
            self.assertEqual(service.gp_iteration, 99)
        with patch.object(service, 'trials_in_flight_save_to_file') as save:
            self.assertIsNone(service.request_point())
        self.assertEqual(len(service._in_flight), len(grid))
        self.assertEqual(service._grid_cursor, len(grid))
        save.assert_not_called()

    def test_skipping_pending_points_advances_cursor_once_per_request(self):
        service = self.make_service()
        original = service.register_trial([0., .5])
        service._grid_cursor = 1

        second, parameters, _ = service.request_point()
        self.assertEqual(parameters, {'x': 0., 'y': 1.})
        self.assertEqual(service._grid_cursor, 2)
        third, parameters, _ = service.request_point()
        self.assertEqual(parameters, {'x': 1., 'y': 0.})
        self.assertEqual(service._grid_cursor, 3)

        service.cancel_trial(third)
        service.submit_result(original, 4., .1)
        self.assertEqual(service._grid_cursor, 3)
        _, parameters, _ = service.request_point()
        self.assertEqual(parameters, {'x': 1., 'y': 0.})
        self.assertIn(second, service._in_flight)

    def test_registration_failure_does_not_advance_cursor_or_save(self):
        service = self.make_service()
        service._grid_cursor = 3
        with patch.object(service, 'register_trial', side_effect=RuntimeError('registration failed')), \
                patch.object(service, 'trials_in_flight_save_to_file') as save:
            with self.assertRaisesRegex(RuntimeError, 'registration failed'):
                service.request_point()
        self.assertEqual(service._grid_cursor, 3)
        self.assertEqual(service._in_flight, {})
        save.assert_not_called()

    def test_gp_requests_do_not_depend_on_or_change_either_counter(self):
        for trained in (False, True):
            with self.subTest(trained=trained):
                service = self.make_service(optimizer='gpcam')
                if trained:
                    service.gpcam_replace_dataset([
                        {'trial_id': 'a', 'parameters': {'x': 0., 'y': 0.}, 'value': 3., 'variance': .1},
                        {'trial_id': 'b', 'parameters': {'x': 1., 'y': 1.}, 'value': 4., 'variance': .1},
                    ])
                service.gp_iteration = 1000
                service._grid_cursor = 27
                with patch.object(service.my_ae, 'ask', return_value={'x': [np.array([.5, .5])]}) as ask:
                    trial_id, parameters, context = service.request_point()
                self.assertEqual(ask.call_count, int(trained))
                self.assertIn(trial_id, service._in_flight)
                self.assertEqual(set(parameters), {'x', 'y'})
                self.assertEqual(context['training_set_size'], 2 if trained else 0)
                self.assertEqual(service.gp_iteration, 1000)
                self.assertEqual(service._grid_cursor, 27)

    def test_restart_resets_cursor_and_still_skips_restored_pending_positions(self):
        directory = self.directory()
        original = self.make_service(directory)
        pending, _, _ = original.request_point()
        self.assertEqual(original._grid_cursor, 1)

        restored = self.make_service(directory, restart=True)

        self.assertEqual(restored._grid_cursor, 0)
        self.assertIn(pending, restored._in_flight)
        _, parameters, _ = restored.request_point()
        self.assertEqual(parameters, {'x': 0., 'y': .5})
        self.assertEqual(restored._grid_cursor, 1)

    def test_restart_skips_cells_that_already_satisfy_miniter(self):
        directory = self.directory()
        original = self.make_service(directory)
        trial_id, parameters, _ = original.request_point()
        original.submit_result(trial_id, 4., .1)

        restored = self.make_service(directory, restart=True)
        _, repeated, _ = restored.request_point()

        self.assertNotEqual(repeated, parameters)
        self.assertEqual(repeated, {'x': 0., 'y': .5})
        self.assertEqual(restored._grid_cursor, 1)


if __name__ == '__main__':
    unittest.main()
