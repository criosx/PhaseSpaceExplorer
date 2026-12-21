"""Grid positions match within a fraction of each axis's local spacing."""

import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()


class TestGridMatching(unittest.TestCase):
    def grid(self, *axes):
        gp = Gp.__new__(Gp)
        gp.axes = axes
        return gp

    def test_default_tolerance_is_inclusive_and_applies_per_axis(self):
        gp = self.grid([0., 1., 2.], [0., 10., 20.])
        self.assertEqual(gp.gridsearch_nearest_indices([1.1, 9.]), (1, 1))
        self.assertEqual(gp.gridsearch_nearest_indices([.9, 11.]), (1, 1))
        for position in ([1.1001, 10.], [1., 8.999]):
            with self.subTest(position=position):
                self.assertIsNone(gp.gridsearch_nearest_indices(position))

    def test_tolerance_can_be_overridden_or_set_to_zero(self):
        gp = self.grid([0., 1., 2.])
        self.assertEqual(gp.gridsearch_nearest_indices([1.2], tolerance=.2), (1,))
        self.assertIsNone(gp.gridsearch_nearest_indices([1.2]))
        self.assertEqual(gp.gridsearch_nearest_indices([1.], tolerance=0), (1,))
        self.assertIsNone(gp.gridsearch_nearest_indices([1. + 1e-12], tolerance=0))

    def test_endpoint_matching_accepts_small_excursions_outside_grid(self):
        gp = self.grid([0., 1., 2.])
        self.assertEqual(gp.gridsearch_nearest_indices([-.1]), (0,))
        self.assertEqual(gp.gridsearch_nearest_indices([2.1]), (2,))
        for value in (-.1001, 2.1001):
            with self.subTest(value=value):
                self.assertIsNone(gp.gridsearch_nearest_indices([value]))

    def test_nonuniform_spacing_uses_interval_toward_measured_position(self):
        gp = self.grid([1., 10., 100.])
        self.assertEqual(gp.gridsearch_nearest_indices([9.1]), (1,))
        self.assertEqual(gp.gridsearch_nearest_indices([19.]), (1,))
        for value in (9.099, 19.001):
            with self.subTest(value=value):
                self.assertIsNone(gp.gridsearch_nearest_indices([value]))

    def test_descending_axes_return_indices_in_original_order(self):
        gp = self.grid([100., 10., 1.])
        self.assertEqual(gp.gridsearch_nearest_indices([19.]), (1,))
        self.assertEqual(gp.gridsearch_nearest_indices([.95]), (2,))

    def test_singleton_axis_requires_exact_match(self):
        gp = self.grid([3.])
        self.assertEqual(gp.gridsearch_nearest_indices([3.]), (0,))
        self.assertIsNone(gp.gridsearch_nearest_indices([3.00001]))

    def test_matching_uses_spacing_even_for_very_fine_grids(self):
        gp = self.grid([0., 1e-12, 2e-12])
        self.assertEqual(gp.gridsearch_nearest_indices([1.05e-12]), (1,))
        self.assertIsNone(gp.gridsearch_nearest_indices([1.2e-12]))

    def test_ties_choose_lower_coordinate_when_tolerance_allows_them(self):
        gp = self.grid([1., 0.])
        self.assertEqual(gp.gridsearch_nearest_indices([.5], tolerance=.5), (1,))

    def test_invalid_positions_tolerances_and_axes_are_rejected(self):
        gp = self.grid([0., 1.])
        for position in ([], [0., 1.], [[0.]], [np.nan], [np.inf]):
            with self.subTest(position=position), self.assertRaises(ValueError):
                gp.gridsearch_nearest_indices(position)
        for tolerance in (-.1, np.nan, np.inf):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                gp.gridsearch_nearest_indices([0.], tolerance=tolerance)
        for axis in ([], [0., 0.], [np.nan], [[0., 1.]]):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                self.grid(axis).gridsearch_nearest_indices([0.])

    def test_later_invalid_axis_still_raises_after_an_earlier_nonmatch(self):
        for first_axis in ([0.], [0., 1.]):
            for invalid_axis in ([], [0., 0.], [np.nan], [[0., 1.]]):
                with self.subTest(first_axis=first_axis, invalid_axis=invalid_axis):
                    gp = self.grid(first_axis, invalid_axis)
                    with self.assertRaises(ValueError):
                        gp.gridsearch_nearest_indices([.2, 0.])



class TestGridMatchingIntegration(unittest.TestCase):
    def make_gp(self, cls):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(
            exp_par=[
                dict(name='x', type='parameter', value=0., lower_opt=0.,
                     upper_opt=1., step_opt=1., optimize=True),
                dict(name='y', type='parameter', value=0., lower_opt=0.,
                     upper_opt=1., step_opt=.5, optimize=True),
            ],
            storage_path=directory.name, optimizer='grid', restart=False,
        )
        gp.results_io = Mock()
        gp.plot_results = Mock()
        gp.trials_in_flight_save_to_file = Mock()
        return gp

    def test_core_maps_measured_position_and_clears_requested_pending_position(self):
        gp = self.make_gp(Gp)
        gp._in_flight = {
            'completed': PendingTrial(np.array([1., .5]), 'completed'),
            'pending': PendingTrial(np.array([0., 1.]), 'pending'),
        }
        gp.measurement_results_queue.put({
            'position': [1.04, .48], 'value': 7., 'variance': .125, 'trial_id': 'completed'})

        with patch('builtins.print'):
            gp.gridsearch_collect_measurement()

        self.assertEqual(gp.results[1, 1], 7.)
        self.assertEqual(gp.variances[1, 1], .125)
        self.assertEqual(gp.n_iter[1, 1], 1)
        self.assertEqual([item.itlabel for item in gp._in_flight.values()], ['pending'])
        self.assertEqual(gp.task_dict['progress'], '16.67%')

    def test_roadmap_uses_same_matching_for_stored_trial_position(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        gp._in_flight['trial'] = PendingTrial(np.array([1.04, .48]))

        gp.submit_result('trial', 7., .125)

        self.assertEqual(gp.results[1, 1], 7.)
        self.assertEqual(gp.variances[1, 1], .125)
        self.assertEqual(gp.n_iter[1, 1], 1)
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp.task_dict['progress'], '16.67%')

    def test_roadmap_rejects_distant_trial_position_without_updating_grid(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        gp._in_flight['trial'] = PendingTrial(np.array([1., .56]))

        with self.assertLogs(broker_worker.logger, level='WARNING'):
            gp.submit_result('trial', 7., .125)

        self.assertTrue(np.isnan(gp.results).all())
        self.assertTrue((gp.n_iter == 0).all())

    def test_off_grid_pending_positions_reserve_no_cell_but_prevent_completion(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                gp._in_flight['off-grid'] = PendingTrial(np.array([.2, 0.]))
                suggestions = gp.ask_points(n=6)
                self.assertEqual(len(suggestions['indices']), 6)
                self.assertIn((0, 0), suggestions['indices'])
                self.assertFalse(suggestions['complete'])
                gp.results.fill(1.)
                gp.n_iter.fill(gp.miniter)
                suggestions = gp.ask_points()
                self.assertEqual(suggestions['indices'], [])
                self.assertTrue(suggestions['blocked'])
                self.assertFalse(suggestions['complete'])
                self.assertIn('off-grid', gp._in_flight)

    def test_grid_callers_propagate_validation_errors_without_output_side_effects(self):
        for cls, method, invalid in (
                (cls, method, invalid) for cls in (Gp, broker_worker.PSEPointService)
                for method in ('ask_points', 'submit_result', 'gridsearch_process_measurement')
                for invalid in ('position', 'empty_axis', 'duplicate_axis')):
            with self.subTest(cls=cls.__name__, method=method, invalid=invalid):
                gp = self.make_gp(cls)
                position = np.array([np.nan, 0.]) if invalid == 'position' else np.array([.2, 0.])
                trial = PendingTrial(position)
                gp._in_flight['trial'] = trial
                if invalid != 'position':
                    gp.axes[1] = [] if invalid == 'empty_axis' else [0., 0.]
                with patch.object(broker_worker.logger, 'warning') as warning, \
                        patch('builtins.print'), \
                        self.assertRaises(ValueError):
                    if method == 'ask_points':
                        gp.ask_points()
                    elif method == 'submit_result':
                        gp.submit_result('trial', 7., .125)
                    else:
                        gp.gridsearch_process_measurement(dict(
                            trial_id='trial', position=position, value=7., variance=.125))
                warning.assert_not_called()
                self.assertIs(gp._in_flight['trial'], trial)
                self.assertNotIn('trial', gp._finished_trial_ids)
                if cls is Gp:
                    self.assertNotIn('progress', gp.task_dict)
                else:
                    self.assertEqual(gp.task_dict['progress'], '0%')
                gp.results_io.assert_not_called()
                gp.trials_in_flight_save_to_file.assert_not_called()
                gp.plot_results.assert_not_called()
                self.assertTrue(np.isnan(gp.results).all())



if __name__ == '__main__':
    unittest.main()
