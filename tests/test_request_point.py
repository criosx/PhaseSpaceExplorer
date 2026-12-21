"""Core point requests reserve suggestions without owning external experiments."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp


PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestRequestPoint(unittest.TestCase):
    def make_gp(self, optimizer='grid'):
        """
        Create an initialized optimizer with isolated storage and mocked outputs.
        :param optimizer: (str, default 'grid') Optimizer mode to exercise.

        :return: (Gp) Initialized optimizer without real training/plotting in tests.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = Gp(exp_par=PARAMETERS, storage_path=directory.name, restart=False,
                optimizer=optimizer, gpcam_init_dataset_size=2)
        gp.initialize()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        return gp

    def test_grid_request_reserves_and_saves_without_dispatch_or_counter_changes(self):
        gp = self.make_gp()
        gp.gp_iteration = 17
        gp._grid_cursor = 1
        before = dict(gp.task_dict)
        with patch.object(gp, 'work_on_iteration') as dispatch:
            trial, position = gp.request_point()
        np.testing.assert_array_equal(position, [.5])
        self.assertEqual(gp._grid_cursor, 2)
        self.assertEqual(gp.gp_iteration, 17)
        self.assertEqual(gp.task_dict, before)
        dispatch.assert_not_called()
        snapshot = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), [trial])
        self.assertEqual(snapshot['x'].tolist(), [.5])
        position[0] = 99.
        np.testing.assert_array_equal(gp._in_flight[trial].position, [.5])

    def test_initial_gp_request_uses_guard_without_predictions_or_iteration_changes(self):
        gp = self.make_gp('gpcam')
        gp.gp_iteration = 7
        with patch.object(gp.my_ae, 'posterior_mean') as mean, \
                patch.object(gp.my_ae, 'posterior_covariance') as covariance, \
                patch.object(gp.my_ae, 'tell') as tell, \
                patch('numpy.random.randint', return_value=2):
            trial, position = gp.request_point()
        np.testing.assert_array_equal(position, [1.])
        mean.assert_not_called()
        covariance.assert_not_called()
        tell.assert_not_called()
        gp.gpcam_train.assert_not_called()
        self.assertEqual(gp.gp_iteration, 7)
        self.assertIn(trial, gp._in_flight)

    def test_acquisition_request_prepares_once_then_adds_new_phantom_and_saves(self):
        gp = self.make_gp('gpcam')
        gp.gpcam_replace_dataset([
            dict(trial_id='a', parameters={'x': 0.}, value=1., variance=.1),
            dict(trial_id='b', parameters={'x': .5}, value=2., variance=.1)])
        gp.my_ae.ask = Mock(return_value={'x': [[.75]]})
        with patch.object(gp.my_ae, 'tell', wraps=gp.my_ae.tell) as tell:
            trial, position = gp.request_point(bounds=[(.2, .9)])
        gp.my_ae.ask.assert_called_once()
        np.testing.assert_array_equal(gp.my_ae.ask.call_args.kwargs['input_set'], [[.2, .9]])
        gp.gpcam_train.assert_called_once_with(method='global')
        gp.gpcam_prediction.assert_called_once_with()
        gp.plot_results.assert_not_called()
        self.assertEqual(tell.call_count, 2)
        self.assertFalse(tell.call_args_list[0].kwargs['append'])
        self.assertTrue(tell.call_args.kwargs['append'])
        np.testing.assert_array_equal(tell.call_args.args[0], [[.75]])
        self.assertTrue(gp.gpcam_is_acquisition_ready())
        self.assertEqual(gp.gp_iteration, 2)
        np.testing.assert_array_equal(position, [.75])
        self.assertIn(trial, gp._in_flight)
        snapshot = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), [trial])

    def test_empty_selection_skips_registration_and_persistence(self):
        for optimizer in ('grid', 'gpcam'):
            with self.subTest(optimizer=optimizer):
                gp = self.make_gp(optimizer)
                gp._grid_cursor = 9
                with patch.object(gp, 'ask_points', return_value={'x': []}), \
                        patch.object(gp, 'gpcam_phantom_tell') as phantom, \
                        patch.object(gp, 'register_trial') as register, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as save:
                    self.assertIsNone(gp.request_point())
                phantom.assert_not_called()
                register.assert_not_called()
                save.assert_not_called()
                self.assertEqual(gp._grid_cursor, 9)

    def test_registration_failure_stops_before_cursor_and_save(self):
        gp = self.make_gp()
        gp._grid_cursor = 1
        error = ValueError('reservation failed')
        with patch.object(gp, 'register_trial', side_effect=error) as register, \
                patch.object(gp, 'trials_in_flight_save_to_file') as save:
            with self.assertRaisesRegex(ValueError, 'reservation failed') as caught:
                gp.request_point()
        self.assertIs(caught.exception, error)
        register.assert_called_once()
        save.assert_not_called()
        self.assertEqual(gp._grid_cursor, 1)
        self.assertFalse(gp._in_flight)

    def test_save_failure_retains_registration_and_grid_cursor(self):
        gp = self.make_gp()
        with patch.object(gp, 'trials_in_flight_save_to_file', side_effect=OSError('save failed')):
            with self.assertRaisesRegex(OSError, 'save failed'):
                gp.request_point()
        self.assertEqual(len(gp._in_flight), 1)
        self.assertEqual(gp._grid_cursor, 1)

    def test_uninitialized_gp_request_rejects_before_selection(self):
        gp = self.make_gp('gpcam')
        gp.my_ae = None
        with patch.object(gp, 'ask_points') as ask:
            with self.assertRaisesRegex(RuntimeError, 'initialize'):
                gp.request_point()
        ask.assert_not_called()
