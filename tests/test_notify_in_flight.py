"""Shared pending replay, budget accounting, and passive adapter ownership."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp
from roadmap_test_support import load_broker_worker

broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestNotifyInFlight(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam', quota=1, initialize=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        gp = cls(exp_par=PARAMETERS, storage_path=temporary.name, optimizer=optimizer,
                 restart=False, gpcam_init_dataset_size=quota)
        if initialize:
            gp.initialize()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        gp.work_on_iteration = Mock()
        return gp

    @staticmethod
    def seed(gp):
        gp.gpcam_replace_dataset([
            dict(trial_id='real', parameters={'x': 0.}, value=3., variance=.1)])

    def test_core_replay_preserves_identity_label_and_one_phantom_per_trial(self):
        gp = self.make_gp()
        self.seed(gp)
        gp.register_trial([.5], itlabel='saved-label', trial_id='one')
        registry, record, model = gp._in_flight, gp._in_flight['one'], gp.my_ae
        gp._acquisition_ready = True
        hyperparameters = model.hyperparameters.copy()
        with patch.object(gp, 'trials_in_flight_save_to_file') as save:
            self.assertIsNone(gp.notify_in_flight('one', {'x': .5}))
            gp.notify_in_flight('one', {'x': .5})
            self.assertEqual(gp.gp_iteration, 2)
            gp.notify_in_flight('two', {'x': .5})
            gp.notify_in_flight('two', {'x': .5})
        save.assert_not_called()
        self.assertIs(gp._in_flight, registry)
        self.assertIs(gp._in_flight['one'], record)
        self.assertEqual(record.itlabel, 'saved-label')
        self.assertIs(gp.my_ae, model)
        self.assertEqual(gp.gp_iteration, 3)
        self.assertEqual(set(registry), {'one', 'two'})
        np.testing.assert_array_equal(model.x_data, [[0.], [.5], [.5]])
        np.testing.assert_array_equal(model.hyperparameters, hyperparameters)
        self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['real'])
        self.assertTrue(gp.gpcam_is_acquisition_ready())
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()
        gp.plot_results.assert_not_called()
        gp.work_on_iteration.assert_not_called()

    def test_core_replay_before_initialization_does_not_create_model_or_double_count(self):
        gp = self.make_gp(initialize=False)
        with patch('pse.gp.GPOptimizer') as constructor:
            gp.notify_in_flight('one', {'x': .5})
            gp.notify_in_flight('one', {'x': .5})
        constructor.assert_not_called()
        self.assertIsNone(gp.my_ae)
        self.assertEqual(gp.gp_iteration, 1)
        gp.initialize()
        self.assertEqual(gp.gp_iteration, 1)
        self.assertIsNone(gp.my_ae.x_data)
        gp.work_on_iteration.assert_not_called()

    def test_below_quota_replay_retains_registrations_without_predictions(self):
        for completed, quota in ((False, 0), (False, 2), (True, 2)):
            with self.subTest(completed=completed, quota=quota):
                gp = self.make_gp(quota=quota)
                if completed:
                    self.seed(gp)
                with patch('pse.gp.GPOptimizer.posterior_mean') as mean, \
                        patch('pse.gp.GPOptimizer.posterior_covariance') as covariance:
                    gp.notify_in_flight('one', {'x': .5})
                    gp.notify_in_flight('two', {'x': 1.})
                    gp.notify_in_flight('one', {'x': .5})
                mean.assert_not_called()
                covariance.assert_not_called()
                self.assertEqual(gp.gp_iteration, int(completed) + 2)
                self.assertEqual(len(gp.gpCAMstream), int(completed))
                self.assertEqual(set(gp._in_flight), {'one', 'two'})
                if completed:
                    np.testing.assert_array_equal(gp.my_ae.x_data, [[0.]])
                else:
                    self.assertIsNone(gp.my_ae.x_data)
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()

    def test_grid_replay_does_not_change_observations_cursor_or_gp_counter(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                gp.gridsearch_record_observation((0,), 3., .1)
                before = [array.copy() for array in (gp.results, gp.variances, gp.n_iter)]
                gp._grid_cursor, gp.gp_iteration = 8, 42
                with patch.object(gp, 'gpcam_init_ae') as refresh:
                    gp.notify_in_flight('one', {'x': .5})
                    record = gp._in_flight['one']
                    gp.notify_in_flight('one', {'x': .5})
                refresh.assert_not_called()
                self.assertIs(gp._in_flight['one'], record)
                self.assertEqual(gp._grid_cursor, 8)
                self.assertEqual(gp.gp_iteration, 42)
                for actual, expected in zip((gp.results, gp.variances, gp.n_iter), before):
                    np.testing.assert_array_equal(actual, expected)

    def test_invalid_replays_fail_before_model_refresh_or_registry_changes(self):
        gp = self.make_gp()
        self.seed(gp)
        gp.register_trial([.5], trial_id='one')
        gp.register_trial([1.], trial_id='finished')
        gp.complete_trial('finished')
        registry, record = gp._in_flight, gp._in_flight['one']
        for trial_id, params, error in (('missing', {}, KeyError), ('nan', {'x': np.nan}, ValueError),
                                        ('one', {'x': 1.}, ValueError), ('real', {'x': 0.}, ValueError),
                                        ('finished', {'x': 1.}, ValueError)):
            with self.subTest(trial_id=trial_id), patch.object(gp, 'gpcam_init_ae') as refresh:
                with self.assertRaises(error):
                    gp.notify_in_flight(trial_id, params)
                refresh.assert_not_called()
                self.assertIs(gp._in_flight, registry)
                self.assertEqual(list(registry), ['one'])
                self.assertIs(registry['one'], record)

    def test_passive_adapter_keeps_lock_log_and_save_order_including_replay(self):
        gp = self.make_gp(broker.PSEPointService, quota=2)
        core_notify, original_save = Gp.notify_in_flight, gp.trials_in_flight_save_to_file
        events = []

        def notify(instance, trial_id, params):
            self.assertIs(instance, gp)
            self.assertTrue(gp._lock.locked())
            events.append('core')
            return core_notify(instance, trial_id, params)

        def info(*args):
            self.assertTrue(gp._lock.locked())
            events.append('log')

        def save():
            self.assertTrue(gp._lock.locked())
            events.append('save')
            original_save()

        with patch.object(Gp, 'notify_in_flight', autospec=True, side_effect=notify), \
                patch.object(broker.logger, 'info', side_effect=info), \
                patch.object(gp, 'trials_in_flight_save_to_file', side_effect=save):
            gp.notify_in_flight('one', {'x': .5})
            gp.notify_in_flight('one', {'x': .5})
        self.assertEqual(events, ['core', 'log', 'save'] * 2)
        snapshot = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), ['one'])
        self.assertEqual(gp.gp_iteration, 1)
        gp.work_on_iteration.assert_not_called()

    def test_model_failure_keeps_registration_and_count_for_idempotent_retry(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                self.seed(gp)
                with patch.object(gp, 'gpcam_init_ae', side_effect=RuntimeError('refresh failed')), \
                        patch.object(gp, 'trials_in_flight_save_to_file') as save:
                    with self.assertRaisesRegex(RuntimeError, 'refresh failed'):
                        gp.notify_in_flight('one', {'x': .5})
                save.assert_not_called()
                record = gp._in_flight['one']
                self.assertEqual(gp.gp_iteration, 2)
                gp.notify_in_flight('one', {'x': .5})
                self.assertIs(gp._in_flight['one'], record)
                self.assertEqual(gp.gp_iteration, 2)
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5]])
                if cls is broker.PSEPointService:
                    self.assertFalse(gp._lock.locked())
