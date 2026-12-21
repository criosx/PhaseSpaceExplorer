"""Core logical cancellation and passive locking/persistence without worker shutdown."""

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


class TestCancelTrial(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam', quota=1, initialize=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        gp = cls(exp_par=PARAMETERS, storage_path=temporary.name, optimizer=optimizer,
                 restart=False, gpcam_init_dataset_size=quota, gpcam_iterations=2,
                 parallel_measurements=2)
        if initialize:
            gp.initialize()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        gp.gp_hardware_shutdown = Mock()
        gp.do_measurement = Mock()
        return gp

    @staticmethod
    def result(gp, trial_id):
        trial = gp._in_flight[trial_id]
        return dict(trial_id=trial_id, position=trial.position.copy(), value=1.,
                    variance=.1, itlabel=trial.itlabel, **{'parameter names': ['x']})

    def seed(self, gp):
        gp.gpcam_replace_dataset([
            dict(trial_id='real', parameters={'x': 0.}, value=3., variance=.1)])

    def test_core_removes_only_cancelled_phantom_and_refunds_budget(self):
        gp = self.make_gp()
        self.seed(gp)
        for trial, point in (('cancel', .5), ('same-position', .5), ('other', 1.)):
            gp.register_trial([point], trial_id=trial)
        record = gp._in_flight['cancel']
        gp.gpcam_phantom_tell([trial.position for trial in gp._in_flight.values()])
        gp._acquisition_ready = True
        gp.gp_iteration = 4
        model, registry = gp.my_ae, gp._in_flight
        hyperparameters = model.hyperparameters.copy()
        with patch.object(gp, 'trials_in_flight_save_to_file') as save, \
                patch.object(gp, 'gpcam_init_ae', wraps=gp.gpcam_init_ae) as refresh:
            self.assertIs(gp.cancel_trial('cancel'), record)
            self.assertIsNone(gp.cancel_trial('cancel'))
            self.assertIsNone(gp.cancel_trial('unknown'))
        refresh.assert_called_once_with(just_gpcamstream=True)
        save.assert_called_once_with()
        self.assertIs(gp._in_flight, registry)
        self.assertIs(gp.my_ae, model)
        self.assertEqual(set(registry), {'same-position', 'other'})
        self.assertEqual(gp.gp_iteration, 3)
        np.testing.assert_array_equal(model.x_data, [[0.], [.5], [1.]])
        np.testing.assert_array_equal(model.hyperparameters, hyperparameters)
        self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['real'])
        self.assertTrue(gp.gpcam_is_acquisition_ready())
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()
        gp.plot_results.assert_not_called()
        gp.gp_hardware_shutdown.assert_not_called()
        gp.do_measurement.assert_not_called()

    def test_below_quota_cancellation_never_predicts_phantoms(self):
        for completed, quota in ((False, 0), (False, 2), (True, 2)):
            with self.subTest(completed=completed, quota=quota):
                gp = self.make_gp(quota=quota)
                if completed:
                    self.seed(gp)
                gp.register_trial([.5], trial_id='cancel')
                gp.register_trial([1.], trial_id='pending')
                gp.gp_iteration = 100
                with patch('pse.gp.GPOptimizer.posterior_mean') as mean, \
                        patch('pse.gp.GPOptimizer.posterior_covariance') as covariance:
                    gp.cancel_trial('cancel')
                mean.assert_not_called()
                covariance.assert_not_called()
                self.assertEqual(gp.gp_iteration, int(completed) + 1)
                self.assertEqual(list(gp._in_flight), ['pending'])
                if completed:
                    np.testing.assert_array_equal(gp.my_ae.x_data, [[0.]])
                else:
                    self.assertIsNone(gp.my_ae.x_data)
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()

    def test_grid_cancellation_leaves_cells_and_cursor_unchanged_and_ignores_late_result(self):
        gp = self.make_gp(optimizer='grid')
        gp.register_trial([.5], trial_id='cancel')
        gp.register_trial([.5], trial_id='pending')
        late = self.result(gp, 'cancel')
        before = (gp.results.copy(), gp.variances.copy(), gp.n_iter.copy())
        gp._grid_cursor = 7
        gp.gp_iteration = 42
        with patch.object(gp, 'gpcam_init_ae') as refresh, \
                patch.object(gp, 'results_io') as save:
            gp.cancel_trial('cancel')
            with self.assertLogs('pse.gp', level='WARNING'):
                gp.gridsearch_process_measurement(late)
        refresh.assert_not_called()
        save.assert_not_called()
        self.assertEqual(gp._grid_cursor, 7)
        self.assertEqual(gp.gp_iteration, 42)
        for actual, expected in zip((gp.results, gp.variances, gp.n_iter), before):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(list(gp._in_flight), ['pending'])

    def test_cancel_before_initialization_does_not_create_model(self):
        gp = self.make_gp(initialize=False)
        gp.register_trial([0.], trial_id='cancel')
        gp.register_trial([1.], trial_id='pending')
        with patch('pse.gp.GPOptimizer') as constructor:
            gp.cancel_trial('cancel')
        constructor.assert_not_called()
        self.assertIsNone(gp.my_ae)
        self.assertFalse(gp._initialized)
        self.assertEqual(gp.gp_iteration, 1)

    def test_passive_core_cancellation_holds_lock_and_saves_once(self):
        gp = self.make_gp(broker.PSEPointService, quota=2)
        gp.register_trial([0.], trial_id='cancel')
        gp.register_trial([1.], trial_id='pending')
        original_cancel, original_save = Gp.cancel_trial, gp.trials_in_flight_save_to_file
        events = []

        def cancel(instance, trial):
            self.assertTrue(gp._lock.locked())
            self.assertIs(instance, gp)
            events.append('cancel')
            return original_cancel(instance, trial)

        def save():
            self.assertTrue(gp._lock.locked())
            events.append('save')
            original_save()

        with patch.object(Gp, 'cancel_trial', autospec=True, side_effect=cancel), \
                patch.object(gp, 'trials_in_flight_save_to_file', side_effect=save) as persist:
            with self.assertLogs(broker.logger, level='INFO'):
                self.assertIsNone(gp.cancel_trial('cancel'))
            self.assertIsNone(gp.cancel_trial('cancel'))
        self.assertEqual(events, ['cancel', 'save', 'cancel'])
        persist.assert_called_once_with()
        snapshot = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), ['pending'])
        gp.gp_hardware_shutdown.assert_not_called()
        gp.do_measurement.assert_not_called()

    def test_model_error_propagates_after_retirement_and_refunds_budget(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                self.seed(gp)
                gp.register_trial([.5], trial_id='cancel')
                gp.register_trial([1.], trial_id='pending')
                with patch.object(gp, 'gpcam_init_ae', side_effect=RuntimeError('refresh failed')), \
                        patch.object(gp, 'trials_in_flight_save_to_file') as save:
                    with self.assertRaisesRegex(RuntimeError, 'refresh failed'):
                        gp.cancel_trial('cancel')
                save.assert_not_called()
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertEqual(gp.gp_iteration, 2)
                self.assertIn('cancel', gp._finished_trial_ids)
                if cls is broker.PSEPointService:
                    self.assertFalse(gp._lock.locked())

    def test_cancelled_trial_is_replaced_within_total_budget_and_late_result_is_ignored(self):
        gp = self.make_gp(quota=2)
        gp.register_trial([0.], trial_id='cancel')
        gp.register_trial([.5], trial_id='pending')
        late = self.result(gp, 'cancel')
        gp.gp_iteration = 2
        gp.cancel_trial('cancel')
        gp.measurement_results_queue.put(late)

        def dispatch(point, label):
            gp.register_trial(point, trial_id='replacement', itlabel=label)
            gp.measurement_results_queue.put(self.result(gp, 'pending'))
            gp.measurement_results_queue.put(self.result(gp, 'replacement'))

        gp.work_on_iteration = Mock(side_effect=dispatch)
        with patch('numpy.random.randint', return_value=2), patch('builtins.print'), \
                self.assertLogs('pse.gp', level='WARNING'):
            self.assertTrue(gp.gpcam_optimization_loop())
        gp.work_on_iteration.assert_called_once()
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(set(gp.gpCAMstream['trial_id']), {'pending', 'replacement'})
        self.assertEqual(gp._in_flight, {})
        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertTrue(gp.gpcam_is_acquisition_ready())

    def test_cancellation_persists_remaining_and_empty_snapshots_for_both_callers(self):
        for cls, optimizer in ((cls, optimizer) for cls in (Gp, broker.PSEPointService)
                               for optimizer in ('gpcam', 'grid')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([.5], trial_id='cancel')
                gp.register_trial([1.], trial_id='pending', itlabel='keep-label')
                gp.trials_in_flight_save_to_file()
                gp.cancel_trial('cancel')
                filename = Path(gp.spath) / 'results/current_iterations.pkl'
                snapshot = pd.read_pickle(filename)
                self.assertEqual(snapshot['trial_id'].tolist(), ['pending'])
                self.assertEqual(snapshot['x'].tolist(), [1.])
                self.assertEqual(snapshot['storage label'].tolist(), ['keep-label'])
                gp.cancel_trial('pending')
                snapshot = pd.read_pickle(filename)
                self.assertTrue(snapshot.empty)
                self.assertEqual(snapshot.columns.tolist(), ['x', 'trial_id', 'storage label'])
                gp.gpcam_train.assert_not_called()
                gp.plot_results.assert_not_called()
                gp.gp_hardware_shutdown.assert_not_called()

    def test_cancellation_failures_keep_old_snapshot_and_do_not_log_success(self):
        for cls, stage in ((cls, stage) for cls in (Gp, broker.PSEPointService)
                           for stage in ('gpcam_init_ae', 'gpcam_phantom_tell', 'replace')):
            with self.subTest(cls=cls.__name__, stage=stage):
                gp = self.make_gp(cls)
                self.seed(gp)
                gp.register_trial([.5], trial_id='cancel')
                gp.register_trial([1.], trial_id='pending')
                gp.trials_in_flight_save_to_file()
                filename = Path(gp.spath) / 'results/current_iterations.pkl'
                before = filename.read_bytes()
                error = OSError('snapshot failed') if stage == 'replace' else RuntimeError('refresh failed')
                failure = (patch('pse.gp.os.replace', side_effect=error) if stage == 'replace'
                           else patch.object(gp, stage, side_effect=error))
                with failure, patch.object(gp, 'trials_in_flight_save_to_file',
                                           wraps=gp.trials_in_flight_save_to_file) as save, \
                        patch.object(broker.logger, 'info') as log:
                    with self.assertRaises(type(error)) as caught:
                        gp.cancel_trial('cancel')
                self.assertIs(caught.exception, error)
                self.assertEqual(save.call_count, int(stage == 'replace'))
                self.assertEqual(filename.read_bytes(), before)
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertIn('cancel', gp._finished_trial_ids)
                self.assertEqual(gp.gp_iteration, 2)
                log.assert_not_called()
                if cls is broker.PSEPointService:
                    self.assertFalse(gp._lock.locked())
