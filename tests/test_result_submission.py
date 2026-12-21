"""High-level core submission and passive adapters share ordered result side effects."""

from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp
from roadmap_test_support import load_broker_worker

broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestResultSubmission(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam', quota=1, total=4):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        gp = cls(exp_par=PARAMETERS, storage_path=temporary.name, restart=False,
                 optimizer=optimizer, gpcam_init_dataset_size=quota,
                 gpcam_iterations=total, train_global_every=2)
        gp.initialize()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        return gp

    def test_direct_gp_submission_owns_ordered_outputs_and_persistence(self):
        gp = self.make_gp()
        gp.register_trial([0.], trial_id='one', itlabel='saved-label')
        gp.register_trial([1.], trial_id='pending')
        events = Mock()
        events.attach_mock(gp.gpcam_train, 'train')
        events.attach_mock(gp.gpcam_prediction, 'predict')
        events.attach_mock(gp.plot_results, 'plot')
        with patch.object(gp, 'results_io', wraps=gp.results_io) as observations, \
                patch.object(gp, 'trials_in_flight_save_to_file', wraps=gp.trials_in_flight_save_to_file) as pending:
            events.attach_mock(observations, 'observations')
            events.attach_mock(pending, 'pending')
            self.assertEqual(gp.submit_result('one', 2.), (True, None))
        self.assertEqual([entry[0] for entry in events.mock_calls],
                         ['train', 'predict', 'plot', 'observations', 'pending'])
        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertEqual(gp.task_dict['progress'], '25.00%')
        self.assertEqual(gp.gp_iteration, 2)
        observations = pd.read_pickle(Path(gp.spath) / 'results/gpCAMstream.pkl')
        pending = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
        self.assertEqual(observations['trial_id'].tolist(), ['one'])
        self.assertEqual(observations.iloc[0]['itlabel'], 'saved-label')
        self.assertEqual(observations.iloc[0]['variance'], gp.signal_estimate * 1e-6)
        self.assertEqual(pending['trial_id'].tolist(), ['pending'])
        with patch.object(gp, 'results_io') as save, self.assertLogs('pse.gp', level='WARNING'):
            accepted, issue = gp.submit_result('one', object(), object())
            self.assertFalse(accepted)
            self.assertEqual(issue.code, 'unknown_trial')
            self.assertIsNone(issue.error)
        save.assert_not_called()  # Unknown IDs are ignored before conversion or writes.

    def test_passive_submission_accepts_omitted_variance_for_both_optimizers(self):
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.make_gp(broker.PSEPointService, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                self.assertIsNone(gp.submit_result('one', 2.))
                expected = gp.signal_estimate * 1e-6
                if optimizer == 'gpcam':
                    self.assertEqual(gp.gpCAMstream.iloc[0]['variance'], expected)
                    saved = pd.read_pickle(Path(gp.spath) / 'results/gpCAMstream.pkl')
                    self.assertEqual(saved.iloc[0]['variance'], expected)
                else:
                    self.assertEqual(gp.variances[0], expected)
                    saved = pd.read_pickle(Path(gp.spath) / 'results/pse_grid_variances.pkl')
                    self.assertEqual(saved[0], expected)
                self.assertFalse(gp._in_flight)
                self.assertTrue(pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl').empty)

    def test_core_processor_preserves_measured_coordinates_and_worker_metadata(self):
        gp = self.make_gp(quota=3)
        gp.register_trial([.5], trial_id='one', itlabel='requested-label')
        result = dict(trial_id='one', position=np.array([.52]), value=2., variance=.2,
                      itlabel='worker-label', **{'parameter names': ['x'], 'mutual information': .75})
        with patch.object(gp, 'submit_result', wraps=gp.submit_result) as submit, \
                patch.object(gp, 'gpcam_record_observation', wraps=gp.gpcam_record_observation) as record:
            self.assertIsNone(gp.gpcam_process_measurement(result))
        submit.assert_called_once()
        self.assertIs(submit.call_args.kwargs['result'], result)
        self.assertIs(record.call_args.args[0], result)
        saved = pd.read_pickle(Path(gp.spath) / 'results/gpCAMstream.pkl').iloc[0]
        np.testing.assert_array_equal(saved['position'], [.52])
        self.assertEqual(saved['itlabel'], 'worker-label')
        self.assertEqual(saved['mutual information'], .75)
        gp.gpcam_train.assert_not_called()

    def test_core_direct_submission_defers_queued_training_and_saves(self):
        gp = self.make_gp(total=5)
        gp.gpcam_replace_dataset([
            dict(trial_id='seed', parameters={'x': 0.}, value=1., variance=.1)])
        gp._acquisition_ready = True
        gp.register_trial([.5], trial_id='one')
        gp.register_trial([1.], trial_id='two')
        gp.gp_iteration = 3
        gp.measurement_results_queue = Mock()
        gp.measurement_results_queue.empty.side_effect = AssertionError('must use supplied callback')

        def queued():
            self.assertEqual(len(gp.gpCAMstream), 2)
            self.assertEqual(gp.task_dict['progress'], '40.00%')
            self.assertEqual(gp.gp_iteration, 3)
            self.assertEqual(list(gp._in_flight), ['two'])
            return True

        with patch.object(gp, 'results_io', wraps=gp.results_io) as observations, \
                patch.object(gp, 'trials_in_flight_save_to_file', wraps=gp.trials_in_flight_save_to_file) as pending:
            self.assertEqual(gp.submit_result('one', 2., .1, has_pending_results=queued), (True, None))
            observations.assert_not_called()
            pending.assert_not_called()
            gp.gpcam_train.assert_not_called()
            self.assertTrue(gp.skipped_global_training)
            self.assertEqual(gp.submit_result('two', 3., .1, has_pending_results=lambda: False), (True, None))
        observations.assert_called_once_with()
        pending.assert_called_once_with()
        gp.gpcam_train.assert_called_once_with(method='global')
        gp.measurement_results_queue.empty.assert_not_called()
        self.assertFalse(gp.skipped_global_training)
        self.assertEqual(gp.task_dict['progress'], '60.00%')

    def test_passive_adapter_holds_lock_through_core_submission_and_io(self):
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.make_gp(broker.PSEPointService, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                core_submit, original_save = Gp.submit_result, gp.results_io
                original_pending, original_plot = gp.trials_in_flight_save_to_file, gp.plot_results

                def core(instance, *args, **kwargs):
                    self.assertIs(instance, gp)
                    self.assertTrue(gp._lock.locked())
                    return core_submit(instance, *args, **kwargs)

                def save():
                    self.assertTrue(gp._lock.locked())
                    original_save()

                def pending_save():
                    self.assertTrue(gp._lock.locked())
                    original_pending()

                def plot():
                    self.assertTrue(gp._lock.locked())
                    original_plot()

                queue_check = Mock(return_value=False)
                with patch.object(Gp, 'submit_result', autospec=True, side_effect=core) as submit, \
                        patch.object(gp, 'results_io', side_effect=save) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file', side_effect=pending_save) as pending, \
                        patch.object(gp, 'plot_results', side_effect=plot) as plotting, \
                        self.assertLogs(broker.logger, level='INFO'):
                    self.assertIsNone(gp.submit_result('one', 1., .1, has_pending_results=queue_check))
                submit.assert_called_once()
                self.assertIs(submit.call_args.kwargs['has_pending_results'], queue_check)
                self.assertEqual(queue_check.call_count, int(optimizer == 'gpcam'))
                observations.assert_called_once_with()
                pending.assert_called_once_with()
                plotting.assert_called_once_with()
                self.assertFalse(gp._lock.locked())
                self.assertFalse(gp._in_flight)

    def test_invalid_grid_positions_keep_pending_and_allow_corrected_results(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                gp.register_trial([0.], trial_id='one')
                trial = gp._in_flight['one']
                result = dict(trial_id='one', position=np.array([.2]), value=1., variance=.1)
                with patch.object(gp, 'results_io', wraps=gp.results_io) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file', wraps=gp.trials_in_flight_save_to_file) as pending, \
                        patch.object(broker.logger, 'warning') as warning, \
                        patch.object(broker.logger, 'info') as info:
                    outcome = gp.submit_result('one', 1., .1, result=result)
                    if cls is Gp:
                        self.assertFalse(outcome[0])
                        self.assertEqual(outcome[1].code, 'invalid_grid_position')
                        self.assertIsNone(outcome[1].error)
                    else:
                        self.assertIsNone(outcome)
                        warning.assert_called_once()
                        self.assertIn('not found in grid', warning.call_args.args[0])
                    info.assert_not_called()
                    self.assertIs(gp._in_flight['one'], trial)
                    self.assertNotIn('one', gp._finished_trial_ids)
                    observations.assert_not_called()
                    pending.assert_not_called()
                    gp.plot_results.assert_not_called()
                    self.assertTrue(np.isnan(gp.results).all())
                    result['position'] = np.array([0.])
                    gp.submit_result('one', 1., .1, result=result)
                    observations.assert_called_once_with()
                    pending.assert_called_once_with()
                self.assertEqual(gp.results[0], 1.)
                self.assertFalse(gp._in_flight)

    def test_numerical_recording_errors_remain_outside_update_error_handler(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                gp.register_trial([0.], trial_id='one')
                with patch.object(gp, 'gpcam_record_observation', side_effect=ValueError('record failed')), \
                        patch.object(gp, 'results_io') as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending:
                    with self.assertRaisesRegex(ValueError, 'record failed'):
                        gp.submit_result('one', 1., .1)
                observations.assert_not_called()
                pending.assert_not_called()
                self.assertIn('one', gp._in_flight)
                self.assertNotIn('one', gp._finished_trial_ids)

    def test_plot_failure_retains_gp_and_grid_save_order_and_passive_error_policy(self):
        for cls, optimizer in ((cls, optimizer) for cls in (Gp, broker.PSEPointService)
                               for optimizer in ('gpcam', 'grid')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                gp.plot_results.side_effect = RuntimeError('plot failed')
                with patch.object(gp, 'results_io', wraps=gp.results_io) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file', wraps=gp.trials_in_flight_save_to_file) as pending, \
                        patch('builtins.print'):
                    if cls is broker.PSEPointService and optimizer == 'gpcam':
                        with self.assertLogs(broker.logger, level='ERROR') as logs:
                            gp.submit_result('one', 1., .1)
                        self.assertIsInstance(logs.records[0].exc_info[1], RuntimeError)
                        self.assertEqual(gp.task_dict['status'], 'running')
                    elif optimizer == 'gpcam':
                        accepted, issue = gp.submit_result('one', 1., .1)
                        self.assertTrue(accepted)
                        self.assertEqual(issue.code, 'model_update_failed')
                        self.assertIsInstance(issue.error, RuntimeError)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'plot failed'):
                            gp.submit_result('one', 1., .1)
                saves = 1
                self.assertEqual(observations.call_count, saves)
                self.assertEqual(pending.call_count, saves)
                gp.plot_results.assert_called_once_with()
                self.assertFalse(gp._in_flight)

    def test_save_failures_propagate_outside_model_error_boundary_in_original_order(self):
        for cls, optimizer, stage in (
                (cls, optimizer, stage) for cls in (Gp, broker.PSEPointService)
                for optimizer in ('gpcam', 'grid') for stage in ('observations', 'pending')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer, stage=stage):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                events = Mock()
                events.attach_mock(gp.plot_results, 'plot')
                with patch.object(gp, 'results_io', wraps=gp.results_io) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file', wraps=gp.trials_in_flight_save_to_file) as pending, \
                        patch('builtins.print'):
                    events.attach_mock(observations, 'observations')
                    events.attach_mock(pending, 'pending')
                    failing_save = observations if stage == 'observations' else pending
                    failing_save.side_effect = OSError('disk failed')
                    with self.assertRaisesRegex(OSError, 'disk failed'):
                        gp.submit_result('one', 1., .1)
                expected = ['plot'] if optimizer == 'gpcam' else []
                expected += ['observations'] if stage == 'observations' else ['observations', 'pending']
                self.assertEqual([entry[0] for entry in events.mock_calls], expected)
                self.assertFalse(gp._in_flight)
                if cls is broker.PSEPointService:
                    self.assertFalse(gp._lock.locked())

    def test_mismatched_worker_identity_is_rejected_before_retirement(self):
        gp = self.make_gp()
        gp.register_trial([0.], trial_id='one')
        record = gp._in_flight['one']
        with patch.object(gp, 'results_io') as save:
            with self.assertRaisesRegex(ValueError, 'does not match'):
                gp.submit_result('one', 1., .1, result=dict(trial_id='other'))
        self.assertIs(gp._in_flight['one'], record)
        save.assert_not_called()

    def test_both_grid_policies_extract_scalars_for_positional_and_worker_results(self):
        representations = (float, np.float64, lambda value: np.array([value]),
                           lambda value: np.array([[value]]))
        for cls, worker, value_repr, variance_repr in (
                (cls, worker, value_repr, variance_repr)
                for cls in (Gp, broker.PSEPointService) for worker in (False, True)
                for value_repr in representations for variance_repr in representations):
            with self.subTest(cls=cls.__name__, worker=worker,
                              value_repr=value_repr, variance_repr=variance_repr):
                gp = self.make_gp(cls, optimizer='grid')
                gp.register_trial([.5], trial_id='one')
                value, variance = value_repr(2.), variance_repr(.25)
                entry = dict(trial_id='one', position=np.array([.5]), value=value,
                             variance=variance, itlabel='worker') if worker else None
                with patch.object(gp, 'gridsearch_record_observation', wraps=gp.gridsearch_record_observation) as aggregate, \
                        patch('builtins.print'), warnings.catch_warnings():
                    warnings.simplefilter('error', DeprecationWarning)
                    if cls is broker.PSEPointService:
                        with self.assertLogs(broker.logger, level='INFO') as logs:
                            gp.submit_result('one', value, variance, result=entry)
                        self.assertIn('value=2', logs.output[-1])
                    else:
                        self.assertEqual(gp.submit_result('one', value, variance, result=entry), (True, None))
                args = aggregate.call_args.args
                self.assertIsInstance(args[1], float)
                self.assertIsInstance(args[2], float)
                self.assertEqual(gp.results[1], 2.)
                self.assertEqual(gp.variances[1], .25)
                self.assertEqual(gp.n_iter[1], 1)
                self.assertEqual(gp._in_flight, {})
                saved = pd.read_pickle(Path(gp.spath) / 'results/pse_grid_results.pkl')
                self.assertEqual(saved[1], 2.)

    def test_grid_non_scalar_results_fail_without_saves_or_retirement(self):
        for cls, worker, field, invalid in (
                (cls, worker, field, invalid) for cls in (Gp, broker.PSEPointService)
                for worker in (False, True) for field in ('value', 'variance')
                for invalid in (np.array([]), np.array([1., 2.]))):
            with self.subTest(cls=cls.__name__, worker=worker, field=field, invalid=invalid):
                gp = self.make_gp(cls, optimizer='grid')
                gp.register_trial([.5], trial_id='one')
                values = dict(value=2., variance=.25)
                values[field] = invalid
                entry = dict(trial_id='one', position=np.array([.5]), **values) if worker else None
                with patch.object(gp, 'results_io') as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending:
                    with self.assertRaises(ValueError):
                        gp.submit_result('one', values['value'], values['variance'], result=entry)
                observations.assert_not_called()
                pending.assert_not_called()
                gp.plot_results.assert_not_called()
                self.assertIn('one', gp._in_flight)
                self.assertNotIn('one', gp._finished_trial_ids)
                self.assertTrue(np.isnan(gp.results).all())

    def test_positional_gp_submission_accepts_scalar_and_one_element_array_pairs(self):
        for cls, represent in ((cls, represent) for cls in (Gp, broker.PSEPointService)
                               for represent in (float, np.float64, lambda value: np.array([value]))):
            with self.subTest(cls=cls.__name__, represent=represent):
                gp = self.make_gp(cls, quota=3)
                gp.register_trial([0.], trial_id='one')
                gp.submit_result('one', represent(2.), represent(.25))
                self.assertEqual(gp.gpCAMstream.iloc[0]['value'], 2.)
                self.assertEqual(gp.gpCAMstream.iloc[0]['variance'], .25)
                self.assertFalse(gp._in_flight)
                gp.gpcam_train.assert_not_called()

    def test_conversion_failure_allows_corrected_submission_with_same_trial_id(self):
        for cls, optimizer, field in ((cls, optimizer, field)
                                     for cls in (Gp, broker.PSEPointService)
                                     for optimizer in ('gpcam', 'grid')
                                     for field in ('value', 'variance')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer, field=field):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                trial = gp._in_flight['one']
                values = dict(value=2., variance=.25)
                values[field] = np.array([1., 2.])
                with patch.object(gp, 'results_io', wraps=gp.results_io) as save:
                    with self.assertRaises(ValueError):
                        gp.submit_result('one', **values)
                    self.assertIs(gp._in_flight['one'], trial)
                    self.assertNotIn('one', gp._finished_trial_ids)
                    save.assert_not_called()
                    gp.submit_result('one', 2., .25)
                    save.assert_called_once_with()
                self.assertFalse(gp._in_flight)
                self.assertIn('one', gp._finished_trial_ids)
                if optimizer == 'gpcam':
                    self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['one'])
                else:
                    self.assertEqual(gp.n_iter[0], 1)

    def test_grid_aggregation_failure_leaves_trial_pending_for_both_callers(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                gp.register_trial([0.], trial_id='one')
                with patch.object(gp, 'gridsearch_record_observation', side_effect=ValueError('record failed')), \
                        patch.object(gp, 'results_io') as save:
                    with self.assertRaisesRegex(ValueError, 'record failed'):
                        gp.submit_result('one', 2., .25)
                self.assertIn('one', gp._in_flight)
                self.assertNotIn('one', gp._finished_trial_ids)
                save.assert_not_called()
                gp.plot_results.assert_not_called()

    def test_both_gp_paths_share_accounting_and_progress_before_model_updates(self):
        for cls, pending_count, quota in ((cls, pending_count, quota)
                                          for cls in (Gp, broker.PSEPointService)
                                          for pending_count in (0, 2) for quota in (1, 3)):
            with self.subTest(cls=cls.__name__, pending_count=pending_count, quota=quota):
                gp = self.make_gp(cls, quota=quota)
                gp.register_trial([0.], trial_id='one')
                for index in range(pending_count):
                    gp.register_trial([.5], trial_id='pending-' + str(index))
                gp.gp_iteration = 99
                events = []
                record_progress = gp.record_progress
                update_model = gp.gpcam_update_acquisition_model

                def progress():
                    self.assertEqual(gp.gp_iteration, 1 + pending_count)
                    self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['one'])
                    self.assertNotIn('one', gp._in_flight)
                    events.append('progress')
                    record_progress()

                def update(*args, **kwargs):
                    self.assertEqual(gp.gp_iteration, 1 + pending_count)
                    self.assertEqual(gp.task_dict['progress'], '25.00%')
                    events.append('update')
                    return update_model(*args, **kwargs)

                with patch.object(gp, 'record_progress', side_effect=progress), \
                        patch.object(gp, 'gpcam_update_acquisition_model', side_effect=update):
                    gp.submit_result('one', 2., .25)
                self.assertEqual(events, ['progress', 'update'])
                self.assertEqual(gp.gp_iteration, 1 + pending_count)
                self.assertEqual(gp.task_dict['progress'], '25.00%')
                self.assertEqual(gp.gpcam_train.call_count, int(quota == 1))

    def test_shared_progress_failure_stops_updates_saves_and_plots_in_both_paths(self):
        for cls, optimizer in ((cls, optimizer) for cls in (Gp, broker.PSEPointService)
                               for optimizer in ('gpcam', 'grid')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([.5], trial_id='pending')
                original_status = gp.task_dict.get('status')
                error = RuntimeError('progress failed')
                with patch.object(gp, 'record_progress', side_effect=error), \
                        patch.object(gp, 'gpcam_update_acquisition_model') as update, \
                        patch.object(gp, 'results_io') as save, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending:
                    with self.assertRaisesRegex(RuntimeError, 'progress failed') as caught:
                        gp.submit_result('one', 2., .25)
                self.assertIs(caught.exception, error)
                self.assertIsNone(error.__cause__)
                if optimizer == 'gpcam':
                    self.assertEqual(gp.gp_iteration, 2)
                    self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['one'])
                else:
                    self.assertEqual(gp.results[0], 2.)
                    self.assertEqual(gp.n_iter[0], 1)
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertEqual(gp.task_dict.get('status'), original_status)
                update.assert_not_called()
                save.assert_not_called()
                pending.assert_not_called()
                gp.plot_results.assert_not_called()

    def test_queue_callback_defers_with_different_statuses_and_preserves_global_cadence(self):
        for status, ready in ((status, ready) for status in ('paused', 'running')
                              for ready in (False, True)):
            with self.subTest(status=status, ready=ready):
                gp = self.make_gp(quota=1 if ready else 2, total=5)
                gp.task_dict['status'] = status
                gp.gpcam_replace_dataset([
                    dict(trial_id='seed', parameters={'x': 0.}, value=1., variance=.1)])
                gp._acquisition_ready = ready
                gp.register_trial([.5], trial_id='one')
                gp.register_trial([1.], trial_id='two')

                def queued():
                    self.assertEqual(gp.gp_iteration, 3)
                    self.assertEqual(gp.task_dict['progress'], '40.00%')
                    self.assertEqual(list(gp._in_flight), ['two'])
                    return True

                with patch.object(gp, 'results_io') as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending:
                    self.assertEqual(gp.submit_result('one', 2., .1, has_pending_results=queued), (True, None))
                    gp.gpcam_train.assert_not_called()
                    gp.plot_results.assert_not_called()
                    self.assertEqual(observations.call_count, int(not ready))
                    self.assertEqual(pending.call_count, int(not ready))
                    self.assertEqual(gp.task_dict['status'], status)
                    self.assertEqual(gp.skipped_global_training, ready)
                    observations.reset_mock()
                    pending.reset_mock()
                    self.assertEqual(gp.submit_result('two', 3., .1, has_pending_results=lambda: False), (True, None))
                    observations.assert_called_once_with()
                    pending.assert_called_once_with()
                gp.gpcam_train.assert_called_once_with(method='global')
                self.assertFalse(gp.skipped_global_training)
                self.assertEqual(gp.task_dict['status'], status)

    def test_passive_queue_deferral_is_opt_in_and_retains_passive_training_cadence(self):
        gp = self.make_gp(broker.PSEPointService, total=5)
        gp.gpcam_replace_dataset([
            dict(trial_id='seed', parameters={'x': 0.}, value=1., variance=.1)])
        gp._acquisition_ready = True
        gp.register_trial([.5], trial_id='one')
        gp.register_trial([1.], trial_id='two')
        previous_status = gp.task_dict['status']
        with patch.object(gp, 'results_io') as save:
            self.assertIsNone(gp.submit_result('one', 2., .1, has_pending_results=lambda: True))
            gp.gpcam_train.assert_not_called()
            save.assert_not_called()
            self.assertEqual(gp.task_dict['status'], previous_status)
            # No callback means no deferral, even if a results queue exists.
            gp.measurement_results_queue = Mock()
            gp.measurement_results_queue.empty.side_effect = AssertionError('use callback only')
            self.assertIsNone(gp.submit_result('two', 3., .1))
            save.assert_called_once_with()
        gp.gpcam_train.assert_called_once_with(method='local')
        self.assertEqual(gp.task_dict['status'], 'running')

    def test_initial_preparation_ignores_lifecycle_and_budget_but_honors_quota_and_queue(self):
        for cls, condition, eligible, queued in (
                (cls, condition, eligible, queued) for cls in (Gp, broker.PSEPointService)
                for condition in ('paused', 'cancelled', 'aborted', 'budget')
                for eligible in (False, True) for queued in (False, True)):
            with self.subTest(cls=cls.__name__, condition=condition, eligible=eligible, queued=queued):
                gp = self.make_gp(cls, quota=1 if eligible else 2,
                                  total=1 if condition == 'budget' else 4)
                gp.task_dict['status'] = 'before'
                if condition == 'aborted':
                    gp.measurement_aborted = True
                elif condition != 'budget':
                    gp.task_dict[condition] = True
                original_flags = (gp.task_dict['paused'], gp.task_dict['cancelled'], gp.measurement_aborted)
                gp.register_trial([0.], trial_id='one')
                queue_check = Mock(return_value=queued)
                deferred = eligible and queued
                with patch.object(gp, 'gpcam_update_acquisition_model',
                                  wraps=gp.gpcam_update_acquisition_model) as update, \
                        patch.object(gp, 'results_io', wraps=gp.results_io) as save, \
                        patch.object(gp, 'trials_in_flight_save_to_file',
                                     wraps=gp.trials_in_flight_save_to_file) as pending:
                    gp.submit_result('one', 2., .25, has_pending_results=queue_check)
                self.assertEqual(queue_check.call_count, int(eligible))
                self.assertEqual(update.call_count, int(not deferred))
                trained = eligible and not queued
                self.assertEqual(gp.gpcam_train.call_count, int(trained))
                self.assertEqual(gp.gpcam_prediction.call_count, int(trained))
                self.assertEqual(gp.plot_results.call_count, int(trained))
                if trained:
                    gp.gpcam_train.assert_called_once_with(
                        method='global' if cls is Gp else 'local')
                self.assertEqual(gp.gpcam_is_acquisition_ready(), trained)
                self.assertEqual(gp.task_dict['status'],
                                 'before')
                self.assertEqual((gp.task_dict['paused'], gp.task_dict['cancelled'], gp.measurement_aborted),
                                 original_flags)
                self.assertEqual(gp.gp_iteration, 1)
                self.assertEqual(gp.task_dict['progress'], '100.00%' if condition == 'budget' else '25.00%')
                save.assert_called_once_with()
                pending.assert_called_once_with()

    def test_submission_preserves_lifecycle_status_during_updates_and_failures(self):
        for cls, status, outcome in (
                (cls, status, outcome) for cls in (Gp, broker.PSEPointService)
                for status in (None, 'ready', 'paused', 'stopping', 'idle', 'failure - example')
                for outcome in ('trained', 'ineligible', 'queued', 'model_failed', 'save_failed')):
            with self.subTest(cls=cls.__name__, status=status, outcome=outcome):
                gp = self.make_gp(cls, quota=2 if outcome == 'ineligible' else 1)
                if status is None:
                    gp.task_dict.pop('status', None)
                else:
                    gp.task_dict['status'] = status
                gp.register_trial([0.], trial_id='one')
                update_model = gp.gpcam_update_acquisition_model

                def assert_status():
                    self.assertEqual('status' in gp.task_dict, status is not None)
                    self.assertEqual(gp.task_dict.get('status'), status)

                def update(*args, **kwargs):
                    assert_status()
                    return update_model(*args, **kwargs)

                def train(method):
                    assert_status()
                    if outcome == 'model_failed':
                        raise RuntimeError('model failed')

                gp.gpcam_train.side_effect = train
                if outcome == 'save_failed':
                    gp.results_io = Mock(side_effect=OSError('save failed'))
                with patch.object(gp, 'gpcam_update_acquisition_model', side_effect=update), \
                        patch.object(broker.logger, 'error') as log:
                    if outcome == 'save_failed':
                        with self.assertRaisesRegex(OSError, 'save failed'):
                            gp.submit_result('one', 2., .25)
                    else:
                        gp.submit_result('one', 2., .25,
                                         has_pending_results=lambda: outcome == 'queued')
                    self.assertEqual(log.call_count,
                                     int(outcome == 'model_failed' and cls is broker.PSEPointService))
                assert_status()

    def test_submission_does_not_overwrite_lifecycle_change_during_training(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                gp.task_dict['status'] = 'running'
                gp.register_trial([0.], trial_id='one')
                gp.gpcam_train.side_effect = lambda method: gp.task_dict.update(status='stopping')
                gp.submit_result('one', 2., .25)
                self.assertEqual(gp.task_dict['status'], 'stopping')

    def test_shared_progress_and_saves_keep_gp_and_grid_output_order(self):
        for cls, scenario in ((cls, scenario) for cls in (Gp, broker.PSEPointService)
                              for scenario in ('gpcam', 'grid', 'rejected_grid')):
            with self.subTest(cls=cls.__name__, scenario=scenario):
                optimizer = 'gpcam' if scenario == 'gpcam' else 'grid'
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([1.], trial_id='pending')
                value = 2.
                if scenario == 'rejected_grid':
                    gp.results[0], gp.variances[0], gp.n_iter[0] = 1., .1, 2
                    value = 100.
                events = Mock()
                events.attach_mock(gp.gpcam_train, 'train')
                events.attach_mock(gp.gpcam_prediction, 'predict')
                events.attach_mock(gp.plot_results, 'plot')
                record_progress = gp.record_progress

                def progress():
                    self.assertNotIn('one', gp._in_flight)
                    self.assertIn('one', gp._finished_trial_ids)
                    if optimizer == 'gpcam':
                        self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['one'])
                        self.assertEqual(gp.gp_iteration, 2)
                    else:
                        self.assertEqual(gp.results[0], 1. if scenario == 'rejected_grid' else value)
                    record_progress()

                with patch.object(gp, 'record_progress', side_effect=progress) as progress_call, \
                        patch.object(gp, 'results_io', wraps=gp.results_io) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file',
                                     wraps=gp.trials_in_flight_save_to_file) as pending, \
                        patch('pse.gp.logger.warning'):
                    events.attach_mock(progress_call, 'progress')
                    events.attach_mock(observations, 'observations')
                    events.attach_mock(pending, 'pending')
                    outcome = gp.submit_result('one', value, .1)
                expected = (['progress', 'train', 'predict', 'plot', 'observations', 'pending']
                            if optimizer == 'gpcam' else ['progress', 'observations', 'pending', 'plot'])
                self.assertEqual([entry[0] for entry in events.mock_calls], expected)
                if cls is Gp:
                    accepted, issue = outcome
                    self.assertTrue(accepted)
                    self.assertEqual(issue.code if issue else None,
                                     'grid_reading_rejected' if scenario == 'rejected_grid' else None)
                else:
                    self.assertIsNone(outcome)
