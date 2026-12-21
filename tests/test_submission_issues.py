"""Submission outcomes preserve exception context and decouple stdout from policy."""

from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp, SubmissionIssue
from roadmap_test_support import load_broker_worker

broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestSubmissionIssues(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam'):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        gp = cls(exp_par=PARAMETERS, storage_path=temporary.name, optimizer=optimizer,
                 restart=False, gpcam_init_dataset_size=1, gpcam_iterations=4)
        gp.initialize()
        gp.task_dict['status'] = 'running'
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        return gp

    def test_caught_model_failures_return_issue_with_original_exception_after_saving(self):
        self.assertFalse(hasattr(Gp, '_handle_result_model_error'))
        self.assertFalse(hasattr(broker.PSEPointService, '_handle_result_model_error'))
        for stage in ('gpcam_train', 'gpcam_prediction', 'plot_results'):
            with self.subTest(stage=stage):
                gp = self.make_gp()
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([1.], trial_id='pending')
                original_error = RuntimeError(stage + ' failed')
                getattr(gp, stage).side_effect = original_error
                accepted, issue = gp.submit_result('one', 1., .1)
                self.assertTrue(accepted)
                self.assertIsInstance(issue, SubmissionIssue)
                self.assertEqual(issue.code, 'model_update_failed')
                self.assertIs(issue.error, original_error)
                self.assertIsNotNone(issue.error.__traceback__)
                self.assertFalse(gp.gpcam_is_acquisition_ready())
                self.assertEqual(gp.task_dict['status'], 'running')
                self.assertEqual(gp.task_dict['progress'], '25.00%')
                observations = pd.read_pickle(Path(gp.spath) / 'results/gpCAMstream.pkl')
                pending = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
                self.assertEqual(observations['trial_id'].tolist(), ['one'])
                self.assertEqual(pending['trial_id'].tolist(), ['pending'])

    def test_grid_issue_distinguishes_invalid_position_and_rejected_reading(self):
        self.assertFalse(hasattr(Gp, '_handle_result_grid_error'))
        self.assertFalse(hasattr(broker.PSEPointService, '_handle_result_grid_error'))
        gp = self.make_gp(optimizer='grid')
        gp.register_trial([.2], trial_id='off-grid')
        accepted, issue = gp.submit_result('off-grid', 1., .1)
        self.assertFalse(accepted)
        self.assertEqual(issue.code, 'invalid_grid_position')
        self.assertIsNone(issue.error)
        self.assertTrue(np.isnan(gp.results).all())
        self.assertIn('off-grid', gp._in_flight)
        self.assertNotIn('off-grid', gp._finished_trial_ids)

        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                gp.results[0], gp.variances[0], gp.n_iter[0] = 1., .1, 2
                gp.register_trial([0.], trial_id='incompatible')
                with self.assertLogs('pse.gp', level='WARNING'):
                    outcome = gp.submit_result('incompatible', 100., .1)
                if cls is Gp:
                    accepted, issue = outcome
                    self.assertTrue(accepted)
                    self.assertEqual(issue.code, 'grid_reading_rejected')
                    self.assertIsNone(issue.error)
                else:
                    self.assertIsNone(outcome)
                self.assertEqual(gp.results[0], 1.)
                self.assertEqual(gp.n_iter[0], 2)
                self.assertFalse(gp._in_flight)

    def test_later_save_failure_chains_the_original_model_update_issue(self):
        for failing_stage in ('results_io', 'trials_in_flight_save_to_file'):
            with self.subTest(failing_stage=failing_stage):
                gp = self.make_gp()
                gp.register_trial([0.], trial_id='one')
                original_error = RuntimeError('model failed')
                later_error = OSError('later failure')
                with patch.object(gp, failing_stage, side_effect=later_error), \
                        patch.object(gp, 'gpcam_train', side_effect=original_error):
                    with self.assertRaisesRegex(OSError, 'later failure') as caught:
                        gp.submit_result('one', 1., .1)
                self.assertIs(caught.exception, later_error)
                self.assertIs(caught.exception.__cause__, original_error)
                self.assertIsNotNone(original_error.__traceback__)
                self.assertFalse(gp._in_flight)

    def test_passive_logs_returned_model_issue_with_traceback_after_saves(self):
        gp = self.make_gp(broker.PSEPointService)
        gp.register_trial([0.], trial_id='one')
        original_error = RuntimeError('training failed')
        gp.gpcam_train.side_effect = original_error
        events = []
        save_observations, save_pending = gp.results_io, gp.trials_in_flight_save_to_file
        log_error = broker.logger.error

        def observations():
            self.assertTrue(gp._lock.locked())
            events.append('observations')
            save_observations()

        def pending():
            self.assertTrue(gp._lock.locked())
            events.append('pending')
            save_pending()

        def error(*args, **kwargs):
            self.assertTrue(gp._lock.locked())
            events.append('error')
            self.assertIs(kwargs['exc_info'][1], original_error)
            self.assertIsNotNone(kwargs['exc_info'][2])
            log_error(*args, **kwargs)

        with patch.object(gp, 'results_io', side_effect=observations), \
                patch.object(gp, 'trials_in_flight_save_to_file', side_effect=pending), \
                patch.object(broker.logger, 'error', side_effect=error), \
                patch.object(broker.logger, 'info', side_effect=lambda *args: events.append('success')), \
                self.assertLogs(broker.logger, level='ERROR'):
            self.assertIsNone(gp.submit_result('one', 1., .1))
        self.assertEqual(events, ['observations', 'pending', 'error', 'success'])

    def test_direct_submissions_are_quiet_and_keep_logging_independent(self):
        for cls, optimizer in ((cls, optimizer) for cls in (Gp, broker.PSEPointService)
                               for optimizer in ('grid', 'gpcam')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='one')
                with patch('sys.stdout', new_callable=StringIO) as output, \
                        patch.object(broker.logger, 'info') as info:
                    outcome = gp.submit_result('one', 1., .1)
                self.assertEqual(output.getvalue(), '')
                if cls is broker.PSEPointService:
                    self.assertIsNone(outcome)
                    info.assert_called_once()
                else:
                    self.assertEqual(outcome, (True, None))

    def test_grid_worker_processor_prints_before_submission_without_a_verbose_flag(self):
        gp = self.make_gp(optimizer='grid')
        gp.register_trial([0.], trial_id='one')
        record = dict(trial_id='one', position=np.array([0.]), value=np.array([1.]), variance=np.array([.1]))
        core_submit = gp.submit_result
        with patch('sys.stdout', new_callable=StringIO) as output:
            def submit(*args, **kwargs):
                self.assertEqual(output.getvalue(), 'Collected measurement results x, y, v: [[0.]], 1.0, 0.1\n\n\n')
                return core_submit(*args, **kwargs)

            with patch.object(gp, 'submit_result', side_effect=submit) as submission:
                self.assertIsNone(gp.gridsearch_process_measurement(record))
        self.assertEqual(submission.call_args.kwargs, {'result': record})

    def test_grid_lookup_issue_keeps_trial_and_has_no_output_side_effects(self):
        gp = self.make_gp(optimizer='grid')
        gp.register_trial([.2], trial_id='one')
        previous_progress = gp.task_dict.get('progress')
        with patch.object(gp, 'record_progress') as progress, \
                patch.object(gp, 'results_io') as save, \
                patch.object(gp, 'trials_in_flight_save_to_file') as pending:
            accepted, issue = gp.submit_result('one', 1., .1)
        self.assertFalse(accepted)
        self.assertEqual(issue.code, 'invalid_grid_position')
        self.assertIsNone(issue.error)
        self.assertIn('one', gp._in_flight)
        self.assertNotIn('one', gp._finished_trial_ids)
        self.assertEqual(gp.task_dict.get('progress'), previous_progress)
        progress.assert_not_called()
        save.assert_not_called()
        pending.assert_not_called()
        gp.plot_results.assert_not_called()

    def test_returned_model_issues_preserve_lifecycle_status(self):
        for status in ('paused', 'stopping'):
            with self.subTest(status=status):
                gp = self.make_gp()
                gp.task_dict['status'] = status
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([1.], trial_id='pending')
                original_error = RuntimeError('training failed')
                gp.gpcam_train.side_effect = original_error
                with patch.object(gp, 'results_io', wraps=gp.results_io) as save:
                    accepted, issue = gp.submit_result('one', 1., .1)
                self.assertTrue(accepted)
                self.assertIs(issue.error, original_error)
                save.assert_called_once_with()
                self.assertEqual(gp.gp_iteration, 2)
                self.assertEqual(gp.task_dict['progress'], '25.00%')
                self.assertEqual(gp.task_dict['status'], status)

    def test_updates_preserve_status_and_bookkeeping_while_paused(self):
        for eligible in (False, True):
            with self.subTest(eligible=eligible):
                gp = self.make_gp()
                gp.task_dict['status'] = 'before'
                gp.task_dict['progress'] = 'not recorded'
                gp.task_dict['paused'] = True
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([1.], trial_id='pending')
                gp.gpcam_init_dataset_size = 1 if eligible else 2
                queued = Mock(return_value=False)

                def train(method):
                    self.assertEqual(gp.task_dict['status'], 'before')
                    self.assertEqual(gp.task_dict['progress'], '25.00%')

                gp.gpcam_train.side_effect = train
                self.assertEqual(gp.submit_result('one', 1., .1, has_pending_results=queued), (True, None))
                self.assertEqual(gp.gp_iteration, 2)
                self.assertEqual(gp.task_dict['progress'], '25.00%')
                self.assertEqual(gp.task_dict['status'], 'before')
                self.assertEqual(gp.gpcam_train.call_count, int(eligible))
                self.assertEqual(queued.call_count, int(eligible))

    def test_unknown_and_finished_trials_warn_once_in_core_for_both_paths(self):
        for cls, optimizer, trial_id in ((cls, optimizer, trial_id)
                                         for cls in (Gp, broker.PSEPointService)
                                         for optimizer in ('gpcam', 'grid')
                                         for trial_id in ('unknown', 'finished')):
            with self.subTest(cls=cls.__name__, optimizer=optimizer, trial_id=trial_id):
                gp = self.make_gp(cls, optimizer=optimizer)
                gp.register_trial([0.], trial_id='finished')
                gp.complete_trial('finished')
                gp.register_trial([1.], trial_id='pending')
                pending_before = dict(gp._in_flight)
                finished_before = set(gp._finished_trial_ids)
                status_before = dict(gp.task_dict)
                with self.assertLogs('pse.gp', level='WARNING') as logs, \
                        patch.object(broker.logger, 'warning') as adapter_warning, \
                        patch.object(broker.logger, 'info') as success, \
                        patch.object(gp, 'record_progress') as progress, \
                        patch.object(gp, 'results_io') as save, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending, \
                        patch('sys.stdout', new_callable=StringIO) as output:
                    # Ignore before scalar conversion or worker-identity validation.
                    outcome = gp.submit_result(trial_id, object(), object(),
                                               result={'trial_id': 'mismatch'})
                self.assertEqual(len(logs.records), 1)
                self.assertEqual(logs.records[0].name, 'pse.gp')
                self.assertEqual(logs.records[0].getMessage(),
                                 'Ignoring result for unknown or finished trial ' + trial_id + '.')
                if cls is Gp:
                    accepted, issue = outcome
                    self.assertFalse(accepted)
                    self.assertEqual(issue.code, 'unknown_trial')
                    self.assertIsNone(issue.error)
                else:
                    self.assertIsNone(outcome)
                adapter_warning.assert_not_called()
                success.assert_not_called()
                progress.assert_not_called()
                save.assert_not_called()
                pending.assert_not_called()
                gp.plot_results.assert_not_called()
                gp.gpcam_train.assert_not_called()
                self.assertEqual(output.getvalue(), '')
                self.assertEqual(gp.task_dict, status_before)
                self.assertEqual(gp._in_flight, pending_before)
                self.assertEqual(gp._finished_trial_ids, finished_before)

    def test_processors_raise_or_log_original_model_issue_after_saving(self):
        for cls, stage in ((cls, stage) for cls in (Gp, broker.PSEPointService)
                           for stage in ('gpcam_phantom_tell', 'gpcam_train', 'gpcam_prediction', 'plot_results')):
            with self.subTest(cls=cls.__name__, stage=stage):
                gp = self.make_gp(cls)
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([1.], trial_id='pending')
                original_error = RuntimeError(stage + ' failed')
                record = dict(trial_id='one', position=np.array([0.]), value=1., variance=.1)
                with patch.object(gp, stage, side_effect=original_error), \
                        patch.object(broker.logger, 'error') as log:
                    if cls is Gp:
                        try:
                            gp.gpcam_process_measurement(record)
                        except RuntimeError as caught:
                            self.assertIs(caught, original_error)
                            frames = []
                            traceback = caught.__traceback__
                            while traceback is not None:
                                frames.append(traceback.tb_frame.f_code.co_name)
                                traceback = traceback.tb_next
                            self.assertIn('gpcam_update_acquisition_model', frames)
                        else:
                            self.fail('Core processor did not raise the returned update error.')
                        log.assert_not_called()
                    else:
                        self.assertIsNone(gp.gpcam_process_measurement(record))
                        log.assert_called_once()
                        self.assertIs(log.call_args.kwargs['exc_info'][1], original_error)
                observations = pd.read_pickle(Path(gp.spath) / 'results/gpCAMstream.pkl')
                pending = pd.read_pickle(Path(gp.spath) / 'results/current_iterations.pkl')
                self.assertEqual(observations['trial_id'].tolist(), ['one'])
                self.assertEqual(pending['trial_id'].tolist(), ['pending'])
                self.assertFalse(gp.gpcam_is_acquisition_ready())
                self.assertIsNotNone(original_error.__traceback__)

    def test_grid_processors_warn_once_on_nonmatches_without_retiring_or_saving(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                gp.register_trial([0.], trial_id='one')
                record = dict(trial_id='one', position=np.array([.2]), value=1., variance=.1)
                with patch.object(gp, 'gridsearch_nearest_indices', return_value=None), \
                        patch.object(gp, 'results_io') as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending, \
                        patch.object(broker.logger, 'warning') as warning, \
                        patch('pse.gp.logger.warning') as core_warning, \
                        patch.object(broker.logger, 'info') as info, \
                        patch('sys.stdout', new_callable=StringIO):
                    self.assertIsNone(gp.gridsearch_process_measurement(record))
                    active_warning = core_warning if cls is Gp else warning
                    inactive_warning = warning if cls is Gp else core_warning
                    active_warning.assert_called_once()
                    self.assertIn('not found in grid', active_warning.call_args.args[0])
                    np.testing.assert_array_equal(active_warning.call_args.args[1], record['position'])
                    inactive_warning.assert_not_called()
                    info.assert_not_called()
                    observations.assert_not_called()
                    pending.assert_not_called()
                self.assertIn('one', gp._in_flight)
                self.assertNotIn('one', gp._finished_trial_ids)
                gp.plot_results.assert_not_called()
                record['position'] = np.array([0.])
                with patch('pse.gp.logger.warning') as core_warning, \
                        patch.object(broker.logger, 'warning') as warning, \
                        patch('sys.stdout', new_callable=StringIO):
                    self.assertIsNone(gp.gridsearch_process_measurement(record))
                core_warning.assert_not_called()
                warning.assert_not_called()
                self.assertFalse(gp._in_flight)
                self.assertIn('one', gp._finished_trial_ids)
                self.assertEqual(gp.results[0], 1.)
                self.assertEqual(gp.n_iter[0], 1)

    def test_grid_processor_keeps_unknown_and_malformed_measurements_quiet(self):
        for cls, invalid_field in ((cls, invalid_field) for cls in (Gp, broker.PSEPointService)
                                   for invalid_field in (None, 'value', 'variance')):
            with self.subTest(cls=cls.__name__, invalid_field=invalid_field):
                gp = self.make_gp(cls, optimizer='grid')
                gp.register_trial([0.], trial_id='pending')
                record = dict(trial_id='unknown' if invalid_field is None else 'pending',
                              position=np.array([0.]), value=1., variance=.1)
                if invalid_field is not None:
                    record[invalid_field] = np.array([1., 2.])
                with patch('sys.stdout', new_callable=StringIO) as output, \
                        patch('pse.gp.logger.warning') as warning, \
                        patch.object(gp, 'results_io') as save, \
                        patch.object(gp, 'trials_in_flight_save_to_file') as pending:
                    if invalid_field is None:
                        self.assertIsNone(gp.gridsearch_process_measurement(record))
                    else:
                        with self.assertRaises(ValueError):
                            gp.gridsearch_process_measurement(record)
                self.assertEqual(output.getvalue(), '')
                self.assertEqual(warning.call_count, int(invalid_field is None))
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertNotIn('pending', gp._finished_trial_ids)
                save.assert_not_called()
                pending.assert_not_called()
                gp.plot_results.assert_not_called()

    def test_gp_worker_processor_stays_quiet_without_submission_verbosity(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                gp.register_trial([0.], trial_id='one')
                record = dict(trial_id='one', position=np.array([0.]), value=1., variance=.1)
                with patch('sys.stdout', new_callable=StringIO) as output, \
                        patch.object(gp, 'submit_result', wraps=gp.submit_result) as submit:
                    self.assertIsNone(gp.gpcam_process_measurement(record))
                self.assertEqual(output.getvalue(), '')
                self.assertEqual(submit.call_args.kwargs,
                                 {'result': record, 'has_pending_results': None})
