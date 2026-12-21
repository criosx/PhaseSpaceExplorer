"""Shared readiness works for direct point services without an optimization loop."""

import tempfile
import unittest
from unittest.mock import Mock, patch, call

import numpy as np

from pse.gp import Gp
from roadmap_test_support import load_broker_worker

broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestAcquisitionReadiness(unittest.TestCase):
    def make_gp(self, cls=Gp, quota=2, directory=None, restart=False):
        if directory is None:
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            directory = temporary.name
        gp = cls(exp_par=PARAMETERS, storage_path=directory, restart=restart,
                 gpcam_init_dataset_size=quota, train_global_every=3)
        gp.initialize()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        return gp

    @staticmethod
    def result(trial, position):
        return dict(trial_id=trial, position=np.array([position]), value=1.,
                    variance=.1, itlabel=trial, **{'parameter names': ['x']})

    def record(self, gp, trial, position, **kwargs):
        gp.register_trial([position], trial_id=trial)
        gp.gpcam_record_observation(self.result(trial, position), **kwargs)

    def test_direct_record_crosses_threshold_once_and_preserves_cadence(self):
        for cls, first_method in ((Gp, 'global'), (broker.PSEPointService, 'local')):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                gp.register_trial([1.], trial_id='pending')
                self.record(gp, 'one', 0.)
                self.assertFalse(gp.gpcam_is_acquisition_ready())
                gp.gpcam_train.assert_not_called()
                self.record(gp, 'two', .5)
                self.assertTrue(gp.gpcam_is_acquisition_ready())
                gp.gpcam_train.assert_called_once_with(method=first_method)
                gp.gpcam_prediction.assert_called_once_with()
                gp.plot_results.assert_called_once_with()
                self.assertIn('hy0', gp.gpCAMstream.columns)
                self.assertEqual(list(gp._in_flight), ['pending'])
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5], [1.]])
                gp.my_ae.ask = Mock(return_value={'x': [[.25]]})
                gp.ask_points()
                gp.gpcam_train.assert_called_once_with(method=first_method)
                gp.gpcam_record_observation(self.result('pending', 1.))
                self.assertEqual(gp.gpcam_train.call_args_list,
                                 [call(method=first_method), call(method='global')])
                self.assertFalse(gp._in_flight)
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5], [1.]])

    def test_core_updates_share_preparation_and_preserve_training_choices(self):
        """
        Use one preparation pass for transition, local, due-global, and deferred-global updates.

        :return: no return value
        """
        for ready, count, skipped, method in ((False, 2, False, 'global'),
                                               (True, 2, False, 'local'),
                                               (True, 3, False, 'global'),
                                               (True, 2, True, 'global')):
            with self.subTest(ready=ready, count=count, skipped=skipped):
                gp = self.make_gp(quota=1)
                for i in range(count):
                    self.record(gp, str(i), i * .25, defer_updates=True)
                gp.register_trial([1.], trial_id='pending')
                gp._acquisition_ready = ready
                gp.skipped_global_training = skipped
                with patch.object(gp, 'gpcam_update_acquisition_model', wraps=gp.gpcam_update_acquisition_model) as prepare, \
                        patch.object(gp, 'gpcam_phantom_tell', wraps=gp.gpcam_phantom_tell) as phantom:
                    gp.gpcam_update_acquisition_model(method=None, outputs=True, force=True, refresh_data=False)
                prepare.assert_called_once_with(
                    method=None, outputs=True, force=True, refresh_data=False)
                phantom.assert_called_once()
                gp.gpcam_train.assert_called_once_with(method=method)
                gp.gpcam_prediction.assert_called_once_with()
                gp.plot_results.assert_called_once_with()
                self.assertFalse(gp.skipped_global_training)
                self.assertTrue(gp.gpcam_is_acquisition_ready())
                self.assertEqual(len(gp.my_ae.x_data), count + 1)

    def test_ineligible_observation_policy_update_has_no_side_effects(self):
        """
        Leave training policy, model, readiness, and deferred flags untouched below quota.

        :return: no return value
        """
        for cls, completed, quota in (
                (cls, completed, quota) for cls in (Gp, broker.PSEPointService)
                for completed, quota in ((0, 0), (0, 2), (1, 2))):
            with self.subTest(cls=cls.__name__, completed=completed, quota=quota):
                gp = self.make_gp(cls, quota=quota)
                if completed:
                    self.record(gp, 'one', 0., defer_updates=True)
                gp.register_trial([1.], trial_id='pending')
                model, iteration = gp.my_ae, gp.gp_iteration
                gp.skipped_global_training = True
                gp._acquisition_ready = True  # Eligibility must still block stale readiness.
                gp.train_global_every = 0
                with patch.object(gp, 'gpcam_update_acquisition_model', wraps=gp.gpcam_update_acquisition_model) as update, \
                        patch.object(gp, 'gpcam_observation_training_policy', side_effect=AssertionError('policy called')) as policy, \
                        patch.object(gp, 'gpcam_phantom_tell') as phantom, \
                        patch.object(model, 'tell') as tell, \
                        patch.object(model, 'posterior_mean') as mean:
                    self.assertFalse(gp.gpcam_update_acquisition_model(
                        method=None, outputs=True, force=True, refresh_data=False))
                update.assert_called_once_with(method=None, outputs=True, force=True, refresh_data=False)
                policy.assert_not_called()
                phantom.assert_not_called()
                tell.assert_not_called()
                mean.assert_not_called()
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()
                gp.plot_results.assert_not_called()
                self.assertIs(gp.my_ae, model)
                self.assertEqual(gp.gp_iteration, iteration)
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertEqual(len(gp.gpCAMstream), completed)
                self.assertTrue(gp.skipped_global_training)
                self.assertTrue(gp._acquisition_ready)

    def test_initial_transition_retains_deferred_flag_until_outputs_succeed(self):
        """
        Preserve transition retry state when plotting fails after global training.

        :return: no return value
        """
        gp = self.make_gp(quota=1)
        self.record(gp, 'one', 0., defer_updates=True)
        gp.skipped_global_training = True
        gp.plot_results.side_effect = RuntimeError('plot failed')
        with self.assertRaisesRegex(RuntimeError, 'plot failed'):
            gp.gpcam_update_acquisition_model(method=None, outputs=True, force=True, refresh_data=False)
        self.assertTrue(gp.skipped_global_training)
        self.assertFalse(gp.gpcam_is_acquisition_ready())
        gp.plot_results.side_effect = None
        gp.gpcam_update_acquisition_model(method=None, outputs=True, force=True, refresh_data=False)
        self.assertFalse(gp.skipped_global_training)
        self.assertTrue(gp.gpcam_is_acquisition_ready())

    def test_acquisition_update_delegates_empty_batch_without_phantom_model_updates(self):
        """
        Train eligible models without pending trials while delegating the empty batch.

        :return: no return value
        """
        for cls, refresh_data, outputs in (
                (cls, refresh_data, outputs) for cls in (Gp, broker.PSEPointService)
                for refresh_data in (False, True) for outputs in (False, True)):
            with self.subTest(cls=cls.__name__, refresh_data=refresh_data, outputs=outputs):
                gp = self.make_gp(cls, quota=1)
                self.record(gp, 'one', 0., defer_updates=True)
                iteration = gp.gp_iteration
                with patch.object(gp, 'gpcam_phantom_tell', wraps=gp.gpcam_phantom_tell) as phantom, \
                        patch.object(gp.my_ae, 'posterior_mean', wraps=gp.my_ae.posterior_mean) as mean, \
                        patch.object(gp.my_ae, 'tell', wraps=gp.my_ae.tell) as tell:
                    self.assertTrue(gp.gpcam_update_acquisition_model(
                        refresh_data=refresh_data, outputs=outputs))
                    self.assertTrue(gp.gpcam_update_acquisition_model())
                phantom.assert_called_once_with([])
                mean.assert_not_called()  # Prediction is mocked separately from phantom means.
                self.assertEqual(tell.call_count, int(refresh_data))
                if refresh_data:
                    self.assertEqual(tell.call_args.kwargs, {'append': False})
                gp.gpcam_train.assert_called_once_with(method='global')
                gp.gpcam_prediction.assert_called_once_with()
                self.assertEqual(gp.plot_results.call_count, int(outputs))
                self.assertTrue(gp.gpcam_is_acquisition_ready())
                self.assertEqual(gp._in_flight, {})
                self.assertEqual(gp.gp_iteration, iteration)
                self.assertEqual(len(gp.gpCAMstream), 1)
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.]])

    def test_passive_shared_update_keeps_its_cadence_and_core_flag(self):
        """
        Share model updates while passive cadence ignores readiness and deferred work.

        :return: no return value
        """
        self.assertIs(broker.PSEPointService.gpcam_update_acquisition_model,
                      Gp.gpcam_update_acquisition_model)
        self.assertFalse(hasattr(Gp, 'gpcam_update_after_observation'))
        for ready, count, interval, method in ((False, 1, 3, 'local'),
                                                (False, 2, 3, 'local'),
                                                (True, 2, 3, 'local'),
                                                (False, 3, 3, 'global'),
                                                (True, 3, 3, 'global'),
                                                (False, 1, 0, 'global'),
                                                (False, 1, None, 'global')):
            with self.subTest(ready=ready, count=count, interval=interval):
                gp = self.make_gp(broker.PSEPointService, quota=1)
                for i in range(count):
                    self.record(gp, str(i), i * .25, defer_updates=True)
                gp._acquisition_ready = ready
                gp.train_global_every = interval
                gp.skipped_global_training = True
                gp.register_trial([1.], trial_id='pending')
                with patch.object(gp, 'gpcam_update_acquisition_model', wraps=gp.gpcam_update_acquisition_model) as prepare:
                    gp.gpcam_update_acquisition_model(method=None, outputs=True, force=True, refresh_data=False)
                prepare.assert_called_once_with(
                    method=None, outputs=True, force=True, refresh_data=False)
                gp.gpcam_train.assert_called_once_with(method=method)
                gp.gpcam_prediction.assert_called_once_with()
                gp.plot_results.assert_called_once_with()
                self.assertTrue(gp.skipped_global_training)
                self.assertTrue(gp.gpcam_is_acquisition_ready())
                self.assertEqual(len(gp.my_ae.x_data), count + 1)

    def test_eligible_restart_ask_prepares_without_registering_or_counting(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                original = self.make_gp(cls)
                self.record(original, 'one', 0., defer_updates=True)
                self.record(original, 'two', .5, defer_updates=True)
                original.register_trial([1.], trial_id='pending')
                original.results_io()
                original.trials_in_flight_save_to_file()
                gp = self.make_gp(cls, directory=original.spath, restart=True)
                self.assertTrue(gp.gpcam_acquisition_eligible())
                self.assertFalse(gp.gpcam_is_acquisition_ready())
                iteration = gp.gp_iteration
                gp.my_ae.ask = Mock(return_value={'x': [[.25]]})
                with patch.object(gp, 'results_io') as save:
                    gp.ask_points()
                    gp.ask_points()
                gp.gpcam_train.assert_called_once_with(method='global')
                gp.gpcam_prediction.assert_called_once_with()
                gp.plot_results.assert_not_called()
                self.assertFalse(any(col.startswith('hy') for col in gp.gpCAMstream.columns))
                self.assertTrue(gp.gpcam_is_acquisition_ready())
                self.assertEqual(gp.gp_iteration, iteration)
                self.assertEqual(list(gp._in_flight), ['pending'])
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5], [1.]])
                save.assert_not_called()

    def test_first_observation_transition_predicts_records_and_plots_once(self):
        """
        Verify first-readiness outputs use fresh predictions after one training step.

        :return: no return value
        """
        gp = self.make_gp(quota=1)
        events = Mock()
        events.attach_mock(gp.gpcam_train, 'train')
        events.attach_mock(gp.gpcam_prediction, 'predict')
        events.attach_mock(gp.plot_results, 'plot')

        def train(method):
            gp.my_ae.set_hyperparameters(np.array([2., .4]))

        def predict():
            gp.mutual_information_gpcam = .625

        def plot():
            row = gp.gpCAMstream.iloc[-1]
            self.assertEqual([row['hy0'], row['hy1']], [2., .4])
            self.assertEqual(row['mutual information'], .625)

        gp.gpcam_train.side_effect = train
        gp.gpcam_prediction.side_effect = predict
        gp.plot_results.side_effect = plot
        self.record(gp, 'one', 0.)
        self.assertEqual(events.mock_calls, [call.train(method='global'), call.predict(), call.plot()])
        self.assertTrue(gp.gpcam_is_acquisition_ready())

    def test_first_transition_plot_failure_leaves_readiness_false(self):
        """
        Keep failed output preparation retryable without recording the result twice.

        :return: no return value
        """
        gp = self.make_gp(quota=1)
        gp.plot_results.side_effect = RuntimeError('plot failed')
        with self.assertRaisesRegex(RuntimeError, 'plot failed'):
            self.record(gp, 'one', 0.)
        self.assertFalse(gp.gpcam_is_acquisition_ready())
        self.assertEqual(len(gp.gpCAMstream), 1)
        self.assertFalse(gp._in_flight)
        gp.my_ae.ask = Mock(return_value={'x': [[.5]]})
        gp.ask_points()
        self.assertTrue(gp.gpcam_is_acquisition_ready())
        gp.plot_results.assert_called_once_with()  # Lazy retry stays prediction-only.

    def test_failed_record_training_can_retry_via_ask_without_duplicate_result(self):
        gp = self.make_gp(quota=1)
        gp.gpcam_train.side_effect = RuntimeError('training failed')
        with self.assertRaisesRegex(RuntimeError, 'training failed'):
            self.record(gp, 'one', 0.)
        self.assertFalse(gp.gpcam_is_acquisition_ready())
        self.assertFalse(gp._in_flight)
        self.assertEqual(len(gp.gpCAMstream), 1)
        gp.gpcam_train.side_effect = None
        gp.my_ae.ask = Mock(return_value={'x': [[.5]]})
        gp.ask_points()
        self.assertTrue(gp.gpcam_is_acquisition_ready())
        self.assertEqual(len(gp.gpCAMstream), 1)
        np.testing.assert_array_equal(gp.my_ae.x_data, [[0.]])

    def test_roadmap_failed_transition_saves_and_later_request_recovers(self):
        gp = self.make_gp(broker.PSEPointService, quota=1)
        gp.register_trial([0.], trial_id='one')
        gp.gpcam_train.side_effect = RuntimeError('training failed')
        with patch.object(gp, 'results_io') as save, \
                patch.object(gp, 'trials_in_flight_save_to_file') as pending_save, \
                self.assertLogs(broker.logger, level='ERROR'):
            gp.submit_result('one', 1., .1)
        save.assert_called_once_with()
        pending_save.assert_called_once_with()
        self.assertEqual(gp.task_dict['status'], 'running')
        self.assertFalse(gp.gpcam_is_acquisition_ready())
        gp.gpcam_train.side_effect = None
        gp.my_ae.ask = Mock(return_value={'x': [[.5]]})
        self.assertIsNotNone(gp.request_point())
        self.assertTrue(gp.gpcam_is_acquisition_ready())
        self.assertEqual(len(gp.gpCAMstream), 1)

    def test_passive_below_quota_submission_delegates_saves_and_preserves_status(self):
        """
        Delegate ineligible submissions without training or changing a paused service's status.

        :return: no return value
        """
        for status in ('running', 'paused'):
            with self.subTest(status=status):
                gp = self.make_gp(broker.PSEPointService)
                gp.task_dict['status'] = status
                gp._paused = status == 'paused'
                gp.skipped_global_training = True
                gp.register_trial([0.], trial_id='one')
                gp.register_trial([1.], trial_id='pending')
                with patch.object(gp, 'gpcam_update_acquisition_model', wraps=gp.gpcam_update_acquisition_model) as update, \
                        patch.object(gp, 'gpcam_observation_training_policy', side_effect=AssertionError('policy called')) as policy, \
                        patch.object(gp, 'gpcam_phantom_tell') as phantom, \
                        patch.object(gp, 'results_io', wraps=gp.results_io) as save, \
                        patch.object(gp, 'trials_in_flight_save_to_file', wraps=gp.trials_in_flight_save_to_file) as save_pending, \
                        patch.object(broker.logger, 'exception') as failure:
                    gp.submit_result('one', 1., .1)
                update.assert_called_once_with(method=None, outputs=True, force=True, refresh_data=False)
                policy.assert_not_called()
                phantom.assert_not_called()
                failure.assert_not_called()
                save.assert_called_once_with()
                save_pending.assert_called_once_with()
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()
                gp.plot_results.assert_not_called()
                self.assertEqual(gp.task_dict['status'], status)
                self.assertEqual(gp._paused, status == 'paused')
                self.assertTrue(gp.skipped_global_training)
                self.assertFalse(gp.gpcam_is_acquisition_ready())
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['one'])
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.]])

    def test_deferred_record_and_queries_do_not_train_or_predict(self):
        gp = self.make_gp(quota=1)
        self.record(gp, 'one', 0., defer_updates=True)
        for _ in range(2):
            self.assertTrue(gp.gpcam_acquisition_eligible())
            self.assertFalse(gp.gpcam_is_acquisition_ready())
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()
        gp.gpcam_update_acquisition_model(method=None, outputs=True, force=True, refresh_data=False)
        self.assertTrue(gp.gpcam_is_acquisition_ready())

    def test_replacement_below_quota_returns_to_random_until_new_real_data(self):
        gp = self.make_gp()
        self.record(gp, 'one', 0.)
        self.record(gp, 'two', .5)
        gp.gpcam_replace_dataset([
            dict(trial_id='one', parameters={'x': 0.}, value=1., variance=.1)])
        gp.gpcam_train.reset_mock()
        with patch.object(gp.my_ae, 'ask') as ask:
            gp.ask_points()
        ask.assert_not_called()
        gp.gpcam_train.assert_not_called()
        self.record(gp, 'three', 1.)
        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertTrue(gp.gpcam_is_acquisition_ready())

    def test_empty_zero_quota_cannot_train_or_acquire(self):
        gp = self.make_gp(quota=0)
        with self.assertRaisesRegex(RuntimeError, 'requires a real observation'):
            gp.ask_points()
        gp.gpcam_train.assert_not_called()
        self.assertFalse(gp.gpcam_is_acquisition_ready())
