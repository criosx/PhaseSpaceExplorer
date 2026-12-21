"""Model diagnostics retain their row placement and caller update policies."""

import tempfile
import unittest
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import pandas as pd

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()


class TestGpCAMDiagnostics(unittest.TestCase):
    def make_gp(self, cls=Gp):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.5, optimize=True)],
            storage_path=directory.name, restart=False, gpcam_iterations=4,
            gpcam_init_dataset_size=2, train_global_every=3,
        )
        gp.task_dict.update(cancelled=False, paused=False, status='running')
        gp.my_ae = Mock()
        diagnostics = PropertyMock(return_value=np.array([1., 2.]))
        type(gp.my_ae).hyperparameters = diagnostics
        gp.mutual_information_gpcam = .125
        effects = Mock()
        for name in ('gpcam_train', 'gpcam_prediction', 'plot_results',
                     'results_io', 'trials_in_flight_save_to_file'):
            mock = Mock()
            setattr(gp, name, mock)
            effects.attach_mock(mock, name)
        # Observe the diagnostic read itself, including the earlier model refresh
        # read when testing complete result processing.
        effects.attach_mock(diagnostics, 'diagnostics')
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)
        return gp, effects

    @staticmethod
    def observation(position, label):
        return {'parameter names': ['x'], 'position': np.array([position]),
                'value': 3., 'variance': .01, 'mutual information': None,
                'itlabel': label, 'trial_id': str(label)}

    def complete(self, gp, initialized=True):
        if isinstance(gp, broker_worker.PSEPointService):
            gp._in_flight['trial'] = PendingTrial(np.array([.5]))
            gp.submit_result('trial', 3., .01)
        else:
            result = self.observation(.5, 'new')
            gp.register_trial(result['position'], trial_id=result['trial_id'])
            gp.measurement_results_queue.put(result)
            gp._acquisition_ready = initialized
            gp.gpcam_collect_measurement()

    def test_records_only_last_row_preserving_measurements_and_other_columns(self):
        gp, effects = self.make_gp()
        gp.gpCAMstream.loc[0] = self.observation(0., 'first')
        gp.gpCAMstream.loc[1] = self.observation(.5, 'last')
        gp.gpCAMstream['hy0'] = [10., 20.]
        gp.gpCAMstream['hy2'] = [30., 40.]
        gp.gpCAMstream['mutual information'] = [.5, .75]
        # Target the final row by its index label, not by a presumed integer ID.
        gp.gpCAMstream.index = [12, 7]
        before = gp.gpCAMstream.copy(deep=True)
        gp.gp_iteration = 9

        self.assertIsNone(gp.gpcam_refresh_outputs())

        pd.testing.assert_frame_equal(gp.gpCAMstream[before.columns].iloc[:1], before.iloc[:1])
        measured_columns = ['parameter names', 'position', 'value', 'variance', 'itlabel']
        pd.testing.assert_frame_equal(gp.gpCAMstream[measured_columns], before[measured_columns])
        self.assertEqual(gp.gpCAMstream.at[7, 'hy0'], 1.)
        self.assertEqual(gp.gpCAMstream.at[7, 'hy1'], 2.)
        self.assertEqual(gp.gpCAMstream.at[7, 'hy2'], 40.)
        self.assertEqual(gp.gpCAMstream.at[7, 'mutual information'], .125)
        self.assertEqual(gp.gp_iteration, 9)
        self.assertEqual([c[0] for c in effects.mock_calls],
                         ['gpcam_prediction', 'diagnostics', 'plot_results'])
        gp.my_ae.tell.assert_not_called()

    def test_empty_hyperparameters_still_record_mutual_information(self):
        gp, effects = self.make_gp()
        gp.gpCAMstream.loc[0] = self.observation(0., 'first')
        effects.diagnostics.return_value = np.array([])

        gp.gpcam_refresh_outputs()

        self.assertEqual(gp.gpCAMstream.at[0, 'mutual information'], .125)
        self.assertFalse(any(col.startswith('hy') for col in gp.gpCAMstream.columns))

    def test_output_refresh_predicts_records_and_plots_without_training_or_saving(self):
        gp, effects = self.make_gp()
        gp.gpCAMstream.loc[0] = self.observation(0., 'existing')

        def predict():
            gp.mutual_information_gpcam = .75

        gp.gpcam_prediction.side_effect = predict

        self.assertIsNone(gp.gpcam_refresh_outputs())

        self.assertEqual([c[0] for c in effects.mock_calls],
                         ['gpcam_prediction', 'diagnostics', 'plot_results'])
        self.assertEqual(gp.gpCAMstream.at[0, 'mutual information'], .75)
        self.assertEqual(gp.gpCAMstream.at[0, 'hy0'], 1.)
        self.assertEqual(gp.task_dict['status'], 'running')

    def test_training_and_each_output_failure_preserve_caller_policy_and_global_flag(self):
        stages = ('gpcam_train', 'gpcam_prediction', 'diagnostics', 'plot_results')
        for cls in (Gp, broker_worker.PSEPointService):
            for stage in stages:
                with self.subTest(cls=cls.__name__, stage=stage):
                    gp, effects = self.make_gp(cls)
                    gp.gpCAMstream.loc[0] = self.observation(0., 'existing')
                    gp.skipped_global_training = True
                    if stage == 'diagnostics':
                        # The first read preserves hyperparameters during model
                        # refresh; the second records post-prediction diagnostics.
                        effects.diagnostics.side_effect = [
                            np.array([1., 2.]), RuntimeError(stage + ' failed')]
                    else:
                        getattr(effects, stage).side_effect = RuntimeError(stage + ' failed')

                    if cls is Gp:
                        with self.assertRaisesRegex(RuntimeError, stage + ' failed'):
                            self.complete(gp)
                        self.assertEqual(gp.skipped_global_training, stage == 'gpcam_train')
                        gp.gpcam_train.assert_called_once_with(method='global')
                        gp.results_io.assert_called_once_with()
                        gp.trials_in_flight_save_to_file.assert_called_once_with()
                    else:
                        with self.assertLogs(broker_worker.logger, level='ERROR'):
                            self.complete(gp)
                        # ROADMAP does not use core's deferred-global flag.
                        self.assertTrue(gp.skipped_global_training)
                        gp.gpcam_train.assert_called_once_with(method='local')
                        gp.results_io.assert_called_once_with()
                        gp.trials_in_flight_save_to_file.assert_called_once_with()
                        self.assertEqual(gp.task_dict['status'], 'running')

                    completed_stages = ('diagnostics',) + stages[:stages.index(stage) + 1]
                    self.assertEqual([c[0] for c in effects.mock_calls[:len(completed_stages)]],
                                     list(completed_stages))
                    for remaining in stages[stages.index(stage) + 1:]:
                        if remaining == 'diagnostics':
                            effects.diagnostics.assert_called_once_with()
                        else:
                            getattr(effects, remaining).assert_not_called()
                    self.assertEqual(len(gp.gpCAMstream), 2)

    def test_both_callers_record_after_prediction_and_before_plotting_and_saving(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp, effects = self.make_gp(cls)
                gp.gpCAMstream.loc[0] = self.observation(0., 'existing')

                def train(method):
                    effects.diagnostics.return_value = np.array([5., 6., 7.])

                def predict():
                    gp.mutual_information_gpcam = .625

                def plot():
                    row = gp.gpCAMstream.iloc[-1]
                    self.assertEqual([row[f'hy{i}'] for i in range(3)], [5., 6., 7.])
                    self.assertEqual(row['mutual information'], .625)
                    if cls is broker_worker.PSEPointService:
                        self.assertEqual(gp.task_dict['status'], 'retraining')

                gp.gpcam_train.side_effect = train
                gp.gpcam_prediction.side_effect = predict
                gp.plot_results.side_effect = plot

                self.complete(gp)

                self.assertEqual([c[0] for c in effects.mock_calls], [
                    'diagnostics', 'gpcam_train', 'gpcam_prediction', 'diagnostics', 'plot_results',
                    'results_io', 'trials_in_flight_save_to_file'])
                gp.gpcam_train.assert_called_once_with(method='local')
                self.assertTrue(pd.isna(gp.gpCAMstream.iloc[0]['hy0']))
                self.assertEqual(gp.task_dict['status'], 'running')

    def test_both_callers_skip_diagnostics_during_initial_collection(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp, effects = self.make_gp(cls)

                self.complete(gp, initialized=False)

                effects.diagnostics.assert_called_once_with()
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()
                gp.plot_results.assert_not_called()
                self.assertFalse(any(col.startswith('hy') for col in gp.gpCAMstream.columns))
                self.assertIsNone(gp.gpCAMstream.iloc[-1]['mutual information'])
                gp.results_io.assert_called_once_with()

    def test_both_save_diagnostics_failure_then_core_raises_and_roadmap_logs(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp, effects = self.make_gp(cls)
                gp.gpCAMstream.loc[0] = self.observation(0., 'existing')
                # The refresh reads hyperparameters first; fail the later diagnostic read.
                effects.diagnostics.side_effect = [
                    np.array([1., 2.]), RuntimeError('diagnostics failed')]

                if cls is Gp:
                    with self.assertRaisesRegex(RuntimeError, 'diagnostics failed'):
                        self.complete(gp)
                    gp.results_io.assert_called_once_with()
                    gp.trials_in_flight_save_to_file.assert_called_once_with()
                else:
                    with self.assertLogs(broker_worker.logger, level='ERROR'):
                        self.complete(gp)
                    gp.results_io.assert_called_once_with()
                    gp.trials_in_flight_save_to_file.assert_called_once_with()
                    self.assertEqual(gp.task_dict['status'], 'running')
                gp.plot_results.assert_not_called()
                self.assertEqual(len(gp.gpCAMstream), 2)
                self.assertIsNone(gp.gpCAMstream.iloc[-1]['mutual information'])


if __name__ == '__main__':
    unittest.main()
