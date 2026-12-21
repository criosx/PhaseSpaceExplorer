"""Shared progress metrics preserve caller-specific recording and failure timing."""

import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp
from roadmap_test_support import load_broker_worker

broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestProgress(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam', miniter=3, target=4):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        gp = cls(exp_par=PARAMETERS, storage_path=temporary.name, restart=False,
                 optimizer=optimizer, miniter=miniter, gpcam_iterations=target,
                 gpcam_init_dataset_size=1)
        gp.initialize()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        return gp

    def test_gp_progress_counts_only_real_observations_and_clamps(self):
        for cls, count, target, expected in (
                (cls, count, target, expected) for cls in (Gp, broker.PSEPointService)
                for count, target, expected in ((0, 4, '0.00%'), (1, 4, '25.00%'),
                                                 (4, 4, '100.00%'), (5, 4, '100.00%'),
                                                 (0, 0, '0.00%'), (1, 0, '100.00%'))):
            with self.subTest(cls=cls.__name__, count=count, target=target):
                gp = self.make_gp(cls, target=target)
                for i in range(count):
                    gp.gpCAMstream.loc[i] = dict(trial_id=str(i), position=np.array([0.]), value=1., variance=.1)
                gp.register_trial([1.], trial_id='pending')
                gp.gp_iteration = 100
                with patch.object(gp, 'results_io') as save:
                    self.assertIsNone(gp.record_progress())
                save.assert_not_called()
                self.assertEqual(gp.task_dict['progress'], expected)
                self.assertEqual(gp.gp_iteration, 100)
                self.assertEqual(list(gp._in_flight), ['pending'])
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()
                gp.plot_results.assert_not_called()

    def test_grid_progress_caps_each_cell_ignores_missing_and_recalculates(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                self.assertIs(cls.record_progress, Gp.record_progress)
                gp.register_trial([0.], trial_id='pending')
                gp._grid_cursor = 100
                gp.gp_iteration = 100
                gp.record_progress()
                self.assertEqual(gp.task_dict['progress'], '0.00%')
                gp.results[:] = [np.nan, 1., 1.]
                gp.n_iter[:] = [99, 1, 5]
                gp.record_progress()
                self.assertEqual(gp.task_dict['progress'], '44.44%')
                gp.n_iter[2] = 1
                gp.record_progress()
                self.assertEqual(gp.task_dict['progress'], '22.22%')
                gp.results.fill(1.)
                gp.n_iter[:] = [3, 4, 99]
                gp.record_progress()
                self.assertEqual(gp.task_dict['progress'], '100.00%')
                self.assertFalse(gp.ask_points()['complete'])  # Pending still prevents completion.
                self.assertEqual(gp._grid_cursor, 100)
                self.assertEqual(gp.gp_iteration, 100)

    def test_loaded_grid_progress_uses_saved_retained_counts(self):
        gp = self.make_gp(optimizer='grid')
        gp.results[:] = [1., 1., np.nan]
        gp.variances[:] = [.1, .1, np.nan]
        gp.n_iter[:] = [5, 1, 0]
        gp.results_io()
        restored = Gp(exp_par=PARAMETERS, storage_path=gp.spath, restart=True,
                      optimizer='grid', miniter=3)
        restored.record_progress()
        self.assertEqual(restored.task_dict['progress'], '44.44%')
        np.testing.assert_array_equal(restored.n_iter, [5, 1, 0])

    def test_gp_recording_timing_survives_training_failure_in_each_caller(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                gp.task_dict['progress'] = 'old'
                gp.register_trial([0.], trial_id='one')
                during_training = []

                def train(method):
                    during_training.append(gp.task_dict['progress'])
                    raise RuntimeError('training failed')

                def save():
                    self.assertEqual(gp.task_dict['progress'], '25.00%')

                gp.gpcam_train.side_effect = train
                with patch.object(gp, 'results_io', side_effect=save) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file', side_effect=save) as pending:
                    if cls is Gp:
                        with self.assertRaisesRegex(RuntimeError, 'training failed'):
                            gp.gpcam_process_measurement(dict(trial_id='one', position=np.array([0.]),
                                                            value=1., variance=.1))
                        observations.assert_called_once_with()
                        pending.assert_called_once_with()
                    else:
                        with self.assertLogs(broker.logger, level='ERROR'):
                            gp.submit_result('one', 1., .1)
                        observations.assert_called_once_with()
                        pending.assert_called_once_with()
                self.assertEqual(during_training, ['25.00%'])
                self.assertEqual(gp.task_dict['progress'], '25.00%')

    def test_grid_progress_is_recorded_after_aggregation_before_saves_and_plot(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid', miniter=2)
                gp.gridsearch_record_observation((0,), 1., .1)
                gp.register_trial([0.], trial_id='one')

                def check():
                    self.assertEqual(gp.task_dict['progress'], '33.33%')
                    self.assertEqual(gp.n_iter[0], 2)
                    self.assertFalse(gp._in_flight)

                gp.plot_results.side_effect = check
                with patch.object(gp, 'results_io', side_effect=check) as observations, \
                        patch.object(gp, 'trials_in_flight_save_to_file', side_effect=check) as pending:
                    if cls is Gp:
                        with patch('builtins.print'):
                            gp.gridsearch_process_measurement(dict(trial_id='one', position=np.array([0.]),
                                                                  value=1., variance=.1))
                    else:
                        gp.submit_result('one', 1., .1)
                observations.assert_called_once_with()
                pending.assert_called_once_with()
                gp.plot_results.assert_called_once_with()

    def test_rejected_reading_and_duplicate_result_do_not_inflate_grid_progress(self):
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls, optimizer='grid')
                gp.results[0], gp.variances[0], gp.n_iter[0] = 1., .1, 2
                gp.record_progress()
                before = gp.task_dict['progress']
                gp.register_trial([0.], trial_id='one')
                result = dict(trial_id='one', position=np.array([0.]), value=100., variance=.1)
                with patch('builtins.print'), self.assertLogs('pse.gp', level='WARNING'):
                    if cls is Gp:
                        gp.gridsearch_process_measurement(result)
                    else:
                        gp.submit_result('one', 100., .1)
                self.assertEqual(gp.task_dict['progress'], before)
                self.assertEqual(gp.n_iter[0], 2)
                with patch.object(gp, 'record_progress') as progress, \
                        patch('pse.gp.logger.warning'), patch.object(broker.logger, 'warning'):
                    if cls is Gp:
                        gp.gridsearch_process_measurement(result)
                    else:
                        gp.submit_result('one', 100., .1)
                progress.assert_not_called()
