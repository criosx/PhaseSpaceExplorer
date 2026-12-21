"""Result-first GP scheduling, data readiness, and retained training state."""

import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from pse.gp import Gp


class TestGpCAMScheduling(unittest.TestCase):
    def make_gp(self, initial=2, total=5, parallel=3, seed=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = Gp(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.1, optimize=True)],
            storage_path=directory.name, restart=False,
            gpcam_init_dataset_size=initial, gpcam_iterations=total,
            parallel_measurements=parallel, train_global_every=2,
        )
        gp.initialize()
        if seed:
            gp.gpcam_replace_dataset([
                dict(trial_id='seed', parameters={'x': 0.}, value=1., variance=.1),
            ])
        gp.my_ae.ask = Mock(return_value={'x': np.array([[.7]])})
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.gpcam_refresh_outputs = Mock()
        gp.results_io = Mock()
        gp.trials_in_flight_save_to_file = Mock()
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)
        return gp

    @staticmethod
    def enqueue(gp, trial):
        pending = gp._in_flight[trial]
        gp.measurement_results_queue.put(dict(
            trial_id=trial, position=pending.position, value=1., variance=.1,
            itlabel=pending.itlabel, **{'parameter names': ['x']},
        ))

    def complete_on_dispatch(self, gp, pause=False):
        def dispatch(point, label):
            trial = gp.register_trial(point, itlabel=label)
            self.enqueue(gp, trial)
            if pause:
                gp.task_dict['paused'] = True
        gp.work_on_iteration = Mock(side_effect=dispatch)

    def test_initial_threshold_at_total_budget_trains_without_further_dispatch(self):
        gp = self.make_gp(initial=2, total=2, parallel=3)
        self.complete_on_dispatch(gp)
        with patch.object(gp, 'ask_points', wraps=gp.ask_points) as ask:
            self.assertTrue(gp.gpcam_optimization_loop())
        ask.assert_called_once_with(n=2)
        self.assertEqual(gp.work_on_iteration.call_count, 2)
        self.assertEqual(len(gp.gpCAMstream), 2)
        gp.gpcam_train.assert_called_once_with(method='global')
        gp.gpcam_refresh_outputs.assert_called_once_with()
        gp.my_ae.ask.assert_not_called()
        self.assertTrue(gp.gpcam_is_acquisition_ready())

    def test_initial_batch_crosses_quota_and_drains_before_first_training(self):
        gp = self.make_gp(initial=1, total=4)
        self.complete_on_dispatch(gp)
        observed_at_train = []
        gp.gpcam_train.side_effect = lambda method: observed_at_train.append(
            (method, len(gp.gpCAMstream)))
        with patch.object(gp, 'ask_points', wraps=gp.ask_points) as ask, \
                patch.object(gp, 'gpcam_collect_measurement', wraps=gp.gpcam_collect_measurement) as collect:
            self.assertTrue(gp.gpcam_optimization_loop())
        self.assertEqual(ask.call_args_list, [call(n=3), call(n=1)])
        self.assertEqual(collect.call_args_list,
                         [call()] * 4)
        self.assertEqual(observed_at_train, [('global', 3), ('local', 3), ('global', 4)])
        gp.my_ae.ask.assert_called_once()
        self.assertEqual(gp.my_ae.ask.call_args.kwargs['n'], 1)
        self.assertEqual(gp.gp_iteration, 4)
        self.assertEqual(gp._in_flight, {})

    def test_acquisition_collects_each_result_before_next_suggestion(self):
        gp = self.make_gp(initial=1, total=4, seed=True)
        self.complete_on_dispatch(gp)
        events = []
        original_ask = gp.ask_points
        original_collect = gp.gpcam_collect_measurement

        def ask(**kwargs):
            self.assertTrue(gp.measurement_results_queue.empty())
            events.append(('ask', len(gp.gpCAMstream)))
            return original_ask(**kwargs)

        def collect(**kwargs):
            events.append(('collect', len(gp.gpCAMstream)))
            return original_collect(**kwargs)

        gp.ask_points = Mock(side_effect=ask)
        gp.gpcam_collect_measurement = Mock(side_effect=collect)
        self.assertTrue(gp.gpcam_optimization_loop())
        self.assertEqual(events, [('ask', 1), ('collect', 1), ('ask', 2),
                                  ('collect', 2), ('ask', 3), ('collect', 3)])
        self.assertEqual(gp.ask_points.call_args_list, [call(n=1)] * 3)
        self.assertEqual(gp.gpcam_train.call_args_list, [
            call(method='global'), call(method='local'), call(method='global'),
            call(method='local'), call(method='local'),
            call(method='local'), call(method='global'),
        ])

    def test_pending_trials_do_not_trigger_acquisition_and_capacity_stays_initial_until_quota(self):
        gp = self.make_gp(initial=2, total=5, parallel=3)
        trials = [gp.register_trial([value]) for value in (0., .1, .2)]
        gp.gp_iteration = 3

        def deliver_first_result(seconds):
            gp.gpcam_train.assert_not_called()
            gp.gpcam_prediction.assert_not_called()
            gp.my_ae.ask.assert_not_called()
            self.assertIsNone(gp.my_ae.x_data)
            self.enqueue(gp, trials[0])

        def dispatch(point, label):
            gp.register_trial(point, itlabel=label)
            if label == 3:
                # One completed result is still below the initial quota despite
                # three scheduled trials. The newly free slot stays initial.
                self.assertEqual(len(gp.gpCAMstream), 1)
                gp.my_ae.ask.assert_not_called()
                gp.gpcam_train.assert_not_called()
                self.enqueue(gp, trials[1])
            else:
                self.assertEqual(label, 4)
                self.assertEqual(len(gp.gpCAMstream), 2)
                gp.task_dict['cancelled'] = True

        gp.work_on_iteration = Mock(side_effect=dispatch)
        with patch('pse.gp.time.sleep', side_effect=deliver_first_result) as sleep, \
                patch.object(gp, 'ask_points', wraps=gp.ask_points) as ask:
            self.assertFalse(gp.gpcam_optimization_loop())
        sleep.assert_called_once_with(5)
        self.assertEqual(ask.call_args_list, [call(n=1), call(n=1)])
        gp.my_ae.ask.assert_called_once()
        self.assertEqual(len(gp.gpCAMstream), 2)
        self.assertTrue(gp._acquisition_ready)
        self.assertEqual(gp.gpcam_train.call_args_list, [call(method='global'), call(method='local')])

    def test_transition_restores_pending_placeholders_once(self):
        gp = self.make_gp(initial=1, total=5, seed=True)
        gp.register_trial([.2])
        gp.register_trial([.3])
        gp.gp_iteration = 3
        # Simulate the placeholders that explicit restart initialization restores.
        gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
        gp.gpcam_phantom_tell([[.2], [.3]])
        model = gp.my_ae

        def train(method):
            if method == 'global':
                self.assertEqual(len(gp.my_ae.x_data), 3)
                np.testing.assert_allclose(gp.my_ae.x_data, [[0.], [.2], [.3]])

        gp.gpcam_train.side_effect = train
        gp.work_on_iteration = Mock(side_effect=lambda point, label: gp.task_dict.update(cancelled=True))
        self.assertFalse(gp.gpcam_optimization_loop())
        self.assertIs(gp.my_ae, model)

    def test_resume_retains_readiness_and_does_not_train_without_new_work(self):
        gp = self.make_gp(initial=1, total=3, seed=True)
        self.complete_on_dispatch(gp, pause=True)
        model = gp.my_ae
        self.assertFalse(gp.gpcam_optimization_loop())
        self.assertTrue(gp._acquisition_ready)
        self.assertEqual(gp.gpcam_train.call_args_list,
                         [call(method='global'), call(method='local'), call(method='global')])
        gp.gpcam_train.reset_mock()
        gp.gpcam_prediction.reset_mock()
        gp.prepare_resume()
        self.assertTrue(gp.gpcam_optimization_loop())
        self.assertIs(gp.my_ae, model)
        # At observation 3 the existing cadence chooses local training; no
        # invocation-triggered global training or initial prediction is added.
        self.assertEqual(gp.gpcam_train.call_args_list, [call(method='local'), call(method='local')])
        gp.gpcam_prediction.assert_not_called()
        gp.gpcam_train.reset_mock()
        gp.prepare_resume()
        self.assertTrue(gp.gpcam_optimization_loop())
        gp.gpcam_train.assert_not_called()

    def test_initial_batch_respects_total_budget(self):
        gp = self.make_gp(initial=10, total=2, parallel=4)
        self.complete_on_dispatch(gp)
        with patch.object(gp, 'ask_points', wraps=gp.ask_points) as ask:
            self.assertTrue(gp.gpcam_optimization_loop())
        ask.assert_called_once_with(n=2)
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()
        gp.my_ae.ask.assert_not_called()

    def test_interruption_never_trains_a_data_free_initial_model(self):
        for flag in ('paused', 'cancelled', 'aborted'):
            with self.subTest(flag=flag):
                gp = self.make_gp(initial=1)
                if flag == 'aborted':
                    gp.measurement_aborted = True
                else:
                    gp.task_dict[flag] = True
                self.assertFalse(gp.gpcam_optimization_loop())
                gp.gpcam_train.assert_not_called()
                gp.gpcam_prediction.assert_not_called()
                gp.my_ae.ask.assert_not_called()

    def test_empty_zero_initial_configuration_fails_without_training(self):
        gp = self.make_gp(initial=0)
        with self.assertRaisesRegex(RuntimeError, 'Acquisition requires a real observation'):
            gp.gpcam_optimization_loop()
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()
        gp.my_ae.ask.assert_not_called()

    def test_replacement_and_reconstruction_invalidate_readiness(self):
        gp = self.make_gp(initial=1, seed=True)
        self.complete_on_dispatch(gp, pause=True)
        self.assertFalse(gp.gpcam_optimization_loop())
        self.assertTrue(gp._acquisition_ready)
        gp.gpcam_replace_dataset([
            dict(trial_id='replacement', parameters={'x': .1}, value=2., variance=.1),
        ])
        self.assertFalse(gp._acquisition_ready)
        gp.gpcam_train.reset_mock()
        gp.prepare_resume()
        self.assertFalse(gp.gpcam_optimization_loop())
        self.assertEqual(gp.gpcam_train.call_args_list[0], call(method='global'))
        self.assertTrue(gp._acquisition_ready)
        gp.gpcam_init_ae()
        self.assertFalse(gp._acquisition_ready)
        gp._acquisition_ready = True
        gp.gpcam_replace_dataset([])
        self.assertFalse(gp._acquisition_ready)

    def test_failed_transition_does_not_mark_acquisition_ready(self):
        gp = self.make_gp(initial=1, seed=True)
        gp.gpcam_train.side_effect = RuntimeError('training failed')
        with self.assertRaisesRegex(RuntimeError, 'training failed'):
            gp.gpcam_optimization_loop()
        self.assertFalse(gp._acquisition_ready)
        gp.gpcam_prediction.assert_not_called()
        gp.my_ae.ask.assert_not_called()
        gp.gpcam_train.side_effect = None
        self.complete_on_dispatch(gp, pause=True)
        self.assertFalse(gp.gpcam_optimization_loop())
        self.assertTrue(gp._acquisition_ready)


if __name__ == '__main__':
    unittest.main()
