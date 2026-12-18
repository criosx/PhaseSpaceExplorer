"""Shared trial identity across dispatch, completion, persistence, and resume."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

import numpy as np
import pandas as pd

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class ImmediateThread:
    def __init__(self, target, args):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


class TestTrialRegistry(unittest.TestCase):
    def make_gp(self, cls=Gp, optimizer='gpcam'):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(exp_par=PARAMETERS, storage_path=directory.name, optimizer=optimizer,
                 restart=False, gpcam_iterations=5, gpcam_init_dataset_size=3)
        gp.task_dict.update(cancelled=False, paused=False)
        if optimizer == 'gpcam':
            gp.gpcam_init_ae()
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()
        gp.plot_results = Mock()
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)
        return gp

    def result(self, gp, trial_id, position=None, value=3.):
        trial = gp._in_flight[trial_id]
        return {'trial_id': trial_id, 'parameter names': ['x'],
                'position': trial.position.copy() if position is None else np.array(position),
                'value': value, 'variance': .1, 'itlabel': trial.itlabel}

    def process(self, gp, result):
        if gp.optimizer == 'gpcam':
            gp.gpcam_process_measurement(result)
        else:
            gp.gridsearch_process_measurement(result)

    def test_registration_copies_requested_position_and_creates_unique_ids(self):
        gp = self.make_gp()
        position = np.array([.5])
        first = gp.register_trial(position, itlabel='iteration-3')
        second = gp.register_trial(position)
        self.assertEqual(str(UUID(first)), first)
        self.assertNotEqual(first, second)
        position[0] = 1.
        self.assertIsInstance(gp._in_flight[first], PendingTrial)
        np.testing.assert_array_equal(gp._in_flight[first].position, [.5])
        self.assertEqual(gp._in_flight[first].itlabel, 'iteration-3')

    def test_restoration_is_idempotent_and_rejects_conflicting_or_finished_ids(self):
        gp = self.make_gp()
        gp.register_trial([.5], itlabel=4, trial_id='restored')
        original = gp._in_flight['restored']
        self.assertEqual(gp.register_trial([.5], trial_id='restored'), 'restored')
        self.assertIs(gp._in_flight['restored'], original)
        for position, label in (([1.], None), ([.5], 5)):
            with self.subTest(position=position, label=label), self.assertRaises(ValueError):
                gp.register_trial(position, itlabel=label, trial_id='restored')
        self.assertIs(gp.complete_trial('restored'), original)
        self.assertIsNone(gp.complete_trial('restored'))
        with self.assertRaises(ValueError):
            gp.register_trial([.5], trial_id='restored')

    def test_invalid_registration_does_not_create_pending_work(self):
        gp = self.make_gp()
        for position, trial_id in (([.5], ''), ([.5], 4), ([np.nan], 'bad'),
                                   ([.5, 1.], 'bad'), ([], 'bad')):
            with self.subTest(position=position, trial_id=trial_id), self.assertRaises(ValueError):
                gp.register_trial(position, trial_id=trial_id)
        self.assertEqual(gp._in_flight, {})

    def test_same_position_trials_complete_independently_and_duplicate_results_are_ignored(self):
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.make_gp(optimizer=optimizer)
                first = gp.register_trial([.5], itlabel=1)
                second = gp.register_trial([.5], itlabel=2)
                result = self.result(gp, second, position=[.52])
                self.process(gp, result)
                self.assertEqual(set(gp._in_flight), {first})
                with self.assertLogs('pse.gp', level='WARNING'):
                    self.process(gp, result)
                self.process(gp, self.result(gp, first, position=[.48]))
                self.assertEqual(gp._in_flight, {})
                if optimizer == 'gpcam':
                    self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), [second, first])
                    np.testing.assert_allclose(np.stack(gp.gpCAMstream['position']), [[.52], [.48]])
                else:
                    self.assertEqual(gp.n_iter[1], 2)
                    self.assertAlmostEqual(gp.variances[1], .05)

    def test_unknown_result_is_ignored_without_updates(self):
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.make_gp(optimizer=optimizer)
                gp.results_io = Mock()
                with self.assertLogs('pse.gp', level='WARNING'):
                    self.process(gp, {'trial_id': 'unknown', 'position': [.5],
                                      'value': 3., 'variance': .1})
                gp.results_io.assert_not_called()
                self.assertEqual(gp._in_flight, {})

    def test_dispatch_registers_before_worker_runs_and_carries_id_to_stream(self):
        gp = self.make_gp()

        def measure(parameters, label, entry, queue):
            self.assertEqual(parameters, {'x': .5})
            self.assertEqual(label, 7)
            self.assertEqual(gp._in_flight[entry['trial_id']].itlabel, 7)
            entry['position'][0] = .52
            entry.update(value=3., variance=.1)
            queue.put(entry)

        with patch('pse.gp.Thread', ImmediateThread), patch.object(gp, 'do_measurement', side_effect=measure):
            gp.work_on_iteration([.5], 7)

        trial_id = next(iter(gp._in_flight))
        np.testing.assert_array_equal(gp._in_flight[trial_id].position, [.5])
        gp.gpcam_collect_measurement()
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp.gpCAMstream.iloc[0]['trial_id'], trial_id)
        np.testing.assert_array_equal(gp.gpCAMstream.iloc[0]['position'], [.52])
        self.assertEqual(gp.gpCAMstream.iloc[0]['itlabel'], 7)

    def test_thread_start_failure_rolls_back_registration(self):
        gp = self.make_gp()
        gp.iterations_inprogress_save_to_file = Mock()
        with patch('pse.gp.Thread') as thread:
            thread.return_value.start.side_effect = RuntimeError('start failed')
            gp.work_on_iteration([.5], 1)
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp._finished_trial_ids, set())
        self.assertTrue(gp.measurement_aborted)
        self.assertEqual(gp.task_dict['status'], 'failure')
        gp.iterations_inprogress_save_to_file.assert_not_called()

    def test_canceled_dispatch_does_not_register_or_start_a_worker(self):
        gp = self.make_gp()
        gp.task_dict['cancelled'] = True
        with patch('pse.gp.Thread') as thread:
            self.assertEqual(gp.work_on_iteration([.5], 1), (None, None))
        thread.assert_not_called()
        self.assertEqual(gp._in_flight, {})

    def test_thread_constructor_failure_rolls_back_registration_and_propagates(self):
        gp = self.make_gp()
        with patch('pse.gp.Thread', side_effect=OSError('construction failed')):
            with self.assertRaisesRegex(OSError, 'construction failed'):
                gp.work_on_iteration([.5], 1)
        self.assertEqual(gp._in_flight, {})

    def test_parent_writes_pending_ids_positions_labels_and_stable_empty_schema(self):
        self.assertNotIn('iterations_inprogress_save_to_file', broker.PSEPointService.__dict__)
        for cls in (Gp, broker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp = self.make_gp(cls)
                trial_id = gp.register_trial([.5], itlabel='label')
                gp.iterations_inprogress_save_to_file()
                filename = Path(gp.spath) / 'results' / 'current_iterations.pkl'
                saved = pd.read_pickle(filename)
                self.assertEqual(saved.columns.tolist(), ['x', 'trial_id', 'storage label'])
                self.assertEqual(saved.iloc[0]['trial_id'], trial_id)
                self.assertEqual(saved.iloc[0]['storage label'], 'label')
                self.assertEqual(saved.iloc[0]['x'], .5)
                gp.complete_trial(trial_id)
                gp.iterations_inprogress_save_to_file()
                empty = pd.read_pickle(filename)
                self.assertTrue(empty.empty)
                self.assertEqual(empty.columns.tolist(), saved.columns.tolist())

    def test_stream_ids_survive_save_load_and_cannot_be_restored_as_pending(self):
        gp = self.make_gp()
        trial_id = gp.register_trial([.5])
        self.process(gp, self.result(gp, trial_id))
        directory = gp.spath
        saved = json.loads((Path(directory) / 'results' / 'gpCAMstream.json').read_text())
        self.assertEqual(saved[0]['trial_id'], trial_id)
        loaded = Gp(exp_par=PARAMETERS, storage_path=directory, restart=True)
        self.assertEqual(loaded.gpCAMstream['trial_id'].tolist(), [trial_id])
        with self.assertRaises(ValueError):
            loaded.register_trial([.5], trial_id=trial_id)

    def test_pause_resume_retains_live_registry_and_queued_result(self):
        """
        Verify a queued result survives actual pause/resume and completes its retained trial.

        :return: no return value
        """
        gp = self.make_gp()
        gp.initialize()
        gp.results_io()
        trial_id = gp.register_trial([.5], itlabel=4)
        trial, queue = gp._in_flight[trial_id], gp.measurement_results_queue
        registry, model, control = gp._in_flight, gp.my_ae, gp.task_dict
        result = self.result(gp, trial_id)
        queue.put(result)
        gp.task_dict['paused'] = True

        gp.prepare_resume()

        self.assertIs(gp._in_flight[trial_id], trial)
        self.assertIs(gp._in_flight, registry)
        self.assertIs(gp.measurement_results_queue, queue)
        self.assertIs(gp.my_ae, model)
        self.assertIs(gp.task_dict, control)
        gp.gpcam_collect_measurement()
        self.assertEqual(gp.gpCAMstream.iloc[0]['trial_id'], trial_id)
        self.assertEqual(gp._in_flight, {})

    def test_roadmap_preserves_trial_id_on_submission_replacement_and_restore(self):
        gp = self.make_gp(broker.PSEPointService)
        trial_id, parameters, _ = gp.request_point()
        original = gp._in_flight[trial_id]
        gp.notify_in_flight(trial_id, parameters)
        self.assertIs(gp._in_flight[trial_id], original)
        gp.submit_result(trial_id, 3., .1)
        self.assertEqual(gp.gpCAMstream.iloc[0]['trial_id'], trial_id)
        with self.assertLogs(broker.logger, level='WARNING'):
            gp.submit_result(trial_id, 3., .1)
        self.assertEqual(len(gp.gpCAMstream), 1)
        gp.retrain([{'trial_id': trial_id, 'parameters': parameters, 'value': 3., 'variance': .1}])
        self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), [trial_id])
        with self.assertRaises(ValueError):
            gp.notify_in_flight(trial_id, parameters)

    def test_roadmap_grid_cancellation_retires_only_that_trial(self):
        gp = self.make_gp(broker.PSEPointService, optimizer='grid')
        first = gp.register_trial([.5])
        second = gp.register_trial([.5])
        gp.cancel_trial(first)
        self.assertEqual(set(gp._in_flight), {second})
        self.assertTrue(np.isnan(gp.results).all())
        with self.assertRaises(ValueError):
            gp.register_trial([.5], trial_id=first)

    def test_resumed_loop_counts_and_restores_pending_work_before_processing(self):
        gp = self.make_gp()
        gp.gpcam_replace_dataset([{'trial_id': 'seed', 'parameters': {'x': 0.},
                                   'value': 2., 'variance': .1}])
        trial_id = gp.register_trial([.5])
        gp.gpcam_init_dataset_size = gp.gpcam_iterations = 2
        gp.parallel_measurements = 2
        gp.measurement_results_queue.put(self.result(gp, trial_id))
        gp.work_on_iteration = Mock(side_effect=AssertionError('budget already dispatched'))

        def check_counter():
            self.assertEqual(gp.gp_iteration, 2)

        gp.gpcam_prediction.side_effect = check_counter

        gp.initialize()
        self.assertTrue(gp.gpcam_optimization_loop())

        gp.work_on_iteration.assert_not_called()
        self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['seed', trial_id])
        np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5]])
        self.assertEqual(gp._in_flight, {})

    def test_replacement_requires_unique_ids_and_keeps_supplied_identity(self):
        gp = self.make_gp()
        record = {'trial_id': 'supplied', 'parameters': {'x': .5}, 'value': 2., 'variance': .1}
        gp.gpcam_replace_dataset([record])
        self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['supplied'])
        with self.assertRaisesRegex(ValueError, 'distinct nonempty'):
            gp.gpcam_replace_dataset([record, record])
        with self.assertRaises(KeyError):
            gp.gpcam_replace_dataset([{'parameters': {'x': .5}, 'value': 2.}])


if __name__ == '__main__':
    unittest.main()
