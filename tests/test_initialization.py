"""Model preparation belongs to startup/resume, independently of optimization."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp
from pse.gp_server import GpServer
from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]
SEED = {'trial_id': 'seed', 'parameters': {'x': 0.}, 'value': 3., 'variance': .1}


class TestInitialization(unittest.TestCase):
    def directory(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return directory.name

    def create(self, cls=Gp, directory=None, **kwargs):
        gp = cls(exp_par=PARAMETERS, storage_path=directory or self.directory(),
                 restart=kwargs.pop('restart', False), **kwargs)
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)
        return gp

    def test_construction_restores_records_and_initialize_prepares_model_once(self):
        directory = self.directory()
        original = self.create(directory=directory)
        original.initialize()
        original.gpcam_replace_dataset([SEED])
        original.results_io()
        original.register_trial([.5], trial_id='pending')
        original.trials_in_flight_save_to_file()
        snapshot = Path(directory) / 'results' / 'current_iterations.pkl'
        before = snapshot.read_bytes()

        gp = self.create(directory=directory, restart=True, gpcam_init_dataset_size=1)

        self.assertIsNone(gp.my_ae)
        self.assertFalse(gp._initialized)
        self.assertEqual(set(gp._in_flight), {'pending'})
        with patch.object(gp, 'gpcam_init_ae', wraps=gp.gpcam_init_ae) as prepare:
            gp.initialize()
            model = gp.my_ae
            gp.initialize()
        prepare.assert_called_once_with()
        self.assertIs(gp.my_ae, model)
        self.assertTrue(gp._initialized)
        np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5]])
        self.assertEqual(gp.gp_iteration, 2)
        self.assertEqual(snapshot.read_bytes(), before)

    def test_file_restart_owns_fresh_control_queue_registry_and_readiness(self):
        """
        Verify a new file-based restart restores saved work without sharing the live object's runtime state.

        :return: no return value
        """
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                directory = self.directory()
                original = self.create(directory=directory, optimizer=optimizer)
                original.prepare_start()
                if optimizer == 'gpcam':
                    original.gpcam_replace_dataset([SEED])
                else:
                    original.gridsearch_record_observation((0,), 3., .1)
                original.results_io()
                original.register_trial([.5], trial_id='pending', itlabel=4)
                original.trials_in_flight_save_to_file()
                original.task_dict.update(paused=True, progress='50%')
                queued_result = {'marker': 'only in the original queue'}
                original.measurement_results_queue.put(queued_result)
                model = original.my_ae

                restarted = self.create(directory=directory, optimizer=optimizer, restart=True)

                self.assertEqual(restarted.task_dict, {'cancelled': False, 'paused': False})
                self.assertIsNot(restarted.task_dict, original.task_dict)
                self.assertFalse(restarted._initialized)
                self.assertFalse(restarted._hardware_prepared)
                self.assertIsNone(restarted.my_ae)
                self.assertIsNot(restarted.measurement_results_queue, original.measurement_results_queue)
                self.assertTrue(restarted.measurement_results_queue.empty())
                self.assertIsNot(restarted._finished_trial_ids, original._finished_trial_ids)
                self.assertIsNot(restarted._in_flight, original._in_flight)
                self.assertEqual(set(restarted._in_flight), {'pending'})
                self.assertIsNot(restarted._in_flight['pending'], original._in_flight['pending'])
                self.assertEqual(restarted._in_flight['pending'].itlabel, 4)
                np.testing.assert_array_equal(restarted._in_flight['pending'].position, [.5])

                restarted.initialize()

                self.assertIs(original.my_ae, model)
                self.assertTrue(original.task_dict['paused'])
                self.assertTrue(original._hardware_prepared)
                self.assertFalse(restarted._hardware_prepared)
                self.assertIs(original.measurement_results_queue.get_nowait(), queued_result)
                if optimizer == 'gpcam':
                    self.assertIsNot(restarted.my_ae, model)
                    np.testing.assert_array_equal(restarted.my_ae.x_data, [[0.]])
                else:
                    np.testing.assert_array_equal(restarted.results, original.results)

    def test_empty_model_with_pending_work_initializes_without_phantoms(self):
        gp = self.create()
        gp.register_trial([.5], trial_id='pending')

        gp.initialize()
        gp.initialize()

        self.assertTrue(gp._initialized)
        self.assertIsNone(gp.my_ae.x_data)
        self.assertEqual(gp.gp_iteration, 1)
        self.assertEqual(set(gp._in_flight), {'pending'})

    def test_loop_requires_explicit_initialization(self):
        gp = self.create()
        with patch('pse.gp.GPOptimizer') as model:
            with self.assertRaisesRegex(RuntimeError, 'Call initialize'):
                gp.gpcam_optimization_loop()
        model.assert_not_called()
        self.assertIsNone(gp.my_ae)

    def test_prepared_loop_does_not_initialize_or_replace_optimizer(self):
        gp = self.create(gpcam_iterations=1, gpcam_init_dataset_size=1)
        gp.initialize()
        gp.gpcam_replace_dataset([SEED])
        model = gp.my_ae
        model.set_hyperparameters(np.array([2., .4]))
        gp.task_dict.update(cancelled=False, paused=False)
        gp.gpcam_train = Mock()
        gp.gpcam_prediction = Mock()

        with patch.object(gp, 'initialize', side_effect=AssertionError('loop must not initialize')), \
                patch.object(gp, 'gpcam_init_ae', side_effect=AssertionError('loop must not rebuild')):
            self.assertTrue(gp.gpcam_optimization_loop())

        self.assertIs(gp.my_ae, model)
        np.testing.assert_array_equal(model.get_hyperparameters(), [2., .4])
        gp.gpcam_train.assert_not_called()
        gp.gpcam_prediction.assert_not_called()

    def test_run_orders_hardware_then_model_then_loop_then_shutdown(self):
        gp = self.create()
        order = []
        initialize = gp.initialize

        def prepare():
            order.append('initialize')
            initialize()

        def loop():
            self.assertTrue(gp._initialized)
            self.assertIsNotNone(gp.my_ae)
            order.append('loop')
            return True

        with patch.object(gp, 'gp_hardware_initialization', side_effect=lambda: order.append('hardware') or True), \
                patch.object(gp, 'initialize', side_effect=prepare), \
                patch.object(gp, 'gpcam_optimization_loop', side_effect=loop), \
                patch.object(gp, 'gp_hardware_shutdown', side_effect=lambda: order.append('shutdown') or True):
            self.assertTrue(gp.run())

        self.assertEqual(order, ['hardware', 'initialize', 'loop', 'shutdown'])
        self.assertEqual(gp.task_dict['status'], 'idle')

    def test_run_reuses_an_explicitly_initialized_model(self):
        gp = self.create()
        gp.initialize()
        model = gp.my_ae
        with patch.object(gp, 'gpcam_init_ae') as prepare, \
                patch.object(gp, 'gp_hardware_initialization', return_value=True), \
                patch.object(gp, 'gpcam_optimization_loop', return_value=True), \
                patch.object(gp, 'gp_hardware_shutdown', return_value=True):
            self.assertTrue(gp.run())
        prepare.assert_not_called()
        self.assertIs(gp.my_ae, model)

    def test_run_does_not_retry_an_incomplete_loop_return(self):
        """
        Verify each invocation dispatches once even if the optimizer returns False without a control flag.

        :return: no return value
        """
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.create(optimizer=optimizer)
                selected = ('gpcam' if optimizer == 'gpcam' else 'gridsearch') + '_optimization_loop'
                other = ('gridsearch' if optimizer == 'gpcam' else 'gpcam') + '_optimization_loop'
                with patch.object(gp, selected, side_effect=[False, AssertionError('must not retry')]) as loop, \
                        patch.object(gp, other) as other_loop, \
                        patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
                    self.assertTrue(gp.run())
                loop.assert_called_once_with()
                other_loop.assert_not_called()
                shutdown.assert_called_once_with()
                self.assertFalse(gp._hardware_prepared)
                self.assertFalse(gp.task_dict['paused'])
                self.assertFalse(gp.task_dict['cancelled'])
                self.assertEqual(gp.task_dict['status'], 'idle')

    def test_paused_run_returns_before_explicit_resume_and_next_dispatch(self):
        """
        Verify serialized pause/resume requires a second run call and retains the prepared model and hardware.

        :return: no return value
        """
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.create(optimizer=optimizer)
                selected = ('gpcam' if optimizer == 'gpcam' else 'gridsearch') + '_optimization_loop'
                dispatches = []

                def loop():
                    """
                    Pause the first dispatch and finish only on the next explicit invocation.

                    :return: (bool) False when pausing, True on the second dispatch.
                    """
                    self.assertEqual(gp.task_dict['status'], 'running')
                    dispatches.append(gp.my_ae)
                    if len(dispatches) == 1:
                        gp.task_dict['paused'] = True
                        return False
                    return True

                with patch.object(gp, selected, side_effect=loop) as operation, \
                        patch.object(gp, 'gp_hardware_initialization', return_value=True) as hardware, \
                        patch.object(gp, 'gpcam_init_ae', wraps=gp.gpcam_init_ae) as build, \
                        patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
                    self.assertTrue(gp.run())
                    model = gp.my_ae
                    operation.assert_called_once_with()
                    shutdown.assert_not_called()
                    self.assertTrue(gp._hardware_prepared)
                    self.assertEqual(gp.task_dict['status'], 'paused')

                    gp.prepare_resume()

                    operation.assert_called_once_with()
                    self.assertEqual(gp.task_dict['status'], 'ready')
                    self.assertIs(gp.my_ae, model)
                    self.assertTrue(gp.run())
                    self.assertEqual(operation.call_count, 2)
                    hardware.assert_called_once_with()
                    shutdown.assert_called_once_with()
                    if optimizer == 'gpcam':
                        build.assert_called_once_with()
                    else:
                        build.assert_not_called()
                self.assertIs(dispatches[0], dispatches[1])
                self.assertFalse(gp._hardware_prepared)
                self.assertEqual(gp.task_dict['status'], 'idle')

    def test_cancelled_loop_exit_shuts_down_without_restarting(self):
        """
        Verify cancellation during a dispatch preserves control flags and normal shutdown behavior.

        :return: no return value
        """
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = self.create(optimizer=optimizer)
                selected = ('gpcam' if optimizer == 'gpcam' else 'gridsearch') + '_optimization_loop'

                def cancel():
                    """
                    Simulate cancellation being observed by the selected optimizer.

                    :return: (bool) False because the requested iterations were interrupted.
                    """
                    gp.task_dict['cancelled'] = True
                    return False

                with patch.object(gp, selected, side_effect=cancel) as loop, \
                        patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
                    self.assertTrue(gp.run())
                loop.assert_called_once_with()
                shutdown.assert_called_once_with()
                self.assertTrue(gp.task_dict['cancelled'])
                self.assertFalse(gp.task_dict['paused'])
                self.assertFalse(gp._hardware_prepared)
                self.assertEqual(gp.task_dict['status'], 'idle')

    def test_unsupported_optimizer_fails_before_startup_or_dispatch(self):
        """
        Verify invalid optimizer selection cannot fall through to successful shutdown after removing retry dispatch.

        :return: no return value
        """
        gp = self.create(optimizer='unsupported')
        with patch.object(gp, 'prepare_start') as prepare, \
                patch.object(gp, 'gpcam_optimization_loop') as gp_loop, \
                patch.object(gp, 'gridsearch_optimization_loop') as grid_loop, \
                patch.object(gp, 'gp_hardware_shutdown') as shutdown:
            self.assertFalse(gp.run())
        for operation in (prepare, gp_loop, grid_loop, shutdown):
            operation.assert_not_called()
        self.assertFalse(gp._hardware_prepared)
        self.assertEqual(gp.task_dict['status'], 'failure - optimization method not implemented')

    def test_explicit_resume_retains_model_and_pending_state_without_hardware_restart(self):
        """
        Verify explicit preparation restores model data and execution retains prepared hardware.

        :return: no return value
        """
        gp = self.create()
        gp.initialize()
        gp.gpcam_replace_dataset([SEED])
        gp.register_trial([.5], trial_id='pending')
        gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
        gp.gpcam_phantom_tell([[.5]])
        gp.gp_iteration = 2
        model, queue = gp.my_ae, gp.measurement_results_queue
        gp._hardware_prepared = True
        gp.task_dict['paused'] = True
        gp.prepare_resume()
        with patch.object(gp, 'gp_hardware_initialization') as hardware, \
                patch.object(gp, 'gpcam_optimization_loop', return_value=True), \
                patch.object(gp, 'gp_hardware_shutdown', return_value=True):
            self.assertTrue(gp.run())
        hardware.assert_not_called()
        self.assertIs(gp.my_ae, model)
        self.assertIs(gp.measurement_results_queue, queue)
        np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5]])
        self.assertEqual(gp.gp_iteration, 2)

    def test_run_model_failure_propagates_at_existing_lifecycle_boundary(self):
        gp = self.create()
        with patch.object(gp, 'gp_hardware_initialization', return_value=True) as hardware, \
                patch.object(gp, 'gpcam_init_ae', side_effect=RuntimeError('model failed')), \
                patch.object(gp, 'gpcam_optimization_loop') as loop, \
                patch.object(gp, 'gp_hardware_shutdown') as shutdown:
            with self.assertRaisesRegex(RuntimeError, 'model failed'):
                gp.run()
        hardware.assert_called_once_with()
        loop.assert_not_called()
        shutdown.assert_not_called()  # Broader hardware failure cleanup remains deferred.
        self.assertFalse(gp._initialized)
        self.assertEqual(gp.task_dict['status'], 'running')

    def test_failed_initialization_can_retry_without_duplicate_placeholders(self):
        gp = self.create(gpcam_init_dataset_size=1)
        gp.gpcam_init_ae()
        gp.gpcam_replace_dataset([SEED])
        gp.register_trial([.5], trial_id='pending')
        with patch.object(gp, 'gpcam_phantom_tell', side_effect=RuntimeError('restore failed')):
            with self.assertRaisesRegex(RuntimeError, 'restore failed'):
                gp.initialize()
        self.assertFalse(gp._initialized)

        gp.initialize()

        self.assertTrue(gp._initialized)
        self.assertEqual(gp.gp_iteration, 2)
        np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5]])

    def test_grid_initialization_has_no_gp_and_run_keeps_grid_path(self):
        gp = self.create(optimizer='grid')
        with patch('pse.gp.GPOptimizer') as model, \
                patch.object(gp, 'gp_hardware_initialization', return_value=True), \
                patch.object(gp, 'gridsearch_optimization_loop', return_value=True) as loop, \
                patch.object(gp, 'gp_hardware_shutdown', return_value=True):
            gp.initialize()
            self.assertTrue(gp.run())
        model.assert_not_called()
        loop.assert_called_once_with()
        self.assertIsNone(gp.my_ae)
        self.assertTrue(gp._initialized)

    def test_point_service_builds_model_once(self):
        gp = self.create(broker.PSEPointService)
        with patch.object(gp, 'gpcam_init_ae', wraps=gp.gpcam_init_ae) as build:
            gp.initialize()
            model = gp.my_ae
            gp.initialize()
        build.assert_called_once_with()
        self.assertTrue(gp._initialized)
        self.assertIs(gp.my_ae, model)
        self.assertEqual(gp.feasible_point_count, 3)

    def test_point_service_validates_candidates_before_model_phase(self):
        gp = self.create(broker.PSEPointService,
                         constraints=[{'terms': {'x': 1.}, 'op': '<=', 'rhs': -1.}])
        with patch('pse.gp.GPOptimizer') as model:
            with self.assertRaisesRegex(ValueError, 'No feasible candidate points'):
                gp.initialize()
        model.assert_not_called()
        self.assertFalse(gp._initialized)
        self.assertIsNone(gp.my_ae)

    def test_http_resume_retains_model_until_separate_run_request(self):
        """
        Verify resume creates no worker and a later run reuses the prepared model and hardware.

        :return: no return value
        """
        directory = self.directory()
        server = GpServer()
        client = server.app.test_client()
        data = {'exp_par': PARAMETERS, 'storage_path': directory, 'restart': False}
        models = []

        def loop(gp):
            self.assertTrue(gp._initialized)
            self.assertIsNotNone(gp.my_ae)
            models.append(gp.my_ae)
            if len(models) == 1:
                gp.task_dict['paused'] = True
            return True

        with patch.object(Gp, 'gp_hardware_initialization', return_value=True) as hardware, \
                patch.object(Gp, 'gpcam_optimization_loop', autospec=True, side_effect=loop), \
                patch.object(Gp, 'gp_hardware_shutdown', return_value=True):
            self.assertEqual(client.post('/start_pse', json=data).text, 'PSE started')
            server.p.join(timeout=5)
            self.assertFalse(server.p.is_alive())
            gp = server.gpo
            self.assertEqual(client.get('/pause_pse').text, 'PSE paused')
            self.assertEqual(client.post('/resume_pse', json={}).text, 'PSE resumed')
            self.assertIsNone(server.p)
            self.assertEqual(len(models), 1)
            self.assertEqual(client.post('/run_pse', json={}).text, 'PSE loop started')
            server.p.join(timeout=5)
            self.assertFalse(server.p.is_alive())

        self.assertIs(server.gpo, gp)
        self.assertEqual(len(models), 2)
        self.assertIs(models[0], models[1])
        hardware.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
