"""Inherited ready-instance factory and retained-object resume preparation."""

import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from pse.gp import Gp
from pse.gp_server import GpServer
from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]
SEED = {'trial_id': 'seed', 'parameters': {'x': 0.}, 'value': 3., 'variance': .1}


class FactoryFixtures:
    def kwargs(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return dict(exp_par=PARAMETERS, storage_path=directory.name, restart=False)


class TestFactoryResume(FactoryFixtures, unittest.TestCase):
    def test_inherited_factory_finishes_subclass_construction_before_hardware_and_model(self):
        order = []

        class CustomGp(Gp):
            def __init__(self, custom, **kwargs):
                super().__init__(**kwargs)
                self.custom = custom
                order.append('constructed')

            def gp_hardware_initialization(self):
                self.custom.append('hardware')
                order.append('hardware')
                return True

            def initialize(self):
                order.append('model')
                super().initialize()

        custom = []
        gp = CustomGp.create_initialized(custom=custom, **self.kwargs())

        self.assertIsInstance(gp, CustomGp)
        self.assertIs(gp.custom, custom)
        self.assertEqual(custom, ['hardware'])
        self.assertEqual(order, ['constructed', 'hardware', 'model'])
        self.assertTrue(gp._initialized)
        self.assertTrue(gp._hardware_prepared)
        self.assertIsNone(gp.my_ae.x_data)  # Ready does not imply conditioned on data.

    def test_factory_prepared_run_does_not_repeat_hardware_or_model_initialization(self):
        with patch.object(Gp, 'gp_hardware_initialization', return_value=True) as hardware:
            gp = Gp.create_initialized(**self.kwargs())
            model = gp.my_ae
            with patch.object(gp, 'gpcam_init_ae') as prepare_model, \
                    patch.object(gp, 'gpcam_optimization_loop', return_value=True), \
                    patch.object(gp, 'gp_hardware_shutdown', return_value=True):
                self.assertTrue(gp.run())
        hardware.assert_called_once_with()
        prepare_model.assert_not_called()
        self.assertIs(gp.my_ae, model)
        self.assertFalse(gp._hardware_prepared)

    def test_passive_factory_uses_inherited_readiness_and_subclass_initialize(self):
        self.assertNotIn('create_initialized', broker.PSEPointService.__dict__)
        self.assertIs(broker.PSEPointService.prepare_start, Gp.prepare_start)
        self.assertIs(broker.PSEPointService.gp_hardware_initialization, Gp.gp_hardware_initialization)
        service = broker.PSEPointService.create_initialized(campaign_id='campaign', **self.kwargs())
        self.assertTrue(service._initialized)
        # The default core hook treats externally managed hardware as ready.
        self.assertTrue(service._hardware_prepared)
        self.assertEqual(service._campaign_id, 'campaign')
        self.assertEqual(service.feasible_point_count, 3)
        self.assertIsNone(service.my_ae.x_data)
        # Initial sampling remains valid before any tell(), even through a factory.
        trial_id, _, context = service.request_point()
        self.assertIn(trial_id, service._in_flight)
        self.assertEqual(context['training_set_size'], 0)
        self.assertIsNone(service.my_ae.x_data)

    def test_grid_factory_has_hardware_but_no_gp_model(self):
        with patch.object(Gp, 'gp_hardware_initialization', return_value=True) as hardware:
            gp = Gp.create_initialized(optimizer='grid', **self.kwargs())
        hardware.assert_called_once_with()
        self.assertTrue(gp._initialized)
        self.assertIsNone(gp.my_ae)

    def test_factory_hardware_failure_does_not_initialize_model(self):
        with patch.object(Gp, 'gp_hardware_initialization', return_value=False), \
                patch.object(Gp, 'initialize') as initialize, \
                patch.object(Gp, 'gp_hardware_shutdown') as shutdown:
            with self.assertRaisesRegex(RuntimeError, 'hardware initialization failed'):
                Gp.create_initialized(**self.kwargs())
        initialize.assert_not_called()
        shutdown.assert_not_called()

    def test_prepare_start_retries_failed_hardware_and_reuses_successful_preparation(self):
        """
        Verify failed hardware preparation can retry before reusing ready state.

        :return: no return value
        """
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                gp = Gp(optimizer=optimizer, **self.kwargs())
                with patch.object(gp, 'gp_hardware_initialization', side_effect=[False, True]) as hardware, \
                        patch.object(gp, 'initialize', wraps=gp.initialize) as initialize:
                    self.assertFalse(gp.prepare_start())
                    self.assertFalse(gp._hardware_prepared)
                    self.assertFalse(gp._initialized)
                    self.assertEqual(gp.task_dict['status'], 'failure - could not initialize hardware')
                    initialize.assert_not_called()

                    self.assertTrue(gp.prepare_start())
                    self.assertTrue(gp._hardware_prepared)
                    self.assertTrue(gp._initialized)
                    self.assertEqual(gp.task_dict['status'], 'ready')
                    model = gp.my_ae
                    self.assertTrue(gp.prepare_start())
                    self.assertIs(gp.my_ae, model)
                    self.assertEqual(gp.task_dict['status'], 'ready')
                    self.assertEqual(hardware.call_count, 2)

    def test_factory_model_failure_releases_successfully_prepared_hardware(self):
        with patch.object(Gp, 'gp_hardware_initialization', return_value=True), \
                patch.object(Gp, 'initialize', side_effect=ValueError('model failed')), \
                patch.object(Gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
            with self.assertRaisesRegex(ValueError, 'model failed'):
                Gp.create_initialized(**self.kwargs())
        shutdown.assert_called_once_with()

    def test_factory_cleanup_error_does_not_mask_model_error(self):
        with patch.object(Gp, 'gp_hardware_initialization', return_value=True), \
                patch.object(Gp, 'initialize', side_effect=ValueError('model failed')), \
                patch.object(Gp, 'gp_hardware_shutdown', side_effect=RuntimeError('cleanup failed')):
            with self.assertLogs('pse.gp', level='ERROR'):
                with self.assertRaisesRegex(ValueError, 'model failed'):
                    Gp.create_initialized(**self.kwargs())

    def test_prepared_resume_retains_object_registry_queue_hardware_and_subclass_state(self):
        """
        Verify explicit resume retains live state and ordinary execution reuses preparation.

        :return: no return value
        """
        class CustomGp(Gp):
            pass

        configuration = self.kwargs()
        with patch.object(CustomGp, 'gp_hardware_initialization', return_value=True) as hardware:
            gp = CustomGp.create_initialized(**configuration)
            gp.custom = object()
            custom = gp.custom
            gp.gpcam_replace_dataset([SEED])
            gp.results_io()
            trial_id = gp.register_trial([.5], itlabel='label')
            pending, queue, old_model = gp._in_flight[trial_id], gp.measurement_results_queue, gp.my_ae
            queue.put({'marker': 'retained'})

            gp.gpcam_init_dataset_size = len(gp.gpCAMstream)
            gp.gpcam_phantom_tell([[.5]])
            gp.task_dict['paused'] = True
            self.assertIsNone(gp.prepare_resume())
            model = gp.my_ae
            self.assertIsInstance(gp, CustomGp)
            self.assertIs(gp.custom, custom)
            self.assertIs(gp._in_flight[trial_id], pending)
            self.assertIs(gp.measurement_results_queue, queue)
            self.assertEqual(queue.get_nowait(), {'marker': 'retained'})
            self.assertTrue(gp._hardware_prepared)
            self.assertFalse(gp.task_dict['paused'])
            self.assertIs(model, old_model)
            self.assertEqual(gp.gpcam_iterations, 50)
            np.testing.assert_array_equal(model.x_data, [[0.], [.5]])

            with patch.object(gp, 'gpcam_init_ae', side_effect=AssertionError('resume already prepared')), \
                    patch.object(gp, 'gpcam_optimization_loop', return_value=True), \
                    patch.object(gp, 'gp_hardware_shutdown', return_value=True):
                self.assertTrue(gp.run())
            self.assertIs(gp.my_ae, model)
            self.assertFalse(gp.task_dict['paused'])
        hardware.assert_called_once_with()

    def test_passive_resume_preserves_acquisition_model_and_pending_placeholders(self):
        """
        Verify passive resume retains acquisition settings, data, and pending model state.

        :return: no return value
        """
        configuration = {**self.kwargs(), 'acq_func': 'variance_target'}
        service = broker.PSEPointService.create_initialized(**configuration)
        service.gpcam_replace_dataset([SEED])
        pending = service.register_trial([.5])
        service.gpcam_init_dataset_size = len(service.gpCAMstream)
        service.gpcam_phantom_tell([[.5]])
        model = service.my_ae
        service.task_dict['paused'] = True
        with patch.object(service, 'initialize', side_effect=AssertionError('must retain model')):
            service.prepare_resume()
        self.assertIs(service.my_ae, model)
        self.assertEqual(service._acq_func_name, 'variance_target')
        self.assertIs(service.acq_func, broker.ACQUISITION_FUNCTIONS['variance_target'])
        self.assertIn(pending, service._in_flight)
        np.testing.assert_array_equal(service.my_ae.x_data, [[0.], [.5]])

    def test_rejected_configuration_keeps_registrations_and_remains_paused(self):
        """
        Verify configuration cannot be supplied to paused-object resume.

        :return: no return value
        """
        gp = Gp(**self.kwargs())
        gp.initialize()
        trial_id = gp.register_trial([.5])
        queue = gp.measurement_results_queue
        gp.task_dict['paused'] = True
        with self.assertRaises(TypeError):
            gp.prepare_resume(gpcam_iterations=7)
        self.assertIn(trial_id, gp._in_flight)
        self.assertIs(gp.measurement_results_queue, queue)
        self.assertTrue(gp.task_dict['paused'])

    def test_core_server_resume_only_unpauses_and_keeps_model(self):
        """
        Verify server resume unpauses without launching execution or rebuilding the model.

        :return: no return value
        """
        configuration = self.kwargs()
        server = GpServer()
        gp = Gp(**configuration)
        gp.initialize()
        server.gpo = gp
        server.task_dict.update(cancelled=False, paused=True)
        prepare_resume = gp.prepare_resume
        with patch.object(gp, 'prepare_resume', wraps=prepare_resume) as prepare, \
                patch.object(gp, 'run', autospec=True) as run:
            response = server.app.test_client().post('/resume_pse', json={})
            self.assertIsNone(server.p)
        self.assertEqual(response.text, 'PSE resumed')
        prepare.assert_called_once_with()
        run.assert_not_called()
        self.assertFalse(gp.task_dict['paused'])

    def test_stopping_paused_server_clears_prepared_hardware_state(self):
        with patch.object(Gp, 'gp_hardware_initialization', return_value=True):
            gp = Gp.create_initialized(**self.kwargs())
        server = GpServer()
        server.gpo = gp
        server.task_dict.update(cancelled=False, paused=True)
        with patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
            self.assertEqual(server.stop_pse(), 'PSE stopped')
        shutdown.assert_called_once_with()
        self.assertFalse(gp._hardware_prepared)


class TestBrokerFactory(FactoryFixtures, unittest.IsolatedAsyncioTestCase):
    async def test_broker_offloads_construction_and_initialization_together(self):
        loop_thread = threading.get_ident()
        threads = []

        class ProbeService(broker.PSEPointService):
            def __init__(self, **kwargs):
                threads.append(('construct', threading.get_ident()))
                super().__init__(**kwargs)

            def initialize(self):
                threads.append(('initialize', threading.get_ident()))
                super().initialize()

        worker = broker.PSEBrokerWorker()
        worker._emit = AsyncMock()
        configuration = self.kwargs()
        with patch.object(broker, 'PSEPointService', ProbeService):
            await worker._handle_configure({
                'campaign_id': 'threaded', 'parameter_space': PARAMETERS,
                'storage_path': configuration['storage_path'], 'restart': False,
            })
        self.assertEqual([name for name, _ in threads], ['construct', 'initialize'])
        self.assertEqual(threads[0][1], threads[1][1])
        self.assertNotEqual(threads[0][1], loop_thread)
        self.assertTrue(worker._service._initialized)
        self.assertEqual(worker._service._campaign_id, 'threaded')
        worker._emit.assert_awaited_once()

    async def test_constructor_errors_are_handled_without_publishing_service(self):
        worker = broker.PSEBrokerWorker()
        worker._emit = AsyncMock()
        configuration = self.kwargs()
        with self.assertLogs(broker.logger, level='ERROR'):
            await worker._handle_configure({
                'campaign_id': 'invalid', 'parameter_space': [{**PARAMETERS[0], 'optimize': False}],
                'storage_path': configuration['storage_path'], 'restart': False,
            })
        self.assertIsNone(worker._service)
        worker._emit.assert_not_awaited()


if __name__ == '__main__':
    unittest.main()
