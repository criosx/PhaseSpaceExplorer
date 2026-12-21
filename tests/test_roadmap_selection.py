"""Passive selection delegates to core while retaining reservation and broker boundaries."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

import numpy as np
import pandas as pd

from pse.gp import Gp
from roadmap_test_support import load_broker_worker


broker = load_broker_worker()
PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestRoadmapSelection(unittest.TestCase):
    def make_service(self, optimizer='grid', miniter=2, acq_func='variance'):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        service = broker.PSEPointService(
            exp_par=PARAMETERS, storage_path=directory.name, restart=False,
            optimizer=optimizer, miniter=miniter, gpcam_init_dataset_size=2, acq_func=acq_func,
        )
        service.initialize()
        service.plot_results = Mock()
        service.gpcam_train = Mock()
        service.gpcam_refresh_outputs = Mock()
        return service

    @staticmethod
    def seed_gp(service):
        service.gpcam_replace_dataset([
            dict(trial_id='a', parameters={'x': 0.}, value=1., variance=.1),
            dict(trial_id='b', parameters={'x': .5}, value=2., variance=.1),
        ])
        service._acquisition_ready = True

    def test_below_quota_restart_replay_cancel_and_replacement_skip_phantoms(self):
        """
        Preserve pending work across passive recovery without premature predictions.

        :return: no return value
        """
        service = self.make_service('gpcam')
        data = [dict(trial_id='real', parameters={'x': 0.}, value=1., variance=.1)]
        service.gpcam_replace_dataset(data)
        service.results_io()
        service.register_trial([.5], trial_id='pending')
        service.trials_in_flight_save_to_file()
        restarted = broker.PSEPointService(
            exp_par=PARAMETERS, storage_path=service.spath, restart=True,
            gpcam_init_dataset_size=2,
        )
        with patch.object(restarted, 'gpcam_phantom_tell', wraps=restarted.gpcam_phantom_tell) as pending, \
                patch('pse.gp.GPOptimizer.posterior_mean') as mean, \
                patch('pse.gp.GPOptimizer.posterior_covariance') as covariance, \
                patch.object(restarted, 'gpcam_train') as train:
            restarted.initialize()
            restarted.initialize()
            with patch('numpy.random.randint', return_value=2):
                new_id, params, context = restarted.request_point()
            self.assertEqual(params, {'x': 1.})
            self.assertIsNone(context['uncertainty_at_suggestion'])
            restarted.notify_in_flight('pending', {'x': .5})
            restarted.cancel_trial(new_id)
            restarted.replace_data_and_retrain(data)
            self.assertEqual(pending.call_count, 4)
            mean.assert_not_called()
            covariance.assert_not_called()
            train.assert_not_called()
        self.assertEqual(list(restarted._in_flight), ['pending'])
        self.assertEqual(restarted.gpCAMstream['trial_id'].tolist(), ['real'])
        np.testing.assert_array_equal(restarted.my_ae.x_data, [[0.]])
        saved = pd.read_pickle(Path(restarted.spath) / 'results/current_iterations.pkl')
        self.assertEqual(saved['trial_id'].tolist(), ['pending'])

    def test_initial_requests_delegate_to_phantom_guard_without_predictions(self):
        for real_count in (0, 1):
            with self.subTest(real_count=real_count):
                service = self.make_service('gpcam')
                if real_count:
                    service.gpcam_replace_dataset([
                        dict(trial_id='real', parameters={'x': 0.}, value=1., variance=.1)])
                with patch.object(service, 'gpcam_phantom_tell',
                                  wraps=service.gpcam_phantom_tell) as phantom, \
                        patch.object(service, 'gpcam_posterior_variance') as variance, \
                        patch.object(service.my_ae, 'posterior_mean') as mean, \
                        patch.object(service.my_ae, 'posterior_covariance') as covariance, \
                        patch.object(service.my_ae, 'tell') as tell, \
                        patch('numpy.random.randint', return_value=2):
                    trial, parameters, context = service.request_point()
                phantom.assert_called_once()
                np.testing.assert_array_equal(phantom.call_args.args[0], [1.])
                variance.assert_not_called()
                mean.assert_not_called()
                covariance.assert_not_called()
                tell.assert_not_called()
                service.gpcam_train.assert_not_called()
                self.assertEqual(parameters, {'x': 1.})
                self.assertIsNone(context['uncertainty_at_suggestion'])
                self.assertEqual(context['training_set_size'], real_count)
                self.assertIn(trial, service._in_flight)
                snapshot = pd.read_pickle(Path(service.spath) / 'results/current_iterations.pkl')
                self.assertIn(trial, snapshot['trial_id'].tolist())

    def test_selection_registration_and_persistence_remain_inside_lock(self):
        service = self.make_service()
        self.assertIs(type(service).ask_points, Gp.ask_points)
        events = []
        originals = {name: getattr(service, name) for name in
                     ('ask_points', 'register_trial', 'trials_in_flight_save_to_file')}

        def locked(name):
            def operation(*args, **kwargs):
                self.assertTrue(service._lock.locked())
                events.append(name)
                return originals[name](*args, **kwargs)
            return operation

        with patch.object(service, 'ask_points', side_effect=locked('ask_points')) as ask, \
                patch.object(service, 'register_trial', side_effect=locked('register_trial')), \
                patch.object(service, 'trials_in_flight_save_to_file',
                             side_effect=locked('trials_in_flight_save_to_file')):
            trial, parameters, context = service.request_point()
        self.assertEqual(events, ['ask_points', 'register_trial', 'trials_in_flight_save_to_file'])
        ask.assert_called_once_with(n=1, bounds=None)
        self.assertEqual(parameters, {'x': 0.})
        self.assertEqual(service._grid_cursor, 1)
        self.assertEqual(context, dict(acq_func='variance', training_set_size=0,
                                       uncertainty_at_suggestion=None))
        snapshot = pd.read_pickle(Path(service.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), [trial])
        self.assertEqual(snapshot['x'].tolist(), [0.])
        service.gpcam_train.assert_not_called()

    def test_grid_readiness_guard_skips_uncertainty_even_with_retained_gp_state(self):
        service = self.make_service('grid')
        service.my_ae = Mock()
        service._acquisition_ready = True
        service.gpCAMstream = pd.DataFrame([{'trial_id': 'a'}, {'trial_id': 'b'}])
        with patch.object(service, 'gpcam_posterior_variance') as variance:
            trial, parameters, context = service.request_point()
        self.assertFalse(service.gpcam_is_acquisition_ready())
        variance.assert_not_called()
        service.my_ae.posterior_covariance.assert_not_called()
        self.assertEqual(parameters, {'x': 0.})
        self.assertEqual(context['training_set_size'], 0)
        self.assertIsNone(context['uncertainty_at_suggestion'])
        self.assertIn(trial, service._in_flight)
        self.assertEqual(service._grid_cursor, 1)
        snapshot = pd.read_pickle(Path(service.spath) / 'results/current_iterations.pkl')
        self.assertEqual(snapshot['trial_id'].tolist(), [trial])

    def test_request_context_preserves_configured_acquisition_name(self):
        for optimizer in ('grid', 'gpcam'):
            for name in ('variance', 'variance_target', 'unregistered_acquisition'):
                with self.subTest(optimizer=optimizer, name=name):
                    service = self.make_service(optimizer, acq_func=name)
                    trial, _, context = service.request_point()
                    self.assertEqual(service._acq_func_name, name)
                    self.assertEqual(context['acq_func'], name)
                    self.assertIn(trial, service._in_flight)

    def test_concurrent_grid_requests_reserve_distinct_cells(self):
        service = self.make_service()
        start = threading.Barrier(3)

        def request():
            start.wait(timeout=5)
            return service.request_point()

        with ThreadPoolExecutor(max_workers=2) as executor:
            requests = [executor.submit(request) for _ in range(2)]
            start.wait(timeout=5)
            results = [future.result(timeout=5) for future in requests]
        self.assertEqual({parameters['x'] for _, parameters, _ in results}, {0., .5})
        self.assertEqual(len({trial for trial, _, _ in results}), 2)
        self.assertEqual(len(service._in_flight), 2)
        self.assertEqual(service._grid_cursor, 2)
        snapshot = pd.read_pickle(Path(service.spath) / 'results/current_iterations.pkl')
        self.assertEqual(set(snapshot['trial_id']), set(service._in_flight))

    def test_shared_grid_priority_precedes_cursor_and_skips_pending(self):
        service = self.make_service(miniter=3)
        service.results[:] = [1., np.nan, 1.]
        service.n_iter[:] = [2, 0, 1]
        service.gp_iteration = 1000
        _, first, _ = service.request_point()
        _, second, _ = service.request_point()
        self.assertEqual(first, {'x': .5})
        self.assertEqual(second, {'x': 1.})
        self.assertEqual(service._grid_cursor, 2)
        self.assertEqual(service.gp_iteration, 1000)

    def test_grid_requires_miniter_across_entire_grid_before_completion(self):
        service = self.make_service()
        positions = []
        for _ in range(6):
            trial, parameters, _ = service.request_point()
            positions.append(parameters['x'])
            service.submit_result(trial, 1., .1)
        self.assertEqual(positions, [0., .5, 1., 0., .5, 1.])
        np.testing.assert_array_equal(service.n_iter, [2, 2, 2])
        self.assertIsNone(service.request_point())

    def test_empty_selections_preserve_cursor_registry_and_saved_snapshot(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                service = self.make_service()
                if complete:
                    service.results.fill(1.)
                    service.n_iter.fill(2)
                else:
                    for value in service.axes[0]:
                        service.register_trial([value])
                service._grid_cursor = 23
                service.trials_in_flight_save_to_file()
                filename = Path(service.spath) / 'results/current_iterations.pkl'
                before = filename.read_bytes()
                pending = dict(service._in_flight)
                with patch.object(service, 'register_trial') as register, \
                        patch.object(service, 'trials_in_flight_save_to_file') as save:
                    self.assertIsNone(service.request_point())
                self.assertEqual(service._grid_cursor, 23)
                self.assertEqual(service._in_flight, pending)
                self.assertEqual(filename.read_bytes(), before)
                register.assert_not_called()
                save.assert_not_called()

    def test_selection_failure_has_no_reservation_or_persistence_effects(self):
        service = self.make_service()
        service._grid_cursor = 9
        with patch.object(service, 'ask_points', side_effect=ValueError('selection failed')), \
                patch.object(service, 'register_trial') as register, \
                patch.object(service, 'trials_in_flight_save_to_file') as save:
            with self.assertRaisesRegex(ValueError, 'selection failed'):
                service.request_point()
        self.assertEqual(service._grid_cursor, 9)
        self.assertEqual(service._in_flight, {})
        register.assert_not_called()
        save.assert_not_called()

    def test_core_reservation_delegation_keeps_adapter_lock_and_bounds(self):
        service = self.make_service('gpcam')
        core_request = Gp.request_point

        def request(instance, *args, **kwargs):
            self.assertIs(instance, service)
            self.assertTrue(service._lock.locked())
            self.assertEqual(kwargs, {'bounds': [(0., 1.)]})
            return core_request(instance, *args, **kwargs)

        with patch.object(Gp, 'request_point', autospec=True, side_effect=request) as delegated:
            trial, parameters, _ = service.request_point()
        delegated.assert_called_once()
        self.assertEqual(set(parameters), {'x'})
        self.assertIn(trial, service._in_flight)

    def test_request_bounds_argument_preserves_configured_and_discrete_policies(self):
        for mode in ('continuous', 'discrete', 'grid'):
            for call_form in ('omitted', 'positional', 'keyword'):
                with self.subTest(mode=mode, call_form=call_form):
                    service = self.make_service('grid' if mode == 'grid' else 'gpcam')
                    if mode != 'grid':
                        self.seed_gp(service)
                        service.my_ae.ask = Mock(return_value={'x': [[1.]]})
                        if mode == 'discrete':
                            service.gp_discrete_points = [np.array([0.]), np.array([.5]), np.array([1.])]
                    caller_bounds = [(-3., 4.)]
                    core_request = Gp.request_point
                    with patch.object(Gp, 'request_point', autospec=True, side_effect=core_request) as request:
                        if call_form == 'omitted':
                            trial, parameters, _ = service.request_point()
                        elif call_form == 'positional':
                            trial, parameters, _ = service.request_point(caller_bounds)
                        else:
                            trial, parameters, _ = service.request_point(bounds=caller_bounds)
                    request.assert_called_once()
                    self.assertEqual(request.call_args.kwargs,
                                     {'bounds': [(0., 1.)] if mode == 'continuous' else None})
                    if mode == 'continuous':
                        np.testing.assert_array_equal(service.my_ae.ask.call_args.kwargs['input_set'], [[0., 1.]])
                    elif mode == 'discrete':
                        self.assertIs(service.my_ae.ask.call_args.kwargs['input_set'], service.gp_discrete_points)
                    self.assertIn(trial, service._in_flight)
                    self.assertEqual(parameters, {'x': 0. if mode == 'grid' else 1.})

    def test_parameter_conversion_failure_retains_saved_reservation_and_cursor(self):
        for optimizer in ('gpcam', 'grid'):
            with self.subTest(optimizer=optimizer):
                service = self.make_service(optimizer)
                if optimizer == 'gpcam':
                    self.seed_gp(service)
                    service.my_ae.ask = Mock(return_value={'x': [[.75]]})
                    service.my_ae.posterior_covariance = Mock()
                with patch.object(broker, 'float', side_effect=ValueError('bad parameter'), create=True), \
                        patch.object(service, 'gpcam_phantom_tell', wraps=service.gpcam_phantom_tell) as phantom, \
                        patch.object(service, 'trials_in_flight_save_to_file',
                                     wraps=service.trials_in_flight_save_to_file) as save, \
                        patch.object(broker.logger, 'info') as log:
                    with self.assertRaisesRegex(ValueError, 'bad parameter'):
                        service.request_point()
                self.assertEqual(phantom.call_count, int(optimizer == 'gpcam'))
                save.assert_called_once_with()
                self.assertEqual(len(service._in_flight), 1)
                self.assertEqual(service._grid_cursor, int(optimizer == 'grid'))
                trial = next(iter(service._in_flight))
                snapshot = pd.read_pickle(Path(service.spath) / 'results/current_iterations.pkl')
                self.assertEqual(snapshot['trial_id'].tolist(), [trial])
                self.assertEqual(snapshot['x'].tolist(),
                                 service._in_flight[trial].position.tolist())
                if optimizer == 'gpcam':
                    service.my_ae.posterior_covariance.assert_not_called()
                log.assert_not_called()

    def test_save_failure_keeps_registered_trial_and_cursor_progress(self):
        service = self.make_service()
        with patch.object(service, 'trials_in_flight_save_to_file', side_effect=OSError('save failed')):
            with self.assertRaisesRegex(OSError, 'save failed'):
                service.request_point()
        self.assertEqual(len(service._in_flight), 1)
        self.assertEqual(service._grid_cursor, 1)

    def test_empty_gp_acquisition_is_reported_without_reserving_a_trial(self):
        service = self.make_service(optimizer='gpcam')
        self.seed_gp(service)
        with patch.object(service, 'ask_points', return_value={'x': []}), \
                patch.object(service, 'register_trial') as register, \
                patch.object(service, 'gpcam_phantom_tell') as phantom, \
                patch.object(service, 'trials_in_flight_save_to_file') as save:
            self.assertIsNone(service.request_point())
        register.assert_not_called()
        phantom.assert_not_called()
        save.assert_not_called()

    def test_acquisition_keeps_bounds_placeholder_and_context_order_without_training(self):
        service = self.make_service(optimizer='gpcam')
        self.seed_gp(service)
        service.register_trial([.25], trial_id='pending')
        service.my_ae.ask = Mock(return_value={'x': [[.75]]})
        service.my_ae.posterior_covariance = Mock(return_value={'v(x)': [.04]})
        events = Mock()

        def convert(value):
            self.assertTrue(service._lock.locked())
            events.convert()
            return float(value)

        with patch.object(broker, 'float', side_effect=convert, create=True), \
                patch.object(service, 'gpcam_posterior_variance',
                             wraps=service.gpcam_posterior_variance) as variance, \
                patch.object(service, 'ask_points', wraps=service.ask_points) as ask, \
                patch.object(service, 'gpcam_phantom_tell', wraps=service.gpcam_phantom_tell) as phantom, \
                patch.object(service, 'register_trial', wraps=service.register_trial) as register, \
                patch.object(service, 'trials_in_flight_save_to_file',
                             wraps=service.trials_in_flight_save_to_file) as save:
            for name, operation in [('ask', ask), ('phantom', phantom), ('register', register), ('save', save),
                                    ('uncertainty', service.my_ae.posterior_covariance)]:
                events.attach_mock(operation, name)
            trial, parameters, context = service.request_point()
        self.assertEqual([event[0] for event in events.mock_calls],
                         ['ask', 'phantom', 'register', 'save', 'convert', 'uncertainty', 'convert'])
        self.assertEqual(ask.call_args, call(n=1, bounds=[(0., 1.)]))
        variance.assert_called_once()
        np.testing.assert_array_equal(variance.call_args.args[0], [.75])
        self.assertEqual(variance.call_args.kwargs, {})
        self.assertEqual(service.my_ae.posterior_covariance.call_args.kwargs, {'variance_only': True})
        self.assertEqual(parameters, {'x': .75})
        self.assertEqual(context, dict(acq_func='variance', training_set_size=2,
                                       uncertainty_at_suggestion=.04))
        self.assertEqual(len(service._in_flight), 2)
        np.testing.assert_array_equal(service._in_flight[trial].position, [.75])
        service.gpcam_train.assert_not_called()
        self.assertTrue(service.gpcam_is_acquisition_ready())

    def test_uncertainty_helper_failure_preserves_saved_reservation_and_none_context(self):
        service = self.make_service('gpcam')
        self.seed_gp(service)
        service.my_ae.ask = Mock(return_value={'x': [[.75]]})

        def variance(points):
            self.assertTrue(service._lock.locked())
            snapshot = pd.read_pickle(Path(service.spath) / 'results/current_iterations.pkl')
            self.assertEqual(set(snapshot['trial_id']), set(service._in_flight))
            raise RuntimeError('variance failed')

        with patch.object(service, 'gpcam_posterior_variance', side_effect=variance) as prediction:
            trial, parameters, context = service.request_point()
        prediction.assert_called_once()
        np.testing.assert_array_equal(prediction.call_args.args[0], [.75])
        self.assertEqual(parameters, {'x': .75})
        self.assertEqual(context, dict(acq_func='variance', training_set_size=len(service.gpCAMstream),
                                       uncertainty_at_suggestion=None))
        self.assertIn(trial, service._in_flight)
        service.gpcam_train.assert_not_called()



class TestBrokerUnavailableSelection(unittest.IsolatedAsyncioTestCase):
    async def test_no_suggestion_event_for_blocked_or_completed_grid(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                worker = broker.PSEBrokerWorker()
                service = Mock()
                service._paused = False
                service.request_point.return_value = None
                service._in_flight = {} if complete else {'pending': object()}
                worker.set_service = Mock()
                worker._handle_stop_campaign = AsyncMock()
                worker._service = service
                worker._emit = AsyncMock()
                with patch.object(broker.logger, 'exception') as unexpected, \
                        patch.object(broker.logger, 'info') as info:
                    await worker._handle_request_point({'campaign_id': 'study', 'channel': 2})
                service.request_point.assert_called_once_with()
                worker._emit.assert_not_awaited()
                unexpected.assert_not_called()
                info.assert_called_once()
                self.assertIs(worker._service, service)
                worker.set_service.assert_not_called()
                worker._handle_stop_campaign.assert_not_awaited()
                service.gp_hardware_shutdown.assert_not_called()

    async def test_pending_result_is_accepted_without_automatic_retry_then_explicit_request_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            service = broker.PSEPointService(
                exp_par=PARAMETERS, storage_path=directory, restart=False,
                optimizer='grid', miniter=2,
            )
            service.initialize()
            service.plot_results = Mock()
            trials = [service.request_point()[0] for _ in range(3)]
            worker = broker.PSEBrokerWorker()
            worker._service = service
            worker._emit = AsyncMock()
            worker.set_service = Mock()
            with patch.object(service, 'request_point', wraps=service.request_point) as request:
                await worker._handle_request_point({'campaign_id': 'study', 'channel': 2})
                self.assertEqual(request.call_count, 1)
                worker._emit.assert_not_awaited()
                await worker._handle_submit_result({'trial_id': trials[0], 'value': 1., 'variance': .1})
                # The result frees a cell still below miniter, but only a new
                # explicit command should request and publish its next trial.
                self.assertEqual(request.call_count, 1)
                worker._emit.assert_not_awaited()
                await worker._handle_request_point({'campaign_id': 'study', 'channel': 2})
                self.assertEqual(request.call_count, 2)
            self.assertIs(worker._service, service)
            worker.set_service.assert_not_called()
            worker._emit.assert_awaited_once()
            payload = worker._emit.call_args.args[1]
            self.assertEqual(payload['parameters'], {'x': 0.})
            self.assertEqual(payload['campaign_id'], 'study')
            self.assertEqual(payload['channel'], 2)
            self.assertIn(payload['trial_id'], service._in_flight)


if __name__ == '__main__':
    unittest.main()
