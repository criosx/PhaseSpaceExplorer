"""Shared selection operations retain each caller's sampling and ask policies."""

import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()


class TestGpCAMSampling(unittest.TestCase):
    def make_gp(self, cls=Gp, **kwargs):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.5, optimize=True)],
            storage_path=directory.name, restart=False, gpcam_init_dataset_size=3,
            **kwargs,
        )
        gp.task_dict.update(cancelled=False, paused=False)
        gp.my_ae = Mock()
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.75])}
        gp.my_ae.posterior_covariance.return_value = {'v(x)': np.array([.04])}
        gp.my_ae.ask.return_value = {'x': [np.array([.5])], 'extra': 'retained'}
        for name in ('gpcam_train', 'gpcam_prediction', 'results_io',
                     'iterations_inprogress_save_to_file'):
            setattr(gp, name, Mock())
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)
        return gp

    @staticmethod
    def seed(gp, positions):
        for index, position in enumerate(positions):
            gp.gpCAMstream.loc[index] = {
                'parameter names': ['x'], 'position': np.array([position]),
                'value': float(index), 'variance': .01,
                'mutual information': None, 'itlabel': index,
                'trial_id': str(index),
            }

    def test_sampler_avoids_supplied_positions_without_registering_or_copying(self):
        gp = self.make_gp()
        with patch('numpy.random.randint', side_effect=[0, 2, 1]) as draw:
            point = gp.gpcam_sample_initial_point(excluded_points=[[0.], [1.]])
        np.testing.assert_array_equal(point, [.5])
        self.assertTrue(np.shares_memory(point, gp.gp_evaluation_points))
        self.assertEqual(draw.call_count, 3)
        self.assertEqual(gp.gp_iteration, 0)
        self.assertEqual(gp._in_flight, {})
        gp.my_ae.ask.assert_not_called()
        gp.my_ae.tell.assert_not_called()

    def test_sampler_preserves_retry_limits_and_exhaustion_draws(self):
        gp = self.make_gp()
        pool = np.array([[0.], [1.]])
        with patch('numpy.random.randint', side_effect=[0] * 9 + [1]) as draw:
            point = gp.gpcam_sample_initial_point(pool, pool)
        self.assertEqual(draw.call_count, 10)
        np.testing.assert_array_equal(point, [1.])
        with patch('numpy.random.randint', side_effect=[0] * 20 + [1]) as draw:
            point = gp.gpcam_sample_initial_point(pool, pool, max_attempts=20,
                                                 resample_on_exhaustion=True)
        self.assertEqual(draw.call_count, 21)
        np.testing.assert_array_equal(point, [1.])

    def test_sampler_accepts_first_draw_when_no_points_are_excluded(self):
        gp = self.make_gp()
        for excluded in (None, [], np.empty((0, 1))):
            with self.subTest(excluded=excluded), patch('numpy.random.randint', return_value=2) as draw:
                np.testing.assert_array_equal(gp.gpcam_sample_initial_point(excluded_points=excluded), [1.])
                draw.assert_called_once_with(3)

    def test_ask_preserves_discrete_list_batch_size_and_full_result(self):
        gp = self.make_gp()
        gp.gp_discrete_points = [np.array([0.]), np.array([.5])]
        result = gp.gpcam_ask_points(n=3, bounds=[[-10., 10.]])
        self.assertIs(result, gp.my_ae.ask.return_value)
        args = gp.my_ae.ask.call_args.kwargs
        self.assertIs(args['input_set'], gp.gp_discrete_points)
        self.assertEqual(args['n'], 3)
        self.assertEqual(args['method'], 'global')
        self.assertIs(args['acquisition_function'], gp.acq_func)
        self.assertTrue(args['info'])
        self.assertEqual(gp.gp_iteration, 0)
        gp.my_ae.tell.assert_not_called()
        gp.gpcam_train.assert_not_called()

    def test_ask_continuous_bounds_default_to_axes_and_allow_explicit_override(self):
        gp = self.make_gp()
        gp.axes = [[.1, .5, .9]]
        gp.gpcam_ask_points()
        np.testing.assert_array_equal(gp.my_ae.ask.call_args.kwargs['input_set'], [[.1, .9]])
        gp.gpcam_ask_points(bounds=[[0., 1.]])
        np.testing.assert_array_equal(gp.my_ae.ask.call_args.kwargs['input_set'], [[0., 1.]])
        self.assertEqual(gp.my_ae.ask.call_args.kwargs['n'], 1)

    def test_shared_ask_with_real_gpcam_selects_only_discrete_candidates(self):
        gp = self.make_gp()
        gp.gpcam_init_ae()
        self.seed(gp, [0., .5, 1.])
        gp.gpcam_init_ae(just_gpcamstream=True)
        gp.gp_discrete_points = [np.array([.25]), np.array([.75])]
        result = gp.gpcam_ask_points()
        self.assertIn(float(result['x'][0][0]), (.25, .75))

    def run_until_one_dispatch(self, gp):
        def dispatch(point, iteration):
            gp.register_trial(point, itlabel=str(iteration))
            gp.task_dict['cancelled'] = True
        gp.work_on_iteration = Mock(side_effect=dispatch)
        with patch('pse.gp.GPOptimizer', return_value=gp.my_ae):
            gp.initialize()
            self.assertFalse(gp.gpcam_optimization_loop())
        return gp.work_on_iteration.call_args.args[0]

    def test_core_first_discrete_point_bypasses_random_sampling(self):
        gp = self.make_gp(gp_discrete_points=[[.75], [.25]])
        with patch('numpy.random.randint', side_effect=AssertionError('must use first discrete point')):
            point = self.run_until_one_dispatch(gp)
        self.assertIs(point, gp.gp_discrete_points[0])
        gp.my_ae.ask.assert_not_called()
        gp.my_ae.posterior_mean.assert_not_called()
        self.assertEqual(gp.gp_iteration, 1)

    def test_core_initial_sampling_excludes_completed_and_pending_positions(self):
        gp = self.make_gp(parallel_measurements=2)
        self.seed(gp, [0.])
        gp._in_flight = {'pending': PendingTrial(np.array([1.]), 'pending')}
        with patch('numpy.random.randint', side_effect=[0, 2, 1]) as draw:
            point = self.run_until_one_dispatch(gp)
        np.testing.assert_array_equal(point, [.5])
        self.assertEqual(draw.call_count, 3)
        gp.my_ae.ask.assert_not_called()

    def test_roadmap_initial_sampling_uses_feasible_pool_but_allows_completed_points(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        self.seed(gp, [0.])
        gp.gp_discrete_points = [np.array([0.]), np.array([.5])]
        gp._in_flight = {'pending': PendingTrial(np.array([.5]))}
        with patch('numpy.random.randint', side_effect=[1, 0]) as draw:
            trial, parameters, context = gp.request_point()
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(parameters, {'x': 0.})
        self.assertIn(trial, gp._in_flight)
        self.assertEqual(context['training_set_size'], 1)
        gp.my_ae.ask.assert_not_called()
        gp.my_ae.posterior_mean.assert_not_called()
        gp.iterations_inprogress_save_to_file.assert_called_once_with()

    def test_roadmap_exhausted_initial_pool_takes_extra_draw_without_phantom(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        gp.gp_discrete_points = [np.array([0.]), np.array([.5])]
        gp._in_flight = {'a': PendingTrial(np.array([0.])), 'b': PendingTrial(np.array([.5]))}
        with patch('numpy.random.randint', side_effect=[0] * 20 + [1]) as draw:
            trial, parameters, _ = gp.request_point()
        self.assertEqual(draw.call_count, 21)
        self.assertEqual(parameters, {'x': .5})
        self.assertIn(trial, gp._in_flight)
        self.assertEqual(len(gp._in_flight), 3)
        gp.my_ae.tell.assert_not_called()

    def test_roadmap_first_initial_point_remains_random_even_with_discrete_candidates(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        gp.gp_discrete_points = [np.array([0.]), np.array([.5])]
        with patch('numpy.random.randint', return_value=1):
            _, parameters, _ = gp.request_point()
        self.assertEqual(parameters, {'x': .5})

    def test_roadmap_acquisition_uses_configured_bounds_and_preserves_output_context(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        self.seed(gp, [0., .5, 1.])
        gp.axes = [[.1, .5, .9]]
        events = Mock()
        for name in ('ask', 'posterior_mean', 'tell', 'posterior_covariance'):
            events.attach_mock(getattr(gp.my_ae, name), name)
        events.attach_mock(gp.iterations_inprogress_save_to_file, 'save')

        trial, parameters, context = gp.request_point()

        self.assertEqual([c[0] for c in events.mock_calls],
                         ['ask', 'posterior_mean', 'tell', 'save', 'posterior_covariance'])
        np.testing.assert_array_equal(gp.my_ae.ask.call_args.kwargs['input_set'], [[0., 1.]])
        self.assertEqual(gp.my_ae.ask.call_args.kwargs['n'], 1)
        self.assertEqual(parameters, {'x': .5})
        np.testing.assert_array_equal(gp._in_flight[trial].position, [.5])
        self.assertEqual(context, {'acq_func': 'variance', 'training_set_size': 3,
                                   'uncertainty_at_suggestion': .04})
        self.assertEqual(gp._grid_cursor, 0)
        gp.gpcam_train.assert_not_called()

    def test_roadmap_acquisition_failure_does_not_register_or_advance_trial(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        self.seed(gp, [0., .5, 1.])
        gp.my_ae.ask.side_effect = RuntimeError('ask failed')
        with self.assertRaisesRegex(RuntimeError, 'ask failed'):
            gp.request_point()
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp._grid_cursor, 0)
        gp.iterations_inprogress_save_to_file.assert_not_called()

    def test_roadmap_grid_requests_do_not_use_gpcam_selection_helpers(self):
        gp = self.make_gp(broker_worker.PSEPointService, optimizer='grid')
        gp.gpcam_sample_initial_point = Mock(side_effect=AssertionError('GP-only helper'))
        gp.gpcam_ask_points = Mock(side_effect=AssertionError('GP-only helper'))
        gp._in_flight = {'pending': PendingTrial(np.array([0.]))}
        _, parameters, _ = gp.request_point()
        self.assertEqual(parameters, {'x': .5})


if __name__ == '__main__':
    unittest.main()
