"""Shared real-observation updates and ROADMAP's independent training policy."""

import tempfile
import unittest
from unittest.mock import Mock, call

import numpy as np

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()


class TestGpCAMObservations(unittest.TestCase):
    def make_gp(self, cls=Gp, **kwargs):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(
            exp_par=[dict(name='x', type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=.5, optimize=True)],
            storage_path=directory.name, restart=False, gpcam_iterations=4,
            gpcam_init_dataset_size=2, train_global_every=3, **kwargs,
        )
        gp.my_ae = Mock()
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.75])}
        gp.my_ae.get_hyperparameters.return_value = np.array([1., 2.])
        gp.mutual_information_gpcam = .125
        effects = Mock()
        effects.attach_mock(gp.my_ae.tell, 'tell')
        for name in ('gpcam_train', 'gpcam_prediction', 'plot_results',
                     'results_io', 'iterations_inprogress_save_to_file'):
            mock = Mock()
            setattr(gp, name, mock)
            effects.attach_mock(mock, name)
        return gp, effects

    @staticmethod
    def observation(position, value, label):
        return {'parameter names': ['x'], 'position': np.array([position]),
                'value': value, 'variance': .01, 'mutual information': None,
                'itlabel': label, 'trial_id': str(label)}

    def test_shared_recording_replaces_phantoms_with_all_real_data(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls.__name__):
                gp, effects = self.make_gp(cls)
                # Use a real optimizer to verify append=False actually discards
                # temporary points and keeps prior real observations.
                gp.gpcam_init_ae()
                gp.gpcam_record_observation(self.observation(0., 3., 'first'))
                mean = gp.my_ae.posterior_mean(np.array([[1.]]))['m(x)']
                gp.gpcam_add_pending_observations([[1.]])
                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [1.]])
                np.testing.assert_allclose(
                    np.asarray(gp.my_ae.y_data).reshape(-1), [3., np.asarray(mean).item()])
                self.assertEqual(len(gp.gpCAMstream), 1)
                self.assertEqual(gp.gp_iteration, 1)
                gp.gp_iteration = 20
                gp.gpcam_record_observation(self.observation(.5, 4., 'second'))

                np.testing.assert_array_equal(gp.my_ae.x_data, [[0.], [.5]])
                np.testing.assert_array_equal(np.asarray(gp.my_ae.y_data).reshape(-1), [3., 4.])
                np.testing.assert_allclose(
                    np.asarray(gp.my_ae.noise_variances).reshape(-1), [.01, .01])
                self.assertEqual(gp.gp_iteration, 2)
                self.assertEqual(gp.gpCAMstream['itlabel'].tolist(), ['first', 'second'])
                self.assertEqual(gp.gpCAMstream['parameter names'].tolist(), [['x'], ['x']])
                self.assertEqual(effects.mock_calls, [])

    def test_roadmap_restores_pending_points_and_keeps_training_threshold_and_schedule(self):
        gp, effects = self.make_gp(broker_worker.PSEPointService)
        gp._in_flight = {
            'first': PendingTrial(np.array([0.])),
            'second': PendingTrial(np.array([.5])),
            'third': PendingTrial(np.array([1.])),
        }

        # Even with a result queued locally, broker submissions retain their
        # own policy rather than adopting the core collector's queue deferral.
        gp.measurement_results_queue.put(self.observation(0., 99., 'unrelated'))
        gp.submit_result('first', 3., None)

        self.assertEqual(set(gp._in_flight), {'second', 'third'})
        self.assertEqual(gp.gp_iteration, 1)
        self.assertEqual(gp.task_dict['progress'], '25.00%')
        self.assertEqual(gp.gpCAMstream.iloc[0]['variance'], gp.signal_estimate * 1e-6)
        self.assertEqual(gp.gpCAMstream.iloc[0]['itlabel'], 0)
        self.assertEqual([c[0] for c in effects.mock_calls], [
            'tell', 'tell', 'tell', 'results_io', 'iterations_inprogress_save_to_file'])
        self.assertFalse(gp.my_ae.tell.call_args_list[0].kwargs['append'])
        self.assertTrue(gp.my_ae.tell.call_args_list[1].kwargs['append'])
        np.testing.assert_array_equal(gp.my_ae.tell.call_args_list[1].args[0], [[.5]])
        np.testing.assert_array_equal(gp.my_ae.tell.call_args_list[2].args[0], [[1.]])

        effects.reset_mock()
        def check_training_status(method):
            self.assertEqual(gp.task_dict['status'], 'retraining')
        gp.gpcam_train.side_effect = check_training_status
        gp.submit_result('second', 4., .02)

        self.assertEqual([c[0] for c in effects.mock_calls], [
            'tell', 'tell', 'gpcam_train', 'gpcam_prediction', 'plot_results',
            'results_io', 'iterations_inprogress_save_to_file'])
        gp.gpcam_train.assert_called_once_with(method='local')
        self.assertEqual(gp.task_dict['status'], 'running')
        self.assertEqual(gp.gpCAMstream.iloc[-1]['hy0'], 1.)
        self.assertEqual(gp.gpCAMstream.iloc[-1]['mutual information'], .125)

        effects.reset_mock()
        gp.submit_result('third', 5., .03)

        gp.gpcam_train.assert_called_once_with(method='global')
        self.assertEqual(gp._in_flight, {})
        self.assertEqual(gp.gp_iteration, 3)
        self.assertEqual(gp.task_dict['progress'], '75.00%')
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[0.], [.5], [1.]])
        np.testing.assert_array_equal(args[1], [3., 4., 5.])
        np.testing.assert_allclose(args[2], [gp.signal_estimate * 1e-6, .02, .03])
        self.assertEqual(kwargs, {'append': False})

    def test_roadmap_training_failure_still_saves_observation_and_restores_status(self):
        gp, effects = self.make_gp(broker_worker.PSEPointService)
        gp.gpCAMstream.loc[0] = self.observation(0., 3., 'existing')
        gp._in_flight = {'trial': PendingTrial(np.array([.5]))}
        gp.gpcam_train.side_effect = RuntimeError('training failed')

        with self.assertLogs(broker_worker.logger, level='ERROR'):
            gp.submit_result('trial', 4., .02)

        self.assertEqual(len(gp.gpCAMstream), 2)
        self.assertEqual(gp.gpCAMstream.iloc[-1]['value'], 4.)
        self.assertEqual(gp.task_dict['status'], 'running')
        gp.gpcam_prediction.assert_not_called()
        gp.plot_results.assert_not_called()
        self.assertEqual(effects.mock_calls[-2:], [
            call.results_io(), call.iterations_inprogress_save_to_file()])

    def test_roadmap_zero_training_interval_keeps_global_fallback(self):
        gp, _ = self.make_gp(broker_worker.PSEPointService)
        gp.train_global_every = 0
        gp.gpCAMstream.loc[0] = self.observation(0., 3., 'existing')
        gp._in_flight = {'trial': PendingTrial(np.array([.5]))}

        gp.submit_result('trial', 4., .02)

        gp.gpcam_train.assert_called_once_with(method='global')


if __name__ == '__main__':
    unittest.main()
