"""Temporary observations preserve batching, shapes, and caller policies."""

import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from pse.gp import Gp, PendingTrial
from roadmap_test_support import load_broker_worker


broker_worker = load_broker_worker()


class TestGpCAMPending(unittest.TestCase):
    def make_gp(self, cls=Gp):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gp = cls(
            exp_par=[dict(name=name, type='parameter', value=0., lower_opt=0.,
                          upper_opt=1., step_opt=1., optimize=True)
                     for name in ('x', 'y')],
            storage_path=directory.name, restart=False, signal_estimate=2.,
        )
        gp.my_ae = Mock()
        gp.gpcam_train = Mock()
        gp.results_io = Mock()
        gp.trials_in_flight_save_to_file = Mock()
        return gp

    def test_single_position_and_scalar_mean_are_normalized_for_tell(self):
        gp = self.make_gp()
        gp.my_ae.posterior_mean.return_value = {'m(x)': .75}

        gp.gpcam_add_pending_observations(np.array([0., 1.]))

        np.testing.assert_array_equal(gp.my_ae.posterior_mean.call_args.args[0], [[0., 1.]])
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[0., 1.]])
        np.testing.assert_array_equal(args[1], [.75])
        np.testing.assert_array_equal(args[2], [2e-7])
        self.assertEqual(kwargs, {'append': True})
        self.assertEqual(len(gp.gpCAMstream), 0)
        self.assertEqual(gp.gp_iteration, 0)
        gp.gpcam_train.assert_not_called()
        gp.results_io.assert_not_called()
        gp.trials_in_flight_save_to_file.assert_not_called()

    def test_batch_means_are_computed_once_before_appending(self):
        gp = self.make_gp()
        events = Mock()
        events.attach_mock(gp.my_ae.posterior_mean, 'mean')
        events.attach_mock(gp.my_ae.tell, 'tell')
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.25, .75])}

        gp.gpcam_add_pending_observations([[0., 1.], [1., 0.]])

        self.assertEqual([c[0] for c in events.mock_calls], ['mean', 'tell'])
        args, kwargs = gp.my_ae.tell.call_args
        np.testing.assert_array_equal(args[0], [[0., 1.], [1., 0.]])
        np.testing.assert_array_equal(args[1], [.25, .75])
        np.testing.assert_array_equal(args[2], [2e-7, 2e-7])
        self.assertEqual(kwargs, {'append': True})

    def test_empty_batch_does_not_touch_model(self):
        gp = self.make_gp()
        for points in ([], np.empty((0, 2))):
            with self.subTest(points=points):
                gp.gpcam_add_pending_observations(points)
        gp.my_ae.posterior_mean.assert_not_called()
        gp.my_ae.tell.assert_not_called()

    def test_initialization_restores_core_batch_and_roadmap_sequential_policies(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls):
                gp = self.make_gp(cls)
                gp.gpCAMstream.loc[0] = {
                    'parameter names': ['x', 'y'], 'position': np.array([0., 0.]),
                    'value': 3., 'variance': .01, 'mutual information': None,
                    'itlabel': 0, 'trial_id': 'seed',
                }
                gp.register_trial([0., 1.], trial_id='first')
                gp.register_trial([1., 0.], trial_id='second')
                gp.gpcam_init_dataset_size = 1
                events = Mock()
                gp.gpcam_init_ae = events.initialize
                gp.gpcam_add_pending_observations = events.pending

                gp.initialize()
                gp.initialize()  # Readiness prevents duplicate restoration.

                self.assertTrue(gp._initialized)
                calls = events.mock_calls
                self.assertEqual(calls[0][0], 'initialize')
                if cls is Gp:
                    self.assertEqual([c[0] for c in calls], ['initialize', 'pending'])
                    np.testing.assert_array_equal(calls[1].args[0], [[0., 1.], [1., 0.]])
                    self.assertEqual(gp.gp_iteration, 2)
                else:
                    self.assertEqual([c[0] for c in calls], ['initialize', 'pending', 'pending'])
                    np.testing.assert_array_equal(calls[1].args[0], [[0., 1.]])
                    np.testing.assert_array_equal(calls[2].args[0], [[1., 0.]])
                    self.assertEqual(gp.gp_iteration, 0)
                self.assertEqual(list(gp._in_flight), ['first', 'second'])
                self.assertEqual(gp.gpCAMstream['trial_id'].tolist(), ['seed'])

    def test_initialization_without_real_data_does_not_restore_placeholders(self):
        for cls in (Gp, broker_worker.PSEPointService):
            with self.subTest(cls=cls):
                gp = self.make_gp(cls)
                gp.register_trial([0., 1.], trial_id='pending')
                gp.gpcam_init_ae = Mock()
                gp.gpcam_add_pending_observations = Mock()

                gp.initialize()
                gp.initialize()

                self.assertTrue(gp._initialized)
                gp.gpcam_init_ae.assert_called_once_with()
                gp.gpcam_add_pending_observations.assert_not_called()
                self.assertEqual(gp.gp_iteration, 1 if cls is Gp else 0)

    def test_roadmap_without_real_data_keeps_phantom_guard(self):
        gp = self.make_gp(broker_worker.PSEPointService)

        gp._phantom_tell(np.array([0., 1.]))

        gp.my_ae.posterior_mean.assert_not_called()
        gp.my_ae.tell.assert_not_called()

    def test_roadmap_phantoms_require_initial_quota_and_nonempty_real_data(self):
        """
        Verify pending counts never bypass the real-data threshold for phantoms.

        :return: no return value
        """
        for completed, quota, allowed in ((0, 0, False), (0, 2, False),
                                           (1, 2, False), (2, 2, True),
                                           (3, 2, True), (1, 0, True)):
            with self.subTest(completed=completed, quota=quota):
                gp = self.make_gp(broker_worker.PSEPointService)
                gp.gpcam_init_dataset_size = quota
                for i in range(completed):
                    gp.gpCAMstream.loc[i] = {
                        'parameter names': ['x', 'y'], 'position': np.array([0., 0.]),
                        'value': 3., 'variance': .01, 'mutual information': None,
                        'itlabel': i, 'trial_id': str(i),
                    }
                gp.register_trial([0., 1.], trial_id='pending')
                gp.gp_iteration = 100
                gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([.75])}

                gp._phantom_tell(np.array([0., 1.]))

                self.assertEqual(gp.my_ae.posterior_mean.call_count, int(allowed))
                self.assertEqual(gp.my_ae.tell.call_count, int(allowed))
                self.assertEqual(list(gp._in_flight), ['pending'])
                self.assertEqual(len(gp.gpCAMstream), completed)
                gp.gpcam_train.assert_not_called()

    def test_roadmap_restore_recalculates_mean_after_each_phantom(self):
        gp = self.make_gp(broker_worker.PSEPointService)
        gp.gpcam_init_dataset_size = 1
        gp.gpCAMstream.loc[0] = {
            'parameter names': ['x', 'y'], 'position': np.array([0., 0.]),
            'value': 3., 'variance': .01, 'mutual information': None, 'itlabel': 0,
            'trial_id': '0',
        }
        gp._in_flight = {'first': PendingTrial(np.array([0., 1.]))}
        events = Mock()
        events.attach_mock(gp.my_ae.posterior_mean, 'mean')
        events.attach_mock(gp.my_ae.tell, 'tell')
        gp.my_ae.posterior_mean.side_effect = [
            {'m(x)': np.array([.25])}, {'m(x)': np.array([.75])}]

        gp.notify_in_flight('second', {'x': 1., 'y': 0.})

        # Real data is restored first; each pending point then gets its own
        # posterior evaluation and tell, preserving ROADMAP's sequential model.
        self.assertEqual([c[0] for c in events.mock_calls],
                         ['tell', 'mean', 'tell', 'mean', 'tell'])
        tells = gp.my_ae.tell.call_args_list
        self.assertEqual(tells[0].kwargs, {'append': False})
        for item, position, mean in zip(tells[1:], [[0., 1.], [1., 0.]], [.25, .75]):
            np.testing.assert_array_equal(item.args[0], [position])
            np.testing.assert_array_equal(item.args[1], [mean])
            np.testing.assert_array_equal(item.args[2], [2e-7])
            self.assertEqual(item.kwargs, {'append': True})
        self.assertEqual(len(gp.gpCAMstream), 1)
        gp.gpcam_train.assert_not_called()


if __name__ == '__main__':
    unittest.main()
