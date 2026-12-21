"""Shared marginal-variance evaluation preserves backend noise and output policies."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from pse.gp import Gp


class TestPosteriorVariance(unittest.TestCase):
    def test_single_and_batch_queries_preserve_output_and_noise_selection(self):
        for points in ([.25, .75], [[.25, .75], [.5, 1.]]):
            for noise in (None, False, True):
                with self.subTest(points=points, noise=noise):
                    gp = Gp.__new__(Gp)
                    result = np.array([.04] if np.ndim(points) == 1 else [.04, .09])
                    gp.my_ae = Mock()
                    gp.my_ae.posterior_covariance.return_value = {'v(x)': result}
                    output = gp.gpcam_posterior_variance(points, add_noise=noise)
                    self.assertIs(output, result)
                    gp.my_ae.posterior_covariance.assert_called_once()
                    call = gp.my_ae.posterior_covariance.call_args
                    np.testing.assert_array_equal(call.args[0], np.atleast_2d(points))
                    expected = {'variance_only': True}
                    if noise is not None:
                        expected['add_noise'] = noise
                    self.assertEqual(call.kwargs, expected)

    def test_backend_failures_propagate_without_model_lifecycle_or_output_changes(self):
        gp = Gp.__new__(Gp)
        gp.my_ae = Mock()
        error = RuntimeError('variance failed')
        gp.my_ae.posterior_covariance.side_effect = error
        gp._acquisition_ready = False
        gp.gp_iteration = 7
        gp.task_dict = {'status': 'paused'}
        gp.gpcam_train, gp.gpcam_prediction, gp.plot_results, gp.results_io = (Mock() for _ in range(4))
        with self.assertRaisesRegex(RuntimeError, 'variance failed') as caught:
            gp.gpcam_posterior_variance([.5])
        self.assertIs(caught.exception, error)
        self.assertFalse(gp._acquisition_ready)
        self.assertEqual(gp.gp_iteration, 7)
        self.assertEqual(gp.task_dict, {'status': 'paused'})
        for operation in (gp.gpcam_train, gp.gpcam_prediction, gp.plot_results, gp.results_io):
            operation.assert_not_called()

    def test_core_prediction_uses_shared_noise_free_variance_and_restores_sample_order(self):
        gp = Gp.__new__(Gp)
        gp.gp_evaluation_points = np.array([[0.], [.5], [1.]])
        gp.my_ae = Mock()
        gp.my_ae.posterior_mean.return_value = {'m(x)': np.array([1., 2., 3.])}
        gp.my_ae.posterior_covariance.return_value = {'v(x)': np.array([.3, .1, .2])}
        gp.my_ae.gp_mutual_information.return_value = {'mutual information': .125}
        with patch('numpy.random.choice', return_value=np.array([2, 0, 1])), \
                patch.object(gp, 'gpcam_posterior_variance', wraps=gp.gpcam_posterior_variance) as variance:
            gp.gpcam_prediction()
        variance.assert_called_once()
        np.testing.assert_array_equal(variance.call_args.args[0], [[1.], [0.], [.5]])
        self.assertEqual(variance.call_args.kwargs, {'add_noise': False})
        self.assertEqual(gp.my_ae.posterior_covariance.call_args.kwargs,
                         {'variance_only': True, 'add_noise': False})
        np.testing.assert_allclose(gp.prediction_var_gpcam, [.1, .2, .3])
        np.testing.assert_array_equal(gp.prediction_gpcam, [1., 2., 3.])
        self.assertEqual(gp.mutual_information_gpcam, .125)
