"""Legacy ROADMAP acquisition functions against the installed gpCAM API."""

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from gpcam import GPOptimizer
from pse.gp import Gp


class TestRoadmapAcquisition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only liquid-handler imports are mocked. Import the complete legacy
        # module so tests cover its actual exported functions and real gpCAM.
        transport_names = (
            'lh_manager', 'lh_manager.client', 'lh_manager.liquid_handler',
            'lh_manager.liquid_handler.bedlayout',
            'lh_manager.liquid_handler.formulation',
            'lh_manager.liquid_handler.roadmapmethods',
            'lh_manager.liquid_handler.qcmdmethods',
            'lh_manager.liquid_handler.lhmethods',
            'lh_manager.liquid_handler.injectionmethods',
            'lh_manager.liquid_handler.rinsemethods',
            'lh_manager.liquid_handler.samplelist',
        )
        path = Path(__file__).resolve().parents[1] / 'pse/roadmap/roadmap.py'
        spec = importlib.util.spec_from_file_location('_test_legacy_roadmap', path)
        cls.roadmap = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {name: MagicMock() for name in transport_names}):
            spec.loader.exec_module(cls.roadmap)

    def test_both_functions_accept_real_gpcam_posteriors(self):
        self.assertTrue(issubclass(self.roadmap.ROADMAP_Gp, Gp))
        optimizer = GPOptimizer(
            x_data=np.array([[0.], [1.]]), y_data=np.array([0., 1.]),
            init_hyperparameters=np.array([1., .2]),
            noise_variances=np.array([.001, .001]),
        )
        x = np.array([[.25], [.5], [.75]])
        mean = optimizer.posterior_mean(x)['m(x)']
        variance = optimizer.posterior_covariance(x, variance_only=True)['v(x)']
        cases = (
            (self.roadmap.acq_variance_target, variance / ((mean + 25) ** 2 + 5 ** 2)),
            (self.roadmap.acq_variance_target_add, 3 * variance + 1 / (mean + 25) ** 2),
        )
        for function, expected in cases:
            with self.subTest(function=function.__name__):
                result = function(x, optimizer)
                self.assertEqual(result.shape, (3,))
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(result, expected)

    def test_variance_target_remains_finite_at_target_mean(self):
        optimizer = MagicMock()
        optimizer.posterior_mean.return_value = {'m(x)': np.array([-25.])}
        optimizer.posterior_covariance.return_value = {'v(x)': np.array([2.])}
        result = self.roadmap.acq_variance_target(np.array([[.5]]), optimizer)
        np.testing.assert_allclose(result, [2. / 25.])


if __name__ == '__main__':
    unittest.main()
