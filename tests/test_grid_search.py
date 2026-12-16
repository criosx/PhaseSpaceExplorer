"""Run core grid search through collection and persistence with modern NumPy."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pse.gp import Gp


class ImmediateMeasurementThread:
    """Complete measurements deterministically without simulated hardware delays."""

    def __init__(self, target, args):
        self.target = target
        self.args = args

    def start(self):
        self.target(*self.args)


class TestGridSearch(unittest.TestCase):
    def test_full_grid_collects_scalar_results_and_can_be_reloaded(self):
        parameters = [
            dict(name='x', type='parameter', value=0., lower_opt=0.,
                 upper_opt=1., step_opt=1., optimize=True),
            dict(name='y', type='parameter', value=0., lower_opt=0.,
                 upper_opt=1., step_opt=.5, optimize=True),
        ]
        # Existing applications may return Python/NumPy scalars or one-element
        # arrays. All represent one value and variance for a single grid cell.
        representations = (float, np.float64, lambda value: np.array([value]))
        for represent in representations:
            with self.subTest(representation=represent), tempfile.TemporaryDirectory() as directory:
                gp = Gp(exp_par=parameters, storage_path=directory, optimizer='grid',
                        miniter=2, resume=False)

                def measure(optpars, it_label, entry, queue):
                    entry['value'] = represent(optpars['x'] + 10 * optpars['y'])
                    entry['variance'] = represent(.125)
                    queue.put(entry)

                with patch('pse.gp.Thread', ImmediateMeasurementThread), \
                        patch.object(gp, 'do_measurement', side_effect=measure) as measurement, \
                        patch.object(gp, 'gp_hardware_initialization', return_value=True), \
                        patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown, \
                        patch.object(gp, 'plot_results'), patch('builtins.print'):
                    self.assertTrue(gp.run())

                expected = np.array([[0., 5., 10.], [1., 6., 11.]])
                np.testing.assert_allclose(gp.results, expected)
                np.testing.assert_allclose(gp.variances, np.full((2, 3), .0625))
                np.testing.assert_array_equal(gp.n_iter, np.full((2, 3), 2))
                self.assertEqual(measurement.call_count, 12)
                self.assertEqual(gp.measurement_in_progress, [])
                self.assertTrue(gp.measurement_results_queue.empty())
                self.assertEqual(gp.task_dict['status'], 'idle')
                shutdown.assert_called_once_with()

                loaded = Gp(exp_par=parameters, storage_path=directory,
                            optimizer='grid', miniter=2, resume=True)
                np.testing.assert_array_equal(loaded.results, gp.results)
                np.testing.assert_array_equal(loaded.variances, gp.variances)
                np.testing.assert_array_equal(loaded.n_iter, gp.n_iter)


if __name__ == '__main__':
    unittest.main()
