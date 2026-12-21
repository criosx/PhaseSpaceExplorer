"""Discrete candidates must work for both gpCAM ask() and array prediction."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pse.gp import Gp, pack
from roadmap_test_support import load_broker_worker


PARAMETERS = [
    dict(name=name, type='parameter', value=0., lower_opt=0., upper_opt=1.,
         step_opt=.5, optimize=True)
    for name in ('x', 'y')
]
POINTS = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [.5, .25]])


def seed_measurements(gp):
    for index, position in enumerate(POINTS[:3]):
        gp.gpCAMstream.loc[index] = {
            'parameter names': ['x', 'y'], 'position': position,
            'value': float(position.sum()), 'variance': .01,
            'mutual information': None, 'itlabel': index,
            'trial_id': str(index),
        }


class TestDiscretePoints(unittest.TestCase):
    def test_real_optimizer_trains_and_refreshes_diagnostics_before_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            gp = Gp(exp_par=PARAMETERS, storage_path=directory, restart=False,
                    gp_discrete_points=POINTS, gpcam_init_dataset_size=3)
            seed_measurements(gp)
            gp.initialize()

            gp.gpcam_train(method='local')
            trained = gp.my_ae.hyperparameters.copy()
            self.assertTrue(np.isfinite(trained).all())
            self.assertTrue(np.all(trained >= gp.hyper_bounds[:, 0]))
            self.assertTrue(np.all(trained <= gp.hyper_bounds[:, 1]))

            gp.gpcam_init_ae(just_gpcamstream=True)
            np.testing.assert_array_equal(gp.my_ae.hyperparameters, trained)
            gp.gpcam_refresh_outputs()
            np.testing.assert_allclose(
                gp.gpCAMstream.iloc[-1][[f'hy{i}' for i in range(len(trained))]].to_numpy(dtype=float),
                trained,
            )
            self.assertTrue(np.isfinite(gp.mutual_information_gpcam))
            selected = gp.my_ae.ask(input_set=gp.gp_discrete_points,
                                    acquisition_function=gp.acq_func)['x'][0]
            self.assertTrue(np.any(np.all(POINTS == selected, axis=1)))

    def test_supported_inputs_predict_and_select_only_supplied_candidates(self):
        for kind in ('list', 'tuple', 'array', 'rows', 'file', 'path', 'default'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                filename = Path(directory) / 'evaluation_points.json'
                filename.write_text(json.dumps(pack(POINTS)))
                inputs = {
                    'list': POINTS.tolist(), 'tuple': tuple(map(tuple, POINTS)),
                    'array': POINTS.copy(), 'rows': list(POINTS.copy()),
                    'file': str(filename), 'path': filename, 'default': 'default file',
                }
                gp = Gp(exp_par=PARAMETERS, storage_path=directory, restart=False,
                        gp_discrete_points=inputs[kind])
                seed_measurements(gp)
                gp.gpcam_init_ae()
                gp.gpcam_prediction()

                np.testing.assert_array_equal(gp.gp_evaluation_points, POINTS)
                self.assertEqual(gp.prediction_gpcam.shape, (len(POINTS),))
                self.assertTrue(np.isfinite(gp.prediction_gpcam).all())
                self.assertTrue(np.isfinite(gp.prediction_var_gpcam).all())
                np.testing.assert_allclose(
                    gp.prediction_var_gpcam,
                    gp.my_ae.posterior_covariance(POINTS, variance_only=True)['v(x)'],
                )
                # gpCAM interprets a NumPy input_set as continuous bounds; its
                # discrete interface requires a list of one-dimensional arrays.
                self.assertIsInstance(gp.gp_discrete_points, list)
                self.assertTrue(all(isinstance(row, np.ndarray) and row.shape == (2,)
                                    for row in gp.gp_discrete_points))
                selected = gp.my_ae.ask(input_set=gp.gp_discrete_points,
                                        acquisition_function=gp.acq_func)['x'][0]
                self.assertTrue(np.any(np.all(POINTS == selected, axis=1)))
                saved = json.loads(filename.read_text())
                self.assertEqual(saved['shape'], [5, 2])
                np.testing.assert_array_equal(saved['array'], POINTS)

    def test_loading_new_points_updates_candidates_and_prediction_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            gp = Gp(exp_par=PARAMETERS, storage_path=directory, restart=False,
                    gp_discrete_points=POINTS)
            new_points = np.array([[0., 0.], [.25, .75], [1., 1.]])
            filename = Path(directory) / 'replacement.json'
            filename.write_text(json.dumps(pack(new_points)))
            gp.gpcam_load_discrete_evaluation_points(filename)
            np.testing.assert_array_equal(gp.gp_discrete_points, new_points)
            np.testing.assert_array_equal(gp.gp_evaluation_points, new_points)
            gp.gpcam_save_discrete_evaluation_points()
            loaded = Gp(exp_par=PARAMETERS, storage_path=directory, restart=False,
                        gp_discrete_points='default file')
            np.testing.assert_array_equal(loaded.gp_evaluation_points, new_points)

    def test_invalid_candidate_shapes_and_coordinates_are_rejected(self):
        for points in ([], [0., 1.], [[0.]], [[0., 1., 2.]],
                       [[0., np.nan]], [[np.inf, 1.]], [['bad', 1.]]):
            with self.subTest(points=points), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, 'gp_discrete_points'):
                    Gp(exp_par=PARAMETERS, storage_path=directory, restart=False,
                       gp_discrete_points=points)

    def test_single_and_collinear_candidates_predict_without_interpolation(self):
        for points in ([[.5, .5]], [[0., 0.], [.5, .5], [1., 1.]]):
            with self.subTest(points=points), tempfile.TemporaryDirectory() as directory:
                gp = Gp(exp_par=PARAMETERS, storage_path=directory, restart=False,
                        gp_discrete_points=points)
                seed_measurements(gp)
                gp.gpcam_init_ae()
                gp.gpcam_prediction()
                self.assertTrue(np.isfinite(gp.prediction_gpcam).all())
                np.testing.assert_allclose(
                    gp.prediction_var_gpcam,
                    gp.my_ae.posterior_covariance(np.asarray(points), variance_only=True)['v(x)'],
                )


class TestBrokerDiscretePoints(unittest.TestCase):
    def test_explicit_candidates_work_after_the_initial_sampling_phase(self):
        broker = load_broker_worker()
        for points in (POINTS.tolist(), POINTS.copy()):
            with self.subTest(kind=type(points)), tempfile.TemporaryDirectory() as directory:
                service = broker.PSEPointService(
                    exp_par=PARAMETERS, storage_path=directory, restart=False,
                    gp_discrete_points=points, gpcam_init_dataset_size=3,
                )
                seed_measurements(service)
                service.initialize()
                service.gpcam_prediction()
                trial_id, parameters, context = service.request_point()
                selected = np.array([parameters['x'], parameters['y']])
                self.assertTrue(np.any(np.all(POINTS == selected, axis=1)))
                self.assertIn(trial_id, service._in_flight)
                self.assertEqual(context['training_set_size'], 3)


if __name__ == '__main__':
    unittest.main()
