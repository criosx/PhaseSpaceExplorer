"""Explicit resume transitions and execution that only observes pause state."""

import ast
from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import uuid

import pandas
import numpy as np
import requests

from pse.gp import Gp
from pse.gp_server import GpServer


PARAMETERS = [dict(name='x', type='parameter', value=0., lower_opt=0.,
                   upper_opt=1., step_opt=.5, optimize=True)]


class TestExplicitResume(unittest.TestCase):
    def create(self, optimizer='gpcam'):
        """
        Construct an optimizer with isolated project storage.
        :param optimizer: (string, default "gpcam") Optimizer mode to exercise.

        :return: (Gp) Unprepared optimizer using a temporary directory.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Gp(exp_par=PARAMETERS, storage_path=directory.name,
                  restart=False, optimizer=optimizer)

    def test_run_has_no_resume_argument(self):
        """
        Verify that execution exposes no implicit resume option.

        :return: no return value
        """
        self.assertEqual(list(inspect.signature(Gp.run).parameters), ['self', 'task_dict'])

    def test_paused_run_leaves_state_hardware_and_model_untouched(self):
        """
        Verify paused entry does no lifecycle or optimization work in either mode.

        :return: no return value
        """
        for optimizer in ('grid', 'gpcam'):
            for initialized in (False, True):
                with self.subTest(optimizer=optimizer, initialized=initialized):
                    gp = self.create(optimizer)
                    if initialized:
                        gp.prepare_start()
                    control = gp.task_dict
                    control.update(paused=True, status='idle', progress='30%')
                    before = dict(control)
                    model = gp.my_ae
                    with patch.object(gp, 'prepare_start') as start, \
                            patch.object(gp, 'prepare_resume') as resume, \
                            patch.object(gp, 'gp_hardware_shutdown') as shutdown, \
                            patch.object(gp, 'gpcam_optimization_loop') as gp_loop, \
                            patch.object(gp, 'gridsearch_optimization_loop') as grid_loop:
                        self.assertTrue(gp.run())
                    for operation in (start, resume, shutdown, gp_loop, grid_loop):
                        operation.assert_not_called()
                    self.assertIs(gp.task_dict, control)
                    self.assertEqual(control, before)
                    self.assertIs(gp.my_ae, model)

    def test_run_observes_supplied_paused_dictionary(self):
        """
        Verify an explicitly supplied control dictionary is retained without edits.

        :return: no return value
        """
        gp = self.create()
        control = {'cancelled': False, 'paused': True}
        self.assertTrue(gp.run(control))
        self.assertIs(gp.task_dict, control)
        self.assertEqual(control, {'cancelled': False, 'paused': True})

    def test_resume_retains_shared_control_and_does_not_prepare_model(self):
        """
        Verify unpausing changes only control state and performs no model preparation.

        :return: no return value
        """
        gp = self.create()
        gp.initialize()
        control = gp.task_dict
        control.update(paused=True, status='idle', progress='50%')
        model = gp.my_ae
        with patch.object(gp, 'initialize', side_effect=AssertionError('must not initialize')):
            gp.prepare_resume()
        self.assertIs(gp.task_dict, control)
        self.assertIs(gp.my_ae, model)
        self.assertFalse(control['paused'])
        self.assertFalse(control['cancelled'])
        self.assertEqual(control['progress'], '50%')
        self.assertEqual(control['status'], 'ready')

    def test_resume_rejects_uninitialized_or_unpaused_objects(self):
        """
        Verify resume requires a previously initialized paused optimizer.

        :return: no return value
        """
        gp = self.create()
        gp.task_dict['paused'] = True
        with self.assertRaisesRegex(ValueError, 'initialized'):
            gp.prepare_resume()
        self.assertTrue(gp.task_dict['paused'])
        gp.initialize()
        gp.prepare_resume()
        with self.assertRaisesRegex(ValueError, 'not paused'):
            gp.prepare_resume()

    def test_resume_does_not_revive_cancelled_optimizer(self):
        """
        Verify cancellation prevents resume without modifying the control state.

        :return: no return value
        """
        gp = self.create()
        gp.task_dict.update(paused=True, cancelled=True)
        before = dict(gp.task_dict)
        with patch.object(gp, 'initialize') as initialize:
            with self.assertRaisesRegex(ValueError, 'cancelled'):
                gp.prepare_resume()
        self.assertEqual(gp.task_dict, before)
        initialize.assert_not_called()

    def test_prepared_resume_runs_both_modes_without_restarting_hardware(self):
        """
        Verify ordinary execution reuses explicitly prepared hardware and model state.

        :return: no return value
        """
        for optimizer in ('grid', 'gpcam'):
            with self.subTest(optimizer=optimizer):
                gp = self.create(optimizer)
                gp.prepare_start()
                gp.task_dict['paused'] = True
                gp.prepare_resume()
                model = gp.my_ae
                loop_name = ('gridsearch' if optimizer == 'grid' else 'gpcam') + '_optimization_loop'
                with patch.object(gp, 'gp_hardware_initialization') as hardware, \
                        patch.object(gp, 'gpcam_init_ae') as build, \
                        patch.object(gp, loop_name, return_value=True) as loop, \
                        patch.object(gp, 'gp_hardware_shutdown', return_value=True):
                    self.assertTrue(gp.run())
                hardware.assert_not_called()
                build.assert_not_called()
                loop.assert_called_once_with()
                self.assertIs(gp.my_ae, model)

    def test_http_failed_resume_preserves_pause_and_allows_stop(self):
        """
        Verify a rejected configuration leaves retained hardware available for stop.

        :return: no return value
        """
        gp = self.create()
        gp.prepare_start()
        server = GpServer()
        server.gpo = gp
        server.task_dict.update(cancelled=False, paused=True)
        gp.task_dict = server.task_dict
        client = server.app.test_client()
        response = client.post('/resume_pse', json={
            'exp_par': [{**PARAMETERS[0], 'optimize': False}],
            'storage_path': gp.spath,
        })
        self.assertEqual(response.status_code, 400)
        self.assertTrue(server.task_dict['paused'])
        self.assertFalse(server.task_dict['cancelled'])
        self.assertIs(gp.task_dict, server.task_dict)
        self.assertIsNone(server.p)
        with patch.object(gp, 'gp_hardware_shutdown', return_value=True) as shutdown:
            self.assertEqual(client.get('/stop_pse').text, 'PSE stopped')
        shutdown.assert_called_once_with()

    def test_http_run_failure_retains_ready_unpaused_state(self):
        """
        Verify failed explicit execution leaves the optimizer ready without undoing resume.

        :return: no return value
        """
        gp = self.create()
        gp.prepare_start()
        server = GpServer()
        server.gpo = gp
        server.task_dict.update(cancelled=False, paused=True)
        gp.task_dict = server.task_dict
        client = server.app.test_client()
        self.assertEqual(client.post('/resume_pse', json={}).status_code, 200)
        with patch('pse.gp_server.Thread', side_effect=RuntimeError('cannot start worker')):
            response = client.post('/run_pse', json={})
        self.assertEqual(response.status_code, 500)
        self.assertFalse(server.task_dict['paused'])
        self.assertEqual(client.get('/get_status').text, 'ready')
        self.assertFalse(server.task_dict['cancelled'])
        self.assertIsNone(server.p)


class TestGuiResume(unittest.TestCase):
    def load_controls(self, **namespace):
        """
        Load the real control functions without optional GUI file-manager imports.
        :param namespace: (any) Globals supplied to the isolated control functions.

        :return: (SimpleNamespace) Compiled lifecycle, startup, and monitor functions.
        """
        source = Path(__file__).resolve().parents[1] / 'pse/streamlit_components.py'
        tree = ast.parse(source.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {'resume_pse', 'run_pse', 'run_optimization_loop', 'stop_pse',
                                       'pause_pse', 'adjust_PSE_status', '_prepare_startup_configuration',
                                       'start_stop_optimization', 'run_control', 'start_of_script_business', 'monitor',
                                       'parameter_input', 'pse_directory'}]
        for function in functions:
            function.decorator_list = []  # Exercise fragment bodies without the Streamlit runtime.
        context = dict(requests=requests, os=os, pandas=pandas, np=np, json=json,
                       pickle=pickle, Path=Path, uuid=uuid, **namespace)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), context)
        return SimpleNamespace(**context)

    def test_resume_reports_http_errors_and_server_refusals(self):
        """
        Verify the GUI accepts successful resume and rejects errors or no-op responses.

        :return: no return value
        """
        for status, message, expected in ((200, 'PSE started', False), (200, 'PSE resumed', True),
                                          (200, 'PSE was not paused.', False),
                                          (400, 'invalid configuration', False),
                                          (500, 'model failed', False)):
            with self.subTest(status=status, message=message):
                response = requests.Response()
                response.status_code = status
                response._content = message.encode()
                controls = self.load_controls(communicate_post=Mock(return_value=response))
                self.assertEqual(controls.resume_pse(5025), expected)
                controls.communicate_post.assert_called_once_with('/resume_pse', 5025, {})
        controls = self.load_controls(communicate_post=Mock(side_effect=requests.ConnectionError()))
        self.assertFalse(controls.resume_pse(5025))

    def test_failed_resume_keeps_paused_controls_available(self):
        """
        Verify an unsuccessful resume preserves pause state and resets the pause toggle.

        :return: no return value
        """
        with tempfile.TemporaryDirectory() as directory:
            st = Mock()
            st.session_state = dict(pse_dir=directory, gp_server_port=5025,
                                    pse_jobs_status='paused', rpse_key='run', ppse_key='pause')
            st.columns.return_value = [Mock(toggle=Mock(return_value=True)),
                                       Mock(toggle=Mock(return_value=False))]
            controls = self.load_controls(st=st, communicate_post=Mock(side_effect=requests.HTTPError()))
            controls.start_stop_optimization({'exp_par': PARAMETERS, 'gpcam_iterations': 10})
        self.assertEqual(st.session_state['pse_jobs_status'], 'paused')
        self.assertNotEqual(st.session_state['ppse_key'], 'pause')
        st.error.assert_called_once()
        controls.communicate_post.assert_called_once_with('/resume_pse', 5025, {})

    def test_gui_unpause_runs_automatically_and_retries_only_execution_after_launch_failure(self):
        """
        Verify the GUI preserves one unpause action while the server receives separate Resume/Run requests.

        :return: no return value
        """
        for fail_first_run in (False, True):
            with self.subTest(fail_first_run=fail_first_run), tempfile.TemporaryDirectory() as directory:
                gp = Gp.create_initialized(exp_par=PARAMETERS, storage_path=directory, restart=False)
                model = gp.my_ae
                server = GpServer()
                server.gpo = gp
                server.task_dict.update(paused=True, cancelled=False, status='paused')
                gp.task_dict = server.task_dict
                client, calls = server.app.test_client(), []

                def post(endpoint, port, payload):
                    """
                    Forward real GUI requests to the core Flask handlers without a network server.
                    :param endpoint: (string) Lifecycle endpoint requested by the GUI.
                    :param port: (int) GUI server port, unused by the in-process client.
                    :param payload: (dict) Request JSON body.

                    :return: (requests.Response) Adapted Flask response for the GUI request wrapper.
                    """
                    calls.append((endpoint, payload))
                    result = client.post(endpoint, json=payload)
                    response = requests.Response()
                    response.status_code = result.status_code
                    response._content = result.data
                    return response

                st = Mock()
                st.session_state = dict(pse_dir=directory, gp_server_port=5025, pse_jobs_status='paused',
                                        rpse_key='run', ppse_key='pause')
                st.columns.return_value = [Mock(toggle=Mock(return_value=True)),
                                           Mock(toggle=Mock(return_value=False))]
                st.button.return_value = True
                controls = self.load_controls(st=st, communicate_post=post)
                with patch.object(gp, 'gpcam_optimization_loop', return_value=True), \
                        patch.object(gp, 'prepare_resume', wraps=gp.prepare_resume) as resume:
                    failure = (patch('pse.gp_server.Thread', side_effect=RuntimeError('cannot start worker'))
                               if fail_first_run else nullcontext())
                    with failure:
                        controls.start_stop_optimization({'exp_par': PARAMETERS})
                    self.assertEqual(calls, [('/resume_pse', {}), ('/run_pse', {})])
                    if fail_first_run:
                        self.assertEqual(st.session_state['pse_jobs_status'], 'ready')
                        self.assertEqual(client.get('/get_status').text, 'ready')
                        self.assertFalse(server.task_dict['paused'])
                        self.assertIsNone(server.p)
                        controls.start_stop_optimization({'exp_par': PARAMETERS})
                        self.assertEqual(calls[-1], ('/run_pse', {}))
                        self.assertEqual(len(calls), 3)
                    self.assertEqual(st.session_state['pse_jobs_status'], 'pending PSE resume')
                    server.p.join(timeout=5)
                    self.assertFalse(server.p.is_alive())
                    resume.assert_called_once_with()
                    self.assertIs(server.gpo, gp)
                    self.assertIs(gp.my_ae, model)

    def test_idle_acquisition_editor_supports_scoped_extras_without_changing_core_choices(self):
        for extra, selected in (((), 'variance'), (('variance_target',), 'variance_target')):
            with self.subTest(extra=extra):
                class Session(dict):
                    __getattr__ = dict.__getitem__
                    __setattr__ = dict.__setitem__

                cfg = SimpleNamespace(optimizer='gpcam', gp_iterations=50, initial_iterations=2,
                                      acquisition_function=selected, parallel_measurements=1,
                                      experiment='review')
                st = Mock()
                st.session_state = Session(cfg=cfg, pse_jobs_status='idle', pse_dir='/tmp/pse-review')
                left, right = Mock(), Mock()
                choices = []

                def select(label, options, index, **kwargs):
                    if label == 'GP acquisition function':
                        choices.extend(options)
                    return options[index]

                left.selectbox.side_effect = select
                left.number_input.side_effect = lambda *args, **kwargs: kwargs['value']
                right.number_input.return_value = 1
                right.checkbox.side_effect = [True, False]
                st.columns.return_value = [left, right]
                controls = self.load_controls(st=st)
                submit = Mock()
                controls.run_control.__globals__['start_stop_optimization'] = submit
                if extra:
                    controls.run_control(Mock(), kwargs={'exp_par': PARAMETERS},
                                         additional_acquisition_functions=extra)
                else:
                    controls.run_control(Mock(), kwargs={'exp_par': PARAMETERS})
                self.assertEqual('variance_target' in choices, bool(extra))
                self.assertEqual(choices[0], 'variance')
                self.assertEqual(cfg.acquisition_function, selected)
                submit.assert_called_once()
                self.assertEqual(submit.call_args.args[0]['acq_func'], selected)
                st.warning.assert_not_called()

    def test_unsupported_saved_acquisition_warns_and_allows_supported_selection(self):
        class Session(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        for saved in ('variance_target', 'unknown_acquisition', None):
            for selected in ('variance', 'ucb'):
                with self.subTest(saved=saved, selected=selected):
                    cfg = SimpleNamespace(optimizer='gpcam', gp_iterations=50, initial_iterations=2,
                                          acquisition_function=saved, parallel_measurements=1,
                                          experiment='review')
                    st = Mock()
                    st.session_state = Session(cfg=cfg, pse_jobs_status='idle', pse_dir='/tmp/pse-review')
                    left, right = Mock(), Mock()
                    def select(label, options, index, **kwargs):
                        if label == 'GP acquisition function':
                            self.assertEqual(options[index], 'variance')
                            self.assertNotIn('variance_target', options)
                            return selected
                        return options[index]
                    left.selectbox.side_effect = select
                    left.number_input.side_effect = lambda *args, **kwargs: kwargs['value']
                    right.number_input.return_value = 1
                    right.checkbox.side_effect = [True, False]
                    st.columns.return_value = [left, right]
                    controls = self.load_controls(st=st)
                    submit = Mock()
                    controls.run_control.__globals__['start_stop_optimization'] = submit
                    configuration = Mock()
                    controls.run_control(configuration, kwargs={'exp_par': PARAMETERS})
                    st.warning.assert_called_once()
                    message = st.warning.call_args.args[0]
                    self.assertIn(repr(saved), message)
                    self.assertIn('not supported', message)
                    self.assertIn("default is 'variance'", message)
                    self.assertEqual(cfg.acquisition_function, selected)
                    configuration.save_persistent_cfg.assert_called_once_with(cfg)
                    self.assertEqual(submit.call_args.args[0]['acq_func'], selected)

    def test_nonidle_controls_do_not_replace_unsupported_saved_acquisition(self):
        for status in ('running', 'paused', 'ready', 'failed'):
            with self.subTest(status=status):
                cfg = SimpleNamespace(acquisition_function='variance_target')
                st = Mock()
                st.session_state = dict(cfg=cfg, pse_jobs_status=status)
                controls = self.load_controls(st=st)
                submit = Mock()
                controls.run_control.__globals__['start_stop_optimization'] = submit
                configuration = Mock()
                controls.run_control(configuration)
                submit.assert_called_once_with()
                st.warning.assert_not_called()
                st.columns.assert_not_called()
                configuration.save_persistent_cfg.assert_not_called()
                self.assertEqual(cfg.acquisition_function, 'variance_target')

    def test_idle_settings_forward_restart_policy(self):
        """
        Verify idle startup settings build the constructor payload without validating selection yet.

        :return: no return value
        """
        class Session(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        cfg = SimpleNamespace(optimizer='gpcam', gp_iterations=50, initial_iterations=20,
                              acquisition_function='variance', parallel_measurements=2,
                              experiment='example')
        st = Mock()
        st.session_state = Session(cfg=cfg, pse_jobs_status='idle', pse_dir='/tmp/pse-test')
        left, right = Mock(), Mock()
        left.selectbox.side_effect = ['gpcam', 'variance']
        left.number_input.side_effect = lambda *args, **kwargs: kwargs['value']
        right.number_input.return_value = 2
        right.checkbox.side_effect = [True, False]
        st.columns.return_value = [left, right]
        controls = self.load_controls(st=st)
        submit = Mock()
        controls.run_control.__globals__['start_stop_optimization'] = submit
        controls.run_control(Mock(), kwargs={'exp_par': []})
        submitted = submit.call_args.args[0]
        self.assertTrue(submitted['restart'])
        self.assertFalse(submitted['keep_in_flight'])
        self.assertNotIn('resume', submitted)
        self.assertEqual(submitted['exp_par'], [])
        for widget in (left.selectbox, left.number_input, right.number_input, right.checkbox):
            for call in widget.call_args_list:
                self.assertFalse(call.kwargs['disabled'])
        st.warning.assert_not_called()

    def test_active_directory_and_parameter_controls_prevent_configuration_changes(self):
        """
        Verify paused/running projects cannot restore directories or edit exploration parameters.

        :return: no return value
        """
        class Session(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        for status in ('running', 'paused', 'ready', 'failed'):
            with self.subTest(status=status):
                st = Mock()
                st.session_state = Session(pse_jobs_status=status, configuration_reloaded=False,
                                           opt_pars_original=pandas.DataFrame(PARAMETERS),
                                           pse_input_widget_key='input', cfg=SimpleNamespace())
                st.data_editor.return_value = pandas.DataFrame(PARAMETERS)
                controls = self.load_controls(st=st)
                controls.pse_directory()
                st.info.assert_called_once()
                controls.parameter_input()
                self.assertIs(st.data_editor.call_args.kwargs['disabled'], True)

    def test_start_reports_errors_and_forwards_recovery_options(self):
        """
        Verify the GUI submits startup recovery options and detects rejected starts.

        :return: no return value
        """
        for status in (200, 400, 500):
            with self.subTest(status=status):
                response = requests.Response()
                response.status_code = status
                response._content = b'PSE started' if status == 200 else b'invalid options'
                controls = self.load_controls(communicate_post=Mock(return_value=response))
                self.assertEqual(controls.run_pse(5025, restart=True, keep_in_flight=False), status == 200)
                controls.communicate_post.assert_called_once_with(
                    '/start_pse', 5025, {'restart': True, 'keep_in_flight': False})

    def test_status_transitions_request_rerender_to_update_configuration_locks(self):
        """
        Verify monitor transitions redraw the main page when settings must lock or unlock.

        :return: no return value
        """
        for current, status, expected in (('pending PSE pause', 'paused', 'paused'),
                                          ('pending PSE shutdown', 'idle', 'idle'),
                                          ('pending PSE startup', 'idle', 'idle'),
                                          ('pending PSE resume', 'idle', 'idle'),
                                          ('pending PSE startup', 'running', 'running'),
                                          ('pending PSE resume', 'running', 'running'),
                                          ('pending PSE resume', 'ready', 'ready'),
                                          ('paused', 'ready', 'ready'),
                                          ('ready', 'running', 'running'),
                                          ('pending PSE startup', 'failure - initialization failed', 'failed'),
                                          ('pending PSE shutdown', 'stopping', 'pending PSE shutdown')):
            with self.subTest(current=current):
                st = Mock()
                st.session_state = dict(gp_server_port=5025, pse_jobs_status=current)
                controls = self.load_controls(st=st, communicate_get=Mock(return_value=SimpleNamespace(text=status)))
                self.assertEqual(controls.adjust_PSE_status(), current != expected)
                self.assertEqual(st.session_state['pse_jobs_status'], expected)

    def test_first_idle_poll_after_start_or_resume_releases_pending_controls(self):
        """
        Verify a short completed loop becomes idle immediately and resets controls only once.

        :return: no return value
        """
        for pending in ('pending PSE startup', 'pending PSE resume'):
            for legacy_counter in (None, 0, 1, 20):
                with self.subTest(pending=pending, legacy_counter=legacy_counter):
                    st = Mock()
                    st.session_state = dict(gp_server_port=5025, pse_jobs_status=pending,
                                            rpse_key='run', ppse_key='pause')
                    if legacy_counter is not None:
                        st.session_state['update_counter'] = legacy_counter
                    controls = self.load_controls(
                        st=st, communicate_get=Mock(return_value=SimpleNamespace(text='idle')))
                    self.assertTrue(controls.adjust_PSE_status())
                    self.assertEqual(st.session_state['pse_jobs_status'], 'idle')
                    self.assertNotEqual(st.session_state['rpse_key'], 'run')
                    self.assertNotEqual(st.session_state['ppse_key'], 'pause')
                    keys = st.session_state['rpse_key'], st.session_state['ppse_key']
                    self.assertFalse(controls.adjust_PSE_status())
                    self.assertEqual((st.session_state['rpse_key'], st.session_state['ppse_key']), keys)
                    controls.communicate_get.assert_called_with('/get_status', 5025)

    def test_startup_failure_can_stop_retained_optimizer_then_start_again(self):
        """
        Verify a failed hardware startup leaves usable Stop controls and unlocks settings only after cleanup.

        :return: no return value
        """
        with tempfile.TemporaryDirectory() as directory:
            server = GpServer()
            client = server.app.test_client()
            configuration = {'exp_par': PARAMETERS, 'storage_path': directory, 'restart': False}
            with patch.object(Gp, 'gp_hardware_initialization', return_value=False):
                self.assertEqual(client.post('/start_pse', json=configuration).status_code, 200)
                worker, failed_optimizer = server.p, server.gpo
                worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(client.get('/get_status').text, 'failure - could not initialize hardware')
            calls = []

            def get(endpoint, port):
                """
                Send real GUI status and Stop requests to Flask without a network server.
                :param endpoint: (string) Requested lifecycle endpoint.
                :param port: (int) GUI server port, unused by the in-process client.

                :return: (requests.Response) Adapted Flask response.
                """
                calls.append(endpoint)
                result = client.get(endpoint)
                response = requests.Response()
                response.status_code = result.status_code
                response._content = result.data
                return response

            st = Mock()
            st.session_state = dict(pse_dir=directory, gp_server_port=5025,
                                    pse_jobs_status='pending PSE startup', rpse_key='run', ppse_key='pause')
            # Turning off Run PSE must send Stop even though startup never reached running.
            run_toggle, pause_toggle = Mock(), Mock()
            run_toggle.toggle.return_value = False
            pause_toggle.toggle.return_value = False
            st.columns.return_value = [run_toggle, pause_toggle]
            controls = self.load_controls(st=st, communicate_get=get)
            self.assertTrue(controls.adjust_PSE_status())
            self.assertEqual(st.session_state['pse_jobs_status'], 'failed')
            self.assertIs(server.gpo, failed_optimizer)
            # Repeated error polling must not reset the user's Stop toggle before it can be handled.
            key = st.session_state['rpse_key']
            self.assertFalse(controls.adjust_PSE_status())
            self.assertEqual(st.session_state['rpse_key'], key)
            controls.start_stop_optimization(configuration)
            self.assertEqual(st.session_state['pse_jobs_status'], 'pending PSE shutdown')
            self.assertIn('/stop_pse', calls)
            self.assertTrue(run_toggle.toggle.call_args.kwargs['value'])
            self.assertTrue(pause_toggle.toggle.call_args.kwargs['disabled'])
            self.assertIsNone(server.gpo)
            self.assertIsNone(server.p)
            self.assertTrue(controls.adjust_PSE_status())
            self.assertEqual(st.session_state['pse_jobs_status'], 'idle')
            with patch.object(Gp, 'gp_hardware_initialization', return_value=True), \
                    patch.object(Gp, 'gpcam_optimization_loop', return_value=True):
                self.assertEqual(client.post('/start_pse', json=configuration).status_code, 200)
                server.p.join(timeout=5)
            self.assertIsNot(server.gpo, failed_optimizer)
            self.assertEqual(client.get('/get_status').text, 'idle')

    def test_failed_stop_keeps_failure_controls_locked_for_retry(self):
        """
        Verify an HTTP Stop error cannot move the GUI toward idle or reenable configuration.

        :return: no return value
        """
        with tempfile.TemporaryDirectory() as directory:
            st = Mock()
            st.session_state = dict(pse_dir=directory, gp_server_port=5025,
                                    pse_jobs_status='failed', rpse_key='run', ppse_key='pause')
            st.columns.return_value = [Mock(toggle=Mock(return_value=False)),
                                       Mock(toggle=Mock(return_value=False))]
            response = requests.Response()
            response.status_code = 500
            response._content = b'cleanup failed'
            controls = self.load_controls(st=st, communicate_get=Mock(return_value=response))
            controls.start_stop_optimization({'exp_par': PARAMETERS})
            self.assertEqual(st.session_state['pse_jobs_status'], 'failed')
            st.error.assert_called_once()
            response.status_code = 200
            response._content = b'PSE stopped'
            controls.start_stop_optimization({'exp_par': PARAMETERS})
            self.assertEqual(st.session_state['pse_jobs_status'], 'pending PSE shutdown')

    def test_stop_reports_http_errors_and_accepts_existing_cleanup(self):
        """
        Verify Stop accepts only recognized success/in-progress responses and rejects request failures.

        :return: no return value
        """
        for status, message, expected in ((200, 'PSE stopped', True),
                                          (200, 'PSE was already stopped.', True),
                                          (200, 'PSE is already stopping.', True),
                                          (500, 'cleanup failed', False),
                                          (200, 'unrecognized result', False)):
            with self.subTest(status=status, message=message):
                response = requests.Response()
                response.status_code = status
                response._content = message.encode()
                controls = self.load_controls(communicate_get=Mock(return_value=response))
                self.assertEqual(controls.stop_pse(5025), expected)
        controls = self.load_controls(communicate_get=Mock(side_effect=requests.ConnectionError()))
        self.assertFalse(controls.stop_pse(5025))

    def test_existing_lifecycle_actions_ignore_missing_or_invalid_startup_configuration(self):
        """
        Verify existing-object actions need no parameters, startup directory, or constructor validation.

        :return: no return value
        """
        actions = (
            ('running', False, False, False, 'pending PSE shutdown', [('/stop_pse', None)]),
            ('paused', False, False, False, 'pending PSE shutdown', [('/stop_pse', None)]),
            ('ready', False, False, False, 'pending PSE shutdown', [('/stop_pse', None)]),
            ('failed', False, False, False, 'pending PSE shutdown', [('/stop_pse', None)]),
            ('running', True, True, False, 'pending PSE pause', [('/pause_pse', None)]),
            ('paused', True, False, False, 'pending PSE resume', [('/resume_pse', {}), ('/run_pse', {})]),
            ('ready', True, False, True, 'pending PSE resume', [('/run_pse', {})]),
            ('ready', True, True, False, 'pending PSE pause', [('/pause_pse', None)]),
        )
        configurations = (None, {}, {'exp_par': []}, {'exp_par': [{'optimize': False}]},
                          {'exp_par': object(), 'storage_path': object()})
        for status, run, pause, retry, expected, requests_sent in actions:
            for index, configuration in enumerate(configurations):
                with self.subTest(status=status, run=run, pause=pause, configuration=index):
                    calls = []

                    def respond(endpoint, port, payload=None):
                        """
                        Record lifecycle requests and return accepted responses.
                        :param endpoint: (string) Requested endpoint.
                        :param port: (int) GUI server port.
                        :param payload: (dict or None, default None) POST body, or None for GET.

                        :return: (requests.Response) Successful lifecycle response.
                        """
                        calls.append((endpoint, payload))
                        messages = {'/stop_pse': 'PSE stopped', '/pause_pse': 'PSE paused',
                                    '/resume_pse': 'PSE resumed', '/run_pse': 'PSE loop started'}
                        response = requests.Response()
                        response.status_code = 200
                        response._content = messages[endpoint].encode()
                        return response

                    st = Mock()
                    st.session_state = dict(gp_server_port=5025, pse_jobs_status=status,
                                            rpse_key='run', ppse_key='pause')
                    st.columns.return_value = [Mock(toggle=Mock(return_value=run)),
                                               Mock(toggle=Mock(return_value=pause))]
                    st.button.return_value = retry
                    controls = self.load_controls(st=st, communicate_get=respond, communicate_post=respond)
                    validate = Mock(side_effect=AssertionError('existing-object actions must not validate startup'))
                    controls.start_stop_optimization.__globals__['_prepare_startup_configuration'] = validate
                    controls.start_stop_optimization(configuration)
                    self.assertEqual(calls, requests_sent)
                    self.assertEqual(st.session_state['pse_jobs_status'], expected)
                    validate.assert_not_called()
                    st.warning.assert_not_called()
                    st.checkbox.assert_not_called()
                    st.stop.assert_not_called()

    def test_active_run_control_does_not_load_or_render_startup_settings(self):
        """
        Verify active controls remain reachable without a local config object or startup folder.

        :return: no return value
        """
        for status in ('running', 'paused', 'ready', 'failed', 'pending PSE startup', 'pending PSE shutdown'):
            with self.subTest(status=status):
                st = Mock()
                st.session_state = {'pse_jobs_status': status}
                controls = self.load_controls(st=st)
                submit = Mock()
                controls.run_control.__globals__['start_stop_optimization'] = submit
                controls.run_control(None, kwargs={'exp_par': object(), 'storage_path': object()})
                submit.assert_called_once_with()
                st.columns.assert_not_called()
                st.stop.assert_not_called()

    def test_idle_render_does_not_validate_until_start_is_requested(self):
        """
        Verify viewing idle controls does not reject absent or invalid parameter selections.

        :return: no return value
        """
        for configuration in (None, {}, {'exp_par': object()}):
            with self.subTest(configuration=configuration):
                st = Mock()
                st.session_state = dict(gp_server_port=5025, pse_jobs_status='idle',
                                        rpse_key='run', ppse_key='pause')
                st.columns.return_value = [Mock(toggle=Mock(return_value=False)),
                                           Mock(toggle=Mock(return_value=False))]
                send = Mock()
                controls = self.load_controls(st=st, communicate_post=send)
                controls.start_stop_optimization(configuration)
                st.warning.assert_not_called()
                st.error.assert_not_called()
                st.stop.assert_not_called()
                send.assert_not_called()

    def test_new_start_rejects_invalid_selection_without_sending_request(self):
        """
        Verify actual new-start requests validate parameters and reset the run toggle on rejection.

        :return: no return value
        """
        for configuration in (None, {}, {'exp_par': []}, {'exp_par': [{'name': 'x'}]},
                              {'exp_par': [{'optimize': False}]}, {'exp_par': object()}):
            with self.subTest(configuration=configuration):
                st = Mock()
                st.session_state = dict(gp_server_port=5025, pse_jobs_status='idle',
                                        rpse_key='run', ppse_key='pause')
                st.columns.return_value = [Mock(toggle=Mock(return_value=True)),
                                           Mock(toggle=Mock(return_value=False))]
                send = Mock()
                controls = self.load_controls(st=st, communicate_post=send)
                controls.start_stop_optimization(configuration)
                st.warning.assert_called_once()
                st.stop.assert_not_called()
                send.assert_not_called()
                self.assertEqual(st.session_state['pse_jobs_status'], 'idle')
                self.assertNotEqual(st.session_state['rpse_key'], 'run')

    def test_new_start_copies_and_serializes_parameters_and_applies_candidate_choice(self):
        """
        Verify only a new start serializes parameters and modifies its copied candidate selection.

        :return: no return value
        """
        for representation in ('frame', 'records', 'mapping'):
            with self.subTest(representation=representation), tempfile.TemporaryDirectory() as directory:
                parameters = pandas.DataFrame(PARAMETERS)
                supplied = (parameters if representation == 'frame' else
                            parameters.to_dict(orient='records' if representation == 'records' else 'list'))
                before = pandas.DataFrame(supplied).copy(deep=True)
                kwargs = dict(exp_par=supplied, storage_path=directory, gp_discrete_points=None,
                              restart=True, keep_in_flight=False)
                Path(directory, 'evaluation_points.json').write_text('[]')
                response = requests.Response()
                response.status_code = 200
                response._content = b'PSE started'
                send = Mock(return_value=response)
                st = Mock()
                st.session_state = dict(gp_server_port=5025, pse_jobs_status='idle',
                                        rpse_key='run', ppse_key='pause')
                st.columns.return_value = [Mock(toggle=Mock(return_value=True)),
                                           Mock(toggle=Mock(return_value=False))]
                st.checkbox.return_value = True
                controls = self.load_controls(st=st, communicate_post=send)
                controls.start_stop_optimization(kwargs)
                endpoint, port, payload = send.call_args.args
                self.assertEqual((endpoint, port), ('/start_pse', 5025))
                self.assertEqual(payload['exp_par'], PARAMETERS)
                self.assertEqual(payload['gp_discrete_points'], 'default file')
                self.assertIs(kwargs['exp_par'], supplied)
                self.assertIsNone(kwargs['gp_discrete_points'])
                pandas.testing.assert_frame_equal(pandas.DataFrame(supplied), before)
                self.assertEqual(st.session_state['pse_jobs_status'], 'pending PSE startup')
                self.assertNotIn('gp_iterations', st.session_state)

    def test_page_keeps_controls_reachable_without_local_startup_data(self):
        """
        Verify the page has no parameter-selection stop guard before lifecycle controls.

        :return: no return value
        """
        page = Path(__file__).resolve().parents[1] / 'GUI/pages/2_Phase_Space_Explorer.py'
        tree = ast.parse(page.read_text())
        body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        code = compile(ast.Module(body=body, type_ignores=[]), str(page), 'exec')
        for status in ('running', 'paused', 'ready', 'failed', 'idle'):
            with self.subTest(status=status):
                st = MagicMock()
                invalid = pandas.DataFrame([{'optimize': False}])
                st.session_state = dict(pse_jobs_status=status, data_folders_ready=status == 'idle', opt_pars=invalid)
                if status == 'idle':
                    st.session_state['cfg'] = object()
                    st.session_state['pse_dir'] = Path('/private/tmp/pse-test')
                controls = self.load_controls(st=st)
                components = SimpleNamespace(start_of_script_business=controls.start_of_script_business,
                                             monitor=Mock(), pse_directory=Mock(), parameter_input=Mock(),
                                             run_control=Mock(), end_of_script_business=Mock())
                configuration = Mock()
                exec(code, dict(st=st, streamlit_components=components, configuration=configuration))
                components.run_control.assert_called_once()
                kwargs = components.run_control.call_args.kwargs['kwargs']
                if status == 'idle':
                    self.assertIs(kwargs['exp_par'], invalid)
                else:
                    self.assertIsNone(kwargs)
                    components.parameter_input.assert_not_called()
                    components.pse_directory.assert_not_called()
                    components.end_of_script_business.assert_not_called()
                st.stop.assert_not_called()
                st.warning.assert_not_called()

    def test_grid_monitor_uses_saved_metadata_or_indices_without_startup_parameters(self):
        """
        Verify saved grid display cannot block lifecycle controls when local parameters are unavailable.

        :return: no return value
        """
        for metadata in ('valid', 'missing', 'malformed', 'incompatible'):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as directory:
                results = Path(directory) / 'results'
                results.mkdir()
                values = np.arange(6).reshape(2, 3)
                with (results / 'pse_grid_results.pkl').open('wb') as file:
                    pickle.dump(values, file)
                with (results / 'pse_grid_variances.pkl').open('wb') as file:
                    pickle.dump(np.full((2, 3), .25), file)
                metadata_file = results / 'pse_grid_results.json'
                if metadata == 'valid':
                    metadata_file.write_text(json.dumps({'axes': [[0., 2.], [10., 20., 40.]],
                                                         'param_names': ['x', 'y']}))
                elif metadata == 'malformed':
                    metadata_file.write_text('{')
                elif metadata == 'incompatible':
                    metadata_file.write_text(json.dumps({'axes': [[0.]], 'param_names': ['x']}))
                st = Mock()
                st.session_state = dict(gp_server_port=None, pse_jobs_status='paused', pse_dir=directory)
                controls = self.load_controls(st=st)
                controls.monitor()
                shown = st.dataframe.call_args.args[0]
                if metadata == 'valid':
                    self.assertEqual(shown.columns.tolist(), ['x', 'y', 'result', 'sigma'])
                    np.testing.assert_array_equal(shown[['x', 'y']].to_numpy(),
                                                  [[0., 10.], [0., 20.], [0., 40.],
                                                   [2., 10.], [2., 20.], [2., 40.]])
                else:
                    self.assertEqual(shown.columns.tolist(), ['index_0', 'index_1', 'result', 'sigma'])
                np.testing.assert_array_equal(shown['result'], values.reshape(-1))
                np.testing.assert_array_equal(shown['sigma'], np.full(6, .5))
                self.assertEqual(st.session_state['pse_jobs_status'], 'paused')
                st.stop.assert_not_called()
        for directory in (None, object()):
            with self.subTest(directory=directory):
                st = Mock()
                st.session_state = dict(gp_server_port=None, pse_jobs_status='paused', pse_dir=directory)
                controls = self.load_controls(st=st)
                controls.monitor()
                st.dataframe.assert_not_called()
                st.stop.assert_not_called()

    def test_unavailable_status_preserves_existing_controls_and_state(self):
        """
        Verify polling a temporarily unavailable server never blocks the page or unlocks configuration.

        :return: no return value
        """
        st = Mock()
        st.session_state = dict(gp_server_port=5025, pse_jobs_status='paused')
        before = dict(st.session_state)
        controls = self.load_controls(st=st, communicate_get=Mock(side_effect=requests.ConnectionError()))
        self.assertFalse(controls.adjust_PSE_status())
        self.assertEqual(st.session_state, before)
        st.stop.assert_not_called()
