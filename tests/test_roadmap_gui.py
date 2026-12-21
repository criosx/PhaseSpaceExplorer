"""ROADMAP external-server connections and page guards without bound sockets."""

from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import pse
import pse.roadmap


MAIN = Path(__file__).resolve().parents[1] / 'pse/roadmap/GUI/main.py'
SETUP = MAIN.parent / 'pages/2_Phase_Space_Explorer.py'
FILE_SYSTEM = MAIN.parent / 'pages/1_File_System.py'
MONITOR = MAIN.parent / 'pages/3_PSE_Monitor.py'


class SessionState(dict):
    """Minimal attribute-access session state for the landing page."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class TestRoadmapGuiConnection(unittest.TestCase):
    def setUp(self):
        self.streamlit = ModuleType('streamlit')
        self.streamlit.session_state = SessionState()
        self.streamlit.write = Mock()
        self.streamlit.divider = Mock()
        self.configuration = ModuleType('pse.configuration')
        self.configuration.load_persistent_cfg = Mock(return_value=object())
        self.components = ModuleType('pse.roadmap.streamlit_components')
        self.components.server_connection = Mock()
        self.enterContext(patch.dict(sys.modules, {
            'streamlit': self.streamlit, 'pse.configuration': self.configuration,
            'pse.roadmap.streamlit_components': self.components}))
        self.enterContext(patch.object(pse, 'configuration', self.configuration, create=True))
        self.enterContext(patch.object(pse.roadmap, 'streamlit_components', self.components, create=True))
        self.socket = self.enterContext(patch('socket.socket'))
        self.launch = self.enterContext(patch('subprocess.Popen'))

    def test_landing_connects_without_spawning_or_allocating_a_port(self):
        runpy.run_path(str(MAIN))
        self.components.server_connection.assert_called_once_with()
        self.launch.assert_not_called()
        self.socket.assert_not_called()
        self.assertNotIn('gp_server_process', self.streamlit.session_state)

    def test_page_rerun_preserves_configuration_and_existing_port(self):
        self.streamlit.session_state['gp_server_port'] = 5127
        runpy.run_path(str(MAIN))
        cfg = self.streamlit.session_state.cfg
        runpy.run_path(str(MAIN))
        self.assertEqual(self.components.server_connection.call_count, 2)
        self.assertEqual(self.streamlit.session_state['gp_server_port'], 5127)
        self.assertIs(self.streamlit.session_state.cfg, cfg)
        self.configuration.load_persistent_cfg.assert_called_once_with()
        self.launch.assert_not_called()
        self.socket.assert_not_called()


class TestRoadmapServerConnection(unittest.TestCase):
    def setUp(self):
        import ast
        import uuid
        self.st = Mock()
        self.st.session_state = SessionState()
        self.st.sidebar = nullcontext()
        self.st.number_input.side_effect = lambda *args, **kwargs: kwargs['value']
        self.core = Mock()
        source = MAIN.parents[1] / 'streamlit_components.py'
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'server_connection')
        namespace = dict(st=self.st, uuid=uuid, core_components=self.core, DEFAULT_PORT=5025)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
        self.connect = namespace['server_connection']

    def test_default_and_custom_ports_survive_new_page_widgets(self):
        for port in (5025, 5127):
            with self.subTest(port=port):
                self.st.session_state.clear()
                if port != 5025:
                    self.st.session_state['gp_server_port'] = port
                self.assertEqual(self.connect(), port)
                self.assertEqual(self.st.session_state['gp_server_port'], port)
                self.assertEqual(self.st.number_input.call_args.kwargs['value'], port)
                # Non-widget state persists when Streamlit discards a page's widget state.
                self.assertEqual(self.connect(), port)
        self.assertEqual(self.core.adjust_PSE_status.call_count, 4)

    def test_port_switch_clears_cached_server_state_and_refreshes_before_controls(self):
        self.st.session_state.update(gp_server_port=5025, pse_jobs_status='paused',
                                     rpse_key='old-run', ppse_key='old-pause',
                                     _monitor_storage_path='/old', _monitor_last_status='paused',
                                     _browse_override='/old/archive', pse_dir='/local/project')
        self.st.number_input.side_effect = None
        self.st.number_input.return_value = 5127
        def refresh():
            self.assertEqual(self.st.session_state['gp_server_port'], 5127)
            self.assertEqual(self.st.session_state['pse_jobs_status'], 'failed')
            for key in ('_monitor_storage_path', '_monitor_last_status', '_browse_override'):
                self.assertNotIn(key, self.st.session_state)
            self.st.session_state['pse_jobs_status'] = 'running'
        self.core.adjust_PSE_status.side_effect = refresh
        self.assertEqual(self.connect(), 5127)
        self.assertEqual(self.st.session_state['pse_jobs_status'], 'running')
        self.assertNotEqual(self.st.session_state['rpse_key'], 'old-run')
        self.assertNotEqual(self.st.session_state['ppse_key'], 'old-pause')
        self.assertEqual(self.st.session_state['pse_dir'], '/local/project')

    def test_unreachable_new_port_does_not_unlock_configuration(self):
        self.st.session_state.update(gp_server_port=5025, pse_jobs_status='idle')
        self.st.number_input.side_effect = None
        self.st.number_input.return_value = 5127
        self.connect()
        self.assertEqual(self.st.session_state['pse_jobs_status'], 'failed')

    def test_same_port_preserves_archive_and_lifecycle_state_when_refresh_unavailable(self):
        self.st.session_state.update(gp_server_port=5127, pse_jobs_status='paused',
                                     _monitor_storage_path='/known', _browse_override='/archive')
        self.connect()
        self.assertEqual(self.st.session_state['pse_jobs_status'], 'paused')
        self.assertEqual(self.st.session_state['_monitor_storage_path'], '/known')
        self.assertEqual(self.st.session_state['_browse_override'], '/archive')


class PageStopped(Exception):
    """Stand-in for Streamlit's stop signal when executing the real page."""


class TestRoadmapFileSystemPage(unittest.TestCase):
    def setUp(self):
        self.streamlit = ModuleType('streamlit')
        self.streamlit.session_state = SessionState()
        self.streamlit.info = Mock()
        self.streamlit.stop = Mock(side_effect=PageStopped)
        self.streamlit.rerun = Mock()
        self.configuration = ModuleType('pse.configuration')
        self.configuration.save_persistent_cfg = Mock()
        self.fragments = Mock()
        self.components = ModuleType('pse.roadmap.streamlit_components')
        self.components.server_connection = Mock()
        datamanager = ModuleType('roadmap_datamanager')
        gui = ModuleType('roadmap_datamanager.gui')
        gui.streamlit_components = self.fragments
        datamanager.gui = gui
        self.enterContext(patch.dict(sys.modules, {
            'streamlit': self.streamlit, 'pse.configuration': self.configuration,
            'pse.roadmap.streamlit_components': self.components,
            'roadmap_datamanager': datamanager, 'roadmap_datamanager.gui': gui}))
        self.enterContext(patch.object(pse, 'configuration', self.configuration, create=True))
        self.enterContext(patch.object(pse.roadmap, 'streamlit_components', self.components, create=True))

    def test_nonidle_services_block_all_editing_and_persistence_before_configuration_access(self):
        for status in ('running', 'paused', 'ready', 'failed', 'pending PSE pause',
                       'pending PSE resume', 'pending PSE shutdown'):
            with self.subTest(status=status):
                # No cfg is needed to show the lock, including when local setup is absent.
                self.streamlit.session_state.clear()
                self.streamlit.session_state['pse_jobs_status'] = status
                self.streamlit.info.reset_mock()
                with self.assertRaises(PageStopped):
                    runpy.run_path(str(FILE_SYSTEM))
                self.streamlit.info.assert_called_once_with(
                    'Stop PSE before changing project or storage configuration.')
                self.assertEqual(self.fragments.mock_calls, [])
                self.configuration.save_persistent_cfg.assert_not_called()
                self.assertEqual(dict(self.streamlit.session_state), {'pse_jobs_status': status})

    def test_idle_or_unset_status_preserves_complete_file_system_workflow(self):
        for status in ('idle', None):
            with self.subTest(status=status):
                self.streamlit.session_state.clear()
                cfg = SimpleNamespace(dm_root=FILE_SYSTEM.parent, project='project',
                                      campaign='campaign', experiment='experiment', use_datalad=True)
                self.streamlit.session_state.update(cfg=cfg, user_root_dir=FILE_SYSTEM.parent)
                if status is not None:
                    self.streamlit.session_state['pse_jobs_status'] = status
                self.fragments.reset_mock()
                self.configuration.save_persistent_cfg.reset_mock()
                manager = object()
                self.fragments.UI_fragment_user.return_value = cfg
                self.fragments.UI_fragment_PCE.return_value = (cfg, True, False)
                self.fragments.UI_fragment_app_storage.return_value = (cfg, False)
                self.fragments.UI_fragment_datalad.return_value = (cfg, manager)
                self.fragments.UI_fragment_GIN_actions.return_value = (cfg, False)
                runpy.run_path(str(FILE_SYSTEM))
                self.assertEqual([call[0] for call in self.fragments.mock_calls], [
                    'UI_fragment_user', 'UI_fragment_PCE', 'UI_fragment_app_storage',
                    'UI_fragment_datalad', 'UI_fragment_GIN_actions'])
                self.assertEqual(self.configuration.save_persistent_cfg.call_count, 5)
                self.assertIs(self.streamlit.session_state.cfg, cfg)
                self.assertIs(self.streamlit.session_state.datamanager, manager)
                self.assertTrue(self.streamlit.session_state.data_folders_ready)
                self.assertEqual(self.streamlit.session_state.pse_dir,
                                 cfg.dm_root.resolve() / 'project/campaign/experiment/PSE')
                self.streamlit.info.assert_not_called()
                self.streamlit.stop.assert_not_called()
                self.streamlit.rerun.assert_not_called()

    def test_external_status_is_refreshed_before_allowing_file_system_edits(self):
        self.streamlit.session_state['pse_jobs_status'] = 'idle'
        self.components.server_connection.side_effect = lambda: self.streamlit.session_state.update(
            pse_jobs_status='running')
        with self.assertRaises(PageStopped):
            runpy.run_path(str(FILE_SYSTEM))
        self.components.server_connection.assert_called_once_with()
        self.assertEqual(self.fragments.mock_calls, [])
        self.configuration.save_persistent_cfg.assert_not_called()


class TestRoadmapMonitorArchives(unittest.TestCase):
    def render(self, page_path, *, info=None, known_path=None):
        streamlit = Mock()
        streamlit.session_state = SessionState()
        if known_path is not None:
            streamlit.session_state['_monitor_storage_path'] = str(known_path)
        streamlit.sidebar = nullcontext()
        streamlit.number_input.return_value = 5025
        streamlit.fragment.side_effect = lambda **kwargs: lambda function: function
        streamlit.columns.return_value = [Mock(), Mock(), Mock()]
        streamlit.selectbox.side_effect = lambda label, options, **kwargs: options[1]
        streamlit.button.return_value = False
        response = Mock(ok=True)
        response.json.return_value = info
        components = ModuleType('pse.roadmap.streamlit_components')
        components.server_connection = Mock(return_value=5127)
        namespace = {'__file__': str(page_path), '__name__': '__monitor_test__'}
        with patch.dict(sys.modules, {'streamlit': streamlit,
                                      'pse.roadmap.streamlit_components': components}), \
                patch.object(pse.roadmap, 'streamlit_components', components, create=True), \
                patch('requests.get', return_value=response if info is not None else None) as fetch:
            exec(compile(MONITOR.read_text(), str(MONITOR), 'exec'), namespace)
        components.server_connection.assert_called_once_with()
        self.assertTrue(fetch.call_args_list)
        for call in fetch.call_args_list:
            self.assertEqual(call.args[0], 'http://127.0.0.1:5127/get_info')
        return streamlit, namespace

    def test_offline_and_idle_monitor_browse_repository_fallback_after_relocation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            page = root / 'pse/roadmap/GUI/pages/3_PSE_Monitor.py'
            wrong_root = root / 'pse/roadmap/pse_runs'
            (wrong_root / 'wrong_archive').mkdir(parents=True)
            archive_root = root / 'pse_runs'
            for name in ('b_campaign', 'a_campaign'):
                (archive_root / name).mkdir(parents=True)
            (archive_root / 'ignore.txt').write_text('not an archive')
            for info in (None, {'has_service': False, 'status': None, 'storage_path': None}):
                with self.subTest(info=info):
                    st, namespace = self.render(page, info=info)
                    self.assertEqual(namespace['_PSE_RUNS_DIR'], archive_root)
                    st.selectbox.assert_called_once()
                    self.assertEqual(st.selectbox.call_args.kwargs['options'],
                                     [None, archive_root / 'a_campaign', archive_root / 'b_campaign'])
                    self.assertEqual(st.session_state['_browse_override'], archive_root / 'a_campaign')
                    self.assertIn(f'Browsing archive: `{archive_root / "a_campaign"}`',
                                  [call.args[0] for call in st.info.call_args_list])

    def test_live_and_cached_storage_parent_keep_precedence_over_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            page = root / 'pse/roadmap/GUI/pages/3_PSE_Monitor.py'
            (root / 'pse_runs/fallback_archive').mkdir(parents=True)
            active = root / 'custom_runs/live'
            archive = active.parent / 'archive'
            active.mkdir(parents=True)
            archive.mkdir()
            info = {'has_service': True, 'status': 'running', 'storage_path': str(active)}
            for cached in (False, True):
                with self.subTest(cached=cached):
                    st, _ = self.render(page, info=None if cached else info,
                                        known_path=active if cached else None)
                    self.assertEqual(st.selectbox.call_args.kwargs['options'], [None, archive])
                    self.assertEqual(st.session_state['_monitor_storage_path'], str(active))

    def test_missing_fallback_retains_empty_archive_view(self):
        with TemporaryDirectory() as directory:
            page = Path(directory).resolve() / 'pse/roadmap/GUI/pages/3_PSE_Monitor.py'
            st, _ = self.render(page)
            st.selectbox.assert_not_called()
            self.assertIsNone(st.session_state['_browse_override'])
            st.caption.assert_any_call('No archive directories found.')


class TestRoadmapSetupPage(unittest.TestCase):
    def setUp(self):
        self.streamlit = ModuleType('streamlit')
        self.streamlit.session_state = SessionState()
        self.streamlit.write = Mock()
        self.streamlit.info = Mock()
        self.streamlit.warning = Mock()
        self.streamlit.expander = Mock(side_effect=lambda *args: nullcontext())
        self.streamlit.stop = Mock(side_effect=PageStopped)
        self.configuration = ModuleType('pse.configuration')
        self.components = ModuleType('pse.streamlit_components')
        self.roadmap_components = ModuleType('pse.roadmap.streamlit_components')
        self.roadmap_components.server_connection = Mock()
        self.events = Mock()
        for name in ('start_of_script_business', 'monitor', 'pse_directory',
                     'parameter_input', 'run_control', 'end_of_script_business'):
            operation = Mock()
            setattr(self.components, name, operation)
            self.events.attach_mock(operation, name)
        self.roadmap_components.run_control = self.components.run_control
        self.enterContext(patch.dict(sys.modules, {
            'streamlit': self.streamlit, 'pse.configuration': self.configuration,
            'pse.streamlit_components': self.components,
            'pse.roadmap.streamlit_components': self.roadmap_components}))
        self.enterContext(patch.object(pse, 'configuration', self.configuration, create=True))
        self.enterContext(patch.object(pse, 'streamlit_components', self.components, create=True))
        self.enterContext(patch.object(pse.roadmap, 'streamlit_components', self.roadmap_components, create=True))

    def test_missing_folders_or_directory_keeps_monitor_and_skips_unsafe_setup(self):
        for state in ({}, {'data_folders_ready': False, 'pse_dir': None},
                      {'data_folders_ready': True, 'pse_dir': None},
                      {'data_folders_ready': False, 'pse_dir': Path('/private/tmp/pse-review')}):
            with self.subTest(state=state):
                self.streamlit.session_state.clear()
                self.streamlit.session_state.update(state)
                self.events.reset_mock()
                self.streamlit.info.reset_mock()
                with self.assertRaises(PageStopped):
                    runpy.run_path(str(SETUP))
                self.assertEqual([call[0] for call in self.events.mock_calls],
                                 ['start_of_script_business', 'monitor'])
                self.streamlit.info.assert_called_once()
                self.assertIn('File System', self.streamlit.info.call_args.args[0])

    def test_configured_page_retains_existing_setup_and_control_order(self):
        parameters = pd.DataFrame({'optimize': [True]})
        self.streamlit.session_state.update(
            data_folders_ready=True, pse_dir=Path('/private/tmp/pse-review'), opt_pars=parameters)
        runpy.run_path(str(SETUP))
        self.assertEqual([call[0] for call in self.events.mock_calls],
                         ['start_of_script_business', 'monitor', 'pse_directory',
                          'parameter_input', 'run_control', 'end_of_script_business'])
        self.components.run_control.assert_called_once_with(
            configuration=self.configuration, kwargs={'exp_par': parameters})
        self.streamlit.stop.assert_not_called()

    def test_existing_service_controls_do_not_require_local_setup_or_parameters(self):
        local_states = (
            {'data_folders_ready': False, 'pse_dir': None, 'cfg': None},
            {'data_folders_ready': True, 'pse_dir': Path('/private/tmp/pse-review'),
             'opt_pars': pd.DataFrame({'optimize': [False]})},
            {'opt_pars': pd.DataFrame({'optimize': []})},
        )
        for status in ('running', 'paused', 'ready', 'failed'):
            for state in local_states:
                with self.subTest(status=status, state=state):
                    self.streamlit.session_state.clear()
                    self.streamlit.session_state.update(state, pse_jobs_status=status)
                    self.events.reset_mock()
                    runpy.run_path(str(SETUP))
                    self.assertEqual([call[0] for call in self.events.mock_calls],
                                     ['start_of_script_business', 'monitor', 'run_control'])
                    self.components.run_control.assert_called_once_with(
                        configuration=self.configuration, kwargs=None)
                    self.streamlit.stop.assert_not_called()
                    self.streamlit.warning.assert_not_called()

    def test_monitor_status_controls_whether_local_startup_configuration_is_needed(self):
        self.streamlit.session_state.update(
            pse_jobs_status='idle', data_folders_ready=False, pse_dir=None)
        self.components.monitor.side_effect = lambda: self.streamlit.session_state.update(pse_jobs_status='paused')
        runpy.run_path(str(SETUP))
        self.components.run_control.assert_called_once_with(configuration=self.configuration, kwargs=None)
        self.components.pse_directory.assert_not_called()
        self.components.parameter_input.assert_not_called()
        self.components.end_of_script_business.assert_not_called()
        self.streamlit.stop.assert_not_called()

    def test_idle_new_start_still_requires_selected_parameters(self):
        for selected in ([False], []):
            with self.subTest(selected=selected):
                self.streamlit.session_state.update(
                    pse_jobs_status='idle', data_folders_ready=True,
                    pse_dir=Path('/private/tmp/pse-review'), opt_pars=pd.DataFrame({'optimize': selected}))
                self.events.reset_mock()
                self.streamlit.warning.reset_mock()
                with self.assertRaises(PageStopped):
                    runpy.run_path(str(SETUP))
                self.components.pse_directory.assert_called_once_with()
                self.components.parameter_input.assert_called_once_with()
                self.components.run_control.assert_not_called()
                self.components.end_of_script_business.assert_not_called()
                self.streamlit.warning.assert_called_once()


class TestRoadmapResumeControls(unittest.TestCase):
    def setUp(self):
        import ast
        import uuid
        self.streamlit = Mock()
        self.streamlit.session_state = dict(pse_jobs_status='paused', gp_server_port=5025,
                                           rpse_key='run', ppse_key='pause')
        self.run_column, self.pause_column = Mock(), Mock()
        self.run_column.toggle.return_value = True
        self.pause_column.toggle.return_value = False
        self.streamlit.columns.return_value = [self.run_column, self.pause_column]
        self.core = Mock()
        source = MAIN.parents[1] / 'streamlit_components.py'
        functions = [node for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == 'run_control']
        namespace = {'st': self.streamlit, 'uuid': uuid, 'core_components': self.core}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
        self.render = namespace['run_control']

    def test_resume_posts_only_resume_to_real_passive_http_handler(self):
        import ast
        import importlib.util
        from types import SimpleNamespace
        import requests

        broker = ModuleType('pse.roadmap.broker_worker')
        broker.PSEBrokerWorker = Mock()
        broker.PSEPointService = Mock()
        broker.ACQUISITION_FUNCTIONS = {}
        server_path = MAIN.parents[1] / 'gp_server.py'
        spec = importlib.util.spec_from_file_location('_roadmap_gui_resume_server', server_path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'pse.roadmap.broker_worker': broker}):
            spec.loader.exec_module(module)
        server = module.BrokerGpServer()
        model, pending = object(), {'trial': object()}
        service = SimpleNamespace(_paused=True, task_dict={'paused': True, 'status': 'running'},
                                  my_ae=model, _in_flight=pending)
        server.gpo = service
        server.task_dict.update(paused=True, cancelled=False)
        client, calls = server.app.test_client(), []

        def post(endpoint, port, payload):
            calls.append((endpoint, payload))
            raw = client.post(endpoint, json=payload)
            response = requests.Response()
            response.status_code = raw.status_code
            response._content = raw.data
            return response

        helper_path = MAIN.parents[2] / 'streamlit_components.py'
        functions = [node for node in ast.parse(helper_path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == 'resume_pse']
        namespace = {'requests': requests, 'communicate_post': post}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(helper_path), 'exec'), namespace)
        self.core.resume_pse = namespace['resume_pse']
        self.render(configuration=None, kwargs={'exp_par': object()})
        self.assertEqual(calls, [('/resume_pse', {})])
        self.assertFalse(service._paused)
        self.assertFalse(service.task_dict['paused'])
        self.assertIs(service.my_ae, model)
        self.assertIs(service._in_flight, pending)
        self.assertEqual(self.streamlit.session_state['pse_jobs_status'], 'pending PSE resume')
        self.streamlit.error.assert_not_called()
        self.streamlit.rerun.assert_called_once_with()
        self.core.run_control.assert_not_called()
        self.core.run_optimization_loop.assert_not_called()

    def test_failed_resume_stays_paused_and_retry_does_not_run_a_loop(self):
        self.core.resume_pse.side_effect = [False, True]
        self.render(configuration=None)
        self.assertEqual(self.streamlit.session_state['pse_jobs_status'], 'paused')
        self.assertNotEqual(self.streamlit.session_state['ppse_key'], 'pause')
        self.streamlit.error.assert_called_once()
        self.streamlit.rerun.assert_not_called()
        self.render(configuration=None)
        self.assertEqual(self.core.resume_pse.call_count, 2)
        self.assertEqual(self.streamlit.session_state['pse_jobs_status'], 'pending PSE resume')
        self.streamlit.rerun.assert_called_once_with()
        self.core.run_control.assert_not_called()
        self.core.run_optimization_loop.assert_not_called()

    def test_stop_while_paused_keeps_success_and_failure_handling(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                self.core.reset_mock()
                self.streamlit.rerun.reset_mock()
                self.streamlit.session_state['pse_jobs_status'] = 'paused'
                self.run_column.toggle.return_value = False
                self.core.stop_pse.return_value = stopped
                self.render(configuration=None)
                self.core.stop_pse.assert_called_once_with(5025)
                self.core.resume_pse.assert_not_called()
                self.core.run_optimization_loop.assert_not_called()
                self.assertEqual(self.streamlit.session_state['pse_jobs_status'],
                                 'pending PSE shutdown' if stopped else 'failure - PSE shutdown')
                self.streamlit.rerun.assert_called_once_with()

    def test_remaining_paused_sends_no_requests(self):
        self.pause_column.toggle.return_value = True
        self.render(configuration=None)
        self.core.resume_pse.assert_not_called()
        self.core.stop_pse.assert_not_called()
        self.core.run_control.assert_not_called()
        self.assertEqual(self.streamlit.session_state['pse_jobs_status'], 'paused')
        self.streamlit.rerun.assert_not_called()

    def test_nonpaused_controls_continue_to_use_shared_behavior(self):
        configuration, candidates, kwargs = object(), object(), {'exp_par': object()}
        for status in ('idle', 'running', 'failed', 'pending PSE resume'):
            with self.subTest(status=status):
                self.core.reset_mock()
                self.streamlit.session_state['pse_jobs_status'] = status
                self.render(configuration, gp_discrete_points=candidates, kwargs=kwargs)
                self.core.run_control.assert_called_once_with(
                    configuration=configuration, gp_discrete_points=candidates, kwargs=kwargs,
                    additional_acquisition_functions=('variance_target',))
                self.core.resume_pse.assert_not_called()
                self.core.run_optimization_loop.assert_not_called()
                self.streamlit.columns.assert_not_called()

    def test_ready_passive_service_never_offers_local_execution(self):
        for action in ('none', 'pause', 'stop'):
            with self.subTest(action=action):
                self.core.reset_mock()
                self.streamlit.rerun.reset_mock()
                self.streamlit.session_state['pse_jobs_status'] = 'ready'
                self.run_column.toggle.return_value = action != 'stop'
                self.pause_column.toggle.return_value = action == 'pause'
                self.render(configuration=None)
                self.core.run_control.assert_not_called()
                self.core.run_optimization_loop.assert_not_called()
                self.core.resume_pse.assert_not_called()
                if action == 'pause':
                    self.core.pause_pse.assert_called_once_with(5025)
                    self.assertEqual(self.streamlit.session_state['pse_jobs_status'], 'pending PSE pause')
                elif action == 'stop':
                    self.core.stop_pse.assert_called_once_with(5025)
                    self.assertEqual(self.streamlit.session_state['pse_jobs_status'], 'pending PSE shutdown')
                else:
                    self.core.pause_pse.assert_not_called()
                    self.core.stop_pse.assert_not_called()
                    self.streamlit.rerun.assert_not_called()
