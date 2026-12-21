"""Core File System page locking against refreshed server lifecycle status."""

import ast
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import requests

import pse


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'GUI/pages/1_File_System.py'


class SessionState(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class PageStopped(Exception):
    """Streamlit's stop signal when executing the real page without a runtime."""


class TestCoreFileSystemStatus(unittest.TestCase):
    def setUp(self):
        self.st = ModuleType('streamlit')
        self.st.session_state = SessionState(gp_server_port=5127, pse_jobs_status='idle',
                                             data_folders_ready=True)
        self.st.info = Mock()
        self.st.error = Mock()
        self.st.stop = Mock(side_effect=PageStopped)
        self.st.rerun = Mock()
        self.configuration = ModuleType('pse.configuration')
        self.configuration.save_persistent_cfg = Mock()
        self.fragments = Mock()
        datamanager = ModuleType('roadmap_datamanager')
        gui = ModuleType('roadmap_datamanager.gui')
        gui.streamlit_components = self.fragments
        datamanager.gui = gui
        self.components = ModuleType('pse.streamlit_components')
        source = ROOT / 'pse/streamlit_components.py'
        functions = [node for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.FunctionDef)
                     and node.name in {'adjust_PSE_status', 'start_of_script_business'}]
        self.fetch = Mock(return_value=SimpleNamespace(text='idle'))
        namespace = dict(st=self.st, communicate_get=self.fetch, requests=requests, uuid=uuid)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
        for name in ('adjust_PSE_status', 'start_of_script_business'):
            setattr(self.components, name, namespace[name])
        self.enterContext(patch.dict(sys.modules, {
            'streamlit': self.st, 'pse.configuration': self.configuration,
            'pse.streamlit_components': self.components, 'roadmap_datamanager': datamanager,
            'roadmap_datamanager.gui': gui}))
        self.enterContext(patch.object(pse, 'configuration', self.configuration, create=True))
        self.enterContext(patch.object(pse, 'streamlit_components', self.components, create=True))

    def configure_editing(self):
        cfg = SimpleNamespace(dm_root=ROOT, project='project', campaign='campaign',
                              experiment='experiment', use_datalad=True)
        manager = object()
        self.st.session_state.update(cfg=cfg, user_root_dir=ROOT)
        self.fragments.UI_fragment_user.return_value = cfg
        self.fragments.UI_fragment_PCE.return_value = (cfg, True, False)
        self.fragments.UI_fragment_app_storage.return_value = (cfg, False)
        self.fragments.UI_fragment_datalad.return_value = (cfg, manager)
        self.fragments.UI_fragment_GIN_actions.return_value = (cfg, False)
        return cfg, manager

    def test_fresh_nonidle_status_blocks_stale_idle_before_any_editing_or_saving(self):
        for status, expected in (('running', 'running'), ('paused', 'paused'), ('ready', 'ready'),
                                 ('pausing', 'pending PSE pause'), ('stopping', 'pending PSE shutdown'),
                                 ('failure - measurement', 'failed')):
            with self.subTest(status=status):
                self.st.session_state['pse_jobs_status'] = 'idle'
                self.fetch.return_value.text = status
                self.fetch.reset_mock()
                with self.assertRaises(PageStopped):
                    runpy.run_path(str(PAGE))
                self.fetch.assert_called_once_with('/get_status', 5127)
                self.assertEqual(self.st.session_state['pse_jobs_status'], expected)
                self.assertEqual(self.fragments.mock_calls, [])
                self.configuration.save_persistent_cfg.assert_not_called()
                self.st.rerun.assert_not_called()

    def test_fresh_idle_unlocks_stale_lock_and_retains_complete_editing_order(self):
        self.st.session_state['pse_jobs_status'] = 'paused'
        cfg, manager = self.configure_editing()
        events = Mock()
        events.attach_mock(self.fetch, 'fetch')
        events.attach_mock(self.fragments, 'fragments')
        runpy.run_path(str(PAGE))
        self.assertEqual(events.mock_calls[0].args, ('/get_status', 5127))
        self.assertEqual([call[0] for call in self.fragments.mock_calls], [
            'UI_fragment_user', 'UI_fragment_PCE', 'UI_fragment_app_storage',
            'UI_fragment_datalad', 'UI_fragment_GIN_actions'])
        self.assertEqual(self.configuration.save_persistent_cfg.call_count, 5)
        self.assertIs(self.st.session_state.cfg, cfg)
        self.assertIs(self.st.session_state.datamanager, manager)
        self.assertEqual(self.st.session_state.pse_dir, ROOT / 'project/campaign/experiment/PSE')
        self.assertEqual(self.st.session_state['pse_jobs_status'], 'idle')
        self.st.stop.assert_not_called()
        self.st.rerun.assert_not_called()

    def test_first_file_system_visit_initializes_state_before_refresh(self):
        del self.st.session_state['pse_jobs_status']
        self.fetch.return_value.text = 'running'
        with self.assertRaises(PageStopped):
            runpy.run_path(str(PAGE))
        self.assertEqual(self.st.session_state['pse_jobs_status'], 'running')
        self.assertTrue(self.st.session_state['configuration_reloaded'])
        self.fetch.assert_called_once_with('/get_status', 5127)

    def test_unavailable_server_preserves_existing_lock_policy(self):
        self.fetch.side_effect = requests.ConnectionError('offline')
        for cached in ('paused', 'idle'):
            with self.subTest(cached=cached):
                self.st.session_state['pse_jobs_status'] = cached
                self.st.error.reset_mock()
                if cached == 'paused':
                    with self.assertRaises(PageStopped):
                        runpy.run_path(str(PAGE))
                    self.assertEqual(self.fragments.mock_calls, [])
                    self.configuration.save_persistent_cfg.assert_not_called()
                else:
                    self.configure_editing()
                    runpy.run_path(str(PAGE))
                    self.assertEqual(self.configuration.save_persistent_cfg.call_count, 5)
                self.assertEqual(self.st.session_state['pse_jobs_status'], cached)
                self.st.error.assert_called_once()

    def test_no_configured_port_skips_refresh_and_keeps_existing_idle_workflow(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                self.st.session_state['gp_server_port'] = None
                if missing:
                    del self.st.session_state['gp_server_port']
                self.configure_editing()
                runpy.run_path(str(PAGE))
                self.fetch.assert_not_called()
                self.st.stop.assert_not_called()
