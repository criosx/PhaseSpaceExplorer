"""Core setup page guards without loading optional GUI dependencies."""

from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import pse


PAGE = Path(__file__).resolve().parents[1] / 'GUI/pages/2_Phase_Space_Explorer.py'


class PageStopped(Exception):
    """Stand-in for Streamlit's stop signal."""


class TestCoreSetupDirectoryGuard(unittest.TestCase):
    def setUp(self):
        self.st = ModuleType('streamlit')
        self.st.session_state = dict(pse_jobs_status='idle', data_folders_ready=True, cfg=object())
        self.st.write = Mock()
        self.st.info = Mock()
        self.st.expander = Mock(side_effect=lambda *args: nullcontext())
        self.st.stop = Mock(side_effect=PageStopped)
        self.configuration = ModuleType('pse.configuration')
        self.components = ModuleType('pse.streamlit_components')
        self.events = Mock()
        for name in ('start_of_script_business', 'monitor', 'pse_directory', 'parameter_input',
                     'run_control', 'end_of_script_business'):
            operation = Mock()
            setattr(self.components, name, operation)
            self.events.attach_mock(operation, name)
        self.enterContext(patch.dict(sys.modules, {
            'streamlit': self.st, 'pse.configuration': self.configuration,
            'pse.streamlit_components': self.components}))
        self.enterContext(patch.object(pse, 'configuration', self.configuration, create=True))
        self.enterContext(patch.object(pse, 'streamlit_components', self.components, create=True))

    def calls(self):
        return [call[0] for call in self.events.mock_calls]

    def test_missing_or_none_directory_stops_configured_idle_setup_before_widgets_and_saves(self):
        for missing in (True, False):
            with self.subTest(missing=missing):
                if not missing:
                    self.st.session_state['pse_dir'] = None
                self.events.reset_mock()
                self.st.info.reset_mock()
                with self.assertRaises(PageStopped):
                    runpy.run_path(str(PAGE))
                self.assertEqual(self.calls(), ['start_of_script_business', 'monitor'])
                self.st.info.assert_called_once_with(
                    'Set up project folders in the File System tab before configuring PSE.')

    def test_valid_directory_preserves_setup_control_and_save_order(self):
        self.st.session_state.update(pse_dir=Path('/private/tmp/pse-review'), opt_pars=object())
        runpy.run_path(str(PAGE))
        self.assertEqual(self.calls(), ['start_of_script_business', 'monitor', 'pse_directory',
                                       'parameter_input', 'run_control', 'end_of_script_business'])
        self.components.run_control.assert_called_once_with(
            configuration=self.configuration, kwargs={'exp_par': self.st.session_state['opt_pars']})
        self.st.stop.assert_not_called()

    def test_nonidle_controls_remain_available_without_directory_or_local_setup(self):
        for status in ('running', 'paused', 'ready', 'failed', 'pending PSE shutdown'):
            with self.subTest(status=status):
                self.st.session_state.update(pse_jobs_status=status, pse_dir=None,
                                             cfg=None, data_folders_ready=False)
                self.events.reset_mock()
                runpy.run_path(str(PAGE))
                self.assertEqual(self.calls(), ['start_of_script_business', 'monitor', 'run_control'])
                self.components.run_control.assert_called_once_with(configuration=self.configuration, kwargs=None)
                self.st.stop.assert_not_called()

    def test_preexisting_incomplete_setup_keeps_its_existing_run_controls(self):
        for folders, cfg in ((False, object()), (True, None), (False, None)):
            with self.subTest(folders=folders, cfg=cfg):
                self.st.session_state.update(data_folders_ready=folders, cfg=cfg, pse_dir=None)
                self.events.reset_mock()
                runpy.run_path(str(PAGE))
                self.assertEqual(self.calls(), ['start_of_script_business', 'monitor', 'run_control'])
                self.st.stop.assert_not_called()

    def test_guard_uses_status_refreshed_by_monitor(self):
        self.components.monitor.side_effect = lambda: self.st.session_state.update(pse_jobs_status='paused')
        runpy.run_path(str(PAGE))
        self.assertEqual(self.calls(), ['start_of_script_business', 'monitor', 'run_control'])
        self.st.stop.assert_not_called()
