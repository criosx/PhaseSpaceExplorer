"""ROADMAP GUI controls for passive services, sharing core widgets and HTTP helpers."""

import uuid

import streamlit as st

from pse import streamlit_components as core_components

DEFAULT_PORT = 5025


def server_connection():
    """
    Select the external local broker server shared by all ROADMAP GUI pages.

    Keep the configured port outside widget state so page navigation preserves
    it. Forget server-specific cached state on a port change and refresh lifecycle
    status before rendering controls. This does not start or stop a server.

    :return: (int) Selected BrokerGpServer HTTP port, defaulting to 5025.
    """
    previous = st.session_state.get('gp_server_port', DEFAULT_PORT)
    with st.sidebar:
        st.header('Connection')
        port = st.number_input('GP server port', min_value=1024, max_value=65535,
                               value=previous, step=1, format='%d')
        st.caption(f'External BrokerGpServer on 127.0.0.1; default port: {DEFAULT_PORT}')
    st.session_state['gp_server_port'] = port
    st.session_state.setdefault('pse_jobs_status', 'idle')
    st.session_state.setdefault('configuration_reloaded', True)
    st.session_state.setdefault('rpse_key', str(uuid.uuid4()))
    st.session_state.setdefault('ppse_key', str(uuid.uuid4()))
    if port != previous:
        for key in ('_monitor_storage_path', '_monitor_last_status', '_browse_override'):
            st.session_state.pop(key, None)
        # Stay locked if the new server cannot confirm its lifecycle state.
        st.session_state['pse_jobs_status'] = 'failed'
        st.session_state['rpse_key'] = str(uuid.uuid4())
        st.session_state['ppse_key'] = str(uuid.uuid4())
    core_components.adjust_PSE_status()
    return port


def run_control(configuration, gp_discrete_points=None, kwargs=None):
    """
    Render ROADMAP controls without launching a local optimization loop.

    Resume only unpauses the retained service; external broker commands drive its
    suggestions and results. Keep failed-resume controls paused and available for
    retry or Stop. A ready passive service supports Stop/Pause without a local
    execution retry. Other lifecycle states retain shared controls; idle GP settings
    add ROADMAP's variance_target choice. Configuration and startup kwargs are
    not used while paused.
    :param configuration: (module or None) Shared configuration helpers for idle startup settings.
    :param gp_discrete_points: (array-like or None, default None) Candidates forwarded to shared controls.
    :param kwargs: (dict or None, default None) Startup overrides forwarded to shared controls.

    :return: no return value
    """
    if st.session_state['pse_jobs_status'] not in {'paused', 'ready'}:
        core_components.run_control(configuration=configuration,
                                    gp_discrete_points=gp_discrete_points, kwargs=kwargs,
                                    additional_acquisition_functions=('variance_target',))
        return

    st.info('Stop PSE before changing configuration. Resume keeps the current settings and model.')
    was_paused = st.session_state['pse_jobs_status'] == 'paused'
    port = st.session_state['gp_server_port']
    run_column, pause_column = st.columns([1, 1])
    run = run_column.toggle('Run PSE', value=True, key=st.session_state['rpse_key'])
    paused = pause_column.toggle('Pause PSE', disabled=not run, value=was_paused,
                                 key=st.session_state['ppse_key'])
    status = st.session_state['pse_jobs_status']
    if not run:
        status = ('pending PSE shutdown' if core_components.stop_pse(port)
                  else 'failure - PSE shutdown')
    elif was_paused and not paused:
        # ROADMAP resumes externally driven point requests, not Gp.run().
        if core_components.resume_pse(port):
            status = 'pending PSE resume'
        else:
            st.error('PSE could not confirm resume. Retry or stop PSE.')
            st.session_state['ppse_key'] = str(uuid.uuid4())
    elif not was_paused and paused:
        status = ('pending PSE pause' if core_components.pause_pse(port)
                  else 'failure - PSE pause')
    previous_status = st.session_state['pse_jobs_status']
    st.session_state['pse_jobs_status'] = status
    if status != previous_status:
        st.rerun()
