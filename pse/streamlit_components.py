from datetime import datetime
import json
import numpy as np
import os
import pandas
from pathlib import Path
import pickle
import requests
import shutil
import streamlit as st
import time
import uuid

from roadmap_datamanager.gui.streamlit_components import file_browser_button

import pse.configuration


def _copy_directory_contents(src_dir: Path, dst_dir: Path):
    """Copy all files and folders inside src_dir into dst_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src_item in src_dir.iterdir():
        dst_item = dst_dir / src_item.name
        if src_item.is_dir():
            shutil.copytree(src_item, dst_item)
        else:
            shutil.copy2(src_item, dst_item)

def adjust_PSE_status():
    """
    Synchronize GUI lifecycle state with the server, including unpaused readiness.
    Preserve configuration locks until the server reports idle. Request a full
    rerender when the controls must change; result counts do not determine state.
    Failures enter a stoppable failed state instead of retaining a pending state.
    Apply recognized server states on the first successful poll, including idle
    after an acknowledged start or resumed loop finishes before polling.

    :return: (bool) True when the main Streamlit script should rerun.
    """
    if st.session_state['gp_server_port'] is None:
        return False

    try:
        status = communicate_get('/get_status', st.session_state['gp_server_port']).text
    except requests.exceptions.RequestException:
        st.error('PSE status is unavailable. Existing lifecycle controls remain available.')
        return False
    current = st.session_state['pse_jobs_status']
    if 'failure' in status:
        st.error(status)
        status = 'failed'

    status = {'pausing': 'pending PSE pause', 'stopping': 'pending PSE shutdown'}.get(status, status)
    if status not in {'idle', 'running', 'paused', 'ready', 'failed',
                      'pending PSE pause', 'pending PSE shutdown'} or status == current:
        return False
    st.session_state['pse_jobs_status'] = status
    st.session_state['rpse_key'] = str(uuid.uuid4())
    st.session_state['ppse_key'] = str(uuid.uuid4())
    return True


def clear_project_data(everything=False):
    """
    Deletes contents from the PSE directory. If everything is True, the entire directory content is deleted. Otherwise,
    only the results and plots directories are removed.

    :param everything: (bool) whether to delete the entire directory contents or only the results and plots directories.
                        Defaults to False.
    :return: No return value.
    """
    def _rmdir(directory_path):
        # Check if the directory exists
        if not directory_path.is_dir():
            print(f"The directory '{str(directory_path)}' is not a directory.")
            return

        for entry in directory_path.iterdir():
            try:
                if entry.is_file():
                    os.remove(entry)  # Remove the file
                elif entry.is_dir():
                    shutil.rmtree(entry)  # Remove the subdirectory and its contents
            except Exception as e:
                print(f"Failed to delete {entry}: {e}")

    project_dir = st.session_state['pse_dir']
    if project_dir is None:
        return
    project_dir = Path(project_dir).expanduser().resolve()
    if everything:
        _rmdir(project_dir)
    else:
        result_dir = project_dir / 'results'
        plots_dir = project_dir / 'plots'
        _rmdir(result_dir)
        _rmdir(plots_dir)


def communicate_post(endpoint, port, data):
    """
    Communicate with GP server.
    :param endpoint: endpoint
    :param port: port
    :param data: data as a dict or JSON
    :return: server response in JSON format
    """
    print('\n')
    print('Submitting data to endpoint {}.'.format(endpoint))
    url = 'http://127.0.0.1:' + str(port) + endpoint
    print('Connecting to server with the following url: {}'.format(url))
    headers = {'Content-Type': 'application/json'}
    response = requests.post(url, headers=headers, json=data)
    print(response, response.text)
    return response


def communicate_get(endpoint, port):
    """
    Communicate with GP server via GET.
    :param endpoint: endpoint
    :param port: port
    :return: server response in JSON format
    """
    print('\n')
    print('Submitting data to endpoint {}.'.format(endpoint))
    url = 'http://127.0.0.1:' + str(port) + endpoint
    print('Connecting to server with the following url: {}'.format(url))
    response = requests.get(url)
    print(response, response.text)
    return response

def pause_pse(port):
    """
    Pauses the Gaussian Process phase space exploration, PSE (also supports grid search). Results are
    saved in the pse_dir directory. Returns a success flag.
    :param port: port number for GP server
    :return: (Bool) success flag.
    """
    try:
        communicate_get('/pause_pse', port)
    except requests.exceptions.ConnectionError:
        return False

    return True


def resume_pse(port):
    """
    Unpause the retained optimizer using its unchanged configuration and model.
    :param port: (int) Port of the running GP server.

    :return: (bool) True if the server accepts resume, False on request failure or refusal.
    """
    try:
        response = communicate_post('/resume_pse', port, {})
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return False

    return response.text == 'PSE resumed'


def run_optimization_loop(port):
    """
    Launch execution on the retained unpaused optimizer without changing configuration.
    :param port: (int) Port of the GP server.

    :return: (bool) True if the server accepts loop execution, False on request failure or refusal.
    """
    try:
        response = communicate_post('/run_pse', port, {})
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return False
    return response.text == 'PSE loop started'


def run_pse(port, **kwargs):
    """
    Start a new optimizer using the selected file recovery and pending-trial policy.
    :param port: (int) Port of the GP server.
    :param kwargs: (any) Constructor settings including restart and keep_in_flight.

    :return: (bool) True if the server accepts startup, False on request failure or refusal.
    """
    try:
        response = communicate_post('/start_pse', port, kwargs)
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return False
    return response.text == 'PSE started'


def _prepare_startup_configuration(kwargs, reuse_points=False):
    """
    Validate exploration parameter selection and prepare a new-start request.
    Copy the configuration so dataframe serialization and candidate-file selection
    never mutate the caller's settings. Detailed optimizer validation remains on the server.
    :param kwargs: (dict or None) Optional constructor settings containing exp_par for a new start.
    :param reuse_points: (bool, default False) Load the project's saved evaluation points when True.

    :return: (dict) New constructor payload with exploration parameters serialized as records.
             Invalid or missing parameter selection raises ValueError.
    """
    if not isinstance(kwargs, dict) or kwargs.get('exp_par') is None:
        raise ValueError('Provide exploration parameters before starting PSE.')
    try:
        parameters = pandas.DataFrame(kwargs['exp_par'])
    except (TypeError, ValueError) as error:
        raise ValueError('Exploration parameters must be a dataframe or compatible records.') from error
    if (parameters.empty or 'optimize' not in parameters
            or not parameters['optimize'].eq(True).any()):
        raise ValueError('Select at least one parameter to optimize before starting PSE.')
    payload = dict(kwargs)
    payload['exp_par'] = parameters.to_dict(orient='records')
    if reuse_points:
        payload['gp_discrete_points'] = 'default file'
    return payload


def start_stop_optimization(kwargs=None):
    """
    Render run/pause controls and submit lifecycle requests to the GP server.
    GUI unpause explicitly resumes and then launches the loop. If launch fails,
    retain ready controls for retry or stop without reapplying resume.
    Startup/runtime failures keep Stop available and configuration locked until
    the server confirms cleanup. A failed optimizer must stop before a fresh start.
    Parameter selection is validated and serialized only when an idle optimizer
    is explicitly started; existing-object lifecycle actions require no kwargs.
    :param kwargs: (dict or None, default None) Constructor configuration forwarded only to startup,
                   including exp_par, storage_path, restart, keep_in_flight, and iteration settings.

    :return: no return value
    """
    port = st.session_state['gp_server_port']
    jstatus = st.session_state['pse_jobs_status']
    failed = jstatus == 'failed' or jstatus.startswith('failure')
    reuse_points = False
    if jstatus == 'idle':
        directory = kwargs.get('storage_path') if isinstance(kwargs, dict) else None
        if directory is None:
            directory = st.session_state.get('pse_dir')
        if (isinstance(directory, (str, os.PathLike))
                and os.path.isfile(os.path.join(directory, 'evaluation_points.json'))):
            reuse_points = st.checkbox('Reuse saved evaluation points', value=True)

    col_opt_5, col_opt_6 = st.columns([1, 1])

    # find presets in case of first run
    if jstatus in {'running', 'ready'} or failed:
        rpse_first = True
        ppse_first = False
    elif jstatus == 'paused':
        rpse_first = True
        ppse_first = True
    else:
        rpse_first = False
        ppse_first = False

    # force rerendering of toggle widgets
    rpse_key = st.session_state['rpse_key']
    ppse_key = st.session_state['ppse_key']

    rpse = col_opt_5.toggle('Run PSE', value=rpse_first, key=rpse_key)
    ppse = col_opt_6.toggle('Pause PSE', disabled=(not rpse or failed), value=ppse_first, key=ppse_key)

    if failed:
        st.info('PSE failed. Turn off Run PSE to stop it before starting again.')
        if not rpse:
            if stop_pse(port):
                jstatus = 'pending PSE shutdown'
            else:
                jstatus = 'failed'
                st.error('PSE could not stop. Retry Stop before starting again.')
    elif jstatus == 'running':
        if not rpse:
            if stop_pse(port):
                jstatus = 'pending PSE shutdown'
            else:
                jstatus = 'failure - PSE shutdown'
        elif ppse:
            if pause_pse(port):
                jstatus = 'pending PSE pause'
            else:
                jstatus = 'failure - PSE pause'
    elif jstatus == 'idle':
        if rpse and not ppse:
            try:
                payload = _prepare_startup_configuration(kwargs, reuse_points=reuse_points)
            except ValueError as error:
                st.warning(str(error))
                st.session_state['rpse_key'] = str(uuid.uuid4())
                return
            if run_pse(port, **payload):
                jstatus = 'pending PSE startup'
            else:
                jstatus = 'failure - PSE startup'
    elif jstatus == 'paused':
        if not rpse:
            if stop_pse(port):
                jstatus = 'pending PSE shutdown'
            else:
                jstatus = 'failure - PSE shutdown'
        elif not ppse:
            if resume_pse(port):
                if run_optimization_loop(port):
                    jstatus = 'pending PSE resume'
                else:
                    jstatus = 'ready'
                    st.error('PSE resumed, but optimization could not restart. Retry or stop PSE.')
            else:
                st.error('PSE could not confirm resume. Retry or stop PSE.')
                st.session_state['ppse_key'] = str(uuid.uuid4())

    elif jstatus == 'ready':
        if not rpse:
            jstatus = 'pending PSE shutdown' if stop_pse(port) else 'failure - PSE shutdown'
        elif ppse:
            jstatus = 'pending PSE pause' if pause_pse(port) else 'failure - PSE pause'
        else:
            st.info('Optimization is ready to run. Retry to continue, or turn off Run PSE to stop.')
            if st.button('Retry optimization'):
                if run_optimization_loop(port):
                    jstatus = 'pending PSE resume'
                else:
                    st.error('Optimization could not restart. Retry or stop PSE.')

    previous_status = st.session_state['pse_jobs_status']
    st.session_state['pse_jobs_status'] = jstatus
    if jstatus != previous_status:
        st.rerun()


def stop_pse(port):
    """
    Request optimizer cleanup and distinguish accepted Stop from HTTP/request failure.
    :param port: (int) Port of the GP server.

    :return: (bool) True if Stop completed, already completed, or is already in progress.
             False if cleanup was rejected, failed, or could not be confirmed.
    """
    try:
        response = communicate_get('/stop_pse', port)
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return False
    return response.text in {'PSE stopped', 'PSE was already stopped.', 'PSE is already stopping.'}


# --------------  components ---------------------
def start_of_script_business():
    """
    Initialize GUI lifecycle state without blocking controls on missing startup folders.
    Folder setup is needed for new-start settings, not control of an existing optimizer.

    :return: no return value
    """
    if (not st.session_state.get('data_folders_ready', False)
            and st.session_state.get('pse_jobs_status', 'idle') == 'idle'):
        st.info("Files and Folders not set up. Please visit the File System tab.")

    if 'pse_jobs_status' not in st.session_state:
        # valid job status values: pending, idle, running, failure, (down)
        st.session_state['pse_jobs_status'] = 'idle'

        # Jobs status values for PSE
        # down - no answer from server
        # idle - server up, instruments not initialized
        # instruments initialized - PSE ready to go
        # running - PSE running
        # paused - PSE paused

        # pending PSE startup -
        # pending PSE shutdown -
        # pending PSE pause -
        # pending PSE resume -

        # we are running the script the first time, and have reloaded the configuration
        st.session_state['configuration_reloaded'] = True


def clear_project_data_dialog(everything=False):
    col_pse_cpdd_1, col_pse_cpdd_2 = st.columns([3, 1])
    with col_pse_cpdd_1:
        st.info("Project directory: {}".format(st.session_state['pse_dir']))
    with col_pse_cpdd_2:
        file_browser_button(st.session_state['pse_dir'])
        if st.button('Clear Project Data', disabled=(st.session_state['pse_jobs_status'] == 'running'),
                     width='stretch'):
            clear_project_data(everything=everything)
            st.rerun()

@st.fragment(run_every=60)
def monitor():
    """
    Display server lifecycle status, persisted observations, pending trials, and plots.
    Observation counts describe progress; only server status controls lifecycle state.
    Grid coordinates come from saved result metadata, falling back to cell indices
    when metadata is absent. Locally loaded startup parameters are not required.

    :return: no return value
    """
    # list jobs status
    st.info('Server port: {}'.format(st.session_state['gp_server_port']))
    if adjust_PSE_status():
        st.rerun()
    st.info('Job status: {}'.format(st.session_state['pse_jobs_status']))

    # List to store paths to .png files
    png_files = []
    if isinstance(st.session_state.get('pse_dir'), (str, os.PathLike)):

        # List current iterations to be worked on
        ci_path = os.path.join(st.session_state['pse_dir'], 'results', 'current_iterations.pkl')
        if os.path.exists(ci_path):
            with open(ci_path, 'rb') as file:
                df_ci = pandas.DataFrame(pickle.load(file))
            st.text("Current measurements in progress:")
            st.dataframe(df_ci, hide_index=True)

        res_path_gpcam = os.path.join(st.session_state['pse_dir'], 'results', 'gpCAMstream.pkl')
        res_path_grid = os.path.join(st.session_state['pse_dir'], 'results', 'pse_grid_results.pkl')
        if os.path.exists(res_path_gpcam):
            with open(res_path_gpcam, 'rb') as file:
                df_res_gpcam = pandas.DataFrame(pickle.load(file))
            st.text("Finished measurements:")
            st.dataframe(df_res_gpcam, hide_index=False, width='stretch')

        elif os.path.exists(res_path_grid):
            with open(res_path_grid, 'rb') as file:
                res_grid = pickle.load(file)
            index_combinations = np.array(list(np.ndindex(res_grid.shape)))
            values = res_grid.flatten()

            var_path_grid = os.path.join(st.session_state['pse_dir'], 'results', 'pse_grid_variances.pkl')
            variances = None
            if os.path.exists(var_path_grid):
                with open(var_path_grid, 'rb') as file:
                    var_grid = pickle.load(file)
                variances = var_grid.flatten()

            try:
                with open(os.path.join(st.session_state['pse_dir'], 'results', 'pse_grid_results.json')) as file:
                    metadata = json.load(file)
            except (OSError, ValueError):
                metadata = {}
            axes = metadata.get('axes') if isinstance(metadata, dict) else None
            names = metadata.get('param_names') if isinstance(metadata, dict) else None
            if (isinstance(axes, list) and len(axes) == res_grid.ndim
                    and all(isinstance(axis, list) and len(axis) == size
                            for axis, size in zip(axes, res_grid.shape))
                    and isinstance(names, list) and len(names) == res_grid.ndim
                    and all(isinstance(name, str) for name in names)):
                coordinates = np.stack([np.asarray(axis)[index_combinations[:, i]]
                                        for i, axis in enumerate(axes)], axis=-1)
            else:
                coordinates = index_combinations
                names = [f'index_{i}' for i in range(res_grid.ndim)]
            df_res_grid = pandas.DataFrame(coordinates, columns=names)
            df_res_grid["result"] = values
            if variances is not None:
                df_res_grid["sigma"] = np.sqrt(np.where(variances >= 0, variances, np.nan))
            st.text("Measurement Results:")
            st.dataframe(df_res_grid, hide_index=False, width='stretch')
            st.download_button(
                label="Download CSV",
                data=df_res_grid.to_csv(index=False),
                file_name="pse_grid_results.csv",
                mime="text/csv",
            )

        else:
            st.text("No results to show.")

        figure_path = Path(st.session_state['pse_dir']).expanduser().resolve() / 'plots'
        if figure_path.is_dir():
            png_files.extend(
                file for file in figure_path.iterdir()
                if file.is_file() and file.suffix.lower() == '.png'
            )

    for file in png_files:
        try:
            st.image(file, width='stretch')
        except FileNotFoundError:
            pass

    if st.button('Update job monitor'):
        pass

def pse_directory(identifier:str='PSE', st_directory_identifier:str='pse_dir'):
    """
    Render directory archival and restoration controls while optimization is idle.
    :param identifier: (string, default "PSE") Prefix used for archive directory names.
    :param st_directory_identifier: (string, default "pse_dir") Session key holding the optimization directory.

    :return: no return value
    """
    if st.session_state['pse_jobs_status'] != 'idle':
        st.info('Stop PSE before modifying or restoring the optimization directory.')
        return
    clear_project_data_dialog(everything=True)

    pse_dir = Path(st.session_state[st_directory_identifier]).expanduser().resolve()
    archive_root = pse_dir.parent
    cfg: pse.configuration.DataManagerConfig = st.session_state['cfg']   # configuration

    col_opt_a1, col_opt_a2 = st.columns([3, 1])
    if (pse_dir / 'results').is_dir():
        archive_name = col_opt_a1.text_input(
            "Name of archive directory:",
            value= identifier + " archive " + datetime.now().strftime("%Y_%m_%d"),
        )
        if archive_name.startswith(identifier + ' archive'):
            archive_dir = archive_root / archive_name
        else:
            archive_dir = archive_root / (identifier + archive_name)

        if archive_dir.is_dir():
            col_opt_a1.info('Archive exists.')
        if col_opt_a2.button("Create archive of optimization directory", disabled=archive_dir.is_dir()):
                shutil.copytree(str(Path(pse_dir)), archive_dir)
                # save subset of configuration data class members to the archive dir
                cfg.save_subset(path=archive_dir / 'config.json', groups=("pse",))
                col_opt_a2.success('Optimization directory archived.')
    else:
        col_opt_a1.info("The optimization directory does not contain results.")

        archives = sorted(
            p for p in archive_root.iterdir()
            if p.is_dir()
            and p != pse_dir
            and p.name.startswith(identifier + " archive")
        )

        if archives:
            col_opt_a3, col_opt_a4 = st.columns([3, 1])
            archive_names = [p.name for p in archives]

            archive_name = col_opt_a3.selectbox(
                "Archive to restore",
                archive_names,
                index=None,
                placeholder="Choose an archive...",
                key="restore_archive_name",
            )

            if archive_name:
                if col_opt_a4.button("Restore archive"):
                    archive_dir = archive_root / archive_name
                    clear_project_data(everything=True)
                    _copy_directory_contents(archive_dir, pse_dir)
                    # reload PSE-related config entries
                    cfg.load_subset(path=archive_dir / 'config.json', groups=("pse",))
                    st.session_state['configuration_reloaded'] = True
                    col_opt_a4.success("Archive restored.")
                    time.sleep(1)
                    st.rerun()

@st.fragment
def parameter_input():
    """
    Render exploration parameters and lock editing while running or paused.

    :return: no return value
    """
    if st.session_state.configuration_reloaded:
        st.session_state['pse_input_widget_key'] = uuid.uuid4()
        if st.session_state.cfg.pse_opt_pars:
            df_opt_pars = pandas.DataFrame(st.session_state.cfg.pse_opt_pars)
            st.session_state['opt_pars_original'] = df_opt_pars
    if 'opt_pars_original' not in st.session_state:
        # TODO implement parameter data frame initializion
        df_opt_pars = {'name': ['lipid1', 'lipid2', 'lipid3', 'lipid concentration'],
                       'type': ['compound', 'compound', 'compound', 'parameter'], 'value': [1.0, 1.0, 1.0, 5.0],
                       'lower_opt': 0.0, 'upper_opt': 1.0, 'optimize': False, 'step_opt': 0.01}
        st.session_state['opt_pars_original'] = pandas.DataFrame(df_opt_pars)
    df_opt_pars_original = st.session_state['opt_pars_original']
    parameters_edited = st.data_editor(
        df_opt_pars_original,
        key=st.session_state['pse_input_widget_key'],
        disabled=True if st.session_state['pse_jobs_status'] != 'idle' else ["_index"],
        num_rows='dynamic',
        column_order=["name", "type", "value", "optimize", "lower_opt", "upper_opt",
                      "step_opt"],
        column_config={
            'name': 'name',
            'type': st.column_config.SelectboxColumn(
                "type",
                help="Variable type",
                options=['compound', 'parameter']
            ),
            'lower_opt': 'lower opt',
            'upper_opt': 'upper',
            'optimize': 'optimize',
            'step_opt': 'step'
        }
    )
    st.session_state['opt_pars'] = parameters_edited
    st.session_state.cfg.pse_opt_pars = parameters_edited.to_dict(orient='records')

def run_control(configuration, gp_discrete_points=None, kwargs=None, *, additional_acquisition_functions=()):
    """
    Render existing-object lifecycle controls without loading startup configuration.
    Render settings and restart options only while idle with local configuration
    available. Parameter validation occurs only on an explicit new Start request.
    Unsupported saved acquisition names show a warning and default to variance,
    allowing a supported selection through the normal configuration save path.
    :param configuration: (module or None) Configuration helpers needed only for editable startup settings.
    :param gp_discrete_points: (array-like or None, default None) Optional discrete candidate positions.
    :param kwargs: (dict or None, default None) Constructor overrides for application-specific startup.
    :param additional_acquisition_functions: (sequence of str, default ()) Extra acquisition names
                                            appended to the idle GP editor; core choices are unchanged by default.

    :return: no return value
    """

    locked = st.session_state['pse_jobs_status'] != 'idle'
    if locked:
        st.info('Stop PSE before changing configuration. Resume keeps the current settings and model.')
        start_stop_optimization()
        return
    if st.session_state.get('cfg') is None or not st.session_state.get('data_folders_ready', True):
        start_stop_optimization(kwargs)
        return

    col_opt_rc3, col_opt_rc4 = st.columns([1, 1])

    # optimizer GPCam vs. grid
    opts = ['gpcam', 'grid', ]
    idx = opts.index(st.session_state.cfg.optimizer)
    opt_optimizer = col_opt_rc3.selectbox(
        label="optimizer",
        options=opts,
        index=idx,
        disabled=locked
    )
    st.session_state.cfg.optimizer = opt_optimizer

    if opt_optimizer == 'gpcam':
        gp_iter = col_opt_rc3.number_input('GP iterations', min_value=20, value=st.session_state.cfg.gp_iterations,
                                         format='%i', step=100, disabled=locked)
        init_iter = col_opt_rc3.number_input('Initial Measurments', min_value=1,
                                           value=st.session_state.cfg.initial_iterations, format='%i', step=1,
                                           disabled=locked)
        opts = ['variance', 'ucb', 'lcb', 'maximum', 'minimum', 'gradient', 'total correlation', 'expected improvement',
                'probability of improvement', 'relative information entropy', 'relative information entropy set',
                'target probability']
        opts.extend(name for name in additional_acquisition_functions if name not in opts)
        saved_acq = st.session_state.cfg.acquisition_function
        if saved_acq in opts:
            idx = opts.index(saved_acq)
        else:
            st.warning(f'Saved GP acquisition function {saved_acq!r} is not supported by this GUI. '
                       "Choose a supported function below; the default is 'variance'.")
            idx = 0
        opt_acq = col_opt_rc3.selectbox("GP acquisition function", opts, index=idx, disabled=locked)
        st.session_state.cfg.gp_iterations = gp_iter
        st.session_state.cfg.initial_iterations = init_iter
        st.session_state.cfg.acquisition_function = opt_acq
    else:
        opt_acq = None
        init_iter = None
        gp_iter = None

    # The core GUI uses its core GP server. Application-specific GUIs select
    # their own integrations; no legacy client selector is sent to this server.
    parallel_meas = col_opt_rc4.number_input('Parallel measurements', min_value=1,
                                           value=st.session_state.cfg.parallel_measurements, step=1, format='%i',
                                           disabled=locked)
    st.session_state.cfg.parallel_measurements = parallel_meas

    restart = col_opt_rc4.checkbox('Load saved observations on start', value=True, disabled=locked,
                                   key='pse_restart')
    keep_in_flight = col_opt_rc4.checkbox('Keep in-flight trials on restart', value=True,
                                         disabled=locked or not restart, key='pse_keep_in_flight',
                                         help='Restore pending trial registrations. This does not restart measurement jobs.')

    configuration.save_persistent_cfg(st.session_state.cfg)

    kwargs2 = {
        'storage_path': str(st.session_state['pse_dir']),
        'acq_func': opt_acq,
        'optimizer': opt_optimizer,
        'gp_discrete_points': gp_discrete_points,
        'gpcam_init_dataset_size': init_iter,
        'gpcam_iterations': gp_iter,
        'parallel_measurements': parallel_meas,
        'restart': restart,
        'keep_in_flight': keep_in_flight,
        'project_name': st.session_state.cfg.experiment
    }
    if kwargs is None:
        kwargs = kwargs2
    else:
        # function arguments in kwargs have priority over kwargs2
        kwargs2.update(kwargs)
        kwargs = kwargs2

    start_stop_optimization(kwargs)

def end_of_script_business():
    cfg: pse.configuration.DataManagerConfig = st.session_state.cfg
    cfg.save_subset(st.session_state['pse_dir'] / 'config.json', groups=('pse',))
    cfg.save()
    st.session_state['configuration_reloaded'] = False
