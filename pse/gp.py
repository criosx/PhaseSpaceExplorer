from gpcam import GPOptimizer
from os import path, mkdir
import json
import logging
import math
import matplotlib
import matplotlib.pyplot as plt
from threading import Thread
from queue import Queue
import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d
import os.path
import pickle
import pandas as pd
from scipy.interpolate import NearestNDInterpolator
import time
from dataclasses import dataclass
from uuid import uuid4
from tempfile import NamedTemporaryFile

matplotlib.use('Agg')

logger = logging.getLogger(__name__)

def nice_interval(start=0, stop=1, step=None, numsteps=10):
    """
    Paul Kienzle's method to obtain nicely spaced intervals for plot axes
    """

    if step is None:
        step = (stop-start)/numsteps

    sign = 1.0
    if step < 0:
        sign = -1.0
        step = step * (-1)

    if step == 0:
        return [start, stop+1]

    exponent = math.floor(np.log(step)/np.log(10))
    mantissa = step / pow(10, exponent)

    new_mantissa = 1
    if math.fabs(mantissa-2) < math.fabs(mantissa-new_mantissa):
        new_mantissa = 2
    if math.fabs(mantissa-5) < math.fabs(mantissa-new_mantissa):
        new_mantissa = 5
    if math.fabs(mantissa-10) < math.fabs(mantissa-new_mantissa):
        new_mantissa = 10

    new_step = sign * new_mantissa * pow(10, exponent)
    new_start = math.floor(start/new_step) * new_step
    new_stop = math.ceil(stop/new_step) * new_step

    return np.arange(new_start, new_stop+0.05*new_step, new_step)


def pack(data):
    """
    Pack a numpy array or a list of tuples/lists into a dictionary
    for serialization (e.g., to JSON).

    :param data: numpy array OR list of tuples/lists
    :return: (dict) packed array
    """
    if isinstance(data, np.ndarray):
        nparray = data
    elif isinstance(data, (list, tuple)) and all(isinstance(el, (list, tuple, np.ndarray)) for el in data):
        nparray = np.array(data)
    else:
        raise TypeError("Input must be a numpy array or a list/tuple of tuples/lists.")

    ret = {
        "array": nparray.tolist(),
        "dtype": str(nparray.dtype),
        "shape": nparray.shape
    }
    return ret


def save_plot_1d(x, y, dy=None, xlabel='', ylabel='', color=None, filename="plot", ymin=None, ymax=None, levels=5,
                 niceticks=False, keep_plots=False, support_points=None, trace_label=None, yscale='linear',
                 legend_loc='best'):
    import matplotlib.pyplot as plt
    import matplotlib

    if ymin is None:
        ymin = np.nanmin(y)
    if ymax is None:
        ymax = np.nanmax(y)

    font = {'family': 'sans-serif', 'weight': '200', 'size': 14}
    matplotlib.rc('font', **font)

    fig, ax = plt.subplots()
    if dy is None:
        ax.plot(x, y.T, color=color, label=trace_label)
    else:
        ax.errorbar(x, y, dy, color=color, label=trace_label)
    if niceticks:
        bounds = nice_interval(start=ymin, stop=ymax, numsteps=levels)
        ax.set_yticks(bounds)
    if support_points is not None:
        print(support_points, support_points.shape)
        ax.errorbar(support_points[:, 0], support_points[:, 1], support_points[:,2] ** 0.5, fmt='o', alpha=0.7,
                    markersize=8, capsize=6, c='k')

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_yscale(yscale)
    if yscale == 'linear':
        ax.ticklabel_format(scilimits=(-3, 3), useMathText=True)
    if trace_label is not None:
        ax.legend(loc=legend_loc)

    plt.tight_layout()

    if keep_plots:
        i = 0
        while os.path.isfile(filename + str(i) + '.png'):
            i += 1
        filename = filename + str(i)

    plt.savefig(filename + '.pdf')
    plt.savefig(filename + '.png')
    plt.close("all")


def save_plot_2d(x, y, z, xlabel, ylabel, color, filename='plot', zmin=None, zmax=None, levels=20, mark_maximum=False,
                 keep_plots=False, support_points=None):
    import matplotlib.pyplot as plt
    import matplotlib

    if zmin is None:
        zmin = np.nanmin(z)
    if zmax is None:
        zmax = np.nanmax(z)

    bounds = nice_interval(start=zmin, stop=zmax, numsteps=levels)

    font = {'family': 'sans-serif', 'weight': '200', 'size': 14}
    matplotlib.rc('font', **font)

    fig, ax = plt.subplots()
    cs = ax.contourf(x, y, z, cmap=color, vmin=bounds[0], vmax=bounds[-1], levels=bounds, extend='both')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.ticklabel_format(scilimits=(-3, 3), useMathText=True)
    fig.colorbar(cs)

    if support_points is not None:
        plt.scatter(support_points[:, 1], support_points[:, 0], s=10, c='k')

    if mark_maximum:
        index = np.unravel_index(z.argmax(), z.shape)
        plt.text(x[index[1]], y[index[0]], 'x', horizontalalignment='center', verticalalignment='center')

    plt.tight_layout()

    if keep_plots:
        i = 0
        while os.path.isfile(filename + str(i) + '.png'):
            i += 1
        filename = filename + str(i)

    plt.savefig(filename + '.pdf')
    plt.savefig(filename + '.png')
    plt.close("all")


def unpack(packed):
    """
    Unpack a dictionary produced by `pack()` back into a NumPy array.

    :param packed: (dict) with keys 'array', 'dtype', 'shape'
    :return: (np.ndarray) reconstructed NumPy array
    """
    array = np.array(packed["array"], dtype=packed["dtype"])
    array = array.reshape(packed["shape"])
    return array


@dataclass(frozen=True, eq=False)
class PendingTrial:
    """A dispatched trial's requested position and optional iteration label."""

    position: np.ndarray
    itlabel: object = None


@dataclass(frozen=True)
class SubmissionIssue:
    """A submission outcome code and optional original exception/traceback."""

    code: str
    error: Exception | None = None


class Gp:
    # None selects continuous acquisition; a list supplies discrete candidates.
    gp_discrete_points: list[np.ndarray] | None

    @classmethod
    def create_initialized(cls, **kwargs):
        """
        Construct a ready instance using its complete subclass lifecycle.

        Hardware readiness precedes model initialization. Default hardware hooks
        treat externally managed hardware as ready; active subclasses implement
        physical setup. An instance is returned only after success.
        :param kwargs: (any) Constructor keyword arguments forwarded to this class, including subclass options.

        :return: (Gp or subclass) Fully constructed instance after successful hardware and model preparation.
        """
        instance = cls(**kwargs)
        try:
            if not instance.prepare_start():
                raise RuntimeError('PSE hardware initialization failed.')
        except Exception:
            # A failed factory cannot return the object for caller cleanup.
            # Only release hardware whose preparation actually succeeded.
            if instance._hardware_prepared:
                try:
                    if instance.gp_hardware_shutdown():
                        instance._hardware_prepared = False
                    else:
                        logger.warning('Hardware cleanup returned False during factory initialization.')
                except Exception:
                    logger.exception('Hardware cleanup failed during factory initialization.')
            raise
        return instance

    # ---------------------------------------------------------------------------------
    # initialization and object update routines
    # ---------------------------------------------------------------------------------

    def __init__(self,
                 exp_par,
                 storage_path=None,
                 acq_func="variance",
                 gpcam_iterations=50,
                 gpcam_init_dataset_size=20,
                 gpcam_step=1,
                 keep_plots=False,
                 miniter=1,
                 optimizer='gpcam',
                 parallel_measurements=1,
                 restart=True,
                 signal_estimate=10,
                 show_support_points=True,
                 train_global_every=None,
                 gp_discrete_points=None,
                 project_name='',
                 keep_in_flight=True):
        """
        Initialize a new optimizer's configuration and execution state.
        Optionally load saved observations and pending trials for a file-based restart.
        Use prepare_resume() to unpause a retained object; do not re-call this constructor.
        Model and hardware preparation are performed separately by the lifecycle methods.
        :param exp_par: (pandas.DataFrame or dict or dataframe-compatible data) Exploration parameters with columns "name",
                        "type", "value", "optimize", "lower_opt", "upper_opt", and "step_opt". Only rows with
                        optimize=True are explored. Optional "scale" defaults to "linear"; "log" and "logistic"
                        are also supported. The "type" column identifies parameters such as "parameter" or "compound".
        :param storage_path: (string or PathLike or None, default None) Project directory for results and plots.
                             None uses the current working directory.
        :param acq_func: (string or callable, default "variance") Acquisition function passed to gpCAM.
        :param gpcam_iterations: (int, default 50) Target number of gpCAM measurements, including the initial dataset.
        :param gpcam_init_dataset_size: (int, default 20) Number of initial measurements before acquisition-driven selection.
        :param gpcam_step: (int, default 1) Stored GP step setting; currently unused by the core loop.
        :param keep_plots: (bool, default False) Save numbered plot files rather than overwrite existing plots.
        :param miniter: (int, default 1) Minimum number of retained observations requested per grid cell.
        :param optimizer: (string, default "gpcam") Optimizer name: "gpcam", "gpCAM" (alias), or "grid".
        :param parallel_measurements: (int, default 1) Maximum number of measurements dispatched concurrently.
        :param restart: (bool, default True) Load saved observations from storage_path when available.
                        False starts with no previous observations. This option does not unpause a live object.
        :param signal_estimate: (float, default 10) Estimated signal range (maximum minus minimum) used for GP settings.
        :param show_support_points: (bool, default True) Include measured support points in gpCAM prediction plots.
        :param train_global_every: (int or None, default None) Number of real observations between global training steps.
                                   None uses parallel_measurements.
        :param gp_discrete_points: (ndarray or list or string or PathLike or None, default None) Nonempty finite numeric
                                   V x D candidate array, where D is the number of optimized parameters. A filename loads
                                   a packed JSON array; "default file" loads evaluation_points.json from storage_path.
                                   None uses the generated evaluation grid and continuous acquisition bounds. Exploration
                                   parameters are still required for parameter names and plotting.
        :param project_name: (string, default "") Project name retained on this object for use by callers.
        :param keep_in_flight: (bool, default True) Restore saved pending registrations when restarting.
                               False drops pending trials and their model placeholders while retaining completed
                               observations. After successful initialization the pending snapshot is replaced.
                               Measurement jobs are neither restarted nor cancelled by this option.

        :return: no return value
        """
        if not isinstance(restart, bool) or not isinstance(keep_in_flight, bool):
            raise ValueError("restart and keep_in_flight must be booleans.")
        self._reset_pending_snapshot = not restart or not keep_in_flight
        self.acq_func = acq_func
        self.gpcam_iterations = gpcam_iterations
        self.gpcam_init_dataset_size = gpcam_init_dataset_size
        self.gpcam_step = gpcam_step
        self.gp_iteration = 0
        self._grid_cursor = 0
        # global flag for an occurring measurement failure
        self.measurement_aborted = False
        self.keep_plots = keep_plots
        self.miniter = miniter
        self.optimizer = optimizer
        if self.optimizer == 'gpCAM':
            self.optimizer = 'gpcam'
        self.parallel_measurements = parallel_measurements
        self.signal_estimate = signal_estimate
        self.show_support_points = show_support_points
        self.project_name = project_name

        self.task_dict = {'cancelled': False, 'paused': False}
        if train_global_every is not None:
            self.train_global_every = train_global_every
        else:
            self.train_global_every = self.parallel_measurements
        self.skipped_global_training = False

        self.my_ae = None
        self._initialized = False
        self._acquisition_ready = False
        self._hardware_prepared = False

        # directory for storing results
        if storage_path is None:
            storage_path = os.getcwd()
        if not path.isdir(storage_path):
            mkdir(storage_path)
        self.spath = storage_path

        result_path = os.path.join(self.spath, 'results')
        if not path.isdir(result_path):
            mkdir(result_path)
        plot_path = os.path.join(self.spath, 'plots')
        if not path.isdir(plot_path):
            mkdir(plot_path)

        # Pandas dataframe of exploration parameters
        if not isinstance(exp_par, pd.DataFrame):
            exp_par = pd.DataFrame(exp_par)

        self.all_par = exp_par
        self.exp_par = exp_par
        # keep only rows that are being explored
        self.exp_par = self.exp_par[self.exp_par['optimize']]
        if self.exp_par.empty:
            raise ValueError(
                "No optimization parameters selected. "
                "At least one parameter must have optimize=True."
            )
        columns_to_keep = ['name', 'type', 'value', 'lower_opt', 'upper_opt', 'step_opt', 'scale']
        # 'scale' may be absent from older DataFrames — fill with 'linear' if missing
        for col in columns_to_keep:
            if col not in self.exp_par.columns:
                self.exp_par[col] = 'linear' if col == 'scale' else None
        self.exp_par = self.exp_par[columns_to_keep]

        # List of exploration steps and axes (for plotting in gpcam or for the gridsearch)
        self.steplist = []
        self.axes = []
        for row in self.exp_par.itertuples():
            steps = int((row.upper_opt - row.lower_opt) / row.step_opt) + 1
            self.steplist.append(steps)
            scale = getattr(row, 'scale', 'linear') or 'linear'
            if scale == 'log':
                axis = list(np.logspace(np.log10(row.lower_opt), np.log10(row.upper_opt), steps))
            elif scale == 'logistic':
                # Logit-spaced: dense near boundaries, sparse in the middle.
                # Points at i/(n+1) in normalised space — equivalent to n+2
                # uniform points with the 0 and 1 endpoints discarded.
                norm = np.arange(1, steps + 1) / (steps + 1)
                logit = np.log(norm / (1.0 - norm))
                norm_scaled = (logit - logit[0]) / (logit[-1] - logit[0])
                axis = list(row.lower_opt + norm_scaled * (row.upper_opt - row.lower_opt))
            else:
                axis = [row.lower_opt + i * row.step_opt for i in range(steps)]
            self.axes.append(axis)

        # A restart reconstructs the model from completed observations. Restore
        # pending identities only when requested; initialize() adds their phantoms.
        # Retain this request even if no completed-observation file exists yet.
        restore_pending = restart and keep_in_flight
        self._in_flight: dict[str, PendingTrial] = {}
        self._finished_trial_ids: set[str] = set()
        # Result queue for communicating with measurement workers.
        self.measurement_results_queue = Queue()

        # initialize new run if result dir is empty
        if restart and not os.listdir(path.join(self.spath, 'results')):
            restart = False

        if self.optimizer == 'grid':
            if not restart:
                self.results = np.full(self.steplist, np.nan)
                self.variances = np.full(self.steplist, np.nan)
                self.n_iter = np.zeros(self.steplist)
                # do a first save of results
                self.results_io(load=False)
            else:
                self.results_io(load=True)

        elif self.optimizer == 'gpcam':
            # use provided or load discrete evaluation points for the GPOptimizer
            # create them from bounds and stepsizes, if none were provided
            if gp_discrete_points is not None:
                if isinstance(gp_discrete_points, (str, os.PathLike)):
                    if gp_discrete_points == 'default file':
                        gp_discrete_points = path.join(self.spath, 'evaluation_points.json')
                    self.gpcam_load_discrete_evaluation_points(gp_discrete_points)
                else:
                    self._set_discrete_evaluation_points(gp_discrete_points)
                    # save discrete points for later reuse if not loaded from file
                    self.gpcam_save_discrete_evaluation_points()
            else:
                self.gp_discrete_points = None
                grids = np.meshgrid(*self.axes, indexing='ij')
                self.gp_evaluation_points = np.stack(grids, axis=-1).reshape(-1, len(self.axes))

            self.hyper_bounds = None

            if restart:
                try:
                    self.results_io(load=True)
                except FileNotFoundError:
                    restart = False
            if not restart:
                columns = ['parameter names', 'position', 'value', 'variance', 'mutual information', 'itlabel', 'trial_id']
                self.gpCAMstream = pd.DataFrame(columns=columns)
                self.gp_iteration = 0

        self.prediction_gpcam = np.zeros(self.steplist)
        self.prediction_var_gpcam = np.zeros(self.steplist)
        self.mutual_information_gpcam = None
        if restore_pending:
            self.trials_in_flight_load_from_file()

    def _set_discrete_evaluation_points(self, points):
        """
        Validate and store discrete candidates for prediction and acquisition.
        :param points: (array-like) Nonempty finite numeric V x D candidate array with one column per
                       optimized parameter. Invalid shapes or values raise ValueError.

        :return: no return value
        """
        message = (
            "gp_discrete_points must be a nonempty finite numeric array of shape "
            f"(number of points, {len(self.exp_par)} optimized parameters)."
        )
        try:
            points = np.array(points, dtype=float, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError(message) from error
        if (points.ndim != 2 or points.shape[0] == 0
                or points.shape[1] != len(self.exp_par) or not np.isfinite(points).all()):
            raise ValueError(message)

        # Prediction needs a V x D array for shape checks and indexed sampling.
        # gpCAM ask() instead requires a list of 1-D arrays for discrete points;
        # passing a ndarray there would mean continuous search bounds.
        self.gp_evaluation_points = points
        self.gp_discrete_points = [row for row in points]

    def _finish_restart(self):
        """
        Persist a fresh pending snapshot after successful model preparation.
        Dropped trials never enter the rebuilt model, so their temporary
        observations cannot survive restart. Real observations remain unchanged.
        Failed preparation leaves the previous pending snapshot untouched.

        :return: no return value
        """
        if self._reset_pending_snapshot:
            self.trials_in_flight_save_to_file()
            self._reset_pending_snapshot = False

    def initialize(self):
        """
        Prepare model state after construction or file-based restart.

        Construction loads configuration, observations, and pending registrations.
        This separate phase creates the optimizer. Pending model placeholders
        are restored only when real observations meet the initial-data quota
        and at least one real observation exists. Below that quota, pending
        registrations remain available without predictions or placeholder tells.
        Grid mode needs no model. Successful fresh/drop initialization
        commits its pending snapshot. Hardware, training, other outputs, and
        observation persistence remain with callers. Failed initialization can be retried.

        :return: no return value
        """
        if self._initialized:
            return
        if self.optimizer == 'gpcam':
            self.gpcam_init_ae()
            self.gp_iteration += len(self._in_flight)
            self.gpcam_phantom_tell(
                [trial.position for trial in self._in_flight.values()])
        self._finish_restart()
        self._initialized = True

    def prepare_start(self):
        """
        Prepare execution while preserving hardware-before-model ordering.
        Already prepared hardware and initialized model state are reused.
        Subclasses implement physical setup through gp_hardware_initialization().
        Successful preparation leaves status ready without starting a loop.

        :return: (bool) True after successful preparation, False if hardware preparation fails.
                 Model initialization errors propagate to the caller.
        """
        if not self._hardware_prepared:
            if not self.gp_hardware_initialization():
                self.task_dict['status'] = 'failure - could not initialize hardware'
                return False
            self._hardware_prepared = True
        self.task_dict['status'] = 'running'
        self.initialize()
        self.task_dict['status'] = 'ready'
        return True

    def prepare_resume(self):
        """
        Unpause an initialized optimizer without changing its configuration or model.
        Retain hardware, hyperparameters, pending placeholders, the result queue,
        and the shared control dictionary. Set status to ready; call run()
        separately to continue execution.
        Direct callers must wait for the previous run() call to exit before resuming.
        Stop and construct a new object with restart=True to change configuration.
        Canceled, unpaused, or uninitialized objects cannot be resumed.

        :return: no return value
        """
        if self.task_dict['cancelled']:
            raise ValueError('Cannot resume a cancelled optimization.')
        if not self.task_dict['paused']:
            raise ValueError('Optimization is not paused.')
        if not self._initialized:
            raise ValueError('Cannot resume an optimizer that has not been initialized.')
        self.task_dict['paused'] = False
        self.task_dict['status'] = 'ready'

    def gp_hardware_initialization(self):
        """
        Method to be implemented in each subclass that initializes the measurement hardware.

        :return: (bool) True on success; subclasses return False on initialization failure.
        """
        return True

    def gp_hardware_shutdown(self):
        """
        Method to be implemented in each subclass that shuts down the measurement hardware.

        :return: (bool) True on success; subclasses return False on shutdown failure.
        """
        return True

    def gpcam_init_ae(self, just_gpcamstream=False):
        """
        Load stream data, creating or clearing the optimizer as needed.

        Stream-only refreshes preserve current hyperparameters. An empty stream
        clears real and temporary optimizer data without passing empties to tell().
        Full initialization creates a fresh optimizer with the default settings.
        New or data-free models invalidate core acquisition-training readiness;
        ordinary result refreshes retain their phase and let the collector retrain.
        :param just_gpcamstream: (bool, default False) Refresh data using current hyperparameters when True.
                                 False creates a fresh optimizer and computes initial hyperparameters and bounds.

        :return: no return value
        """
        # gpCam stream from Pandas dataframe columns to numpy
        x = self.gpCAMstream['position'].to_numpy()
        if x.size != 0 and x.dtype == object:
            x = np.stack(x)
        y = self.gpCAMstream['value'].to_numpy()
        v = self.gpCAMstream['variance'].to_numpy()
        # Ordinary result refreshes retain the training phase: their collector
        # owns retraining. A new or data-free model must enter acquisition anew.
        if not just_gpcamstream or len(x) == 0:
            self._acquisition_ready = False

        # inherit previous or compute new hyperparameters
        if just_gpcamstream:
            if self.my_ae.x_data is None:
                hyperparameters = self.my_ae.init_hyperparameters
            else:
                hyperparameters = self.my_ae.hyperparameters
            hyperpars = np.array(hyperparameters, copy=True)
        else:
            # Compute Input Ranges
            parlimits = self.exp_par[['lower_opt', 'upper_opt', 'step_opt']].to_numpy()
            ranges = [p[1] - p[0] for p in parlimits]

            # Adjust Length Scales
            #     A good starting point for each length scale is ~20–30% of the input range
            #     A good bound is typically [1% to 100%][1% to 100%] of the input range
            length_scale_init = [0.2 * r for r in ranges]
            length_scale_bounds = [(0.01 * r, r * 100) for r in ranges]

            # Amplitude (signal variance) and Noise
            # These don’t depend on the input range but on the output scale of your function.
            # If you have rough estimates of the function's values:
            #     Use amplitude_init ≈ std(f(x))
            #     Use noise_init ≈ measurement error variance (or small, if deterministic)
            amplitude_init = 0.1 * self.signal_estimate ** 2
            amplitude_bounds = (1e-2, self.signal_estimate ** 2)
            # noise_init = 1e-6
            # noise_bounds = (1e-8, 1e-2)

            hyperpars = np.array([amplitude_init] + length_scale_init)
            self.hyper_bounds = np.array([amplitude_bounds] + length_scale_bounds)

        # initialize new Optimizer object
        # gpCAM cannot use tell() to create an empty dataset. Therefore, recreate it.
        if not just_gpcamstream or len(x) == 0:
            self.my_ae = GPOptimizer(
                init_hyperparameters=hyperpars,
                gp2Scale=False,
                linalg_mode="Chol",
                gradient_per_direction=False,
                args=None
            )

        # tell gpCAM stream data to optimizer
        if len(x) >= 1:
            # use any previously computed results
            x = np.atleast_1d(x)
            y = np.atleast_1d(y)
            v = np.atleast_1d(v)
            self.gp_iteration = len(x)
            # tell the optimizer the data that was already collected
            self.my_ae.tell(x, y, v, append=False)
        else:
            self.gp_iteration = 0

        return

    def gpcam_observation_training_policy(self, acquisition_ready):
        """
        Select core training cadence and ownership of deferred global-training state.

        This query does not train or modify state. First transitions, due intervals,
        and remembered deferred work require global training; other updates use local.
        :param acquisition_ready: (bool) Whether the model was ready before this update.

        :return: (tuple[str, bool]) Training method and whether to manage skipped_global_training.
        """
        method = ('global' if not acquisition_ready or len(self.gpCAMstream) % self.train_global_every == 0
                  or self.skipped_global_training else 'local')
        return method, True

    # ---------------------------------------------------------------------------------
    # trial management
    # ---------------------------------------------------------------------------------

    def ask_points(self, n=1, bounds=None, start_index=None):
        """
        Suggest initial/acquisition GP points or lowest-count nonpending grid cells.

        GP sampling mode is selected once per call. Suggestions do not register,
        dispatch, advance counters/cursors, or save. GP acquisition may prepare
        an eligible model (restore pending placeholders, train, and predict).
        Grid eligibility is a missing result or count below miniter. Rank eligible
        nonpending cells by completed n_iter, then cyclic distance from the cursor
        in C-order flattened cell numbering. Select each cell at most once per
        batch; return fewer than n rather than repeat or fall back to pending work.
        The persistent cursor counts successful dispatches and resets on file
        restart; pause/resume retains it. Callers commit cursor progress only after
        registration/dispatch succeeds, not when requesting suggestions. Off-grid
        pending positions reserve no cell; malformed positions or axes raise.
        :param n: (int, default 1) Positive number of suggestions requested; grid mode may return fewer.
        :param bounds: (array-like or None, default None) Continuous GP acquisition bounds, overridden
                       by discrete candidates. Ignored for initial GP sampling and grid mode.
        :param start_index: (int or None, default None) Nonnegative grid tie-breaking cursor override.
                            None uses _grid_cursor; the origin is cursor modulo results.size.
                            Ignored in gpCAM mode.

        :return: (dict) GP positions under "x" with acquisition metadata when available; grid results
                 contain "x" (N x D), "indices", flattened "itlabels", proposed "next_index"
                 (cursor + N), "exhausted" (all available cells selected), "blocked" (no available
                 cells but trials remain pending), and "complete" (no cells need work and no trials remain).
        """
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('n must be a positive integer.')
        if self.optimizer == 'gpcam':
            return self.gpcam_ask_points(n=n, bounds=bounds)
        if self.optimizer != 'grid':
            raise ValueError('Unsupported optimizer: ' + str(self.optimizer))
        cursor = self._grid_cursor if start_index is None else start_index
        if (isinstance(cursor, (bool, np.bool_)) or
                not isinstance(cursor, (int, np.integer)) or cursor < 0):
            raise ValueError('start_index must be a nonnegative integer or None.')

        needs_work = np.isnan(self.results) | (self.n_iter < self.miniter)
        eligible = np.flatnonzero(needs_work)
        pending = set()
        for trial in self._in_flight.values():
            index = self.gridsearch_nearest_indices(trial.position)
            if index is None:
                # An off-grid pending trial cannot reserve an unrelated cell;
                # it still prevents completion until its result is handled.
                continue
            pending.add(np.ravel_multi_index(index, self.steplist))
        available = np.asarray([label for label in eligible if label not in pending], dtype=np.intp)
        if len(available):
            distances = (available - int(cursor) % self.results.size) % self.results.size
            order = np.lexsort((distances, self.n_iter.ravel()[available]))
            labels = available[order[:n]].tolist()
        else:
            labels = []
        indices = [tuple(np.unravel_index(label, self.steplist)) for label in labels]
        positions = [[axis[index[d]] for d, axis in enumerate(self.axes)] for index in indices]
        return {
            'x': np.asarray(positions, dtype=float).reshape(-1, len(self.axes)),
            'indices': indices,
            'itlabels': labels,
            'next_index': int(cursor) + len(labels),
            'exhausted': len(labels) == len(available),
            'blocked': not len(available) and bool(self._in_flight),
            'complete': not len(eligible) and not self._in_flight,
        }

    def request_point(self, bounds=None):
        """
        Select one point, reserve a trial, and persist pending work without dispatch.

        Require an existing GP optimizer. Ask for one suggestion, copy its position,
        add a guarded GP phantom, register the trial, advance the grid cursor once,
        and save pending trials, in that order.
        Initial GP suggestions rely on the core phantom guard and do not predict.
        Empty selections return None before reservation or saving.
        Errors propagate without rollback: a registration failure can
        leave a phantom, and a save failure retains the registered trial/cursor.
        Callers own synchronization and lifecycle/budget gates. No measurement
        worker is started; gp_iteration and lifecycle status are unchanged.
        :param bounds: (array-like or None, default None) Continuous GP bounds forwarded to ask_points().
                       None uses its axis defaults; discrete GP candidates take precedence.

        :return: (tuple[str, ndarray] or None) Registered trial ID and selected position, or None
                 when no suggestion is available (blocked and complete are not distinguished).
        """
        if self.optimizer == 'gpcam' and self.my_ae is None:
            raise RuntimeError(
                '{}.initialize() must be called before request_point().'.format(type(self).__name__))
        suggestions = self.ask_points(n=1, bounds=bounds)
        if not len(suggestions['x']):
            return None
        next_point = np.array(suggestions['x'][0])
        if self.optimizer == 'gpcam':
            self.gpcam_phantom_tell(next_point)
        trial_id = self.register_trial(next_point)
        if self.optimizer == 'grid':
            self._grid_cursor += 1
        self.trials_in_flight_save_to_file()
        return trial_id, next_point

    def complete_trial(self, trial_id):
        """
        Retire one pending trial; return its record, or None for an unknown ID.
        :param trial_id: (string) Identity of the pending trial to retire.

        :return: (PendingTrial or None) Retired record, or None if the identity is not pending.
        """
        trial = self._in_flight.pop(trial_id, None)
        if trial is not None:
            self._finished_trial_ids.add(trial_id)
        return trial

    def cancel_trial(self, trial_id):
        """
        Retire a trial registration and remove its temporary model observation.

        Cancelled trials do not consume the GP trial budget: scheduled work becomes
        real observations plus remaining pending registrations. Restore remaining
        phantoms only when the shared initial-data guard permits, then save pending
        trials. Do not train, predict outputs, or stop measurement workers/hardware.
        Late results for the retired identity are ignored. Callers own synchronization.
        Model errors propagate before saving; cancellation is not rolled back.
        Save errors propagate after retirement/model refresh. Unknown IDs do not save.
        :param trial_id: (str) Identity of the pending trial to cancel.

        :return: (PendingTrial or None) Retired record, or None for an unknown/finished identity.
        """
        trial = self.complete_trial(trial_id)
        if trial is None:
            return None
        if self.optimizer == 'gpcam':
            try:
                if self.my_ae is not None:
                    self.gpcam_init_ae(just_gpcamstream=True)
                    self.gpcam_phantom_tell(
                        [pending.position for pending in self._in_flight.values()])
            finally:
                self.gp_iteration = len(self.gpCAMstream) + len(self._in_flight)
        self.trials_in_flight_save_to_file()
        return trial

    def notify_in_flight(self, trial_id, params):
        """
        Register or idempotently replay an externally pending trial by parameter name.

        Refresh existing GP model data and restore eligible pending phantoms in a
        batch, then save pending trials, without training, prediction outputs, or workers.
        GP scheduled work becomes completed observations plus pending registrations.
        Grid results and cursor are unchanged. Callers own synchronization.
        Registration/model errors propagate before saving; a model error does not
        undo registration. Save errors propagate after model refresh. Idempotent
        replays also save the current snapshot.
        :param trial_id: (str) Nonempty identity to register or replay; finished IDs are rejected.
        :param params: (dict) Required optimized parameter names mapped to finite values.
                       Matching replay retains the existing requested position and storage label.

        :return: no return value
        """
        position = np.array([params[row.name] for row in self.exp_par.itertuples()])
        self.register_trial(position, trial_id=trial_id)
        if self.optimizer == 'gpcam':
            try:
                if self.my_ae is not None:
                    self.gpcam_init_ae(just_gpcamstream=True)
                    self.gpcam_phantom_tell(
                        [pending.position for pending in self._in_flight.values()])
            finally:
                self.gp_iteration = len(self.gpCAMstream) + len(self._in_flight)
        self.trials_in_flight_save_to_file()

    def submit_result(self, trial_id, value, variance=None, *, result=None, has_pending_results=None):
        """
        Accept one registered measurement and own its progress, model updates, and outputs.

        Both paths record progress after numerical recording/retirement and share
        ordered observation/pending saves. GP model/outputs follow progress before
        saves; grid plotting follows saves. Core queue deferral can coalesce GP
        updates and saves.
        Retirement follows grid aggregation or GP recording, before downstream
        training/outputs/saves. Conversion and recording failures do not retire trials.
        Invalid grid positions return an issue without retirement, progress, saves,
        or plotting; malformed positions/invalid grid configuration raise instead.
        Rejected grid readings still retire trials.
        GP recording can partially append before a model-data refresh fails;
        recovery from that partial state is left to the caller.
        GP submissions count completed observations plus pending trials and record
        completed-observation progress before model updates or queue checks.
        Lifecycle status is unchanged, including during training and on failures.
        GP update failures return an issue after saving recorded data and pending
        work. Numeric recording, progress, save, and grid plotting errors propagate.
        A save failure chains an earlier GP update exception when present;
        no outcome tuple is returned then. Callers choose whether to raise or log issues.
        Unknown/finished IDs log one warning here and are ignored before conversion
        or output side effects. Measurement stdout belongs to worker processors.
        Callers own synchronization; no workers
        are started here. Trial retirement and partial errors are not rolled back.
        :param trial_id: (str) Identity of a registered pending measurement.
        :param value: (float or array-like) Measured value. Grid submissions extract exactly one
                      scalar in both policies; complete GP worker records retain their representation.
        :param variance: (float or array-like or None, default None) Single variance; positional submissions use
                         signal_estimate * 1e-6 when None.
        :param result: (dict or None, default None) Complete core worker record, preserving measured
                       position and metadata. None builds a record from the pending trial.
        :param has_pending_results: (callable or None, default None) GP queue check after recording/bookkeeping,
                                    evaluated only for acquisition-eligible data.
                                    True defers updates and, if previously ready, saves; None disables deferral.

        :return: (tuple[bool, SubmissionIssue or None]) Accepted/processed registration and optional
                 issue: unknown_trial, invalid_grid_position, model_update_failed, or grid_reading_rejected.
                 Unknown IDs/invalid grid positions return accepted=False; deferred/clean submissions
                 return no issue. Acceptance does not mean model-update success.
        """
        trial = self._in_flight.get(trial_id)
        if trial is None:
            logger.warning('Ignoring result for unknown or finished trial %s.', trial_id)
            return False, SubmissionIssue('unknown_trial')
        issue = None
        if result is not None and result['trial_id'] != trial_id:
            raise ValueError('Result trial_id does not match the submitted identity.')
        if result is None:
            variance = float(np.asarray(variance).item()) if variance is not None else self.signal_estimate * 1e-6
            result = {
                'trial_id': trial_id, 'parameter names': self.exp_par['name'].to_list(),
                'position': trial.position,
                'value': float(np.asarray(value).item()) if self.optimizer == 'gpcam' else value,
                'variance': variance, 'mutual information': None,
                'itlabel': trial.itlabel if trial.itlabel is not None else (
                    len(self.gpCAMstream) if self.optimizer == 'gpcam' else None),
            }

        if self.optimizer == 'grid':
            position = result['position']
            y, v = np.asarray(result['value']).item(), np.asarray(result['variance']).item()
            indices = self.gridsearch_nearest_indices(position)
            if indices is None:
                return False, SubmissionIssue('invalid_grid_position')
            if not self.gridsearch_record_observation(indices, y, v):
                issue = SubmissionIssue('grid_reading_rejected')
            self.complete_trial(trial_id)
        elif self.optimizer == 'gpcam':
            ready = self.gpcam_is_acquisition_ready()
            self.gpcam_record_observation(result, defer_updates=True)
            self.gp_iteration = len(self.gpCAMstream) + len(self._in_flight)
        else:
            raise NotImplementedError('Unknown optimization method')

        self.record_progress()
        if self.optimizer == 'gpcam':
            queued = (self.gpcam_acquisition_eligible() and has_pending_results is not None
                      and has_pending_results())
            if queued:
                if ready and len(self.gpCAMstream) % self.train_global_every == 0:
                    self.skipped_global_training = True
                if ready:
                    return True, None
            if not queued:
                try:
                    self.gpcam_update_acquisition_model(
                        method=None, outputs=True, force=True, refresh_data=False)
                except Exception as error:
                    # Retain the update error so observations and pending trials
                    # can still be saved below before the caller raises or logs it.
                    issue = SubmissionIssue('model_update_failed', error)
        try:
            self.results_io()
            self.trials_in_flight_save_to_file()
        except Exception as error:
            if issue is not None and issue.error is not None:
                raise error from issue.error
            raise
        if self.optimizer == 'grid':
            self.plot_results()
        return True, issue

    def register_trial(self, position, itlabel=None, trial_id=None):
        """
        Register requested work to self._in_flight, or idempotently restore its existing ID.

        Callers provide synchronization, as for other model operations. Positions
        are copied so later hardware updates cannot alter the requested point.
        :param position: (array-like) One finite coordinate per optimized parameter; stored as an immutable copy.
        :param itlabel: (any, default None) Optional storage or iteration label for the requested measurement.
        :param trial_id: (string or None, default None) Nonempty trial identity to restore, or None to generate a UUID.
                         Matching pending registrations are idempotent; conflicting or completed identities raise ValueError.

        :return: (string) Identity of the registered or restored trial.
        """
        trial_id = str(uuid4()) if trial_id is None else trial_id
        if not isinstance(trial_id, str) or not trial_id:
            raise ValueError('Trial ID must be a nonempty string.')
        position = np.array(position, dtype=float, copy=True)
        if position.shape != (len(self.exp_par),) or not np.isfinite(position).all():
            raise ValueError('Trial position must contain one finite coordinate per parameter.')
        if trial_id in self._finished_trial_ids:
            raise ValueError('Cannot register a finished trial ID: ' + trial_id)
        if self.optimizer == 'gpcam' and trial_id in self.gpCAMstream['trial_id'].values:
            raise ValueError('Cannot register an observed trial ID: ' + trial_id)

        existing = self._in_flight.get(trial_id)
        if existing is not None:
            if not np.array_equal(existing.position, position) or (itlabel is not None and existing.itlabel != itlabel):
                raise ValueError('Trial ID is already registered with different metadata: ' + trial_id)
            return trial_id
        position.setflags(write=False)
        self._in_flight[trial_id] = PendingTrial(position, itlabel)
        return trial_id

    def trials_in_flight_delete_file(self):
        """
        Deletes any existing current iterations file in the results directory of the active project.

        :return: no return value
        """
        if os.path.exists(path.join(self.spath, 'results', 'current_iterations.pkl')):
            os.remove(path.join(self.spath, 'results', 'current_iterations.pkl'))

    def trials_in_flight_load_from_file(self):
        """
        Merge saved pending registrations without changing the saved file.

        Completed GP IDs can remain in a snapshot if results were saved before
        the pending file; skip them. Invalid snapshots fail startup rather than
        being overwritten. Callers synchronize access when loading a live object.

        :return: (int) Number of new pending registrations restored; zero for a missing or empty snapshot.
        """
        filename = path.join(self.spath, 'results', 'current_iterations.pkl')
        try:
            with open(filename, 'rb') as file:
                saved = pickle.load(file)
        except FileNotFoundError:
            return 0
        if not isinstance(saved, pd.DataFrame):
            raise ValueError('Pending-trial snapshot must be a DataFrame.')
        if saved.empty:
            return 0
        names = self.exp_par['name'].to_list()
        if not set(names + ['trial_id']).issubset(saved.columns):
            raise ValueError('Pending-trial snapshot is missing parameter columns or trial_id.')
        completed_ids = set(self._finished_trial_ids)
        if self.optimizer == 'gpcam':
            completed_ids.update(self.gpCAMstream['trial_id'])
        original = self._in_flight
        self._in_flight = dict(original)
        try:
            for _, row in saved.iterrows():
                trial_id = row['trial_id']
                if not isinstance(trial_id, str) or not trial_id:
                    raise ValueError('Saved trial ID must be a nonempty string.')
                if trial_id in completed_ids:
                    logger.warning('Skipping saved pending trial %s: already finished.', trial_id)
                    continue
                label = row.get('storage label', None)
                if isinstance(label, (float, np.floating)) and np.isnan(label):
                    label = None
                self.register_trial(row[names].to_numpy(dtype=float),
                                    itlabel=label, trial_id=trial_id)
        except Exception:
            self._in_flight = original
            raise
        return len(self._in_flight) - len(original)

    def trials_in_flight_save_to_file(self):
        """
        Atomically save requested positions, trial IDs, and labels for pending work.
        Failed serialization or replacement leaves the previous snapshot intact.

        :return: no return value
        """
        rows = []
        names = self.exp_par['name'].to_list()
        for trial_id, trial in self._in_flight.items():
            row = {name: float(trial.position[i]) for i, name in enumerate(names)}
            row.update({'trial_id': trial_id, 'storage label': trial.itlabel})
            rows.append(row)
        output_df = pd.DataFrame(rows, columns=names + ['trial_id', 'storage label'])
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.join(self.spath, 'results'), prefix='.current_iterations-',
                                    suffix='.tmp', delete=False) as file:
                temporary = file.name
                pickle.dump(output_df, file)
            os.replace(temporary, path.join(self.spath, 'results', 'current_iterations.pkl'))
        finally:
            if temporary is not None and path.exists(temporary):
                os.remove(temporary)

    # ---------------------------------------------------------------------------------
    # Support for Gp-driven optimization loop (as opposed to externally
    # driven Point Service
    # ---------------------------------------------------------------------------------

    def do_measurement(self, optpars, it_label, entry, q):
        """
        Perform a simulated noisy Ackley measurement and enqueue the completed record.
        Subclasses override this method to measure with hardware and must enqueue the
        completed entry while preserving its trial_id.
        :param optpars: (dict) Parameter names mapped to values for this measurement.
        :param it_label: (any) Label identifying the current iteration.
        :param entry: (dict) Result record with "parameter names", "position", "trial_id", "itlabel", "value",
                      and "variance". Set the result fields and preserve trial_id when placing it in q.
        :param q: (queue.Queue) Queue receiving the completed result record.

        :return: (tuple) Measurement value and variance as (result, variance).
        """

        def ackley_nd(x, a=20, b=0.2, c=2 * np.pi):
            """
            Computes the n-dimensional Ackley function as a test for gp.
            :param x: np.ndarray
                      A 1D array of shape (n,) representing a single point in n-dimensional space,
                      or a 2D array of shape (m, n) representing m points in n-dimensional space.
            :param a, b, c: float
                            Standard Ackley function parameters.
            :return: float or np.ndarray
                     The Ackley function value(s) at the input point(s).
            """
            x = np.atleast_2d(x)
            n = x.shape[1]

            # Compute sum of squares and sum of cosines
            sum_sq_term = np.sum(x ** 2, axis=1)
            cos_term = np.sum(np.cos(c * x), axis=1)

            # Compute Ackley function
            term1 = -a * np.exp(-b * np.sqrt(sum_sq_term / n))
            term2 = -np.exp(cos_term / n)
            result = term1 + term2 + a + np.e

            # Return scalar if input was 1D
            return result[0] if result.shape[0] == 1 else result

        result = 0
        testpars = []
        for i, par in enumerate(optpars):
            ackley_par = (optpars[par] - self.axes[i][0])
            ackley_par /= (self.axes[i][-1] - self.axes[i][0])
            testpars.append(ackley_par)
        result = float(ackley_nd(np.array(testpars)))
        variance = 0.001
        # add noise term
        result += np.random.normal(loc=0.0, scale=np.sqrt(variance))
        sleeptime = np.random.random() * 30
        time.sleep(sleeptime)

        # THESE THREE LINES NEED DO BE PRESENT IN EVERY DERIVED METHOD
        # TODO: Make this post-logic seamless for inheritance
        entry['value'] = result
        entry['variance'] = variance
        q.put(entry)

        return result, variance

    def gpcam_collect_measurement(self):
        """
        Retrieve one result and process it with core queue deferral.

        :return: no return value
        """
        self.gpcam_process_measurement(
            self.measurement_results_queue.get(),
            has_pending_results=lambda: not self.measurement_results_queue.empty())

    def gpcam_optimization_loop(self):
        """
        Schedule initial batches and sequential acquisition with result-first processing.

        Drain queued results before training or dispatch. Initial batches fill
        available capacity, capped by the remaining total trial budget; a batch
        stays entirely initial even when it crosses the initial-sampling quota.
        Only completed observations count toward that quota; pending trials do not
        trigger acquisition. Shared recording and suggestion APIs own acquisition
        preparation; this scheduler does not track its readiness. Each acquisition dispatch asks for one
        point, inserts its placeholder, and trains locally before collecting again.
        Result collection retains its deferred global/local training policy.
        Pause drains outstanding results without dispatch; eligible nondeferred
        results still train. Cancellation or measurement failure exits immediately.

        :return: (bool) True if completed observations reach gpcam_iterations, False otherwise.
        """
        if not self._initialized:
            raise RuntimeError('Call initialize() before gpcam_optimization_loop().')

        while not self.task_dict['cancelled'] and not self.measurement_aborted:
            if not self.measurement_results_queue.empty():
                self.gpcam_collect_measurement()
                continue

            if self.task_dict['paused']:
                if not self._in_flight:
                    break
                time.sleep(5)
                continue

            if len(self.gpCAMstream) >= self.gpcam_iterations:
                break

            initial_sampling = len(self.gpCAMstream) < self.gpcam_init_dataset_size
            if not initial_sampling and not len(self.gpCAMstream):
                if not self._in_flight:
                    raise RuntimeError('Acquisition requires a real observation or a pending initial trial.')
                time.sleep(5)
                continue

            capacity = self.parallel_measurements - len(self._in_flight)
            remaining = self.gpcam_iterations - self.gp_iteration
            if capacity <= 0 or remaining <= 0:
                time.sleep(5)
                continue

            count = min(capacity, remaining) if initial_sampling else 1
            suggestions = self.ask_points(n=count)
            if not self.measurement_results_queue.empty():
                continue
            points = suggestions['x'] if initial_sampling else suggestions['x'][:1]
            for point in points:
                if (self.task_dict['cancelled'] or self.task_dict['paused'] or
                        self.measurement_aborted):
                    break
                self.work_on_iteration(point, self.gp_iteration)
                self.gp_iteration += 1
                if self.measurement_aborted:
                    break
                if not initial_sampling:
                    self.gpcam_phantom_tell(np.asarray(point).reshape(1, -1))
                    self.gpcam_train(method='local')

        if not self._in_flight:
            self.trials_in_flight_delete_file()

        return len(self.gpCAMstream) >= self.gpcam_iterations

    def gridsearch_collect_measurement(self):
        """
        Retrieve one queued result and process it with the core grid policy.

        :return: no return value
        """
        result = self.measurement_results_queue.get()
        self.gridsearch_process_measurement(result)

    def gridsearch_optimization_loop(self):
        """
        Schedule lowest-count grid cells until complete or execution is interrupted.

        Collect queued results before selecting one nonpending cell at a time.
        Wait when capacity is full or pending results prevent completion. Selection
        considers the whole grid; the persistent cursor breaks equal-count ties.

        :return: (bool) True only when no cell needs work, no pending/queued results remain,
                 and execution has not been paused, cancelled, or aborted.
        """
        while (not self.measurement_aborted and not self.task_dict['cancelled'] and
               not self.task_dict['paused']):
            if not self.measurement_results_queue.empty():
                self.gridsearch_collect_measurement()
                continue
            if len(self._in_flight) >= self.parallel_measurements:
                time.sleep(5)
                continue
            suggestions = self.ask_points(n=1)
            if len(suggestions['x']):
                self.work_on_iteration(suggestions['x'][0], suggestions['itlabels'][0])
            elif suggestions['complete']:
                break
            else:
                # An empty selection is not proof of completion:
                # outstanding readings may leave cells below miniter or be rejected.
                time.sleep(5)
        if not self._in_flight:
            self.trials_in_flight_delete_file()
        return bool(
            not self.task_dict['paused'] and not self.task_dict['cancelled'] and
            not self.measurement_aborted and not self._in_flight and
            self.measurement_results_queue.empty() and
            not np.any(np.isnan(self.results) | (self.n_iter < self.miniter))
        )

    def run(self, task_dict=None):
        """
        Invoke the configured optimization loop once using ordered startup preparation.
        The optimizer loop owns iteration; this method never retries or resumes it.
        A paused object returns immediately without preparing or shutting down hardware.
        Direct callers must serialize lifecycle calls: wait for this call to exit,
        resume explicitly with prepare_resume(), then call run() again if desired.
        Hardware remains prepared while paused and is shut down on other normal exits.
        On normal exit, status is paused when retaining hardware or idle after shutdown.
        :param task_dict: (dict or None, default None) Shared control/status dictionary containing "cancelled" and
                          "paused". The loop updates status and progress without changing these flags.
                          None retains the object's existing control dictionary.

        :return: (bool) True for paused entry or after the loop exits and required shutdown succeeds.
                 False for an unsupported optimizer or explicitly handled preparation, measurement, or shutdown
                 failures; other errors propagate. This reports execution success, not completion of all iterations.
        """
        if task_dict is not None:
            self.task_dict = task_dict
        if self.task_dict['paused']:
            return True

        if self.optimizer != 'grid' and self.optimizer != 'gpcam':
            self.task_dict['status'] = 'failure - optimization method not implemented'
            return False

        if not self.prepare_start():
            return False
        self.task_dict['status'] = 'running'

        if self.optimizer == 'grid':
            self.gridsearch_optimization_loop()
        elif self.optimizer == 'gpcam':
            self.gpcam_optimization_loop()

        if self.measurement_aborted:
            if self.task_dict['status'] == 'failure':
                self.task_dict['status'] = 'failure - PSE failed during optimization'
                return False

        if not self.task_dict['paused']:
            # only shut down hardware if not paused
            if not self.gp_hardware_shutdown():
                self.task_dict['status'] = 'failure - Could not shutdown hardware'
                return False
            self._hardware_prepared = False

        self.task_dict['status'] = 'paused' if self.task_dict['paused'] else 'idle'
        return True

    def work_on_iteration(self, position, itlabel):
        """
        Dispatches one registered grid or gpCAM measurement in a worker thread.
        A successful grid worker start advances the tie-breaking cursor once;
        failed registration or worker start does not consume cursor progress.
        :param position: (array-like) Requested parameter values, one per optimized parameter.
        :param itlabel: (any) Storage or iteration label identifying the requested measurement.

        :return: (None or tuple) None after dispatch or a handled RuntimeError; (None, None) if already cancelled.
        """
        if self.task_dict['cancelled']:
            self.task_dict['status'] = 'stopping'
            self.measurement_aborted = True
            return None, None

        trial_id = self.register_trial(position, itlabel=itlabel)

        optpars = {}
        # cycle through all parameters
        for isim, row in enumerate(self.exp_par.itertuples()):
            optvalue = position[isim]
            optpars[row.name] = optvalue

        print(itlabel, optpars)
        try:
            q = self.measurement_results_queue
            entry = {'parameter names': self.exp_par['name'].to_list(), 'position': np.array(position, copy=True),
                     'trial_id': trial_id, 'itlabel': itlabel, 'value': None, 'variance': None}
            try:
                p = Thread(
                    target=self.do_measurement,
                    args=(optpars, itlabel, entry, q)
                )
                p.start()
            except Exception:
                # No worker owns this registration if construction/start failed.
                self._in_flight.pop(trial_id, None)
                raise
            if self.optimizer == 'grid':
                self._grid_cursor += 1
            self.trials_in_flight_save_to_file()
        except RuntimeError as e:
            print('Measurement failed outside of GP {}'.format(e))
            self.task_dict['status'] = 'failure'
            self.measurement_aborted = True

        return None

    # ---------------------------------------------------------------------------------
    # I/O routines
    # ---------------------------------------------------------------------------------

    def gpcam_load_discrete_evaluation_points(self, filename):
        """
        Load packed JSON candidates and update both prediction and acquisition points.
        :param filename: (string or PathLike) Packed JSON file containing a nonempty finite numeric V x D array.

        :return: no return value
        """
        with open(filename, 'r') as file:
            packed = json.load(file)
        # Loading after construction must update both views, just like list or
        # ndarray inputs, so predictions do not keep using an obsolete grid.
        self._set_discrete_evaluation_points(unpack(packed))

    def gpcam_save_discrete_evaluation_points(self):
        """
        Save configured discrete candidates to evaluation_points.json in the project directory.
        Do nothing when discrete candidates are not configured.

        :return: no return value
        """
        if self.gp_discrete_points is None:
            return
        packed = pack(self.gp_discrete_points)
        with open(path.join(self.spath, 'evaluation_points.json'), 'w') as file:
            json.dump(packed, file)

    def plot_array(self, arr_value, arr_variance=None, filename='plot', mark_maximum=False,
                   valmin=None, valmax=None, levels=20, niceticks=False, vallabel='z',
                   support_points=None):

        # onecolormaps = [plt.cm.Greys, plt.cm.Purples, plt.cm.Blues, plt.cm.Greens, plt.cm.Oranges, plt.cm.Reds]
        """
        Save plots of grid values, with slices and pairwise maximum projections for larger grids.
        :param arr_value: (ndarray) Values arranged on the configured grid axes.
        :param arr_variance: (ndarray or None, default None) Variances used for one-dimensional error bars.
        :param filename: (string, default "plot") Plot filename stem within the project plots directory.
        :param mark_maximum: (bool, default False) Mark the maximum in two-dimensional plots and projections.
        :param valmin: (float or None, default None) Lower plot limit; None derives it from the plotted values.
        :param valmax: (float or None, default None) Upper plot limit; None derives it from the plotted values.
        :param levels: (int, default 20) Requested number of plot intervals before rounding to convenient values.
        :param niceticks: (bool, default False) Use rounded value-axis ticks in one-dimensional plots.
        :param vallabel: (string, default "z") Value-axis label for one-dimensional plots.
        :param support_points: (ndarray or None, default None) Optional measured coordinates followed by value and variance
                               columns, passed to one- and two-dimensional plotting helpers.

        :return: no return value
        """
        ec = plt.colormaps['coolwarm']

        path1 = path.join(self.spath, 'plots')

        if len(arr_value.shape) == 1:
            ax0 = self.axes[0]
            sp0 = self.exp_par['name'].tolist()[0]
            if arr_variance is not None:
                dy = np.sqrt(arr_variance)
            else:
                dy = None
            save_plot_1d(ax0, arr_value, dy=dy, xlabel=sp0, ylabel=vallabel, filename=path.join(path1, filename),
                         ymin=valmin, ymax=valmax, levels=levels, niceticks=niceticks, keep_plots=self.keep_plots,
                         support_points=support_points)

        elif len(arr_value.shape) == 2:
            # numpy array and plot axes are reversed
            ax1 = self.axes[0]
            ax0 = self.axes[1]
            sp1 = self.exp_par['name'].tolist()[0]
            sp0 = self.exp_par['name'].tolist()[1]
            save_plot_2d(ax0, ax1, arr_value, xlabel=sp0, ylabel=sp1, color=ec,
                         filename=path.join(path1, filename), zmin=valmin, zmax=valmax, levels=levels,
                         mark_maximum=mark_maximum, keep_plots=self.keep_plots, support_points=support_points)

        elif len(arr_value.shape) == 3 and arr_value.shape[0] < 6:
            ax2 = self.axes[1]
            ax1 = self.axes[2]
            sp2 = self.exp_par['name'].tolist()[1]
            sp1 = self.exp_par['name'].tolist()[2]
            for slice_n in range(arr_value.shape[0]):
                save_plot_2d(ax1, ax2, arr_value[slice_n], xlabel=sp1, ylabel=sp2, color=ec,
                             filename=path.join(path1, filename+'_'+str(slice_n)), zmin=valmin, zmax=valmax,
                             levels=levels, mark_maximum=mark_maximum, keep_plots=self.keep_plots)

        if len(arr_value.shape) >= 3:
            # plot projections onto two parameters at a time
            for i in range(len(self.exp_par)):
                for j in range(i):
                    ax2 = self.axes[i]
                    ax1 = self.axes[j]
                    sp2 = self.exp_par['name'].tolist()[i]
                    sp1 = self.exp_par['name'].tolist()[j]
                    projection = np.empty((self.steplist[i], self.steplist[j]))
                    for k in range(self.steplist[i]):
                        for ll in range(self.steplist[j]):
                            projection[k, ll] = np.nanmax(np.take(np.take(arr_value, indices=k, axis=i), indices=ll, axis=j))
                    save_plot_2d(ax1, ax2, projection, xlabel=sp1, ylabel=sp2, color=ec,
                                 filename=path.join(path1, filename+'_'+sp1+'_'+sp2), zmin=valmin, zmax=valmax,
                                 levels=levels, mark_maximum=mark_maximum, keep_plots=self.keep_plots)


    def plot_results(self, mark_maximum=True):
        """
        Save grid result plots or interpolated GP predictions and available diagnostic traces.
        :param mark_maximum: (bool, default True) Mark maxima in supported two-dimensional plots and projections.

        :return: no return value
        """
        if self.optimizer == 'grid':
            self.plot_array(np.nan_to_num(self.results, nan=0), arr_variance=np.nan_to_num(self.variances, nan=0.0),
                            filename='prediction_gpcam', mark_maximum=mark_maximum)
        elif self.optimizer == 'gpcam':
            path1 = path.join(self.spath, 'plots')
            if not path.isdir(path1):
                mkdir(path1)
            # self.plot_array(self.prediction_gpcam, filename=path.join(path1, 'prediction_gpcam'), mark_maximum=True)

            if self.show_support_points:
                support_points = self.gpCAMstream['position'].to_numpy()
                if support_points.dtype == object and len(support_points) > 0:
                    support_points = np.stack(support_points)
                    vv = self.gpCAMstream[['value', 'variance']].to_numpy()
                    support_points = np.concatenate((support_points,
                                                     self.gpCAMstream[['value', 'variance']].to_numpy()), axis=-1)
                else:
                    support_points = None
            else:
                support_points = None

            if len(self.axes) > 1:
                interp = LinearNDInterpolator(self.gp_evaluation_points, self.prediction_gpcam)
            else:
                interp = interp1d(np.array(self.gp_evaluation_points).squeeze(), self.prediction_gpcam, fill_value=np.nan,
                                  bounds_error=False, kind='linear')

            mesh = np.meshgrid(*self.axes, indexing='ij')
            stacked = np.stack(mesh, axis=-1)
            plot_positions = np.array(stacked.reshape(-1, len(self.axes)), dtype=np.float32)

            self.plot_array(interp(plot_positions).reshape(self.steplist),
                            filename='prediction_gpcam', mark_maximum=mark_maximum,
                            support_points=support_points)

            # plot hyperparameters (primary y-axis) and mutual information (secondary y-axis)
            hy_cols = [col for col in self.gpCAMstream.columns if col.startswith('hy')]
            has_mi = 'mutual information' in self.gpCAMstream.columns

            if hy_cols or has_mi:
                import matplotlib.pyplot as plt
                import matplotlib

                all_cols = (['mutual information'] if has_mi else []) + hy_cols
                filtered = self.gpCAMstream[all_cols].copy()
                filtered.insert(0, 'index', self.gpCAMstream.index)
                filtered = filtered.dropna()

                if not filtered.empty:
                    font = {'family': 'sans-serif', 'weight': '200', 'size': 14}
                    matplotlib.rc('font', **font)
                    fig, ax1 = plt.subplots()
                    x = filtered['index'].to_numpy()

                    if hy_cols:
                        for col in hy_cols:
                            ax1.plot(x, filtered[col].to_numpy(), label=col)
                        ax1.set_yscale('symlog')
                        ax1.set_ylabel('hyperparameter')

                    if has_mi:
                        ax2 = ax1.twinx()
                        ax2.plot(x, filtered['mutual information'].to_numpy(),
                                 color='tab:orange', linestyle='--', label='mutual information')
                        ax2.set_ylabel('mutual information')
                        ax2.set_yscale('symlog')
                        ax2.yaxis.set_major_locator(
                            matplotlib.ticker.SymmetricalLogLocator(base=10, linthresh=2))
                        ax2.yaxis.set_minor_locator(
                            matplotlib.ticker.SymmetricalLogLocator(base=10, linthresh=2,
                                                                     subs=np.arange(2, 10)))
                        ax2.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation())
                        ax2.tick_params(axis='y', which='both', right=True)

                    ax1.set_xlabel('iteration')
                    handles, labels = ax1.get_legend_handles_labels()
                    if has_mi:
                        h2, l2 = ax2.get_legend_handles_labels()
                        handles += h2
                        labels += l2
                    ax1.legend(handles, labels, loc='upper left')
                    plt.tight_layout()

                    hypars_path = path.join(path1, 'hypars')
                    plt.savefig(hypars_path + '.pdf')
                    plt.savefig(hypars_path + '.png')
                    plt.close('all')


    def results_io(self, load=False):
        """
        Load or save observations for the configured optimizer in the project results directory.
        :param load: (bool, default False) Load saved optimizer results when True; otherwise save pickle and JSON files.
                     Grid loading restores retained means, variances, and counts. Legacy grids without aggregation
                     metadata retain one observation per populated cell; unsupported formats raise ValueError.

        :return: no return value
        """
        if self.optimizer == 'grid':
            if load:
                with open(path.join(self.spath, 'results', 'pse_grid_results.pkl'), 'rb') as file:
                    self.results = pickle.load(file)
                with open(path.join(self.spath, 'results', 'pse_grid_variances.pkl'), 'rb') as file:
                    self.variances = pickle.load(file)
                with open(path.join(self.spath, 'results', 'pse_grid_iterations.pkl'), 'rb') as file:
                    self.n_iter = pickle.load(file)
                try:
                    with open(path.join(self.spath, 'results', 'pse_grid_results.json')) as file:
                        aggregation = json.load(file).get('aggregation')
                except FileNotFoundError:
                    aggregation = None
                if aggregation is None:
                    # Older grids retained only the last reading, despite a
                    # larger repeat count. Only that single reading is recoverable.
                    self.n_iter = np.where(np.isfinite(self.results), 1., 0.)
                    logger.warning('Loaded legacy grid as one retained observation per populated cell; '
                                   'previous overwritten readings cannot be recovered.')
                elif aggregation != 'inverse_variance_mean_v1':
                    raise ValueError('Unsupported grid aggregation format: ' + str(aggregation))
            else:
                with open(path.join(self.spath, 'results', 'pse_grid_results.pkl'), 'wb') as file:
                    pickle.dump(self.results, file)
                with open(path.join(self.spath, 'results', 'pse_grid_variances.pkl'), 'wb') as file:
                    pickle.dump(self.variances, file)
                with open(path.join(self.spath, 'results', 'pse_grid_iterations.pkl'), 'wb') as file:
                    pickle.dump(self.n_iter, file)
                # create a json output
                results_data = pack(self.results)
                variances_data = pack(self.variances)
                iterations_data = pack(self.n_iter)
                json_out = {
                    'aggregation': 'inverse_variance_mean_v1',
                    'results': results_data,
                    'variances': variances_data,
                    'iterations': iterations_data,
                    'param_names': self.exp_par['name'].to_list(),
                    'axes': [list(ax) for ax in self.axes],
                }
                with open(path.join(self.spath, 'results', 'pse_grid_results.json'), 'w') as file:
                    json.dump(json_out, file)
        elif self.optimizer == 'gpcam':
            if load:
                with open(path.join(self.spath, 'results', 'gpCAMstream.pkl'), 'rb') as file:
                    self.gpCAMstream = pickle.load(file)
            else:
                with open(path.join(self.spath, 'results', 'gpCAMstream.pkl'), 'wb') as file:
                    pickle.dump(self.gpCAMstream, file)
                # create a json output
                path_name = path.join(self.spath, 'results', 'gpCAMstream.json')
                self.gpCAMstream.to_json(path_name, orient="records", indent=2)
        else:
            raise NotImplementedError('Unknown optimization method')

    # ---------------------------------------------------------------------------------
    # core optimization routines
    # ---------------------------------------------------------------------------------

    def gpcam_record_observation(self, result, defer_updates=False):
        """
        Append a real observation and replace the model's data from the stream.

        Uses the existing observation-record format, including caller metadata.
        The optimizer must already exist. Rebuilding removes temporary pending
        observations and resets gp_iteration to the number of real observations.
        Retire this trial before restoring remaining pending placeholders. Unless
        deferred, apply the shared acquisition transition or established training
        cadence. Callers own synchronization, persistence, and error handling.
        :param result: (dict) Completed stream record containing a distinct nonempty "trial_id", "position",
                       "value", "variance", and any stream metadata supplied by the caller.
        :param defer_updates: (bool, default False) Record/retire only; caller must later invoke
                              gpcam_update_acquisition_model(method=None, outputs=True,
                              force=True, refresh_data=False) when its update policy permits.

        :return: no return value
        """
        if not isinstance(result['trial_id'], str) or not result['trial_id']:
            raise ValueError('Observation trial ID must be a nonempty string.')
        if result['trial_id'] in self.gpCAMstream['trial_id'].values:
            raise ValueError('Observation trial ID is already recorded: ' + result['trial_id'])
        self.gpCAMstream.loc[len(self.gpCAMstream)] = result
        self.gpcam_init_ae(just_gpcamstream=True)
        self.complete_trial(result['trial_id'])
        if not defer_updates:
            self.gpcam_update_acquisition_model(
                method=None, outputs=True, force=True, refresh_data=False)

    def gpcam_replace_dataset(self, data_points):
        """
        Replace real observations from parameter-name records and reload data.

        Records contain ``trial_id``, ``parameters``, ``value``, and optional ``variance``.
        Preserve the existing replacement defaults: absent parameters become
        zero, and missing, None, or zero variance uses signal_estimate * 1e-6.
        Existing stream columns are retained, with sequential iteration labels.
        The optimizer must exist; callers own pending trials, training, status,
        synchronization, and persistence. Errors propagate without rollback.

        An empty replacement creates a data-free optimizer, preserving current
        hyperparameters, and resets the stream and iteration count. Pending
        trials remain the caller's responsibility.
        Replacement invalidates core acquisition-training readiness.
        :param data_points: (iterable of dict) Replacement records with distinct nonempty "trial_id", a "parameters"
                            mapping, "value", and optional "variance". An empty iterable clears the real dataset.

        :return: no return value
        """
        self._acquisition_ready = False
        self.gpCAMstream = self.gpCAMstream.iloc[0:0].copy()
        trial_ids = set()
        for dp in data_points:
            trial_id = dp['trial_id']
            if not isinstance(trial_id, str) or not trial_id or trial_id in trial_ids:
                raise ValueError('Replacement observations require distinct nonempty trial IDs.')
            trial_ids.add(trial_id)
            params = dp.get("parameters", {})
            position = np.array(
                [params.get(row.name, 0.0) for row in self.exp_par.itertuples()]
            )
            variance = float(dp.get("variance") or self.signal_estimate * 1e-6)
            self.gpCAMstream.loc[len(self.gpCAMstream)] = {
                "trial_id": trial_id,
                "parameter names": self.exp_par["name"].to_list(),
                "position": position,
                "value": float(dp["value"]),
                "variance": variance,
                "mutual information": None,
                "itlabel": len(self.gpCAMstream),
            }

        self.gpcam_init_ae(just_gpcamstream=True)

    def gpcam_phantom_tell(self, points):
        """
        Append temporary posterior-mean observations for supplied positions.

        Accept a single position or a batch with one position per row. Means
        are evaluated for the whole batch before appending it to the optimizer.
        Do nothing until nonempty real data meet the initial-data quota.
        The optimizer must already have data. Callers own pending-point tracking,
        synchronization, and training; the real observation stream is unchanged.
        :param points: (array-like) Single position of length D or batch of shape V x D. Empty input is ignored.
                       Placeholder variance is signal_estimate * 1e-7.

        :return: no return value
        """
        # Frank Heinrich: defer phantoms until the initial-data threshold is met. Initial
        # suggestions are random and exclude pending positions directly, so early
        # posterior predictions add work and failure paths without aiding selection.
        # Still require real data when the configured threshold is zero.
        if not self.gpcam_acquisition_eligible():
            return
        points = np.atleast_2d(points)
        if points.size == 0:
            return
        pred_mean = np.atleast_1d(self.my_ae.posterior_mean(points)["m(x)"])
        pred_var = np.atleast_1d([self.signal_estimate * 1e-7] * points.shape[0])
        self.my_ae.tell(points, pred_mean, pred_var, append=True)

    def gpcam_refresh_outputs(self):
        """
        Predict, record diagnostics on the last observation, and plot.

        Requires a model with data and a nonempty real observation stream.
        Callers own training, status, synchronization, and persistence. Errors
        propagate so each caller retains its existing failure policy.

        :return: no return value
        """
        self.gpcam_prediction()
        hypars = self.my_ae.hyperparameters.tolist()
        for i, val in enumerate(hypars):
            self.gpCAMstream.at[self.gpCAMstream.index[-1], f"hy{i}"] = val
        self.gpCAMstream.at[self.gpCAMstream.index[-1], 'mutual information'] = self.mutual_information_gpcam
        self.plot_results()

    def gpcam_acquisition_eligible(self):
        """
        Check whether real observations permit acquisition preparation.

        :return: (bool) True for a nonempty real dataset meeting the initial quota.
        """
        return (self.optimizer == 'gpcam' and len(self.gpCAMstream) > 0
                and len(self.gpCAMstream) >= self.gpcam_init_dataset_size)

    def gpcam_is_acquisition_ready(self):
        """
        Check successful preparation of the current acquisition model without changing it.

        :return: (bool) True when an eligible model has completed acquisition preparation.
        """
        return self.my_ae is not None and self.gpcam_acquisition_eligible() and self._acquisition_ready

    def gpcam_update_acquisition_model(self, method='global', outputs=False, force=False,
                                  refresh_data=True, clear_skipped_training=False):
        """
        Update eligible real and pending model data, train, and refresh acquisition outputs.

        Reuse an already-ready model unless force=True. Below-quota data do not trigger updates.
        Failed training or prediction leaves readiness false and can be retried.
        Preserve iteration accounting and leave registration and persistence to callers.
        :param method: (str or None, default "global") Hyperparameter training method. None selects
                       the observation-training policy after eligibility and reuse checks, including
                       its ownership of deferred-global flags.
        :param outputs: (bool, default False) Refresh diagnostics and plots as well as prediction.
        :param force: (bool, default False) Update even an already prepared model.
        :param refresh_data: (bool, default True) Reload real data before restoring pending placeholders.
        :param clear_skipped_training: (bool, default False) Clear core's deferred-global flag after
                                       successful training, before outputs. False leaves it caller-owned.
                                       When method=None, the observation policy controls this instead.

        :return: (bool) True if acquisition is ready, False when real data are insufficient.
        """
        if not self.gpcam_acquisition_eligible():
            return False
        if self.gpcam_is_acquisition_ready() and not force:
            return True
        manage_deferred_training = False
        if method is None:
            ready = self.gpcam_is_acquisition_ready()
            method, manage_deferred_training = self.gpcam_observation_training_policy(ready)
            clear_skipped_training = manage_deferred_training and ready and method == 'global'
        if self.my_ae is None:
            raise RuntimeError('Call initialize() before preparing acquisition.')
        self._acquisition_ready = False
        if refresh_data:
            iteration = self.gp_iteration
            self.gpcam_init_ae(just_gpcamstream=True)
            self.gp_iteration = iteration
        points = [trial.position for trial_id, trial in self._in_flight.items()
                  if trial_id not in self.gpCAMstream['trial_id'].values]
        self.gpcam_phantom_tell(points)
        self.gpcam_train(method=method)
        if clear_skipped_training:
            self.skipped_global_training = False
        if outputs:
            self.gpcam_refresh_outputs()
        else:
            self.gpcam_prediction()
        if manage_deferred_training and method == 'global':
            self.skipped_global_training = False
        self._acquisition_ready = True
        return True

    def record_progress(self):
        """
        Record completed-observation or retained-grid-reading progress as a percentage.

        GP progress uses real observations divided by the configured trial target.
        Grid progress sums retained readings capped at miniter per populated cell,
        divided by the required readings across all cells. Missing results contribute
        zero. At least one reading per cell and a denominator of one are used for
        nonpositive targets. Clamp to 0–100 percent; pending work never contributes.
        This scans grid arrays without maintaining incremental state. It does not
        train, save, alter observations, or determine lifecycle completion.

        :return: no return value
        """
        if self.optimizer == 'gpcam':
            fraction = len(self.gpCAMstream) / max(self.gpcam_iterations, 1)
        elif self.optimizer == 'grid':
            required = max(self.miniter, 1)
            retained = np.where(np.isnan(self.results), 0., np.clip(self.n_iter, 0., required))
            fraction = float(np.sum(retained)) / max(self.results.size * required, 1)
        else:
            raise NotImplementedError('Unknown optimization method')
        self.task_dict['progress'] = '{:.2f}%'.format(min(max(fraction, 0.), 1.) * 100)

    def gpcam_process_measurement(self, result, has_pending_results=None):
        """
        Submit a complete worker record and raise returned errors after GP data saves.

        No queue is retrieved here. An overriding submission adapter returning None
        owns issue handling (as ROADMAP does).
        :param result: (dict) Completed measurement with a registered trial_id and metadata.
        :param has_pending_results: (callable or None, default None) Core queue check after bookkeeping.

        :return: no return value
        """
        outcome = self.submit_result(result['trial_id'], result.get('value'), result.get('variance'),
                                     result=result, has_pending_results=has_pending_results)
        if outcome is not None:
            _, issue = outcome
            if issue is not None and issue.error is not None:
                raise issue.error

    def gpcam_sample_initial_point(self, candidate_points=None, excluded_points=None):
        """
        Draw an initial candidate, avoiding supplied positions if possible.

        Supply excluded positions as rows. Defaults to the evaluation grid.
        Try up to twenty draws to avoid excluded positions. If all attempts fail,
        return one extra unrestricted random draw.
        Selection is best-effort: exhausted retries may return an excluded point.
        Return the pool element unchanged; callers decide whether to copy it.
        This does not register pending work or alter the model or iteration count.
        :param candidate_points: (array-like or None, default None) Nonempty pool of candidate rows; None uses gp_evaluation_points.
        :param excluded_points: (array-like or None, default None) Positions to avoid, supplied as rows; None excludes no points.

        :return: (array-like) Selected pool element, which may be excluded if retries are exhausted.
        """
        if candidate_points is None:
            candidate_points = self.gp_evaluation_points
        if excluded_points is not None:
            excluded_points = np.asarray(excluded_points)
        for _ in range(20):
            point = candidate_points[np.random.randint(len(candidate_points))]
            if (excluded_points is None or excluded_points.size == 0
                    or not np.any(np.all(excluded_points == point, axis=1))):
                return point
        return candidate_points[np.random.randint(len(candidate_points))]

    def gpcam_ask_points(self, n=1, bounds=None):
        """
        Suggest initial samples or ask gpCAM, selecting one mode for the whole batch.

        When the completed observation count is below gpcam_init_dataset_size at entry, return all
        n points from initial sampling, even when the batch crosses that threshold.
        Every initial point is drawn randomly from gp_discrete_points when supplied,
        otherwise gp_evaluation_points. Draws avoid completed, pending, and earlier
        batch points for twenty attempts, then take one unrestricted draw on
        exhaustion. Avoidance is best-effort. Initial sampling ignores continuous
        bounds. No counters or pending registrations change. Eligible unprepared
        models are restored, globally trained, and predicted before acquisition;
        successful preparation is reused. Empty zero-quota acquisition raises.
        Otherwise, default continuous bounds are the axis endpoints. Explicit discrete
        candidates take precedence and retain their list representation, which
        gpCAM distinguishes from an ndarray of continuous bounds. Return the
        full ask result; callers own selection, dispatch, pending observations,
        subsequent training, and iteration bookkeeping.
        :param n: (int, default 1) Positive number of initial samples or acquisition suggestions requested.
        :param bounds: (array-like or None, default None) D x 2 continuous bounds. None uses axis endpoints.
                       Configured discrete candidates take precedence over continuous bounds.

        :return: (dict) Initial candidate rows under "x", or the full gpCAM ask result including
                 suggested positions under "x" and acquisition information.
        """
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('n must be a positive integer.')
        if len(self.gpCAMstream) < self.gpcam_init_dataset_size:
            used_points = [trial.position for trial in self._in_flight.values()]
            used_points.extend(self.gpCAMstream['position'].to_list())
            pool = (self.gp_discrete_points if self.gp_discrete_points is not None
                    else self.gp_evaluation_points)
            points = []
            for _ in range(n):
                point = self.gpcam_sample_initial_point(
                    candidate_points=pool, excluded_points=used_points,
                )
                points.append(point)
                used_points.append(point)
            return {'x': points}

        if not self.gpcam_update_acquisition_model():
            raise RuntimeError('Acquisition requires a real observation. Use a positive gpcam_init_dataset_size.')

        if self.gp_discrete_points is not None:
            input_set = self.gp_discrete_points
        elif bounds is not None:
            input_set = np.array(bounds)
        else:
            input_set = np.array([(axis[0], axis[-1]) for axis in self.axes])
        return self.my_ae.ask(
            input_set=input_set,
            n=n,
            method='global',
            acquisition_function=self.acq_func,
            info=True,
        )

    def gpcam_posterior_variance(self, points, add_noise=None):
        """
        Evaluate marginal posterior variances at one point or a batch of points.

        Delegate to the current optimizer without training, changing readiness,
        recording outputs, or persisting data. The caller owns synchronization,
        model/data readiness, and error handling. Optimizer exceptions propagate.
        :param points: (array-like) One position of length D or a batch of shape N x D.
        :param add_noise: (bool or None, default None) Forward an explicit noise setting;
                          None omits the argument and preserves the optimizer default.

        :return: (array-like) Optimizer's marginal variances under "v(x)", preserving its shape/type.
        """
        kwargs = {'variance_only': True}
        if add_noise is not None:
            kwargs['add_noise'] = add_noise
        return self.my_ae.posterior_covariance(np.atleast_2d(points), **kwargs)['v(x)']

    def gpcam_prediction(self, max_samplesize=500):
        """
        Predict the posterior mean and variance on the configured evaluation points.
        Store the prediction arrays and sampled mutual information on this object.
        :param max_samplesize: (int, default 500) Maximum number of evaluation points sampled for posterior variance
                               and mutual information. Variance is interpolated when only a subset is sampled.

        :return: no return value
        """

        def scale_up(dsgrid, dsvalues, usgrid):
            """
            Interpolates a (downscaled) discreate grid of values onto a denser (upscaled) grid
            :param dsgrid: (np array) the discrete set of downscaled grid positions
            :param dsvalues: (np array) the discrete set of downscaled grid values
            :param usgrid:  (np array) the upscaled grid positions
            :return: (np array) the upscaled grid values
            """

            dsgrid = np.asarray(dsgrid)
            usgrid = np.asarray(usgrid)
            n_dim = 1 if dsgrid.ndim == 1 else dsgrid.shape[1]

            if n_dim == 1:
                # one-dimensional grid
                x = dsgrid.reshape(-1)
                order = np.argsort(x)
                x = x[order]
                y = np.asarray(dsvalues)[order]
                interp_var = interp1d(x, y, bounds_error=False, fill_value="extrapolate", kind="linear")
                usvalues = interp_var(usgrid.reshape(-1))
            else:
                # multi-dimensional grid
                interp_var = LinearNDInterpolator(dsgrid, dsvalues, fill_value=np.nan)
                usvalues = interp_var(usgrid)

            # replace and nan for grid positions outside the convex hull defined by the dsgrid points with nearest
            # neighbor interpolation
            if np.isnan(usvalues).any():
                nn_interp = NearestNDInterpolator(dsgrid, dsvalues)
                nan_mask = np.isnan(usvalues)
                usvalues[nan_mask] = nn_interp(usgrid[nan_mask])

            return usvalues

        prediction_positions = self.gp_evaluation_points

        # Use sparse prediction points for variance and mutual information
        n = prediction_positions.shape[0]
        sample_size = min(n, max_samplesize)
        idx = np.random.choice(n, sample_size, replace=False)
        sparse_positions = prediction_positions[idx]

        self.prediction_gpcam = self.my_ae.posterior_mean(prediction_positions)["m(x)"]
        # self.prediction_gpcam = mean.reshape(self.steplist)

        # Variance is expensive to calculate above 2 dimensions and for many points. Use sparse samples
        sparse_variance = self.gpcam_posterior_variance(sparse_positions, add_noise=False)
        if sample_size == n:
            # Every candidate was evaluated, so only undo the sampling order.
            # Interpolation is unnecessary and fails for valid discrete spaces
            # containing a single point or collinear points in several dimensions.
            self.prediction_var_gpcam = np.empty_like(sparse_variance)
            self.prediction_var_gpcam[idx] = sparse_variance
        else:
            # Scale back up only when variance points were actually downsampled.
            self.prediction_var_gpcam = scale_up(sparse_positions, sparse_variance, prediction_positions)
        # self.prediction_var_gpcam = var.reshape(self.steplist)

        mutual_information = self.my_ae.gp_mutual_information(sparse_positions)['mutual information']
        self.mutual_information_gpcam = float(mutual_information)

    def gpcam_train(self, method='mcmc'):
        """
        Train GP hyperparameters after nudging them inside their configured bounds.
        :param method: (string, default "mcmc") Training method passed to gpCAM, such as "global", "local", or "mcmc".

        :return: no return value
        """
        def _hyperparameters_inside_bounds(hyperparameters, bounds, rel_eps=1e-12):
            """
            Return hyperparameters safely inside finite bounds.

            This avoids failures in optimizers that internally rescale parameters to
            [0, 1] and then reject tiny floating-point excursions outside that range.
            Values exactly on a finite lower or upper bound are nudged inward by a
            small relative amount. Infinite bounds, if ever used, are left unchanged.
            """
            hyperparameters = np.asarray(hyperparameters, dtype=float)
            bounds = np.asarray(bounds, dtype=float)

            lower = bounds[:, 0]
            upper = bounds[:, 1]
            width = upper - lower

            safe_lower = np.where(
                np.isfinite(lower) & np.isfinite(width),
                lower + rel_eps * width,
                lower,
            )
            safe_upper = np.where(
                np.isfinite(upper) & np.isfinite(width),
                upper - rel_eps * width,
                upper,
            )

            return np.minimum(np.maximum(hyperparameters, safe_lower), safe_upper)

        # SciPy's differential_evolution rescales x0 into [0, 1] internally.
        # If a hyperparameter sits exactly on a bound, floating-point roundoff can
        # produce a tiny value such as -1e-16 after scaling, which SciPy treats as
        # outside the bounds.  Therefore, nudge hyperparameters slightly inside the
        # open interval before training instead of clipping exactly to the bounds.
        self.my_ae.set_hyperparameters(
            _hyperparameters_inside_bounds(self.my_ae.hyperparameters, self.hyper_bounds)
        )
        # print('New hyperparameters: ', self.my_ae.hyperparameters)
        self.my_ae.train(
            hyperparameter_bounds=self.hyper_bounds,
            method=method,
            max_iter=10000
        )

    def gridsearch_nearest_indices(self, position, tolerance=0.1):
        """
        Return the nearest grid point's index tuple, or None for no match.

        Each coordinate must be within ``tolerance`` times the local axis
        spacing of its nearest grid coordinate (inclusive). For nonuniform
        axes, use the adjacent interval toward the supplied coordinate; beyond
        an endpoint use its only adjacent interval. Singleton axes require an
        exact match. Tolerance is a finite nonnegative fraction; zero is exact.
        Equal-distance ties choose the lower coordinate. No Cartesian grid is
        materialized, and returned indices refer to the original axis ordering.
        Malformed positions/tolerances and invalid axes raise exceptions; all axes
        are validated even when another coordinate has no match.
        :param position: (array-like) One finite measured coordinate per grid axis.
        :param tolerance: (float, default 0.1) Finite nonnegative fraction of local axis spacing allowed for matching.
                          Zero requires an exact match; positions outside tolerance return None.

        :return: (tuple of int or None) Nearest grid indices in the original axis ordering,
                 or None when any coordinate has no match within tolerance.
        """
        position = np.asarray(position, dtype=float)
        tolerance = float(tolerance)
        if position.shape != (len(self.axes),) or not np.isfinite(position).all():
            raise ValueError('Position must contain one finite coordinate per grid axis.')
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError('Grid tolerance must be a finite nonnegative fraction.')

        indices = []
        matched = True
        for axis, value in zip(self.axes, position):
            axis = np.asarray(axis, dtype=float)
            if axis.ndim != 1 or axis.size == 0 or not np.isfinite(axis).all():
                raise ValueError('Grid axes must be nonempty finite one-dimensional arrays.')
            order = np.argsort(axis)
            ordered = axis[order]
            if np.any(np.diff(ordered) <= 0):
                raise ValueError('Grid axis coordinates must be distinct.')
            nearest = int(np.argmin(np.abs(ordered - value)))
            distance = abs(ordered[nearest] - value)
            if distance != 0:
                if len(ordered) == 1:
                    matched = False
                    continue
                neighbor = nearest + (1 if value > ordered[nearest] else -1)
                neighbor = min(max(neighbor, 0), len(ordered) - 1)
                if neighbor == nearest:
                    neighbor = 1 if nearest == 0 else nearest - 1
                spacing = abs(ordered[neighbor] - ordered[nearest])
                limit = tolerance * spacing
                # Allow arithmetic roundoff at the inclusive tolerance boundary,
                # without introducing an absolute tolerance for very fine grids.
                if distance > limit and not np.isclose(distance, limit, rtol=1e-12, atol=0):
                    matched = False
            indices.append(int(order[nearest]))
        return tuple(indices) if matched else None

    def gridsearch_record_observation(self, indices, value, variance, compatibility_sigma=2.):
        """
        Merge one independent reading into a grid cell; return whether retained.

        Stored variance is the uncertainty of the weighted mean, not the spread
        of individual readings. Its inverse already includes the weight of all
        retained observations; multiplying again by n_iter would double-count.
        Compatibility uses compatibility_sigma combined standard deviations.
        An incompatible reading replaces a singleton, but is rejected once two
        or more observations support the stored mean. Counts track only retained
        observations. Callers own lookup, pending tasks, plotting, and saving.
        :param indices: (tuple of int) Grid cell receiving the observation.
        :param value: (float or scalar array) Finite measurement value.
        :param variance: (float or scalar array) Finite nonnegative measurement variance; zero denotes an exact estimate.
        :param compatibility_sigma: (float, default 2.0) Finite nonnegative compatibility threshold in combined standard deviations.

        :return: (bool) True if the observation is retained, False if incompatible with a mean supported
                 by at least two retained observations.
        """
        value = float(np.asarray(value).item())
        variance = float(np.asarray(variance).item())
        compatibility_sigma = float(compatibility_sigma)
        if not math.isfinite(value) or not math.isfinite(variance) or variance < 0:
            raise ValueError('Grid readings require a finite value and a finite nonnegative variance.')
        if not math.isfinite(compatibility_sigma) or compatibility_sigma < 0:
            raise ValueError('Compatibility threshold must be finite and nonnegative.')

        count = float(self.n_iter[indices])
        old_value = float(self.results[indices])
        if not math.isfinite(count) or count < 0 or not count.is_integer():
            raise ValueError('Grid observation count must be a nonnegative integer.')
        if count == 0 or math.isnan(old_value):
            mean, mean_variance, count = value, variance, 1
        else:
            old_variance = float(self.variances[indices])
            if not math.isfinite(old_value) or not math.isfinite(old_variance) or old_variance < 0:
                raise ValueError('Stored grid statistics must have finite values and nonnegative variance.')
            threshold = compatibility_sigma * math.hypot(math.sqrt(old_variance), math.sqrt(variance))
            compatible = abs(value - old_value) <= threshold
            if not compatible:
                if count > 1:
                    logger.warning('Rejected incompatible grid reading at %s: value=%s, stored=%s, count=%s.',
                                   indices, value, old_value, count)
                    return False
                logger.warning('Replaced incompatible singleton at %s: old=%s, new=%s.',
                               indices, old_value, value)
                mean, mean_variance, count = value, variance, 1
            else:
                # Zero variance denotes an exact value. Handle its infinite
                # precision explicitly rather than dividing by zero.
                if old_variance == 0:
                    mean, mean_variance = old_value, 0.
                elif variance == 0:
                    mean, mean_variance = value, 0.
                else:
                    scale = min(old_variance, variance)
                    old_weight, new_weight = scale / old_variance, scale / variance
                    total_weight = old_weight + new_weight
                    mean = (old_weight / total_weight) * old_value + (new_weight / total_weight) * value
                    mean_variance = scale / total_weight
                count += 1

        self.results[indices] = mean
        self.variances[indices] = mean_variance
        self.n_iter[indices] = count
        return True

    def gridsearch_process_measurement(self, result):
        """
        Submit a grid worker record and warn on nonmatches without retirement.

        Preserve measured coordinates/scalar handling. An overriding submission
        adapter returning None owns issue handling (as ROADMAP does). Genuine
        validation errors propagate; ordinary nonmatches log one warning here.
        Print known trials' scalar measurements before submission/lookup; unknown
        IDs and malformed scalar inputs produce no measurement stdout.
        :param result: (dict) Completed result with a registered trial_id, position, value, and variance.

        :return: no return value
        """
        if result['trial_id'] in self._in_flight:
            y, v = np.asarray(result['value']).item(), np.asarray(result['variance']).item()
            print('Collected measurement results x, y, v: {}, {}, {}'.format(
                np.array([result['position']]), y, v))
            print('\n')
        outcome = self.submit_result(result['trial_id'], result.get('value'), result.get('variance'),
                                     result=result)
        if outcome is not None:
            _, issue = outcome
            if issue is not None:
                if issue.code == 'invalid_grid_position':
                    logger.warning('gridsearch_process_measurement: position %s not found in grid.',
                                   result['position'])
                elif issue.error is not None:
                    raise issue.error
