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


class Gp:
    @classmethod
    def create_initialized(cls, **kwargs):
        """Construct a ready instance using its complete subclass lifecycle.

        Hardware readiness precedes model initialization. Default hardware hooks
        treat externally managed hardware as ready; active subclasses implement
        physical setup. An instance is returned only after success.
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
                 resume=True,
                 signal_estimate=10,
                 show_support_points=True,
                 train_global_every=None,
                 gp_discrete_points=None,
                 project_name=''):
        """
        Initialize the GP class.
        :param exp_par: (Pandas dataframe or json or dict) Exploration parameter dataframe with rows: "name", "type",
                        "value", "lower_opt", "upper_opt", "step_opt"
                        'type' refers hereby to what kind of optimization parameter such as 'parameter' or 'compound'
                        it is. This identifier might in future be used to modify, for example, the shape of the search
                        space.
        :param optimizer: (string) Optimizer name 'gpcam', 'gpCAM' (redundant), or 'grid'
        :param gp_discrete_points: (ndarray or list) of shape V x D, where D is the length of the input vector that
                                   defines the grid of possible measurement points. If gp_discrete points is provided,
                                   there still needs to be an exp_par dataframe for plotting and naming.
                                   (string or PathLike) A filename of a packed JSON
                                   file that contains the discrete points, if the string value is 'default file', the
                                   default filename /evaluation_points.json is used.
                                   (None) Discrete points are not used.
                                   Discrete points must be a nonempty finite numeric V x D array.
        :param resume: (bool, default False) loads previous results from the storage path.
        :param signal_estimate: (float) estimated max signal (max - min) for gp hyperparameter setting
        """
        self.acq_func = acq_func
        self.gpcam_iterations = gpcam_iterations
        self.gpcam_init_dataset_size = gpcam_init_dataset_size
        self.gpcam_step = gpcam_step
        self.gp_iteration = 0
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

        # status dict of the type {"status": "running", "progress": "0%", "cancelled": False}
        self.task_dict = {}
        if train_global_every is not None:
            self.train_global_every = train_global_every
        else:
            self.train_global_every = self.parallel_measurements
        self.skipped_global_training = False

        self.my_ae = None
        self._initialized = False
        self._resume_prepared = False
        if not hasattr(self, '_hardware_prepared'):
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

        # A process restart can recover saved registrations. Same-object resume
        # instead keeps the authoritative live registry and its existing queue.
        restore_pending = resume and not hasattr(self, '_in_flight')
        # result queue for communicating with the measurement processes
        # The core server reinitializes this object on resume. Keep registrations
        # and the queue receiving results from measurements already dispatched.
        if not hasattr(self, '_in_flight'):
            self._in_flight: dict[str, PendingTrial] = {}
        if not hasattr(self, '_finished_trial_ids'):
            self._finished_trial_ids: set[str] = set()
        if not hasattr(self, 'measurement_results_queue'):
            self.measurement_results_queue = Queue()

        # initialize new run if result dir is empty
        if resume and not os.listdir(path.join(self.spath, 'results')):
            resume = False

        if self.optimizer == 'grid':
            if not resume:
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

            if resume:
                try:
                    self.results_io(load=True)
                except FileNotFoundError:
                    resume = False
            if not resume:
                columns = ['parameter names', 'position', 'value', 'variance', 'mutual information', 'itlabel', 'trial_id']
                self.gpCAMstream = pd.DataFrame(columns=columns)
                self.gp_iteration = 0

        self.prediction_gpcam = np.zeros(self.steplist)
        self.prediction_var_gpcam = np.zeros(self.steplist)
        self.mutual_information_gpcam = None
        if restore_pending:
            self.iterations_inprogress_load_from_file()

    def initialize(self):
        """Prepare model state after construction or configuration resume.

        Construction loads configuration, observations, and pending registrations.
        This separate phase creates the optimizer and restores pending model
        state. Grid mode needs no model. Hardware, training, outputs, and saving
        remain with callers. Failed initialization can be retried.
        """
        if self._initialized:
            return
        if self.optimizer == 'gpcam':
            self.gpcam_init_ae()
            self.gp_iteration += len(self._in_flight)
            if self._in_flight and len(self.gpCAMstream):
                self.gpcam_add_pending_observations(
                    [trial.position for trial in self._in_flight.values()])
        self._initialized = True

    def _set_discrete_evaluation_points(self, points):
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
        # passing an ndarray there would mean continuous search bounds.
        self.gp_evaluation_points = points
        self.gp_discrete_points = [row for row in points]


    def do_measurement(self, optpars, it_label, entry, q):
        """
        This function performs the actual measurement and needs to be implemented in each subclass. Here, a test
        function providing virtual data is provided
        :param optpars: specific set of parameters for the measurement
        :param it_label: a label for the current iteration
        :param entry: (dict) the record without the results that will be deposited in the result queue
                      dict keys: 'parameter names' (list(str)), 'position': (list),
                     'trial_id': (str), 'itlabel': (int), 'value': float, 'variance': float.
                     Preserve trial_id when returning the completed entry.
        :param q: (multiprocessing.Queue) the result queue
        :return: (result, variance) measurement result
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

    def gp_hardware_initialization(self):
        """
        Method to be implemented in each subclass that initializes the measurement hardware.
        :return: (bool) True if successful, False otherwise.
        """
        return True

    def gp_hardware_shutdown(self):
        """
        Method to be implemented in each subclass that shuts down the measurement hardware.
        :return: (bool) True if successful, False otherwise.
        """
        return True

    def gpcam_init_ae(self, just_gpcamstream=False):
        """Load stream data, creating or clearing the optimizer as needed.

        Stream-only refreshes preserve current hyperparameters. An empty stream
        clears real and temporary optimizer data without passing empties to tell().
        Full initialization creates a fresh optimizer with the default settings.
        """
        # gpCam stream from Pandas dataframe columns to numpy
        x = self.gpCAMstream['position'].to_numpy()
        if x.size != 0 and x.dtype == object:
            x = np.stack(x)
        y = self.gpCAMstream['value'].to_numpy()
        v = self.gpCAMstream['variance'].to_numpy()

        # inherit previous or compute new hyperparameters
        if just_gpcamstream:
            if self.my_ae.x_data is None:
                hyperparameters = self.my_ae.init_hyperparameters
            else:
                hyperparameters = self.my_ae.get_hyperparameters()
            hyperpars = np.array(hyperparameters, copy=True)
        else:
            # Compute Input Ranges
            parlimits = self.exp_par[['lower_opt', 'upper_opt', 'step_opt']].to_numpy()
            ranges = [p[1] - p[0] for p in parlimits]

            # Adjust Length Scales
            #     A good starting point for each length scale is ~20–30% of the input range
            #     A good bound is typically [1% to 100%][1% to 100%] of the input range
            length_scale_init = [0.2 * r for r in ranges]
            length_scale_bounds = [(0.01 * r, r*100) for r in ranges]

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
                calc_inv=False,
                ram_economy=False,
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

    def gpcam_load_discrete_evaluation_points(self, filename):
        with open(filename, 'r') as file:
            packed = json.load(file)
        # Loading after construction must update both views, just like list or
        # ndarray inputs, so predictions do not keep using an obsolete grid.
        self._set_discrete_evaluation_points(unpack(packed))

    def register_trial(self, position, itlabel=None, trial_id=None):
        """Register requested work, or idempotently restore its existing ID.

        Callers provide synchronization, as for other model operations. Positions
        are copied so later hardware updates cannot alter the requested point.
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

    def complete_trial(self, trial_id):
        """Retire one pending trial; return its record, or None for an unknown ID."""
        trial = self._in_flight.pop(trial_id, None)
        if trial is not None:
            self._finished_trial_ids.add(trial_id)
        return trial

    def gpcam_record_observation(self, result):
        """Append a real observation and replace the model's data from the stream.

        Uses the existing observation-record format, including caller metadata.
        The optimizer must already exist. Rebuilding removes temporary pending
        observations and resets gp_iteration to the number of real observations.
        Callers own pending-trial bookkeeping and restoration, training, and
        persistence; callers sharing a model must also provide synchronization.
        """
        if not isinstance(result['trial_id'], str) or not result['trial_id']:
            raise ValueError('Observation trial ID must be a nonempty string.')
        if result['trial_id'] in self.gpCAMstream['trial_id'].values:
            raise ValueError('Observation trial ID is already recorded: ' + result['trial_id'])
        self.gpCAMstream.loc[len(self.gpCAMstream)] = result
        self.gpcam_init_ae(just_gpcamstream=True)

    def gpcam_replace_dataset(self, data_points):
        """Replace real observations from parameter-name records and reload data.

        Records contain ``trial_id``, ``parameters``, ``value``, and optional ``variance``.
        Preserve the existing replacement defaults: absent parameters become
        zero, and missing, None, or zero variance uses signal_estimate * 1e-6.
        Existing stream columns are retained, with sequential iteration labels.
        The optimizer must exist; callers own pending trials, training, status,
        synchronization, and persistence. Errors propagate without rollback.

        An empty replacement creates a data-free optimizer, preserving current
        hyperparameters, and resets the stream and iteration count. Pending
        trials remain the caller's responsibility.
        """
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

    def gpcam_add_pending_observations(self, points):
        """Append temporary posterior-mean observations for supplied positions.

        Accept a single position or a batch with one position per row. Means
        are evaluated for the whole batch before appending it to the optimizer.
        The optimizer must already have data. Callers own pending-point tracking,
        synchronization, and training; the real observation stream is unchanged.
        """
        points = np.atleast_2d(points)
        if points.size == 0:
            return
        pred_mean = np.atleast_1d(self.my_ae.posterior_mean(points)["m(x)"])
        pred_var = np.atleast_1d([self.signal_estimate * 1e-7] * points.shape[0])
        self.my_ae.tell(points, pred_mean, pred_var, append=True)

    def gpcam_record_diagnostics(self):
        """Record current hyperparameters and mutual information on the last row.

        Requires a nonempty observation stream. Callers decide when to train
        and predict, and own plotting, persistence, and error handling.
        """
        hypars = self.my_ae.get_hyperparameters().tolist()
        for i, val in enumerate(hypars):
            self.gpCAMstream.at[self.gpCAMstream.index[-1], f"hy{i}"] = val
        self.gpCAMstream.at[self.gpCAMstream.index[-1], 'mutual information'] = self.mutual_information_gpcam

    def gpcam_refresh_outputs(self):
        """Predict, record diagnostics on the last observation, and plot.

        Requires a model with data and a nonempty real observation stream.
        Callers own training, status, synchronization, and persistence. Errors
        propagate so each caller retains its existing failure policy.
        """
        self.gpcam_prediction()
        self.gpcam_record_diagnostics()
        self.plot_results()

    def gpcam_collect_measurement(self, gpcam_initialized=False):
        """Retrieve one queued result and process it with the core loop policy."""
        result = self.measurement_results_queue.get()
        self.gpcam_process_measurement(
            result,
            gpcam_initialized=gpcam_initialized,
            has_pending_results=lambda: not self.measurement_results_queue.empty()
        )
        return

    def gpcam_process_measurement(self, result, gpcam_initialized=False,
                                 has_pending_results=None):
        """Process a completed observation using core bookkeeping and outputs.

        No queue is read here. The optional has_pending_results callback is
        checked after recording the result and updating pending work/progress,
        at the original deferral point. If it returns True, remember any due
        global training and defer training, outputs, and persistence. Direct
        callers can omit it to process without deferral. The result must carry a
        registered trial_id. Unknown/finished IDs are ignored. Errors propagate.
        """
        trial_id = result['trial_id']
        if trial_id not in self._in_flight:
            logger.warning('Ignoring result for unknown or finished trial %s.', trial_id)
            return
        x = np.array([result['position']])
        y = np.array([result['value']])
        v = np.array([result['variance']])
        print('Collected measurement results x, y, v: {}, {}, {}'.format(x, y, v))
        print('\n')
        self.gpcam_record_observation(result)

        self.complete_trial(trial_id)
        # add the number of already submitted iterations back
        self.gp_iteration += len(self._in_flight)
        progress = float(len(self.gpCAMstream)) / float(self.gpcam_iterations)
        self.task_dict['progress'] = '{:.2f}%'.format(progress * 100)

        if gpcam_initialized:
            # Do not train if more points will be added from the main loop
            if has_pending_results is not None and has_pending_results():
                if len(self.gpCAMstream) % self.train_global_every == 0:
                    self.skipped_global_training = True
                return

            # retell the gpCAM optimizer the measurements in progress
            if self._in_flight:
                meas_points = [trial.position for trial in self._in_flight.values()]
                self.gpcam_add_pending_observations(meas_points)

            # train
            if len(self.gpCAMstream) % self.train_global_every == 0 or self.skipped_global_training:
                self.gpcam_train(method='global')
                self.skipped_global_training = False
            else:
                self.gpcam_train(method='local')
            self.gpcam_refresh_outputs()

        self.results_io()
        self.iterations_inprogress_save_to_file()
        return

    def gpcam_sample_initial_point(self, candidate_points=None, excluded_points=None,
                                   max_attempts=10, resample_on_exhaustion=False):
        """Draw an initial candidate, avoiding supplied positions if possible.

        Supply excluded positions as rows. Defaults to the evaluation grid.
        After max_attempts unsuccessful draws,
        return the last draw, or take one extra random draw when requested.
        Selection is best-effort: exhausted retries may return an excluded point.
        Return the pool element unchanged; callers decide whether to copy it.
        This does not register pending work or alter the model or iteration count.
        """
        if max_attempts < 1:
            raise ValueError('Initial sampling requires at least one attempt.')
        if candidate_points is None:
            candidate_points = self.gp_evaluation_points
        if excluded_points is not None:
            excluded_points = np.asarray(excluded_points)
        for _ in range(max_attempts):
            point = candidate_points[np.random.randint(len(candidate_points))]
            if (excluded_points is None or excluded_points.size == 0
                    or not np.any(np.all(excluded_points == point, axis=1))):
                return point
        if resample_on_exhaustion:
            point = candidate_points[np.random.randint(len(candidate_points))]
        return point

    def gpcam_ask_points(self, n=1, bounds=None):
        """Ask gpCAM using discrete candidates or supplied continuous bounds.

        Default continuous bounds are the axis endpoints. Explicit discrete
        candidates take precedence and retain their list representation, which
        gpCAM distinguishes from an ndarray of continuous bounds. Return the
        full ask result; callers own selection, dispatch, pending observations,
        training, and iteration bookkeeping.
        """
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

    def gpcam_optimization_loop(self):
        """
        The GP main optimization loop
        :return: (bool) True if all iterations finished, False otherwise.
        """
        if not self._initialized:
            raise RuntimeError('Call initialize() before gpcam_optimization_loop().')

        # save and evaluate initial data set if it has been freshly calculate
        print('Checking if sufficient initial measurements.')
        while (self.gp_iteration < self.gpcam_init_dataset_size and not self.task_dict['cancelled'] and
               not self.task_dict['paused']):
            if not self.measurement_results_queue.empty():
                self.gpcam_collect_measurement(gpcam_initialized=False)
            elif len(self._in_flight) < self.parallel_measurements:
                print(f'Preparing initial measurement #{self.gp_iteration}.')
                if self.gp_iteration == 0 and self.gp_discrete_points is not None:
                    next_point = self.gp_discrete_points[0]
                else:
                    # Get in-progress measurement points and stream points
                    meas_points = np.stack(
                        [trial.position for trial in self._in_flight.values()]) if self._in_flight else None
                    stream_array = self.gpCAMstream['position'].to_numpy()
                    stream_points = np.stack(stream_array) if stream_array.shape[0] > 0 else None
                    if meas_points is not None and stream_points is not None:
                        used_points = np.vstack((meas_points, stream_points))
                    else:
                        used_points = meas_points if meas_points is not None else stream_points
                    next_point = self.gpcam_sample_initial_point(excluded_points=used_points)

                self.work_on_iteration(next_point, self.gp_iteration)
                self.gp_iteration += 1
            else:
                # nothing to do
                time.sleep(5)

        # wait for at least one measurement to finished if currently all parallel capacity in use
        printed = False
        while (len(self._in_flight) == self.parallel_measurements and
               not self.task_dict['cancelled'] and not self.task_dict['paused']):
            if not printed:
                print('Waiting for at least one measurement to finish.')
                printed = True
            if not self.measurement_results_queue.empty():
                self.gpcam_collect_measurement(gpcam_initialized=False)
            else:
                time.sleep(5)

        print("Continue to gpCAM measurements...")
        self.gpcam_train(method='global')
        self.gpcam_prediction()
        # self.gpcam_plot()

        while (len(self.gpCAMstream['position'].to_numpy()) < self.gpcam_iterations
               and not self.task_dict["cancelled"] and not self.task_dict["paused"]):
            # print('gpCAM main loop with abortion signal {}'.format(self.task_dict.get("cancelled", False)))
            # print("length of the dataset: ", len(self.my_ae.x_data))

            # first collect any finished measurements as they update the model
            if not self.measurement_results_queue.empty():
                self.gpcam_collect_measurement(gpcam_initialized=True)
            # can we start another measurement?
            elif (self.gp_iteration < self.gpcam_iterations and
                  len(self._in_flight) < self.parallel_measurements):
                # update hyperparameters
                print('Hyperparameters:')
                print(self.my_ae.get_hyperparameters())
                n = self.parallel_measurements - len(self._in_flight)
                n_max = self.parallel_measurements

                submit_counter = 0
                for i in range(n_max):
                    next_points = self.gpcam_ask_points(n=n_max)

                    self.work_on_iteration(next_points['x'][0], self.gp_iteration)
                    self.gp_iteration += 1
                    submit_counter += 1
                    # immediately block this point by updating the gp with the theoretical result
                    # will be later replaced
                    next_point = np.array(next_points['x'][0])
                    self.gpcam_add_pending_observations(next_point.reshape(1, -1))
                    self.gpcam_train(method='local')
                    if submit_counter == n:
                        break
            else:
                # nothing to do
                time.sleep(5)

        printed = False
        while self._in_flight and not self.task_dict["cancelled"] and self.task_dict["paused"]:
            if not printed:
                print('Paused. Waiting for remaining measurements to finish. Stop PSE to abort.')
                printed = True
            if not self.measurement_results_queue.empty():
                self.gpcam_collect_measurement(gpcam_initialized=True)
            else:
                print('Still waiting for remaining measurements to finish.')
                print(self._in_flight)
                time.sleep(60)

        if not self._in_flight:
            # delete iterations in progress log file
            self.iterations_inprogress_delete_file()

        return len(self.gpCAMstream['position'].to_numpy()) >= self.gpcam_iterations


    def gpcam_prediction(self, max_samplesize=500):
        """
        Creates a gp model prediction on all input points defined by the axes and steps of the optimization
        problem defined during object initialization.
        :param max_samplesize: maximum number of evaluation points for the variance and mutual information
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
        sparse_variance = self.my_ae.posterior_covariance(sparse_positions, variance_only=True,
                                                          add_noise=False)["v(x)"]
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

    def gpcam_save_discrete_evaluation_points(self):
        if self.gp_discrete_points is None:
            return
        packed = pack(self.gp_discrete_points)
        with open(path.join(self.spath, 'evaluation_points.json'), 'w') as file:
            json.dump(packed, file)

    def gpcam_train(self, method='mcmc'):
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

    def gpcam_train_async(self):
        opt_obj = self.my_ae.train_async(
            hyperparameter_bounds=self.hyper_bounds,
            max_iter=10000
        )
        # self.my_ae.update_hyperparameters(opt_obj)
        return opt_obj

    def gridsearch_nearest_indices(self, position, tolerance=0.1):
        """Return the nearest grid point's index tuple, or raise ValueError.

        Each coordinate must be within ``tolerance`` times the local axis
        spacing of its nearest grid coordinate (inclusive). For nonuniform
        axes, use the adjacent interval toward the supplied coordinate; beyond
        an endpoint use its only adjacent interval. Singleton axes require an
        exact match. Tolerance is a finite nonnegative fraction; zero is exact.
        Equal-distance ties choose the lower coordinate. No Cartesian grid is
        materialized, and returned indices refer to the original axis ordering.
        """
        position = np.asarray(position, dtype=float)
        tolerance = float(tolerance)
        if position.shape != (len(self.axes),) or not np.isfinite(position).all():
            raise ValueError('Position must contain one finite coordinate per grid axis.')
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError('Grid tolerance must be a finite nonnegative fraction.')

        indices = []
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
                    raise ValueError('Position does not match the singleton grid axis.')
                neighbor = nearest + (1 if value > ordered[nearest] else -1)
                neighbor = min(max(neighbor, 0), len(ordered) - 1)
                if neighbor == nearest:
                    neighbor = 1 if nearest == 0 else nearest - 1
                spacing = abs(ordered[neighbor] - ordered[nearest])
                limit = tolerance * spacing
                # Allow arithmetic roundoff at the inclusive tolerance boundary,
                # without introducing an absolute tolerance for very fine grids.
                if distance > limit and not np.isclose(distance, limit, rtol=1e-12, atol=0):
                    raise ValueError('Position is outside the grid matching tolerance.')
            indices.append(int(order[nearest]))
        return tuple(indices)

    def gridsearch_record_observation(self, indices, value, variance, compatibility_sigma=2.):
        """Merge one independent reading into a grid cell; return whether retained.

        Stored variance is the uncertainty of the weighted mean, not the spread
        of individual readings. Its inverse already includes the weight of all
        retained observations; multiplying again by n_iter would double-count.
        Compatibility uses compatibility_sigma combined standard deviations.
        An incompatible reading replaces a singleton, but is rejected once two
        or more observations support the stored mean. Counts track only retained
        observations. Callers own lookup, pending tasks, plotting, and saving.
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

    def gridsearch_collect_measurement(self):
        """Retrieve one queued result and process it with the core grid policy."""
        result = self.measurement_results_queue.get()
        return self.gridsearch_process_measurement(result)

    def gridsearch_process_measurement(self, result):
        """Process a supplied result using core grid bookkeeping and outputs.

        Updates the nearest cell, completes matching pending work, updates
        progress, saves, and plots without reading a queue. Errors propagate.
        Requires a registered trial_id; unknown/finished IDs are ignored.
        """
        trial_id = result['trial_id']
        if trial_id not in self._in_flight:
            logger.warning('Ignoring result for unknown or finished trial %s.', trial_id)
            return
        x = np.array([result['position']])
        # One measurement fills one scalar grid cell. NumPy 2 no longer
        # implicitly converts one-element arrays when assigning to a scalar.
        y = np.asarray(result['value']).item()
        v = np.asarray(result['variance']).item()
        print('Collected measurement results x, y, v: {}, {}, {}'.format(x, y, v))
        print('\n')

        indices = self.gridsearch_nearest_indices(result['position'])
        self.gridsearch_record_observation(indices, y, v)

        self.complete_trial(trial_id)
        # The result may arrive during the next traversal, before itindex
        # exists there, or belong to a different concurrently measured cell.
        progress = float(np.ravel_multi_index(tuple(indices), self.steplist)) / float(np.prod(self.steplist))
        self.task_dict['progress'] = '{:.2f}%'.format(progress * 100)

        self.results_io()
        self.plot_results()
        return

    def gridsearch_iterate_over_all_indices(self, refinement=False):
        bWorkedOnIndex = False
        # the complicated iteration syntax is due the unknown dimensionality of the results space / arrays
        it = np.nditer(self.results, flags=['multi_index'])

        while (not it.finished and not self.measurement_aborted and not self.task_dict['cancelled'] and
               not self.task_dict['paused']):
            # first collect any finished measurements
            if not self.measurement_results_queue.empty():
                self.gridsearch_collect_measurement()
            elif len(self._in_flight) < self.parallel_measurements:
                itindex = it.multi_index
                print('index : {}'.format(itindex))
                # run iteration if it is first time or the value in results is nan
                invalid_result = np.isnan(self.results[itindex])
                insufficient_iterations = self.n_iter[itindex] < self.miniter
                print('Result present: {}, Insufficient iterations: {}'.format(not invalid_result,
                                                                               insufficient_iterations))
                # Do we need to work on this particular index?
                if invalid_result or insufficient_iterations:
                    bWorkedOnIndex = True
                    position = [self.axes[n][itindex[n]] for n in range(len(self.axes))]
                    itlabel = np.ravel_multi_index(itindex, self.steplist)
                    self.work_on_iteration(position, itlabel)
                it.iternext()
            else:
                if not self._in_flight:
                    # delete iterations in progress log file
                    self.iterations_inprogress_delete_file()
                time.sleep(5)

        return bWorkedOnIndex

    def gridsearch_optimization_loop(self):
        # Grid search
        # every index has at least one result before re-analyzing any data point (refinement)
        bRefinement = False
        opt_finished = False
        while (True and not self.task_dict['paused'] and not self.task_dict['cancelled'] and
               not self.measurement_aborted):
            bWorkedOnAnyIndex = self.gridsearch_iterate_over_all_indices(bRefinement)
            if not bWorkedOnAnyIndex:
                if not bRefinement:
                    # all indices have the minimum number of iterations -> start refinement
                    bRefinement = True
                else:
                    # done with refinement
                    opt_finished = True
                    break
        return opt_finished

    def iterations_inprogress_delete_file(self):
        """
        Deletes any existing current iterations file in the results directory of the active project.
        :return: no return value
        """
        if os.path.exists(path.join(self.spath, 'results', 'current_iterations.pkl')):
            os.remove(path.join(self.spath, 'results', 'current_iterations.pkl'))

    def iterations_inprogress_load_from_file(self):
        """Merge saved pending registrations without changing the saved file.

        Completed GP IDs can remain in a snapshot if results were saved before
        the pending file; skip them. Invalid snapshots fail startup rather than
        being overwritten. Callers synchronize access when loading a live object.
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

    def iterations_inprogress_save_to_file(self):
        """Save requested positions, trial IDs, and labels for pending work."""
        rows = []
        names = self.exp_par['name'].to_list()
        for trial_id, trial in self._in_flight.items():
            row = {name: float(trial.position[i]) for i, name in enumerate(names)}
            row.update({'trial_id': trial_id, 'storage label': trial.itlabel})
            rows.append(row)
        output_df = pd.DataFrame(rows, columns=names + ['trial_id', 'storage label'])
        with open(path.join(self.spath, 'results', 'current_iterations.pkl'), 'wb') as file:
            pickle.dump(output_df, file)

    def plot_array(self, arr_value, arr_variance=None, filename='plot', mark_maximum=False, valmin=None, valmax=None,
                   levels=20, niceticks=False, vallabel='z', support_points=None):

        # onecolormaps = [plt.cm.Greys, plt.cm.Purples, plt.cm.Blues, plt.cm.Greens, plt.cm.Oranges, plt.cm.Reds]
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

    def prepare_start_hardware(self):
        """Prepare active hardware once before model initialization."""
        if not self._hardware_prepared:
            if not self.gp_hardware_initialization():
                return False
            self._hardware_prepared = True
        return True

    def prepare_start(self):
        """Prepare a fresh run while preserving hardware-before-model ordering."""
        self._resume_prepared = False
        self.task_dict.setdefault('cancelled', False)
        self.task_dict.setdefault('paused', False)
        if not self.prepare_start_hardware():
            self.task_dict['status'] = 'failure - could not initialize hardware'
            return False
        self.task_dict['status'] = 'running'
        self.initialize()
        return True

    def prepare_resume(self, **configuration):
        """Prepare this same object for resume without restarting its hardware.

        Optional configuration uses the core constructor arguments, as HTTP
        resume historically did. Base reconfiguration retains subclass state,
        live registrations, the result queue, and prepared hardware. Model
        initialization dispatches to the subclass after configuration completes.
        """
        self._resume_prepared = False
        if configuration:
            Gp.__init__(self, **configuration)
        else:
            self._initialized = False
        self.task_dict.setdefault('cancelled', False)
        self.task_dict['paused'] = False
        self.task_dict['status'] = 'running'
        self.initialize()
        self._resume_prepared = True

    def run(self, task_dict=None, from_pause=False):
        """
        Runs the PSE algorithm. Parameters are provided in the task_dict dictionary.
        :param from_pause: whether to resume the Gp
        :param task_dict: (dict) A dictionary containing the parameters to be passed to the PSE algorithm.
        :return: (bool) True if the algorithm ran successfully, False otherwise.
        """
        self.task_dict = task_dict
        if self.task_dict is None:
            self.task_dict={
                'cancelled': False
            }
        if 'paused' not in self.task_dict:
            self.task_dict['paused'] = False

        if self.optimizer != 'grid' and self.optimizer != 'gpcam':
            self.task_dict['status'] = 'failure - optimization method not implemented'

        if from_pause:
            self.task_dict['status'] = 'running'
            if not self._resume_prepared:
                self.prepare_resume()
            self._resume_prepared = False
        elif not self.prepare_start():
            return False

        while True:
            if self.optimizer == 'grid':
                opt_finished = self.gridsearch_optimization_loop()
            elif self.optimizer == 'gpcam':
                opt_finished = self.gpcam_optimization_loop()

            # test for edge case: user must have unpaused or unstopped before loop finished, continue optimization
            if self.task_dict['paused'] or self.task_dict['cancelled'] or opt_finished or self.measurement_aborted:
                break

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

        self.task_dict['status'] = 'idle'
        return True

    def results_io(self, load=False):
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


    def work_on_iteration(self, position, itlabel):
        """
        Dispatches one registered grid or gpCAM measurement in a worker thread.
        :param position: (tuple, list) parameter values to measure next
        :param itlabel: (any) some iteration label to identify the current iteration
        :return: None after dispatch, or (None, None) if already canceled.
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
            self.iterations_inprogress_save_to_file()
        except RuntimeError as e:
            print('Measurement failed outside of GP {}'.format(e))
            self.task_dict['status'] = 'failure'
            self.measurement_aborted = True

        return None
