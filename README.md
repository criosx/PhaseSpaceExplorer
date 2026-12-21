# PhaseSpaceExplorer

PhaseSpaceExplorer (PSE) provides Gaussian process optimization through gpCAM and
regular-grid exploration. The core package can run its own measurement loop,
serve requests over HTTP, or be extended for an application's measurement hardware.
RabbitMQ and ROADMAP are optional integrations.

## Package structure

| Module | Purpose |
|---|---|
| `pse.gp` | Core `Gp` optimizer, measurement loop, persistence, and plots |
| `pse.gp_server` | Core Flask `GpServer`; runs `Gp.run()` in a background thread |
| `pse.configuration`, `pse.streamlit_components` | GUI support using the shared DataManager file-management library |
| `GUI/` | Streamlit application; launches the core Flask server |
| `pse.roadmap.broker_worker` | Passive `PSEPointService` and RabbitMQ worker for Protocol Studio |
| `pse.roadmap.gp_server` | `BrokerGpServer`; exposes the passive service over HTTP and starts its broker worker |
| `pse/roadmap/GUI/` | ROADMAP Streamlit application; connects to a separately running broker server |
| `archive/roadmap.py` | Archived legacy liquid-handler/QCMD integration; outside the installed packages |

See [ROADMAP integrations](pse/roadmap/README.md) for broker commands, passive
pause/resume behavior, and the legacy hardware integration.

## Installation

From a checkout, install the core package into the Python environment used by your
application or IDE:

```bash
python -m pip install -e .
```

This installs Flask, gpCAM 8.7.0 or newer, Matplotlib, NumPy, pandas, and SciPy. For the optional
ROADMAP broker integration:

```bash
python -m pip install -e '.[roadmap]'
```

The extra adds `aio-pika` and `roadmap-broker-client`. The latter must be available
from your configured package source or installed from your ROADMAP checkout.
The core installation does not require these broker packages or RabbitMQ.

For the Streamlit GUI, also install `requirements.txt` and the separate
`roadmap_datamanager` package from its project:

```bash
python -m pip install -r requirements.txt
python -m streamlit run GUI/main.py
```

The GUI's DataManager integration may require additional dependencies from that
project. The core GUI provides File System and Phase Space Explorer pages, with
its job monitor embedded in the latter. It controls the core server and uses
simulated Ackley measurements; application-specific integrations provide their
own GUIs. Existing saved settings with a legacy `client` entry remain loadable;
that obsolete entry is ignored.

The legacy hardware integration separately requires `lh_manager` and
its configured services; these are not installed by the broker extra.

## Core Python API

The base `Gp` class uses simulated Ackley measurements, with delays to simulate
hardware. A minimal exploration is:

```python
from pse.gp import Gp

parameters = [{
    "name": "x", "type": "parameter", "value": 0.0,
    "lower_opt": 0.0, "upper_opt": 1.0, "step_opt": 0.1,
    "optimize": True,
}]

gp = Gp(
    exp_par=parameters,
    storage_path="pse_run",
    optimizer="gpcam",  # use "grid" for grid search
    gpcam_init_dataset_size=3,
    gpcam_iterations=6,
    restart=False,
)
gp.run()
```

`exp_par` accepts a pandas DataFrame or data convertible to one. At least one
parameter must have `optimize=True`. Pass `restart=True` to load saved measurements
from the same storage directory; initialization then rebuilds the optimizer.

Construction loads configuration, completed observations, and pending trial
registrations. `initialize()` is a separate, idempotent phase that creates the
gpCAM optimizer and restores pending model state; grid mode requires no GP.
`Gp.run()` invokes this phase during startup, after hardware initialization and
before optimization. Core HTTP startup uses this ordering in its worker;
resume only unpauses the retained object; a separate execution request launches its worker.
`prepare_start()` provides ordered preparation without
entering the loop, and `Gp.create_initialized(**constructor_arguments)` constructs
and prepares an instance in one call. The factory is inherited: it completes
the subclass constructor, prepares hardware for an active optimizer, then calls
the subclass's `initialize()`. The default hardware hooks return success without
performing physical setup. This treats externally managed hardware as ready,
so passive ROADMAP services use the inherited lifecycle without an override.
Running a factory-created object does not initialize hardware or model
twice. Hardware-preparation failure raises `RuntimeError`; other preparation
errors propagate. A failed factory attempts to shut down successfully prepared
hardware before propagating the original error.

`prepare_resume()` only unpauses an initialized paused object. It retains the
same model, trained hyperparameters, configuration, pending placeholders, result
queue, hardware, and control dictionary. It leaves status `ready` and does not
launch a loop. Follow it with ordinary `run()` when local execution is wanted.
Configuration arguments are not accepted. Stop the current optimization and
construct a new object to change its settings.
Construction always creates independent control state, readiness flags, trial
registries, and a result queue. Pause/resume retains the existing instance and
does not invoke its constructor again.

`run()` has no `from_pause` argument and never unpauses an object. Calling it
while paused returns immediately without model or hardware work. Calling it
without a control dictionary retains the existing one. An explicitly supplied
dictionary must contain both `cancelled` and `paused`. Cancelled or uninitialized
objects cannot be unpaused with `prepare_resume()`.

Each `run()` call invokes the selected optimization loop once; iteration belongs
to that loop. The loop's completion flag does not trigger automatic reentry.
`run()` reports execution/cleanup success rather than completion of all iterations. Direct Python
callers must wait for the previous call to return (or join its worker thread)
before unpausing and invoking `run()` again. The server already serializes these
operations, and the GUI still performs Resume followed by Run automatically.

File-based recovery is called **restart**, consistently in the constructor,
HTTP startup, and broker configuration:

```python
restarted = Gp(
    exp_par=parameters,
    storage_path="pse_run",
    restart=True,
    keep_in_flight=False,
)
restarted.run()
```

`restart=True` (the default) loads saved completed observations. With
`keep_in_flight=True` (also the default), saved pending trials are registered.
Core restores their GP placeholders during initialization only when completed
observations meet `gpcam_init_dataset_size` and at least one real observation
exists. Below that quota, restart loads real data without predicting or adding
placeholders; pending trials still occupy capacity and are excluded from initial
sampling on a best-effort basis. The acquisition transition restores their
placeholders once the initial-data quota is met. Passive ROADMAP uses the same
real-data threshold, using batch restoration while retaining its own training policy.
With `keep_in_flight=False`, only completed
observations enter the new model; pending trials and their placeholders are
dropped. `restart=False` starts without loading previous observations or trials.
Both options must be booleans. The constructor's former `resume` argument has
been replaced by `restart`; it is no longer accepted.
Saved observations must remain compatible with the supplied parameter names,
ordering, dimensions, and grid geometry; restart does not migrate those schemas.

Core HTTP startup prepares inside its worker. Resume accepts only `{}` and
retains the model without launching a worker. `POST /run_pse` with `{}` separately
starts `Gp.run()` on the retained, initialized, unpaused optimizer. Duplicate
worker launches and invalid lifecycle/configuration requests are rejected.
Failed execution launch leaves the optimizer ready and unpaused for retry.

The core GUI always runs the optimization loop: clearing Pause automatically
sends Resume followed by Run. No separate execution control is needed in the
normal unpause flow. If Resume succeeds but Run fails, the GUI offers Retry or
Stop while configuration remains locked. Retry sends only Run. Startup options
choose file recovery and whether to keep in-flight trials. Optimizer, parameter,
and project/storage settings stay locked while running, paused, or ready.
Passive ROADMAP unpause retains its service/model without a local loop.

Existing-object GUI controls do not require locally loaded startup parameters,
settings, or a results directory. Startup editors and options are shown only
while idle. Parameter selection is validated and serialized only when a new
Start is requested; missing/invalid selection shows a message without submitting
a request. That preparation copies the payload rather than modifying the caller's
dataframe or settings. Detailed optimizer validation remains on the server.
An unsupported saved acquisition name shows a warning and defaults to `variance`,
allowing a supported selection. The File System page refreshes server status
before checking its edit lock. Idle setup with configured folders but a missing
results directory shows File System guidance before directory widgets or saves.
The grid monitor reads saved coordinate metadata and falls back to cell indices
when metadata is unavailable, so it also needs no local parameter configuration.

`initialize()` prepares the model and commits any fresh/drop pending snapshot;
it leaves hardware preparation to its caller. Data-free models are valid:
creating a ready object does not remove
the need for initial sampling or data-availability checks.

Direct callers of `gpcam_optimization_loop()` must first call `initialize()`;
the loop uses the prepared optimizer without reconstructing it. Such callers
remain responsible for hardware and run-status lifecycle handling.

For application-specific measurements, subclass `Gp` and implement
`do_measurement()`, `gp_hardware_initialization()`,
and `gp_hardware_shutdown()`. A measurement implementation must put its completed
entry, including `value` and `variance`, on the supplied results queue. A server
subclass can select that GP class by overriding `pse_go()` and calling
`start_gp_thread(data, gpobject=YourGpClass)`. These startup hooks no longer
accept `from_pause`; resume and retained-object execution have separate endpoints.

### Shared result submission

`Gp.submit_result()` accepts a registered result and owns trial retirement,
progress, model updates, observation/pending saves, and plotting. Initialize the
model before GP submission. Positional submissions use the requested position and
stored trial label; omitted variance uses `signal_estimate * 1e-6`. Callers provide
synchronization. Both optimizer paths share one progress-recording stage after
recording/retirement and one ordered observation-then-pending save stage. GP
model/outputs run between progress and saves; grid plotting runs after saves.

Unpack its return as `accepted, issue`. Acceptance indicates a processed registration,
including deferred updates or a rejected grid reading; it does not indicate optimizer
completion or successful training. Do not truth-test the tuple itself. `issue` is
`None` for clean/deferred submissions, otherwise a `SubmissionIssue` from `pse.gp`
with a stable `code` and optional original `error` (including its traceback):

| Issue code | Accepted | Meaning |
|---|---|---|
| `unknown_trial` | False | No registered work; no conversion, retirement, or saves |
| `invalid_grid_position` | False | Trial remains pending; no aggregation, progress update, saves, or plot; corrected results can reuse the ID |
| `model_update_failed` | True | GP observation and pending state saved, but model preparation, training, or outputs failed |
| `grid_reading_rejected` | True | Aggregation rejected an incompatible reading; retirement and saves still occurred |

Submission returns model/nonmatch issues consistently in core and ROADMAP. Core
worker processors raise returned GP update exceptions after data saves; ordinary
grid nonmatches log a warning instead. ROADMAP logs issues, retaining its service
lock and public `None` return. Nonmatches produce one grid warning in either
processor path, without an unknown-ID or success log. Model issues are logged after saves with the original
traceback. Direct `Gp.submit_result()` callers must inspect returned issues themselves.

Malformed grid positions and invalid grid configuration raise directly, as do
conversion, numerical recording, aggregation, progress, saving, and grid plotting
errors. An ordinary nonmatch returns an invalid_grid_position issue with
`error=None`; direct submission callers inspect it, while core grid processors
and ROADMAP warn and retain the trial for correction. If saving fails after a
caught GP update issue, the save error chains the original model/output exception; no tuple is returned.
Low-level numerical recorders retain their existing exception behavior.

Core processors delegate with `result=entry`, preserving actual measured coordinates
and worker metadata. Their successful return remains `None`. Inherited processors
using ROADMAP's logging adapter leave issue handling to that adapter.
The optional `has_pending_results` callback alone controls GP queue deferral in
both paths. It runs after recording/accounting/progress and only for acquisition-
eligible data; submission never reads a queue itself. None or False means no queue
deferral. True defers model updates; previously ready models also defer saves,
while an initial transition still saves the observation and pending state.
Deferred core global-training intervals remain remembered. ROADMAP supplies no
callback by default and retains its training-cadence hook when updates resume.

Both grid submission paths extract one scalar from value and variance using
`np.asarray(...).item()`. Python numbers, NumPy scalars, and one-element arrays
are supported; empty/multi-element arrays fail before aggregation or saves.
Positional GP values/variances also use explicit extraction before float conversion;
complete GP worker records retain their existing representation. ROADMAP's success
logs use the extracted value, avoiding implicit array-to-scalar conversion.

Both callers delay retirement until grid aggregation or GP recording completes,
then retire before training, plotting, and saves. Conversion/recording errors leave
the trial pending, allowing corrected submissions when recording has not partially
changed data. Rejected grid readings still retire. GP recording can append before
its model-data refresh fails; recovery from that partial state remains deferred.

Submission leaves lifecycle status unchanged, including during training and after
errors. Lifecycle owners manage status; explicit ROADMAP
`replace_data_and_retrain()` retains its separate status transitions.
Both GP paths set `gp_iteration` to completed observations plus remaining pending
trials and record completed-observation progress before model updates or queue checks.
They attempt every nondeferred update regardless of pause/cancellation/abort flags
or total budget, subject to the initial-data threshold. Scheduling/dispatch retains
its lifecycle and budget controls. GP outputs precede saves; grid saves precede plots.

Unknown/finished trial IDs emit one warning from `pse.gp` in both paths, before
conversion or output side effects. ROADMAP does not add a second warning or a
success log. Measurement stdout belongs to `gridsearch_process_measurement()`,
which prints known trials' scalar readings before submission and lookup. Unknown
IDs and malformed scalar inputs do not print measurements. GP processing and
both direct submission APIs produce no measurement stdout; logger/backend
messages retain their existing behavior. Neither submission API has a verbose flag.
There are no external-submission, retirement, update-mode, raise-update-error,
or unknown-trial-warning policy switches. Point-request pending persistence is handled by the core
reservation API below. Core also persists successful cancellation/replay; explicit
finalization retains its existing caller ownership.

Use shared submission for the complete result workflow rather than appending a
record and submitting it again with the same identity.

### Point suggestions

Progress is recorded through `Gp.record_progress()` at the existing core and
passive result-processing points. GP progress is completed real observations
divided by `gpcam_iterations`. Grid progress is the sum of retained readings,
capped at `miniter` for each populated cell, divided by
`results.size * miniter`; missing results contribute zero. For example, three
cells requiring three readings each with counts `[3, 1, 0]` report `44.44%`.
Percentages are capped at 100%; zero/nonpositive denominators use a safe minimum
of one, and grid cells require at least one reading for progress purposes.
Pending work never contributes. A displayed 100% does not override pending-work
or lifecycle completion checks. Grid progress is recalculated from arrays on
each call; incremental accounting is deferred. Calling numerical recorders or
loading results does not introduce additional automatic progress updates.

`Gp.ask_points(n=1, bounds=None, start_index=None)` suggests points without
registering trials, dispatching measurements, advancing counters, or saving.
GP acquisition can lazily restore pending placeholders, train, and predict when
the model is eligible but not yet acquisition-ready. In gpCAM mode it delegates to `gpcam_ask_points()`, which selects
initial sampling when `len(gpCAMstream) < gpcam_init_dataset_size` at call entry.
All `n` points then use initial sampling, even if the batch crosses the threshold.
Every initial point, including the first, is drawn randomly from
`gp_discrete_points` when supplied, otherwise from `gp_evaluation_points`.
Sampling avoids completed, pending, and earlier batch positions for up to twenty
attempts, then takes one additional unrestricted draw on exhaustion. Avoidance
is best-effort and can return duplicates when the pool is exhausted.
Initial sampling returns candidate rows under `x` and ignores continuous bounds.
Once the threshold is reached, it returns the complete acquisition result,
including positions under `x`; discrete candidates override bounds, which
otherwise default to axis endpoints. Suggestions do not advance `gp_iteration`;
the caller still owns dispatch and counter updates.
The core GP scheduler drains queued results before training or suggesting more
work. Initial batches fill available capacity without exceeding the remaining
total trial budget; a batch remains entirely initial when it crosses the initial
quota. Pending trials and `gp_iteration` do not count toward the initial quota:
newly available slots continue receiving initial samples until enough real
observations have completed. Acquisition then restores pending
placeholders, globally trains, and predicts once. An empty dataset with no
pending trial and no initial-sampling quota fails with a configuration error.

`gpcam_acquisition_eligible()` checks for nonempty real data meeting the quota;
`gpcam_is_acquisition_ready()` additionally requires a successfully prepared model.
Both are side-effect-free. `gpcam_record_observation(result)` records and retires
the trial, refreshes real data, and applies training through
`gpcam_update_acquisition_model(method=None, outputs=True, force=True, refresh_data=False)`.
Its first eligible core observation update globally trains,
predicts, records diagnostics on the last observation, and plots once; subsequent
updates follow the existing global/local cadence. Lazy preparation during an ask
remains prediction-only and does not record diagnostics or plot.
Both core observation-update paths use `gpcam_update_acquisition_model()` once: the
first transition, due training intervals, and remembered deferred global work use
global training; other established-phase updates use local training.
ROADMAP inherits the same update method and customizes only
`gpcam_observation_training_policy(acquisition_ready)`, which returns the training
method and whether to manage core's deferred-global flag. Its per-result cadence
ignores previous readiness and deferred core work; it leaves that flag untouched.
Observation callers pass `method=None`, selecting that policy inside
`gpcam_update_acquisition_model()` only after eligibility checks.
Ineligible updates do not evaluate cadence or change deferred-training flags.
`defer_updates=True` records without model updates so callers can perform
bookkeeping and explicitly invoke that update later. Core uses this for queue
deferral and does not train a new acquisition phase while paused or already done.
Direct callers must initialize the model and synchronize shared access. Errors
propagate; if training fails after recording, retry preparation or ask rather
than submitting the same observation again. `gpcam_update_acquisition_model()` is
idempotent and can retry preparation without duplicating observations or phantoms.
The collectors/processors no longer take `gpcam_initialized`.

Acquisition readiness is retained across pause/resume and invalidated by model
reconstruction or dataset replacement. Resume and already-completed runs do not
trigger unconditional training. Each acquisition dispatch requests one point,
adds its placeholder, and trains locally, then returns to result collection.
Collected acquisition results retain the global-training interval and deferred
global-training bookkeeping; intervening results use local training. Pausing
drains outstanding results without starting new work; eligible nondeferred results
still train, including the first acquisition transition. Cancellation and measurement
failure exit scheduling; an explicitly submitted result still follows the shared
model-update policy.

In grid mode it returns up to `n` distinct cells whose result is missing or whose
completed-observation count is below `miniter`, excluding pending cells. Pending
positions reserve their nearest cell within the shared grid-matching tolerance.
`Gp.gridsearch_nearest_indices(position, tolerance=0.1)` returns an index tuple
or `None` when any coordinate has no match. Tolerance is an inclusive fraction
of local axis spacing; singleton axes require exact matches. Malformed/nonfinite
positions, invalid tolerances, and invalid axes raise exceptions. All axes are
validated even if an earlier coordinate has no match. Selection skips unmatched
pending positions without reserving a cell, but their trials still prevent
completion. Validation errors propagate through selection and submission.
Candidates are ranked across the whole grid by lowest `n_iter` first. Among
equal-count candidates, the cursor breaks ties by cyclic distance in C-order
flattened cell numbering. Lower-count cells therefore take precedence regardless
of which side of the cursor they occupy. Pending candidates are unavailable, so
priority is applied among the remaining cells. No batch repeats a cell or falls
back to pending work when too few candidates are available.

The default cursor is the retained object's `_grid_cursor`, independent of
`gp_iteration`. Successful core grid worker starts advance it once, even when
selection skipped cells; failed registration or worker start does not advance
it. Pause/resume retains it, while construction/file restart resets it to zero.
An explicit nonnegative `start_index` overrides the tie origin for that call;
the origin is the cursor modulo the number of cells. Suggestion calls do not
advance the cursor themselves.

Grid results contain `x`, `indices`, flattened `itlabels`, and `next_index`
(the proposed cursor plus the number of suggestions). `exhausted` means the
batch selected every currently available cell, including an empty batch when
none are available. It does not imply optimization completion. `blocked` means
no cell is available while trials remain pending. `complete` means no cell needs
more observations and no trials remain pending.

The core grid scheduler collects queued results before requesting one point at
a time. It waits for pending results even when capacity remains, then rechecks
eligibility; rejected readings and counts below `miniter` can require another
measurement. Completion requires all cells to satisfy the result/count condition,
no pending trials or queued results, and no pause, cancellation, or measurement
failure. The former ordinary/refinement passes use the same eligibility rule and
are now one scheduling process in `gridsearch_optimization_loop()`. The former
`gridsearch_iterate_over_all_indices(refinement=False)` helper has been folded
into that method; direct callers should use `gridsearch_optimization_loop()`,
whose boolean return reports completion rather than attempted dispatch.
Collected results also update the pending-trial snapshot so completed trials
are not restored as outstanding work after restart.

`Gp.request_point(bounds=None)` selects and reserves one
point without starting a measurement worker. It returns `(trial_id, position)`
or `None` for an empty selection. Callers provide synchronization and lifecycle/
budget controls. It requires an existing GP optimizer and uses `ask_points(n=1)`
for selection, including lazy acquisition preparation. The operation order is
selection, guarded GP phantom insertion, trial registration, grid cursor
advancement, then pending-file saving. Empty selections skip those later stages.
Exceptions propagate without rollback: a phantom can remain after registration
failure, and a save failure retains registration/cursor progress. The method does not change `gp_iteration` or lifecycle status.

Passive ROADMAP `request_point(bounds=None)` delegates to this core API under its service
lock. It accepts positional/keyword bounds for signature compatibility but ignores
them, retaining configured continuous bounds and discrete-candidate precedence.
ROADMAP retains parameter/context construction
after core returns, and logging. There is no preparation callback. Parameter-
construction failures now leave the registered/persisted trial and any grid
cursor advancement intact; no successful response is returned. Its public return remains `(trial_id, parameters, pse_context)`. Initial GP requests
rely on the shared phantom guard and perform no placeholder predictions. Ready
requests do not train; eligible unprepared models can train during selection.
There is no additional training after inserting the new phantom. Active core
loops keep their existing queue checks and worker-start/persistence order.

`Gp.gpcam_posterior_variance(points, add_noise=None)` shares marginal-variance
queries between ROADMAP request context and core `gpcam_prediction()`. It accepts
one position or a batch, delegates with `variance_only=True`, and returns the
backend's `v(x)` without changing its shape/type. None omits `add_noise`, preserving
the backend default used by ROADMAP; core prediction explicitly passes False.
The helper does not prepare/train the model, alter readiness, or save outputs;
callers own readiness, synchronization, and error handling. ROADMAP retains its
guard and best-effort fallback to None after phantom insertion and reservation.

When selection has no candidate, `request_point()` returns `None` without
registering work, inserting a placeholder, advancing the cursor, or saving.
This return is deliberately ambiguous: it does not distinguish completed grid
exploration from temporary blocking by pending trials. An in-code TODO defers
an explicit outcome and broker protocol to future work. The broker treats `None`
as normal, logs it, and emits no `pse.point_suggested`. It does not automatically
retry, inspect pending tasks to infer completion, stop, or deregister the service.
Outstanding results remain acceptable; another suggestion requires an explicit
request from the caller. Successful response payloads are unchanged. See the
[ROADMAP protocol documentation](pse/roadmap/README.md) for client implications.
The shared selector expects any evaluated feasible set in `gp_discrete_points`.
Separately retaining ROADMAP's original pre-filter candidate set remains deferred.

### Discrete GP candidates

Pass `gp_discrete_points` as a nonempty numeric array of shape `(V, D)`, where
`D` is the number of optimized parameters. Nested lists, tuples, NumPy arrays,
and lists of NumPy rows are accepted; coordinates must be finite. PSE keeps
candidate rows as a list for gpCAM point selection and a two-dimensional array
for prediction, so selection stays within the supplied candidates.

Explicit candidates are saved to `storage_path/evaluation_points.json` in the
package's packed array format. To load them, pass a filename (string or
`pathlib.Path`) or `gp_discrete_points="default file"` for that default path.
Calling `gpcam_load_discrete_evaluation_points(filename)` on an existing optimizer
updates both its candidates and prediction grid.

## Core HTTP server

Start the core server with an explicit port:

```bash
python -m pse.gp_server 5025
```

For programmatic startup, `GpServer().run(port=5025)` uses a specified port;
`GpServer().run()` selects an available port and prints it. Starting the server
does not start an exploration. Send a JSON configuration to `/start_pse` or use
the GUI. Only `/start_pse` takes constructor arguments; Resume and Run require `{}`.

| Method | Endpoint | Behavior |
|---|---|---|
| GET | `/` | Server health text |
| GET | `/get_status` | Plain-text status including `running`, `pausing`, `paused`, `ready`, `stopping`, or `idle` |
| POST | `/start_pse` | Construct an optimizer with configuration and restart policy, then launch its initial loop |
| GET | `/pause_pse` | Pause the loop, wait for its worker, and retain initialized hardware |
| POST | `/resume_pse` | Unpause the retained optimizer without reconfiguration; send `{}` |
| POST | `/run_pse` | Launch a loop on the retained initialized, unpaused optimizer; send `{}` |
| GET | `/stop_pse` | Stop the loop and shut down hardware |

A paused or ready exploration retains its configuration and hardware. Stop it
before constructing a replacement. Resume alone leaves it ready with no worker;
Run starts execution, and Stop can release it without executing a loop. Normal
loop completion shuts down hardware and reports idle; a completed optimizer
can then be replaced. The GUI follows server state rather than observation
counts when deciding whether configuration can be edited.
It applies recognized states on the first successful poll, including idle after
a short startup/resumed loop has already finished; no extra grace poll is needed.

Stop captures the current optimizer and worker, blocks new lifecycle requests
with HTTP 409 while cleanup is pending, and releases only those captured
references. Status remains `stopping` until cleanup finishes, even if the exiting
loop reports idle first. Repeated Stop requests do not duplicate cleanup.
Cleanup errors retain references for a subsequent Stop attempt.

When startup reports failure, the GUI enters a failed state with Stop available
and Pause disabled. Configuration stays locked until Stop succeeds and the
server reports idle; a failed Stop remains retryable. This does not add automatic
cleanup for the broader hardware/measurement-worker failure paths.

The legacy `client` field is ignored by the core server; it does not select
ROADMAP hardware. Use a server subclass for that purpose.

## Saved data

Paths below are relative to the configured `storage_path` (the working directory
if omitted).

| Path | Contents |
|---|---|
| `results/gpCAMstream.pkl`, `results/gpCAMstream.json` | GP measurements, trial IDs, and recorded per-iteration metadata |
| `results/pse_grid_results.pkl`, `results/pse_grid_variances.pkl`, `results/pse_grid_iterations.pkl` | Grid weighted means, variances of those means, and retained observation counts |
| `results/pse_grid_results.json` | JSON grid results, axes, and parameter names |
| `results/current_iterations.pkl` | Requested positions, trial IDs, and optional storage labels for pending measurements |
| `evaluation_points.json` | Explicitly supplied discrete candidate points, when saved by the optimizer |
| `plots/` | Generated prediction and result plots |

Restart loads measurements from disk and initializes a new GP optimizer. The
package does not write a `gp_state.pkl` snapshot of a live optimizer. Legacy
ROADMAP hardware measurements additionally write `results/results.json` with raw
measurements and controls.

Core and ROADMAP share `Gp._in_flight`, a mapping from trial IDs to
`PendingTrial(position, itlabel)` records. `register_trial()` creates a UUID or
restores a supplied ID; `complete_trial()` retires only that trial. Duplicate
restoration is idempotent when the requested position and label agree, and
conflicting or finished IDs cannot be registered again. Multiple trials may
share a requested position and complete independently. The stored position is
the requested position; a completed record can contain the measured position.

`Gp.cancel_trial(trial_id)` retires a registration and returns its `PendingTrial`,
or `None` for an unknown/already-finished ID. In GP mode it refreshes real data to
remove the cancelled phantom, then restores remaining phantoms under the shared
initial-data guard. It does not train or refresh prediction/plot outputs. Cancelled
trials do not consume the budget: `gp_iteration` becomes completed observations
plus remaining pending registrations. Grid observations/counts and cursor stay
unchanged. A late result for a cancelled identity is ignored.
Core saves pending trials after successful model refresh (or retirement in grid
mode), including an empty snapshot after the final cancellation. Unknown IDs do
not save. Callers own synchronization; ROADMAP retains its lock and logs after
core succeeds. Cancellation does not stop or join workers or physical experiments.
Model errors propagate after retirement/accounting without rollback or saving.
Save failures propagate after the in-memory change; the atomic snapshot writer
leaves the previous file intact if writing/replacement fails.

`Gp.notify_in_flight(trial_id, params)` registers or replays pending work using
optimized parameter names. Matching replay keeps the same pending record and
storage label; conflicting positions, finished IDs, and missing/nonfinite values
are rejected. Existing GP model data and eligible phantoms are refreshed without
training or prediction/plot outputs. `gp_iteration` becomes real observations
plus pending registrations, so replay does not double-count budget usage. Before
initialization, registration/accounting and saving occur without creating a model
or worker. Grid observations and cursor stay unchanged. Core saves after successful
refresh, including matching replays; ROADMAP retains its lock and logs success
after the core save. Registration/validation/model errors propagate before saving;
a model error retains registration/accounting for idempotent retry. Save failures
also propagate without undoing registration. Low-level register_trial() and
complete_trial() still leave persistence to their composite callers.

`work_on_iteration()` registers a core trial before starting its worker and
puts `trial_id` in the measurement entry. Custom `do_measurement()` overrides
must retain that field when posting results. Direct calls to
`gpcam_process_measurement()` or `gridsearch_process_measurement()` likewise
require a registered trial ID; unknown or already-finished results are ignored.
Pause/resume preserves the live registry, queue, and model.
On startup with `restart=True, keep_in_flight=True`, PSE also reads
`results/current_iterations.pkl` before startup can overwrite it, restoring
requested positions, IDs, and storage labels. This works even if no completed
GP measurements have been saved yet. IDs already present in the completed GP
stream are skipped; a missing or empty pending file is valid. An invalid pending
snapshot fails startup without overwriting the file when keeping pending trials.

`restart=True, keep_in_flight=False` skips old pending registrations and builds
from completed observations only. GP placeholders live only in `GPOptimizer`
data; `gpCAMstream` and its files contain real observations, including valid
completed readings at the same coordinates as dropped trials. After successful
model initialization, the pending snapshot is atomically replaced to prevent
old registrations returning on the next restart. A failed initialization or
snapshot write preserves the old snapshot. A fresh `restart=False` initialization
also replaces the old pending snapshot with the new run's registrations.

Dropping registrations does not stop external experiments. Late results for
unregistered IDs are ignored. An explicit `notify_in_flight` command can register
an outstanding trial again; integrations choosing to drop work should omit that
replay for abandoned trials.

Restoring registrations does not recreate hardware jobs or measurement threads.
Core needs outstanding results delivered by the experiment integration; ROADMAP
continues accepting Protocol Studio's `notify_in_flight` replay idempotently.
Model initialization restores pending-point placeholders before acquisition,
using batch restoration for both core and ROADMAP. All phantom means are
evaluated against the same pre-append model and appended together. No placeholders
are added until real GP observations exist and the initial-data quota is met.
This guard is enforced by `Gp.gpcam_phantom_tell()` itself, including direct
calls; insufficient data cause a no-op without prediction or model updates.
The former `sequential` preparation option has been removed. Batch restoration
can change ROADMAP predictions compared with its former sequential policy:
fvGP's default prior mean depends on the current dataset, including phantoms.
Consequently, the two policies are not generally numerically equivalent.

New gpCAM streams include `trial_id`, and full-dataset replacement records must
include distinct nonempty trial IDs. Saved streams without IDs are not supported.

Core and ROADMAP grid measurements use the same aggregation rule. Independent
readings are compatible when their values differ by at most two combined
standard deviations: `abs(new - mean) <= 2 * sqrt(new_variance + mean_variance)`.
Compatible readings are combined by inverse variance, with the combined variance
equal to `1 / (1 / mean_variance + 1 / new_variance)`. The stored mean's precision
already accounts for previous readings, so the observation count is not applied
as an additional weight. Input variances describe uncertainty of the returned
estimate, not standard deviation or uncorrected scatter of underlying samples.
Zero variance denotes an exact estimate and is handled without division by zero.

An incompatible reading replaces a single previous observation and resets its
count to one. If at least two observations support the stored mean, the new
reading is rejected and the stored statistics and count remain unchanged. Both
cases are logged. `miniter` therefore counts retained observations; persistent
disagreement may prevent a cell from reaching that target. This rule assumes a
stable response at each grid cell and can reject genuine drift.

The grid JSON output includes `aggregation: "inverse_variance_mean_v1"` so restart
can distinguish these statistics from older files that overwrote measurements.
When that marker is absent, each populated cell is loaded as one retained
observation with its saved value and variance, and a warning is logged. Previously
overwritten readings cannot be reconstructed. The files are updated to the new
format on the next save.

## Tests

Run the suite from the repository root in an environment with the core installed:

```bash
python -m unittest discover -s tests -v
```

Tests use the standard-library runner. AMQP transports and optional GUI dependencies
are isolated in unit tests, so RabbitMQ, `roadmap-broker-client`, Streamlit, and
`lh_manager` are not required by the active suite. The suite exercises the real
core scientific implementation with the installed gpCAM, plus server lifecycle,
broker dispatch, service locking, recovery, training cadence, persistence failures,
and GUI guards. Archived liquid-handler/acquisition tests are outside this suite.
Live broker and hardware integration must be checked in their deployment environments.
