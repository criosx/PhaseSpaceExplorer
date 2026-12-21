# ROADMAP integrations

ROADMAP-specific code lives in `pse.roadmap` and depends on the core optimizer.
There are two distinct execution models:

| Integration | Class | Experiment control |
|---|---|---|
| Broker / Protocol Studio | `pse.roadmap.broker_worker.PSEPointService` | Protocol Studio requests points, executes experiments, and submits scalar results |
| Archived liquid-handler / QCMD | `archive/roadmap.py` | Legacy hardware integration retained outside the installed packages |

The core `pse.gp_server.GpServer` does not automatically select either integration.

Core `Gp` owns point selection/reservation, acquisition readiness, observation
submission, progress, and pending-trial persistence. ROADMAP retains service
locking, constraints, parameter/context construction, logging, its training
cadence, and broker orchestration. Protocol Studio owns experiment scheduling
and execution. Hardware-initialization changes remain deferred.

## Broker service

Install the optional broker dependencies and start the ROADMAP server:

```bash
python -m pip install -e '.[roadmap]'
python -m pse.roadmap.gp_server 5025
```

RabbitMQ must be available when `BrokerGpServer` is constructed. Connection and
credential configuration belongs to the installed `roadmap_broker_client` package.
The command-line port is optional for this server and defaults to 5025.
The PSE server modules do not read `PSE_PORT` or `PSE_STORAGE_PATH`; supply the port
as an argument and `storage_path` in the service configuration.

The broker worker binds durable queue `pse.commands` to `command.pse.#` on
`exchange.protocol`. `PSEPointService` never runs the core optimization loop or
dispatches physical experiments. Protocol Studio owns campaign scheduling,
experiment execution, and result submission.

### ROADMAP GUI

Install the GUI dependencies described in the [main README](../../README.md#installation)
as well as the broker extra above. Run the broker server separately, then start
Streamlit from the repository root:

```bash
# Server process (requires RabbitMQ)
python -m pse.roadmap.gp_server 5025

# Separate GUI process
streamlit run pse/roadmap/GUI/main.py
```

Every ROADMAP page has the same **GP server port** sidebar setting, defaulting to
5025 on `127.0.0.1`. Set it to the HTTP port supplied to the server command (for
example, 5127). The selection is shared across page navigation for the current
GUI session; it is not a persistent configuration or environment setting. The
GUI connects to that existing `BrokerGpServer`; it does not allocate a free port,
spawn `StandaloneGpServer`, or manage the server process. Closing the GUI leaves
the external server running. Stop PSE stops the optimizer service on that server.

Each page refreshes server lifecycle status before rendering its controls.
Changing the selected port clears cached service/archive state and resets the
control widgets before fetching the new server's status. If the newly selected
server is unreachable, configuration remains locked until its state is confirmed.
The dedicated monitor can also be run directly and uses the same default and
port setting. Monitor files must be accessible on the GUI's filesystem.

### Commands

Payloads below describe the current handlers in `broker_worker.py`.

| Command | Payload | Behavior |
|---|---|---|
| `command.pse.configure` | `parameter_space`, `campaign_id`, optional optimizer settings | Construct and initialize the service |
| `command.pse.request_point` | Optional `campaign_id`, `channel`, and caller context | Suggest a point and echo caller context |
| `command.pse.submit_result` | `trial_id`, `value`, optional `variance` | Incorporate a completed scalar measurement |
| `command.pse.submit_result` | `full_dataset: true`, `data_points` | Rebuild from records containing `trial_id`, `parameters`, `value`, and optional `variance` |
| `command.pse.cancel_trial` | `trial_id` | Remove an in-flight trial without a measurement update |
| `command.pse.notify_in_flight` | `trial_id`, `parameters` | Restore one in-flight trial after restart |
| `command.pse.stop_campaign` | Optional `campaign_id`, `final_status` | Deregister the service and finalize saved results/plots |
| `command.pse.announce_request` | `{}` | Publish current service availability and acquisition capabilities |

For example, a configure payload is:

```json
{
  "campaign_id": "example",
  "storage_path": "pse_runs/example",
  "optimizer": "gpcam",
  "parameter_space": [
    {"name": "x", "type": "parameter", "value": 0.0,
     "lower_opt": 0.0, "upper_opt": 1.0, "step_opt": 0.1,
     "optimize": true}
  ],
  "gpcam_init_dataset_size": 3,
  "gpcam_iterations": 6,
  "acq_func": "variance_target",
  "restart": false,
  "keep_in_flight": true
}
```

Other configure settings include `project_name`, `signal_estimate`,
`train_global_every`, `constraints`, and `downsample_seed`. In GP mode, constraints
use records such as `{"terms": {"x": 1.0}, "op": "<=", "rhs": 0.8}`. The service
constructs a feasible candidate set and restricts GP evaluation points to it.
If no candidates satisfy the constraints on that grid, initialization raises
`ValueError` and the service is not registered. It does not fall back to the
unconstrained bounds. Check the bounds, step sizes, and constraints; a continuous
solution may exist between sampled grid points.

Configure messages for the active campaign ID are deduplicated and re-emit
readiness. A different campaign replaces the existing service. Deregistration
also clears the HTTP server's service reference before replacement is attempted;
if initialization fails, both interfaces report no service until a successful
configure. No transient `pse.ready(has_service=false)` is emitted during that
replacement, avoiding a reconfiguration notification loop.

The current handlers publish:

| Routing key | When | Main fields |
|---|---|---|
| `pse.ready` | Worker startup, service registration, announcement, or configure confirmation | `has_service`, `acquisition_functions`; configure confirmation includes `campaign_id` and, when known, `feasible_point_count` |
| `pse.point_suggested` | A point request succeeds | Echoed caller context, `trial_id`, `parameters`, `pse_context` |
| `pse.exploration.stopped` | Campaign finalization | `campaign_id`, `final_status` |

The module includes a `publish_telemetry()` helper, but does not automatically
emit every exploration event listed in older migration plans.

Pending trials use the parent's `PendingTrial` records and shared persistence.
Each submitted GP result keeps its trial ID in the saved stream. Replayed
`notify_in_flight` commands preserve an existing registration when its requested
position agrees; conflicting or completed IDs are rejected. Repeated result
delivery does not record a measurement twice. Full-dataset replacement preserves
the supplied IDs and requires a distinct nonempty `trial_id` for every record.

Replay delegates to `Gp.notify_in_flight(trial_id, params)` under the service lock.
Core owns parameter mapping, idempotent registration, real-data refresh, guarded
batch phantom restoration, GP completed-plus-pending accounting, and pending-file
saving, including matching replays. The service logs success after core saves.
Validation/model errors propagate before saving; a model error does not undo
registration/accounting, so an idempotent replay can retry the refresh. Save errors
propagate without rollback or a success log. Replay does not ask, train, start workers, or control physical experiments.

### Shared point selection

`PSEPointService.submit_result()` is a locking/logging adapter around
`Gp.submit_result()`. Core owns acceptance, recording, progress, model updates,
ordered observation/pending saves, and plotting. Both submission paths return
issues consistently; the service unpacks `(accepted, issue)` and returns `None`
publicly. Core logs unknown/finished trial IDs once through `pse.gp`; ROADMAP
adds no duplicate warning or success log for those submissions. Other broker-
facing result logs remain in this adapter. The adapter accepts omitted variance,
matching core's variance=None default and signal_estimate * 1e-6 fallback.

GP update failures return `model_update_failed` after saving the real observation
and pending state. Core worker processors then raise the original error; ROADMAP
logs it with its traceback. An invalid grid position returns accepted=False and
`invalid_grid_position`, retaining the pending trial for a corrected result with
the same ID. This issue represents an ordinary no-match result from
`gridsearch_nearest_indices()` (None); matching returns an index tuple. Its
`issue.error` is None: no synthetic exception is constructed. Core grid processing
now warns on ordinary nonmatches, as ROADMAP does, and can accept a corrected
measurement using the same pending ID.
Malformed/nonfinite positions, invalid tolerances, and invalid grid axes still
raise exceptions through both submission and selection, rather than becoming
ordinary grid-position issues. All axes are validated even after a nonmatch.
An unmatched pending position reserves no cell but still prevents completion.
A no-match submission does not update progress, aggregate, save, or plot. ROADMAP emits
only the grid-position warning, without an unknown-ID or success log. A rejected
grid reading remains an accepted registration with `grid_reading_rejected` and
retirement/saves. Unknown IDs do no work and get the shared core warning.

Conversion, numerical recording, aggregation, progress, save, and grid plotting
errors still propagate. A save failure following a caught GP model/output issue
chains the original exception; no tuple is returned. No raise-update-error flag
remains. Low-level numerical APIs keep their existing exception behavior.

Both paths leave lifecycle status unchanged, including during training and after
failures. Explicit `replace_data_and_retrain()` retains its separate status
transitions. Nondeferred model updates enforce the initial-data threshold but
ignore lifecycle flags and total budget; the scheduler still controls dispatch.
Queue deferral depends solely on the optional `has_pending_results` callback,
forwarded under the service lock. ROADMAP defaults to none and immediate updates.
For eligible data, True defers training and, if already ready, saves; initial-
transition observations still save individually. No implicit queue inspection
occurs. Core and ROADMAP training-cadence hooks remain distinct and unchanged.

GP submission counts completed observations plus remaining pending trials in
`gp_iteration` and records completed-observation progress before model updates
or queue checks. Core now shares a single progress call and ordered observation/
pending saves across GP and grid paths. Grid progress follows aggregation/retirement;
GP model/outputs precede the saves, and grid plotting follows them. Grid progress counts retained readings capped at `miniter` per cell;
pending work never contributes. Incremental grid progress tracking remains deferred.
Both paths delay retirement until recording/aggregation completes. Corrected
results can reuse pending IDs after conversion/recording failures if data have
not partially changed. Partial GP recording recovery remains deferred.

Worker processors preserve complete measured records and metadata; inherited
processors using the ROADMAP adapter leave issue handling to it. Broker payloads
are unchanged. Both submission APIs are quiet without a verbose argument.
Measurement stdout is owned by core's grid worker processor, before submission;
ordinary ROADMAP submissions and GP processing do not print measurements.
Logger/backend messages retain their existing behavior.

Trial cancellation delegates to `Gp.cancel_trial()` under the service lock.
The core retires only that identity, removes its phantom, and restores remaining
pending placeholders without training or updating prediction/plot outputs. GP
budget accounting excludes cancelled registrations. Core saves remaining pending
trials after successful refresh, or an empty snapshot after the last cancellation.
The service retains locking, unknown-ID logging, and success logging after saving.
It does not stop external experiments or worker threads; late results for the
cancelled identity are ignored. Model errors propagate before saving; model/save
errors do not roll back retirement. Unknown IDs do not trigger a save.

`PSEPointService.request_point()` calls `Gp.request_point()` while holding its
service lock. Core selects through `ask_points(n=1, ...)`, inserts guarded GP
phantoms, registers trials, advances the grid cursor, and saves pending work.
ROADMAP retains configured continuous bounds, parameter/context construction,
and logging. Its request_point(bounds=None) signature accepts the base method's
positional/keyword argument, but ignores caller bounds in favor of configured
ROADMAP bounds or discrete candidates; grid requests still pass no bounds to core.
Parameters are constructed after core returns, following registration,
grid cursor advancement, and pending-file saving. Parameter-construction failures
therefore retain the persisted pending trial and cursor progress, without a
successful response. No preparation callback remains.
Context/uncertainty construction still follows pending-file saving, including
its existing readiness guard and best-effort covariance-error handling.
The covariance query delegates to core `gpcam_posterior_variance(next_point)`:
core normalizes a single position or batch, requests marginal variances, and
returns backend `v(x)` unchanged. ROADMAP retains its scalar/context conversion
and falls back to None on errors. The helper omits add_noise by default, matching
the previous request; core prediction reuses it with explicit add_noise=False.
It performs no model preparation/training and does not move uncertainty ahead
of phantom insertion or pending-file saving.
Successful service calls return `(trial_id, parameters, pse_context)`; core
returns `(trial_id, position)`. The broker payload is unchanged.

Core requests do not start workers, enforce lifecycle/budget gates, or change
`gp_iteration`/status. Callers own synchronization. Registration errors can
leave an inserted phantom but do not advance the cursor or save; save errors
retain registration/cursor progress. Existing active core schedulers retain their
worker-dispatch order and do not automatically adopt the reservation API.

GP initial sampling is chosen by completed observation count. Every initial
point is random, using `gp_discrete_points` when present (including evaluated
feasible candidates), otherwise evaluation points. Draws avoid completed and
pending positions for twenty attempts, followed by one unrestricted fallback
draw on exhaustion; exclusion remains best-effort. Pending counts and
`gp_iteration` do not end the initial phase. Acquisition keeps configured
parameter bounds for continuous suggestions and inserts its usual placeholder.
Requests lazily prepare an eligible model before its first acquisition ask;
already-ready requests do not train. Result submission retains its existing
global/local cadence through the inherited core acquisition-model update method, restoring
pending placeholders in a batch. Training/output errors are still logged and
the real observation and remaining pending trials are saved. Successful updates
set shared acquisition readiness; failures can be retried by a later ask.
Dataset replacement and full model reconstruction invalidate readiness.

The service overrides only `gpcam_observation_training_policy()`: global training
when completed count is divisible by `train_global_every or 1`, otherwise local.
This includes the threshold-crossing result; readiness does not force global
training. Core queue-deferral flags are neither consulted nor cleared. The
submission wrapper retains locking and logging. Shared submission owns status
changes and saves under that external-service policy.
The shared update operation is `Gp.gpcam_update_acquisition_model()`; it reuses
an already-ready model unless `force=True` requests another update.

Restoration computes all pending means from the same pre-append model and tells
them together. Initialization/restart, replay, cancellation, result updates, and
retraining use this batch policy. There is no sequential restoration option.
This can change predictions compared with the former sequential policy because
fvGP's default prior mean depends on the dataset, including appended phantoms.

All passive phantom insertion requires at least one real observation and a
completed count at or above `gpcam_init_dataset_size`. Below that threshold,
requests, result processing, initialization/restart, replay, cancellation, and
dataset replacement retain pending registrations without posterior-mean
placeholders. A threshold-crossing result enables restoration of remaining
pending trials. Replacing data with fewer initial observations removes existing
phantoms and defers their restoration until the threshold is reached again.
The guard is shared in `Gp.gpcam_phantom_tell()`; ROADMAP calls it directly
without a separate `_phantom_tell()` wrapper.

Grid requests select missing/below-`miniter` cells by lowest completed `n_iter`,
excluding pending cells. The shared `_grid_cursor` breaks ties by cyclic distance
in C-order cell numbering; it advances once after successful registration, even
when selection skipped cells. Selection failures do not advance it. The cursor
is retained on pause/resume and reset to zero on file restart; it is not persisted.
Cells already satisfying the result/count rule are skipped after restart.
No request falls back to a pending cell or revisits a completed cell just to
produce a suggestion. GP requests do not change either cursor or `gp_iteration`.

If selection returns no point, `request_point()` returns `None` rather than
raising an exception. This covers both completed grid exploration and temporary
blocking by pending trials, and also an empty GP selection. It leaves registration,
placeholders, cursor, and pending files unchanged. `None` intentionally does not
communicate which condition occurred; an in-code TODO defers a structured outcome
and a more robust broker protocol to future work.

The broker logs `None` as a normal outcome without a failure traceback and
publishes no `pse.point_suggested`. It does not automatically retry, inspect pending
tasks to infer completion, shut down, or deregister the service. Pending results
can still be submitted; freeing a point does not trigger another suggestion until
the caller sends an explicit request. No new broker completion/unavailability event is introduced;
broker clients must not assume every request produces a point, or interpret
absence of a response as an explicit completion acknowledgement. An explicit
completion acknowledgement would require a separate protocol extension.
`feasible_point_count` remains candidate-space cardinality, not the number of
measurements needed for `miniter` or after rejected readings.

### HTTP and pause/resume

`BrokerGpServer` provides the core route names plus `GET /get_info`. HTTP
`/start_pse` takes `PSEPointService` constructor arguments, including `exp_par`;
the broker configure command instead takes `parameter_space` as shown above.
`/get_info` returns availability, status, storage path, and acquisition functions.

`GET /pause_pse` prevents subsequent broker point requests from producing new
suggestions. A request already being processed may still finish. Outstanding
results remain accepted, saved, and incorporated into the model. Pausing PSE
does not pause physical experiments controlled by Protocol Studio.

`POST /resume_pse` with `{}` clears the pause flag on the same service; it does
not reconstruct the GP, restart a measurement loop, or reinitialize hardware.
Nonempty resume payloads are rejected; stop and start again to change configuration.
Both status endpoints report `paused` until resumed. A second HTTP start is
rejected while the service is running or paused.

The core server now also separates Resume from local loop execution through
`POST /run_pse`. Passive broker services reject that route with HTTP 409: their
suggestions and results remain driven by broker commands. Unpause continues to
enable external point requests without starting `Gp.run()`. The core GUI's
automatic Resume-then-Run behavior is specific to its active core server.

The ROADMAP setup page uses `pse.roadmap.streamlit_components.run_control()`.
For paused services it sends only Resume, then waits for the monitor to confirm
status; it never follows Resume with `/run_pse`. A failed Resume keeps paused
controls available for retry or Stop. Paused Stop uses the existing HTTP helper.
A ready passive service offers Stop/Pause, without a local execution retry.
Other lifecycle states and startup settings still delegate to shared controls.
The core GUI retains its own Resume-then-Run flow unchanged.

ROADMAP's idle GP acquisition-function editor includes `variance_target`, both
when loading saved settings and when selecting a new acquisition function. The
selected name is passed to ROADMAP's acquisition resolver at startup. The shared
settings widget accepts additional acquisition names; only the ROADMAP adapter
supplies this extra choice, so the core GUI's default choices remain unchanged.

The ROADMAP File System page allows changes only while the service status is
idle. Running, paused, and other non-idle states show a reminder to stop PSE
before changing project or storage configuration, without rendering editing
fragments or saving configuration.

The ROADMAP monitor browses archives beside the live or last-known storage path
when available. Otherwise, it falls back to `pse_runs/` at the repository root,
matching the default broker storage location when the server runs from that
root. This fallback is resolved from the relocated monitor page, independently
of the GUI process's working directory. Custom server storage locations still
require a live or cached storage path.

Measurements and in-flight trials use the core saved-data paths documented in
the [main README](../../README.md#saved-data). With `restart: true, keep_in_flight: true`, startup loads
`current_iterations.pkl` before rewriting it and restores the pending registry
and GP placeholders before publishing `pse.ready`. Pending trials can be recovered
even when no completed measurements have been saved yet. Protocol Studio can
still replay `notify_in_flight`: matching IDs and positions remain idempotent,
without duplicate placeholders. Results for recovered IDs can be accepted before
replay arrives. Missing snapshots are valid; malformed snapshots fail startup
without being overwritten. `restart: true, keep_in_flight: false` loads completed observations and drops pending
registrations and model placeholders. The pending snapshot is replaced only after
successful initialization, before readiness. `restart: false` starts without loading
previous observations or pending registrations. These flags must be booleans;
the former configure field `resume` is rejected. Resume is reserved for unpausing.

The service uses placeholder GP observations for outstanding suggestions once
nonempty real data meet the initial-data quota, and replaces them as measurements
arrive. Restoring
PSE state does not restart or cancel physical experiments controlled by Protocol
Studio. Results for dropped, unregistered IDs are ignored. If Protocol Studio
explicitly replays `notify_in_flight` for a dropped trial, that command registers
it again; omit replay for trials intentionally abandoned.

ROADMAP's `initialize()` prepares and validates its candidate space, then uses
the core model-building helper and restores pending placeholders in a batch
once the real-data threshold above is met,
without adjusting the core loop's iteration counter. Core `Gp.initialize()`
restores pending placeholders in a batch and counts dispatched trials.
Repeated initialization is idempotent. HTTP unpause retains that
model; reconfiguration/restart constructs and initializes a new service.

Both HTTP and broker startup use inherited `PSEPointService.create_initialized()`.
Protocol Studio retains experiment ownership. The service uses the inherited
lifecycle: the core's default hardware hooks return success without physical
setup, treating externally managed hardware as ready. No service-specific
hardware override is needed. Broker construction, disk recovery, and
initialization run together
in `asyncio.to_thread`, with construction and model errors handled before service
registration or readiness publication. `campaign_id` can be supplied to the
constructor/factory so it is present during initialization.

## Validation and deferred work

Run the active unit suite with `python -m unittest discover -s tests` from the
repository root. Tests cover the core/service boundaries, acquisition transition
and training cadence, constrained selection, cancellation/replay, restart and
persistence failures, broker/HTTP synchronization, and GUI lifecycle guards.
They isolate AMQP and optional GUI dependencies; live RabbitMQ, Protocol Studio,
and hardware still require deployment checks.

The shared-core integration is complete for the current scope. Hardware
initialization/lifecycle changes, large-grid scaling, incremental grid progress,
partial GP-recording recovery, and distinct completed/temporarily-unavailable
point-request outcomes remain deferred. The older `standalone_server.py` entry
point is retained for compatibility; neither GUI uses it. Core's GUI launches
`pse.gp_server.GpServer`, and ROADMAP's GUI connects to the external broker server.

## Archived liquid-handler integration

The legacy module and its dedicated acquisition tests were moved to
[`archive/`](../../archive/README.md) on 2026-12-18. The former import
`pse.roadmap.roadmap` is no longer available. This code requires `lh_manager`
and configured hardware services and is retained for reference without ongoing
adaptation to core lifecycle changes. QCMD reduction, channel selection, and
periodic control measurements belong to that archived integration.

[README_MSG.md](../../README_MSG.md) preserves historical migration proposals;
it is not a description of the current broker protocol.
