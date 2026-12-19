# PhaseSpaceExplorer agent handover

Updated: 2026-12-19. All repository paths below are relative to the project root.
Current baseline: commit `c0ad696` (`splitting pse gpcam optimization loop into
separate functions that can be reused`, 2026-12-18). The shared numerical helpers,
registry/restart/lifecycle work, unified core scheduling, and all three selection
alignment steps below are committed. At session start, tracked files were clean;
`archive/README.md`, `archive/roadmap.py`, and `archive/test_roadmap_acquisition.py`
were untracked. Preserve these archived files. Recheck status before making changes.

## Current state and continuation (2026-12-19)

- Core `Gp` now owns the shared numerical operations, pending-trial registry,
  persistence, and point-selection policy. Passive ROADMAP delegates to these
  core APIs while retaining external experiment ownership and its own locking,
  training, failure handling, and broker orchestration. Core remains independent
  of ROADMAP and RabbitMQ.
- Selection alignment steps 1–3 are complete. Both callers use
  `Gp.ask_points(n=1, bounds=None, start_index=None)` (with their requested batch
  size/bounds). GP initial sampling uses completed observation count, random
  feasible/discrete candidates, and best-effort exclusions. Grid selection ranks
  eligible nonpending cells by lowest completed count, then cursor distance;
  it never falls back to duplicate or completed-cell suggestions.
- Suggestions themselves do not register trials, advance cursors/counters,
  insert placeholders, train, or persist. Core scheduling and passive requests
  retain those responsibilities. The core scheduler processes queued results
  first; passive requests do not invoke that scheduler or its acquisition
  readiness transition.
- Passive `request_point()` returns `None` for an empty selection. The broker
  logs this normally and emits no suggestion, retry, or shutdown. Completion
  and temporary pending-work blocking remain indistinguishable at this API;
  structured outcomes and a broker protocol change are explicitly deferred.
  The proposed repeated-grid-suggestion flag was canceled and is not present.
- Remaining discussion: agree on progress semantics before sharing progress
  reporting. Retaining ROADMAP's original pre-filter candidate set remains
  deferred, as do historical issues 3 (hardware lifecycle) and 6 (large grids).
  The subsequent grid-loop, initial-sampler, output-diagnostics, and hardware
  preparation cleanups are recorded below; no further integration step has been selected.
- This session reviewed the committed integration, refreshed the handover,
  folded the grid scheduler into its optimization-loop entry point, simplified
  the initial sampler's retry policy, inlined output diagnostics, and folded
  hardware readiness into prepare_start(), removed unused asynchronous training,
  and inlined the passive service's real-observation guard.
  Core restart and all passive ROADMAP phantom paths now also defer phantoms
  until the real-observation initial-data quota is met, requiring nonempty data.
  Detailed dated entries below are historical
  records, not instructions to restore superseded policies or lifecycle APIs.

## Purpose and user decisions

The ROADMAP integration introduced behavior changes affecting other PSE
applications. ROADMAP code was separated into `pse/roadmap/` to restore
core behavior, using original commit `44ffe3f` as a reference. Subsequent work
fixed compatibility problems while keeping these execution models separate.

Preserve these decisions:

- In future work, keep function and method docstrings in the format established
  in `pse/gp.py`: a multiline description, typed `:param name:` entries for all
  arguments except `self`/`cls`, and a blank line before `:return:` (including
  `no return value` where appropriate). Document defaults and behavior accurately
  when adding or updating functions. Keep `AGENT_HANDOVER.md` current alongside
  the work. This is an ongoing user preference, confirmed on 2026-12-18.
- The legacy `pse/roadmap/roadmap.py` and its acquisition tests are now retained
  in top-level `archive/`. Ignore this legacy implementation in future core
  refactors unless the user explicitly requests work on it. Active passive
  ROADMAP broker code remains supported under `pse/roadmap/`.
- Resume means unpausing the retained optimizer with unchanged configuration,
  model, hyperparameters, queue, and pending work. `prepare_resume()` takes no
  configuration and never rebuilds. Stop before changing settings. File-based
  recovery is named `restart` in the constructor, HTTP startup, and broker
  configure payload; the former `resume` configuration option is not accepted.
  `restart=True, keep_in_flight=True` preserves saved pending registrations;
  `keep_in_flight=False` retains completed observations but drops pending trials
  and their model placeholders. Both options default to True.
- `Gp.__init__()` initializes a new object's control state, readiness flags,
  registries, and result queue directly. Do not re-call it to resume a retained
  object. File restart recovers saved work into independent runtime state;
  actual pause/resume retains the existing instance without invoking construction.
- Each unpaused `Gp.run()` invocation dispatches the selected optimizer loop
  once. It never retries based on the loop's completion flag. Direct Python
  callers must wait for the previous run to exit before unpausing or invoking
  another run; HTTP lifecycle checks already enforce this ordering.
- Core Resume only unpauses and reports ready; it never launches a worker.
  `POST /run_pse` separately launches `Gp.run()` on the retained object.
  The core GUI always drives the loop and intentionally sends Resume then Run
  behind its existing unpause control. Preserve that one-action GUI behavior.
  If the second request fails, retain ready state and offer Run-only retry or
  Stop; configuration stays locked. Passive ROADMAP does not use the local loop.
- GUI lifecycle controls operate without local startup parameters/settings.
  Validate/serialize constructor parameters only for an explicit new Start.
  Active views render controls without loading startup editors or persisting
  startup settings; the grid monitor uses saved metadata or cell indices.
- Keep the core optimizer usable independently of ROADMAP and RabbitMQ.
- ROADMAP may depend on the core; core optimizer/server code should not import
  ROADMAP integrations.
- Make focused changes with regression tests for substantive behavior changes.
  The user prefers addressing issues individually and asked for comments that
  explain integration changes to their collaborator.
- ROADMAP has its own GUI. Its client selector, branding, and separate monitor
  page were removed from the core GUI.
- **Retain the shared `roadmap_datamanager` file-management workflow.** The user
  explicitly chose to keep project folders, configuration, DataLad, and GIN.
  Imports of this shared library in GUI support are intentional.
- **Issues 3 and 6 below are explicitly deferred. Do not implement them without
  a new user request.** The user may later migrate search-space bounds into the
  core, which could change the design for issue 6.

## Architecture and entry points

| Location | Responsibility |
|---|---|
| `pse/gp.py` | Core `Gp`: optimization/measurement loop, simulated Ackley measurements, persistence, predictions, plots |
| `pse/gp_server.py` | Core Flask `GpServer`: runs `Gp.run()` in a worker thread |
| `pse/roadmap/broker_worker.py` | Passive `PSEPointService` and `PSEBrokerWorker`; Protocol Studio owns experiment execution |
| `pse/roadmap/gp_server.py` | `BrokerGpServer`: broker startup and HTTP access to the passive service |
| `archive/roadmap.py` | Archived legacy hardware integration; outside the installed packages and current refactoring scope |
| `pse/configuration.py`, `pse/streamlit_components.py` | Core GUI configuration and controls, using shared DataManager support |
| `GUI/main.py`, `GUI/pages/` | Core GUI; File System and Phase Space Explorer pages, with an embedded job monitor |

The passive broker service does not run `Gp.run()`. Its pause flag prevents new
point requests from being serviced; outstanding results are still accepted and
incorporated. A request already being processed may finish. Resume clears the
flag on the existing service without reconstructing the GP or touching hardware.
The archived legacy `ROADMAP_Gp` is retained for reference and is not maintained
against current core lifecycle changes.

Core server: `python -m pse.gp_server 5025`.
Broker server: `python -m pse.roadmap.gp_server 5025` (requires broker dependencies
and RabbitMQ). GUI: `python -m streamlit run GUI/main.py`.

Core installation is `python -m pip install -e .`; broker dependencies are optional
through `python -m pip install -e '.[roadmap]'`. The GUI separately needs its
dependencies and `roadmap_datamanager`; legacy hardware needs `lh_manager`.

## Completed work

- Fixed ROADMAP server imports to reference `pse.roadmap.broker_worker` and
  registered inherited routes plus `/get_info` exactly once. Removed a startup
  assignment that could overwrite a service configured by a broker callback.
- Added `__init__.py` files to `pse/` and `pse/roadmap/`. Previously, an installed
  legacy `pse/roadmap.py` could shadow the new local subpackage.
- Declared Flask and scientific core dependencies in `setup.py`; moved
  `aio-pika` and `roadmap-broker-client` into the optional `roadmap` extra.
- Restored delegation from core `pse_go()` to `start_gp_thread()`, including
  initialization error handling and subclass customization. Resume returns the
  helper's result rather than always reporting success.
- Fixed ordinary core pause/start eligibility: idle pause does not set a stale
  flag, fresh starts clear stale pause state, and paused runs require resume or
  stop before replacement. These fixes do not solve the deferred failure paths.
- Separated ROADMAP JSON validation from its start-only service-replacement
  guard. Pause/resume now succeeds, synchronizes both pause dictionaries, and is
  reported consistently by status endpoints even when outstanding results retrain
  the GP. Second HTTP starts remain rejected while active or paused.
- Updated both legacy ROADMAP acquisition functions to gpCAM's `"m(x)"`
  posterior-mean key instead of the obsolete `"f(x)"` key.
- Fixed core grid collection by extracting scalar values/variances explicitly
  for modern NumPy. Progress uses the completed result's coordinates, avoiding
  an undefined or unrelated traversal index for delayed results.
- Rejected ROADMAP GP configurations with no feasible candidates on the sampled
  grid. Initialization raises `ValueError`; HTTP/broker startup does not register
  the invalid service or fall back to unrestricted suggestions. This concerns
  candidates on the configured grid, not a proof of continuous infeasibility.
- Normalized explicit discrete-point inputs: prediction uses a numeric `V x D`
  ndarray; gpCAM selection uses a list of 1-D arrays. gpCAM interprets an ndarray
  passed to `ask()` as continuous bounds, so this distinction is essential.
  Lists, tuples, arrays, row arrays, packed JSON filenames, `Path` objects, and
  `"default file"` work. Loading new points updates both representations; malformed,
  empty, and nonfinite candidates are rejected. When all variance points are
  evaluated, prediction reorders results directly rather than interpolating,
  supporting single-point and collinear candidate sets in that case.
- Core GUI now launches `pse.gp_server.GpServer`. Removed the client selector,
  client configuration field/payload, and QCMD/ROADMAP branding. Deleted
  `GUI/pages/3_PSE_Monitor.py`; retained the monitor inside page 2. Old saved
  `client` entries are ignored safely by configuration loading.
- Repaired the old broker tests, converted them to standard-library `unittest`,
  and added lifecycle, constraints, acquisition, grid, and discrete-input tests.
  Corrected CLI port parsing/usage and rewrote documentation around current APIs.

## Open issues from the latest overall review

These numbers refer to the historical six-item review, not the current refactor
plan below: **1 fixed, 2 fixed, 3 deferred, 4 fixed, 5 fixed, 6 deferred.**

### Issue 3: hardware lifecycle and failure handling — explicitly deferred

The user considers this a more fundamental restructuring. Known reproductions:

1. An exception in an optimization loop escapes `Gp.run()` without hardware
   shutdown and can leave status as `"running"`. Some failure returns also bypass
   cleanup; there is no comprehensive ownership/cleanup structure.
2. **Fixed on 2026-12-18:** resume rejects configuration entirely and retains
   pause on rejection, so stop can shut down retained hardware. Resume no longer
   rebuilds the model. The other deferred hardware lifecycle problems remain.
3. Cancellation can shut down hardware while measurement threads are still active.
   The shared `_in_flight` registry now stores `PendingTrial` positions/labels,
   but still does not retain worker thread handles for joining. The registry
   migration fixes identity tracking, not hardware ownership or shutdown.

Relevant methods: `Gp.run()`, `Gp.work_on_iteration()`, optimization loops,
`GpServer.start_gp_thread()`, `resume_pse()`, and `stop_pse()`. A future design
should distinguish loop state, active measurements, and hardware ownership;
ordinary pause/resume tests alone do not cover these failure cases.

### Issue 6: large Cartesian grid allocations — explicitly deferred

The user may integrate search-space bounds into core PSE later. Do not introduce
caps or change search coverage now. Three separate allocation sites matter:

- `Gp.__init__()` materializes the full mesh before ROADMAP applies constraints
  or its candidate limit. Five axes of length 101 mean 10,510,100,501 points.
- Initial prediction buffers use `np.zeros(self.steplist)`, even with a small
  explicit candidate set.
- `Gp.plot_results()` recreates the full plotting mesh, so limiting startup
  alone would leave a later allocation problem.

A discussed future approach was an overridable evaluation-grid builder, bounded
ROADMAP construction, prediction buffers sized to actual evaluation points, and
an independently bounded plotting grid. This was a proposal, not approved work.

### Other unresolved compatibility/cleanup notes

- The original hook was spelled `start_Gp_thread()`; the current hook is
  `start_gp_thread()`, with no compatibility bridge. Existing external subclasses
  overriding/calling the old name can break. This was flagged but not addressed.
- `pse/roadmap/standalone_server.py` remains obsolete cleanup: its `_start_service()`
  override is not called by the current parent server. The core GUI no longer
  uses this class. Do not mistake it for the active core startup path.

## Validation and environment

Latest validation on 2026-12-19 after the cleanups, core initial-phase restart
fix, and ROADMAP phantom-threshold alignment below, on top of `c0ad696`:
**all 317 active tests passed**
using the phasespace environment and the command below. This confirms the
committed shared selection, core scheduling, passive service, registry/restart,
and lifecycle regression suite. Optional transports are mocked where required;
no live RabbitMQ, Protocol Studio, browser, or physical hardware was tested.

Earlier validation on 2026-12-18: **all 264 active tests passed** after removing the
GUI's two-poll idle grace period. Added coverage verifies that the first idle
poll releases pending Start/Resume controls regardless of a legacy counter value,
and repeated idle polls leave control keys unchanged. Earlier, eight regressions
covered configuration-free actions, new-start-only validation/serialization,
page reachability, metadata-based grid display, and unavailable status polling.
The earlier Streamlit AppTest smoke check passed with real widgets and mocked
HTTP responses for unpause-and-run, Pause, failed-state Stop, and rejected empty Start.
ROADMAP and archive source/documentation hashes match their task-start versions.
Earlier, two legacy acquisition tests were archived outside the active suite.
`git diff --check` passed. GUI control logic was tested in isolation from optional
file-manager imports; no live browser, RabbitMQ, or physical hardware was used.

On 2026-12-16, **all 208 tests passed** after the inherited factory/resume preparation.
Before the registry migration 148 of 149 tests passed; the stale grid fixture assigned
`measurement_inprogress` instead of `measurement_in_progress`. It is now fixed
and migrated to the registry along with the other core fixtures.
Run the suite from the repository root
using a Python environment with the core dependencies installed:

```bash
python -m unittest discover -s tests -v
```

The default shell `python` lacks gpCAM. The working validation command is:

```bash
MPLCONFIGDIR=/private/tmp/pse-matplotlib-tests /Users/frank/miniforge3/envs/phasespace/bin/python -m unittest discover -s tests -v
```

Test helpers load real ROADMAP logic
while mocking optional AMQP/liquid-handler imports; inspect
`tests/roadmap_test_support.py` before changing that setup. Some tests also mock
measurement dispatch or `Gp.run()` and do not establish end-to-end hardware safety.

Validation environment snapshot (2026-12-15; not a dependency specification):
Python 3.13.18; NumPy 2.4.6; SciPy 1.16.3;
pandas 2.3.3; gpCAM 8.3.7; fvGP 4.7.9; Flask 3.1.3; Matplotlib 3.11.1;
Streamlit 1.55.0. Earlier work also ran under NumPy 2.5.5; recheck versions rather
than assuming the environment is unchanged. AMQP and legacy hardware packages
were not installed as distributions in that validation environment.

Earlier Streamlit AppTest checks verified GP/grid run controls render without a
client selector/payload, including stale in-memory client settings. Temporary-file
checks verified legacy configuration load/save. No live RabbitMQ or physical
hardware integration was tested. Expected test warnings include empty-initial-GP
warnings from gpCAM and logs from intentional invalid-constraint cases.

## Integration history: share core and ROADMAP numerical operations

The extraction history below records earlier lifecycle APIs and selection
policies. The current-state section and user decisions above, together with the
latest dated implementation entries, supersede older mentions of constructor
`resume`, configuration-bearing `prepare_resume(**configuration)`, automatic
server execution on resume, server startup hooks taking `from_pause`, separate
initial-selection policies, or grid skip/wrap/duplicate fallback.

The user requested incremental refactoring of `Gp.gpcam_optimization_loop()`
and the passive service's `submit_result()`, preserving each caller's scheduling,
training, exception handling, persistence order, and local edits.

Completed in this line of work (now committed through the current baseline;
the descriptions below record behavior at the time of each extraction):

- Extracted `gpcam_collect_measurement()` and `gridsearch_collect_measurement()`
  from their loop closures into methods on `Gp`.
- Migrated core `measurement_in_progress` and ROADMAP's position-only map into
  parent-owned `Gp._in_flight: dict[str, PendingTrial]`. `PendingTrial` retains
  requested `position` and optional `itlabel`. `register_trial()` copies the
  position, creates a UUID or restores a supplied ID, permits matching duplicate
  restores, and rejects conflicting/finished/observed IDs. `complete_trial()`
  retires only that identity. Core and ROADMAP now ignore unknown/duplicate
  results and complete same-position trials independently. Core processors
  require registered trial IDs; there is no coordinate-based completion fallback.
- Core dispatch registers before starting a worker, includes `trial_id` in its
  entry, copies the requested position for the worker, and rolls back registration
  when thread construction/start fails. Measurement overrides must preserve the
  ID when returning an entry. The current legacy ROADMAP implementations do so.
- New gpCAM streams include `trial_id`. ROADMAP submission preserves it; dataset
  replacement requires distinct nonempty IDs and preserves supplied identities.
  Per explicit user instruction, no compatibility migration for streams without
  IDs was implemented. Such streams are not supported.
- Pending-file serialization is shared in `Gp`; the ROADMAP override was removed.
  `current_iterations.pkl` contains requested parameter columns, `trial_id`, and
  `storage label`, including a stable schema when empty. Live registry, finished
  IDs, and queue survive same-object core reinitialization on resume. Grid
  cancellation now avoids GP-only rebuilding.
- Fresh `Gp` objects requested with `resume=True` restore pending registrations
  from `current_iterations.pkl` after loading completed observations. The original
  resume request is retained even when no GP stream exists, supporting runs with
  only outstanding trials. Same-object resume keeps live state rather than
  rereading potentially stale snapshots. `resume=False` does not load the file.
  The loader merges idempotently, retains labels, skips completed GP IDs, and
  rolls back live registry changes if loading fails. Missing/empty files are
  valid; invalid snapshots fail startup before any pending-file overwrite.
- `Gp.initialize()` creates the optimizer, counts dispatched work, and adds
  batch placeholders. ROADMAP overrides initialization to validate candidates,
  create the optimizer, and add sequential placeholders without counting pending
  trials. Both `_gpcam_restore_pending_model()` and
  `gpcam_initialize_with_pending()` have been folded into these implementations.
  The lifecycle now calls shared initialization before entering the loop.
  This initialization remains
  necessary: loading registry records alone cannot restore a newly created GP's
  placeholders. ROADMAP initializes this state before publishing readiness or
  writing its startup snapshot. Protocol Studio replay stays idempotent.
  Neither registry loading nor model restoration restarts hardware jobs/threads.
  Ten restart regressions cover broker startup before file overwrite/readiness,
  replay, pending-only runs, grid results, core initialization, fresh starts,
  stale/completed IDs, invalid snapshots, and preservation of live resume state.
- ROADMAP grid traversal now uses a private `_grid_cursor`, incremented only
  after a grid trial registers successfully. `request_point()` no longer reads
  or increments `gp_iteration`; that counter has no behavioral role in passive
  gpCAM mode. Inherited model reloads can still assign it, but its incidental
  value is not a point-service policy to preserve. Core and legacy ROADMAP's
  active-loop accounting remain unchanged. Grid skip/wrap/all-pending fallback,
  cursor reset on restart, and revisiting completed cells are intentionally
  unchanged. Six regressions cover traversal, skips, cancellations/results,
  registration failure, counter independence, and restart behavior. Existing
  ROADMAP request tests now assert meaningful registry/output behavior instead
  of obsolete GP-counter increments.
- Added shared explicit `Gp.initialize()`, with `_initialized=False` on every
  constructor/configuration reinitialization. It is idempotent, marks readiness
  only after success, restores real and pending model state for gpCAM, and does
  no model work for grid. ROADMAP prepares/validates candidates and uses the
  shared `gpcam_init_ae()` helper with its own pending-restoration policy;
  repeated service initialization does not rebuild.
- Core `Gp.run()` uses ordered startup/resume preparation before the loop.
  Existing direct-run model errors still propagate at the same hardware
  lifecycle boundary; broader deferred cleanup problems have not been changed.
  ROADMAP HTTP unpause retains its model.
- `gpcam_optimization_loop()` no longer creates/replaces the optimizer and
  requires explicit initialization. Direct loop callers/tests now initialize
  first; the obsolete standalone wrapper also does so before calling the loop.
  Low-level `gpcam_init_ae()` remains a data/model helper; use `initialize()`
  to establish readiness for execution.
  Thirteen new regressions cover phase separation, idempotence, startup/resume
  order, HTTP lifecycle, pending state, failure/retry, candidate validation,
  grid mode, and optimizer identity. The passive unpause regression also checks
  that its optimizer is preserved.
- Added inherited `Gp.create_initialized(**kwargs)`: complete `cls` construction,
  call `prepare_start()`, and return only after success. `prepare_start()` calls
  the overridable `prepare_start_hardware()` hook before virtual `initialize()`.
  The default core hardware hooks return success without physical setup;
  passive PSEPointService inherits this lifecycle and treats externally managed
  hardware as ready (`_hardware_prepared=True`). No passive hardware override
  is needed; Protocol Studio retains experiment ownership. Active subclasses
  override the core hardware hooks to perform physical setup and shutdown.
  `_hardware_prepared` prevents duplicate hardware startup when a factory-created
  object subsequently runs, survives base reconfiguration on resume, and is
  cleared after successful run/server shutdown. Factory errors attempt cleanup
  of successfully prepared hardware without masking the original model error;
  this is not a general fix for the historical hardware-lifecycle issue 3.
- Added `prepare_resume(**configuration)` on the retained object. With config it
  uses the same base-constructor configuration path formerly in GpServer, then
  invokes subclass `initialize()` without restarting hardware. Without config it
  rebuilds from current memory. Registry, queue, hardware state, and subclass
  fields survive. The 2026-12-18 follow-up removed `_resume_prepared` and the
  `run(from_pause=True)` API: resume now explicitly prepares and unpauses the
  object before ordinary `run()`. Readiness guards prevent duplicate model and
  hardware preparation. The core HTTP server calls `prepare_resume()` explicitly;
  fresh HTTP startup stays asynchronous using `run()`/`prepare_start()` in its
  worker rather than starting hardware inside the Flask request.
- ROADMAP HTTP and broker startup use the inherited factory. Broker construction
  and initialization now both run in asyncio.to_thread and both error paths are
  caught before publishing readiness. The constructor accepts campaign_id before
  initialization. Base reconfiguration resolves point-service acquisition names
  again during initialize(). Readiness/data-availability guards remain because
  raw construction is still supported and an initialized GP may have no data.
  Fourteen factory/resume regressions cover inheritance, hardware ordering,
  passive/grid behavior, cleanup, retained-object resume, thread offloading,
  constructor errors, and the core server's explicit preparation path.
- Sixteen new registry regression tests cover dispatch, startup rollback,
  cancellation, same-position and out-of-order results, duplicates, restoration,
  resume, stream/file identity, dataset replacement, and shared persistence.
- Separated those collectors into single-result queue wrappers and direct core
  processors: `gpcam_process_measurement(result, gpcam_initialized=False,
  has_pending_results=None)` and `gridsearch_process_measurement(result)`.
  Processors retain core bookkeeping, progress, persistence, outputs, and error
  propagation; they do not retrieve or inspect queues. The GP wrapper supplies a
  callback to check pending results after recording/bookkeeping, preserving the
  timing of training deferral even if another result arrives during processing.
  Direct GP callers can omit that callback to process without deferral, but must
  now register the trial and include its ID in the result.
  ROADMAP keeps its own result-processing policy and still uses shared numerical
  helpers rather than these core-policy processors. Nine regression tests cover
  delegation, direct processing, callback timing, deferral, and failure behavior.
- Shared `gpcam_record_observation(result)`: append a real stream record and
  rebuild model data via `gpcam_init_ae(just_gpcamstream=True)`, removing phantoms.
  This resets `gp_iteration` to the number of real observations; core adds its
  pending count back separately, as before.
- Shared `gpcam_replace_dataset(data_points)`: replace the real stream from
  parameter-name records and call `gpcam_init_ae(just_gpcamstream=True)` once.
  ROADMAP `retrain()` retains locking, pending-trial restoration, global-training
  threshold, status, error handling, prediction/plotting, and persistence.
  Existing defaults are preserved: omitted coordinates become zero; missing,
  None, or zero variance uses `signal_estimate * 1e-6`. Schema is retained,
  iteration labels restart at zero, and errors propagate without rollback.
  Regression tests cover core loading and ROADMAP orchestration. A subsequently
  authorized fix makes empty replacement recreate a data-free optimizer using
  the same core constructor settings and a copy of current hyperparameters.
  Bounds remain unchanged; nonempty replacements still reuse the optimizer.
  Repeated empty replacement works before or after real data. ROADMAP retains
  pending trials without phantoms until new data arrive, accepts late results,
  and uses initial sampling after a clear. Real-gpCAM regressions cover these.
- Shared `gpcam_add_pending_observations(points)`: append posterior-mean
  placeholders with variance `signal_estimate * 1e-7`. Core collection adds a
  batch; core dispatch adds each selected point before local training. ROADMAP
  keeps `_phantom_tell()` as its no-real-data guard and restores points one at a
  time so each posterior includes preceding phantoms. Do not batch that path.
- Shared `gpcam_record_diagnostics()`: write hyperparameters and mutual
  information to the last real observation row after prediction.
- Shared `gpcam_refresh_outputs()`: predict, record diagnostics, then plot.
  Used by core `gpcam_collect_measurement()` and ROADMAP `submit_result()`.
  It does not train, change status, save, or catch exceptions. Both callers
  retain their training schedules and failure policies, including the timing
  of core's `skipped_global_training` reset. Regression tests cover failures
  in training, prediction, diagnostics, and plotting for both callers.
- Shared `gpcam_sample_initial_point(candidate_points=None, excluded_points=None,
  max_attempts=10, resample_on_exhaustion=False)`: bounded random selection from
  supplied candidates, defaulting to the evaluation grid. Exclusions are rows;
  exhausting retries may return a duplicate. Callers preserve their different
  policies: core excludes measured and pending points, takes up to 10 draws,
  returns the last draw on exhaustion, and still selects the first discrete
  candidate deterministically for its first measurement. ROADMAP excludes only
  pending positions, uses its feasible/discrete pool when available, and takes
  an extra fallback draw after 20 unsuccessful attempts. It still samples its
  first point randomly. The helper returns the pool element; ROADMAP copies it.
- Shared `gpcam_ask_points(n=1, bounds=None)`: return the full gpCAM ask result
  using the current acquisition function, global method, and info=True. Explicit
  discrete candidates take precedence and retain their list representation.
  Core requests n=parallel_measurements, consumes only the first returned point
  on each call, and defaults continuous bounds to axis endpoints. ROADMAP asks
  for one point using configured parameter bounds for continuous acquisition.
  Phantom insertion, local training, pending registration, trial IDs, counters,
  and suggestion context stay with the callers. Fourteen regression tests cover
  shared helpers and caller policies, including an actual gpCAM discrete ask.
- Shared `gridsearch_nearest_indices(position, tolerance=0.1)`: return a nearest
  grid index tuple only within 10% of the local spacing on every axis. For
  nonuniform axes use the adjacent interval toward the measured coordinate;
  singleton axes require exact equality. Core clears pending tasks by matched
  cell so a measured position can differ slightly from its requested position.
- Shared `gridsearch_record_observation(indices, value, variance,
  compatibility_sigma=2.)`. The user selected compatibility within two combined
  standard deviations. Compatible independent readings use inverse-variance
  means; stored variance is variance of the mean and already includes previous
  precision. Do not multiply its weight by `n_iter` again. Counts track retained
  observations. An incompatible reading replaces a singleton (count resets to
  one), or is rejected if at least two observations support the old mean.
  Replacements/rejections are logged. Zero variance means an exact estimate.
- Grid JSON now marks `aggregation: "inverse_variance_mean_v1"`. Legacy files
  without this marker retain only their last reading, so load resets each
  populated cell's retained count to one with a warning. New files preserve
  weighted statistics across resume. See README for the assumptions and caveats.
- The hardware initialization hook is now spelled `gp_hardware_initialization()`
  in core and its repository callers; preserve that local cleanup.
- The local iteration-counter rename is `gp_iteration` (formerly `gpiteration`).
  Preserve it; the broker mock fixture has been aligned with this spelling.

Remaining behavior differences are intentional until separately agreed:

- Core defers GP training/output work while more measurement results are queued,
  remembering skipped global-training intervals. ROADMAP uses its initial-data
  threshold and trains each eligible submission. Core propagates model/output
  failures; ROADMAP logs them, restores status, and saves the observation.
- Core grid progress reflects the completed cell's traversal index; ROADMAP
  counts populated cells. Neither is a shared definition of repeat completion.
- Core and ROADMAP now share pending-trial identity, but retain their different
  save/plot order and training policies.
- `PSEPointService.retrain()` replaces its dataset, restores phantoms, globally
  trains, predicts, and plots, but does not record last-row diagnostics. Preserve
  that distinction during an extraction of the submission output sequence.
- `gpcam_init_ae(just_gpcamstream=True)` now owns empty-stream clearing:
  recreate a data-free optimizer with a copy of current hyperparameters, leaving
  bounds and pending registrations unchanged. Dataset replacement delegates to
  this refresh without its own reset. Full initialization builds only once.
  gpCAM rejects tell() with empty arrays.
  Malformed replacement records can still leave a partially replaced stream,
  as before; the replacement helper does not add rollback.

Current continuation plan (distinct from historical review issue numbers):

1. Agree on progress semantics before combining progress reporting.
2. Separate queue retrieval from processing completed observations
   — completed on 2026-12-16.
3. Extract shared post-training output refresh: prediction, diagnostics, plotting
   — completed on 2026-12-16.
4. Move full real-dataset replacement used by ROADMAP `retrain()` into core
   — completed on 2026-12-16.
5. Revisit common initial sampling and gpCAM point acquisition
   — completed on 2026-12-16.

On 2026-12-16 the user asked to update this handover first, then proceed with
item 3 of this continuation plan, then separately authorized and completed item
4 with behavior-preserving regression tests. The user then authorized fixing
empty replacement so gpCAM also loses its old data. That fix is complete while
preserving the remaining behavior. Item 5 was then separately authorized and
completed while retaining each caller's sampling and acquisition policies.
Item 2 was then authorized and completed with behavior-preserving tests.
The user then authorized a shared PendingTrial registry in Gp, removing the core
pending list and storing trial IDs in streams, with no old-stream compatibility.
That migration is complete. The user then requested automatic pending-file
recovery before startup overwrites the file, retaining idempotent Protocol Studio
replay. That follow-up is complete. The user then authorized a dedicated ROADMAP
grid cursor and removal of the passive service's GP-counter increment, preserving
all other behavior. That cleanup is complete. The user then requested a shared
explicit initialization phase and moving initialization from the optimization
loop into startup/resume. That change is complete. The inherited ready-instance
factory and explicit retained-object resume preparation were then authorized
and implemented, retaining hardware-before-model order and data checks.
The pending-restoration helper was subsequently folded into
`gpcam_initialize_with_pending()`, with two regressions covering core batch
restoration, ROADMAP sequential restoration, iteration counts, and empty-data
guards. `gpcam_initialize_with_pending()` was then folded into core/service
`initialize()`, preserving their distinct policies and updating regression tests
to check model construction, restoration, and idempotence through that phase.
Empty-stream optimizer clearing was then moved from `gpcam_replace_dataset()`
into `gpcam_init_ae(just_gpcamstream=True)`. Two added regressions cover direct
empty refreshes with/without existing data and single-build full initialization.
The optimizer-construction helper was also inlined into `gpcam_init_ae()`;
fresh initialization and empty-stream resets retain the same constructor settings.
The single-build regression now observes `GPOptimizer` construction directly.
All 212 tests pass and `git diff --check` is clean.
Only continuation item 1 (progress semantics) remains unimplemented from this plan.
The historical hardware-lifecycle issue 3 above remains deferred.

## Previous session: core method documentation (2026-12-17)

- Updated all 42 explicitly defined `Gp` method docstrings in `pse/gp.py` to
  the constructor example's multiline format: description, typed `:param`
  entries for every argument except `self`/`cls`, and a separated `:return:`.
- Added missing method docstrings and completed constructor parameter coverage.
  Corrected documentation for `resume=True`, exploration dataframe columns,
  the measurement result queue, and actual return values. Retained lifecycle,
  synchronization, pending-trial, and numerical-policy explanations.
- Preserved the pre-existing uncommitted method reordering, section comments,
  and other local edits in `pse/gp.py`. This task changes documentation only.
- Validation: parsed the module, checked complete method parameter/return
  documentation, and compared syntax trees with docstrings removed against
  the working copy captured before this task; executable code is unchanged.
  `git diff --check` passed. The runtime suite was not rerun for documentation
  changes; the prior suite result at that time was 212 passing tests.

## Previous session: explicit resume and legacy archive (2026-12-18)

- Moved `pse/roadmap/roadmap.py` to `archive/roadmap.py` without changing its
  contents. Moved its two dedicated acquisition tests alongside it and adjusted
  their source lookup. `archive/README.md` records their status and optional
  invocation. The legacy module is outside the installed packages and should
  be ignored during future core refactors unless the user requests otherwise.
- Removed `from_pause` entirely from `Gp.run()` and removed `_resume_prepared`.
  Explicit resume is now `gp.prepare_resume(**configuration)` followed by
  `gp.run()`. Paused entry returns True without hardware/model/loop work.
  Execution observes control flags without unpausing; passing no task dictionary
  retains the existing one. Supplied dictionaries require `cancelled` and `paused`.
- Constructor reconfiguration preserves the shared control dictionary alongside
  the registry, result queue, and prepared hardware. `prepare_resume()` asserts
  pause during preparation and clears it only after successful virtual model
  initialization. Cancelled objects cannot resume. Failed configuration/model
  work leaves pause asserted but does not roll back partial changes.
- The core server binds its control dictionary before resume preparation, then
  launches ordinary `run(task_dict)`. Its dispatch helpers retain `from_pause`
  as a server extension hook; that argument no longer reaches `Gp.run()`.
  Invalid resume preparation returns HTTP 400 without setting cancellation or
  launching a worker. Runtime worker-launch failure restores pause and returns
  HTTP 500. Fresh startup remains asynchronous. Core paused status continues
  to use `idle`, preserving the existing GUI polling contract.
- GUI resume checks HTTP errors and server refusal messages. Failed resume
  displays an error and retains paused controls for retry or stop. Existing
  endpoints and configuration payloads are unchanged.
- Passive `PSEPointService`/`BrokerGpServer` behavior is unchanged: HTTP unpause
  retains its optimizer, gates only new point requests, and accepts outstanding
  results. Existing passive pause/resume/model-retention regressions pass.
- Updated affected docstrings and both active READMEs. Eleven new regressions
  cover paused entry in both modes, explicit preparation, control identity,
  failure/retry, cancellation, retained hardware/model state, stop after invalid
  resume, worker-launch failure, and GUI request/toggle handling. All 221 active
  tests pass using the documented phasespace environment. No live hardware or
  broker testing was performed. Remaining hardware-lifecycle issues stay deferred.

## Previous session: immutable resume and restart policy (2026-12-18)

- `Gp.prepare_resume()` now only unpauses an initialized paused object. It
  rejects cancelled/uninitialized/unpaused objects and accepts no configuration.
  The exact model, trained hyperparameters, placeholders, control dictionary,
  queue, registry, hardware, and iteration accounting remain in memory.
  `Gp.run(task_dict=None)` still only observes pause state and does no implicit
  resume. Model readiness guards prevent reconstruction during ordinary resume.
- Renamed constructor file recovery from `resume` to `restart`, retaining its
  True default. Added `keep_in_flight=True`. Both flags require actual booleans.
  All active callers/tests and broker configure payloads use the new name;
  legacy constructor `resume` is not supported, and HTTP/broker startup explicitly
  rejects it. Archived code remains untouched and may use older APIs.
- With `restart=True, keep_in_flight=False`, construction skips saved pending
  registrations and model initialization rebuilds only completed observations.
  Phantoms exist only in live `GPOptimizer` data, never in the real `gpCAMstream`.
  The clean model therefore excludes their placeholders, while preserving real
  measurements even at identical coordinates. Keeping pending work restores
  core batch or passive sequential placeholders with the existing policies.
- Shared `_finish_restart()` commits the new pending snapshot after successful
  initialization in core and passive implementations, before readiness. It also
  replaces stale pending files for explicitly fresh `restart=False` runs.
  Snapshot writes now serialize to a sibling temporary file and atomically
  replace the previous file. Failed model preparation, serialization, or file
  replacement preserves the previous snapshot and allows retry.
- Core HTTP `/resume_pse` requires `{}`, calls `prepare_resume()` without kwargs,
  retains progress, and starts ordinary `run()`. Passive resume likewise rejects
  nonempty payloads and retains its existing service/model. New configuration
  requires stop and `/start_pse` with constructor options. Invalid startup settings
  now return HTTP 400 in both servers; the GUI checks startup/resume errors.
- The GUI exposes restart/load-saved and keep-in-flight options. While active or
  paused, it locks model controls, exploration parameters, candidate-file choice,
  directory restoration, and File System configuration. Lifecycle transitions
  rerender the page so locks update immediately. Resume sends only `{}`.
- Dropping registrations neither cancels external experiments nor restarts worker
  threads. Late results for unknown IDs are ignored. Protocol Studio's explicit
  `notify_in_flight` replay still registers a trial again; integrations choosing
  to abandon trials must omit replay for those IDs. Core stop/restart cannot
  reconnect the old result queue; retained pending work needs results delivered
  by the integration. No hardware ownership/join redesign was introduced.
- Validation: all 235 active unittest tests pass; `git diff --check` is clean.
  New coverage uses real gpCAM for keep/drop phantoms, observations at identical
  positions, pending-only restarts, grid statistics, startup after stop, atomic
  snapshot failure/retry, and broker readiness/late-result handling. GUI logic
  tests cover empty resume payloads, restart settings, configuration locks,
  startup failures, and rerenders. No live browser, broker, or hardware was used.

## Previous implementation: separate Resume/Run with automatic GUI continuation (2026-12-18)

- `Gp.prepare_resume()` unpauses and now sets status `ready`, without invoking
  any loop/model/hardware work. `prepare_start()` also reports ready on success;
  `run()` sets running when entering execution and reports paused on pause exit
  or idle after normal shutdown. Direct Python continuation remains explicitly
  `gp.prepare_resume(); gp.run()` when local loop execution is wanted.
- Core `POST /resume_pse` accepts only `{}` and never constructs a Thread or
  calls `run()`. It binds the shared control dictionary and unpauses the retained
  initialized object. Model identity, hyperparameters, placeholders, queue,
  registry, progress, and prepared hardware survive unchanged.
- Added core `POST /run_pse` with `{}` for existing-object loop execution. It
  rejects missing/cancelled/paused/uninitialized objects, nonempty configuration,
  and a live worker. `_launch_gp_thread()` serializes launches with an RLock;
  concurrent Run requests create at most one worker. Launch failure leaves ready
  state unpaused for retry. This scheduling lock is not a redesign of measurement
  worker ownership or the deferred hardware failure cleanup.
- Fresh `/start_pse` still constructs and starts the initial loop asynchronously.
  It rejects replacement of paused, ready, or hardware-owning objects until Stop.
  Normal completed runs release hardware and can still be replaced. Stop supports
  ready objects with no worker and reports idle when finished. Pause releases
  the launch lock before waiting for the old worker and reports paused afterward.
- Removed `from_pause` from active server startup hooks as well as the earlier
  core `run()` API. Server subclasses now override `pse_go(data)` and invoke
  `start_gp_thread(data, gpobject=YourGpClass)` for startup. The launch helper has
  no resume responsibility. `/get_status` explicitly reports ready/paused and
  pausing while a paused worker drains; a live unpaused worker reports running.
- The GUI retains its existing unpause action. It calls `resume_pse(port)` and
  then `run_optimization_loop(port)` behind the scenes. If only Run fails, state
  becomes ready with settings locked and a Retry optimization action (or Stop).
  Retry sends only `/run_pse`, without attempting to resume the unpaused object
  again. Status polling can recover ready/running/paused after uncertain requests.
  Ready is never treated as idle. The monitor no longer infers idle from result
  counts; lifecycle state comes from the server.
- Passive ROADMAP Resume remains thread-free and enables external requests.
  Its inherited `/run_pse` route is explicitly overridden to return HTTP 409;
  core GUI paired-request behavior is specific to the active core server.
  Archived legacy code remains untouched.
- Validation: all 244 active unittest tests pass; `git diff --check` is clean.
  Added real-model tests for pure resume/file preservation, explicit execution
  in both modes, ready-state replacement guards, Stop without execution, launch
  failure/retry, concurrent Run requests, passive execution rejection, and GUI
  Resume-then-Run/retry orchestration against real Flask handlers. GUI widget and
  polling tests also cover ready configuration locks. No live browser, broker,
  or physical hardware was used.

## Latest review: core lifecycle simplification opportunities (2026-12-18)

The user requested a review of core/GUI opportunities enabled by the simpler
start/restart/pause/resume design and excluded ROADMAP implementation changes.
No implementation changes were made. Findings were recorded here; existing
uncommitted/staged work was preserved. The 244-test baseline still passes.

Confirmed correctness gaps (both fixed by the implementation below):

1. `GpServer.stop_pse()` does not participate in the launch lock and clears
   `self.gpo`/`self.p` after joining without checking their identity. Once the
   old loop finishes and releases hardware, another Start can clean the old
   worker and install a new optimizer/worker before Stop returns. The old Stop
   then drops both new references. A controlled finished-worker join plus a
   real new execution thread reproduced HTTP 200 startup with the new worker
   still alive but both server references cleared. Serialize the stop transition
   and retain/check the captured object's/worker's identity; do not simply hold
   the lock across an arbitrarily long join. This is core loop ownership, not
   an implementation of the separately deferred measurement/hardware cleanup.
2. `adjust_PSE_status()` displays a failure string but leaves GUI state unchanged.
   A hardware-initialization hook returning False reproduced server failure
   with GUI still `pending PSE startup`; turning off Run PSE triggered no Stop
   because `start_stop_optimization()` handles no pending/failure action branch.
   Ensure failures enter a controllable state with Stop/retry as appropriate,
   while retaining configuration locks when an optimizer still owns resources.

Simplification opportunities (constructor, Run dispatch, GUI configuration separation, and idle polling are complete):

- **Completed below.** `Gp.__init__()` conditionally preserved the control dictionary, hardware
  flag, registry, finished-ID set, and queue with `hasattr`. Its pending loader
  also has an existing-object exclusion. These supported constructor-based
  resume, which production core no longer invokes. Initialize new-object state
  plainly and retire the two tests that manually re-call `Gp.__init__()` on an
  existing object, replacing them with actual pause/resume identity coverage.
  Keep `_initialized` and `_hardware_prepared`: they represent distinct readiness
  guarantees and still make repeated preparation safe. Base-class changes need
  inherited compatibility verification even while ROADMAP source is out of scope.
- **Completed below.** The outer `while True` in `Gp.run()` handled unpause during loop exit.
  Server pause/join plus separate Resume/Run prevent that scenario. A single
  optimizer dispatch can replace the wrapper once the same serialized lifecycle
  contract is explicit for direct Python callers; do not assume arbitrary direct
  concurrent flag mutation has been ruled out by the HTTP guard alone.
- **Completed below.** GUI control rendering validated/converted constructor parameters before
  all lifecycle actions; the page's optimize-selection guard can also stop
  rendering before controls. Move configuration validation to actual new startup
  so Stop/Resume/Run remain usable without locally loaded constructor data.
  The `st.session_state['gp_iterations']` mirror is now write-only after removal
  of result-count-based lifecycle inference and can be removed independently.
- **Completed below.** The two-poll idle grace period for pending startup/resume is obsolete now that
  successful launch sets running before returning. A first-poll idle after a
  short completed loop was confirmed to leave the GUI pending and locked. With
  the 60-second monitor interval, this can add a full extra interval unnecessarily.
  Trust acknowledged startup plus authoritative server state instead.
- Request parsing, worker eligibility, and finished-thread cleanup remain combined
  in `check_post()`, while worker-alive guards repeat in startup/launch helpers.
  If factoring these, retain the final atomic check at the launch boundary.
  The GUI Pause wrapper still ignores HTTP errors unlike Start/Resume/Run;
  Stop was standardized by its earlier fix. Do not merge Resume and Run in the backend.

Targeted reproductions ran entirely in temporary storage with mocked hardware
hooks/controlled thread scheduling; no real hardware or broker was involved.
No persistent regression tests were added during this review. Historical
hardware-failure cleanup and large-grid allocation work remain deferred.

## Previous implementation: Stop ownership and GUI startup-failure recovery (2026-12-18)

The user authorized fixing only review findings 1 and 2, leaving ROADMAP
untouched. Other review simplifications remain unimplemented.

- Core `GpServer` now has a `_stopping` guard protected by `_worker_lock`.
  Stop captures its optimizer/worker and marks cancellation/stopping while
  holding the lock. Joining or hardware shutdown happens outside the lock.
  HTTP Start/Run/Resume and direct launch hooks reject new work with HTTP 409
  while Stop is pending; Pause also rejects that transition. `/get_status`
  reports stopping even if the exiting loop overwrites its stored status as idle.
- Cleanup releases only the captured object/worker references and reports idle
  only when no references remain. A delayed Stop cannot discard an externally
  supplied replacement or overwrite its status. A later Start is allowed once
  cleanup finishes. Repeated Stop requests report already stopping rather than
  joining/shutting down twice.
- Stop's guard is released even when join/shutdown raises. A false shutdown
  return is treated as failure rather than silently discarding the object.
  Failed cleanup retains references and reports failure; cancelled objects with
  retained references can retry Stop. This is not a general fix for GP run-error
  cleanup or ownership/joining of in-flight measurement threads, which remain
  deferred. The normal worker-join versus no-worker hardware-shutdown policy
  otherwise remains as before.
- GUI polling maps backend failures to a stable `failed` state, shows the error,
  and rerenders controls once. Repeated error polling does not continually reset
  toggle keys. Failed-state controls leave Run PSE on so switching it off requests
  Stop, disable Pause, and keep all configuration locked. Fresh startup must wait
  for cleanup and backend idle. Backend stopping maps to pending PSE shutdown.
- GUI Stop now validates HTTP status and recognized success/already-stopping
  messages. A failed Stop retains failed controls for retry instead of advancing
  toward idle. Successful Stop followed by idle polling restores configuration
  editing and permits a fresh start. GUI automatic Resume-then-Run is unchanged.
- Updated affected docstrings and the core README. Added deterministic Stop tests
  with a finished old worker whose join return is delayed, an independently
  replaced optimizer/worker, and failed hardware shutdown retry. GUI regressions
  exercise actual Flask startup failure/Stop/fresh-start handlers, repeated error
  polling, failed Stop retry, and response validation. Existing widget tests now
  also cover failed-state configuration locks.
- Validation: all 250 active unittest tests pass in the phasespace environment;
  `git diff --check` is clean. ROADMAP and archive Python/Markdown files were
  hashed before and after this task and are byte-for-byte unchanged. Tests use
  simulated/mocked hardware and in-process Flask requests; no live browser,
  physical hardware, or broker was used.

## Previous implementation: fresh constructor state (2026-12-18)

- Removed constructor-based resume preservation from `Gp.__init__()`. The
  control dictionary, `_hardware_prepared=False`, pending registry, finished-ID
  set, and result queue are now initialized unconditionally. `_initialized`
  remains False at construction; readiness guards in lifecycle methods remain.
- Removed the existing-object check from pending snapshot restoration. Capture
  `restart and keep_in_flight` before any missing-results fallback so pending-only
  recovery still works without a completed GP stream. Completed observations,
  keep/drop policy, deferred phantom restoration, and atomic snapshot handling
  are unchanged.
- Replaced both tests that manually called `Gp.__init__()` on an existing object.
  Actual `prepare_resume()` now verifies live registry/finished-ID/model/queue/
  control identity despite a stale disk snapshot, and verifies that a queued
  result survives unpause and completes its retained trial without model rebuilding.
- Added a file-restart isolation regression in both GP and grid modes. New objects
  restore saved trial IDs/labels and real observations but get independent control
  dictionaries, queues, registries, and readiness/hardware flags; the original
  paused object and its queued result remain intact.
- Updated the constructor docstring and core README to distinguish new-instance
  construction from retained-object resume. No runtime or lifecycle behavior
  outside this constructor simplification was changed.
- Validation: all 251 active unittest tests pass, including inherited passive
  service/factory/restart compatibility tests and pending-only recovery.
  `git diff --check` is clean. ROADMAP and archive Python/Markdown hashes match
  their task-start versions; no ROADMAP files were modified. No live hardware,
  browser, or broker testing was performed.

## Previous implementation: single-dispatch Run (2026-12-18)

- Removed `Gp.run()`'s outer retry loop, completion-flag bookkeeping, and obsolete
  unpause-during-loop-exit branch. After startup preparation it calls the selected
  grid or gpCAM loop once, then performs the existing failure/shutdown/status
  handling. Iteration remains inside each optimizer loop, whose public completion
  return values are unchanged.
- Documented serialized direct-Python lifecycle calls in `run()`,
  `prepare_resume()`, and the core README. Wait for the previous run to return
  (or join its worker) before unpausing and explicitly calling Run again. No new
  core threading machinery was introduced; the server already prevents concurrent
  Resume/Run. GUI automatic Resume-then-Run behavior is unchanged.
- Kept paused-entry no-op, hardware retention on pause, cancellation cleanup,
  idempotent preparation, existing handled-failure behavior, and exception
  propagation. `run()`'s boolean reports execution/cleanup success rather than
  completion of all optimizer iterations. Deferred hardware failure cleanup
  remains deferred.
- The existing unsupported-optimizer check now returns False before startup.
  Without that early return, removing dispatch bookkeeping would let an unknown
  optimizer fall through to successful shutdown without running anything.
- Added four regressions: no retry after an incomplete loop return, explicit
  second dispatch only after a paused Run returns and Resume is called,
  cancellation shutdown with control flags retained, and unsupported-optimizer
  rejection without hardware/model/loop work. Mode-dependent cases cover both
  grid and gpCAM and verify that resumed execution reuses prepared state.
- Validation: all 255 active unittest tests pass; `git diff --check` is clean.
  ROADMAP and archive Python/Markdown hashes match their task-start versions;
  no ROADMAP files were modified. No live hardware, browser, or broker testing
  was performed.

## Previous implementation: GUI lifecycle/configuration separation (2026-12-18)

- `start_stop_optimization(kwargs=None)` no longer requires or converts exploration
  parameters before rendering lifecycle controls. Existing-object Stop, Pause,
  Resume, and Run ignore startup kwargs and need no local directory/configuration.
  GUI unpause still automatically sends Resume then Run; ready retry sends only Run.
- Added `_prepare_startup_configuration()` for actual idle-to-new-start requests.
  It requires a nonempty dataframe-compatible selection with at least one
  optimized parameter, serializes records, and applies saved-candidate selection
  to a copied payload. Missing/invalid selection displays a warning, resets the
  Run toggle key, and sends no request. Merely viewing idle controls does not
  validate selection. Detailed optimizer validation remains server-owned.
- Saved-candidate file choice is displayed only while idle and is applied only
  to a new-start payload. Removed the write-only `gp_iterations` session mirror;
  constructor defaults can therefore be used without that redundant GUI field.
- `run_control()` renders lifecycle actions first for non-idle states and does
  not read startup settings or build constructor kwargs in those states. Startup
  editors/options render only while idle when local settings are available.
  Missing settings/folders no longer prevent control rendering.
- The Phase Space Explorer page no longer aborts on an empty/unselected parameter
  table before controls. Setup editing and startup-setting persistence are idle
  activities only. `start_of_script_business()` initializes state without a
  folder-readiness stop, allowing status discovery and active-object controls
  even without local startup data.
- Grid monitoring no longer reconstructs axes from local `opt_pars`. It uses
  `axes`/`param_names` from saved grid JSON and falls back to cell indices for
  missing, malformed, or incompatible metadata. Missing/invalid local directory
  values skip file display rather than blocking controls. Unavailable status
  requests preserve lifecycle state and report the connection issue without
  aborting the page or unlocking configuration.
- Updated affected docstrings and the core README. Eight new unit regressions
  cover missing/invalid configuration across lifecycle actions, idle rendering,
  new-start validation and nonmutating serialization/candidate selection, page
  reachability, grid metadata/index fallback, and polling failure. The prior
  settings-widget test now verifies idle construction; active tests verify that
  no startup settings are accessed at all.
- Validation: all 263 active unittest tests pass; `git diff --check` is clean.
  A separate Streamlit AppTest smoke check exercised real toggles and rerenders
  using the actual lifecycle functions with mocked HTTP responses and no startup
  config. Unpause-and-run, Pause, failed-state Stop, and empty new-Start rejection
  passed. ROADMAP and archive Python/Markdown hashes match their task-start
  versions. No live browser, physical hardware, or broker was used.

## Latest implementation: first-poll server status (2026-12-18)

- Removed the pending Start/Resume idle grace period from `adjust_PSE_status()`
  and the unused `update_counter` initialization from `GUI/main.py`. Recognized
  server states now apply on the first successful poll. A loop that completes
  before polling immediately releases the pending state and configuration locks.
- A state transition resets the Run/Pause widget keys and requests a rerender;
  repeated identical statuses leave those keys unchanged. Existing readiness,
  pause, stopping, failure, and unavailable-status handling remains in place.
  GUI unpause still sends Resume followed by Run.
- Updated the status docstring and core README. Regression coverage exercises
  first-poll idle after Start and Resume, including stale legacy counter values,
  and verifies that a second idle poll does not reset controls again.
- Validation: all 264 active unittest tests pass; `git diff --check` is clean.
  ROADMAP and archive Python/Markdown hashes match their task-start versions.
  No live browser, physical hardware, or broker testing was performed for this task.

## ROADMAP compatibility verification (2026-12-18)

- Reviewed the passive service's inherited constructor/factory and server route
  overrides against the recent lifecycle changes. No regression was found.
  ROADMAP keeps its own passive Pause/Resume and rejects local Run; removing
  core loop retries and GUI idle polling grace does not introduce a local loop.
- All 21 ROADMAP-specific tests and the full 264-test suite pass. The full suite
  also exercises passive initialization, file recovery, pending placeholders,
  registry ownership, and broker configuration in shared test modules.
- An additional temporary smoke check used real `BrokerGpServer` Flask routes
  and `PSEPointService` with AMQP startup mocked. For grid and gpCAM, with both
  keep/drop policies, Start, point request, Pause, result submission while paused,
  Resume without model replacement, rejected local Run, Stop, and file restart
  passed. Completed data survived and pending recovery followed the selected policy.
- No implementation files were changed for this verification. Live RabbitMQ,
  Protocol Studio, and the archived legacy hardware implementation were not tested.

## Latest implementation: core point suggestions (2026-12-18)

- Added `Gp.ask_points(n=1, bounds=None, start_index=0)` for acquisition
  suggestions and grid selection. Initial gpCAM sampling stays separate.
  Suggestions do not register, dispatch, update counters, add placeholders,
  train, or persist anything. The gpCAM branch delegates to the unchanged
  `gpcam_ask_points()` helper, preserving its complete result and bounds rules.
- Core acquisition now calls `ask_points()` while retaining the existing
  ask-for-parallel-measurements, dispatch-first, add-placeholder, local-train
  sequence before asking again. Initial sampling and its phase rules are unchanged.
- Grid suggestions scan the existing NumPy iterator order for missing results
  or counts below `miniter`, returning positions, indices, flattened storage
  labels, next traversal offset, and exhaustion. Offsets belong to the caller;
  there is no persistent cursor, wrapping, or pending-cell exclusion. The core
  traversal requests one point at a time and keeps result collection, capacity,
  pause/cancel/abort checks, and refinement/termination handling.
- Added regression coverage for batched and exhausted grid selection, counts,
  pending-cell eligibility, Fortran-order traversal, axis coordinates, storage
  labels, caller-owned cursors, queue priority, capacity and interruption gates,
  gpCAM return/bounds behavior, initial-sampling separation, acquisition ordering,
  and passive requests continuing to use the old gpCAM helper.
- Corrected test references left behind by the pre-existing rename from
  `iterations_inprogress_save_to_file` to `trials_in_flight_save_to_file`.
  No ROADMAP production Python/Markdown files were changed in this task (hashes
  compared against task-start contents); existing uncommitted changes are retained.
- Validation: 269 of 272 tests pass, including all eight new tests;
  `git diff --check` is clean. The full suite exposes three pre-existing ROADMAP configure failures:
  `_handle_configure()` at `pse/roadmap/broker_worker.py:939` still references
  `service.iterations_inprogress_save_to_file`. This missing method prevents
  service publication in factory, pending-restart, and restart-options tests.
  Left production behavior unchanged per the user's request. No live broker or
  hardware testing was performed.

## Latest follow-up: ROADMAP configuration save reference (2026-12-18)

- At the user's request, corrected `_handle_configure()` to offload
  `service.trials_in_flight_save_to_file` instead of the removed
  `iterations_inprogress_save_to_file`. The save still runs after initialization
  and before publishing the service, using the same `asyncio.to_thread` call.
  No other runtime behavior was changed.
- Validation: all 272 tests pass, including the three previously failing
  ROADMAP configuration/recovery tests. `git diff --check` is clean, and no
  references to the removed save method remain in active `pse` or `tests` code.

## Latest implementation: initial sampling in the GP suggestion helper (2026-12-18)

- Moved initial-point selection from `gpcam_optimization_loop()` into
  `gpcam_ask_points()`. Both loop phases now obtain suggestions through
  `ask_points()`; collection, dispatch, counters, training, and placeholders
  remain under the existing loop policies.
- `gpcam_ask_points()` selects initial sampling once per call when
  `gp_iteration < gpcam_init_dataset_size`. All requested points use that mode,
  even if their count exceeds the remaining initial-sampling quota. The method
  does not update counters or register trials. Initial results contain candidate
  rows under `x`; acquisition still returns the full optimizer response.
- Preserved the first discrete candidate at iteration zero and ten-attempt
  best-effort random sampling from evaluation points. Exclusions include completed
  and pending positions and earlier suggestions in the current batch. Initial
  sampling ignores acquisition bounds. Both suggestion entry points validate n.
- ROADMAP production code is unchanged in this follow-up. Its request path keeps
  its own completed-count initial policy; shared acquisition calls still occur
  after its real-observation threshold. Updated mocked acquisition fixtures to
  carry a consistent scheduled-iteration count, and updated core API documentation.
- Added five regressions for threshold-crossing batches, first discrete point
  and within-batch exclusions, exhausted-pool retry limits, pending-count phase
  selection, and direct helper batch validation. Existing loop tests now verify
  delegation for initial sampling as well as the retained acquisition sequence.
- Validation: all 277 tests pass; `git diff --check` is clean. No live broker or
  physical hardware testing was performed.

## Latest implementation: unified core GP scheduler (2026-12-18)

- Replaced the separate initial, capacity-wait, acquisition, and paused-drain
  loops with one result-first scheduler. It processes queued results before
  transition training or new suggestions. Initial batches fill available
  capacity, capped by the remaining total trial budget, and remain entirely
  initial when crossing the initial quota. Acquisition requests one point per
  dispatch and returns to collection after placeholder insertion/local training.
- Added `_acquisition_ready` on the retained object, separate from `_initialized`.
  Acquisition requires real observations; scheduled pending work alone is not
  enough. Wait for outstanding initial results before training, prediction, or
  acquisition. Empty data with no pending work and no remaining initial quota
  raises a descriptive configuration error instead of using a data-free model.
- The initial acquisition transition refreshes real model data, restores pending
  placeholders exactly once, then globally trains and predicts. Readiness is set
  only after success and retained across pause/resume. Complete runs do not train
  merely because the scheduler is called again. Full model reconstruction,
  dataset replacement, and data-free refreshes invalidate readiness. Ordinary
  observation refreshes retain the training phase; the collector still owns its
  deferred global/local training cadence and pending-placeholder restoration.
- Pause drains outstanding results without dispatching or starting acquisition
  transition training; cancellation or measurement failure exits scheduling.
  Initial-phase paused results are collected without acquisition training.
- Added ten scheduling regressions covering batch quota crossing, total budget,
  queue ordering and training cadence, delayed real data despite spare capacity,
  pending-placeholder restoration, retained resume state, interruption, invalid
  empty startup, replacement/reconstruction invalidation, and failed transition
  retry. Updated older tests for one-point acquisition requests and no training
  on already-complete runs. Core API documentation/docstrings are current.
- Validation: all 287 tests pass; `git diff --check` is clean. ROADMAP production
  Python/Markdown files match their task-start hashes. No live broker or physical
  hardware testing was performed; training/dispatch in scheduling regressions is
  mocked while model-data updates use the installed GP implementation.

## Latest implementation: GP suggestion-policy alignment, step 1 (2026-12-18)

- At the user's request, `gpcam_ask_points()` and the core scheduler now choose
  the initial phase using completed observation count, not `gp_iteration` or
  pending trials. Initial batches remain entirely initial; freed capacity keeps
  receiving initial samples until the real-observation quota is met. Scheduling
  still respects parallel capacity and the remaining total trial budget.
- Every initial suggestion, including the first discrete point, is random.
  The pool is `gp_discrete_points` when present, otherwise evaluation points.
  Exclude completed observations, pending positions, and earlier batch choices
  for twenty attempts; if all fail, return one extra unrestricted draw. This
  remains best-effort exclusion. Acquisition bounds and complete optimizer
  responses, registration/counter ownership, and training cadence are unchanged.
- Updated sampling and scheduler regressions for the new threshold, random
  first point, exclusions, retry counts/fallback, and within-batch behavior.
  Added tests distinguishing the extra fallback draw from the twentieth attempt
  and preferring a discrete feasible pool over a different evaluation grid.
  Updated README and method docstrings.
- This step changes no ROADMAP production files or grid policies. Passive
  initial selection still has its own pending-only exclusions; delegation to
  the shared selector is step 3. Separately preserving original ROADMAP
  candidates before replacing them with evaluated feasible points is deferred.
- Future step 2 must implement the agreed grid policy: missing/below-miniter
  eligibility, pending-cell exclusion, and no duplicate fallback. The user's
  latest addition prioritizes the lowest completed `n_iter` across the eligible
  grid; the persistent cursor breaks ties rather than hiding lower-count cells
  behind a traversal boundary. Distinguish pending-only unavailability from
  completed optimization. These grid changes are not part of step 1.
- Validation: all 289 tests pass in the phasespace environment;
  `git diff --check` is clean. ROADMAP production Python/Markdown files match
  their task-start hashes. No live broker or hardware testing was performed.

## Latest implementation: prioritized grid selection, step 2 (2026-12-18)

- Grid `ask_points()` now ranks missing/below-miniter cells across the entire
  grid by completed `n_iter`, excluding pending cells. Equal-count ties use
  cyclic distance from a cursor in C-order flattened cell numbering. Priority
  applies among currently available candidates; each batch returns a cell at
  most once, without pending/duplicate fallback when fewer than n are available.
  Pending positions use the shared nearest-cell tolerance for exclusion.
- `start_index` now defaults to None, using `_grid_cursor`; an explicit
  nonnegative integer overrides that call's tie origin. The cursor is independent
  of `gp_iteration`, retained on pause/resume, and reset on construction/file
  restart. Suggestions are read-only and return a proposed `next_index` equal to
  cursor plus suggestion count. Core dispatch increments the retained cursor
  once after successful worker start, not by distance to the selected label.
  Failed registration/start leaves cursor progress unchanged; a save failure
  after start does not roll back a worker-owned trial or its cursor progress.
- Grid results retain x/indices/itlabels and expose `exhausted` (all currently
  available cells selected), `blocked` (no available cell while trials remain),
  and `complete` (no cell needs work and no trial remains pending). An empty or
  exhausted suggestion batch is not sufficient evidence of completion.
- Replaced redundant ordinary/refinement traversals with result-first scheduling
  that waits for outstanding results, requests one point at a time, and retries
  below-miniter cells after rejected readings. `refinement` remains an unused
  compatibility argument. The inner method's boolean still reports attempted
  dispatch, while the optimization loop explicitly checks counts/results,
  pending/queued work, and interruption flags before returning completion.
- Grid result collection now saves remaining pending trials, preventing already
  collected grid work from being resurrected by a restart. Empty registries have
  their snapshot removed when scheduling exits. Core API docs/docstrings updated.
- Added twelve regressions for global count priority, cyclic ties, batch limits,
  pending exclusion/matching, blocked versus complete states, missing results,
  cursor commit/failure behavior, full-grid-before-repeat order, resume/restart,
  delayed pending results even after counts suffice, and rejected-reading retry.
  Updated prior selector/collector tests for the revised policies and snapshots.
- Validation: all 301 tests pass; `git diff --check` is clean. ROADMAP production
  Python/Markdown files match task-start hashes. Step 3 (passive-service selection
  delegation) remains pending. No live broker or hardware testing was performed;
  grid scheduling regressions use deterministic measurement callbacks and real
  result aggregation/persistence.

## Latest implementation: passive shared selection, step 3 (2026-12-18)

- `PSEPointService.request_point()` now calls inherited `Gp.ask_points(n=1, ...)`
  for both optimizers. The service lock still covers selection, passive phantom
  insertion, registration, cursor increment, pending save, and context creation.
  Parameter mapping, trial IDs/labels, save ordering, and successful broker payloads
  are retained. Core owns cursor initialization; passive successful grid
  registration still advances it once. Neither GP request counters nor training
  are changed by this wrapper.
- Passive GP suggestions now share random initial selection, completed-count
  thresholds, completed/pending exclusions, twenty-attempt-plus-extra-draw
  fallback, and feasible/discrete-pool precedence. Continuous acquisition retains
  configured parameter bounds. Initial requests do not insert placeholders;
  acquisition does, before registration and uncertainty calculation as before.
  Result submission still owns the passive training policy; no core scheduler
  or acquisition-readiness transition is invoked by requests.
- Passive grid requests now share lowest-n_iter priority, cursor tie breaking,
  pending exclusion, and miniter eligibility. Restart skips completed cells that
  already satisfy the result/count rule rather than revisiting them automatically.
  Completed or fully pending grids no longer produce fallback duplicate trials.
- Added `PointUnavailableError(RuntimeError)` for empty grid selections. Its
  `complete` flag distinguishes completed exploration from temporary pending-work
  blocking. Both outcomes leave registration, cursor, and saved pending files
  untouched. The broker handles them as normal informational log outcomes and
  emits no point_suggested event. No new broker topic/completion acknowledgement
  is introduced; clients cannot infer completion from silence. An unexpectedly
  empty GP acquisition is reported as RuntimeError without creating a trial.
- Updated core and ROADMAP documentation, including successful context fields,
  no-suggestion behavior, and feasible_point_count remaining space cardinality
  rather than a measurement budget. Retaining the original pre-filter ROADMAP
  candidate set remains deferred.
- Added ten regressions covering lock boundaries, concurrent distinct grid
  reservations, count priority/pending exclusion, miniter completion, empty
  selection state preservation, selection/save failure behavior, unexpected empty
  GP output, acquisition placeholder/context ordering, and normal broker
  unavailability handling. Updated prior tests for shared delegation and agreed
  initial/grid policies.
- Validation: all 311 tests pass; `git diff --check` is clean. No live RabbitMQ,
  Protocol Studio, or hardware testing was performed. Concurrency tests use real
  service locks and threads with mocked external transports.

## Latest follow-up: normal None for unavailable passive suggestions (2026-12-18)

- At the user's request, `PSEPointService.request_point()` now returns None for
  any empty shared selection (completed/blocked grid or empty GP output). It
  does not register, insert a placeholder, advance the cursor, or save in that
  case. Successful tuple returns and locking/context/persistence are unchanged.
  Removed the previous PointUnavailableError class and its broker exception path.
- The broker explicitly checks for None before tuple unpacking, logs a normal
  no-suggestion outcome, and emits no point_suggested event. It does not infer
  completion from pending state, retry, shut down, or deregister the service.
  Results remain acceptable; another request requires an explicit command.
- Added an in-code TODO highlighting that None conflates completed exploration
  with temporary pending-work blocking. A structured result and more robust
  broker protocol are explicitly deferred. Documentation now states this
  ambiguity and the absence of automatic retry/shutdown or new response topics.
- Updated unavailable/empty-result tests to assert None and unchanged state,
  plus broker tests for no failure logging, retry, event, deregistration, or
  shutdown. Added a real-service broker regression: a blocked request returns
  normally, a result is accepted without retry, and a later explicit request
  succeeds with the same successful context fields.
- The user canceled the proposed repeated-grid-suggestion flag. No
  allow_grid_repeats flag or completed-cell repeat behavior is present; the
  agreed miniter eligibility and pending-cell exclusion remain in force.
- Validation: all 312 tests pass; `git diff --check` is clean. No live RabbitMQ,
  Protocol Studio, or physical hardware testing was performed.

## Latest cleanup: single grid optimization loop (2026-12-19)

- At the user's request, folded `Gp.gridsearch_iterate_over_all_indices()` into
  `Gp.gridsearch_optimization_loop()`. The former helper had one production
  caller, an unused `refinement` argument, and an attempted-dispatch return value
  that its caller discarded. Removed the helper, argument, and `worked` flag.
- The optimization loop retains result-first collection, capacity/pending waits,
  shared selection, dispatch/cursor behavior, pending-file cleanup, interruption
  handling, and the existing strict completion boolean. Direct callers of the
  removed helper should call `gridsearch_optimization_loop()` without arguments;
  its return value means completion, not whether a dispatch was attempted.
- Updated existing helper-call tests to exercise the combined loop and assert
  completion, including an already-complete second invocation and delayed-result
  collection with no dispatch. README and method documentation are current.
- Validation: all 312 active tests pass in the phasespace environment;
  `git diff --check` is clean. ROADMAP and archive files were unchanged. No live
  broker or hardware testing was performed.

## Latest review: further Gp cleanup opportunities (2026-12-19)

The user requested review before further implementation. No additional production
or test changes were made; the preceding grid-loop cleanup remains in the working
tree. Findings are recommendations, not approved changes:

- Best candidate: simplify `gpcam_sample_initial_point()`. Its sole production
  caller is `gpcam_ask_points()`, which always supplies a pool, exclusions,
  `max_attempts=20`, and `resample_on_exhaustion=True`. The ten-attempt default
  and last-attempt fallback still have direct tests but no current production
  caller. Prefer retaining a small sampling helper with the agreed twenty-draw
  plus extra-draw policy, removing obsolete policy switches if the user agrees
  to narrow this public API. Preserve best-effort exclusion and batch behavior.
- Optional fold: `gpcam_record_diagnostics()` has one production caller,
  `gpcam_refresh_outputs()`. Inlining it there removes a method without changing
  predict/diagnostics/plot order. Its independently callable diagnostic operation
  remains meaningful, so the benefit is modest; direct tests/API references
  would need adjustment. Do not add diagnostics to passive `retrain()`.
- Optional fold: `prepare_start_hardware()` has one repository production caller,
  `prepare_start()`. Its idempotence guard can move there while retaining
  `gp_hardware_initialization()` as the physical-hardware hook. However, it is
  also a documented lifecycle extension point; removing it changes the API for
  external subclasses. Keep hardware-before-model order and `_hardware_prepared`.
- Keep `ask_points()` / `gpcam_ask_points()` separate: the latter contains the
  GP initial/acquisition policy, while the former dispatches by optimizer and
  contains grid selection. Folding would enlarge a mixed-optimizer method.
- Keep queue collectors separate from direct result processors. This was an
  explicit prior user decision; direct processing is documented and GP queue
  deferral uses a callback evaluated after recording/bookkeeping.
- Keep `_finish_restart()`, discrete-point validation, pending helpers, and
  output refresh: core and passive initialization/processing share these, with
  intentionally different orchestration around them. Keep `initialize()`,
  `prepare_start()`, `prepare_resume()`, and `run()` as distinct lifecycle phases.
- `gpcam_train_async()` has no repository callers. Removing or deprecating it
  would be a separate public-API decision, not a consequence of the refactor.
  Historical hardware-lifecycle and large-grid work remain deferred.

This was a static caller/code/test review. The suite was not rerun because only
this review record changed; the immediately preceding cleanup passed all 312 tests.

## Latest cleanup: fixed initial-sampling retry policy (2026-12-19)

- At the user's request, simplified `gpcam_sample_initial_point()` to always
  attempt up to twenty exclusion-aware draws, returning immediately on success,
  followed by one unrestricted fallback draw if all twenty fail. Removed the
  `max_attempts` and `resample_on_exhaustion` arguments and their obsolete branches.
- Retained optional candidate/exclusion inputs, the evaluation-grid default,
  empty-exclusion handling, returned pool-element identity, and absence of model,
  registration, or counter side effects. Updated `gpcam_ask_points()` only to
  omit the removed keyword arguments; its selection and batch policy is unchanged.
- Replaced the old ten-draw test with direct coverage for success on attempt
  twenty without a fallback and a distinct twenty-first draw after exhaustion.
  The fallback test excludes the entire pool, confirming the final draw is
  unrestricted. Existing batch, core, and passive selection regressions remain.
- Other methods reviewed above remain unchanged. Further folds are not approved.
  Validation: all 313 active tests pass; `git diff --check` is clean, and the
  removed options have no remaining references in active `pse` or `tests` code.
  No live broker or hardware testing was performed.

## Latest cleanup: diagnostics inside output refresh (2026-12-19)

- At the user's request, folded `gpcam_record_diagnostics()` into
  `gpcam_refresh_outputs()` and removed the standalone method. The refresh still
  predicts first, records current hyperparameters and mutual information on the
  final real-observation row, then plots. Other production methods are unchanged
  from the preceding sampler cleanup; training and persistence remain caller-owned.
- Updated diagnostics tests to call the combined operation and observe the
  underlying hyperparameter read. Coverage retains final-row/index-label targeting,
  preservation of earlier rows and unrelated columns, empty hyperparameters,
  fresh prediction diagnostics before plotting, and core/passive failure policies
  at training, prediction, diagnostics, and plotting stages. Tests distinguish
  the model-refresh hyperparameter read from the later diagnostic read.
- Dataset replacement tests now assert that `retrain()` does not call the output
  refresh, and that its populated replacement stream gains no hyperparameter
  diagnostic columns. Passive retraining retains its existing predict/plot path.
- Validation: all 313 active tests pass; `git diff --check` is clean. No references
  to the removed method remain in active `pse`, `tests`, or README code/text.
  ROADMAP production files are unchanged. No live broker or hardware was tested.
  The other review recommendations remain unimplemented.

## Latest cleanup: hardware readiness inside start preparation (2026-12-19)

- At the user's request, folded `prepare_start_hardware()` into `prepare_start()`
  and removed the former method. `gp_hardware_initialization()` remains the
  subclass hardware hook. The hardware-readiness guard still calls it only when
  `_hardware_prepared` is False and sets readiness only after success, before
  invoking virtual `initialize()`. Hardware failure retains the existing failure
  status/False return and skips model initialization; successful preparation ends
  ready without launching a loop. Other production methods are unchanged.
- Updated passive inheritance assertions to cover `prepare_start()` and the
  hardware hook. Added a direct preparation regression in GP and grid modes:
  failed hardware leaves readiness unset and skips the model, retry succeeds,
  and repeated preparation retains the model without calling hardware again.
  Existing factory tests retain subclass ordering, cleanup on model errors,
  prepared-run reuse, pause/resume, and passive startup coverage.
- Validation: all 314 active tests pass; `git diff --check` is clean. No references
  to `prepare_start_hardware` remain in active `pse`, `tests`, or README code/text.
  ROADMAP production files are unchanged. No live broker or hardware was tested.
  External subclasses overriding the removed wrapper must use the retained
  hardware hook (or override `prepare_start()` for lifecycle orchestration).

## Latest cleanup: remove unused asynchronous training (2026-12-19)

- At the user's request, removed `Gp.gpcam_train_async()`, an unused leftover
  from an older implementation. It had no repository callers or tests. Making
  asynchronous training usable would require broader structural changes; that
  work is outside the current scope. No replacement API was introduced.
- Other production methods and tests are unchanged from the preceding cleanup.
  Validation: all 314 active tests pass; `git diff --check` is clean. No
  `gpcam_train_async` or `train_async` references remain in active `pse`, `tests`,
  `README.md`, or `README_MSG.md`. No live broker or hardware was tested.

## Latest cleanup: inline passive real-observation guard (2026-12-19)

- At the user's request, folded `PSEPointService._gp_has_data()` into its sole
  caller, `_phantom_tell()`. Removed the helper and directly return when
  `gpCAMstream` is empty. The guard still depends on real observations, not
  pending work or the configured initial-data quota. Sequential posterior-mean
  placeholder insertion is unchanged. Updated `_phantom_tell()` documentation
  to describe the guard and match the established parameter/return format.
- Existing tests cover data-free placeholder suppression, pending restoration
  without real data, and sequential posterior recalculation with real data;
  no new tests were needed for this fold. Other production methods are unchanged.
- Validation: all 314 active tests pass; `git diff --check` is clean. No references
  to `_gp_has_data` remain in active `pse`, `tests`, or README code/text. No live
  broker or hardware was tested.

## Latest fix: core restart below the initial-data quota (2026-12-19)

- The user identified premature phantom prediction during core file restart.
  `Gp.initialize()` now restores pending placeholders only when completed real
  observations meet `gpcam_init_dataset_size` and at least one real observation
  exists. Pending registrations/labels, scheduled-iteration accounting, saved
  observations, restart keep/drop semantics, and initialization idempotence remain.
  Below quota, model initialization tells only real data and makes no predictions.
  Once the quota is met, the existing core acquisition transition refreshes real
  data, restores pending placeholders, trains, predicts, and sets readiness.
- Added a real-file restart regression for pending-only and one-result-below-quota
  cases, plus an empty dataset with a zero initial quota. It checks no posterior
  mean/covariance, placeholder insertion, prediction, or training; random initial
  suggestions when applicable; retained IDs/labels/counts and snapshot bytes;
  real-only model data; and repeated initialization without replacement.
- Updated earlier recovery expectations for below-quota model data. Tests whose
  purpose is positive placeholder restoration/retry now explicitly meet the
  initial quota, including HTTP keep/drop recovery. README and initialize()
  documentation describe the new boundary.
- Scope is core initialization only. Passive ROADMAP still overrides initialize()
  and restores phantoms whenever real data exist, including below quota in other
  service paths. The user has raised that policy for discussion, but this request
  authorized fixing core restart first; no ROADMAP production changes were made
  for this fix. Shared low-level placeholder helper behavior is unchanged.
- Validation: all 315 active tests pass; `git diff --check` is clean. No live
  broker or physical hardware was tested.

## Latest fix: passive phantom initial-data threshold (2026-12-19)

- At the user's request, `_phantom_tell()` now returns unless at least one real
  observation exists and completed observations meet `gpcam_init_dataset_size`.
  This single guard governs all six passive call sites: initialize/restart,
  request, result submission, cancellation, replay, and dataset replacement.
  Pending counts and `gp_iteration` never satisfy the threshold. Sequential
  restoration at/above quota, locking, registration, and training order remain.
- Added a code comment attributed to **Frank**, as requested, explaining that
  random initial suggestions already exclude pending positions directly and
  early posterior predictions add computation/failure paths without aiding
  selection. Zero quota still requires a real observation for phantoms.
- Added threshold-boundary coverage (empty with zero/nonzero quota, below/at/above
  quota, and nonempty with zero quota) and a real-file service regression covering
  below-quota restart, initial request, idempotent replay, cancellation, and
  replacement without placeholder or posterior mean/covariance calls. Pending
  identities and saved snapshots remain intact.
- Updated result-submission tests to skip early phantoms and verify restoration
  when the second result meets the threshold. Updated empty-replacement/late-result
  expectations and explicitly configured quota in positive restart/sequential
  restoration fixtures. Core/passive README documentation reflects the shared
  threshold; older entries describing different initial thresholds are historical.
- Validation: all 317 active tests pass; `git diff --check` is clean. No live
  broker or hardware was tested. Core production code is unchanged by this fix.
  Zero-quota training/acquisition behavior outside phantom insertion is unchanged;
  core and passive callers retain their distinct training/readiness orchestration.

## Proposed next implementation: shared acquisition readiness (2026-12-19)

The user requested an implementation plan, not implementation yet. The intended
direction is to move readiness ownership into `gpcam_ask_points()` and
`gpcam_record_observation()`, supported by shared readiness/transition helpers,
and remove duplicate orchestration from the core scheduler and passive service.

Planning constraints identified during code review:

- Distinguish enough real data (nonempty and initial quota met) from successful
  acquisition preparation/training. Keep a success marker tied to the current
  model; a count-only predicate cannot represent a failed transition. Readiness
  queries should be side-effect free; preparation is an explicit shared operation.
- Recording the threshold-crossing result should prepare acquisition; asking
  must also handle eligible but unprepared restart/replacement models, without
  silently using an untrained model or reverting to random indefinitely.
- Shared preparation must define real-data refresh, pending restoration, global
  training/prediction order and success/failure semantics. Exclude the newly
  completed result from pending restoration: core currently completes its trial
  after recording, while passive submission completes it before recording.
- Ordinary trained-model data refreshes must retain the established phase;
  full reconstruction, empty data, and dataset replacement invalidate readiness.
  Retained-object resume preserves it. Recovery/replay/cancellation/retrain paths
  must use consistent invalidation and preparation rules.
- Core queue deferral and passive per-result updates remain distinct caller
  policies unless separately changed. Preserve training cadence, batch versus
  sequential phantoms, exception/persistence ownership, and lack of duplicate
  transition/cadence training. Expensive work may be explicitly deferred by core
  processing; the recorder must not inspect a queue itself.
- Ask is currently documented as read-only; lazy preparation would change that
  contract and must be documented and tested. It still must not register,
  dispatch, advance counters/cursors, or persist. Lifecycle pause/cancel/capacity/
  total-budget controls stay with schedulers rather than the readiness predicate.
- Regression plan: direct point-service calls without the core loop; below/at/
  above quota; zero-quota empty data; eligible restart/replacement asks; failed
  training retry without duplicate observations/placeholders; queued core results;
  pause/resume; passive lock and error handling; and replacement falling below
  quota. Update both READMEs, method docs, and handover alongside implementation.

No production or test changes were made for this planning review. The latest
runtime validation remains the preceding 317-test passing suite.

## Context to read next

- [README.md](README.md): current core APIs, installation, persistence, and GUI.
- [pse/roadmap/README.md](pse/roadmap/README.md): actual broker payloads and legacy
  integration. Broker configure uses `parameter_space`; HTTP startup uses
  `exp_par`. Results use `value`, not `result`; in-flight restoration is per trial.
- [README_MSG.md](README_MSG.md): historical migration proposals, explicitly
  marked historical. Do not implement its old broker/hardware plans as current
  requirements.

Resume by checking git status, the current-state section, and the user's next
request. Historical deferred issues remain deferred unless explicitly requested.
