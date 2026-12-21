# PhaseSpaceExplorer agent handover

Updated: 2026-12-21. All repository paths below are relative to the project root.
Current baseline: commit `e89bf5b` (`splitting pse gpcam optimization loop into
separate functions that can be reused`). The earlier core/ROADMAP integration
and streamlined result submission described below are committed. The latest
request-point cleanup, core selection/reservation API, and cancellation/replay
persistence are in
the working tree. Preserve staged and
unstaged work. The `archive/` files remain untracked; preserve them and recheck
git status before making changes.

## Current state and continuation (2026-12-21)

- The user considers the current ROADMAP-to-core integration complete. Final
  cleanup/review is finished; do not start broader core or hardware lifecycle
  work without a new request. The latest entry records cleanup, a broker/HTTP
  replacement-status fix, final validation, and staging notes before GitHub push.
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
- Suggestions do not register trials, advance cursors/counters, dispatch, or
  persist. GP acquisition now lazily prepares eligible unready models, including
  pending restoration, training, and prediction. Shared observation recording
  retires completed identities and applies model updates unless explicitly
  deferred. Readiness is owned by the shared APIs, not the optimization loop.
  Queue deferral now depends solely on an optional has_pending_results callback
  in both paths; ROADMAP defaults to no callback and immediate updates.
  High-level GP submission now shares completed-plus-pending iteration accounting
  and records completed-observation progress before model updates in both paths.
  Both attempt all nondeferred updates, subject to the initial-data threshold,
  regardless of lifecycle flags/budget. Submission leaves lifecycle status
  unchanged; update_model_per_result has been removed. Dispatch lifecycle and
  budget controls remain with the scheduler.
- Shared high-level `Gp.submit_result()` now owns result acceptance, progress,
  numerical updates, ordered completed/pending saves, and plotting. GP and grid
  share one progress call after recording/retirement and one ordered save stage;
  GP model/outputs precede saves, and grid plotting follows them. Core worker
  processors delegate with complete records. ROADMAP retains a locking/logging
  adapter, using shared delayed retirement/error outcomes and core unknown-ID
  warnings; training
  cadence remains a policy hook and broker-facing logging remains in ROADMAP.
  Core request_point(), cancel_trial(), and notify_in_flight() own their pending
  persistence. Cancellation/replay save only after successful refresh, preserving
  failure boundaries. Explicit dataset replacement and finalization persistence
  remain with their existing callers.
- Core submission now returns `(accepted, issue)` with a structured SubmissionIssue
  code/original exception, rather than invoking inherited error-logging handlers.
  GP update issues return after observation/pending saves; core processors raise
  the original error and ROADMAP logs it, retaining its public None return.
  Ordinary grid nonmatches return accepted=False with an issue, retain pending
  trials, and skip progress/saves/plots. gridsearch_nearest_indices() returns
  None for no match; malformed positions/configuration still raise through both
  submission and selection. Nonmatch issues carry no exception; core grid
  processors and ROADMAP each log one warning and allow corrected submissions. raise_update_errors has been removed. Unknown/finished trial
  warnings now come once from pse.gp in both paths; warn_unknown_trial and the
  duplicate ROADMAP warning branch have been removed.
  Measurement stdout belongs to gridsearch_process_measurement(), before
  submission/lookup; both submission APIs are quiet and have no verbose flag.
  GP worker processing remains quiet. Logger/backend messages are unchanged.
- Core `Gp.request_point(bounds=None)` now selects and
  reserves one point, adds guarded GP phantoms, advances the grid cursor, and
  persists pending trials. It returns (trial_id, position), or None. ROADMAP
  wraps it with locking, configured bounds, parameter/context construction,
  and logging. ROADMAP constructs parameters after the saved reservation returns;
  parameter-construction failures retain pending work/cursor progress. No
  preparation callback remains. Context/uncertainty still follows saves.
  Active worker loops retain their own dispatch ordering and do not use it.
  Shared gpcam_posterior_variance() now owns marginal-variance queries for
  ROADMAP context and core prediction; callers retain readiness/error/noise policy.
- Passive `request_point()` returns `None` for an empty selection. The broker
  logs this normally and emits no suggestion, retry, or shutdown. Completion
  and temporary pending-work blocking remain indistinguishable at this API;
  structured outcomes and a broker protocol change are explicitly deferred.
  The proposed repeated-grid-suggestion flag was canceled and is not present.
- Progress semantics are now shared in core: completed GP observations and
  retained grid readings capped at miniter per cell. Incremental grid accounting
  remains deferred. Retaining ROADMAP's original pre-filter candidate set remains
  deferred, as do historical issues 3 (hardware lifecycle) and 6 (large grids).
  The subsequent grid-loop, initial-sampler, output-diagnostics, and hardware
  preparation cleanups are recorded below. Shared acquisition readiness is now implemented.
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
- The restored `pse/roadmap/GUI/` was reviewed on 2026-12-21. Monitor basics
  work. Backend launch, the missing-folder setup crash, and existing-service
  controls blocked by local setup, passive Resume-then-Run, variance_target
  editing, File System locking, and the monitor archive fallback path are fixed
  (see the GUI review and subsequent fixes below). Preserve the staged restoration
  and subsequent focused fixes. The final review's launch/control mismatch has
  now been addressed: all ROADMAP pages connect to one separately running
  BrokerGpServer using the shared GP server port setting (default 5025). The GUI
  no longer launches StandaloneGpServer. See the latest external-server entry.
- The shared idle acquisition editor now handles unsupported saved names without
  crashing: warn with the saved value, default to variance, and allow a supported
  choice through the normal save/startup flow. ROADMAP's registered variance_target
  option remains supported. Core File System now refreshes server status before
  checking its edit lock. Core idle setup now explicitly guards a missing/None
  pse_dir before directory widgets and saves. See the latest core GUI entries.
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

Latest validation on 2026-12-20 after shared result submission, scalar extraction,
structured outcomes, and explicit verbosity: **all 372 active tests passed**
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

## Latest implementation: shared acquisition readiness (2026-12-19)

- Implemented the user's approved plan. `gpcam_acquisition_eligible()` checks
  nonempty real data against the initial quota; `gpcam_is_acquisition_ready()`
  additionally checks model availability and successful preparation. Both are
  side-effect-free. The retained success flag is still invalidated by full model
  reconstruction/empty refresh/replacement, and retained across pause/resume.
- `gpcam_update_acquisition_model()` centralizes real-data refresh, pending restoration,
  training, prediction, and success marking. Preparation retries reconstruct from
  real data so pending placeholders cannot accumulate. Core restores in batches;
  passive restoration stays sequential through a class policy. Training/prediction
  failures leave readiness false. Preparation does not register, save, or advance
  counters; ordinary data refreshes retain the established acquisition phase.
- `gpcam_ask_points()` retains random initial sampling below quota, lazily prepares
  eligible unready models (including restart/replacement), and then calls gpCAM.
  Ready asks do not retrain. Empty zero-quota asks raise without model prediction.
  Ask is no longer strictly read-only; READMEs and method docs explain this.
- `gpcam_record_observation(result, defer_updates=False)` records real data,
  refreshes the model, retires the completed trial, then invokes the virtual
  `gpcam_update_after_observation()` policy hook. The completed point cannot be
  reintroduced as its own phantom. A post-record training failure must be retried
  via preparation/ask, not by appending the observation again.
- Core processing explicitly defers recording's model updates until bookkeeping
  and the queue callback have run. It retains global-interval deferral, saves for
  initial-phase results, deferred saves for already-acquiring results, and paused/
  cancelled/completed-run transition suppression. First eligible core updates
  globally train/predict without duplicate cadence training; established updates
  retain global/local cadence and output order. Removed `gpcam_initialized` from
  collector/processor APIs and removed readiness transition logic from the loop.
  The scheduler retains phase-based batch sizing and dispatch-local training; it
  returns to collection if a result arrives during a lazy preparation/ask.
- Passive submission records with updates deferred, then invokes the same hook
  under its existing status/try/except/save boundary. Its override keeps the
  existing per-result global/local choice (including a local threshold-crossing
  update when appropriate), sequential phantoms, and diagnostics/plot refresh.
  Retrain now uses shared preparation for global training/prediction and keeps
  its separate plot-only output path without adding diagnostics. Requests/context
  use shared readiness rather than duplicating threshold logic. Frank's threshold
  explanation remains next to the passive phantom guard.
- Added seven direct-service regressions covering threshold/cadence for both
  classes, lazy restart asks without registration/count changes, failed training
  retry without duplicate observations, ROADMAP save-on-error/recovery, deferred
  recording and pure queries, replacement below quota, and empty zero quota.
  Updated prior fixtures to represent an established model through object state
  instead of the removed phase argument. Existing queue/cadence/error tests pass.
- Validation: all 324 active tests pass in the phasespace environment;
  `git diff --check` is clean. Tests use real GP model updates with mocked training
  and external transport/hardware. No live broker or hardware was tested.

## Latest clarification: transition return and first outputs (2026-12-19)

- Added a comment explaining the early return in core
  `gpcam_update_after_observation()`: acquisition preparation has already restored
  pending placeholders, globally trained, and predicted, so falling through would
  repeat restoration/training. No runtime behavior changed.
- The user also asked whether the first transition should record diagnostics and
  plot. Recommendation: use `outputs=True` for the observation-driven transition
  to provide outputs for the newly ready model without another prediction/train.
  Keep lazy preparation from an ask prediction-only unless that contract is also
  intentionally changed. This output behavior change is not implemented yet.
- `git diff --check` passed. Tests were not rerun for this comment-only change;
  the previous validation remains 324 passing tests. Preserve the user's local
  method reordering in `pse/gp.py`.

## Latest implementation: batch restoration for both callers (2026-12-19)

- At the user's request, removed the `sequential` argument from
  `gpcam_update_acquisition_model()` and the `_gpcam_sequential_pending` class settings.
  Shared preparation always computes all pending means before one append.
  Passive initialization, cancellation, and replay also now restore in one batch.
  `_phantom_tell()` accepts a single point or batch, retains Frank's real-data
  threshold guard, and delegates shape normalization to the core helper.
  Training cadence, readiness, queue deferral, and output policies are unchanged.
- Updated pending/restoration tests for one posterior-mean evaluation and one
  phantom append, preserving registration/count differences. Added a real-gpCAM
  regression for both classes checking that stored phantom values equal means
  computed before any phantom is appended. Updated both READMEs and method docs.
- Correction to the preceding discussion: sequential and batch restoration are
  equivalent only with a fixed prior mean as well as fixed hyperparameters.
  The installed fvGP default mean uses the dataset average, including phantoms.
  A temporary numerical comparison with real observations 3 and 7 and pending
  points .1, .2, .6 found a maximum mean difference about .2893 at three probe
  points. Source inspection confirmed `_default_mean_function` uses mean(y_data).
  Therefore this is an intentional policy alignment that can change ROADMAP
  suggestions, not merely a performance change. The user was informed during
  implementation; no changes to backend mean functions were made.
- Validation: all 325 active tests pass; `git diff --check` is clean. No sequential
  restoration switch remains in active code. No live broker or hardware tested.
  Earlier entries describing sequential restoration are historical. Preserve
  the user's local method ordering and other work already in the working tree.

## Latest implementation: first observation-driven readiness outputs (2026-12-19)

- At the user's request, the first eligible core observation update now invokes
  `gpcam_update_acquisition_model(outputs=True, refresh_data=False)`: one global train,
  followed by prediction, last-row diagnostics, and plotting in that order. The
  early return still prevents duplicate restoration/training/output work.
  Passive observation updates already requested outputs and are unchanged.
- Lazy preparation during asks retains the default `outputs=False`, including
  retry after a failed observation-driven preparation. Core queue deferral,
  pause/completion transition suppression, and subsequent training cadence remain.
- Extended direct transition tests to assert prediction/plot/diagnostic presence
  for both classes and lazy restart asks to assert no plotting/new diagnostic
  columns. Added first-transition order/fresh-diagnostics coverage and a plot-error
  regression: readiness stays false, the observation remains recorded/retired,
  and a subsequent prediction-only ask can recover without duplicating it.
- Updated method documentation and README. Validation: all 327 active tests pass;
  `git diff --check` is clean. No live broker or hardware tested. Earlier entries
  describing prediction-only observation transitions are superseded by this change.

## Latest cleanup: unified core observation-update preparation (2026-12-19)

- At the user's request, `gpcam_update_after_observation()` now selects the
  training method then calls `gpcam_update_acquisition_model()` once for both the
  first transition and established updates. First transition, due intervals,
  and remembered deferred work use global training; other updates use local.
  `outputs=True`, `force=True`, and `refresh_data=False` preserve one pending
  batch, one train, and prediction/diagnostics/plot order without a second real
  data reload. Removed the duplicate restoration/training/output path and its
  now-obsolete early-return comment. Lazy asks are unchanged.
- Preserved deferred-global failure semantics with an optional
  `clear_skipped_training=False` preparation argument. Established global updates
  request clearing immediately after successful training, before outputs; failed
  training retains the flag. First-transition updates clear after all outputs
  succeed, as before. Passive and lazy preparation leave that core flag alone.
- Added cadence coverage for transition/local/due-global/deferred-global cases,
  checking one preparation/phantom/train/prediction/plot pass, plus transition
  output-failure/retry flag coverage. Existing stage-failure and queue tests pass.
  Updated four stale test references to the user's local renamed
  `gpcam_phantom_tell()` (factory/resume, loop-control, and passive selection).
  Preserve that rename and the local method ordering; no compatibility alias
  was added for `gpcam_add_pending_observations()`.
- README and method documentation updated. Validation: all 329 active tests
  pass; `git diff --check` is clean. No live broker or hardware tested.

## Latest cleanup: inherited passive observation update (2026-12-19)

- At the user's request, removed the passive override of
  `gpcam_update_after_observation()`. Both classes now use the same implementation
  for eligibility, one preparation call, pending restoration, training, outputs,
  and readiness. A side-effect-free `gpcam_observation_training_policy(ready)`
  hook returns the training method and whether to manage core deferred-global state.
- Core's default hook retains global training for an unready model, due cadence,
  or remembered deferred work; otherwise local. Its deferred flag still clears
  at the same successful-training/output boundaries as before. The passive hook
  selects global only when count is divisible by `train_global_every or 1`, else
  local, regardless of readiness or core deferral. It neither reads nor clears
  `skipped_global_training`. Zero/None interval fallback is retained.
- Passive submission's lock, status transitions, try/except/finally, and save
  ordering remain unchanged. Model errors propagate through the shared update
  into that existing log-and-save boundary; direct core callers still propagate.
- Added inheritance/cadence coverage for first and established passive updates,
  local/global counts, zero/None intervals, and ignored/preserved core flags.
  Existing stage-failure, save-on-error, queue, and core cadence tests pass.
  Updated both READMEs and docstrings.
- Validation: all 330 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Older entries describing a passive override of
  the update operation are superseded by the narrower training-policy hook.

## Latest cleanup: acquisition-model update naming (2026-12-19)

- At the user's request, renamed the shared preparation helper to
  `gpcam_update_acquisition_model()`. Updated the definition, core observation
  update and lazy ask callers, passive retraining, mock targets/direct test calls,
  both READMEs, and handover references. No compatibility alias was added.
- Preserved arguments/defaults, idempotent reuse unless forced, readiness,
  training/output order, and failure behavior. Updated the docstring to describe
  ongoing updates as well as first preparation. Before this docstring change,
  reverse-renaming reproduced every changed file's task-start text exactly.
- Validation: all 330 active tests pass; `git diff --check` is clean. No old
  helper-name references remain in active code, tests, or documentation. No
  live broker or hardware tested. Existing unrelated working-tree edits remain.

## Latest cleanup: shared core phantom guard (2026-12-19)

- At the user's request, moved the passive wrapper's initial-data guard into
  `Gp.gpcam_phantom_tell()` and removed `PSEPointService._phantom_tell()`.
  All ROADMAP call sites now use the inherited core method. Preserved Frank's
  explanatory comment beside the guard, now in core. Phantom insertion requires
  nonempty real observations meeting `gpcam_init_dataset_size`; zero quota still
  requires one real observation. Pending counts and readiness flags do not bypass
  this rule. Batch shape normalization, variance, and model append remain unchanged.
- Direct core calls now also enforce the threshold, so positive-placeholder
  fixtures explicitly satisfy their quota. Shape/empty-input tests use eligible
  real streams, and expanded boundary tests exercise both classes, inherited
  method identity, and wrapper removal. Passive restart/replay/cancel tests now
  spy on the real guarded core operation and continue checking no posterior calls.
- Updated both READMEs and the core method docstring. No changes to training
  cadence, queue deferral, readiness, or error/persistence orchestration.
- Validation: all 330 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Historical wrapper references below/above are not
  current API instructions. Preserve the user's other local edits.

## Latest cleanup: initialize delegates phantom eligibility (2026-12-19)

- At the user's request, removed the repeated real-data/quota check from core
  `Gp.initialize()`. When pending trials exist, initialization passes their
  positions to `gpcam_phantom_tell()` and relies on its shared eligibility guard.
  Retained the pending-work check, initialization idempotence, scheduled-count
  bookkeeping, model construction, and pending snapshot finalization.
- Updated pending-only and real-file restart regressions to spy on the actual
  guarded helper. They assert one delegated batch across repeated initialize()
  calls while verifying no posterior/prediction/training or placeholder model
  data for insufficient observations, including empty zero-quota recovery.
  Existing eligible initialization and restoration/retry tests still pass.
- Validation: all 330 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. No change to the initial-data threshold or other
  production methods.

## Latest cleanup: initialize delegates empty pending batches (2026-12-19)

- At the user's request, removed core initialize()'s remaining pending-work
  check. GP initialization always passes the pending positions list, including
  an empty list, to `gpcam_phantom_tell()`. That helper remains responsible for
  initial-data eligibility and empty-input handling. Grid initialization and
  repeated-initialization guards, counters, and pending snapshot handling remain.
- Added an empty-pending initialization regression for both core and passive
  classes, covering empty real data with zero/nonzero quota and eligible real
  data. It verifies one delegated empty batch across repeated initialization,
  without posterior/tell/training calls or changes to registrations/data/counts.
- The full suite exposed stale test calls after the user's local rename from
  passive `retrain()` to `replace_data_and_retrain()`. Updated those test call
  sites in dataset, passive-selection, and registry tests, preserving the renamed
  implementation and broker dispatch. No production changes beyond initialize().
- Validation: all 331 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier entries retaining a pending-work check in
  initialize() are superseded by this cleanup.

## Latest cleanup: acquisition update delegates empty batches (2026-12-19)

- At the user's request, removed the `if points` check in
  `gpcam_update_acquisition_model()`. Eligible updates always delegate the filtered
  pending positions, including an empty list, to `gpcam_phantom_tell()`. Its shared
  empty-input guard avoids phantom posterior/tell work. Eligibility and ready-model
  reuse guards, observation filtering, training cadence, and output behavior remain.
- Added a regression for core and passive instances, with/without real-data
  refresh and with prediction-only/full outputs. It checks exactly one empty-batch
  delegation and training/prediction pass, no phantom mean/append, unchanged
  registrations/data/counts, and idempotent reuse on a second update call.
- Validation: all 332 active tests pass; `git diff --check` is clean. No other
  production methods changed; no live broker or hardware tested.

## Latest cleanup: observation update delegates eligibility (2026-12-19)

- At the user's request, removed the eligibility check from
  `gpcam_update_after_observation()`. It now delegates unconditionally with
  `method=None, outputs=True, force=True, refresh_data=False` and still returns
  None. Eligibility, policy selection, training, and deferred-flag bookkeeping
  now reside in `gpcam_update_acquisition_model()`.
- `method=None` selects `gpcam_observation_training_policy()` only after the
  eligibility and idempotent-reuse checks. Explicit methods/default global retain
  their existing behavior for lazy asks/retraining. This avoids evaluating modulo
  cadence or clearing deferred flags when the model is ineligible. Core first-
  transition versus established-update flag timing remains unchanged; passive
  cadence still ignores/preserves the core flag. Training/output error paths and
  queue deferral remain covered by the existing regressions.
- Updated cadence delegation expectations and added a regression for both
  classes with empty zero/nonzero quota and below-quota real data. It verifies
  delegation with no policy/model/phantom/training/output work, preserving pending
  IDs, real data, iteration count, model identity, and flags even with stale
  readiness and a zero training interval. Updated method docs and README.
- Validation: all 333 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier descriptions of eligibility/cadence selection
  in the observation wrapper are superseded by this shared-helper delegation.

## Latest cleanup: fold observation-update wrapper into callers (2026-12-19)

- At the user's request, removed `Gp.gpcam_update_after_observation()`. Its three
  production call sites (direct observation recording, deferred core processing,
  and passive submission) now call `gpcam_update_acquisition_model()` directly
  with `method=None, outputs=True, force=True, refresh_data=False`. Caller return
  behavior is unchanged; the model helper's boolean is not returned by recording
  or submission. No compatibility wrapper was retained.
- Kept core deferral/interruption/budget gates and ROADMAP's existing
  status/try/except/finally/save boundary in place. Shared eligibility, cadence
  selection, deferred-flag handling, and training/output order remain unchanged.
  Explicit-method lazy asks and dataset retraining are unchanged.
- Updated tests to invoke the model helper with the observation-policy arguments,
  assert the removed wrapper is absent, and check ineligible helper calls return
  False. Existing direct recording, core queue/cadence, and passive save-on-error
  regressions continue exercising the real caller paths. Updated method docs
  and both READMEs to describe direct model updates instead of the wrapper.
- Validation: all 333 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Historical references to the removed method are
  superseded by this entry; preserve the user's other working-tree edits.

## Latest cleanup: passive submission delegates update eligibility (2026-12-19)

- At the user's request, removed the eligibility check from passive GP
  `submit_result()`. After recording, it always invokes the shared acquisition
  updater with the same observation-policy arguments inside the existing
  training/output exception boundary. The helper determines whether work is needed.
- Preserved error logging, progress, real-observation/pending saves, and running
  status after successful eligible updates or caught update failures. When the
  helper returns False for insufficient data, finally restores the prior status
  instead of inadvertently changing a paused/ineligible service to running.
  Locking, trial completion, and the grid path remain unchanged.
- Added below-quota running/paused submission coverage for unconditional
  delegation, no cadence/phantom/training/output calls, no failure logging, both
  saves, retained pending identity, real-only model data, and preserved status,
  pause state, and deferred-global flag. Existing eligible cadence and all
  training/output-error save-on-error regressions still pass. Updated docstring.
- Validation: all 334 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve the user's other local working-tree edits.

## Latest cleanup: passive replacement delegates update eligibility (2026-12-19)

- At the user's request, removed the eligibility check from
  `PSEPointService.replace_data_and_retrain()`. After replacing real data and
  restoring pending registrations, always call the shared updater with
  `force=True, refresh_data=False`, retaining default global training and
  prediction-only outputs. Plot only when that call returns True, so ineligible
  replacements still perform no plotting or diagnostics.
- Kept the grid no-op guard, lock, dataset-reload failure propagation, pending
  identity retention, training/output exception logging, and save order. As in
  submit_result(), False restores the prior status; successful updates or caught
  model/output failures retain the existing running status outcome.
- Expanded small/empty replacement tests for running and paused services. They
  assert unconditional delegation, preserved status/pause, no failure logging,
  no training/prediction/plotting, retained pending trials and real observations,
  and both saves. Existing eligible global-training/order, error-at-each-stage,
  grid no-op, reload-failure, and late-result regressions pass. Updated docstring.
- Validation: all 334 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. No other production methods changed in this task.

## Latest review: simplifying passive dataset replacement (2026-12-19)

The user requested analysis of `replace_data_and_retrain()`. No implementation
changes were made; findings are recommendations, not approved changes:

- Remove the redundant pending-registry copy/reassignment. Core
  `gpcam_replace_dataset()` and its model refresh do not modify `_in_flight`, and
  the service lock already excludes concurrent service operations. The snapshot
  currently replaces the live dictionary after success; it is not rollback for
  replacement errors. Logging can use len(self._in_flight). Add registry identity
  checks across nonempty/empty replacements and failures if implemented.
- `force=True` is redundant under the current replacement contract: replacement
  unconditionally invalidates `_acquisition_ready`, so the normal updater cannot
  take its already-ready shortcut. Removing that argument preserves required
  global training. Keep `refresh_data=False` to avoid reloading real data twice.
- Retain the explicit plot step for behavior-preserving cleanup. Using
  `outputs=True` would also record diagnostics, which replacement deliberately
  omits; it would additionally leave readiness false on plot failure, whereas
  the current separate plot runs after readiness has been established. This
  unification requires a separately agreed behavior change.
- Locking, grid no-op, status restoration, exception logging, and write ordering
  remain adapter responsibilities. Dataset replacement errors currently propagate
  outside the training/output catch and are not rolled back; preserve this boundary.
  Core already owns all numerical replacement/update operations, so a new core
  wrapper around those two calls offers little benefit. Combining duplicated
  service status/error orchestration with submit_result would be a distinct
  adapter refactor complicated by the different output policies.

Recommendation: remove the registry snapshot and optionally redundant force
argument first; defer output-policy unification. Static code/test review only;
tests were not rerun. Last runtime validation remains 334 passing tests.

## Latest cleanup: remove redundant replacement state handling (2026-12-19)

- At the user's request, removed the `_in_flight` copy/reassignment from
  passive `replace_data_and_retrain()`. Core replacement already leaves pending
  registrations intact under the service lock. The original registry dictionary
  and its PendingTrial records now retain their identity; logging uses the live
  registry count.
- Removed redundant `force=True` from the subsequent model-update call. Dataset
  replacement invalidates readiness, so the normal updater still restores pending
  phantoms, globally trains, and predicts. Kept `refresh_data=False`, the separate
  conditional plot call (no added diagnostics), status restoration, error boundary,
  and persistence order unchanged.
- Extended eligible replacement tests to begin with acquisition readiness true,
  assert the update call omits force, confirm global training still occurs once,
  and verify registry/record identity. Small/empty and running/paused replacement
  tests also check live registry identity, as do training/output and reload-error
  regressions. Existing no-op, no-extra-reload, plot-order, and save tests pass.
- Validation: all 334 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. The preceding review's first two recommendations
  are complete; output-policy unification remains unimplemented.

## Latest review: moving trial cancellation into core (2026-12-19)

The user asked whether passive `cancel_trial()` belongs in core. Review only;
no implementation changes were made.

- The domain operation is reusable: retire the registered identity, refresh real
  GP data to remove its phantom, and restore remaining pending placeholders via
  the shared guarded batch helper. Grid cancellation only retires the identity.
  Unknown/finished IDs remain idempotent no-ops; no observations are recorded.
- Recommended split: a core cancel operation returns the retired record or a
  success indicator; the passive wrapper retains its lock, logs, and pending
  snapshot save. Keep `complete_trial()` as the lower-level identity-only helper.
- Do not implement cancellation via `gpcam_update_acquisition_model()`: that would
  add training/prediction/output work that cancellation currently does not perform.
  The current cancel docstring is misleading: it does refresh GP data, but does
  not retrain or update prediction/plot outputs.
- Address iteration accounting explicitly: model refresh resets `gp_iteration`
  to completed observations, while the core scheduler counts pending work too.
  Blindly moving the passive body would lose that pending count in core. Agree
  whether cancelled dispatches consume the total trial budget before wiring the
  new API into active scheduling; passive counters have no scheduling role.
- Cancellation retires a registration, not a physical experiment or worker thread.
  Late results are ignored once retired. Do not introduce active worker/hardware
  cancellation under this extraction; ownership/joining remains deferred issue 3.
- Suggested tests: unknown/repeated IDs; same-position trials; GP/grid behavior;
  removal of only the cancelled phantom; threshold/empty-data guards; remaining
  pending accounting; unchanged training/readiness behavior; late results; and
  passive locking/persistence/error propagation.

Last runtime validation remains 334 passing tests; no suite rerun for this review.

## Latest implementation: core logical trial cancellation (2026-12-19)

- At the user's request, added `Gp.cancel_trial(trial_id)`, returning the retired
  PendingTrial or None for unknown/finished IDs. It uses complete_trial(), refreshes
  existing GP model data, and restores remaining pending phantoms through the
  guarded batch helper. Grid cancellation only retires the registration and leaves
  observations/counts/cursor untouched. Before model initialization, GP cancellation
  retires/counts without constructing a model. It neither trains nor refreshes
  prediction/plot outputs, and preserves current hyperparameters/readiness where
  the ordinary real-data refresh does so.
- User decision: cancelled trials do not consume the budget. After GP cancellation,
  `gp_iteration` is real observation count plus remaining pending registrations,
  including when refresh raises. Unknown/repeated cancellations change nothing.
  Late results are ignored through existing registered-ID checks. Worker threads,
  physical experiments, and hardware lifecycle are unchanged; cancellation is a
  logical registry/model operation, with synchronization owned by callers.
- Passive cancel_trial() remains a lock/log/save adapter around super().cancel_trial().
  Unknown IDs log and do not save; successful cancellations save the pending
  snapshot. Model/save errors propagate without rollback, retaining the previous
  ordering (retirement precedes model refresh; model failure skips the save).
  Core cancellation does not persist or change overall pause/cancel lifecycle flags.
- Added seven regressions covering same-position independent trials, model/registry
  identity and hyperparameters, below-quota/empty-zero-quota guards, grid cells and
  cursor, cancellation before initialization, passive lock/log/persistence ordering,
  model-error accounting/propagation, and replacement dispatch within the total
  budget while a late cancelled result is ignored. Existing broker tests pass.
- Updated core/passive READMEs, docstrings, and handover. Validation: all 341 active
  tests pass; `git diff --check` is clean. Tests use real GP data updates with
  mocked training/dispatch; no live broker or physical hardware was tested.

## Latest implementation: core pending-trial replay (2026-12-19)

- At the user's request, added `Gp.notify_in_flight(trial_id, params)`. Core maps
  optimized parameter names to a position, delegates validation/idempotence to
  register_trial(), refreshes existing GP data, and restores remaining eligible
  phantoms in a batch. Matching replay preserves the PendingTrial object and label;
  conflicts, missing/nonfinite coordinates, observed IDs, and retired IDs reject.
- GP accounting becomes completed observations plus pending registrations after
  success or a model-refresh error. Replay does not double-count; a raw object can
  register/count without constructing a model, then initialize normally. Grid
  observations/counts/cursor and incidental GP counter remain unchanged. No asking,
  training, prediction/plot outputs, persistence, or worker/hardware operation is
  introduced into the core method. Callers own synchronization and saves.
- ROADMAP retains its thin notify wrapper: acquire the service lock, call super(),
  log success, and save the pending snapshot, including idempotent replay. Errors
  propagate with the original order: registration can remain after model failure,
  and that failure skips logging/saving. A matching replay can retry the refresh.
- Added seven regressions for real-model replay/phantom deduplication and preserved
  hyperparameters/readiness; replay before initialization; empty/below-quota guards;
  GP/grid accounting; malformed/conflicting/finished identity rejection; passive
  lock/log/save order; and model-error registration/accounting with idempotent retry.
  Existing broker/restart/replay tests also pass.
- Updated core/passive READMEs, method docs, and handover. Validation: all 348 active
  tests pass; `git diff --check` is clean. No live broker or physical hardware
  tested. Preserve all other working-tree changes and method ordering.

## Latest review: shared progress recording (2026-12-19)

The user asked whether passive submit_result() can record progress more efficiently
through core. Analysis only; no implementation changes were made.

- GP progress is already O(1): completed stream length / gpcam_iterations. Passive
  clamps at 100% and protects a zero target; core currently does neither. Sharing
  calculation/formatting is chiefly consistency and code simplification.
- Passive grid progress scans the entire results array for populated cells on
  every result (O(grid size)); it ignores miniter. Core grid progress uses the
  completed cell's flattened traversal index, which is not completion fraction
  under prioritized/repeated grid scheduling and may move backwards.
- Agree on grid meaning before sharing semantics, as previously deferred. Choices:
  populated-cell coverage (existing passive behavior), fraction of cells satisfying
  miniter, or fraction of required retained readings (capped per cell at miniter).
  The last option exposes repeat progress; pending work still controls actual
  optimizer completion independently of a displayed percentage.
- A small core progress helper called at existing caller update points can share
  calculation/status formatting without moving queue/error/save timing. Moving
  updates directly into numerical recorders would also change when status is
  visible relative to training/errors, and should be intentional.
- Removing the grid scan requires incremental accounting updated by the core
  grid observation aggregator and initialized from fresh/loaded grids. A helper
  that simply rescans only moves work; it does not reduce its complexity. Account
  for aggregation rejection/replacement and legacy restored counts if this is
  implemented; do not base completion on dispatched or pending counts.

Suggested sequence: agree on metric, introduce shared core progress recording,
then optimize grid accounting if warranted. Last runtime validation remains 348
passing tests; this review did not rerun the suite.

## Latest implementation: shared progress recording (2026-12-19)

- The user agreed progress semantics and authorized shared core recording, with
  update timing preserved and incremental optimization deferred. Added
  `Gp.record_progress()`: GP uses real observation count / gpcam_iterations;
  grid sums retained n_iter capped per populated cell at miniter and divides by
  total required readings. Missing results contribute zero. Percentages are
  formatted to two decimals and clamped to 0–100. Safe nonpositive-target fallback
  uses a denominator/required-per-cell minimum of one; pending work is excluded.
- Replaced all four caller calculations at their original points: core GP after
  recording/bookkeeping and before queue deferral/training; core grid after
  aggregation/retirement and before saves/plot; passive GP after its training/error
  boundary and before saves; passive grid after aggregation/retirement and before
  saves/plot. No automatic progress updates were added to low-level numerical
  recorders, initialization, dataset replacement, cancellation, or replay.
- Grid recording scans arrays without a cache. Passive grid logging now reports
  the recorded progress instead of rescanning for a separate populated-cell count.
  Progress does not determine lifecycle completion; 100% with pending work still
  requires result handling. GP count lookup remains O(1).
- Updated old traversal-index grid progress assertions to retained-reading
  fractions. Added six shared-metric regressions covering both classes, capped
  counts, pending exclusion, GP zero-target handling, missing grid values, direct
  array changes/no incremental state, loaded counts, training-error timing,
  aggregation-before-save/plot timing, and rejected/duplicate result handling.
  Existing core queue/cadence and passive error/save tests also pass.
- Updated both READMEs and method docs. Validation: all 354 active tests pass;
  `git diff --check` is clean. No live broker or physical hardware tested. The
  earlier progress-semantics discussion and historical traversal/population-only
  metrics are superseded; incremental accounting remains unimplemented.

## Latest architecture review: core-owned persistence and plots (2026-12-19)

The user asked whether core point-service operations can autonomously persist
completed/pending changes and plot, reducing passive and loop orchestration.
Analysis only; no implementation was authorized or performed in this review.

- Direction is sound at high-level operation boundaries (request/reservation,
  submit result, replacement, cancellation, replay, explicit flush/finalization).
  Do not add automatic writes to register_trial()/complete_trial()/grid aggregation
  individually: these are intermediate parts of larger operations. Worker-start
  failure rolls registration back, so saving immediately in register_trial() could
  persist an unowned trial. Completion must be saved with accepted observations.
- Core already does most result I/O in gpcam_process_measurement() and
  gridsearch_process_measurement(), outside the optimization loops. Remaining loop
  concerns include pending-file deletion, and GP post-dispatch phantom/local train;
  work_on_iteration() saves pending state after successful worker start.
- Current policies to preserve/explicitly decide: core GP acquiring collectors
  defer model/output/persistence while more results await (initial results save
  individually); passive submissions update/save per result. Core first transition
  is global; passive cadence can be local. Core GP dispatch trains locally after
  phantom insertion; passive point requests do not. Core lifecycle/budget gates
  suppress initial acquisition transitions; passive experiments are externally driven.
- GP update outputs precede observation/pending saves; core training/output errors
  propagate before those saves, whereas passive catches them and saves accepted
  data. Both grid result paths save observations then pending state before plotting.
  Passive replacement predicts/plots without diagnostics, then saves (including
  caught model/output failures). Broker finalization saves then plots explicitly.
  Numeric recording/reload errors are outside passive training-error catches.
- Pending-only request/cancel/replay changes normally save pending files without
  plotting. Lazy asks may train/predict but do not register/save/plot. Duplicate
  unknown results do not flush. Rejected grid readings still retire pending work
  and currently save/plot. Invalid grid coordinates propagate in core, while
  passive submission retires/logs and saves without a recorded cell update.
- Recommended migration: shared high-level core result submission/flush using
  existing numerical helpers and policy hooks; thin queue collectors and ROADMAP
  adapters; then shared request/reservation, cancellation/replay persistence and
  finalization. Preserve observed/measured coordinates in core result entries.
  Keep locks/broker context/logging in adapters and worker ownership in the active
  dispatcher. Core must remain independent of ROADMAP. Defer batch flushes under
  explicit caller policy and flush only coherent operation state.
- Centralizing without changing timing/errors is feasible via policy hooks;
  uniform immediate durable saves even after model/output failures would be a
  separately agreed change from current strict core behavior. "Plot on every
  mutation" is not appropriate: pending phantoms/registration do not currently
  refresh output buffers, and extra prediction/training changes performance/cadence.
  Optional dirty tracking/coalescing is a later optimization, not required for the
  first extraction. This is not a background-thread/hardware lifecycle redesign.

No tests rerun for this review; last runtime validation remains 354 passing tests.

## Latest implementation: shared core result submission (2026-12-20)

- Implemented the user's first authorized migration step from the architecture
  review. Added `Gp.submit_result(trial_id, value, variance=None, *, result=None,
  has_pending_results=None)`. Core owns acceptance, trial retirement, real-data
  recording, progress, model updates, observation/pending persistence, and plotting.
  Positional submissions construct a record from requested coordinates/labels and
  retain the service variance fallback. `result=entry` preserves measured positions,
  worker labels, values/variance representations, and metadata. A mismatched entry
  identity fails before retirement. Return True means a registered submission was
  processed (possibly deferred or a rejected grid reading); False means unknown ID.
- Core gpcam_process_measurement() and gridsearch_process_measurement() are now
  thin adapters to the submission operation and still return None. Queue collectors
  retain their APIs and supply the original callback. Core result-first scheduling,
  cadence, initial-phase lifecycle/budget gates, and pending-file cleanup are unchanged.
- `_external_result_submission=False` selects the default core workflow; the
  passive service sets True for its existing externally driven policy. This keeps
  early retirement, status handling, per-result model updates, and later progress
  recording distinct from active core queue deferral/bookkeeping. The model-training
  policy hook remains unchanged, preserving passive local/global choices and its
  independence from core skipped-global state.
- ROADMAP submit_result() now holds the lock, calls super(), and logs unknown or
  successful results. Its existing positional API/None return remain; optional
  worker-record/callback keywords support inherited processors. Error-logging hooks
  `_handle_result_model_error()` and `_handle_result_grid_error()` keep the logger
  in ROADMAP while shared submission owns continuation and persistence.
- Preserved exact policy boundaries: core GP update/output errors propagate before
  saves; passive GP catches/logs them with traceback and then records progress and
  saves. Numeric recording/aggregation and save errors propagate without rollback.
  Both grid paths save observations then pending state before plotting; core grid
  lookup errors preserve the pending trial and propagate, while passive lookup
  errors retire/log/save without updating a cell. Core GP progress precedes queue
  deferral/training; passive GP progress follows the update/error boundary. Matching
  initial-result saves and acquiring-queue deferral behavior remain unchanged.
- Added nine regressions for direct core submission and real persistence/order,
  unknown IDs, worker metadata/measured-coordinate preservation, direct queue
  deferral/cadence, passive lock coverage through core I/O, off-grid retirement
  differences, numerical-record failure boundaries, plot failures across both
  optimizers/classes, save failures outside model-error handling, and mismatched
  worker IDs. All 354 task-start tests continue to pass without test rewrites.
- Updated both READMEs and method docs. Validation: all 363 active tests pass in
  the phasespace environment; `git diff --check` is clean. Model data/persistence
  use installed dependencies; training/dispatch/transports are mocked where needed.
  No live broker, Protocol Studio, or hardware was tested.
- Scope remains shared result submission only. Request/dispatch/cancel/replay
  pending-only saves, dataset replacement's separate output policy, loop empty-file
  cleanup, and broker finalization are unchanged for later migration decisions.

## Latest cleanup: common submission scalar extraction (2026-12-20)

- At the user's request, unified grid value/variance extraction in
  `Gp.submit_result()` using np.asarray(...).item() before branching for core-only
  diagnostic printing. Both policies accept Python scalars, NumPy scalars, and
  one-element arrays (including multidimensional arrays with one element).
  Empty/multi-element input raises ValueError before aggregation/saves.
- Positional variance extraction and GP value-to-float conversion now also
  explicitly extract scalars, avoiding implicit NumPy array conversion before the
  grid path is reached. Full GP worker records still preserve their representations.
  ROADMAP's success log extracts a scalar from the accepted value so its numeric
  log format works with the supported array inputs; unknown IDs still return/log
  before conversion. Log messages/order remain the same for scalar submissions.
- Added three regressions: mixed value/variance representations through positional
  and full-record grid submissions in both classes (including deprecation warnings
  treated as errors); malformed cardinality with no saves/plots and existing core
  versus passive retirement; and positional GP scalar/array pairs. Real aggregation
  and saved values are verified. Existing cadence, queue, and stage-error tests pass.
- Updated method docs and README. Validation: all 366 active tests pass;
  `git diff --check` is clean. No live broker or hardware tested. Training cadence,
  result timing, defaults, and persistence/error orchestration are unchanged.

## Latest design discussion: submission outcomes and verbosity (2026-12-20)

The user proposed replacing the two result-error logging hooks with a second
submit_result() return value describing failure, and adding verbose for stdout.
Discussion only; no implementation changes were requested/performed yet.

- Direction is reasonable: return `(accepted, issue)` so adapters interpret/log
  outcomes without error-handler inheritance. Preserve the distinction between
  accepted observation/trial retirement and model-update success: a passive GP
  training failure can leave accepted, saved data; an unmatched passive grid
  position retires/saves pending state without a cell update. Unknown ID is not
  accepted. Clean/deferred submissions have no failure issue.
- Recommend an issue with a stable reason code and original exception (where
  applicable), not only text, so traceback-aware adapter logging remains possible
  after core returns. Keep current propagation for numeric recording/save errors
  and strict core update/grid errors unless explicitly changing that policy.
- Logging timing cannot be identical with return values alone: passive currently
  logs caught model/grid errors before saves via hooks. A caller interpreting a
  returned issue logs after saves. If a save subsequently fails, no tuple returns;
  preserve the earlier issue through exception chaining/structured exception context
  rather than silently losing it. This behavior choice must be explicit.
- verbose should control ordinary stdout independently of submission policy and
  logger messages. Suggested default False; core worker adapters can explicitly
  pass True to preserve current grid measurement printing, while ROADMAP stays
  quiet by default. The external policy flag still governs retirement, queue,
  status, progress, and continuation differences; verbosity does not replace it.

No tests rerun for this discussion. Last runtime validation remains 366 passing tests.

## Latest implementation: submission issues and explicit verbosity (2026-12-20)

- Implemented the user's approved design. Core submit_result() now returns
  `(accepted, issue)` on normal returns. Added frozen `SubmissionIssue(code, error)`
  in pse.gp, with optional original exception/traceback. Codes: unknown_trial
  (accepted False), invalid_grid_position and model_update_failed (accepted True
  under external policy), and grid_reading_rejected (accepted True; aggregation
  rejected the value but pending retirement/save still occur). Clean or queue-
  deferred submissions return `(True, None)`. Callers must unpack, not truth-test
  the nonempty tuple. Acceptance is distinct from successful training/retention.
- Removed _handle_result_model_error() and _handle_result_grid_error() from both
  classes. External model/lookup catches now retain an issue and continue the
  existing progress/save/plot path. ROADMAP unpacks core's return, logs issues
  after persistence, preserves model traceback with explicit exc_info, then logs
  success for accepted registrations as before. Unknown-ID logging and the
  passive public None return remain. User explicitly accepted the logging-order
  change; no new broker payload/topic/acknowledgment was introduced.
- Strict core model/lookup exceptions, numeric recording/aggregation failures,
  and save failures still propagate. If a caught external issue is followed by
  another failure in progress recording, saving, or grid plotting, raise the later
  error from the original issue exception. No tuple returns when an exception
  propagates. This preserves original model/lookup details even when saving fails
  before ROADMAP can inspect/log the returned issue.
- Added `verbose=False` to core and passive submission. It controls only normal
  grid stdout printing, not logs/backend warnings or continuation policy. Core
  gpcam/grid worker processors explicitly pass True to retain prior grid output;
  direct calls and passive submissions are quiet by default. The external policy
  flag remains for retirement, queue, status, progress, and error-continuation
  differences, with no control over ordinary measurement printing.
- Updated previous return-value tests to check tuples and removed obsolete hook
  mocks. Added six regressions for caught update issues/original tracebacks and
  saved data, invalid-grid/rejected-reading codes, subsequent-error exception
  chains, post-save passive logging under lock, verbosity independent of policy,
  and worker-adapter printing. Existing cadence/queue/scalar/error/save-order
  regressions pass. Updated both READMEs and method docs.
- Validation: all 372 active tests pass; `git diff --check` is clean. No live
  broker, Protocol Studio, or hardware tested. Older bool-return/hook descriptions
  are historical; preserve other staged/unstaged work and local method ordering.

## Latest implementation: explicit submission policies (2026-12-20)

- Removed `_external_result_submission` from Gp and PSEPointService. Core
  submit_result() now accepts independent keyword policies with core defaults:
  retire_before_recording=False, update_model_per_result=False,
  raise_update_errors=True, warn_unknown_trial=True. ROADMAP explicitly passes
  True/True/False/False respectively under its existing lock and retains logging.
  Core worker processors use the defaults and keep verbose=True. Direct core
  calls can choose policies without changing object/class state.
- update_model_per_result preserves the complete existing per-result update mode:
  no queue callback or pending-count addition, model updates regardless of
  lifecycle/budget gates (still guarded by the initial-data threshold), temporary
  retraining status, previous status if ineligible or running after an attempt,
  then progress. Default collector mode retains progress before training, queue
  deferral/skipped-global accounting, scheduled count, lifecycle/budget gating,
  and no status changes. Both modes share the model-update call/error boundary.
- Retirement timing, model/output/grid-position error propagation, and unknown-ID
  warnings are independent arguments. Numerical recording/aggregation and later
  save errors still propagate; caught issues remain chained to subsequent errors.
  Training cadence hooks and GP output/save versus grid save/plot order remain.
- Updated both READMEs/method docs and replaced test fixture flag mutation with
  explicit call arguments. Added four regressions exercising independent grid
  retirement/error combinations, model errors in both update modes, per-result
  threshold/status/progress/queue/count behavior, and per-call unknown-ID warnings.
  Adapter regression verifies the four explicit ROADMAP choices.
- Validation: all 376 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier flag descriptions above are historical.

## Latest implementation: shared delayed retirement (2026-12-20)

- Removed retire_before_recording from core submit_result() and the ROADMAP
  call. Both now use delayed retirement: grid retires after aggregation or a
  handled lookup error; GP's existing recorder retires after appending and
  refreshing model data. Training, outputs, progress, and persistence timing,
  queue deferral, cadence, and other explicit error/status/warning policies remain.
- ROADMAP conversion/recording failures now retain the pending trial and do not
  add its ID to finished trials. Corrected submissions can reuse the ID when
  recording has not partially changed data. Caught invalid-grid-position issues
  and rejected grid readings still retire/save; strict lookup errors keep pending.
  Later model/plot/save errors still occur after retirement, preventing duplicate
  observations from resubmission.
- Partial GP recording recovery is explicitly deferred: appending can succeed
  before model-data refresh fails, leaving the observation and pending trial.
  No rollback or automatic duplicate/retry recovery was added.
- Updated retirement assertions, explicit adapter-argument checks, lookup/error
  regression, both READMEs, and method docs. Added tests of corrected submissions
  after conversion errors across both callers, optimizers, and numeric fields,
  and pending retention after grid aggregation failures. Existing GP recording
  failure and malformed-grid-result tests now require delayed retirement for both.
- Validation: all 378 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Previous retirement-flag entries are historical.

## Latest implementation: shared submission bookkeeping (2026-12-20)

- Gp.submit_result() now sets gp_iteration to real observations plus remaining
  pending registrations and calls record_progress() immediately afterward, before
  queue checks or model updates, for both core and ROADMAP update modes.
  Progress still counts completed observations only. Unrelated initialization,
  low-level recorders, and dataset replacement behavior remain unchanged.
- update_model_per_result now controls only queue deferral, first-preparation
  lifecycle/budget gates, and retraining/running status management. Training
  cadence hooks, skipped-global accounting, queue save deferral, readiness guards,
  strict/caught error policies, and output/save order remain unchanged.
- ROADMAP's progress is now current during training and after training failure.
  If progress recording itself fails, neither path attempts model updates or
  saves or changes status; the recorded observation/trial retirement remain.
  A GP progress error no longer chains a training error because training has not
  run. Grid progress error chaining is unchanged (lookup occurs earlier).
- Updated legacy ROADMAP count/timing expectations, per-result status/queue tests,
  failure-chain coverage, method docs, and both READMEs. Added shared accounting/
  progress ordering checks with zero/multiple pending trials above/below quota
  and a progress-failure regression for both callers. Model-error tests cover
  current count/progress with strict/caught errors in both update modes.
- Validation: all 380 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Previous count/progress policy entries are historical.
  Partial GP recording recovery remains deferred.

## Latest implementation: callback-controlled queue deferral (2026-12-20)

- Moved the GP queue-deferral branch outside update_model_per_result. The
  has_pending_results callback now controls deferral in either update mode;
  None/False means no deferral. It is still checked only for acquisition-eligible
  real data, after recording/accounting/progress. Submission never reads a queue.
- True defers model updates; previously ready models also return before saves,
  while an unready threshold-crossing result still saves observations/pending work.
  Due global intervals on ready queued results retain skipped-global tracking.
  Existing cadence hooks remain: core uses deferred-global state, ROADMAP retains
  its modulo-based cadence and leaves that state untouched when training resumes.
- update_model_per_result now controls only initial-preparation lifecycle/budget
  gates and retraining/running status management. Deferral changes no status.
  Other readiness, retirement, exception/logging, bookkeeping, and save/plot policies
  remain unchanged. ROADMAP forwards explicit callbacks under its lock; ordinary
  broker submissions supply none and retain immediate per-result processing.
- Updated method docs, both READMEs, adapter callback assertions, and old queue-
  policy comments/tests. Added regressions for both update modes with established
  readiness or a first threshold crossing, deferred save/status behavior and
  resumed core global training, plus opt-in ROADMAP deferral with its unchanged
  local cadence on drain and no implicit queue inspection.
- Validation: all 382 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier flag-controlled queue descriptions are
  historical. Partial GP recording recovery remains deferred.

## Latest implementation: shared model-preparation policy (2026-12-20)

- Removed core's first-preparation pause/cancellation/measurement-abort and total-
  observation-budget gates from submit_result(). Both paths now attempt every
  nondeferred model update; gpcam_update_acquisition_model() still enforces the
  nonempty initial-data threshold. Final threshold-crossing observations can now
  train and produce diagnostics/plots even when no further acquisition is needed.
- Queue callback deferral and its save behavior/skipped-global bookkeeping remain.
  update_model_per_result now controls only status: True uses retraining then
  previous status if ineligible or running after an attempt; False leaves status
  unchanged. Kept its current name for this focused change. Training cadence,
  shared bookkeeping, strict/caught errors, retirement, and save/plot order remain.
- No scheduling lifecycle or budget controls changed: pause drains pending results
  without dispatch, cancellation/abort exit the loop, and dispatch remains capped
  by total budget. If a result is submitted explicitly during those conditions,
  model maintenance still proceeds. Partial GP recording recovery stays deferred.
- Updated method/scheduler docs and both READMEs. Added a two-caller matrix across
  pause/cancel/abort/budget, below-quota/eligible data, and deferred/nondeferred
  results, verifying readiness, cadence, outputs, status, unchanged flags, progress,
  and saves. Added scheduler coverage for first preparation at the total budget,
  with no extra dispatch or acquisition ask. Updated cancellation-budget regression
  to expect global training on its final threshold-crossing replacement result.
- Validation: all 384 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier first-preparation guard descriptions are
  historical; preserve other staged/unstaged work and untracked archive files.

## Latest implementation: submission preserves lifecycle status (2026-12-20)

- Removed update_model_per_result from Gp.submit_result() and the ROADMAP call.
  Submission no longer changes lifecycle status, temporarily or after an update,
  including caught/raised model failures. It does not require an existing status
  key or insert one. Lifecycle changes made during training remain intact.
- Added the requested ROADMAP implementation comment: ordinary submissions no
  longer report retraining or overwrite paused/stopping/failure states with
  running. Explicit replace_data_and_retrain() behavior and status transitions
  are unchanged; only its obsolete "Match submit_result" comment was clarified.
- Queue callback deferral, initial-data guards, training cadence, iteration and
  progress accounting, error policies/logging, retirement, diagnostics/plots, and
  save ordering are unchanged. Model updates remain independent of lifecycle
  flags/budget; scheduler controls are unchanged. Partial GP recording recovery
  remains deferred.
- Removed obsolete flag arguments from tests and updated during/after-training
  status expectations. Queue/global-cadence regression now varies lifecycle
  status instead of the removed flag. Added status-preservation coverage for
  both callers with absent/ready/paused/stopping/idle/failure status, successful,
  below-quota, queued, model-error, and save-error outcomes, plus a regression
  where lifecycle changes to stopping during training. Updated both READMEs
  and method docs; existing explicit dataset-retraining tests still pass.
- Validation: all 386 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier submission-status/flag descriptions above
  are historical; preserve unrelated staged/unstaged work and archive files.

## Latest implementation: shared submission error outcomes (2026-12-20)

- Removed raise_update_errors from Gp.submit_result() and ROADMAP calls.
  GP model preparation/restoration/training/prediction/diagnostic/plot exceptions
  consistently become model_update_failed issues. Save the recorded observation
  and remaining pending state before returning (True, issue), in both paths.
  Direct core callers must inspect issues; core worker processors now raise the
  original issue.error after saves, preserving exception identity/traceback.
  ROADMAP retains locking/logging and public None return. Inherited processors
  tolerate the adapter's None outcome because it already owns issue handling.
- Invalid grid positions consistently return (False, invalid_grid_position issue)
  before aggregation, retirement, progress, saves, or plotting. Retain the same
  pending registration/ID for corrected submissions. Core grid processors raise
  the original lookup error; ROADMAP logs the grid-position warning without
  also logging unknown-ID or success. This deliberately replaces ROADMAP's old
  retirement/discard behavior. Rejected grid readings still retire/save and return
  grid_reading_rejected; issues without exceptions are not raised by processors.
- Conversion, numerical recording/aggregation, progress, persistence, and grid
  plotting errors still propagate. Save failure after a caught GP update error
  raises the later error from the original issue exception. Grid lookup errors
  no longer reach output stages, so their old later-output chaining tests were
  replaced with no-side-effect/retained-pending and corrected-result coverage.
- Lifecycle status, queue deferral, cadence, readiness, shared accounting/progress,
  normal output/save order, and explicit replace_data_and_retrain() remain
  unchanged. Partial GP recording recovery stays deferred.
- Updated prior flag/error/save assertions, diagnostics/progress tests, method
  docs, and both READMEs. Added processor regressions across phantom restoration,
  training, prediction, and plotting errors, verifying saved real/pending data,
  original traceback/identity, core raises versus ROADMAP logs; added grid processor
  retention/no-write coverage. Direct-grid corrected submissions reuse the same ID.
- Validation: all 388 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Older strict-before-save/invalid-grid-retirement
  descriptions above are historical; preserve unrelated staged/unstaged work.

## Latest implementation: shared unknown-trial warning (2026-12-20)

- Removed warn_unknown_trial from Gp.submit_result() and the ROADMAP call, and
  removed ROADMAP's duplicate unknown_trial warning branch. Core now always
  emits one warning through pse.gp: "Ignoring result for unknown or finished
  trial %s." ROADMAP uses that same logger/message under its existing lock.
  verbose still controls only ordinary stdout, not warning emission.
- Unknown/finished IDs still return (False, SubmissionIssue('unknown_trial'))
  from core before conversion, worker-ID validation, recording, progress,
  saves, plots, or training. ROADMAP retains public None and emits no success
  log for ignored results. Model/grid-issue and normal result logging remain
  with ROADMAP. Other submission/error/lifecycle/cadence policies are unchanged.
- Replaced the per-call warning-switch test with both-caller/both-optimizer
  coverage for unknown and finished IDs, asserting exactly one core warning,
  no duplicate adapter warning/success/stdout, unchanged pending/finished/control
  state, and no processing/output side effects even with malformed values and
  mismatched worker metadata. Updated adapter forwarding and replay/duplicate
  logger expectations, method docs, and both READMEs.
- Validation: all 388 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier warning-switch descriptions above are
  historical. Partial GP recording recovery remains deferred.

## Latest implementation: worker-owned measurement stdout (2026-12-20)

- Removed verbose from Gp.submit_result() and the ROADMAP adapter, all forwarding,
  and GP/grid processor calls. Submission itself no longer prints measurement
  details. Moved the existing grid print statements into
  gridsearch_process_measurement(), before submission/lookup, retaining scalar
  formatting and the existing newlines even if later lookup/output/save fails.
  GP processing had no measurement print and remains quiet.
- The grid processor prints only registered trials after extracting one scalar
  from both value and variance. Unknown/finished IDs skip printing and flow to
  core's shared warning/outcome; malformed scalar inputs raise before printing
  or processing and retain pending work. Scalar extraction in submission remains
  for direct callers; the processor's extraction is for console formatting.
- ROADMAP ordinary submissions remain quiet and keep locking/logging/public None.
  Logger/backend output, shared submission outcomes, exception/save policies,
  cadence, queue deferral, lifecycle status, and replace_data_and_retrain() remain
  unchanged. Inherited grid processors retain their console output.
- Updated method docs, both READMEs, and old verbosity tests. Regressions now
  cover quiet direct submissions for both optimizers/callers, exact grid stdout
  present before submission with one-element array scalars, no verbosity kwargs
  forwarded, quiet GP processing, and no grid stdout/output writes for unknown
  or malformed measurements. Partial GP recording recovery remains deferred.
- Validation: all 390 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier verbose-flag descriptions are historical.

## Latest implementation: common progress and save stages (2026-12-20)

- Simplified Gp.submit_result() into optimizer-specific recording/retirement,
  shared record_progress(), GP-only queue/update handling, shared ordered
  results_io()/trials_in_flight_save_to_file(), and grid-only plotting afterward.
  No helper methods or new policy flags were introduced.
- Order is unchanged: GP records/retires and counts pending work, records progress,
  checks queue deferral, trains/predicts/records diagnostics/plots, then saves
  observations and pending trials. Grid aggregates/retires, records progress,
  saves observations/pending state, then plots. Rejected grid readings still
  follow the shared progress/save/plot path; invalid positions and unknown IDs
  return before it. Ready queued GP results still skip updates/saves, while
  unready threshold-crossing queued results still save individually.
- Narrowed the outer GP exception boundary to the common save stage: only saves
  can fail after a caught model-update issue. Save failures still chain that
  original issue exception; progress/queue/numerical/grid-plot failures propagate
  as before. Core raises versus ROADMAP logging, readiness, cadence, status,
  stdout, locking, and explicit dataset replacement are unchanged.
- Added a full progress/train/predict/plot/observation-save/pending-save order
  regression for both callers, GP, grid, and rejected grid readings. Expanded
  the progress-failure regression to both optimizers/callers, verifying that
  retirement/recording remain but no update/save/plot follows. Existing queue,
  invalid-position, model-issue, save-error-chain, and diagnostics tests pass.
  Updated method docs and both READMEs. Partial GP recording recovery stays deferred.
- Validation: all 391 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve unrelated staged/unstaged work and archive.

## Latest implementation: explicit grid nonmatch result (2026-12-20)

- gridsearch_nearest_indices() now returns None for out-of-tolerance coordinates
  or nonexact singleton-axis coordinates. Matching still returns the index tuple
  (including valid zero indices), with unchanged inclusive/local-spacing/tie/
  descending-axis behavior. Malformed/nonfinite positions, invalid tolerances,
  and invalid/empty/nonfinite/duplicate axes still raise. All axes are validated
  even if an earlier coordinate does not match, avoiding hidden configuration errors.
- Updated both production callers to test `is None` instead of catching ValueError.
  ask_points() skips unmatched pending positions when reserving cells; these
  registrations still prevent completion. Invalid pending positions/grid config
  now propagate instead of silently being skipped. submit_result() returns the
  existing unaccepted invalid_grid_position issue for None, retaining pending
  work and skipping progress/saves/plots; its ValueError is constructed for core
  processors to raise. Malformed inputs/configuration now propagate directly,
  including through ROADMAP, instead of being converted into no-match warnings.
- Core processor raise/ROADMAP no-match logging, corrected submission reuse,
  retirement, cadence, queue deferral, shared progress/saves, and output order
  are unchanged. Partial GP recording recovery remains deferred.
- Updated ordinary-miss tests across tolerance boundaries, zero tolerance,
  nonuniform/endpoint/fine/singleton grids to expect None, and adjusted the
  processor nonmatch stub. Added validation-after-earlier-nonmatch coverage and
  both-caller integration tests for no cell reservation/completion blocking and
  validation propagation through selection, direct submission, and worker
  processing, retaining trials without writes. Updated method docs and both READMEs.
- Validation: all 394 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Previous exception-for-no-match descriptions are
  historical; preserve unrelated staged/unstaged work and archive files.

## Latest implementation: warn on ordinary grid nonmatches (2026-12-20)

- submit_result() now returns (False, SubmissionIssue('invalid_grid_position'))
  for matcher None, without constructing a synthetic ValueError. issue.error
  is None. It still retains pending identity, skips aggregation/retirement/
  progress/saves/plots, and leaves direct callers to inspect the returned issue.
- Core gridsearch_process_measurement() now logs one pse.gp warning for the
  nonmatch, including measured position, and returns normally. ROADMAP keeps
  its existing one-warning behavior; inherited processors do not duplicate it
  because its submission adapter already owns issue logging. No unknown-ID or
  success log accompanies a nonmatch. Genuine malformed-position/grid-config
  exceptions still raise directly through both paths. Other returned exceptions
  remain raised by core processors; GP update-error handling is unchanged.
- Updated issue.error assertions and processor/collector expectations from raises
  to one warning without saves/retirement. Both-caller regression checks exactly
  one warning from the appropriate logger and then successfully processes a
  corrected measurement with the same trial ID. Existing malformed-input/
  invalid-configuration propagation tests remain passing. Updated method docs,
  both READMEs, and current-state notes. Partial GP recording recovery is deferred.
- Validation: all 394 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier synthetic-exception/raise-on-nonmatch
  descriptions above are historical; preserve unrelated work and archive files.

## Latest clarification: preserve saves after model-update failure (2026-12-20)

- Kept the exception handler around gpcam_update_acquisition_model() in
  submit_result(). Added a comment explaining that retaining the error allows
  observations and pending trials to be saved before the caller raises or logs
  it. The user explicitly confirmed this exception-handling policy.
- Comment/documentation-only change; runtime behavior is unchanged. Tests were
  not rerun. Last runtime validation remains 394 passing active tests;
  `git diff --check` is clean.

## Final review: streamlined result submission (2026-12-20)

- Reviewed the live submit_result() implementation, both core worker processors,
  ROADMAP adapter, and recording/readiness/training helpers. No new defects or
  further implementation changes identified. Preserved the user's local method
  ordering and other staged/unstaged changes.
- Verified early rejection/retained pending work, shared progress and ordered
  saves, GP-versus-grid plotting order, queue deferral and training cadence,
  model-error reporting after persistence, save-error exception chaining,
  warning ownership, lifecycle-status preservation, and caller synchronization.
- Full active unittest suite rerun: all 394 tests pass. `git diff --check` is
  clean. No live broker or hardware tested. Partial GP recording recovery remains
  the explicitly deferred limitation; submission is not transactional.

## Latest implementation: request-point phantom guard delegation (2026-12-20)

- PSEPointService.request_point() now calls gpcam_phantom_tell(next_point) for
  every nonempty GP suggestion, relying on the core helper's nonempty real-data/
  initial-quota guard instead of repeating gpcam_is_acquisition_ready() first.
  The readiness/model guard around uncertainty prediction is unchanged.
- Initial requests still perform no phantom prediction/tell or uncertainty
  prediction. Eligible acquisition requests keep selection, phantom, registration,
  persistence, and uncertainty order. Bounds, locking, errors, cursor behavior,
  logging, and public results are unchanged; no other methods were modified.
- Updated restart/replay guard-call expectations and added empty/below-quota
  initial-request coverage, verifying helper delegation without posterior calls,
  optimizer tells, or training, with pending registration/persistence intact.
  Existing acquisition ordering/context and empty-selection tests still pass.
- Validation: all 395 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Refreshed the baseline above to the user's new
  commit e89bf5b; preserve untracked archive files. Partial GP recording recovery
  and broader request-point/core reservation consolidation remain deferred.

## Latest implementation: core point selection and reservation (2026-12-21)

- Added Gp.request_point(bounds=None, *, prepare_point=None), returning
  (trial_id, position) or None. It requires an existing GP optimizer, asks once,
  copies the first position, calls the guarded GP phantom helper, performs
  optional caller preparation, registers the trial, advances the grid cursor
  once, and saves pending work. No worker dispatch, lifecycle/budget gating,
  gp_iteration change, or status change was added. Core has no ROADMAP imports.
- ROADMAP delegates to core under its existing lock, retains configured
  continuous bounds, and builds parameters through prepare_point(position).
  This callback preserves the original conversion timing: after phantom tell,
  before registration/cursor/save. Its return is ignored. Context (including
  guarded best-effort uncertainty) and logging remain in ROADMAP after saves;
  public return stays (trial_id, parameters, pse_context). Initialization error
  wording remains class-specific; configured bounds and discrete precedence remain.
- Empty selections still skip preparation/reservation/persistence and return None.
  Exceptions still propagate without rollback: parameter/registration failure
  can leave a phantom but no committed trial/cursor/save, while save failure
  retains registration/cursor. Uncertainty remains after phantom insertion.
  Core optimization loops retain their queue checks, worker-start, training,
  cursor, and persistence order; they do not adopt this request API automatically.
- Added tests/test_request_point.py covering direct grid reservation/persistence,
  detached returned position, initial GP guard behavior, lazy acquisition
  preparation and new phantom, bounds, empty selections, preparation/registration
  failure, retained reservation on save failure, and initialization rejection.
  ROADMAP tests verify core delegation under lock, conversion failure before
  commit, and exact ask/phantom/parameter/register/save/uncertainty order. Existing
  locking/concurrent requests, cadence, empty-selection, restart, and broker
  payload regressions pass. Updated method docs and both READMEs.
- Validation: all 404 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve earlier uncommitted phantom-guard work,
  user changes, and untracked archive. Partial GP recording recovery and broker
  structured blocked/complete outcomes remain deferred.

## Latest cleanup: parameter mapping after reservation (2026-12-21)

- Removed prepare_point from Gp.request_point(), its callback invocation, and
  ROADMAP's nested preparation function. ROADMAP now builds its parameter
  dictionary directly after core returns the registered/persisted reservation.
  This changed failure order was explicitly accepted by the user.
- Request order is selection, guarded phantom, registration, grid cursor advance,
  pending save, then ROADMAP parameters, context/uncertainty, and logging. If
  parameter construction fails, pending registration and its snapshot remain;
  grid cursor progress remains committed and no successful response is returned.
  Core reservation errors/save failures, locking, bounds, initial-data guard,
  training, uncertainty guard, empty-selection behavior, and payloads are unchanged.
- Updated core tests to remove preparation-callback cases while retaining empty-
  selection/registration-failure coverage. ROADMAP tests assert the bounds-only
  core call, revised exact operation order, and both GP/grid conversion failures
  after saving, with preserved pending snapshots/cursor and no uncertainty/success
  log. Updated method docs, both READMEs, and current-state notes.
- Validation: all 404 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier callback/order descriptions are historical.
  Preserve the previously staged request tests, unrelated work, and archive.

## Latest implementation: shared posterior-variance query (2026-12-21)

- Added Gp.gpcam_posterior_variance(points, add_noise=None) for the actual shared
  calculation: marginal variances, not a full covariance matrix. Normalize one
  position or a batch with np.atleast_2d, call optimizer.posterior_covariance()
  with variance_only=True, and return v(x) unchanged in shape/type. None omits
  add_noise to retain the backend default; explicit bools are forwarded.
- PSEPointService.request_point() delegates its covariance query to this helper,
  retaining the acquisition-readiness/model guard, scalar conversion, best-effort
  error-to-None handling, locking, and position after phantom/registration/save/
  parameters. Core gpcam_prediction() also uses it with add_noise=False; sparse
  sampling, variance interpolation/reordering, mean, and mutual information remain.
- The helper does not prepare/train, change acquisition readiness, record outputs,
  persist, or swallow exceptions. Callers own data/model readiness, synchronization,
  and failure handling. Standalone acquisition functions receive a GPOptimizer
  rather than Gp and remain unchanged. No request or submission policies changed.
- Added tests/test_posterior_variance.py for single/batch queries, preserved backend
  output/noise defaults/overrides, propagated exceptions without lifecycle/output
  changes, and core prediction delegation with correct sampled variance ordering.
  ROADMAP tests assert helper delegation/noise omission and unchanged operation
  order, no helper calls during initial sampling, and best-effort helper failure
  after reservation persistence. Updated both READMEs and method docs.
- Validation: all 408 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve previously staged tests and other work;
  partial GP recording recovery remains deferred.

## Latest cleanup: uncertainty guard delegates optimizer initialization (2026-12-21)

- Removed ROADMAP request_point()'s redundant my_ae presence check around
  uncertainty prediction. Gp.request_point() already rejects an uninitialized
  GP before selection/reservation. Kept the GP-mode and acquisition-readiness
  checks, best-effort variance-error handling, and uncertainty calculation order.
- Strengthened the uninitialized-service regression to verify rejection before
  ask, phantom insertion, registration, pending saving, or variance querying,
  with no pending/cursor changes. Existing below-quota/no-prediction, ready-query,
  saved-reservation/error-fallback, and ordering tests remain passing.
- Validation: all 408 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Other request/submission behavior is unchanged.

## Latest cleanup: uncertainty uses the shared readiness guard (2026-12-21)

- Removed the redundant optimizer == 'gpcam' condition around ROADMAP request
  uncertainty. gpcam_is_acquisition_ready() already requires GP mode through
  gpcam_acquisition_eligible(), in addition to optimizer presence, sufficient
  real data, and successful preparation. This is now the sole uncertainty guard.
  The optimizer check for training_set_size remains because that field uses a
  different policy (real GP count versus zero for grid).
- Added a grid-request regression with retained optimizer/data/readiness state,
  verifying that the shared guard still blocks variance prediction while grid
  registration, cursor advancement, persistence, and context remain correct.
  Initial-data guards, ready GP prediction, exception fallback, and ordering
  regressions continue to pass; other behavior is unchanged.
- Validation: all 409 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve unrelated changes and archive files.

## Latest cleanup: direct optimizer access for request context (2026-12-21)

- Removed ROADMAP request_point()'s local optimizer/getattr fallback. n_training
  now uses self.optimizer directly: completed real GP observations for gpcam,
  zero for grid. Construction/core selection already require that attribute.
- Strengthened the acquisition-context regression with an existing pending trial:
  training_set_size remains two real observations despite two pending trials
  after reservation. Existing grid-with-retained-GP-data and initial-data context
  tests verify the other training-count cases. Other request behavior is unchanged.
- Validation: all 409 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve unrelated work and archive files.

## Latest cleanup: inline context training count (2026-12-21)

- Removed local n_training from ROADMAP request_point(); pse_context now computes
  training_set_size directly as the real GP observation count or zero for grid.
- Updated the uncertainty-failure regression to check the complete context,
  including the real observation count and None uncertainty. Existing initial,
  acquisition-with-pending, and grid context cases remain passing.
- Validation: all 409 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Other behavior and deferred work are unchanged.

## Latest fix: compatible submission variance default (2026-12-21)

- Fixed the override signature mismatch: PSEPointService.submit_result() now
  defaults variance to None, matching Gp.submit_result(). The override no longer
  requires an argument that base-class callers may omit. Keyword-only arguments,
  annotations, locking/logging, and the adapter's existing None return remain.
- Added a regression for two-argument passive submissions in both GP/grid modes,
  verifying the fallback variance in memory and saved observations, retirement,
  and the empty persisted pending snapshot. Updated method docs and ROADMAP README.
- Validation: all 410 active tests pass; `git diff --check` is clean. The IDE's
  inspection was not run directly. No live broker or hardware tested.

## Latest fix: compatible request signature with ROADMAP bounds (2026-12-21)

- PSEPointService.request_point() now accepts bounds=None like Gp.request_point(),
  positionally or by keyword. It deliberately ignores supplied bounds and keeps
  ROADMAP's configured continuous optimization bounds, discrete-candidate
  precedence, and None bounds forwarding for grid/discrete modes. The docstring
  explains this compatibility argument; locking, return/context, and errors remain.
- Added omitted/positional/keyword call coverage across continuous GP, discrete
  GP, and grid modes, verifying actual core forwarding, optimizer input sets,
  reservations, and unchanged public parameter dictionaries. Updated both READMEs.
- Validation: all 411 active tests pass; `git diff --check` is clean. IDE
  inspection was not run directly; no live broker or hardware tested.

## Latest typing fix: nullable discrete-candidate attribute (2026-12-21)

- Declared Gp.gp_discrete_points as list[np.ndarray] | None at class scope.
  This documents the inherited attribute's real contract and prevents inference
  solely from ROADMAP's list assignments from making its None comparison appear
  impossible. None still means continuous acquisition; a list means discrete
  candidates. No runtime assignments, branches, or bounds policy changed.
- Validation: all 411 active tests pass, including continuous/discrete/grid
  request bounds coverage; `git diff --check` is clean. No new tests were needed
  for the annotation-only change. IDE inspection was not available to run directly.

## Latest cleanup: direct acquisition-name context access (2026-12-21)

- ROADMAP request_point() now uses self._acq_func_name directly in pse_context,
  removing the getattr(..., 'unknown') fallback. Construction sets this attribute
  before resolving the acquisition callable; initialization also retains names
  supplied as strings. No acquisition selection or other request behavior changed.
- Added GP/grid request-context coverage for configured acquisition names,
  including an unregistered name that uses the existing callable fallback while
  preserving its original name in context. Updated the selection-test fixture
  to accept acquisition configuration.
- Validation: all 412 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Preserve staged tests, other work, and archive files.

## Latest implementation: core cancellation/replay persistence (2026-12-21)

- Moved pending-trial saving into Gp.cancel_trial() after successful retirement/
  model refresh/accounting, and Gp.notify_in_flight() after successful registration/
  refresh/accounting. Grid and pre-initialization calls save too. Cancellation
  writes empty snapshots when removing the last trial; unknown/finished IDs do
  not save. Idempotent matching replays refresh/save as ROADMAP previously did.
- Removed duplicate saves from both ROADMAP wrappers. They retain locking,
  unknown-cancellation debug logging, normal success messages, and public None
  returns. Replay success now logs after core's save (previously before saving),
  so save failures produce no success log. Cancellation logging timing is unchanged.
- Preserved failure boundaries: registration/validation/GP refresh/phantom errors
  propagate before saving. Cancellation retirement/replay registration remain in
  memory; GP counts are updated in the existing finally blocks. Save failures
  propagate after successful model work without rollback, with the atomic writer
  retaining the old snapshot on failure. Low-level register_trial()/complete_trial()
  remain free of persistence. Worker cancellation, training, predictions, status,
  cursor policy, explicit dataset replacement, and broker finalization are unchanged.
- Updated former core-no-save assertions, replay lock/save/log order, persisted
  matching-replay/label and grid/pre-initialization coverage. Added both-caller
  GP/grid cancellation snapshot/empty-schema checks and cancellation/replay
  regressions for refresh, phantom, and atomic replacement errors: old bytes
  unchanged, no early save/success log, registry/count retained, locks released;
  replay retries persist the same identity. Updated method docs and both READMEs.
- Validation: all 415 active tests pass; `git diff --check` is clean. No live
  broker or hardware tested. Earlier caller-owned cancellation/replay save
  descriptions are historical; preserve staged tests, other work, and archive.

## Review: restored ROADMAP Streamlit GUI (2026-12-21)

- User restored/staged pse/roadmap/GUI/main.py and its three pages. Tested rather
  than changing GUI behavior. Preserve those files and all earlier staged/unstaged
  work. No GUI/core implementation or test-suite source changed for this review.
- Ran 14 Streamlit 1.55.0 AppTest scenarios with real page/shared-component code,
  real BrokerGpServer Flask handlers, and synthetic core-produced GP/grid files.
  Broker startup/transport and persistent-user config saves were intercepted;
  only temporary review directories were written. No broker messages/hardware.
- Reproduced issues requiring follow-up:
  1. GUI/main.py:51 imports nonexistent pse.standalone_server. Its exact child
     command exits 1 with ModuleNotFoundError. The old server is now under
     pse.roadmap.standalone_server; decide intended active/passive entry point.
  2. Setup page:21 calls directory controls before folder setup; pse_dir=None
     causes the DataManager File Browser's None.exists AttributeError.
  3. Setup page:28–31 stops before run controls if no local parameter is selected;
     existing paused services then have no Stop/Resume controls.
  4. Setup page:40 reuses core controls. Against the passive BrokerGpServer,
     clearing Pause sends Resume (200), then unsupported Run (409), displaying
     a false restart error. Core active-mode Resume-then-Run remains intentional.
  5. The shared core acquisition editor excludes ROADMAP variance_target;
     a saved GP configuration with that valid name raises ValueError at
     pse/streamlit_components.py:646.
  6. File System page:8 lacks the core GUI idle guard. Running/paused project
     selectors remain enabled; an actual selection changes pse_dir and saves
     configuration while the service still owns its original storage.
  7. Monitor page:53 derives fallback archives from pse/roadmap/pse_runs rather
     than server-CWD pse_runs. Synthetic relocated-layout testing confirms
     that archives are missing until a live/last-known storage path is available.
- Working: idle File System rendering with configured temporary folders; GP/grid
  monitor status, current real/pending formats, physical grid coordinates/sigma,
  core-generated plot display, archive selection with known storage parent,
  and clean offline-server fallback. Existing core persistence/model refactors
  are compatible with monitor data consumption in these cases.
- Artifacts: harness /private/tmp/pse_roadmap_gui_review.py; page log
  /private/tmp/pse-roadmap-gui-review.log; detailed REVIEW.md and results.json at
  /private/tmp/pse-roadmap-gui-review-eos65wsv.
  Temporary artifacts may be cleaned later; findings above are the durable record.
- Validation: all 415 active unit tests pass; git diff --check is clean. Restored
  GUI failures are not covered by that existing suite. Socket binding is denied
  in the sandbox: AppTest stubbed landing-page port allocation, but executed its
  actual subprocess/import. No live network/browser, RabbitMQ, Protocol Studio,
  hardware, DataLad/GIN/SSH, or download-response integration was tested. Core
  lifecycle controls must not be changed to hide passive-GUI incompatibility.

## Latest fix: restored GUI launches the relocated backend (2026-12-21)

- Changed pse/roadmap/GUI/main.py's subprocess import from the removed
  pse.standalone_server to pse.roadmap.standalone_server, as requested.
  Interpreter selection, port forwarding, stdout/stderr, session state, and
  first-run-only process creation are unchanged. Other GUI review findings
  (setup, active/passive controls, acquisitions, storage locking, archives)
  remain intentionally unmodified.
- Added tests/test_roadmap_gui.py. The test executes the real landing script
  with lightweight Streamlit/config/socket/process substitutes, then executes
  its exact generated command against the real relocated StandaloneGpServer.
  Only serving HTTP is intercepted: module import, server construction/routes,
  integer port forwarding, retained process handle, socket cleanup, and no
  duplicate backend on a page rerun are verified. No optional Streamlit or
  DataManager dependency is needed by these launch regression tests.
- Validation: all 417 active tests pass; `git diff --check` is clean. Actual
  HTTP socket serving/browser/broker/hardware were not exercised. Preserve
  staged restored GUI files, earlier work, and untracked archive files.

## Latest GUI fixes: startup-only setup and existing-service controls (2026-12-21)

- The ROADMAP setup page now reads job status after the monitor poll and applies
  folder/directory requirements and parameter selection only while idle. Running,
  paused, ready, or failed service views call the existing run_control() with
  kwargs=None, skipping local setup, parameter validation, and config persistence.
  Stop/Resume no longer depend on local selected parameters, folders, or cfg.
- Preserved the earlier missing-folder fix: idle/unconfigured views show the
  monitor and File System guidance, stopping before directory/parameter widgets
  or end-of-script saves can dereference pse_dir=None. Configured idle startup
  retains its original setup/parameter-validation/control/save behavior.
- Other GUI issues remain unchanged: shared core controls still send Run after
  passive Resume (409), variance_target is absent from the core editor, File
  System editing remains unlocked while active, and monitor fallback archives
  use the old relative root. No shared control/server APIs were changed.
- Added page regressions for existing statuses with absent/empty/unselected local
  parameters and missing configuration/folders, monitor-updated lifecycle state,
  and idle validation remaining enforced. Existing missing-folder and configured
  page ordering tests pass. Full active suite: 422 tests pass; git diff --check clean.
- Real Streamlit AppTest plus BrokerGpServer Flask-handler smoke checks passed
  four Stop/Resume cases with absent or unselected local parameters and no cfg/
  folder setup. Stop returned 200 and cleared the service; Resume returned 200
  and unpaused it. The known extra Run 409 was explicitly verified unchanged.
  No startup/configuration writes were issued. Broker startup/transport was
  disabled; no live network/browser/RabbitMQ/hardware/DataLad/GIN tested.
  Smoke harness/log: /private/tmp/pse_roadmap_existing_controls_smoke.py and
  /private/tmp/pse-roadmap-existing-controls-apptest.log. Earlier missing-folder
  AppTest log: /private/tmp/pse-roadmap-setup-apptest.log.

## Latest GUI fix: passive ROADMAP resume without Run (2026-12-21)

- Added pse/roadmap/streamlit_components.py with a focused run_control() adapter
  for paused services. It uses the shared stop_pse()/resume_pse() HTTP helpers,
  but a successful Resume only sets pending PSE resume and reruns for monitor
  reconciliation; no /run_pse or local optimizer launch follows. Failed Resume
  retains paused status, resets the pause-toggle key, and permits retry or Stop.
  Paused Stop preserves prior success/failure state handling.
- ROADMAP's setup page now calls that adapter. Other lifecycle states/startup
  settings delegate to existing shared controls; the other outstanding GUI issues
  remain unchanged. No core GUI files or pse/streamlit_components.py were changed.
  Core's active Resume-then-Run behavior remains covered by its existing tests.
- Added five regressions for the real ROADMAP Resume Flask handler receiving
  only an empty /resume_pse POST with retained model/pending objects, failed
  Resume and retry, paused Stop success/failure, no-action paused rendering,
  and delegation of nonpaused states. Updated page dependency fixtures for the
  new adapter and ROADMAP README. The interrupted unit run completed successfully:
  all 427 active tests pass; git diff --check is clean.
- Four real Streamlit AppTest/Flask-handler smoke cases also pass with absent or
  unselected local parameters and no local cfg/folders: Stop clears the service,
  Resume unpauses it, no /run_pse or startup/config writes occur, and Resume shows
  no restart error. Broker transport was disabled; no live network/browser,
  RabbitMQ, hardware, or DataLad/GIN tested. Artifacts:
  /private/tmp/pse_roadmap_resume_only_smoke.py and
  /private/tmp/pse-roadmap-resume-only-apptest.log.
- Recovered the interrupted task by checking existing changes and its completed
  427-test log, then completing smoke validation/documentation. Preserve staged
  restoration files, the new staged adapter, other work, and archive files.

## Latest GUI fix: ROADMAP variance_target editor (2026-12-21)

- Shared run_control() now accepts keyword-only additional_acquisition_functions,
  defaulting to an empty tuple. Extra names are appended without duplicates; the
  built-in choices and core GUI defaults are unchanged. ROADMAP's control adapter
  supplies ('variance_target',), allowing saved configurations to render and users
  to select this acquisition before startup. No core GUI entrypoints or other GUI
  behavior changed; File System locking and archive fallback remain deferred.
- Added regression coverage for the scoped editor choices, loading the selected
  name and forwarding it in startup arguments, plus ROADMAP adapter forwarding.
  Updated the ROADMAP README. All 428 active tests pass; git diff --check is clean.
- Real Streamlit AppTest plus BrokerGpServer Flask-handler smoke checks passed:
  ROADMAP renders saved variance_target and can change variance to variance_target;
  both startup requests return 200 and resolve to acq_variance_target. Core renders
  its default choices without the ROADMAP-only name. The smoke fixture supplies
  session initialization normally performed by the main app. HTTP transport and
  broker startup were mocked; no live network, RabbitMQ, or hardware was tested.
  Artifacts: /private/tmp/pse_roadmap_acquisition_editor_smoke.py,
  /private/tmp/pse-roadmap-acquisition-editor-apptest.log, and unit-test log
  /private/tmp/pse-roadmap-variance-target-editor.log.

## Latest GUI fix: ROADMAP File System configuration lock (2026-12-21)

- ROADMAP's File System page now checks pse_jobs_status before accessing cfg or
  invoking any DataManager fragments. Every non-idle state (including running,
  paused, ready, failed, and pending transitions) displays a Stop PSE reminder and
  stops page execution. This matches the existing core page guard without changing
  core GUI files. Missing status still defaults to idle; idle editing and saves
  retain their existing order. The guard uses the existing session lifecycle
  state; no additional status polling or server behavior was introduced.
- Added regressions executing the real page with mocked Streamlit/DataManager:
  non-idle states require no local cfg and invoke no editing or persistence;
  idle/unset status retains all five fragments and saves, the storage directory,
  and DataManager session updates. Updated ROADMAP README. All 430 tests pass;
  unit log: /private/tmp/pse-roadmap-file-system-lock-tests.log.
- Real Streamlit AppTest checks pass for running and paused services without
  local cfg: only the Stop PSE reminder appears, no editing widgets render, and
  neither user editing nor configuration saving is called. No network or storage
  operations were needed. Log: /private/tmp/pse-roadmap-file-system-lock-apptest.log.
- Other GUI issues remain unchanged; monitor archive fallback is still deferred.
  Preserve staged restoration files, previous fixes, and unrelated work.

## Latest GUI fix: ROADMAP monitor archive fallback (2026-12-21)

- Corrected only ROADMAP's monitor fallback from the relocated page's
  pse/roadmap/pse_runs to repository-root pse_runs using
  Path(__file__).resolve().parents[4]. Updated the stale location comment.
  Live/last-known storage-parent precedence, archive filtering/selection, results
  rendering, connection settings, and core GUI behavior remain unchanged.
- The fallback assumes the broker server uses the repository root as its working
  directory, as before relocation; it cannot discover arbitrary server working
  directories while offline. Custom storage remains discoverable through the
  existing live/cached storage_path. Documented this in ROADMAP README.
- Added three tests executing the complete real monitor page with mocked UI/HTTP
  in temporary layouts: offline/idle fallback finds sorted repository archives
  instead of a decoy under pse/roadmap; live and cached custom storage parents
  take precedence and exclude the active directory; absent fallback retains the
  empty archive view. No network calls or repository archive writes are needed.
  All 433 tests pass; git diff --check is clean. Unit log:
  /private/tmp/pse-roadmap-monitor-archive-tests.log.
- Preserve staged restoration files, previous fixes, and unrelated working-tree
  changes. Earlier entries listing this issue as deferred are historical.

## Final overall ROADMAP GUI review (2026-12-21)

- Review-only task: changed this handover, with no implementation/test-source
  edits. Preserved all staged restoration files and unrelated working-tree work;
  core GUI and shared components remain untouched by this review.
- All 433 active tests pass (2.382 seconds); git diff --check is clean. Re-ran
  real Streamlit 1.55.0 AppTest checks with real Flask handlers and core-produced
  temporary result files: 10 overall cases plus four passive Stop/Resume cases
  and three acquisition-editor cases pass. Covered landing launch/rerun retention,
  unconfigured setup, idle/running/paused File System behavior, GP/grid pending
  and completed tables, grid physical coordinates/sigma and plots, fallback
  archive selection while idle/offline, cached-storage archives, existing-service
  Stop/Resume with absent/unselected local parameters, saved/new variance_target
  selection and passive startup resolution, and unchanged core editor defaults.
- The focused fixes work against the backend/API they were tested with. However,
  a remaining integration mismatch means the default multipage GUI launch is
  not yet fully consistent. main.py:51 explicitly launches
  pse.roadmap.standalone_server.StandaloneGpServer, an active core Gp server;
  the new ROADMAP paused controls and custom acquisition resolver assume the
  passive BrokerGpServer. This is distinct from the repaired import path.
- Confirmed with the actual launched server class and its real Flask routes:
  POST /start_pse constructs core Gp via inherited GpServer.pse_go(), bypassing
  StandaloneGpServer._start_service() entirely. Execution-worker launch alone
  was intercepted to avoid running measurements. Consequences:
  1. variance_target remains a raw string in core Gp, rather than resolving to
     ROADMAP's callable. Startup returns 200, but direct evaluation with installed
     gpCAM rejects that string with "No valid acquisition function string".
     The successful editor/startup smoke checks used BrokerGpServer and do not
     prove this default-launch path works through acquisition.
  2. ROADMAP's Resume-only adapter against the launched active server returns
     200 but leaves the optimizer ready with no worker. A real AppTest Resume
     interaction confirms the next render offers manual Retry optimization.
     Passive Resume is correct against BrokerGpServer; active execution needs
     an explicit loop launch. Do not change core GUI Resume semantics to hide
     this ROADMAP integration difference.
  3. StandaloneGpServer has no /get_info (404), so the dedicated service monitor
     cannot obtain status/storage from it even if manually pointed at its port.
     That monitor intentionally defaults to external-service port 5025; main.py
     allocates a separate dynamic port. Offline/cached archive browsing still
     works. The service-mode monitor is otherwise functional with BrokerGpServer.
- Leave this integration mismatch unchanged pending a follow-up deciding whether
  ROADMAP's multipage GUI should launch/control an active local optimizer or
  connect to a passive broker service. The user previously explicitly selected
  StandaloneGpServer for the import fix; do not silently replace it or introduce
  RabbitMQ requirements. Reconcile the backend, controls, acquisition resolution,
  and monitor endpoint/port together once the intended mode is established.
- Boundaries: all HTTP was routed through Flask test clients; broker startup and
  config persistence were intercepted, with writes confined to temporary review
  projects. No live sockets/browser, RabbitMQ, Protocol Studio, hardware,
  DataLad/GIN/SSH, or browser download integration was tested. The File System
  guard uses cached session lifecycle state, not a new independent server poll.
  The archive fallback retains the repository-root/server-CWD assumption.
- Durable evidence: unit log /private/tmp/pse-roadmap-final-gui-tests.log;
  overall harness /private/tmp/pse_roadmap_final_gui_review.py and log
  /private/tmp/pse-roadmap-final-gui-review.log; detailed results at
  /private/tmp/pse-roadmap-gui-review-y4_mmpdm/results.json; passive lifecycle log
  /private/tmp/pse-roadmap-final-resume.log; acquisition log
  /private/tmp/pse-roadmap-final-acquisition.log. Integration reproduction:
  /private/tmp/pse_roadmap_launched_backend_review.py and
  /private/tmp/pse-roadmap-launched-backend-review.log. Temporary artifacts may
  be cleaned later; the findings above are the durable record.

## Latest GUI integration: external BrokerGpServer connection (2026-12-21)

- User selected the passive broker execution model. ROADMAP main.py no longer
  allocates sockets, chooses a random port, or spawns/manages a backend process.
  It retains local configuration initialization and describes the external server.
  Start the server separately with python -m pse.roadmap.gp_server 5025, then run
  streamlit run pse/roadmap/GUI/main.py. RabbitMQ is required by the server, not
  started by the GUI. Closing the GUI does not terminate the server; Stop PSE
  clears its optimizer service. StandaloneGpServer remains unchanged and unused
  by ROADMAP's GUI; the earlier finding about its bypassed hook is historical
  follow-up outside this task, not a dependency of the selected GUI mode.
- Added ROADMAP-only server_connection() in pse/roadmap/streamlit_components.py,
  called before page controls on main, File System, setup, and dedicated monitor.
  All use the same gp_server_port on 127.0.0.1, default 5025. Sidebar input is
  initialized from non-widget session state so navigation preserves custom ports.
  The port is session-scoped, not persisted or read from environment variables.
  Direct monitor use still works without main or configured project folders.
- The helper refreshes /get_status through existing shared logic before controls,
  so File System also detects services started externally. Switching ports clears
  _monitor_storage_path, _monitor_last_status, and _browse_override, resets control
  keys, and locks configuration until the new endpoint confirms lifecycle status.
  Same-port offline views retain prior cached state. Local project configuration
  is retained on port changes. No server or shared core API changes were needed.
- A passive service can report ready after initialization. ROADMAP's adapter now
  handles ready with Stop/Pause and no active-loop Retry optimization button.
  Resume remains an empty /resume_pse POST with no /run_pse. Other shared behavior
  remains as before; the core GUI's active lifecycle flow is unchanged. This
  resolves the review's default-launch variance_target, Resume, and /get_info
  incompatibilities by using the correct existing broker server.
- Updated ROADMAP README with both launch commands, shared/session port behavior,
  independent process lifecycle, status refresh, and monitor filesystem needs.
  Replaced obsolete subprocess-launch tests with no-spawn/no-socket connection
  regressions; added shared/default/custom port, switching/cache invalidation,
  unavailable-server locking, same-port cache retention, fresh File System lock,
  monitor HTTP port, and passive ready controls coverage. All 439 tests pass
  (2.448 seconds); git diff --check clean. Existing core tests still pass.
- Real Streamlit AppTest multipage navigation with real BrokerGpServer Flask
  handlers passed eight checks: default connection; switching to 5127 clears
  caches; File System/setup/monitor retain 5127 after navigation; variance_target
  startup resolves the callable; ready Pause works; File System locks on external
  paused status; monitor /get_info discovers storage; Resume and Stop work without
  /run_pse. Socket/Popen spies remain uncalled. Test transport and broker startup
  were intercepted; no live RabbitMQ, network, Protocol Studio, hardware, or
  DataLad/GIN tested. AppTest required one full script reload after startup to
  discard its stale fragment widget nodes before the next simulated interaction.
- Artifacts: /private/tmp/pse-roadmap-external-server-tests.log,
  /private/tmp/pse_roadmap_external_server_smoke.py, and
  /private/tmp/pse-roadmap-external-server-apptest.log. Preserve previous staged
  restoration files, unrelated work, and archive files. No core GUI/shared-core
  source was modified for this task; earlier shared-widget changes are preserved.

## Latest core GUI fix: unsupported saved acquisition names (2026-12-21)

- The shared run_control() acquisition editor checks the saved name against the
  current GUI's options before looking up its index. Unsupported names (including
  ROADMAP's variance_target when loaded by core) display a warning naming the
  saved value and explaining the variance default. The dropdown remains usable;
  its supported selection follows the existing configuration save/startup path.
  This intentionally replaces the unsupported saved name with the selected
  supported value on idle rendering, with a visible warning on that render.
  Subsequent supported renders no longer warn.
- Built-in options, ROADMAP's extra variance_target choice, supported saved
  selections, and non-idle lifecycle behavior are unchanged. Non-idle controls
  neither validate nor overwrite saved acquisition settings. No changes to the
  core File System lock/status freshness, directory guard, configuration storage
  separation, HTTP behavior, or other previously discussed GUI issues.
- Added tests for unsupported variance_target, unknown names, and None with
  default variance or another supported choice; warning content, normal saves,
  and startup forwarding; non-idle preservation; and no warning for supported
  core/ROADMAP choices. All 441 tests pass (2.407 seconds); git diff --check clean.
- Real core-page Streamlit AppTest checks pass for variance_target and an unknown
  saved name: no exception, explicit warning, variance default, ucb selection,
  cleared warning after correction, and no startup requests. HTTP status and
  persistent config writes were intercepted; temporary project writes only.
  No live backend, network, hardware, or broker tested. Artifacts:
  /private/tmp/pse-core-unsupported-acquisition-tests.log,
  /private/tmp/pse_core_unsupported_acquisition_smoke.py, and
  /private/tmp/pse-core-unsupported-acquisition-apptest.log.
- Preserve earlier shared-widget/ROADMAP changes, staged restoration, unrelated
  work, and archive files. No separate GUI entrypoint changes were necessary.

## Latest core GUI fix: refresh File System status before locking (2026-12-21)

- Core GUI/pages/1_File_System.py now calls the existing adjust_PSE_status()
  before its non-idle lock when gp_server_port is configured. The current render
  uses the refreshed state directly, without a rerun: stale idle locks if the
  server reports running/paused/ready or a transition/failure, while stale locked
  state unlocks only on a confirmed idle report. All editing fragments and saves
  remain after the guard in their existing order.
- On a first File System visit without pse_jobs_status, initialize through the
  existing start_of_script_business() helper before polling. This also preserves
  configuration_reloaded initialization needed by subsequent setup widgets.
  No configured port skips the poll. Existing request-failure policy remains:
  show the shared unavailable-status message and retain the cached lock state
  (including cached idle), rather than inventing a new failure policy.
- Added tests executing the real page and real shared status/initialization
  helpers, with UI/HTTP mocked: fresh non-idle states block stale idle before
  config access, fresh idle retains all five fragment/save operations, first-visit
  initialization works, unavailable server preserves cached behavior, and absent
  port retains the existing workflow. All 446 tests pass (2.473 seconds);
  git diff --check is clean.
- Real core File System Streamlit AppTest cases also pass: cached idle to fresh
  running, cached idle to fresh paused, and cached paused to fresh idle. The
  locked cases invoke no user-editing fragments or saves; confirmed idle renders
  the actual DataManager controls. HTTP and persistent-config writes intercepted;
  temporary project files only, no live backend/network/hardware/broker tested.
  Artifacts: /private/tmp/pse-core-file-system-status-tests.log,
  /private/tmp/pse_core_file_system_status_smoke.py, and
  /private/tmp/pse-core-file-system-status-apptest.log.
- Other issues remain unchanged, including the core setup page's explicit
  pse_dir=None guard and HTTP timeout policy. No ROADMAP/shared helper changes
  were needed for this task. Preserve all earlier staged/unstaged work and archive.

## Latest core GUI fix: explicit missing setup directory guard (2026-12-21)

- Core GUI/pages/2_Phase_Space_Explorer.py now explicitly checks
  st.session_state.get('pse_dir') is None inside the existing idle/configured-
  folders/configured-cfg setup branch. Missing and None values show a File System
  setup reminder and stop before pse_directory(), parameter_input(), editable
  run controls, or end_of_script_business() can dereference/save the directory.
  The monitor still renders first and its refreshed status determines the branch.
- Kept the guard scoped to the branch that accesses setup directories: existing
  running/paused/ready/failed/pending controls remain available without local
  folders or cfg, and the previous incomplete-folder/cfg run-control behavior
  remains unchanged. A valid configured directory retains setup/control/save
  order. No ROADMAP, shared helpers, lifecycle, or other GUI issues changed.
- Added whole-page tests for missing/None directory protection, valid-directory
  ordering, non-idle control availability, preexisting incomplete setup behavior,
  and monitor-updated status. Updated the existing parameter-selection regression
  to supply a valid directory for its configured idle fixture, retaining its
  assertion that unselected parameters do not hide controls. All 451 tests pass
  (2.504 seconds); git diff --check clean.
- Real core-page Streamlit AppTest cases pass for missing directory, None
  directory, and paused service with None directory: no exception, no directory
  editing or config saves, a reminder for idle setup, and retained paused toggles.
  HTTP and persistence were intercepted; no live backend/network/hardware/broker
  tested. Artifacts: /private/tmp/pse-core-setup-directory-tests.log,
  /private/tmp/pse_core_setup_directory_smoke.py, and
  /private/tmp/pse-core-setup-directory-apptest.log.
- Earlier entries describing this guard as deferred are historical. Preserve
  staged restoration, previous fixes, unrelated working-tree changes, and archive.

## Final integration review and cleanup before GitHub push (2026-12-21)

- User closed this phase of ROADMAP integration into core Gp. Broader core plans
  and known hardware-initialization/lifecycle issues remain explicitly deferred.
  Reviewed passive service initialization/selection/submission, broker dispatch,
  HTTP lifecycle/status, shared GUI integration, unit tests, and documentation.
  No hardware lifecycle, training cadence, queue deferral, save ordering, worker
  cancellation, or external broker protocol redesign was introduced.
- Removed PSEPointService._filter_discrete_points(), a private identity method,
  and its no-op initialization branch. Explicit candidates are retained as before;
  only unrestricted candidates enter the existing downsampling branch. Added
  an initialization/request regression with explicit candidates instead of
  testing a method that only returns its own field.
- Removed four obsolete/redundant tests from test_broker_worker.py: the identity
  filter test, the weak GP-cursor smoke test (covered by real initial/trained
  counter tests), the any-tell-called smoke test (covered by acquisition order
  and threshold regressions), and the misleading sequential-two-call test named
  as a concurrency test (real threaded reservation coverage remains). Retained
  failure-boundary, persistence, restart, threshold, cadence, locking, dispatch,
  and GUI tests; did not remove them simply because core and ROADMAP share code.
- Fixed one non-hardware review finding: broker configure already deregistered
  an existing campaign before attempting a different campaign, but left the HTTP
  server pointing to that old service on replacement failure. Now notify the
  existing service-change callback with None after clearing the broker reference,
  outside the lock and before replacement. This preserves the existing clear-on-
  replacement policy, synchronizes /get_status and /get_info, and deliberately
  emits no ready(False) notification that could cause a configure loop. A real
  broker-handler/Flask regression covers infeasible replacement, no suggestion
  or false readiness, HTTP idle state, and a successful corrected retry.
- Removed unused Flask/telemetry imports and an unused test import. Restored
  Frank Heinrich's requested attribution on the now-shared initial-data phantom
  guard comment; guard behavior is unchanged. Kept standalone_server.py for
  compatibility and documented that neither current GUI uses it, rather than
  deleting an externally callable entrypoint during cleanup.
- Updated main and ROADMAP READMEs: shared-core/passive ownership, external GUI
  connection, core GUI guards/unsupported acquisitions, real phantom threshold,
  failed reconfiguration behavior, and active versus archived test scope. Removed
  the incorrect optimizer field from the documented configure-ready payload.
  Recorded deferred hardware work, grid scaling/accounting, partial recording
  recovery, and explicit unavailable/completed request outcomes.
- Final validation: all 449 active tests pass (2.572 seconds), reflecting four
  removals plus two new behavioral regressions from the previous 451. Eight real
  Streamlit multipage/Flask checks pass again for shared custom port, cache reset,
  passive variance_target startup, ready Pause, File System lock, monitor storage,
  Resume, and Stop, with no /run_pse or subprocess launch. Working-tree
  git diff --check is clean. Logs:
  /private/tmp/pse-roadmap-final-cleanup-tests.log and
  /private/tmp/pse-roadmap-final-cleanup-apptest.log (harness:
  /private/tmp/pse_roadmap_external_server_smoke.py). AMQP/HTTP transport and user
  config writes were intercepted; no live RabbitMQ, Protocol Studio, hardware,
  network/browser, DataLad/GIN, or browser downloads were exercised.
- Before pushing: HEAD remains e89bf5b. Several files have both staged and
  unstaged changes; the index contains earlier GUI/test versions, not the final
  working tree. git diff --cached --check flags an old extra EOF blank line in
  the staged ROADMAP main.py, already absent from its final working-tree version.
  Stage intended final versions before committing. archive/README.md,
  archive/roadmap.py, and archive/test_roadmap_acquisition.py remain untracked and
  need inclusion if the intended archival move is to be pushed. No staging,
  commits, pushes, archive deletions, or unrelated worktree resets were performed.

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
