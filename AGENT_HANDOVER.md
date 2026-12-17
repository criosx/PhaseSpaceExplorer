# PhaseSpaceExplorer agent handover

Updated: 2026-12-16. All repository paths below are relative to the project root.
Current baseline: commit `3b3505a` (`splitting pse gpcam optimization loop into
separate functions that can be reused`); working tree was clean before this
line of work. It now includes the registry migration, pending-restart recovery,
grid-cursor, explicit-initialization, and factory/resume follow-ups; preserve uncommitted work.
Recheck before making changes.

## Purpose and user decisions

The ROADMAP integration introduced behavior changes affecting other PSE
applications. ROADMAP code was separated into `pse/roadmap/` to restore
core behavior, using original commit `44ffe3f` as a reference. Subsequent work
fixed compatibility problems while keeping these execution models separate.

Preserve these decisions:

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
| `pse/roadmap/roadmap.py` | Legacy hardware-driving `ROADMAP_Gp`, using `lh_manager` and QCMD reduction |
| `pse/configuration.py`, `pse/streamlit_components.py` | Core GUI configuration and controls, using shared DataManager support |
| `GUI/main.py`, `GUI/pages/` | Core GUI; File System and Phase Space Explorer pages, with an embedded job monitor |

The passive broker service does not run `Gp.run()`. Its pause flag prevents new
point requests from being serviced; outstanding results are still accepted and
incorporated. A request already being processed may finish. Resume clears the
flag on the existing service without reconstructing the GP or touching hardware.
The legacy `ROADMAP_Gp` instead uses the core measurement loop and hardware hooks.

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
2. Invalid configuration during resume sets `task_dict['cancelled']=True` in
   `start_gp_thread()`. A subsequent `stop_pse()` returns “already stopped” without
   shutting down the hardware retained by the paused object.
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

## Current work: share core and ROADMAP numerical operations

The user requested incremental refactoring of `Gp.gpcam_optimization_loop()`
and the passive service's `submit_result()`, preserving each caller's scheduling,
training, exception handling, persistence order, and local edits.

Completed in this line of work (the registry migration, pending-restart recovery,
and grid-cursor separation follow the baseline and are in the working tree):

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
  fields survive. `_resume_prepared` prevents a second model initialization in
  `run(from_pause=True)` and is consumed by that run. Direct resume still prepares
  itself when needed. The core HTTP server calls `prepare_resume()` explicitly;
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

## Context to read next

- [README.md](README.md): current core APIs, installation, persistence, and GUI.
- [pse/roadmap/README.md](pse/roadmap/README.md): actual broker payloads and legacy
  integration. Broker configure uses `parameter_space`; HTTP startup uses
  `exp_par`. Results use `value`, not `result`; in-flight restoration is per trial.
- [README_MSG.md](README_MSG.md): historical migration proposals, explicitly
  marked historical. Do not implement its old broker/hardware plans as current
  requirements.

Resume by checking git status, this current-work section, and the user's next
request. Historical deferred issues remain deferred unless explicitly requested.
