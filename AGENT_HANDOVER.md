# PhaseSpaceExplorer agent handover

Updated: 2026-12-15. All repository paths below are relative to the project root.
Reviewed baseline: commit `3d5b386` (`bug fixes`); working tree was clean before
this document was added. Recheck the current checkout before making changes.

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

These numbers refer to the most recent six-item review, not earlier lists in the
conversation: **1 fixed, 2 fixed, 3 deferred, 4 fixed, 5 fixed, 6 deferred.**

### Issue 3: hardware lifecycle and failure handling — explicitly deferred

The user considers this a more fundamental restructuring. Known reproductions:

1. An exception in an optimization loop escapes `Gp.run()` without hardware
   shutdown and can leave status as `"running"`. Some failure returns also bypass
   cleanup; there is no comprehensive ownership/cleanup structure.
2. Invalid configuration during resume sets `task_dict['cancelled']=True` in
   `start_gp_thread()`. A subsequent `stop_pse()` returns “already stopped” without
   shutting down the hardware retained by the paused object.
3. Cancellation can shut down hardware while measurement threads are still active.
   `work_on_iteration()` creates a thread but stores `(None, position, itlabel)`
   in `measurement_inprogress`, so the thread handle is not retained for joining.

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

On 2026-12-15, **all 64 tests passed**. Run the suite from the repository root
using a Python environment with the core dependencies installed:

```bash
python -m unittest discover -s tests -v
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

## Context to read next

- [README.md](README.md): current core APIs, installation, persistence, and GUI.
- [pse/roadmap/README.md](pse/roadmap/README.md): actual broker payloads and legacy
  integration. Broker configure uses `parameter_space`; HTTP startup uses
  `exp_par`. Results use `value`, not `result`; in-flight restoration is per trial.
- [README_MSG.md](README_MSG.md): historical migration proposals, explicitly
  marked historical. Do not implement its old broker/hardware plans as current
  requirements.

Resume by checking git status and the user's next request. The immediate task
was to create this handover; there is no authorization to start deferred work.
