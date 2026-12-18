# ROADMAP integrations

ROADMAP-specific code lives in `pse.roadmap` and depends on the core optimizer.
There are two distinct execution models:

| Integration | Class | Experiment control |
|---|---|---|
| Broker / Protocol Studio | `pse.roadmap.broker_worker.PSEPointService` | Protocol Studio requests points, executes experiments, and submits scalar results |
| Archived liquid-handler / QCMD | `archive/roadmap.py` | Legacy hardware integration retained outside the installed packages |

The core `pse.gp_server.GpServer` does not automatically select either integration.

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

The current handlers publish:

| Routing key | When | Main fields |
|---|---|---|
| `pse.ready` | Worker startup, service registration, announcement, or configure confirmation | `has_service`, `acquisition_functions`; configure confirmation also includes `campaign_id`, `feasible_point_count`, `optimizer` |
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

Grid traversal uses its own `_grid_cursor`, advancing once per registered grid
suggestion. It skips pending positions, wraps around, and retains the existing
fallback when every point is pending. The cursor is not persisted: it starts at
zero after restart and may revisit completed cells. gpCAM suggestions do not
read or increment the active core loop's `gp_iteration` counter.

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
real training data exists, and replaces them as measurements arrive. Restoring
PSE state does not restart or cancel physical experiments controlled by Protocol
Studio. Results for dropped, unregistered IDs are ignored. If Protocol Studio
explicitly replays `notify_in_flight` for a dropped trial, that command registers
it again; omit replay for trials intentionally abandoned.

ROADMAP's `initialize()` prepares and validates its candidate space, then uses
the core model-building helper and restores pending placeholders sequentially,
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

## Archived liquid-handler integration

The legacy module and its dedicated acquisition tests were moved to
[`archive/`](../../archive/README.md) on 2026-12-18. The former import
`pse.roadmap.roadmap` is no longer available. This code requires `lh_manager`
and configured hardware services and is retained for reference without ongoing
adaptation to core lifecycle changes. QCMD reduction, channel selection, and
periodic control measurements belong to that archived integration.

[README_MSG.md](../../README_MSG.md) preserves historical migration proposals;
it is not a description of the current broker protocol.
