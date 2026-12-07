# ROADMAP integrations

ROADMAP-specific code lives in `pse.roadmap` and depends on the core optimizer.
There are two distinct execution models:

| Integration | Class | Experiment control |
|---|---|---|
| Broker / Protocol Studio | `pse.roadmap.broker_worker.PSEPointService` | Protocol Studio requests points, executes experiments, and submits scalar results |
| Legacy liquid-handler / QCMD | `pse.roadmap.roadmap.ROADMAP_Gp` | The GP measurement loop dispatches hardware work through `lh_manager.ManagerClient` |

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
| `command.pse.submit_result` | `full_dataset: true`, `data_points` | Rebuild from records containing `parameters`, `value`, and optional `variance` |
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
  "resume": false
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
Both status endpoints report `paused` until resumed. A second HTTP start is
rejected while the service is running or paused.

Measurements and in-flight trials use the core saved-data paths documented in
the [main README](../../README.md#saved-data). Restore in-flight trials using
`notify_in_flight` after configuring the restarted service. The service uses
placeholder GP observations for outstanding suggestions once real training data
exists, and replaces them as measurements arrive.

## Legacy liquid-handler integration

The current import is:

```python
from pse.roadmap.roadmap import ROADMAP_Gp
```

This integration requires the separate `lh_manager` package and its configured
hardware services. It uses `Gp.run()` and the inherited measurement loop, unlike
the passive broker service. QCMD reduction, channel selection, and periodic
control measurements belong to this legacy integration.

Its acquisition functions use gpCAM's `"m(x)"` posterior-mean key, as do the core
and broker implementations. Raw results and channel controls are stored in
`storage_path/results/results.json`.

[README_MSG.md](../../README_MSG.md) preserves historical migration proposals;
it is not a description of the current broker protocol.
