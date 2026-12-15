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
| `pse.roadmap.roadmap` | Legacy `ROADMAP_Gp`; directly drives liquid-handler/QCMD measurements |

See [ROADMAP integrations](pse/roadmap/README.md) for broker commands, passive
pause/resume behavior, and the legacy hardware integration.

## Installation

From a checkout, install the core package into the Python environment used by your
application or IDE:

```bash
python -m pip install -e .
```

This installs Flask, gpCAM, Matplotlib, NumPy, pandas, and SciPy. For the optional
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
    resume=False,
)
gp.run()
```

`exp_par` accepts a pandas DataFrame or data convertible to one. At least one
parameter must have `optimize=True`. Pass `resume=True` to load saved measurements
from the same storage directory and rebuild the optimizer.

For application-specific measurements, subclass `Gp` and implement
`do_measurement()`, `gp_hardware_intitialzation()` (the existing API spelling),
and `gp_hardware_shutdown()`. A measurement implementation must put its completed
entry, including `value` and `variance`, on the supplied results queue. A server
subclass can select that GP class by overriding `pse_go()` and calling
`start_gp_thread(data, from_pause=from_pause, gpobject=YourGpClass)`.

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
the GUI. Request bodies contain the same arguments as `Gp(...)` above.

| Method | Endpoint | Behavior |
|---|---|---|
| GET | `/` | Server health text |
| GET | `/get_status` | Plain-text optimization status |
| POST | `/start_pse` | Start an exploration with GP constructor arguments |
| GET | `/pause_pse` | Pause the loop, wait for its worker, and retain initialized hardware |
| POST | `/resume_pse` | Reinitialize GP configuration on the retained object and restart its loop; send GP constructor arguments |
| GET | `/stop_pse` | Stop the loop and shut down hardware |

A paused exploration must be resumed or stopped before starting another one.
The legacy `client` field is ignored by the core server; it does not select
ROADMAP hardware. Use a server subclass for that purpose.

## Saved data

Paths below are relative to the configured `storage_path` (the working directory
if omitted).

| Path | Contents |
|---|---|
| `results/gpCAMstream.pkl`, `results/gpCAMstream.json` | GP measurements and recorded per-iteration metadata |
| `results/pse_grid_results.pkl`, `results/pse_grid_variances.pkl`, `results/pse_grid_iterations.pkl` | Grid weighted means, variances of those means, and retained observation counts |
| `results/pse_grid_results.json` | JSON grid results, axes, and parameter names |
| `results/current_iterations.pkl` | In-progress measurements; broker mode records trial IDs |
| `evaluation_points.json` | Explicitly supplied discrete candidate points, when saved by the optimizer |
| `plots/` | Generated prediction and result plots |

Resume loads measurements from disk and initializes a new GP optimizer. The
package does not write a `gp_state.pkl` snapshot of a live optimizer. Legacy
ROADMAP hardware measurements additionally write `results/results.json` with raw
measurements and controls.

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

The grid JSON output includes `aggregation: "inverse_variance_mean_v1"` so resume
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

Tests use the standard-library runner. AMQP transports and liquid-handler imports
are mocked, so RabbitMQ, `roadmap-broker-client`, and `lh_manager` are not required.
The suite covers core server lifecycle, broker dispatch and service behavior,
ROADMAP pause/resume, and acquisition functions against the installed gpCAM API.
Live broker and hardware integration must be checked in their deployment environments.
