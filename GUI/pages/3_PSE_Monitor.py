"""Stripped-down PSE monitor page for service mode.

Connects to the GP server running on DEFAULT_PORT (no subprocess management,
no File System tab required).  Intended for use in process-compose where the
GP server is a separate service.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

DEFAULT_PORT = 5025

st.set_page_config(page_title="PSE Monitor", layout="wide")
st.title("Phase Space Explorer — Monitor")

# ── Connection settings ───────────────────────────────────────────────────────

with st.sidebar:
    st.header("Connection")
    port = st.number_input(
        "GP server port",
        min_value=1024, max_value=65535,
        value=DEFAULT_PORT,
        step=1,
        format="%d",
    )
    st.caption(f"Default port: {DEFAULT_PORT}")

# ── Helpers ───────────────────────────────────────────────────────────────────

def _get(endpoint: str) -> requests.Response | None:
    try:
        return requests.get(f"http://127.0.0.1:{port}{endpoint}", timeout=15)
    except requests.exceptions.ConnectionError:
        return None
    except requests.exceptions.Timeout:
        return None


def _fetch_info() -> dict | None:
    resp = _get("/get_info")
    if resp is not None and resp.ok:
        return resp.json()
    return None


# pse_runs/ is relative to the GP server's working directory (PhaseSpaceExplorer/).
# This page lives two levels deep (GUI/pages/), so go up two levels to find it.
_PSE_RUNS_DIR = Path(__file__).parent.parent.parent / "pse_runs"

# Bootstrap storage path on every full page run so the sidebar archive browser
# is populated immediately rather than waiting for the server_status fragment.
if "_monitor_storage_path" not in st.session_state:
    _info = _fetch_info()
    if _info and _info.get("storage_path"):
        st.session_state["_monitor_storage_path"] = _info["storage_path"]

with st.sidebar:
    st.divider()
    st.header("Browse Archives")
    known_path = st.session_state.get("_monitor_storage_path")
    active = Path(known_path) if known_path else None

    # Use the live path's parent if known, otherwise fall back to pse_runs/.
    if active and active.parent.is_dir():
        archive_root = active.parent
    elif _PSE_RUNS_DIR.is_dir():
        archive_root = _PSE_RUNS_DIR
    else:
        archive_root = None

    if archive_root:
        subdirs = [p for p in archive_root.iterdir() if p.is_dir() and p != active]

        def _read_meta(p: Path) -> dict:
            try:
                with open(p / "campaign_meta.json") as fh:
                    return json.load(fh)
            except Exception:
                return {}

        metas = {p: _read_meta(p) for p in subdirs}
        subdirs_sorted = sorted(
            subdirs,
            key=lambda p: metas[p].get("created_at", ""),
            reverse=True,
        )

        def _label(p: Path) -> str:
            meta = metas.get(p, {})
            label = meta.get("label", "")
            date_str = meta.get("created_at", "")[:16].replace("T", " ")
            if label:
                return f"{label} — {date_str}" if date_str else label
            return p.name[:8] + "…"

        if subdirs_sorted:
            selected = st.selectbox(
                "Select archive to view",
                options=[None] + subdirs_sorted,
                format_func=lambda p: "— live campaign —" if p is None else _label(p),
            )
            st.session_state["_browse_override"] = selected
        else:
            st.caption("No archive directories found.")
            st.session_state["_browse_override"] = None
    else:
        st.caption("No archive directories found.")
        st.session_state["_browse_override"] = None


# ── Server status ─────────────────────────────────────────────────────────────

@st.fragment(run_every=30)
def server_status():
    info = _fetch_info()
    col1, col2, col3 = st.columns(3)
    if info is None:
        last_status = st.session_state.get("_monitor_last_status")
        if last_status == "retraining":
            col1.metric("Server", f"port {port}")
            col2.metric("Service", "active")
            col3.metric("Status", "retraining")
            st.warning("GP server is busy retraining — no response within timeout.")
        else:
            col1.metric("Server", "unreachable")
            col2.metric("Service", "—")
            col3.metric("Status", "—")
            st.error(f"Cannot reach GP server on port {port}. Is it running?")
        return

    st.session_state["_monitor_last_status"] = info.get("status")
    col1.metric("Server", f"port {port}")
    col2.metric("Service", "active" if info["has_service"] else "idle")
    col3.metric("Status", info["status"] or "—")

    storage_path = info.get("storage_path")
    if storage_path:
        st.info(f"Storage path: `{storage_path}`")
        st.session_state["_monitor_storage_path"] = storage_path
    else:
        last = st.session_state.get("_monitor_storage_path")
        if last:
            st.caption(f"No active campaign. Showing last known path: `{last}`")
        else:
            st.warning("No campaign active — storage path unknown.")


# ── Results ───────────────────────────────────────────────────────────────────

@st.fragment(run_every=30)
def results_panel():
    override = st.session_state.get("_browse_override")
    if override is not None:
        pse_dir = Path(override)
        st.info(f"Browsing archive: `{pse_dir}`")
    else:
        storage_path = st.session_state.get("_monitor_storage_path")
        if not storage_path:
            st.info("Waiting for an active campaign to show results.")
            return
        pse_dir = Path(storage_path)

    # In-flight iterations
    ci_path = pse_dir / "results" / "current_iterations.pkl"
    if ci_path.exists():
        with open(ci_path, "rb") as fh:
            df_ci = pd.DataFrame(pickle.load(fh))
        if not df_ci.empty:
            st.subheader("In-progress measurements")
            st.dataframe(df_ci, hide_index=True, width='stretch')

    # Finished results — gpCAM
    res_gpcam = pse_dir / "results" / "gpCAMstream.pkl"
    res_grid = pse_dir / "results" / "pse_grid_results.pkl"

    if res_gpcam.exists():
        with open(res_gpcam, "rb") as fh:
            df_res = pd.DataFrame(pickle.load(fh))
        st.subheader(f"Completed measurements ({len(df_res)})")
        st.dataframe(df_res, hide_index=False, width='stretch')
        st.download_button(
            label="Download CSV",
            data=df_res.to_csv(index=False),
            file_name="pse_gpcam_results.csv",
            mime="text/csv",
        )

    elif res_grid.exists():
        with open(res_grid, "rb") as fh:
            grid = pickle.load(fh)

        # Try to load param names and axis values from the sidecar JSON.
        axes_meta = {}
        res_json = pse_dir / "results" / "pse_grid_results.json"
        if res_json.exists():
            import json
            with open(res_json) as fh:
                axes_meta = json.load(fh)

        param_names = axes_meta.get("param_names") or [f"dim_{i}" for i in range(grid.ndim)]
        axes = axes_meta.get("axes")

        idx = np.array(list(np.ndindex(*grid.shape)))
        if axes and len(axes) == grid.ndim:
            mapped = np.stack([np.array(axes[j])[idx[:, j]] for j in range(grid.ndim)], axis=-1)
        else:
            mapped = idx

        df_grid = pd.DataFrame(mapped, columns=param_names)
        df_grid["result"] = grid.flatten()

        var_path = pse_dir / "results" / "pse_grid_variances.pkl"
        if var_path.exists():
            with open(var_path, "rb") as fh:
                var_grid = pickle.load(fh)
            variances = var_grid.flatten()
            df_grid["sigma"] = np.sqrt(np.where(variances >= 0, variances, np.nan))

        st.subheader("Grid results")
        st.dataframe(df_grid, hide_index=False, width='stretch')
        st.download_button(
            label="Download CSV",
            data=df_grid.to_csv(index=False),
            file_name="pse_grid_results.csv",
            mime="text/csv",
        )

    else:
        st.info("No results yet.")

    # Plots
    plot_dir = pse_dir / "plots"
    if plot_dir.is_dir():
        pngs = sorted(plot_dir.glob("*.png"))
        if pngs:
            st.subheader("Plots")
            for png in pngs:
                try:
                    st.image(str(png), width='stretch')
                except FileNotFoundError:
                    pass


# ── Layout ────────────────────────────────────────────────────────────────────

server_status()
st.divider()
results_panel()

if st.button("Refresh now"):
    st.rerun()
