import os
from pathlib import Path
import streamlit as st
import uuid

from pse import configuration
from pse.roadmap import streamlit_components as roadmap_components

st.write("""
# QCMD Phase Space Exploration
Configure and monitor ROADMAP's externally driven point service.
Start BrokerGpServer separately and select its HTTP port in the sidebar.

## The App File System
The Phasespace Explorer uses the ROADMAP datamanager for file storage. See the File System tab.
""")

st.divider()

# first initialization
if 'first_intialization' not in st.session_state:
    st.session_state['first_intialization'] = True

    st.session_state["data_folders_ready"] = False
    st.session_state['pse_dir'] = None
    st.session_state.user_root_dir = Path.home() / "app_data"

    st.session_state.cfg = configuration.load_persistent_cfg()
    # initialize some widgets
    # force rerendering of toggle widgets
    st.session_state['rpse_key'] = str(uuid.uuid4())
    st.session_state['ppse_key'] = str(uuid.uuid4())
    st.session_state['update_counter'] = 0
    app_functions_dir = os.path.join(str(Path(__file__).parent), 'pse')
    st.session_state['app_functions_dir'] = app_functions_dir

roadmap_components.server_connection()
