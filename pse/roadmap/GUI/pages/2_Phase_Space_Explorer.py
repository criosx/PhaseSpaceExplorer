import streamlit as st

from pse import streamlit_components
from pse import configuration
from pse.roadmap import streamlit_components as roadmap_components

roadmap_components.server_connection()
streamlit_components.start_of_script_business()

st.write("""
# Job Monitor
""")
with (st.expander('Monitor')):
    streamlit_components.monitor()

idle = st.session_state.get('pse_jobs_status', 'idle') == 'idle'
kwargs = None
if idle:
    if (not st.session_state.get('data_folders_ready', False)
            or st.session_state.get('pse_dir') is None):
        st.info("Set up project folders in the File System tab before configuring PSE.")
        st.stop()

    st.write("""
    # Setup
    """)
    with st.expander('Setup'):
        st.write("""
        ## PSE Directory
        """)
        streamlit_components.pse_directory()
        st.write("""
        ## Parameters
        ### Model Fit
        """)
        streamlit_components.parameter_input()

    if 'opt_pars' in st.session_state:
        if not any(st.session_state['opt_pars']['optimize']):
            st.warning("Please, select at least on parameter to optimize before starting PSE.")
            st.stop()
        else:
            kwargs = {'exp_par': st.session_state['opt_pars']}
    else:
        kwargs = {}

st.write("""
# Run Control
""")
roadmap_components.run_control(configuration=configuration, kwargs=kwargs)

if idle:
    streamlit_components.end_of_script_business()
