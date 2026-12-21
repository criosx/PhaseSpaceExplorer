import streamlit as st

from pse import streamlit_components
from pse import configuration

streamlit_components.start_of_script_business()

st.write("""
# Job Monitor
""")
with (st.expander('Monitor')):
    streamlit_components.monitor()

kwargs = None
if (st.session_state['pse_jobs_status'] == 'idle'
        and st.session_state.get('data_folders_ready', False)
        and st.session_state.get('cfg') is not None):
    if st.session_state.get('pse_dir') is None:
        st.info('Set up project folders in the File System tab before configuring PSE.')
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
        kwargs = {'exp_par': st.session_state['opt_pars']}

st.write("""
# Run Control
""")
streamlit_components.run_control(configuration=configuration, kwargs=kwargs)

if (st.session_state['pse_jobs_status'] == 'idle'
        and st.session_state.get('data_folders_ready', False)
        and st.session_state.get('cfg') is not None):
    streamlit_components.end_of_script_business()
