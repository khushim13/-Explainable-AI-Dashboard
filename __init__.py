"""
modules/__init__.py

These modules are designed to run EXCLUSIVELY within a Streamlit session.
They use @st.cache_resource for memory management and will NOT instantiate
any ML models if imported outside of a running Streamlit server.

Usage:
    streamlit run app.py        ✅ Correct
    python modules/bias.py      ❌ Will NOT load any models
"""
