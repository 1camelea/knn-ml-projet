try:
    import streamlit as st
    cache_fn = st.cache_data
except Exception:
    cache_fn = lambda f: f

