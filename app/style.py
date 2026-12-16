import sys
from pathlib import Path
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

def appliquer_style(titre_page, icone="🎯"):
    st.set_page_config(page_title=f"{titre_page} | Projet KNN", page_icon=icone, layout="wide")
    st.markdown("""
    <style>
        .main-header {
            background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
            padding: 1.2rem 1.5rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 1.5rem;
        }
        .main-header h1 { margin: 0; font-size: 1.8rem; }
        .main-header p { margin: 0.3rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }
    </style>
    """, unsafe_allow_html=True)
    st.markdown(f'<div class="main-header"><h1>{icone} {titre_page}</h1><p>Module Machine Learning — ARIRI Camelea & BOUJADI Ihssane</p></div>', unsafe_allow_html=True)
    st.sidebar.markdown("### 📌 Navigation du projet")
    st.sidebar.info("Binôme : **ARIRI Camelea** & **BOUJADI Ihssane**\n\nProfesseure : **Imane LMATI**")
