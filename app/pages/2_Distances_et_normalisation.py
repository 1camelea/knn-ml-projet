import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from style import appliquer_style
from src.donnees import charger_donnees, preparer_donnees
from src.evaluation import comparer_normalisations

appliquer_style("Distances et Normalisation", "📏")

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Métriques de distance")
    st.latex(r"d_{\text{Euclidienne}}(x, y) = \sqrt{\sum_{i=1}^{n} (x_i - y_i)^2}")
    st.latex(r"d_{\text{Manhattan}}(x, y) = \sum_{i=1}^{n} |x_i - y_i|")
    st.latex(r"d_{\text{Minkowski}}(x, y) = \left(\sum_{i=1}^{n} |x_i - y_i|^p\right)^{1/p}")

with col2:
    st.subheader("2. Pourquoi normaliser ?")
    st.write("""
    Sur le jeu **Wine**, la variable `proline` va de **278 à 1680**, alors que `nonflavanoid_phenols` reste entre **0.13 et 0.66**.
    Sans mise à l'échelle, `proline` écrase toutes les autres variables dans le calcul des distances.
    """)
    st.latex(r"X_{\text{MinMax}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}} \qquad X_{\text{Z-score}} = \frac{X - \mu}{\sigma}")

st.markdown("---")
st.subheader("3. Comparaison expérimentale sur Wine")
k_val = st.slider("Choisir k pour comparer les normalisations", 1, 15, 5)
X_wine, y_wine, classes_wine = charger_donnees("wine")
df_res = comparer_normalisations(X_wine, y_wine, k=k_val)

c_tab, c_plot = st.columns([1, 1.5])
with c_tab:
    st.dataframe(df_res, use_container_width=True)
with c_plot:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(df_res["normalisation"], df_res["accuracy_test"] * 100, color=["#94A3B8", "#10B981", "#2563EB"])
    ax.set_ylabel("Accuracy Test (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Impact de la normalisation sur Wine (k={k_val})")
    for i, v in enumerate(df_res["accuracy_test"] * 100):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
    st.pyplot(fig)
