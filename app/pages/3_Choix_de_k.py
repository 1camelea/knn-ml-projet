import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from style import appliquer_style
from src.donnees import charger_donnees, preparer_donnees
from src.modele import evaluer_plage_k
from src.visualisation import tracer_evolution_k, tracer_frontieres_decision

appliquer_style("Choix optimal du paramètre k", "🎛️")

col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    dataset = st.selectbox("Jeu de données", ["iris", "wine"])
with col_opt2:
    k_choisi = st.slider("Valeur de k (frontière de décision 2D)", 1, 20, 5)

X, y, classes = charger_donnees(dataset)
X_train, X_test, y_train, y_test = preparer_donnees(X, y, normalisation="zscore")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Courbe d'accuracy / erreur selon k")
    df_k = evaluer_plage_k(X_train, X_test, y_train, y_test, k_max=20)
    st.pyplot(tracer_evolution_k(df_k))
    st.caption("Un k très petit (k=1) favorise le surapprentissage ; un k trop grand lisse excessivement les frontières.")

with c2:
    st.subheader(f"Frontières de décision (k={k_choisi})")
    st.pyplot(tracer_frontieres_decision(X_train, y_train, classes, k=k_choisi))
