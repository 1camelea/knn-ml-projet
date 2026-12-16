import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st
from style import appliquer_style
from src.donnees import charger_donnees, preparer_donnees
from src.modele import entrainer_knn, evaluer_modele
from src.visualisation import tracer_matrice_confusion
from src.evaluation import comparer_scratch_vs_sklearn

appliquer_style("TP Interactif — Expérimentation complète", "🧪")

with st.sidebar:
    st.markdown("---")
    st.markdown("### ⚙️ Paramètres du modèle")
    dataset = st.selectbox("Dataset", ["wine", "iris"])
    norm = st.selectbox("Normalisation", ["zscore", "minmax", "aucune"])
    k = st.slider("Nombre de voisins (k)", 1, 20, 5)
    metric = st.selectbox("Distance", ["euclidean", "manhattan"])
    weights = st.selectbox("Pondération", ["uniform", "distance"])

X, y, classes = charger_donnees(dataset)
X_train, X_test, y_train, y_test = preparer_donnees(X, y, normalisation=norm)
modele = entrainer_knn(X_train, y_train, k=k, metric=metric, weights=weights)
res = evaluer_modele(modele, X_test, y_test, classes)

m1, m2, m3 = st.columns(3)
m1.metric("Accuracy Test", f"{res['accuracy']*100:.2f} %")
m2.metric("Échantillons Train / Test", f"{len(X_train)} / {len(X_test)}")
m3.metric("Configuration", f"k={k} | {metric} | {norm}")

c1, c2 = st.columns([1.2, 1])
with c1:
    st.subheader("Rapport de classification")
    st.dataframe(pd.DataFrame(res["rapport"]).transpose().round(3), use_container_width=True)
    st.subheader("Vérification KNNScratch vs scikit-learn")
    comp = comparer_scratch_vs_sklearn(X_train, X_test, y_train, y_test, k=k)
    st.dataframe(pd.DataFrame([comp]), use_container_width=True)

with c2:
    st.subheader("Matrice de confusion")
    st.pyplot(tracer_matrice_confusion(res["matrice_confusion"], classes))
