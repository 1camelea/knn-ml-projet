import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd

from src.donnees import charger_donnees, explorer_donnees, preparer_donnees
from src.modele import entrainer_knn, evaluer_modele, evaluer_plage_k
from src.visualisation import (
    tracer_matrice_confusion,
    tracer_evolution_k,
    tracer_frontieres_decision,
)
from src.evaluation import (
    comparer_scratch_vs_sklearn,
    comparer_normalisations,
    validation_croisee_knn,
)

st.set_page_config(page_title="Exploration KNN", page_icon="🎯", layout="wide")

st.title("🎯 Classification Interactive avec K-Nearest Neighbors (KNN)")
st.markdown(
    "Explorez l'impact des hyperparamètres et de la normalisation sur les performances du modèle KNN."
)

# --- BARRE LATÉRALE (PARAMÈTRES) ---
st.sidebar.header("⚙️ Configuration du modèle")

dataset_nom = st.sidebar.selectbox("Jeu de données", ["iris", "wine"], index=1)
normalisation = st.sidebar.selectbox(
    "Normalisation",
    ["aucune", "minmax", "zscore"],
    index=2,
    help="Essentiel pour éviter qu'une variable à grande échelle domine la distance.",
)
test_size = st.sidebar.slider("Proportion de test", 0.1, 0.4, 0.2, step=0.05)

st.sidebar.divider()
st.sidebar.subheader("Hyperparamètres KNN")

k = st.sidebar.slider("Nombre de voisins (k)", 1, 20, 5)
metric = st.sidebar.selectbox("Métrique de distance", ["euclidean", "manhattan"])
weights = st.sidebar.selectbox(
    "Pondération des votes",
    ["uniform", "distance"],
    help="'uniform' : vote égal. 'distance' : les plus proches ont plus de poids.",
)

# --- CHARGEMENT & PRÉPARATION ---
X, y, noms_classes = charger_donnees(dataset_nom)
infos_explo = explorer_donnees(X, y, noms_classes)
X_train, X_test, y_train, y_test = preparer_donnees(
    X, y, test_size=test_size, normalisation=normalisation
)

# --- ENTRAÎNEMENT & ÉVALUATION ---
modele = entrainer_knn(X_train, y_train, k=k, metric=metric, weights=weights)
resultats = evaluer_modele(modele, X_test, y_test, noms_classes)

# --- ONGLETS DE L'INTERFACE ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Performances & Matrice",
        "📈 Optimisation de k",
        "🗂️ Exploration des données",
        "⚖️ Comparaisons & Scratch",
    ]
)

with tab1:
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    col_kpi1.metric("Accuracy (Test)", f"{resultats['accuracy'] * 100:.2f} %")
    col_kpi2.metric("Échantillons Train / Test", f"{len(X_train)} / {len(X_test)}")
    col_kpi3.metric("Normalisation active", normalisation.upper())

    st.divider()
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.subheader("Matrice de confusion")
        fig_cm = tracer_matrice_confusion(resultats["matrice_confusion"], noms_classes)
        st.pyplot(fig_cm)

    with col_g2:
        st.subheader("Frontières de décision (2 premières variables)")
        fig_fd = tracer_frontieres_decision(
            X_train, y_train, noms_classes, k=k, metric=metric, weights=weights
        )
        st.pyplot(fig_fd)

    st.subheader("Rapport de classification détaillé")
    df_rapport = pd.DataFrame(resultats["rapport"]).transpose().round(3)
    st.dataframe(df_rapport, use_container_width=True)

with tab2:
    st.subheader(f"Évolution de l'accuracy selon k (Distance : {metric}, Poids : {weights})")
    df_k = evaluer_plage_k(
        X_train, X_test, y_train, y_test, k_max=20, metric=metric, weights=weights
    )
    fig_k = tracer_evolution_k(df_k)
    st.pyplot(fig_k)

    meilleur_k = df_k.loc[df_k["accuracy_test"].idxmax()]
    st.info(
        f"💡 Sur ce découpage, la meilleure accuracy test est de **{meilleur_k['accuracy_test'] * 100:.2f} %** atteinte pour **k = {int(meilleur_k['k'])}**."
    )

with tab3:
    st.subheader(f"Aperçu du jeu de données : {dataset_nom.capitalize()}")
    c1, c2 = st.columns(2)
    c1.write(
        f"**Dimensions :** {infos_explo['dimensions'][0]} lignes × {infos_explo['dimensions'][1]} colonnes"
    )
    c2.write(f"**Valeurs manquantes :** {infos_explo['valeurs_manquantes']}")

    st.write("**Répartition des classes :**")
    st.bar_chart(infos_explo["repartition_classes"])

    st.write("**Statistiques descriptives (avant normalisation) :**")
    st.dataframe(infos_explo["statistiques"], use_container_width=True)

with tab4:
    st.subheader("🥊 Duel : KNN Scratch (NumPy) vs Scikit-Learn")
    comp_impl = comparer_scratch_vs_sklearn(
        X_train, X_test, y_train, y_test, k=k, metric=metric
    )

    c_s1, c_s2, c_s3 = st.columns(3)
    c_s1.metric(
        "Accuracy KNN Scratch",
        f"{comp_impl['accuracy_scratch'] * 100:.2f} %",
        f"{comp_impl['temps_scratch_ms']} ms",
    )
    c_s2.metric(
        "Accuracy Scikit-Learn",
        f"{comp_impl['accuracy_sklearn'] * 100:.2f} %",
        f"{comp_impl['temps_sklearn_ms']} ms",
    )
    c_s3.metric(
        "Taux d'accord des prédictions",
        f"{comp_impl['taux_accord_predictions'] * 100:.1f} %",
    )

    st.divider()
    col_comp1, col_comp2 = st.columns(2)

    with col_comp1:
        st.subheader("📏 Impact de la normalisation")
        df_norm = comparer_normalisations(X, y, k=k, metric=metric, weights=weights)
        st.dataframe(df_norm, use_container_width=True, hide_index=True)
        st.bar_chart(df_norm.set_index("normalisation")["accuracy_test"])

    with col_comp2:
        st.subheader("🔄 Validation croisée (5-Fold)")
        cv_res = validation_croisee_knn(
            X, y, k=k, normalisation=normalisation, n_splits=5, metric=metric
        )
        st.metric(
            "Accuracy moyenne (5-Fold)",
            f"{cv_res['moyenne'] * 100:.2f} %",
            f"± {cv_res['ecart_type'] * 100:.2f} %",
        )
        df_folds = pd.DataFrame(
            {
                "Fold": [f"Fold {i+1}" for i in range(len(cv_res["scores_folds"]))],
                "Accuracy": cv_res["scores_folds"],
            }
        )
        st.dataframe(df_folds, use_container_width=True, hide_index=True)
