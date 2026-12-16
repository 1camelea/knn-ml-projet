try:
    import streamlit as st
    cache_fn = st.cache_data
except Exception:
    cache_fn = lambda f: f

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import streamlit as st

@st.cache_data
def charger_donnees_cache(nom_dataset):
    return charger_donnees(nom_dataset)


@cache_fn
def charger_donnees(nom_dataset="iris"):
    """
    Charge le jeu de données 'iris' ou 'wine' depuis scikit-learn.
    Retourne X (DataFrame), y (Series), noms_classes (list).
    """
    if nom_dataset.lower() == "iris":
        data = load_iris()
    elif nom_dataset.lower() == "wine":
        data = load_wine()
    else:
        raise ValueError("Dataset non reconnu. Choisir 'iris' ou 'wine'.")

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    noms_classes = list(data.target_names)
    return X, y, noms_classes


def explorer_donnees(X, y, noms_classes):
    """
    Retourne un dictionnaire contenant les infos d'exploration :
    dimensions, valeurs manquantes, répartition des classes et statistiques.
    """
    repartition = y.value_counts().sort_index()
    repartition.index = [noms_classes[i] for i in repartition.index]

    return {
        "dimensions": X.shape,
        "valeurs_manquantes": int(X.isnull().sum().sum()),
        "repartition_classes": repartition,
        "statistiques": X.describe().round(2),
    }


@cache_fn
def preparer_donnees(X, y, test_size=0.2, normalisation="aucune", random_state=42):
    """
    Sépare les données en train/test avec random_state fixé (stratifié),
    puis applique la normalisation demandée ('aucune', 'minmax', 'zscore').
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if normalisation == "minmax":
        scaler = MinMaxScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
        X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    elif normalisation == "zscore":
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
        X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    elif normalisation == "aucune":
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
    else:
        raise ValueError("Normalisation invalide. Choisir 'aucune', 'minmax' ou 'zscore'.")

    return X_train, X_test, y_train.reset_index(drop=True), y_test.reset_index(drop=True)
