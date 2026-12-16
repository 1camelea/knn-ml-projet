import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from src.donnees import preparer_donnees
from src.knn_scratch import KNNScratch

try:
    import streamlit as st
    cache_fn = st.cache_data
except Exception:
    cache_fn = lambda f: f

@cache_fn
def comparer_normalisations(X, y, k=5, metric="euclidean"):
    resultats = []
    for mode in ["aucune", "minmax", "zscore"]:
        X_train, X_test, y_train, y_test = preparer_donnees(X, y, normalisation=mode)
        debut = time.perf_counter()
        clf = KNeighborsClassifier(n_neighbors=k, metric=metric)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        duree_ms = (time.perf_counter() - debut) * 1000
        resultats.append({
            "normalisation": mode,
            "accuracy_test": round(accuracy_score(y_test, y_pred), 4),
            "temps_ms": round(duree_ms, 2)
        })
    return pd.DataFrame(resultats)

@cache_fn
def validation_croisee_knn(X, y, k=5, normalisation="zscore", n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        if normalisation == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
        elif normalisation == "zscore":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
        clf = KNeighborsClassifier(n_neighbors=k)
        clf.fit(X_tr, y_tr)
        scores.append(round(accuracy_score(y_te, clf.predict(X_te)), 4))
    return {
        "scores_folds": scores,
        "moyenne": round(float(np.mean(scores)), 4),
        "ecart_type": round(float(np.std(scores)), 4)
    }

@cache_fn
def comparer_scratch_vs_sklearn(X_train, X_test, y_train, y_test, k=5):
    t0 = time.perf_counter()
    scratch = KNNScratch(k=k)
    scratch.fit(np.asarray(X_train), np.asarray(y_train))
    pred_scratch = scratch.predict(np.asarray(X_test))
    t_scratch = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    sk = KNeighborsClassifier(n_neighbors=k)
    sk.fit(X_train, y_train)
    pred_sk = sk.predict(X_test)
    t_sk = (time.perf_counter() - t1) * 1000

    return {
        "accuracy_scratch": round(accuracy_score(y_test, pred_scratch), 4),
        "accuracy_sklearn": round(accuracy_score(y_test, pred_sk), 4),
        "taux_accord_predictions": round(float(np.mean(pred_scratch == pred_sk)), 4),
        "temps_scratch_ms": round(t_scratch, 2),
        "temps_sklearn_ms": round(t_sk, 2)
    }
