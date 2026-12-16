import time
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from src.donnees import preparer_donnees
from src.modele import entrainer_knn
from src.knn_scratch import KNNScratch


def comparer_normalisations(X, y, k=5, metric="euclidean", weights="uniform"):
    """
    Compare les performances (accuracy test et temps) selon la normalisation :
    'aucune', 'minmax' et 'zscore'.
    """
    resultats = []
    for norm in ["aucune", "minmax", "zscore"]:
        X_tr, X_te, y_tr, y_te = preparer_donnees(X, y, normalisation=norm)
        debut = time.perf_counter()
        modele = entrainer_knn(X_tr, y_tr, k=k, metric=metric, weights=weights)
        y_pred = modele.predict(X_te)
        duree_ms = (time.perf_counter() - debut) * 1000

        resultats.append(
            {
                "normalisation": norm,
                "accuracy_test": round(accuracy_score(y_te, y_pred), 4),
                "temps_ms": round(duree_ms, 2),
            }
        )
    return pd.DataFrame(resultats)


def validation_croisee_knn(X, y, k=5, normalisation="zscore", n_splits=5, metric="euclidean"):
    """
    Effectue une validation croisée stratifiée (sans fuite de données via Pipeline).
    """
    etapes = []
    if normalisation == "minmax":
        etapes.append(("scaler", MinMaxScaler()))
    elif normalisation == "zscore":
        etapes.append(("scaler", StandardScaler()))

    etapes.append(("knn", KNeighborsClassifier(n_neighbors=k, metric=metric)))
    pipeline = Pipeline(etapes)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    return {
        "scores_folds": [round(float(s), 4) for s in scores],
        "moyenne": round(float(scores.mean()), 4),
        "ecart_type": round(float(scores.std()), 4),
    }


def comparer_scratch_vs_sklearn(X_train, X_test, y_train, y_test, k=5, metric="euclidean"):
    """
    Compare les prédictions, l'accuracy et le temps d'exécution entre
    KNNScratch et scikit-learn.
    """
    # 1. Version Scratch
    t0 = time.perf_counter()
    knn_maison = KNNScratch(k=k, metric=metric).fit(X_train, y_train)
    pred_maison = knn_maison.predict(X_test)
    t_maison = (time.perf_counter() - t0) * 1000

    # 2. Version Scikit-Learn
    t1 = time.perf_counter()
    knn_sk = entrainer_knn(X_train, y_train, k=k, metric=metric)
    pred_sk = knn_sk.predict(X_test)
    t_sk = (time.perf_counter() - t1) * 1000

    taux_accord = float((pred_maison == pred_sk).mean())

    return {
        "accuracy_scratch": round(accuracy_score(y_test, pred_maison), 4),
        "accuracy_sklearn": round(accuracy_score(y_test, pred_sk), 4),
        "taux_accord_predictions": round(taux_accord, 4),
        "temps_scratch_ms": round(t_maison, 2),
        "temps_sklearn_ms": round(t_sk, 2),
    }
