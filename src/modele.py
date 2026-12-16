import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def entrainer_knn(X_train, y_train, k=5, metric="euclidean", weights="uniform"):
    """
    Entraîne un modèle K-Nearest Neighbors avec les paramètres choisis.
    """
    modele = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
    modele.fit(X_train, y_train)
    return modele


def evaluer_modele(modele, X_test, y_test, noms_classes):
    """
    Évalue le modèle sur l'ensemble de test et retourne un dictionnaire de métriques.
    """
    y_pred = modele.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrice = confusion_matrix(y_test, y_pred)
    rapport = classification_report(
        y_test, y_pred, target_names=noms_classes, output_dict=True
    )

    return {
        "y_pred": y_pred,
        "accuracy": round(accuracy, 4),
        "matrice_confusion": matrice,
        "rapport": rapport,
    }


def evaluer_plage_k(
    X_train, X_test, y_train, y_test, k_max=20, metric="euclidean", weights="uniform"
):
    """
    Teste plusieurs valeurs de k (de 1 à k_max) et retourne un DataFrame
    comparant les scores train et test.
    """
    resultats = []

    for k in range(1, k_max + 1):
        modele = entrainer_knn(X_train, y_train, k=k, metric=metric, weights=weights)
        score_train = accuracy_score(y_train, modele.predict(X_train))
        score_test = accuracy_score(y_test, modele.predict(X_test))

        resultats.append(
            {
                "k": k,
                "accuracy_train": round(score_train, 4),
                "accuracy_test": round(score_test, 4),
            }
        )

    return pd.DataFrame(resultats)
