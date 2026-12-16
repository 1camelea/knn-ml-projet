import numpy as np
from collections import Counter


class KNNScratch:
    """
    Implémentation de l'algorithme K-Nearest Neighbors (KNN) sans scikit-learn.
    """

    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Mémorise les données d'entraînement sous forme de tableaux NumPy."""
        self.X_train = np.asarray(X_train, dtype=float)
        self.y_train = np.asarray(y_train)
        return self

    def _calculer_distances(self, x):
        """Calcule la distance entre un point x et tous les points de X_train."""
        if self.metric == "euclidean":
            return np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        elif self.metric == "manhattan":
            return np.sum(np.abs(self.X_train - x), axis=1)
        else:
            raise ValueError("Métrique invalide. Choisir 'euclidean' ou 'manhattan'.")

    def _predire_point(self, x):
        """Prédit la classe d'un seul échantillon x."""
        distances = self._calculer_distances(x)
        indices_voisins = np.argsort(distances)[: self.k]
        labels_voisins = self.y_train[indices_voisins]

        if self.weights == "uniform":
            vote = Counter(labels_voisins).most_common(1)
            return vote[0][0]

        elif self.weights == "distance":
            distances_voisins = distances[indices_voisins]
            scores_classes = {}
            for label, dist in zip(labels_voisins, distances_voisins):
                poids = 1.0 / (dist + 1e-10)  # Évite la division par zéro
                scores_classes[label] = scores_classes.get(label, 0.0) + poids
            return max(scores_classes, key=scores_classes.get)

        else:
            raise ValueError("Pondération invalide. Choisir 'uniform' ou 'distance'.")

    def predict(self, X_test):
        """Prédit les classes pour un ensemble d'échantillons X_test."""
        X_test_arr = np.asarray(X_test, dtype=float)
        predictions = [self._predire_point(x) for x in X_test_arr]
        return np.array(predictions)
