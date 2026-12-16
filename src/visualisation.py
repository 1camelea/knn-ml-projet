import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier


def tracer_matrice_confusion(matrice, noms_classes):
    """
    Crée et retourne une figure matplotlib de la matrice de confusion.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrice, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(noms_classes)))
    ax.set_yticks(np.arange(len(noms_classes)))
    ax.set_xticklabels(noms_classes, rotation=45, ha="right")
    ax.set_yticklabels(noms_classes)

    seuil = matrice.max() / 2
    for i in range(matrice.shape[0]):
        for j in range(matrice.shape[1]):
            couleur = "white" if matrice[i, j] > seuil else "black"
            ax.text(j, i, str(matrice[i, j]), ha="center", va="center", color=couleur)

    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion")
    plt.tight_layout()
    return fig


def tracer_evolution_k(df_resultats):
    """
    Trace l'évolution de l'accuracy (train et test) en fonction de k.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        df_resultats["k"],
        df_resultats["accuracy_train"],
        marker="o",
        label="Train",
    )
    ax.plot(
        df_resultats["k"],
        df_resultats["accuracy_test"],
        marker="s",
        label="Test",
    )

    ax.set_xticks(df_resultats["k"])
    ax.set_xlabel("Nombre de voisins (k)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Impact du paramètre k sur les performances")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    return fig


def tracer_frontieres_decision(
    X_train, y_train, noms_classes, k=5, metric="euclidean", weights="uniform"
):
    """
    Trace les frontières de décision 2D en utilisant les deux premières colonnes de X_train.
    """
    col1, col2 = X_train.columns[0], X_train.columns[1]
    X_2d = X_train[[col1, col2]].values

    modele_2d = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
    modele_2d.fit(X_2d, y_train)

    x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
    y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))

    Z = modele_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")

    for idx, nom in enumerate(noms_classes):
        points = X_2d[y_train == idx]
        ax.scatter(points[:, 0], points[:, 1], label=nom, edgecolors="k")

    ax.set_xlabel(col1)
    ax.set_ylabel(col2)
    ax.set_title(f"Frontières de décision KNN (k={k})")
    ax.legend()
    plt.tight_layout()
    return fig
