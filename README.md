# 🎯 Classification Interactive avec K-Nearest Neighbors (KNN)

🌐 **Application interactive en ligne :** [https://knn-ml-projet.streamlit.app/](https://knn-ml-projet.streamlit.app/)

Ce projet implémente et explore l'algorithme de classification **K-Nearest Neighbors (KNN)** sur les jeux de données classiques **Iris** et **Wine**. Il met en évidence l'impact crucial du prétraitement des données (normalisation) et du choix des hyperparamètres sur les performances du modèle, à travers une architecture modulaire et une application web interactive **Streamlit**.

## 📁 Structure du projet

```text
knn-ml-projet/
├── app/
│   ├── Accueil.py          # Application principale Streamlit
│   └── pages/              # Pages complémentaires (extensible)
├── docs/                   # Documentation du projet
├── notebooks/              # Notebooks Jupyter d'exploration et d'expérimentation
├── presentation/           # Supports de présentation
├── src/
│   ├── donnees.py          # Chargement, exploration et séparation train/test (normalisation)
│   ├── modele.py           # Entraînement KNN, évaluation et recherche de k optimal
│   ├── visualisation.py    # Graphiques Matplotlib (matrice de confusion, courbes, frontières 2D)
│   ├── knn_scratch.py      # Implémentation KNN sans scikit-learn
│   └── evaluation.py       # Utilitaires d'évaluation complémentaires
├── requirements.txt        # Dépendances Python du projet
└── README.md               # Documentation principale
```

## ✨ Fonctionnalités principales

1. **Prétraitement des données (`src/donnees.py`)** :
   - Chargement des datasets `iris` et `wine`.
   - Séparation stratifiée Train / Test (`random_state=42`).
   - Application sans fuite de données (*data leakage*) de trois modes de mise à l'échelle : `aucune`, `minmax` (MinMaxScaler) et `zscore` (StandardScaler).

2. **Modélisation & Optimisation (`src/modele.py`)** :
   - Entraînement configurable (`n_neighbors`, métrique `euclidean` ou `manhattan`, pondération `uniform` ou `distance`).
   - Évaluation complète : *accuracy*, matrice de confusion, précision, rappel et F1-score.
   - Analyse de sensibilité du paramètre $k$ (de $1$ à $20$) pour détecter le surapprentissage (*overfitting*).

3. **Visualisations & Interface Interactive (`src/visualisation.py` & `app/Accueil.py`)** :
   - Tableau de bord interactif permettant de modifier les hyperparamètres en temps réel et d'observer immédiatement l'impact sur les frontières de décision et les scores.

## 🚀 Installation et Lancement

### 1. Cloner le dépôt
```bash
git clone https://github.com/1camelea/knn-ml-projet.git
cd knn-ml-projet
```

### 2. Créer et activer l'environnement Python
Avec Conda :
```bash
conda create -n knn-projet python=3.11 -y
conda activate knn-projet
pip install -r requirements.txt
```

### 3. Lancer l'application Streamlit
Depuis la racine du projet :
```bash
streamlit run app/Accueil.py
```
L'interface s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

## 📊 Aperçu des résultats obtenus

Sur le jeu de données **Wine** (découpage 80/20, $k = 5$, distance euclidienne) :
- **Sans normalisation (`aucune`)** : **80,56 %** d'accuracy (les variables à forte amplitude comme la proline dominent le calcul des distances).
- **Avec standardisation (`zscore`)** : **97,22 %** d'accuracy (toutes les variables contribuent équitablement au calcul de proximité).
- **Avec normalisation Min-Max (`minmax`)** : **100 %** d'accuracy sur le jeu de test.

---
**Binôme :** ARIRI Camelea & BOUJADI Ihssane | **Module :** Machine Learning - Professeure Imane LMATI
