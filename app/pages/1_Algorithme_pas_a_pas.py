import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from style import appliquer_style

appliquer_style("Algorithme KNN pas à pas", "🧭")

st.write("Déplace le **nouveau point à classer** (étoile dorée) et observe comment ses **$k$ plus proches voisins** déterminent sa classe.")

col_ctrl, col_viz = st.columns([1, 2])
with col_ctrl:
    k = st.slider("Nombre de voisins (k)", 1, 9, 3, step=2)
    px = st.slider("Coordonnée X du nouveau point", 1.0, 9.0, 5.0, 0.2)
    py = st.slider("Coordonnée Y du nouveau point", 1.0, 9.0, 5.0, 0.2)

rng = np.random.default_rng(42)
classe_A = rng.normal(loc=[3.0, 3.5], scale=1.1, size=(12, 2))
classe_B = rng.normal(loc=[6.8, 6.5], scale=1.1, size=(12, 2))
X_points = np.vstack([classe_A, classe_B])
y_labels = np.array(["Classe A"] * 12 + ["Classe B"] * 12)

nouveau_point = np.array([px, py])
distances = np.linalg.norm(X_points - nouveau_point, axis=1)
indices_voisins = np.argsort(distances)[:k]
voisins_classes = y_labels[indices_voisins]

votes_A = int(np.sum(voisins_classes == "Classe A"))
votes_B = int(np.sum(voisins_classes == "Classe B"))
prediction = "Classe A" if votes_A > votes_B else "Classe B"

with col_ctrl:
    st.markdown("---")
    st.metric("Prédiction du modèle", prediction)
    st.write(f"🔵 **Votes Classe A :** {votes_A} / {k}")
    st.write(f"🔴 **Votes Classe B :** {votes_B} / {k}")

with col_viz:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(classe_A[:, 0], classe_A[:, 1], c="#2563EB", s=80, label="Classe A")
    ax.scatter(classe_B[:, 0], classe_B[:, 1], c="#DC2626", s=80, label="Classe B")
    for idx in indices_voisins:
        ax.plot([px, X_points[idx, 0]], [py, X_points[idx, 1]], "k--", alpha=0.6)
        ax.scatter(X_points[idx, 0], X_points[idx, 1], s=220, facecolors="none", edgecolors="#F59E0B", linewidths=2)
    ax.scatter(px, py, c="#F59E0B", marker="*", s=350, edgecolors="black", zorder=5, label="Nouveau point")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title(f"Sélection des {k} plus proches voisins (distance euclidienne)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
