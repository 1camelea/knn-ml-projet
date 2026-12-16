import streamlit as st
from style import appliquer_style

appliquer_style("Accueil — Classification avec K-Nearest Neighbors (KNN)", "🏠")

st.markdown("### 1. Qu'est-ce que l'algorithme KNN ?")
col1, col2 = st.columns([2, 1])
with col1:
    st.write("""
    L'algorithme des **$k$ plus proches voisins (K-Nearest Neighbors)** est une méthode d'**apprentissage supervisé** non paramétrique.
    Contrairement à d'autres modèles, il ne construit pas d'équation mathématique pendant l'entraînement : il mémorise les données et classe chaque nouveau point selon le **vote majoritaire** de ses $k$ voisins les plus proches.
    """)
    st.info("💡 **Principe clé :** *« Dis-moi qui sont tes voisins, je te dirai qui tu es. »*")

with col2:
    st.markdown("""
    **Place dans le Machine Learning :**
    - **Type :** Apprentissage supervisé
    - **Tâches :** Classification (majoritaire) et Régression (moyenne)
    - **Apprentissage :** Paresseux (*Lazy Learning*)
    """)

st.markdown("---")
st.markdown("### 2. Plan de l'application interactive")
c1, c2, c3 = st.columns(3)
with c1:
    st.success("**1. Algorithme pas à pas**\n\nSimulation visuelle en 2D avec calcul des distances et vote des voisins.")
    st.success("**4. TP Interactif**\n\nTest complet sur Iris et Wine avec matrice de confusion et rapport.")
with c2:
    st.warning("**2. Distances & Normalisation**\n\nImpact de la mise à l'échelle (Min-Max, Z-score) sur Wine.")
    st.warning("**5. Avantages & Limites**\n\nComplexité, malédiction de la dimension et sensibilité au bruit.")
with c3:
    st.info("**3. Choix du paramètre k**\n\nFrontières de décision et compromis surapprentissage / sous-apprentissage.")
