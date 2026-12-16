import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from style import appliquer_style

appliquer_style("Avantages, Limites et Applications", "⚖️")

c1, c2 = st.columns(2)
with c1:
    st.success("### ✅ Avantages du KNN")
    st.markdown("""
    - **Simplicité et intuitivité** : facile à comprendre, implémenter et expliquer.
    - **Aucun entraînement coûteux** : ajout immédiat de nouvelles données sans réentraîner un modèle.
    - **Flexibilité** : s'adapte naturellement aux frontières de décision non linéaires et multi-classes.
    """)

with c2:
    st.error("### ⚠️ Limites et précautions")
    st.markdown("""
    - **Coût en prédiction ($O(N \cdot d)$)** : lent sur de très grands volumes de données car il calcule toutes les distances à chaque prédiction.
    - **Malédiction de la dimension** : en haute dimension, les distances entre points deviennent presque identiques.
    - **Sensibilité aux échelles et aux outliers** : nécessite une normalisation rigoureuse et un choix adapté de $k$.
    """)

st.markdown("---")
st.info("### 🌍 Applications concrètes")
st.markdown("""
- **Systèmes de recommandation** : suggérer des films ou produits appréciés par des utilisateurs au profil similaire.
- **Santé et diagnostic médical** : comparer les constantes d'un patient à des cas cliniques historiques.
- **Vision par ordinateur & OCR** : reconnaissance de caractères manuscrits ou classification d'images simples.
- **Détection d'anomalies** : repérer des transactions bancaires atypiques éloignées des comportements habituels.
""")
