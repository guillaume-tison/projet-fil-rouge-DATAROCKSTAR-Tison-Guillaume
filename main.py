"""Point d'entrée : python -m streamlit run main.py.

Cette démonstration pédagogique est accessible sans compte. Les anciens modules
connexion et base de données sont conservés, mais ne sont pas appelés ici.
"""
import streamlit as st
from src.controllers.failure_controller import resources
from src.views import home, dataset, analysis, detection, conclusion, training

st.set_page_config(page_title='Détection de panne | Guillaume Tison', page_icon='⚙️', layout='wide')
mode = st.sidebar.selectbox('Mode', ['Utilisateur', 'Complet'], key='app_mode')
pages = ['Détection', 'Entraînement et modèles']
if mode == 'Complet':
    pages = ['Présentation', 'Données', 'Entraînement et modèles',
             'Performances', 'Détection', 'Conclusion']
if st.session_state.get('navigation_page') not in pages:
    st.session_state['navigation_page'] = pages[0]

st.sidebar.title('Détection de panne')
st.sidebar.caption('Projet fil rouge · Guillaume Tison')
page = st.sidebar.radio('Navigation', pages, key='navigation_page')
st.sidebar.info('Démonstration pédagogique : scores non calibrés, sans horizon temporel.')
try:
    data, bundle, report = resources()  # Lire les fichiers, sans entraînement au démarrage.
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()
views = {'Présentation': home, 'Données': dataset, 'Performances': analysis,
         'Détection': detection, 'Conclusion': conclusion, 'Entraînement et modèles': training}
st.sidebar.caption(f'Modèle actif · {bundle["nom_modele"]} · {bundle.get("version_id", "modèle initial")}')
views[page].load_view(data, bundle, report)  # Déléguer l'affichage à la vue sélectionnée.
