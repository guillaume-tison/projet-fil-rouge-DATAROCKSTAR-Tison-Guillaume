"""Point d'entrée : python -m streamlit run main.py.

Cette démonstration pédagogique est accessible sans compte. Les anciens modules
connexion et base de données sont conservés, mais ne sont pas appelés ici.
"""
import streamlit as st
from src.controllers.failure_controller import resources
from src.views import home, dataset, analysis, detection, conclusion, training
from src.views.language import tr

PAGE_LABELS = {
    'Présentation': 'Overview',
    'Données': 'Data',
    'Entraînement et modèles': 'Training and models',
    'Performances': 'Performance',
    'Détection': 'Detection',
    'Conclusion': 'Conclusion',
}
LANGUAGES = {'fr': 'Français', 'en': 'English'}

st.set_page_config(page_title='Détection de panne | Guillaume Tison', page_icon='⚙️', layout='wide')
with st.container(horizontal_alignment='right'):
    st.selectbox('Langue / Language', LANGUAGES.keys(), format_func=LANGUAGES.__getitem__,
                 key='display_language', width=165, label_visibility='collapsed')
mode = st.sidebar.selectbox(
    'Mode', ['Utilisateur', 'Complet'], key='app_mode',
    format_func=lambda value: tr(value, {'Utilisateur': 'Standard', 'Complet': 'Full'}[value]),
)
pages = ['Détection', 'Entraînement et modèles']
if mode == 'Complet':
    pages = ['Présentation', 'Données', 'Entraînement et modèles',
             'Performances', 'Détection', 'Conclusion']
if st.session_state.get('navigation_page') not in pages:
    st.session_state['navigation_page'] = pages[0]

st.sidebar.title(tr('Détection de panne', 'Failure detection'))
st.sidebar.caption(tr('Projet fil rouge · Guillaume Tison', 'Capstone project · Guillaume Tison'))
page = st.sidebar.radio(
    'Navigation', pages, key='navigation_page',
    format_func=lambda value: tr(value, PAGE_LABELS[value]),
)
st.sidebar.info(tr('Démonstration pédagogique : scores non calibrés, sans horizon temporel.', 'Educational demo: uncalibrated scores with no time horizon.'))
try:
    data, bundle, report = resources()  # Lire les fichiers, sans entraînement au démarrage.
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()
views = {'Présentation': home, 'Données': dataset, 'Performances': analysis,
         'Détection': detection, 'Conclusion': conclusion, 'Entraînement et modèles': training}
version = bundle.get('version_id', tr('modèle initial', 'initial model'))
st.sidebar.caption(f'{tr("Modèle actif", "Active model")} · {bundle["nom_modele"]} · {version}')
views[page].load_view(data, bundle, report)  # Déléguer l'affichage à la vue sélectionnée.
