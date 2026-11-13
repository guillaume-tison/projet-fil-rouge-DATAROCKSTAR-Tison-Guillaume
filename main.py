"""Point d'entrée : python -m streamlit run main.py.

Cette démonstration pédagogique est accessible sans compte. Les anciens modules
connexion et base de données sont conservés, mais ne sont pas appelés ici.
"""
import streamlit as st
from src.controllers.failure_controller import resources
from src.views import home, dataset, analysis, detection, conclusion

st.set_page_config(page_title='Détection de panne | Guillaume Tison', page_icon='⚙️', layout='wide')
st.sidebar.title('Détection de panne')
st.sidebar.caption('Projet fil rouge · Guillaume Tison')
page = st.sidebar.radio('Navigation', ['Présentation', 'Données', 'Performances', 'Détection', 'Conclusion'])
st.sidebar.info('Démonstration pédagogique : scores non calibrés, sans horizon temporel.')
try:
    data, bundle, report = resources()  # Lire les fichiers, sans entraînement au démarrage.
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()
views = {'Présentation': home, 'Données': dataset, 'Performances': analysis,
         'Détection': detection, 'Conclusion': conclusion}
views[page].load_view(data, bundle, report)  # Déléguer l'affichage à la vue sélectionnée.
