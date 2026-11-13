"""Présentation du problème et du protocole d'évaluation."""
import streamlit as st


def load_view(data, bundle, report):
    st.title('Détecter les pannes à partir des capteurs')
    st.markdown('Analyser neuf mesures pour distinguer **fonctionnement normal** et **panne**.')
    first, second, third = st.columns(3)
    first.metric('Observations après nettoyage', len(data))
    second.metric('Variables explicatives', 9)
    third.metric('Modèle retenu', bundle['nom_modele'])
    st.subheader('De la mesure à la décision')
    st.markdown('1. Saisir les mesures ou importer un CSV.\n2. Calculer un score de panne.\n3. Comparer ce score au seuil fixé sur validation.')
    st.info('Le seuil retenu est de {:.1%}. Une absence d’alerte ne garantit pas une absence de panne.'.format(bundle['seuil']))
    st.subheader('Un protocole en trois ensembles')
    st.table({'Ensemble': ['Entraînement', 'Validation', 'Test final'],
              'Observations': [len(report['split'][key]) for key in ['train', 'validation', 'test']],
              'Rôle': ['Comparer les modèles en CV 5 plis', 'Choisir le seuil', 'Évaluer le modèle et le seuil figés']})
    st.warning('Ce dataset ne contient ni dates ni identifiants machines. Il ne permet pas de démontrer une prédiction de panne à sept jours, ni une généralisation à de nouvelles machines.')
    with st.expander('Comprendre le code pour la présentation'):
        st.markdown('**Modèle** : données et calcul des prédictions. **Contrôleur** : chargement des ressources. **Vue** : affichage Streamlit. `src/train.py` effectue l’apprentissage séparément.')
