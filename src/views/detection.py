"""Saisie de capteurs et import CSV avec validation avant toute prédiction."""
import pandas as pd
import streamlit as st
from src.controllers.failure_controller import detect
from src.models.failure import FEATURES, DESCRIPTIONS, read_prediction_csv


def show_results(frame, bundle):
    """Afficher le même résultat pour une observation ou pour un lot."""
    results = detect(frame, bundle)
    alerts = int(results['alerte_panne'].sum())
    if len(results) == 1:
        st.metric('Score de panne (non calibré)', f'{results.iloc[0]["score_panne"]:.1%}')
        if alerts:
            st.warning('ALERTE PANNE — score supérieur ou égal au seuil retenu.')
        else:
            st.info('PAS D’ALERTE — cela ne garantit pas le bon fonctionnement de la machine.')
    else:
        st.metric('Alertes dans ce lot', f'{alerts} / {len(results)}')
    if results['hors_plage_entrainement'].any():
        st.warning('Certaines mesures sortent des plages d’entraînement : ces prédictions peuvent être moins fiables.')
    st.dataframe(results, use_container_width=True)
    st.download_button('Télécharger les résultats CSV', results.to_csv(index=False).encode('utf-8'),
                       file_name='predictions_pannes.csv', mime='text/csv')


def load_view(data, bundle, report):
    st.title('Détecter une panne')
    st.caption(f'Seuil fixé sur validation : {bundle["seuil"]:.1%}. Ce score n’indique pas un délai avant panne.')
    mode = st.radio('Mode de saisie', ['Une observation', 'Importer un CSV'], horizontal=True)
    if mode == 'Une observation':
        st.info('Valeurs initiales : médianes des capteurs d’entraînement. Cette combinaison n’est pas une machine réelle identifiée.')
        with st.form('capteurs'):  # Calculer uniquement lorsque le formulaire est envoyé.
            columns = st.columns(3)
            values = {}
            for i, name in enumerate(FEATURES):
                bounds = bundle['plages'][name]
                with columns[i % 3]:
                    values[name] = st.number_input(name, value=float(bounds['median']), step=1.0,
                        help=f'{DESCRIPTIONS[name]}. Plage observée : {bounds["min"]:g} à {bounds["max"]:g}. Unité non documentée.')
            submitted = st.form_submit_button('Analyser les mesures', type='primary')
        if submitted:
            # Conserver les mesures après l'envoi pour que le téléchargement ne vide pas le résultat.
            st.session_state['mesures_soumises'] = values.copy()
        if 'mesures_soumises' in st.session_state:
            st.caption('Résultat des dernières mesures soumises. Après modification, cliquer à nouveau sur Analyser.')
            try:
                show_results(pd.DataFrame([st.session_state['mesures_soumises']]), bundle)
            except ValueError as error:
                st.error(str(error))
    else:
        st.write('Importer les neuf colonnes de capteurs. La colonne fail, si présente, est ignorée pour la prédiction.')
        template = pd.DataFrame([{name: bundle['plages'][name]['median'] for name in FEATURES}])
        st.download_button('Télécharger un exemple de CSV', template.to_csv(index=False),
                            file_name='exemple_capteurs.csv', mime='text/csv')
        upload = st.file_uploader('CSV de mesures (UTF-8 ; virgule ou point-virgule)', type=['csv'])
        if upload is not None:
            try:
                if upload.size > 5_000_000:
                    raise ValueError('Fichier trop volumineux : limite de 5 Mo pour cette démonstration.')
                frame = read_prediction_csv(upload.getvalue())
                if len(frame) > 10000:
                    raise ValueError('Limiter le lot à 10 000 observations.')
                show_results(frame, bundle)
            except ValueError as error:
                st.error(str(error))  # Message utile sans trace technique affichée au visiteur.
