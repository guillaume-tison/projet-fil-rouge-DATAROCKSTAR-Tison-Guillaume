"""Saisie de capteurs et import CSV avec validation avant toute prédiction."""
import pandas as pd
import streamlit as st
from src.controllers.failure_controller import detect
from src.models.failure import FEATURES, DESCRIPTIONS, read_prediction_csv
from src.views.explainability import show_global, show_local
from src.views.maintenance import show_maintenance
from src.views.email_alert import show_email_alert
from src.views.language import tr


def show_results(frame, bundle):
    """Afficher le même résultat pour une observation ou pour un lot."""
    st.subheader(tr('Résultat de l’analyse', 'Analysis result'))
    results = detect(frame, bundle)
    alerts = int(results['alerte_panne'].sum())
    if len(results) == 1:
        st.metric(tr('Score de panne (non calibré)', 'Failure score (uncalibrated)'), f'{results.iloc[0]["score_panne"]:.1%}')
        if alerts:
            st.error(tr('Alerte panne · seuil atteint', 'Failure alert · threshold reached'), icon=':material/warning:')
        else:
            st.success(tr('Score inférieur au seuil d’alerte.', 'Score below the alert threshold.'), icon=':material/check_circle:')
            st.caption(tr('Un score sous le seuil laisse subsister un risque de panne.', 'A score below the threshold still carries some risk.'))
    else:
        st.metric(tr('Alertes dans ce lot', 'Alerts in this batch'), f'{alerts} / {len(results)}')
    if results['hors_plage_entrainement'].any():
        st.warning(tr('Certaines mesures sortent des plages d’entraînement : ces prédictions peuvent être moins fiables.', 'Some measurements are outside the training ranges. These predictions may be less reliable.'))
    row = 1
    if len(results) > 1:
        row = st.number_input(tr('Ligne du CSV à expliquer', 'CSV row to explain'), min_value=1, max_value=len(results), step=1)
    results['version_modele'] = bundle.get('version_id', 'initial')
    with st.expander(tr('Détail des mesures et export CSV', 'Measurement details and CSV export')):
        st.dataframe(results, width='stretch')
        st.download_button(
            tr('Télécharger les résultats CSV', 'Download results as CSV'), results.to_csv(index=False).encode('utf-8'),
            file_name='predictions_pannes.csv', mime='text/csv', icon=':material/download:',
        )


    show_email_alert(results['score_panne'])
    return results.iloc[[row - 1]]


def load_view(data, bundle, report):
    split = report['split']
    training = data.loc[split['train'], FEATURES]
    background = training.sample(n=min(100, len(training)), random_state=report['seed'])
    st.title(tr('Console de détection', 'Failure detection console'))
    caption = tr('{model} · 9 capteurs · Seuil d’alerte {threshold:.1%}',
                 '{model} · 9 sensors · Alert threshold {threshold:.1%}')
    st.caption(caption.format(model=bundle['nom_modele'], threshold=bundle['seuil']))
    st.divider()
    inputs, results = st.columns([5, 7], gap='medium')
    with inputs, st.container(border=True):
        st.subheader(tr('Mesures des capteurs', 'Sensor readings'))
        st.caption(tr('Analyser un CSV pour prédire un lot, ou saisir une observation.', 'Upload a CSV to analyze a batch, or enter one observation.'))
        mode = st.radio(tr('Mode de saisie', 'Input mode'), ['Une observation', 'Importer un CSV'],
                        horizontal=True, key='detection_input',
                        format_func=lambda value: tr(value, {'Une observation': 'Single observation',
                                                             'Importer un CSV': 'Upload a CSV'}[value]))
        frame = _manual_frame(bundle) if mode == 'Une observation' else _uploaded_frame(bundle)
    selected_result = None
    with results, st.container(border=True):
        if frame is None:
            st.subheader(tr('Résultat de l’analyse', 'Analysis result'))
            st.info(
                tr('Analysez une observation ou importez un CSV pour afficher le score et les contributions SHAP.', 'Analyze an observation or upload a CSV to view the score and SHAP contributions.'),
                icon=':material/insights:',
            )
        else:
            try:
                selected_result = show_results(frame, bundle)
            except ValueError as error:
                st.error(str(error))
    if selected_result is not None:
        show_maintenance(float(selected_result.iloc[0]["score_panne"]))
        with st.container(border=True):
            show_local(selected_result, bundle, background)
    st.divider()
    show_global(data.loc[split['validation'], FEATURES], bundle, background)


def _manual_frame(bundle):
    with st.form('capteurs', border=False):
        st.caption(tr('Valeurs initiales tirées des médianes du jeu d’entraînement.', 'Initial values are the medians of the training dataset.'))
        columns = st.columns(3)
        values = {}
        for i, name in enumerate(FEATURES):
            bounds = bundle['plages'][name]
            with columns[i % 3]:
                values[name] = st.number_input(
                    name, value=float(bounds['median']), step=1.0,
                    help=f'{DESCRIPTIONS[name]}. Plage observée de {bounds["min"]:g} à {bounds["max"]:g}.',
                )
        submitted = st.form_submit_button(
            tr('Analyser les mesures', 'Analyze readings'), type='primary', width='stretch', icon=':material/analytics:',
        )
    if submitted:
        st.session_state['mesures_soumises'] = values
    if 'mesures_soumises' in st.session_state:
        st.caption(tr('Le résultat correspond aux dernières mesures soumises.', 'The result is based on the last submitted readings.'))
        return pd.DataFrame([st.session_state['mesures_soumises']])
    return None


def _uploaded_frame(bundle):
    template = pd.DataFrame([{name: bundle['plages'][name]['median'] for name in FEATURES}])
    upload = st.file_uploader(
        tr('CSV des neuf capteurs', 'CSV with nine sensor readings'), type=['csv'],
        help=tr('Fichier UTF-8, séparateur virgule ou point-virgule. La colonne fail est facultative.', 'UTF-8 file with comma or semicolon separators. The fail column is optional.'),
    )
    st.download_button(
        tr('Télécharger un exemple', 'Download an example'), template.to_csv(index=False),
        file_name='exemple_capteurs.csv', mime='text/csv', icon=':material/download:',
    )
    if upload is None:
        return None
    try:
        if upload.size > 5_000_000:
            raise ValueError(tr('Fichier trop volumineux. La limite est de 5 Mo.', 'The file exceeds the 5 MB limit.'))
        frame = read_prediction_csv(upload.getvalue())
        if len(frame) > 10000:
            raise ValueError(tr('Le lot doit contenir au maximum 10 000 observations.', 'The batch must contain at most 10,000 observations.'))
        return frame
    except ValueError as error:
        st.error(str(error))
        return None
