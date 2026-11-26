"""Saisie de capteurs et import CSV avec validation avant toute prédiction."""
import pandas as pd
import streamlit as st
from src.controllers.failure_controller import detect
from src.models.failure import FEATURES, DESCRIPTIONS, read_prediction_csv
from src.views.explainability import show_global, show_local
from src.views.maintenance import show_maintenance


def show_results(frame, bundle):
    """Afficher le même résultat pour une observation ou pour un lot."""
    st.subheader('Résultat de l’analyse')
    results = detect(frame, bundle)
    alerts = int(results['alerte_panne'].sum())
    if len(results) == 1:
        st.metric('Score de panne (non calibré)', f'{results.iloc[0]["score_panne"]:.1%}')
        if alerts:
            st.error('Alerte panne · seuil atteint', icon=':material/warning:')
        else:
            st.success('Score inférieur au seuil d’alerte.', icon=':material/check_circle:')
            st.caption('Un score sous le seuil laisse subsister un risque de panne.')
    else:
        st.metric('Alertes dans ce lot', f'{alerts} / {len(results)}')
    if results['hors_plage_entrainement'].any():
        st.warning('Certaines mesures sortent des plages d’entraînement : ces prédictions peuvent être moins fiables.')
    row = 1
    if len(results) > 1:
        row = st.number_input('Ligne du CSV à expliquer', min_value=1, max_value=len(results), step=1)
    results['version_modele'] = bundle.get('version_id', 'initial')
    with st.expander('Détail des mesures et export CSV'):
        st.dataframe(results, width='stretch')
        st.download_button(
            'Télécharger les résultats CSV', results.to_csv(index=False).encode('utf-8'),
            file_name='predictions_pannes.csv', mime='text/csv', icon=':material/download:',
        )


    return results.iloc[[row - 1]]


def load_view(data, bundle, report):
    split = report['split']
    training = data.loc[split['train'], FEATURES]
    background = training.sample(n=min(100, len(training)), random_state=report['seed'])
    st.title('Console de détection')
    st.caption(f'{bundle["nom_modele"]} · 9 capteurs · Seuil d’alerte {bundle["seuil"]:.1%}')
    st.divider()
    inputs, results = st.columns([5, 7], gap='medium')
    with inputs, st.container(border=True):
        st.subheader('Mesures des capteurs')
        st.caption('Analyser un CSV pour prédire un lot, ou saisir une observation.')
        mode = st.radio('Mode de saisie', ['Une observation', 'Importer un CSV'], horizontal=True)
        frame = _manual_frame(bundle) if mode == 'Une observation' else _uploaded_frame(bundle)
    selected_result = None
    with results, st.container(border=True):
        if frame is None:
            st.subheader('Résultat de l’analyse')
            st.info(
                'Analysez une observation ou importez un CSV pour afficher le score et les contributions SHAP.',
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
        st.caption('Valeurs initiales tirées des médianes du jeu d’entraînement.')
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
            'Analyser les mesures', type='primary', width='stretch', icon=':material/analytics:',
        )
    if submitted:
        st.session_state['mesures_soumises'] = values
    if 'mesures_soumises' in st.session_state:
        st.caption('Le résultat correspond aux dernières mesures soumises.')
        return pd.DataFrame([st.session_state['mesures_soumises']])
    return None


def _uploaded_frame(bundle):
    template = pd.DataFrame([{name: bundle['plages'][name]['median'] for name in FEATURES}])
    upload = st.file_uploader(
        'CSV des neuf capteurs', type=['csv'],
        help='Fichier UTF-8, séparateur virgule ou point-virgule. La colonne fail est facultative.',
    )
    st.download_button(
        'Télécharger un exemple', template.to_csv(index=False),
        file_name='exemple_capteurs.csv', mime='text/csv', icon=':material/download:',
    )
    if upload is None:
        return None
    try:
        if upload.size > 5_000_000:
            raise ValueError('Fichier trop volumineux. La limite est de 5 Mo.')
        frame = read_prediction_csv(upload.getvalue())
        if len(frame) > 10000:
            raise ValueError('Le lot doit contenir au maximum 10 000 observations.')
        return frame
    except ValueError as error:
        st.error(str(error))
        return None
