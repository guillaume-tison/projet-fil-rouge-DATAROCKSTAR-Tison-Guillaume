"""Importer un dossier de mesures étiquetées et gérer les modèles de détection."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.models.lifecycle import (
    activate, import_files, start_training, state, version_directory,
)


def load_view(data, bundle, report):
    st.title('Entraînement et modèles')
    st.caption('Les nouvelles observations enrichissent la base. Le modèle actif fournit les prédictions.')
    try:
        current = state()
    except (OSError, ValueError) as error:
        st.error(str(error))
        return

    st.subheader('Enrichir la base avec un dossier de CSV')
    st.caption('Colonnes nécessaires · footfall, tempMode, AQ, USS, CS, VOC, RP, IP, Temperature et fail (0 ou 1).')
    source = st.radio('Source du dossier', ['Choisir un dossier', 'Chemin sur cet ordinateur'],
                      horizontal=True, key='training_source')
    files = None
    if source == 'Choisir un dossier':
        uploads = st.file_uploader('Dossier de CSV étiquetés', type=['csv'],
                                   accept_multiple_files='directory', key='training_files')
        if uploads:
            files = [(f.name, f.getvalue()) for f in uploads]
    else:
        folder = st.text_input('Chemin du dossier de CSV', key='training_folder')
        if folder and st.button('Lire le dossier', key='read_training_folder'):
            try:
                path = Path(folder).expanduser().resolve(strict=True)
                if not path.is_dir():
                    raise ValueError('Ce chemin ne désigne pas un dossier.')
                paths = sorted(path.rglob('*.csv'))
                if not paths:
                    raise ValueError('Aucun fichier CSV trouvé.')
                st.session_state['folder_csv_files'] = [(str(f.relative_to(path)), f.read_bytes()) for f in paths]
                st.session_state['folder_csv_path'] = folder
            except (OSError, ValueError) as error:
                st.session_state.pop('folder_csv_files', None)
                st.error(str(error))
        if st.session_state.get('folder_csv_path') == folder:
            files = st.session_state.get('folder_csv_files')

    if files:
        if st.button('Contrôler les fichiers', key='check_training_csv'):
            summary, details = import_files(files)
            st.session_state['training_preview'] = (files, summary, details)
    preview = st.session_state.get('training_preview')
    if preview:
        inspected, summary, details = preview
        st.write(f"{len(inspected)} fichier(s) contrôlé(s) · {summary['ajouts']} ajouts possibles · "
                 f"{summary['doublons']} doublons · {summary['rejets']} rejets")
        st.dataframe(details, hide_index=True, width='stretch')
        st.download_button('Télécharger le contrôle CSV', details.to_csv(index=False).encode('utf-8-sig'),
                           file_name='controle_import.csv', mime='text/csv')
        if st.button('Enrichir la base avec ces fichiers contrôlés', disabled=summary['ajouts'] == 0,
                     key='commit_training_csv'):
            result, details = import_files(inspected, persist=True)
            st.session_state['training_preview'] = (inspected, result, details)
            st.success(f"{result['ajouts']} observations ajoutées durablement. "
                       f"{result['doublons']} doublons ignorés et {result['rejets']} rejets.")
            current = state()

    st.write(f"Base cumulative · {sum(current['counts'].values())} observations · "
             f"{current['counts'].get('train', 0)} pour l’apprentissage")
    st.caption(
        'La validation et le test historiques sont figés. Les doublons sont reconnus à partir des neuf mesures. '
        'Une même mesure avec deux cibles différentes est rejetée.'
    )
    st.subheader('Entraîner un candidat XGBoost')
    st.caption('GridSearchCV · 432 configurations et 5 plis. Le seuil est choisi sur validation. '
               'Le candidat et le modèle actif au lancement sont évalués sur le même test réservé.')
    running = any(job['status'] == 'running' for job in current['jobs'])
    if st.button('Lancer l’entraînement en arrière-plan', disabled=running, key='start_training'):
        try:
            start_training()
            st.success('Entraînement lancé. La page Détection reste disponible.')
        except (OSError, ValueError) as error:
            st.error(str(error))
    _training_status()


@st.fragment(run_every='10s')
def _training_status():
    current = state()
    labels = {
        'running': 'En cours', 'complete': 'Terminé', 'failed': 'Échec',
    }
    for job in current['jobs']:
        with st.expander(f"{job['id']} · {labels[job['status']]}", expanded=job['status'] == 'running'):
            st.write(job['message'])
    st.subheader('Versions disponibles')
    versions = {v['id']: v for v in current['versions']}
    selected = st.selectbox(
        'Version à consulter', list(versions), key='version_to_review',
        format_func=lambda key: f"{versions[key]['label']} · {key}" + (' · active' if key == current['active'] else ''),
    )
    directory = version_directory(selected)
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    st.write(f"Créée le {versions[selected]['created']} · Modèle {report['modele']} · seuil {report['seuil']:.1%}")
    st.dataframe(pd.DataFrame([report['metriques_test']]), hide_index=True)
    if 'comparison_versions' in report:
        st.write('Comparaison sur les mêmes observations test')
        st.dataframe(pd.DataFrame(report['comparison_versions']), hide_index=True)
        st.caption(report['evaluation_note'])
    st.caption('Les modèles et leurs données sont conservés pour pouvoir revenir à une version antérieure.')
    if st.button('Utiliser cette version pour les prédictions et SHAP',
                 disabled=selected == current['active'], key='activate_version'):
        try:
            activate(selected)
            st.rerun()
        except (OSError, ValueError) as error:
            st.error(str(error))
