"""Graphiques SHAP et synthèse des contributions dans Streamlit."""
from threading import Lock

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.models.explainability import explain_scores
from src.models.failure import DESCRIPTIONS, FEATURES, MODEL_PATH

_plot_lock = Lock()


def _show_plot(plot, explanation, alt):
    # Le waterfall de SHAP utilise la figure pyplot courante.
    with _plot_lock:
        figure = plt.figure()
        try:
            axes = plot(explanation, max_display=len(FEATURES), show=False)
            figure.set_size_inches(9, 5.2)
            figure.set_facecolor('#FFFFFF')
            axes.tick_params(labelsize=12)
            st.pyplot(figure, width=1000, alt=alt)
        finally:
            plt.close(figure)


@st.cache_data(max_entries=4, show_spinner='Calcul des contributions SHAP sur le jeu de validation…')
def _global_explanation(validation, background, model_version, _bundle):
    return explain_scores(validation, _bundle, background)


def show_local(result, bundle, background):
    st.subheader('Explication de la prédiction · SHAP waterfall')
    try:
        import shap

        explanation = explain_scores(result, bundle, background)[0]
        st.caption(
            f'Score expliqué : {result.iloc[0]["score_panne"]:.1%}. '
            f'Score moyen sur l’échantillon de référence : {explanation.base_values:.1%}. '
            'Les barres rouges augmentent le score de panne et les bleues le réduisent.'
        )
        _show_plot(shap.plots.waterfall, explanation, 'Contributions des capteurs au score de cette observation')
    except ImportError:
        st.warning('Explication indisponible. Installez les dépendances du projet avec pip install -r requirements.txt.')
    except ValueError as error:
        st.warning(str(error))


def show_global(validation, bundle, background):
    if not st.toggle('Afficher les facteurs de panne selon le modèle'):
        return
    st.subheader('Importance globale des capteurs · SHAP beeswarm')
    try:
        import shap

        version = MODEL_PATH.stat().st_mtime_ns
        explanation = _global_explanation(validation, background, version, bundle)
        st.caption(
            f'{len(validation)} observations du jeu de validation. Chaque point représente une mesure. '
            'Le rouge indique une valeur de capteur élevée et le bleu une valeur faible. '
            'À droite de zéro, la contribution augmente le score de panne.'
        )
        _show_plot(shap.plots.beeswarm, explanation, 'Distribution des contributions SHAP par capteur')
    except ImportError:
        st.warning('Explication indisponible. Installez les dépendances du projet avec pip install -r requirements.txt.')
        return
    except ValueError as error:
        st.warning(str(error))
        return

    importance = np.abs(explanation.values).mean(axis=0)
    st.markdown('**Les capteurs qui influencent le plus le score**')
    for index in np.argsort(-importance, kind='stable')[:3]:
        name = FEATURES[index]
        values = validation[name]
        low, high = values.quantile([0.25, 0.75])
        detail = ''
        if low < high and importance[index] > 0:
            effects = explanation.values[:, index]
            lower = effects[values.to_numpy() <= low].mean()
            upper = effects[values.to_numpy() >= high].mean()
            detail = (
                f' Contribution moyenne de {100 * lower:+.1f} points pour les valeurs ≤ {low:g}, '
                f'et de {100 * upper:+.1f} points pour les valeurs ≥ {high:g}.'
            )
        st.markdown(
            f'- **{name}** ({DESCRIPTIONS[name]}) · '
            f'amplitude moyenne de {100 * importance[index]:.1f} points de score.{detail}'
        )
    st.caption('Ces tendances décrivent les associations apprises par le modèle. '
               'La cause physique d’une panne doit être confirmée par un diagnostic.')
