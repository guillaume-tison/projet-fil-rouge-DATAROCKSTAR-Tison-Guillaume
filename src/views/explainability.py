"""Graphiques SHAP et synthèse des contributions dans Streamlit."""
from threading import Lock

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import streamlit as st

from src.views.language import tr

from src.models.explainability import explain_scores
from src.models.failure import DESCRIPTIONS, FEATURES, MODEL_PATH

_plot_lock = Lock()


def _show_plot(plot, explanation, alt):
    # Le beeswarm SHAP utilise la figure pyplot courante.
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


def _waterfall_figure(explanation):
    # Les contributions SHAP déplacent le score de référence jusqu’au score prédit.
    order = np.argsort(-np.abs(explanation.values), kind='stable')
    contributions = explanation.values[order]
    scores = np.r_[explanation.base_values, explanation.base_values + np.cumsum(contributions)]
    labels = [f'{explanation.feature_names[i]} = {explanation.data[i]:g}' for i in order]

    figure = Figure(figsize=(9, 5.2), facecolor='white', layout='constrained')
    axes = figure.subplots()
    rows = np.arange(len(order))
    colors = np.where(contributions >= 0, '#AE2847', '#1E6396')
    axes.barh(rows, contributions, left=scores[:-1], color=colors, height=0.55)
    axes.vlines(scores[1:-1], rows[:-1] + 0.275, rows[1:] - 0.275,
                color='#7E8B96', linewidth=1, linestyles='dotted')
    axes.axvline(scores[0], color='#647587', linestyle='--', linewidth=1)
    axes.axvline(scores[-1], color='#162E3A', linestyle='-', linewidth=1)

    for row, delta, score, color in zip(rows, contributions, scores[1:], colors):
        offset = 6 if delta >= 0 else -6
        label = f'{100 * delta:+.1f} pts' if delta else '0,0 pt'
        axes.annotate(label, (score, row), xytext=(offset, 0), textcoords='offset points',
                      va='center', ha='left' if delta >= 0 else 'right', color=color, fontsize=11)

    axes.set_yticks(rows, labels)
    axes.invert_yaxis()
    axes.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes.set_xlabel('Score de panne')
    axes.tick_params(labelsize=11)
    axes.spines[['top', 'right', 'left']].set_visible(False)
    axes.margins(x=0.2)
    return figure


@st.cache_data(max_entries=4, show_spinner='Calcul des contributions SHAP sur le jeu de validation…')
def _global_explanation(validation, background, model_version, _bundle):
    return explain_scores(validation, _bundle, background)


def show_local(result, bundle, background):
    st.subheader(tr('Explication de la prédiction · SHAP waterfall', 'Prediction explanation · SHAP waterfall'))
    try:
        explanation = explain_scores(result, bundle, background)[0]
        st.caption(
            f'Score expliqué : {result.iloc[0]["score_panne"]:.1%}. '
            f'Score moyen sur l’échantillon de référence : {explanation.base_values:.1%}. '
            'Les barres rouges augmentent le score de panne et les bleues le réduisent.'
        )
        with _plot_lock:
            with st.container(horizontal_alignment='center'):
                st.pyplot(_waterfall_figure(explanation), width=1000,
                          alt=tr('Contributions des capteurs au score de cette observation', "Sensor contributions to this observation's score"))
    except ImportError:
        st.warning(tr('Explication indisponible. Installez les dépendances du projet avec pip install -r requirements.txt.', 'Explanation unavailable. Install the project dependencies with pip install -r requirements.txt.'))
    except ValueError as error:
        st.warning(str(error))


def show_global(validation, bundle, background):
    if not st.toggle(tr('Afficher les facteurs de panne selon le modèle', "Show the model's failure factors")):
        return
    st.subheader(tr('Importance globale des capteurs · SHAP beeswarm', 'Global sensor importance · SHAP beeswarm'))
    try:
        import shap

        version = bundle.get('version_id') or MODEL_PATH.stat().st_mtime_ns
        explanation = _global_explanation(validation, background, version, bundle)
        st.caption(
            f'{len(validation)} observations du jeu de validation. Chaque point représente une mesure. '
            'Le rouge indique une valeur de capteur élevée et le bleu une valeur faible. '
            'À droite de zéro, la contribution augmente le score de panne.'
        )
        _show_plot(shap.plots.beeswarm, explanation, tr('Distribution des contributions SHAP par capteur', 'Distribution of SHAP contributions by sensor'))
    except ImportError:
        st.warning(tr('Explication indisponible. Installez les dépendances du projet avec pip install -r requirements.txt.', 'Explanation unavailable. Install the project dependencies with pip install -r requirements.txt.'))
        return
    except ValueError as error:
        st.warning(str(error))
        return

    importance = np.abs(explanation.values).mean(axis=0)
    st.markdown(tr('**Les capteurs qui influencent le plus le score**', '**Sensors with the greatest influence on the score**'))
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
    st.caption(tr('Ces tendances décrivent les associations apprises par le modèle. La cause physique d’une panne doit être confirmée par un diagnostic.', 'These trends describe associations learned by the model. A diagnosis is needed to confirm the physical cause of failure.'))
