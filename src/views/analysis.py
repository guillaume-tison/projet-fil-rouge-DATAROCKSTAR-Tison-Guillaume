"""Afficher les résultats sauvegardés ; ne jamais entraîner depuis cette page."""
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay


def load_view(data, bundle, report):
    st.title('Performances du détecteur')
    st.caption(f'{report["modele"]} · Hyperparamètres réglés en validation croisée et seuil fixé sur le jeu de validation.')
    metrics = report['metriques_test']
    cols = st.columns(4)
    for col, name, label in zip(cols, ['rappel', 'precision', 'f2', 'roc_auc'],
                                ['Rappel des pannes', 'Précision des alertes', 'F2', 'ROC-AUC']):
        col.metric(label, f'{metrics[name]:.3f}')
    st.markdown('**Rappel** : part des pannes détectées. **Précision** : part des alertes correctes. **F2** privilégie le rappel ; **ROC-AUC** mesure le classement des scores.')
    matrix = report['matrice']
    st.write(f'**{matrix[1][1]} pannes détectées**, **{matrix[1][0]} manquée(s)** et **{matrix[0][1]} fausses alertes** sur le test.')
    fig, ax = plt.subplots(figsize=(6, 4.5))
    import numpy as np
    ConfusionMatrixDisplay(np.array(matrix), display_labels=['Sans panne', 'Panne']).plot(ax=ax, cmap='Blues', colorbar=False)
    with st.container(horizontal_alignment='center'):
        st.pyplot(fig, width=640, alt='Matrice de confusion sur le jeu de test')
    plt.close(fig)
    st.subheader('Comparaison sur l’entraînement par validation croisée')
    comparison = pd.DataFrame(report['comparaison']).set_index('modele')
    st.dataframe(comparison.drop(columns='parametres').round(3), width='stretch')
    st.bar_chart(comparison[['f2_train', 'f2_cv']])
    st.caption('Un grand écart entraînement / CV peut signaler du surapprentissage. std_f2_cv est un écart-type entre plis, pas un intervalle de confiance.')
    with st.expander('Hyperparamètres testés et retenus'):
        st.write('Les grilles sont dans src/train.py ; chaque combinaison est évaluée sur cinq plis.')
        for row in report['comparaison']:
            st.write(row['modele'], row['parametres'])
    if 'grid_xgboost' in report:
        grid = report['grid_xgboost']
        winner = comparison.loc['XGBoost']
        st.subheader('Optimisation de XGBoost')
        st.write(f"{grid['combinaisons']} combinaisons évaluées sur {grid['plis']} plis. "
                 f"F2 moyen en validation croisée de **{winner['f2_cv']:.3f}** "
                 f"(écart-type {winner['std_f2_cv']:.3f}).")
        gap = winner['f2_train'] - winner['f2_cv']
        st.caption(f"Écart de F2 entre entraînement et validation croisée de {gap:+.3f}. "
                   "Le F2 du test ci-dessus est mesuré après réglage du seuil.")
        with st.expander('Les dix meilleures configurations XGBoost'):
            st.dataframe(pd.DataFrame(grid['top']).round(3), hide_index=True, width='stretch')
            st.write('Grille complète', grid['grille'])
    st.subheader('Seuil choisi sur validation')
    st.line_chart(pd.DataFrame(report['seuils_validation']).set_index('seuil')[['rappel', 'precision', 'f2']])
    st.write('Le seuil du modèle maximise F2 sur la validation.')
    with st.expander('Courbes ROC et précision-rappel — test final'):
        left, right = st.columns(2)
        for panel, display, label in [
            (left, RocCurveDisplay, 'Courbe ROC'),
            (right, PrecisionRecallDisplay, 'Courbe précision-rappel'),
        ]:
            with panel:
                fig, ax = plt.subplots(figsize=(5.8, 4.2))
                display.from_predictions(report['test_labels'], report['test_scores'], ax=ax)
                st.pyplot(fig, width=650, alt=label)
                plt.close(fig)
    st.subheader('Variables utiles aux prédictions')
    importance = pd.DataFrame(report['importance']).set_index('variable').sort_values('moyenne')
    st.bar_chart(importance['moyenne'])
    st.caption('Baisse moyenne de ROC-AUC après permutation sur validation. L’importance prédictive ne démontre pas une causalité ; les variables corrélées peuvent se partager l’information.')
