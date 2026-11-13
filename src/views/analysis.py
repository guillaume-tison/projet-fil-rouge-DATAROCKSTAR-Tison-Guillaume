"""Afficher les résultats sauvegardés ; ne jamais entraîner depuis cette page."""
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay


def load_view(data, bundle, report):
    st.title('Performances du détecteur')
    st.caption('Modèle choisi en validation croisée ; seuil choisi sur validation dédiée ; test réservé à l’évaluation finale.')
    metrics = report['metriques_test']
    cols = st.columns(4)
    for col, name, label in zip(cols, ['rappel', 'precision', 'f2', 'roc_auc'],
                                ['Rappel des pannes', 'Précision des alertes', 'F2', 'ROC-AUC']):
        col.metric(label, f'{metrics[name]:.3f}')
    st.markdown('**Rappel** : part des pannes détectées. **Précision** : part des alertes correctes. **F2** privilégie le rappel ; **ROC-AUC** mesure le classement des scores.')
    matrix = report['matrice']
    st.write(f'**{matrix[1][1]} pannes détectées**, **{matrix[1][0]} manquée(s)** et **{matrix[0][1]} fausses alertes** sur le test.')
    fig, ax = plt.subplots(figsize=(5, 4))
    import numpy as np
    ConfusionMatrixDisplay(np.array(matrix), display_labels=['Sans panne', 'Panne']).plot(ax=ax, cmap='Blues', colorbar=False)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Comparaison sur l’entraînement par validation croisée')
    comparison = pd.DataFrame(report['comparaison']).set_index('modele')
    st.dataframe(comparison.drop(columns='parametres').round(3), use_container_width=True)
    st.bar_chart(comparison[['f2_train', 'f2_cv']])
    st.caption('Un grand écart entraînement / CV peut signaler du surapprentissage. std_f2_cv est un écart-type entre plis, pas un intervalle de confiance.')
    with st.expander('Hyperparamètres testés et retenus'):
        st.write('Les grilles sont dans src/train.py ; chaque combinaison est évaluée sur cinq plis.')
        for row in report['comparaison']:
            st.write(row['modele'], row['parametres'])
    st.subheader('Seuil choisi sur validation')
    st.line_chart(pd.DataFrame(report['seuils_validation']).set_index('seuil')[['rappel', 'precision', 'f2']])
    st.write(f'Seuil figé : **{report["seuil"]:.4f}**. Il maximise F2 sur la validation.')
    with st.expander('Courbes ROC et précision-rappel — test final'):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        RocCurveDisplay.from_predictions(report['test_labels'], report['test_scores'], ax=axes[0])
        PrecisionRecallDisplay.from_predictions(report['test_labels'], report['test_scores'], ax=axes[1])
        st.pyplot(fig)
        plt.close(fig)
    st.subheader('Variables utiles aux prédictions')
    importance = pd.DataFrame(report['importance']).set_index('variable').sort_values('moyenne')
    st.bar_chart(importance['moyenne'])
    st.caption('Baisse moyenne de ROC-AUC après permutation sur validation. L’importance prédictive ne démontre pas une causalité ; les variables corrélées peuvent se partager l’information.')
