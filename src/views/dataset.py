"""Exploration limitée au jeu d'entraînement pour garder le test à l'écart."""
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from src.models.failure import FEATURES, DESCRIPTIONS


def load_view(data, bundle, report):
    st.title('Comprendre les données')
    train = data.loc[report['split']['train']]  # Utiliser les indices sauvegardés par l'entraînement.
    st.caption('Graphiques et tableau calculés uniquement sur l’entraînement. CSV initial : 944 lignes ; un doublon exact retiré.')
    st.dataframe(train, use_container_width=True)
    with st.expander('Dictionnaire des variables'):
        st.table({'Variable': list(DESCRIPTIONS), 'Description': list(DESCRIPTIONS.values())})
        st.write('fail : 0 = sans panne, 1 = panne. Unités et encodages non documentés ; tempMode est traité comme numérique dans cette version.')
    left, right = st.columns(2)
    with left:
        st.subheader('Répartition de la cible')
        st.bar_chart(train['fail'].value_counts().rename(index={0: 'Sans panne', 1: 'Panne'}))
    with right:
        variable = st.selectbox('Capteur à explorer', FEATURES)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(data=train, x=variable, hue='fail', bins=15, element='step', ax=ax)
        ax.set_title('Distribution selon la classe')
        st.pyplot(fig, width=650, alt='Distribution du capteur selon la classe')
        plt.close(fig)  # Libérer la figure après chaque interaction.
    st.subheader('Corrélations')
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(train.corr(), annot=True, annot_kws={'size': 12}, fmt='.2f', cmap='vlag', center=0, ax=ax)
    with st.container(horizontal_alignment='center'):
        st.pyplot(fig, width=1000, alt='Matrice des corrélations entre les variables')
    plt.close(fig)
    st.caption('Une corrélation décrit une association ; elle ne démontre pas une cause de panne.')
