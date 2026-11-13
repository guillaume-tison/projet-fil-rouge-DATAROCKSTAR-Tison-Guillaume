"""Bilan honnête des résultats et limites de généralisation."""
import streamlit as st


def load_view(data, bundle, report):
    st.title('Conclusion et limites')
    st.markdown('Le projet transforme des mesures de capteurs en **score de panne**, puis en **alerte**. La comparaison des modèles et le réglage du seuil sont séparés du test final.')
    st.subheader('Ce que les résultats démontrent')
    st.write('Une capacité de discrimination sur le sous-ensemble de test de ce dataset, avec un compromis explicite entre pannes manquées et fausses alertes.')
    st.subheader('Ce qui reste à valider')
    st.markdown('- Origine des données, unités et signification précise des codes.\n- Indépendance des observations et généralisation à de nouvelles machines.\n- Moment des mesures par rapport à la panne.\n- Calibration des probabilités si on veut interpréter les scores comme des risques chiffrés.\n- Compromis métier entre pannes manquées et fausses alertes.')
    st.warning('Le test final a été consulté. Toute optimisation guidée par ses résultats nécessitera de nouvelles données pour une évaluation indépendante.')
    with st.expander('Questions pour préparer l’oral'):
        st.markdown('**Pourquoi exclure fail de X ?** Pour ne pas donner la réponse au modèle.\n\n**Pourquoi trois ensembles ?** Pour apprendre, régler le seuil et évaluer sur des observations distinctes.\n\n**Pourquoi F2 ?** Pour privilégier le rappel sans ignorer les fausses alertes.\n\n**Pourquoi entraîner hors Streamlit ?** Pour éviter un apprentissage à chaque interaction et garder un modèle figé.')
