"""Comparer les coûts simulés d’une panne et d’une maintenance planifiée."""
import streamlit as st


REPLACEMENT = 'Panne irréparable — remplacement du compresseur'
SCENARIOS = {
    'Panne légère': (500, 1),
    'Panne intermédiaire': (1000, 4),
    'Panne sévère': (4000, 16),
    REPLACEMENT: (None, 24),
}


def _euros(amount):
    return f'{amount:,.2f}'.replace(',', '\u202f').replace('.', ',') + ' €'


def show_maintenance(score):
    with st.container(border=True):
        st.subheader('Risque financier du compresseur')
        st.caption(f'Score XGBoost de l’observation analysée : {score:.1%}. '
                   'Choisis une gravité pour chiffrer son impact.')
        scenario = st.selectbox('Gravité de la panne simulée', list(SCENARIOS), index=1)
        repair, downtime = SCENARIOS[scenario]
        with st.expander('Modifier les hypothèses financières'):
            failure, maintenance = st.columns(2)
            with failure:
                hourly = st.number_input('Coût d’arrêt (€ par heure)', min_value=0, value=500, step=50)
                if repair is not None:
                    repair = st.number_input('Coût de réparation (€)', min_value=0, value=repair, step=50)
                replacement_price = st.number_input(
                    'Prix de remplacement du compresseur (€)',
                    min_value=0, value=None, step=100, key='prix_remplacement_compresseur',
                    placeholder='Saisir un prix',
                    help='Hypothèse utilisée pour la panne irréparable.',
                )
                downtime = st.number_input('Durée de l’arrêt imprévu (h)', min_value=0, value=downtime, step=1)
            with maintenance:
                service = st.number_input('Coût de l’intervention (€)', min_value=0, value=250, step=50)
                planned = st.number_input('Durée de l’arrêt planifié (h)', min_value=0.0, value=1.0, step=0.5)
                risk_before = st.slider('Risque sans maintenance (%)', 0, 100, 30)
                risk_after = st.slider('Risque avec maintenance (%)', 0, 100, 0)

        equipment_cost = replacement_price if scenario == REPLACEMENT else repair
        if equipment_cost is None:
            st.info('Renseigne le prix de remplacement dans les hypothèses financières pour calculer ce scénario.')
            return

        failure_cost = equipment_cost + hourly * downtime
        st.metric('Impact pondéré par le score XGBoost', _euros(score * failure_cost))
        st.caption(
            f'{score:.1%} × {_euros(failure_cost)} (coût si la panne survient). '
            'Cet indicateur sert à comparer les observations à gravité égale. '
            'Le score XGBoost n’a pas été validé comme probabilité de panne à 30 jours.'
        )
        st.markdown('**Simulation avec et sans maintenance sur 30 jours**')
        st.caption('Les coûts attendus ci-dessous utilisent les probabilités saisies dans les hypothèses.')
        maintenance_cost = service + hourly * planned
        without = risk_before / 100 * failure_cost
        with_maintenance = maintenance_cost + risk_after / 100 * failure_cost
        savings = round(without - with_maintenance, 2)
        st.caption(f'Coût d’une panne simulée de {_euros(failure_cost)} · '
                   f'Maintenance planifiée de {_euros(maintenance_cost)} · ' 
                   f'Risque simulé de {risk_before} % sans maintenance et {risk_after} % avec maintenance.')
        columns = st.columns(3)
        columns[0].metric('Coût attendu sans maintenance', _euros(without))
        columns[1].metric('Coût attendu avec maintenance', _euros(with_maintenance))
        columns[2].metric('Économie nette avec maintenance', _euros(savings))

        if savings > 0:
            st.success('Dans ce scénario, la maintenance réduit le coût attendu.')
        elif savings < 0:
            st.info('Dans ce scénario, la maintenance augmente le coût attendu.')
        else:
            st.info('Dans ce scénario, les deux options ont le même coût attendu.')

        if failure_cost > 0:
            threshold = 100 * maintenance_cost / failure_cost
            st.caption(f'Baisse du risque nécessaire pour couvrir la maintenance : {threshold:.2f} points.'.replace('.', ',', 1))
        else:
            st.caption('Le seuil de rentabilité est indéfini quand le coût d’une panne est nul.')
