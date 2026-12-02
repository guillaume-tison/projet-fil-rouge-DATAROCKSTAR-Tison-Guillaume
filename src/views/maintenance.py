"""Comparer les coûts simulés d’une panne et d’une maintenance planifiée."""
import streamlit as st

from src.views.language import tr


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
        st.subheader(tr('Risque financier du compresseur', 'Compressor financial risk'))
        st.caption(f'Score XGBoost de l’observation analysée : {score:.1%}. '
                   'Choisis une gravité pour chiffrer son impact.')
        scenario = st.selectbox(tr('Gravité de la panne simulée', 'Simulated failure severity'), list(SCENARIOS), index=1)
        repair, downtime = SCENARIOS[scenario]
        with st.expander(tr('Modifier les hypothèses financières', 'Edit financial assumptions')):
            failure, maintenance = st.columns(2)
            with failure:
                hourly = st.number_input(tr('Coût d’arrêt (€ par heure)', 'Downtime cost (€ per hour)'), min_value=0, value=500, step=50)
                if repair is not None:
                    repair = st.number_input(tr('Coût de réparation (€)', 'Repair cost (€)'), min_value=0, value=repair, step=50)
                replacement_price = st.number_input(
                    tr('Prix de remplacement du compresseur (€)', 'Compressor replacement cost (€)'),
                    min_value=0, value=None, step=100, key='prix_remplacement_compresseur',
                    placeholder=tr('Saisir un prix', 'Enter a price'),
                    help=tr('Hypothèse utilisée pour la panne irréparable.', 'Assumption used for irreparable failures.'),
                )
                downtime = st.number_input(tr('Durée de l’arrêt imprévu (h)', 'Unplanned downtime (h)'), min_value=0, value=downtime, step=1)
            with maintenance:
                service = st.number_input(tr('Coût de l’intervention (€)', 'Service cost (€)'), min_value=0, value=250, step=50)
                planned = st.number_input(tr('Durée de l’arrêt planifié (h)', 'Planned downtime (h)'), min_value=0.0, value=1.0, step=0.5)
                risk_before = st.slider(tr('Risque sans maintenance (%)', 'Risk without maintenance (%)'), 0, 100, 30)
                risk_after = st.slider(tr('Risque avec maintenance (%)', 'Risk with maintenance (%)'), 0, 100, 0)

        equipment_cost = replacement_price if scenario == REPLACEMENT else repair
        if equipment_cost is None:
            st.info(tr('Renseigne le prix de remplacement dans les hypothèses financières pour calculer ce scénario.', 'Enter the replacement cost in the financial assumptions to calculate this scenario.'))
            return

        failure_cost = equipment_cost + hourly * downtime
        st.metric(tr('Impact pondéré par le score XGBoost', 'Impact weighted by the XGBoost score'), _euros(score * failure_cost))
        st.caption(
            f'{score:.1%} × {_euros(failure_cost)} (coût si la panne survient). '
            'Cet indicateur sert à comparer les observations à gravité égale. '
            'Le score XGBoost n’a pas été validé comme probabilité de panne à 30 jours.'
        )
        st.markdown(tr('**Simulation avec et sans maintenance sur 30 jours**', '**30-day simulation with and without maintenance**'))
        st.caption(tr('Les coûts attendus ci-dessous utilisent les probabilités saisies dans les hypothèses.', 'Expected costs below use the probabilities entered in the assumptions.'))
        maintenance_cost = service + hourly * planned
        without = risk_before / 100 * failure_cost
        with_maintenance = maintenance_cost + risk_after / 100 * failure_cost
        savings = round(without - with_maintenance, 2)
        st.caption(f'Coût d’une panne simulée de {_euros(failure_cost)} · '
                   f'Maintenance planifiée de {_euros(maintenance_cost)} · ' 
                   f'Risque simulé de {risk_before} % sans maintenance et {risk_after} % avec maintenance.')
        columns = st.columns(3)
        columns[0].metric(tr('Coût attendu sans maintenance', 'Expected cost without maintenance'), _euros(without))
        columns[1].metric(tr('Coût attendu avec maintenance', 'Expected cost with maintenance'), _euros(with_maintenance))
        columns[2].metric(tr('Économie nette avec maintenance', 'Net savings with maintenance'), _euros(savings))

        if savings > 0:
            st.success(tr('Dans ce scénario, la maintenance réduit le coût attendu.', 'Maintenance reduces the expected cost in this scenario.'))
        elif savings < 0:
            st.info(tr('Dans ce scénario, la maintenance augmente le coût attendu.', 'Maintenance increases the expected cost in this scenario.'))
        else:
            st.info(tr('Dans ce scénario, les deux options ont le même coût attendu.', 'Both options have the same expected cost in this scenario.'))

        if failure_cost > 0:
            threshold = 100 * maintenance_cost / failure_cost
            st.caption(f'Baisse du risque nécessaire pour couvrir la maintenance : {threshold:.2f} points.'.replace('.', ',', 1))
        else:
            st.caption(tr('Le seuil de rentabilité est indéfini quand le coût d’une panne est nul.', 'The break-even threshold is undefined when failure costs nothing.'))
