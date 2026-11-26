"""Tests Streamlit : chaque page doit fonctionner, ainsi que le formulaire."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_pages_and_prediction():
    app = AppTest.from_file(str(ROOT / 'main.py'), default_timeout=30).run()
    assert not app.exception
    assert app.sidebar.selectbox(key='app_mode').value == 'Utilisateur'
    assert app.sidebar.radio[0].options == ['Détection', 'Entraînement et modèles']
    assert app.sidebar.radio[0].value == 'Détection'
    app.sidebar.selectbox(key='app_mode').set_value('Complet').run()
    expected = ['Présentation', 'Données', 'Entraînement et modèles',
                'Performances', 'Détection', 'Conclusion']
    assert app.sidebar.radio[0].options == expected
    for page in expected:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
    app.sidebar.selectbox(key='app_mode').set_value('Utilisateur').run()
    assert not app.exception
    assert app.sidebar.radio[0].options == ['Détection', 'Entraînement et modèles']
    assert app.sidebar.radio[0].value == 'Détection'
    app.sidebar.radio[0].set_value('Entraînement et modèles').run()
    assert not app.exception
    app.sidebar.selectbox(key='app_mode').set_value('Complet').run()
    assert app.sidebar.radio[0].value == 'Entraînement et modèles'
    app.sidebar.selectbox(key='app_mode').set_value('Utilisateur').run()
    assert app.sidebar.radio[0].value == 'Entraînement et modèles'
    app.sidebar.radio[0].set_value('Détection').run()
    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == 'Score de panne (non calibré)' for metric in app.metric)
    assert len(app.dataframe) == 1
    app.radio[0].set_value('Importer un CSV').run()
    assert not app.exception
