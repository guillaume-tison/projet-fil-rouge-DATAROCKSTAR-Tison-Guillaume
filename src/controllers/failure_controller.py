"""Contrôleur : charger les ressources et coordonner le modèle pour les vues."""
import hashlib
import json
import streamlit as st
from src.models.failure import DATA_PATH, MODEL_PATH, REPORT_PATH, load_dataset, load_bundle, predict


@st.cache_data  # Mettre en cache les données ; Streamlit retourne une copie par appel.
def get_data(signature):
    return load_dataset()


@st.cache_resource  # Partager le modèle en mémoire sans le réentraîner.
def get_model(signature):
    return load_bundle()


@st.cache_data
def get_report(signature):
    return json.loads(REPORT_PATH.read_text(encoding='utf-8'))


def resources():
    """Vérifier la cohérence avant d'afficher des métriques ou de prédire."""
    for path in (DATA_PATH, MODEL_PATH, REPORT_PATH):
        if not path.is_file():
            raise FileNotFoundError('Données ou modèle absents. Exécuter : python -m src.train')
    # Utiliser des arguments normaux dans les caches ci-dessous : ils participent à la clé.
    report = get_report(REPORT_PATH.stat().st_mtime_ns)
    bundle = get_model(MODEL_PATH.stat().st_mtime_ns)
    checksum = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if checksum != report['data_sha256'] or checksum != bundle['data_sha256']:
        raise ValueError('Le CSV a changé : réentraîner avec python -m src.train.')
    if bundle['seuil'] != report['seuil'] or bundle['nom_modele'] != report['modele']:
        raise ValueError('Le modèle et le rapport ne correspondent pas : réentraîner.')
    return get_data(DATA_PATH.stat().st_mtime_ns), bundle, report


def detect(frame, bundle):
    return predict(frame, bundle)  # La vue n'a pas besoin de connaître les détails du modèle.
