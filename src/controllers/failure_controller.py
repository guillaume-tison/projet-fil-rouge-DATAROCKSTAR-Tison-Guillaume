"""Contrôleur : charger les ressources et coordonner le modèle pour les vues."""
import hashlib
import json
import streamlit as st
import joblib
import pandas as pd
from src.models.failure import DATA_PATH, MODEL_PATH, REPORT_PATH, load_dataset, load_bundle, predict
from src.models.lifecycle import active_version, version_directory


@st.cache_data  # Mettre en cache les données ; Streamlit retourne une copie par appel.
def get_data(signature):
    return load_dataset()


@st.cache_resource  # Partager le modèle en mémoire sans le réentraîner.
def get_model(signature):
    return load_bundle()


@st.cache_data
def get_report(signature):
    return json.loads(REPORT_PATH.read_text(encoding='utf-8'))


@st.cache_resource(max_entries=4)
def version_resources(version):
    directory = version_directory(version)
    data_path = directory / 'data.csv'
    bundle = joblib.load(directory / 'model.joblib')
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    checksum = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if checksum != bundle['data_sha256'] or checksum != report['data_sha256']:
        raise ValueError('Les données de cette version ne correspondent pas au modèle.')
    return pd.read_csv(data_path), bundle, report


def resources():
    """Chaque requête utilise une version complète du modèle et de ses données."""
    version = active_version()
    if version:
        return version_resources(version)
    for path in (DATA_PATH, MODEL_PATH, REPORT_PATH):
        if not path.is_file():
            raise FileNotFoundError('Données ou modèle absents. Exécuter : python -m src.train')
    report = get_report(REPORT_PATH.stat().st_mtime_ns)
    bundle = get_model(MODEL_PATH.stat().st_mtime_ns)
    checksum = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if checksum != report['data_sha256'] or checksum != bundle['data_sha256']:
        raise ValueError('Le CSV a changé : réentraîner avec python -m src.train.')
    if bundle['seuil'] != report['seuil'] or bundle['nom_modele'] != report['modele']:
        raise ValueError('Le modèle et le rapport ne correspondent pas : réentraîner.')
    return get_data(DATA_PATH.stat().st_mtime_ns), bundle, report


def detect(frame, bundle):
    return predict(frame, bundle)
