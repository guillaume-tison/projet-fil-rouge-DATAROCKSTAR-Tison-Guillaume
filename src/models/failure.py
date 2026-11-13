"""Données et prédictions : aucune dépendance à Streamlit dans ce module.

Le modèle produit un score pour la classe 1 ; le seuil transforme ce score en alerte.
Les chemins sont calculés depuis ce fichier, pas depuis le dossier du terminal.
"""
from pathlib import Path
import csv
import io
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # Remonter de src/models au dossier du projet.
DATA_PATH = ROOT / 'data' / 'data.csv'
MODEL_PATH = ROOT / 'artifacts' / 'detecteur_panne.joblib'
REPORT_PATH = ROOT / 'artifacts' / 'rapport.json'
FEATURES = ['footfall', 'tempMode', 'AQ', 'USS', 'CS', 'VOC', 'RP', 'IP', 'Temperature']
DESCRIPTIONS = {
    'footfall': 'Nombre de personnes ou objets passant près de la machine',
    'tempMode': 'Mode ou réglage de température',
    'AQ': "Indice de qualité de l’air",
    'USS': 'Mesure ultrasonique de proximité',
    'CS': 'Mesure du courant électrique',
    'VOC': 'Niveau de composés organiques volatils',
    'RP': 'Position ou vitesse de rotation (description à clarifier)',
    'IP': "Pression d’entrée",
    'Temperature': 'Température de fonctionnement',
}


def validate_features(frame):
    """Contrôler les entrées et garantir l'ordre attendu par le modèle.

    On refuse les valeurs manquantes/infinies plutôt que de les remplacer silencieusement.
    Les colonnes supplémentaires (ex. fail) ne sont jamais utilisées pour prédire.
    """
    if frame.empty:
        raise ValueError('Le tableau ne contient aucune observation.')
    if frame.columns.duplicated().any():
        raise ValueError('Des noms de colonnes sont répétés.')
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError('Colonnes manquantes : ' + ', '.join(missing))
    try:
        values = frame[FEATURES].apply(pd.to_numeric, errors='raise')
    except (ValueError, TypeError) as error:
        raise ValueError('Les neuf capteurs doivent contenir des nombres.') from error
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError('Valeurs manquantes ou infinies : corriger le CSV avant la prédiction.')
    return values


def read_prediction_csv(content):
    """Lire un CSV UTF-8 avec séparateur virgule ou point-virgule.

    Vérifier l'en-tête avant pandas évite le renommage automatique de colonnes répétées.
    """
    try:
        text = content.decode('utf-8-sig')
        header = text.splitlines()[0]
        separator = ';' if header.count(';') > header.count(',') else ','
        names = next(csv.reader([header], delimiter=separator))
        if len(names) != len(set(names)):
            raise ValueError('Des noms de colonnes sont répétés dans le CSV.')
        frame = pd.read_csv(io.StringIO(text), sep=separator)
    except (UnicodeError, IndexError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError('CSV illisible : utiliser UTF-8, avec virgule ou point-virgule.') from error
    return validate_features(frame)


def load_dataset():
    """Lire et contrôler le fichier d'entraînement fourni avec le projet."""
    frame = pd.read_csv(DATA_PATH)
    validate_features(frame)
    if 'fail' not in frame or frame['fail'].isna().any() or set(frame['fail'].unique()) != {0, 1}:
        raise ValueError('La cible fail doit contenir uniquement 0 et 1, avec les deux classes.')
    # Aucun nettoyage appris : seuls les doublons strictement identiques sont retirés.
    frame = frame[FEATURES + ['fail']].drop_duplicates().reset_index(drop=True)
    if frame.groupby(FEATURES)['fail'].nunique().gt(1).any():
        raise ValueError('Mesures identiques avec cibles contradictoires : analyser ces observations.')
    return frame


def load_bundle():
    """Charger uniquement l'artefact local créé par notre entraînement.

    Ne jamais accepter un joblib envoyé par un utilisateur : son chargement exécute du code.
    """
    if not MODEL_PATH.is_file():
        raise FileNotFoundError('Modèle absent. Exécuter : python -m src.train')
    return joblib.load(MODEL_PATH)


def predict(frame, bundle):
    """Retourner les mesures, le score non calibré et la décision au seuil appris."""
    values = validate_features(frame)
    model = bundle['modele']
    positive_column = list(model.classes_).index(1)  # Ne pas supposer l'ordre des classes.
    scores = model.predict_proba(values)[:, positive_column]
    result = values.copy()
    result['score_panne'] = scores
    result['alerte_panne'] = (scores >= bundle['seuil']).astype(int)
    # Repérer les entrées hors des plages observées dans l'entraînement.
    outside = pd.Series(False, index=values.index)
    for name in FEATURES:
        bounds = bundle['plages'][name]
        outside |= (values[name] < bounds['min']) | (values[name] > bounds['max'])
    result['hors_plage_entrainement'] = outside
    return result
