"""Données cumulatives, versions immuables et tâches d'entraînement persistantes."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid

import joblib
import pandas as pd

from src.models.failure import (
    ROOT, DATA_PATH, MODEL_PATH, REPORT_PATH, FEATURES, load_dataset, validate_features,
)

DATABASE = ROOT / 'data' / 'model_lifecycle.sqlite'
VERSIONS = ROOT / 'artifacts' / 'versions'


@contextmanager
def connection():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATABASE, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('BEGIN IMMEDIATE')
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def _key(values):
    # Normaliser les nombres pour reconnaître aussi 1, 1.0 et -0.0.
    return json.dumps([float(x) if x else 0.0 for x in values], allow_nan=False)


def _snapshot(directory, data, bundle, report):
    directory.mkdir(parents=True, exist_ok=False)
    data.to_csv(directory / 'data.csv', index=False)
    checksum = hashlib.sha256((directory / 'data.csv').read_bytes()).hexdigest()
    bundle = dict(bundle, data_sha256=checksum, version_id=directory.name)
    report = dict(report, data_sha256=checksum)
    joblib.dump(bundle, directory / 'model.joblib')
    (directory / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8',
    )


def initialize():
    """Migrer le modèle existant sans le réentraîner ni changer sa décision."""
    with connection() as db:
        db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        db.execute('''CREATE TABLE IF NOT EXISTS samples (
            features TEXT PRIMARY KEY, target INTEGER NOT NULL, subset TEXT NOT NULL)''')
        db.execute('''CREATE TABLE IF NOT EXISTS versions (
            id TEXT PRIMARY KEY, created TEXT NOT NULL, label TEXT NOT NULL)''')
        db.execute('''CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, status TEXT NOT NULL, heartbeat REAL NOT NULL,
            reference_id TEXT NOT NULL, message TEXT NOT NULL)''')
        db.execute('''CREATE TABLE IF NOT EXISTS imports (
            id INTEGER PRIMARY KEY, created TEXT NOT NULL, summary TEXT NOT NULL)''')
        if db.execute("SELECT value FROM meta WHERE key='active'").fetchone():
            return
        data = load_dataset()
        bundle = joblib.load(MODEL_PATH)
        report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
        checksum = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
        if checksum != bundle['data_sha256'] or checksum != report['data_sha256']:
            raise ValueError('Le modèle initial et les données ne correspondent pas.')
        subsets = {}
        for subset, indices in report['split'].items():
            for index in indices:
                if index in subsets:
                    raise ValueError('Les sous-ensembles du modèle initial se recouvrent.')
                subsets[index] = subset
        if set(subsets) != set(data.index):
            raise ValueError('Les indices du rapport initial sont incomplets.')
        for index, row in data.iterrows():
            db.execute('INSERT INTO samples VALUES (?,?,?)',
                       (_key(row[FEATURES]), int(row['fail']), subsets[index]))
        version = 'initial-' + uuid.uuid4().hex[:12]
        _snapshot(VERSIONS / version, data, bundle, report)
        db.execute('INSERT INTO versions VALUES (?,?,?)',
                   (version, datetime.now(timezone.utc).isoformat(), 'Modèle initial'))
        db.execute("INSERT INTO meta VALUES ('active',?)", (version,))


def version_directory(version):
    # Les identifiants proviennent du registre, jamais d'un chemin envoyé par le client.
    with connection() as db:
        exists = db.execute('SELECT id FROM versions WHERE id=?', (version,)).fetchone()
    if not exists:
        raise ValueError('Version de modèle inconnue.')
    return VERSIONS / version


def active_version():
    if not DATABASE.is_file():
        return None
    with connection() as db:
        row = db.execute("SELECT value FROM meta WHERE key='active'").fetchone()
    return row['value'] if row else None


def activate(version):
    directory = version_directory(version)
    # Vérifier les trois fichiers avant de modifier le pointeur atomique.
    bundle = joblib.load(directory / 'model.joblib')
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    checksum = hashlib.sha256((directory / 'data.csv').read_bytes()).hexdigest()
    if checksum != bundle['data_sha256'] or checksum != report['data_sha256']:
        raise ValueError('Cette version est incomplète ou ses données ont changé.')
    with connection() as db:
        db.execute("UPDATE meta SET value=? WHERE key='active'", (version,))


def state():
    initialize()
    with connection() as db:
        # Un processus arrêté brutalement ne doit pas bloquer les prochains entraînements.
        db.execute("""UPDATE jobs SET status='failed', message=?
                      WHERE status='running' AND heartbeat < ?""",
                   ('Processus interrompu. Un nouvel entraînement peut être lancé.', time.time() - 180))
        return {
            'active': db.execute("SELECT value FROM meta WHERE key='active'").fetchone()['value'],
            'versions': [dict(r) for r in db.execute('SELECT * FROM versions ORDER BY created DESC')],
            'jobs': [dict(r) for r in db.execute('SELECT * FROM jobs ORDER BY heartbeat DESC LIMIT 10')],
            'counts': {r['subset']: r['n'] for r in db.execute(
                'SELECT subset, COUNT(*) AS n FROM samples GROUP BY subset')},
        }


def _csv_rows(content):
    try:
        text = content.decode('utf-8-sig')
        header = text.splitlines()[0]
        separator = ';' if header.count(';') > header.count(',') else ','
        names = next(csv.reader([header], delimiter=separator))
        if len(names) != len(set(names)):
            raise ValueError('En-tête avec des colonnes répétées.')
        frame = pd.read_csv(io.StringIO(text), sep=separator)
    except (UnicodeError, IndexError, pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as error:
        raise ValueError('CSV illisible. Utiliser UTF-8 et une virgule ou un point-virgule.') from error
    missing = [name for name in FEATURES + ['fail'] if name not in frame]
    if missing:
        raise ValueError('Colonnes manquantes : ' + ', '.join(missing))
    if frame.empty:
        raise ValueError('CSV vide.')
    return frame


def import_files(files, persist=False):
    """Contrôler toutes les lignes. Une transaction rend les réimports et accès concurrents idempotents."""
    initialize()
    details = []
    accepted = duplicates = rejected = 0
    with connection() as db:
        known = {row['features']: row['target'] for row in db.execute('SELECT * FROM samples')}
        for name, content in files:
            try:
                frame = _csv_rows(content)
            except ValueError as error:
                details.append({'fichier': name, 'ligne': 0, 'statut': 'Rejet du fichier', 'raison': str(error)})
                rejected += 1
                continue
            for position, (_, row) in enumerate(frame.iterrows(), 2):
                try:
                    values = validate_features(pd.DataFrame([row]))[FEATURES].iloc[0]
                    label = pd.to_numeric(row['fail'], errors='raise')
                    if pd.isna(label) or label not in (0, 1):
                        raise ValueError('La cible fail doit valoir 0 ou 1.')
                    key = _key(values)
                    if key in known:
                        if known[key] != label:
                            raise ValueError('Mesures déjà présentes avec une cible contradictoire.')
                        duplicates += 1
                        status, reason = 'Doublon', 'Observation déjà présente ou répétée dans le dossier.'
                    else:
                        known[key] = int(label)
                        if persist:
                            db.execute('INSERT INTO samples VALUES (?,?,?)', (key, int(label), 'train'))
                        accepted += 1
                        status, reason = 'Ajout', 'Observation réservée à l’apprentissage.'
                except (ValueError, TypeError, OverflowError) as error:
                    rejected += 1
                    status, reason = 'Rejet de la ligne', str(error)
                details.append({'fichier': name, 'ligne': position, 'statut': status, 'raison': reason})
        summary = {'ajouts': accepted, 'doublons': duplicates, 'rejets': rejected}
        if persist:
            db.execute('INSERT INTO imports(created,summary) VALUES (?,?)',
                       (datetime.now(timezone.utc).isoformat(), json.dumps(summary)))
    return summary, pd.DataFrame(details)


def start_training():
    """Figer les données et lancer un processus CPU indépendant de Streamlit."""
    state()
    launch_error = None
    with connection() as db:
        if db.execute("SELECT id FROM jobs WHERE status='running'").fetchone():
            raise ValueError('Un entraînement est déjà en cours.')
        reference = db.execute("SELECT value FROM meta WHERE key='active'").fetchone()['value']
        rows = db.execute('SELECT * FROM samples ORDER BY rowid').fetchall()
        data = pd.DataFrame([json.loads(row['features']) + [row['target']] for row in rows],
                            columns=FEATURES + ['fail'])
        split = {subset: [i for i, row in enumerate(rows) if row['subset'] == subset]
                 for subset in ('train', 'validation', 'test')}
        version = 'xgb-' + uuid.uuid4().hex
        directory = VERSIONS / version
        directory.mkdir(parents=True)
        data.to_csv(directory / 'data.csv', index=False)
        (directory / 'split.json').write_text(json.dumps(split), encoding='utf-8')
        db.execute('INSERT INTO jobs VALUES (?,?,?,?,?)',
                   (version, 'running', time.time(), reference, 'Démarrage du processus XGBoost.'))
        try:
            with (directory / 'training.log').open('w', encoding='utf-8') as log:
                flags = 0
                if os.name == 'nt':
                    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                subprocess.Popen(
                    [sys.executable, '-m', 'src.training_worker', version],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
                )
        except OSError as error:
            db.execute("UPDATE jobs SET status='failed', message=? WHERE id=?", (str(error), version))
            launch_error = error
    if launch_error is not None:
        raise ValueError(f'Impossible de lancer Python : {launch_error}') from launch_error
    return version
