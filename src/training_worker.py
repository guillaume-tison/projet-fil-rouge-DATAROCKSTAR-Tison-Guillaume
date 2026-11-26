"""Processus indépendant. L'entraînement publie un candidat sans changer le modèle actif."""
import json
from pathlib import Path
import sys
from threading import Event, Thread
import time
import traceback

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, fbeta_score, roc_auc_score,
)

from src.models.lifecycle import connection, VERSIONS
from src.models.failure import FEATURES


def run(version):
    directory = VERSIONS / version
    stopped = Event()

    def heartbeat():
        while not stopped.wait(10):
            with connection() as db:
                db.execute("UPDATE jobs SET heartbeat=? WHERE id=? AND status='running'",
                           (time.time(), version))

    def progress(message):
        with connection() as db:
            db.execute("UPDATE jobs SET heartbeat=?, message=? WHERE id=? AND status='running'",
                       (time.time(), message, version))

    thread = Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        from src.train import train
        with connection() as db:
            job = db.execute('SELECT * FROM jobs WHERE id=?', (version,)).fetchone()
        if job is None or job['status'] != 'running':
            raise ValueError('Tâche inactive.')
        data = pd.read_csv(directory / 'data.csv')
        split = json.loads((directory / 'split.json').read_text(encoding='utf-8'))
        report = train(data=data, split=split, output_dir=directory,
                       xgboost_only=True, progress=progress)
        candidate = joblib.load(directory / 'model.joblib')
        candidate['version_id'] = version
        joblib.dump(candidate, directory / 'model.joblib')
        reference_id = job['reference_id']
        reference = joblib.load(VERSIONS / reference_id / 'model.joblib')
        test = data.loc[split['test']]
        results = []
        for name, bundle in [(reference_id, reference), (version, candidate)]:
            model = bundle['modele']
            scores = model.predict_proba(test[FEATURES])[:, list(model.classes_).index(1)]
            predictions = scores >= bundle['seuil']
            results.append({
                'version': name, 'seuil': bundle['seuil'],
                'accuracy': accuracy_score(test['fail'], predictions),
                'precision': precision_score(test['fail'], predictions, zero_division=0),
                'rappel': recall_score(test['fail'], predictions, zero_division=0),
                'f2': fbeta_score(test['fail'], predictions, beta=2, zero_division=0),
                'roc_auc': roc_auc_score(test['fail'], scores),
            })
        report['comparison_versions'] = results
        report['reference_id'] = reference_id
        report['evaluation_note'] = (
            'Test historique figé, déjà consulté. La comparaison est descriptive. '
            'Une nouvelle évaluation indépendante nécessite de nouvelles données réservées.'
        )
        (directory / 'report.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8',
        )
        with connection() as db:
            if db.execute('SELECT status FROM jobs WHERE id=?', (version,)).fetchone()['status'] != 'running':
                raise ValueError('La tâche a expiré avant sa publication.')
            db.execute('INSERT INTO versions VALUES (?,?,?)',
                       (version, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'XGBoost enrichi'))
            db.execute("UPDATE jobs SET status='complete', heartbeat=?, message=? WHERE id=?",
                       (time.time(), 'Candidat prêt. Activation manuelle disponible.', version))
    except BaseException as error:
        traceback.print_exc()
        with connection() as db:
            db.execute("UPDATE jobs SET status='failed', heartbeat=?, message=? WHERE id=?",
                       (time.time(), f'{type(error).__name__} : {error}', version))
    finally:
        stopped.set()
        thread.join(timeout=12)


if __name__ == '__main__':
    # Le registre contrôle les identifiants acceptés par le processus.
    version = sys.argv[1]
    if not version.startswith('xgb-') or not version[4:].isalnum():
        raise ValueError('Identifiant de tâche incorrect.')
    run(version)
