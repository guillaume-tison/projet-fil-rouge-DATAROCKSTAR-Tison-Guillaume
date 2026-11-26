"""Régressions des imports durables et des jeux réservés."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import pandas as pd
import pytest

from src.models import lifecycle
from src.models.failure import load_dataset


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, 'DATABASE', tmp_path / 'lifecycle.sqlite')
    monkeypatch.setattr(lifecycle, 'VERSIONS', tmp_path / 'versions')
    lifecycle.initialize()
    return lifecycle


def test_import_idempotence_conflicts_and_reserved_rows(registry):
    initial = load_dataset()
    fresh = initial.iloc[:2].copy()
    fresh['footfall'] += 100000
    contradictory = initial.iloc[:1].copy()
    contradictory['fail'] = 1 - contradictory['fail']
    files = [('new.csv', fresh.to_csv(index=False, sep=';').encode()),
             ('conflict.csv', contradictory.to_csv(index=False).encode()),
             ('old.csv', initial.iloc[:1].to_csv(index=False).encode()),
             ('bad.csv', b'AQ,AQ,fail\n1,2,0')]
    before = registry.state()['counts']
    summary, details = registry.import_files(files)
    assert summary == {'ajouts': 2, 'doublons': 1, 'rejets': 2}
    assert registry.state()['counts'] == before
    assert 'cible contradictoire' in ' '.join(details['raison'])
    registry.import_files(files, persist=True)
    second, _ = registry.import_files(files, persist=True)
    assert second == {'ajouts': 0, 'doublons': 3, 'rejets': 2}
    after = registry.state()['counts']
    assert after['train'] == before['train'] + 2
    assert after['test'] == before['test']
    assert after['validation'] == before['validation']


def test_concurrent_imports_have_no_duplicates(registry):
    fresh = load_dataset().iloc[:1].copy()
    fresh['footfall'] += 100000
    files = [('new.csv', fresh.to_csv(index=False).encode())]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: registry.import_files(files, persist=True)[0], range(2)))
    assert sum(result['ajouts'] for result in results) == 1
    assert sum(result['doublons'] for result in results) == 1


def test_invalid_measurements_and_labels(registry):
    frame = load_dataset().iloc[:3].copy().astype(object)
    frame.iloc[0, 0] = None
    frame.iloc[1, 1] = 'texte'
    frame.iloc[2, -1] = 2
    summary, _ = registry.import_files([('bad.csv', frame.to_csv(index=False).encode())], persist=True)
    assert summary == {'ajouts': 0, 'doublons': 0, 'rejets': 3}


def test_failed_launch_is_retryable_and_active_version_preserved(registry, monkeypatch):
    active = registry.active_version()
    monkeypatch.setattr(registry.subprocess, 'Popen', lambda *a, **k: (_ for _ in ()).throw(OSError('launch failed')))
    with pytest.raises(ValueError):
        registry.start_training()
    assert registry.active_version() == active
    # Une erreur de lancement doit être enregistrée et ne pas bloquer le prochain essai.
    assert registry.state()['jobs'][0]['status'] == 'failed'
    with pytest.raises(ValueError, match='Impossible'):
        registry.start_training()
    with pytest.raises(ValueError):
        registry.activate('../incorrect')
    assert registry.active_version() == active


def test_stale_worker_recovery(registry):
    active = registry.active_version()
    with registry.connection() as db:
        db.execute('INSERT INTO jobs VALUES (?,?,?,?,?)',
                   ('xgb-old', 'running', time.time() - 200, active, 'old'))
    assert registry.state()['jobs'][0]['status'] == 'failed'


def test_training_reuses_reserved_split_and_writes_a_candidate(registry, tmp_path, monkeypatch):
    import hashlib
    import joblib
    from src import train

    source = registry.version_directory(registry.active_version())
    data = pd.read_csv(source / 'data.csv')
    original_report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
    output = tmp_path / 'candidate'
    output.mkdir()
    data.to_csv(output / 'data.csv', index=False)
    monkeypatch.setattr(train, 'XGBOOST_GRID', {'n_estimators': [3], 'max_depth': [2]})
    report = train.train(data, original_report['split'], output, xgboost_only=True)
    bundle = joblib.load(output / 'model.joblib')
    assert report['split'] == original_report['split']
    assert report['grid_xgboost']['combinaisons'] == 1
    assert report['data_sha256'] == hashlib.sha256((output / 'data.csv').read_bytes()).hexdigest()
    scores = bundle['modele'].predict_proba(data.loc[report['split']['test'], train.FEATURES])[:, 1]
    import numpy as np
    np.testing.assert_allclose(scores, report['test_scores'])
    assert registry.active_version() == source.name
