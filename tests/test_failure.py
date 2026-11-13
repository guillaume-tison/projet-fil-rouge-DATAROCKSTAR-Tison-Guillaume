"""Tests des entrées et du contrat entre entraînement et inférence."""
import json
import numpy as np
import pandas as pd
import pytest
from src.models.failure import (FEATURES, REPORT_PATH, load_dataset, load_bundle,
                                validate_features, predict, read_prediction_csv)


def test_invalid_inputs():
    frame = load_dataset()[FEATURES].iloc[:2].copy()
    with pytest.raises(ValueError, match='manquantes'):
        validate_features(frame.drop(columns=FEATURES[0]))
    with pytest.raises(ValueError, match='aucune'):
        validate_features(frame.iloc[:0])
    bad = frame.astype(float)
    bad.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match='infinies'):
        validate_features(bad)
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match='manquantes'):
        validate_features(bad)
    text = frame.astype(object)
    text.iloc[0, 0] = 'invalide'
    with pytest.raises(ValueError, match='nombres'):
        validate_features(text)


def test_csv_and_order_and_target_exclusion():
    frame = load_dataset().iloc[:3]
    bundle = load_bundle()
    expected = predict(frame, bundle)
    # Changer l'ordre et la cible ne doit pas changer la prédiction.
    shuffled = frame[list(reversed(frame.columns))].copy()
    shuffled['fail'] = 1 - shuffled['fail']
    pd.testing.assert_frame_equal(expected, predict(shuffled, bundle))
    parsed = read_prediction_csv(frame.to_csv(index=False, sep=';').encode())
    pd.testing.assert_frame_equal(parsed, frame[FEATURES])
    with pytest.raises(ValueError, match='répétés'):
        read_prediction_csv(b'AQ,AQ\n1,2\n')
    with pytest.raises(ValueError, match='illisible'):
        read_prediction_csv(b'')


def test_saved_model_matches_report():
    data = load_dataset()
    bundle = load_bundle()
    report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
    result = predict(data.loc[report['split']['test']], bundle)
    np.testing.assert_allclose(result['score_panne'], report['test_scores'])
    train, val, test = [set(report['split'][name]) for name in ['train', 'validation', 'test']]
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert train | val | test == set(data.index)
    assert result['score_panne'].between(0, 1).all()
    assert (result['alerte_panne'] == (result['score_panne'] >= bundle['seuil']).astype(int)).all()


def test_out_of_training_range():
    frame = load_dataset()[FEATURES].iloc[:1].copy()
    bundle = load_bundle()
    frame.iloc[0, 0] = bundle['plages'][FEATURES[0]]['max'] + 100
    assert predict(frame, bundle)['hors_plage_entrainement'].iloc[0]
