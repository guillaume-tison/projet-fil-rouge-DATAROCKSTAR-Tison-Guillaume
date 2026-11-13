"""Attributions SHAP du score de la classe panne."""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.models.failure import FEATURES, validate_features


def explain_scores(frame, bundle, background):
    """Expliquer le même score que la page de détection, sur une échelle de 0 à 1."""
    import shap

    values = validate_features(frame)
    model = bundle['modele']
    positive = list(model.classes_).index(1)

    if isinstance(model, XGBClassifier):
        explainer = shap.TreeExplainer(
            model, data=background, model_output='probability',
            feature_perturbation='interventional',
        )
        explanation = explainer(values)
    else:
        # L'énumération exacte est possible avec les neuf capteurs, y compris pour un pipeline.
        def failure_score(rows):
            return model.predict_proba(pd.DataFrame(rows, columns=FEATURES))[:, positive]

        explanation = shap.ExactExplainer(failure_score, background)(values, silent=True)

    scores = model.predict_proba(values)[:, positive]
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    if not np.allclose(scores, reconstructed, rtol=0, atol=1e-6):
        raise ValueError('Les contributions SHAP ne reconstituent pas le score de panne.')
    return explanation
