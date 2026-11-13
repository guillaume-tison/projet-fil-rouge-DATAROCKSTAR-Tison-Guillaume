"""Entraîner hors de l'application : python -m src.train.

Protocole : 60 % apprentissage (CV 5 plis), 20 % choix du seuil, 20 % test final.
Une interaction Streamlit ne déclenche jamais ce script.
"""
import hashlib
import json
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (make_scorer, fbeta_score, precision_score, recall_score,
    accuracy_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.inspection import permutation_importance
from src.models.failure import load_dataset, FEATURES, DATA_PATH, MODEL_PATH, REPORT_PATH

SEED = 42  # Tirages reproductibles dans un même environnement.


def train():
    """Comparer les modèles, figer le seuil, évaluer puis sauvegarder les résultats."""
    data = load_dataset()
    X, y = data[FEATURES], data['fail']  # Exclure la réponse des variables explicatives.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)
    # Les indices permettent de reproduire l'exploration sans consulter le test.
    split = {'train': X_train.index.tolist(), 'validation': X_val.index.tolist(),
             'test': X_test.index.tolist()}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        'f2': make_scorer(fbeta_score, beta=2, zero_division=0),
        'rappel': make_scorer(recall_score, zero_division=0),
        'precision': make_scorer(precision_score, zero_division=0),
        'roc_auc': 'roc_auc',
    }
    # F2 privilégie le rappel, sans ignorer la précision. Ce choix reste pédagogique.
    configurations = {
        'Référence naïve': (DummyClassifier(strategy='most_frequent'), {}),
        'Régression logistique': (
            Pipeline([('scaler', StandardScaler()),
                      ('modele', LogisticRegression(max_iter=2000, random_state=SEED))]),
            {'modele__C': [0.1, 1, 10], 'modele__class_weight': [None, 'balanced']}),
        'Random Forest': (
            RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1),
            {'max_depth': [3, 6, None], 'min_samples_leaf': [2, 5],
             'class_weight': [None, 'balanced']}),
        'Gradient Boosting': (
            GradientBoostingClassifier(random_state=SEED),
            {'n_estimators': [80, 150], 'learning_rate': [0.05, 0.1], 'max_depth': [1, 2]}),
    }
    # C règle la régularisation ; max_depth la profondeur ; min_samples_leaf la taille des feuilles.
    # n_estimators règle le nombre d'arbres ; learning_rate leur contribution dans le boosting.
    rows, searches = [], {}
    for name, (model, grid) in configurations.items():
        search = GridSearchCV(model, grid, scoring=scoring, refit='f2', cv=cv,
                              n_jobs=1, return_train_score=True, error_score='raise')
        search.fit(X_train, y_train)  # Scaler ajusté dans chaque pli grâce à la Pipeline.
        searches[name] = search
        i, results = search.best_index_, search.cv_results_
        rows.append({'modele': name, 'f2_train': float(results['mean_train_f2'][i]),
                     'f2_cv': float(results['mean_test_f2'][i]),
                     'std_f2_cv': float(results['std_test_f2'][i]),
                     'rappel_cv': float(results['mean_test_rappel'][i]),
                     'precision_cv': float(results['mean_test_precision'][i]),
                     'roc_auc_cv': float(results['mean_test_roc_auc'][i]),
                     'parametres': search.best_params_})
        print(name, 'terminé', flush=True)
    winner = max(rows, key=lambda row: row['f2_cv'])  # Sélection sans regarder le test.
    model = searches[winner['modele']].best_estimator_
    positive_column = list(model.classes_).index(1)
    validation_scores = model.predict_proba(X_val)[:, positive_column]
    threshold_rows = []
    for threshold in np.unique(np.r_[0.0, validation_scores, 0.5, 1.0]):
        predictions = (validation_scores >= threshold).astype(int)
        threshold_rows.append({'seuil': float(threshold),
            'f2': fbeta_score(y_val, predictions, beta=2, zero_division=0),
            'precision': precision_score(y_val, predictions, zero_division=0),
            'rappel': recall_score(y_val, predictions, zero_division=0)})
    chosen = max(threshold_rows, key=lambda row: (row['f2'], row['precision'], row['seuil']))
    threshold = chosen['seuil']  # Figer le seuil avant l'unique évaluation finale.
    scores = model.predict_proba(X_test)[:, positive_column]
    predictions = (scores >= threshold).astype(int)
    metrics = {'accuracy': accuracy_score(y_test, predictions),
               'precision': precision_score(y_test, predictions, zero_division=0),
               'rappel': recall_score(y_test, predictions, zero_division=0),
               'f1': f1_score(y_test, predictions, zero_division=0),
               'f2': fbeta_score(y_test, predictions, beta=2, zero_division=0),
               'roc_auc': roc_auc_score(y_test, scores),
               'average_precision': average_precision_score(y_test, scores)}
    # Explication sur validation, sans changer le modèle après avoir lu les résultats du test.
    importance = permutation_importance(model, X_val, y_val, scoring='roc_auc',
                                        n_repeats=20, random_state=SEED, n_jobs=1)
    ranges = {name: {'min': float(X_train[name].min()), 'max': float(X_train[name].max()),
                     'median': float(X_train[name].median())} for name in FEATURES}
    checksum = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()  # Lier les résultats au CSV exact.
    bundle = {'modele': model, 'nom_modele': winner['modele'], 'seuil': threshold,
              'variables': FEATURES, 'plages': ranges, 'version_sklearn': sklearn.__version__,
              'data_sha256': checksum}
    report = {'modele': winner['modele'], 'seuil': threshold, 'seed': SEED,
              'python': platform.python_version(), 'sklearn': sklearn.__version__,
              'data_sha256': checksum, 'split': split, 'comparaison': rows,
              'seuils_validation': threshold_rows, 'metriques_test': metrics,
              'matrice': confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
              'test_labels': y_test.tolist(), 'test_scores': scores.tolist(),
              'importance': [{'variable': name, 'moyenne': float(mean), 'ecart_type': float(std)}
                             for name, mean, std in zip(FEATURES, importance.importances_mean,
                                                        importance.importances_std)]}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Modèle :', winner['modele'], '| seuil :', round(threshold, 4))
    print('Test final :', metrics)
    return report


if __name__ == '__main__':  # Entraîner uniquement si ce fichier est exécuté comme module.
    train()
