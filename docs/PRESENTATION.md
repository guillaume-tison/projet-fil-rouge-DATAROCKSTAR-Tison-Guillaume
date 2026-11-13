# Guide de présentation du code

## Démonstration en cinq minutes
1. Présentation : « Mon objectif est de détecter les observations associées à une panne à partir de neuf capteurs. »
2. Données : montrer la distribution d'un capteur ; rappeler que les graphiques ne portent que sur l'entraînement.
3. Performances : expliquer rappel et précision, puis lire les cases de la matrice.
4. Détection : soumettre le formulaire, importer un CSV, télécharger les résultats.
5. Conclusion : expliquer pourquoi l'absence de dates empêche d'annoncer un délai avant panne.

## Comprendre les fichiers dans l'ordre
### 1 — main.py
`st.set_page_config` définit la fenêtre. `st.sidebar.radio` sélectionne une page.
`resources()` charge les données, le modèle et les résultats. Le dictionnaire `views` associe chaque nom à un module.
`load_view(...)` affiche la page avec les mêmes ressources.

### 2 — src/models/failure.py
`FEATURES` fixe les neuf colonnes dans le bon ordre. `validate_features` refuse des données incomplètes ou non numériques.
`predict_proba` donne un score pour chaque classe ; nous choisissons explicitement la classe 1.
`score >= seuil` donne un booléen, puis `astype(int)` le convertit en 0 ou 1.
La colonne `fail` d'un CSV importé n'est jamais donnée au modèle.

### 3 — src/train.py
`X` contient les capteurs ; `y` est la cible. `stratify` préserve approximativement les proportions de classes.
Le premier découpage réserve le test ; le second crée la validation dédiée.
`GridSearchCV` compare les hyperparamètres sur cinq plis du seul entraînement.
La Pipeline de régression logistique apprend le scaler à l'intérieur de chaque pli.
`refit='f2'` réentraîne le meilleur réglage sur tout l'entraînement, pas sur le test.
Le seuil est sélectionné sur validation, puis figé avant le test. On conserve le modèle ainsi évalué sans le réentraîner sur toutes les données.

### 4 — src/controllers/failure_controller.py
`cache_data` garde les données calculées en cache ; `cache_resource` garde le modèle partagé en mémoire.
La date de modification des fichiers participe à la clé du cache.
L'empreinte SHA-256 relie le CSV au modèle et au rapport pour éviter des résultats associés au mauvais fichier.

### 5 — src/views/detection.py
Le formulaire regroupe les entrées : la soumission déclenche l'analyse.
`session_state` conserve les dernières mesures soumises pour maintenir le résultat lors d'un téléchargement.
Le mode CSV valide les colonnes avant l'inférence. Les erreurs sont expliquées avec `st.error`.

## Métriques : exemples avec le test livré
La matrice est lue par lignes (vraies classes), puis par colonnes (classes prédites).
Un faux négatif est une panne manquée ; un faux positif est une fausse alerte.
Le rappel = VP / (VP + FN). La précision = VP / (VP + FP).
F2 = 5 × précision × rappel / (4 × précision + rappel).
Un score de 0,8 n'est pas une certitude de panne à 80 % : la calibration reste à valider.
L'importance par permutation décrit l'utilité prédictive, pas la causalité.

## Ce que tu dois savoir expliquer sans lire
- Pourquoi `fail` est exclu de X.
- Pourquoi le test n'est pas utilisé pour choisir le modèle.
- La différence entre hyperparamètre et seuil.
- Le compromis entre pannes manquées et fausses alertes.
- Pourquoi Streamlit charge un modèle au lieu de l'entraîner à chaque clic.
- Pourquoi les résultats ne suffisent pas à valider un déploiement industriel.
