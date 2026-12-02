# Détection de panne — Guillaume Tison
Application Streamlit commentée, intégrée à la structure MVC du projet fil rouge.

## Démo en ligne

[Tester l’application sur Streamlit](https://projet-fil-rouge-datarockstar-tison-guillaume-lahknfzmcbk2pjjb.streamlit.app/)

## Démarrage sous Windows / VS Code
Ouvrir **le dossier extrait contenant main.py** dans VS Code, puis son terminal.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py
```
Python 3.12 doit être installé ; à défaut, utiliser `py -m venv .venv` avec une version compatible.
Ouvrir l'adresse locale affichée par Streamlit, généralement http://localhost:8501.
Aucune activation PowerShell n'est nécessaire avec ces commandes.

## Linux / macOS
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run main.py
```

## Entraînement et tests
Un modèle XGBoost et son rapport sont fournis. Ils sont chargés au démarrage, sans apprentissage.
Si le CSV ou la version de scikit-learn ou de XGBoost change, réentraîner dans le même environnement que Streamlit :
```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```
Le temps dépend du processeur ; quelques dizaines de secondes à quelques minutes. Aucun GPU nécessaire.

## Parcours de démonstration
1. Présentation : objectif, protocole et limites.
2. Données : exploration du jeu d'entraînement.
3. Performances : optimisation de XGBoost, classement des configurations, seuil et test final.
4. Détection : formulaire ou CSV ; téléchargement des résultats.
5. Conclusion : portée réelle des résultats et questions pour l'oral.

## Code à présenter
- `main.py` : point d'entrée et navigation.
- `src/models/failure.py` : validation des données et prédiction.
- `src/controllers/failure_controller.py` : chargement et caches Streamlit.
- `src/views/` : affichage des pages.
- `src/train.py` : découpage, GridSearchCV, seuil, test et export.
- `artifacts/` : modèle figé et rapport de son évaluation.
- `notebooks/detection_pannes_commente.ipynb` : explications détaillées pas à pas.
- `docs/PRESENTATION.md` : guide de lecture du code et de démonstration.

## Données et limites
944 observations initiales ; 1 doublon exact supprimé. 9 capteurs et cible `fail`.
Entraînement ~60 % avec CV 5 plis ; validation ~20 % pour le seuil ; test ~20 %.
GridSearchCV évalue 432 configurations XGBoost sur cinq plis. Le F2 moyen en validation croisée détermine les hyperparamètres, puis le F2 sur le jeu de validation dédié détermine le seuil d’alerte. Le jeu de test sert à l’évaluation finale.
Les scores ne sont pas calibrés. Sans dates ni identifiants, pas de démonstration d'anticipation temporelle ni d'indépendance par machine. Les unités et encodages sont à clarifier.
Les résultats du test ont été consultés : de nouvelles optimisations guidées par ces résultats nécessiteront une nouvelle évaluation indépendante.

## Intégration au squelette original
Les pages d'exemple ont été remplacées. Le contrôleur de tennis est conservé mais n'est plus utilisé.
Les anciens modules d'authentification, SQLite, routeur et styles sont conservés, mais hors du parcours de démonstration. L'ancien point d'entrée est archivé dans `docs/main_original.py`.
La démonstration est **sans authentification** : ne pas y exposer de données confidentielles sur un serveur public.
Ne pas publier `data/users.db` ni `session.json`. Le ZIP livré exclut ces données locales, inutilisées par la nouvelle application.
Les anciens tests de base de données ont été rendus indépendants du fichier utilisateur.
Aucune connexion à MLflow n'a été ajoutée dans cette version centrée sur la détection.
Ne jamais charger un modèle joblib reçu d'une source non fiable.

## Import de CSV et versions de modèles

La page **Détection** conserve l’analyse par lot des neuf mesures, avec export des scores
et explication SHAP de la ligne choisie. La cible fail reste facultative pour prédire.

Dans **Entraînement et modèles**, choisir un dossier de CSV ou saisir son chemin local,
puis contrôler les fichiers. Les neuf capteurs numériques finis et la cible fail (0 ou 1)
sont nécessaires à l’enrichissement. Le rapport téléchargeable précise les fichiers et
les lignes rejetés. Le bouton d’enrichissement valide les observations acceptées dans
la base cumulative SQLite, initialisée avec les données existantes. Un nouvel import
des mêmes mesures est sans effet. Une cible contradictoire est rejetée.

Le bouton d’entraînement lance un processus Python indépendant, avec la même grille
XGBoost de 432 configurations et cinq plis. Les prédictions continuent d’utiliser la
version active. Les observations nouvelles rejoignent uniquement l’apprentissage.
Les observations de validation et de test du rapport initial restent figées.
Le seuil est réglé sur validation. Le candidat et la référence active au lancement
sont évalués sur les mêmes observations de test avec leurs seuils respectifs.

Le test historique a déjà été consulté. Les comparaisons successives décrivent ses
résultats et nécessitent un nouveau jeu réservé pour une validation indépendante.

Chaque version contient son modèle, son seuil, son rapport et ses données propres.
Le bouton d’activation choisit explicitement la version utilisée pour prédire et
expliquer avec SHAP. Une version antérieure peut être réactivée.
La base persistante est dans data/model_lifecycle.sqlite et les versions dans
artifacts/versions. Ces fichiers générés sont exclus de Git. Sauvegarder ces deux
emplacements ensemble pour conserver la base et l’historique.
Le script CLI src.train conserve son rôle d’export initial. Pour enrichir et gérer
les versions actives, utiliser la page dédiée de Streamlit.
