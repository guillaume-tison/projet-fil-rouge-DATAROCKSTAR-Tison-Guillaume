# Vérifications de la version livrée

Environnement testé : Python 3.14 et scikit-learn 1.8.0 dans un environnement de test isolé.
Commande : `python -m pytest -q` — **7 tests réussis**.

- Navigation des cinq pages via Streamlit AppTest.
- Soumission du formulaire et affichage du score.
- Ouverture du mode CSV ; lecture de CSV à virgule ou point-virgule testée dans la fonction métier.
- Refus des colonnes manquantes, doublons d’en-tête, valeurs textuelles, manquantes ou infinies.
- Invariance à l’ordre des colonnes et à la présence d’une cible fail modifiée.
- Correspondance entre scores du modèle sauvegardé et rapport du test ; séparation des indices.
- Détection des entrées hors plage.
- Tests hérités exécutés dans une base SQLite temporaire.

L’entraînement complet a été exécuté : XGBoost retenu après 432 configurations sur cinq plis, seuil 0,0900.
Test : 189 observations, 79 vrais positifs, 0 faux négatif, 30 faux positifs, 80 vrais négatifs.
Les tests Streamlit simulent les interactions ; aucune publication externe n’a été effectuée.
Le transfert du fichier via le widget de navigateur et le rendu dans un navigateur Windows n’ont pas été vérifiés manuellement.
