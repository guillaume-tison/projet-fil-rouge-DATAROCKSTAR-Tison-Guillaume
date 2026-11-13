# Vérifications de la version livrée

Environnement testé : Python 3.12.14. Versions figées dans requirements.txt.
Commande : `python -m pytest -q` — **7 tests réussis**.

- Navigation des cinq pages via Streamlit AppTest.
- Soumission du formulaire et affichage du score.
- Ouverture du mode CSV ; lecture de CSV à virgule ou point-virgule testée dans la fonction métier.
- Refus des colonnes manquantes, doublons d’en-tête, valeurs textuelles, manquantes ou infinies.
- Invariance à l’ordre des colonnes et à la présence d’une cible fail modifiée.
- Correspondance entre scores du modèle sauvegardé et rapport du test ; séparation des indices.
- Détection des entrées hors plage.
- Tests hérités exécutés dans une base SQLite temporaire.

L’entraînement complet a été exécuté : Random Forest retenue, seuil 0,3037802213.
Test : 189 observations, 78 vrais positifs, 1 faux négatif, 18 faux positifs, 92 vrais négatifs.
Les tests Streamlit simulent les interactions ; aucune publication externe n’a été effectuée.
Le transfert du fichier via le widget de navigateur et le rendu dans un navigateur Windows n’ont pas été vérifiés manuellement.
