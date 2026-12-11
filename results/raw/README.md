# Données brutes — inventaire

Aucun export JSON, ZIP, CSV de mesures brutes ou fichier de données expérimental indépendant n’est présent dans l’état du dépôt audité. Les notebooks écrivent normalement un JSON par pipeline puis proposent de télécharger une archive `results_export.zip`; ces fichiers ne sont pas versionnés ici.

Les cellules de sortie enregistrées des notebooks contiennent des tableaux récapitulatifs et les cinq débits observés par configuration. Ces sorties ont été conservées. Le fichier dans `results/processed/` est une transcription agrégée, explicitement dérivée de ces tableaux; ce n’est ni une mesure brute ni un remplacement des JSON absents.

Pour retrouver les données brutes originales, fournir les exports JSON produits par les notebooks 01 à 04 ou les archives exportées depuis les runtimes Colab. Ne pas relancer les benchmarks pour compléter cet inventaire sans autorisation.
