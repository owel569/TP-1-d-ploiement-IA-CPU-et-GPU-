# Résultats traités

`benchmark_summary.csv` transcrit les mesures agrégées des tables `summary_table(...)` conservées dans les sorties des quatre notebooks principaux. Les neuf lignes comprennent les baselines, pipelines principaux et variantes effectivement enregistrés. Elles ont été recoupées avec le tableau de comparaison sauvegardé dans le notebook 05 v2.

Le CSV n’est pas une source brute : les exports JSON/ZIP d’origine sont absents du dépôt. Les valeurs de débit, de latence, d’énergie, de précision proxy et de temps de construction reproduisent les agrégats existants sans recalculer ni modifier les mesures. Les champs `source_notebook` et `source_cell` indiquent la sortie notebook utilisée. `top1_proxy` reprend le Top‑1 calculé par les notebooks avec leur regroupement manuel ImageNet/CIFAR‑10, et ne doit pas être interprété comme une précision CIFAR‑10 standard.

`latency_per_image_mean_ms` est un agrégat dérivé de la durée moyenne d’une passe divisée par 50 images; il est conservé tel que présenté dans le tableau de comparaison. Le script de génération ne modifie pas ce CSV.
