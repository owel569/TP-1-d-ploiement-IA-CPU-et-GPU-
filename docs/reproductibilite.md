# Reproductibilité

## Éléments disponibles et indisponibles

Disponibles : cinq notebooks avec leurs cellules de sortie enregistrées; les versions Python, PyTorch, Torchvision et plusieurs composants système affichés dans ces sorties; le sous-échantillon décrit par seed 42 et son hash d’indices; les tableaux agrégés transcrits dans `results/processed/benchmark_summary.csv`; le script de génération des figures et du rapport.

Absents : fichiers JSON individuels des résultats, archives ZIP `results_export*.zip`, données CIFAR‑10 mises en cache, poids ResNet‑18 locaux, noms/identifiants de sessions Colab, et métadonnées complètes de dépendances verrouillées. Les notebooks téléchargent CIFAR‑10 et les poids via les mécanismes PyTorch/Torchvision lorsqu’ils sont relancés; ils ne sont pas inclus ici.

## Versions constatées

| Composant | CPU | GPU |
|---|---|---|
| Python | 3.13.18 | 3.13.16 |
| PyTorch | 2.14.1+cpu | 2.14.1+cu130 |
| Torchvision | 0.29.1+cpu | 0.29.1+cu130 |
| OpenVINO | 2026.4.1-22982-e213a147257-releases/2026/4 (sortie notebook) | sans objet |
| TensorRT | sans objet | 11.5.0.63 |
| CUDA / cuDNN | sans objet | CUDA 13.0 / cuDNN 92800 |
| GPU | sans objet | NVIDIA Tesla T4 |

Ces versions sont la transcription des sorties, pas un fichier de verrouillage garanti installable à l’identique. Les versions actuelles Colab et la disponibilité d’un T4 peuvent varier.

## Reproduire les livrables sans lancer d’expérience

Depuis la racine du dépôt :

```bash
python -m pip install -r requirements-report.txt
python scripts/generate_artifacts.py
```

Cette commande lit uniquement `results/processed/benchmark_summary.csv`, régénère les PNG sous `figures/` et le PDF `rapport/Rapport_TP1.pdf`. Elle ne charge pas les notebooks, les poids ou CIFAR‑10 et ne contacte aucun service externe.

## Relancer les pipelines (nouvelle expérience)

**Attention :** exécuter les notebooks relance les expériences, télécharge CIFAR‑10 et les poids ImageNet si absents, puis écrit des résultats JSON dans le répertoire `results/` du runtime. Cela ne doit pas être fait pour simplement consulter les résultats archivés. Pour une nouvelle campagne, utiliser un runtime Colab CPU pour 01–02 et un GPU compatible pour 03–04; exécuter chaque notebook dans l’ordre et sauvegarder immédiatement les JSON/ZIP de sortie avec les versions et l’identifiant/date du runtime.

Les cellules d’installation montrent les dépendances de chaque pipeline : OpenVINO/ONNX pour 01; PyTorch/Torchvision préinstallés dans Colab pour 02; `onnxconverter-common`, ONNX, TensorRT et `nvidia-ml-py` pour 03; PyTorch/Torchvision et `nvidia-ml-py` pour 04. Les versions exactes de ces dépendances ne sont pas toutes consignées; avant une nouvelle expérience, vérifier la compatibilité des versions et documenter l’environnement obtenu. Aucune dépendance de modèle ou donnée volumineuse n’est fournie dans le dépôt.

La comparaison historique du notebook 05 attend des JSON dans `results/`; ses archives source manquent. Pour régénérer les figures du rapport à partir des données actuellement vérifiables, utiliser le script et le CSV traités plutôt que relancer cette comparaison ou les benchmarks.

## Informations à compléter / vérifier

- Identité de l’étudiant, enseignant, établissement et éventuelle date de soutenance : **À compléter**.
- Noms ou identifiants des sessions Colab, et confirmation qu’elles étaient distinctes : **À vérifier**.
- Archivage des JSON et ZIP bruts d’origine : **à fournir s’ils existent**.
- Contrôle de charge GPU concurrente pendant les mesures NVML : **Non disponible** dans les sorties sauvegardées.
