# TP1 — Déploiement et optimisation d’un modèle IA sur CPU et GPU

Ce dépôt rassemble quatre pipelines de déploiement d’un ResNet‑18 pré-entraîné ImageNet, leurs notebooks d’origine avec sorties enregistrées, une comparaison et un rapport fondés sur les résultats disponibles. Les expériences ne sont pas relancées lors de la génération du rapport ou des figures.

> **Interprétation scientifique :** le modèle produit 1 000 logits ImageNet. La valeur de 66 % reportée dans les notebooks est calculée après un regroupement manuel de classes ImageNet vers CIFAR‑10; elle ne constitue pas une précision Top‑1 CIFAR‑10 standard. Voir [Limites et interprétation](docs/limites_et_interpretation.md).

## Objectifs

- Comparer les méthodes de conversion et d’optimisation de l’inférence sur CPU et GPU.
- Documenter débit, latence, variabilité, temps de préparation, précision proxy et énergie lorsqu’elle est mesurée.
- Préserver les sorties expérimentales et rendre explicites les limites de reproductibilité.

## Pipelines

| Pipeline | Notebook | Méthodes principales |
|---|---|---|
| CPU 1 | [01_CPU_ONNX_OpenVINO.ipynb](notebooks/01_CPU_ONNX_OpenVINO.ipynb) | PyTorch eager → ONNX → OpenVINO CPU |
| CPU 2 | [02_CPU_TorchCompile_TorchScript.ipynb](notebooks/02_CPU_TorchCompile_TorchScript.ipynb) | eager, `torch.compile` / Inductor; variante TorchScript |
| GPU 1 | [03_GPU_ONNX_TensorRT.ipynb](notebooks/03_GPU_ONNX_TensorRT.ipynb) | ONNX → TensorRT FP32 et FP16 |
| GPU 2 | [04_GPU_TorchCompile_TorchScript.ipynb](notebooks/04_GPU_TorchCompile_TorchScript.ipynb) | eager, `torch.compile` / Inductor; variante TorchScript |
| Comparaison | [05_Comparaison_Globale.ipynb](notebooks/05_Comparaison_Globale.ipynb) | comparaison historique des exports de résultats |

L’ancienne comparaison est conservée dans [`archive/`](archive/05_Comparaison_Graphiques_ancienne_version.ipynb). La version v2 a été retenue car elle sépare mieux les vues CPU/GPU et représente les données indisponibles explicitement.

## Environnements constatés dans les sorties

- CPU : Intel Xeon annoncé à 2,20 GHz; Python 3.13.18, PyTorch 2.14.1+cpu et Torchvision 0.29.1+cpu.
- GPU : NVIDIA Tesla T4; hôte Intel Xeon annoncé à 2,00 GHz; Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 et cuDNN 92800. TensorRT 11.5.0.63 est indiqué dans le notebook TensorRT.
- Les configurations GPU et CPU proviennent de notebooks/runtime distincts; la comparaison CPU↔GPU n’est donc pas un test contrôlé sur une même machine.
- Le protocole commun utilise 50 images CIFAR‑10, batch de 10, 5 passes de chauffe, 5 exécutions mesurées et 10 passes de 50 images par exécution. Les notebooks conservent les détails et sorties d’origine.

## Résultats vérifiés dans les sorties enregistrées

Les débits ci-dessous sont les moyennes déjà enregistrées, en images/s. Le CSV [benchmark_summary.csv](results/processed/benchmark_summary.csv) contient les écarts-types, minima, maxima et autres agrégats disponibles. Il s’agit d’une transcription vérifiée des tableaux de sortie des notebooks, et non des fichiers JSON bruts.

| Configuration | Débit moyen (images/s) | Gain vs eager de la même plateforme |
|---|---:|---:|
| CPU PyTorch eager | 11,958 | référence |
| CPU OpenVINO | 17,372 | +45,27 % |
| CPU `torch.compile` | 14,239 | +19,07 % |
| CPU TorchScript | 14,344 | +19,95 % |
| GPU PyTorch eager | 921,077 | référence |
| GPU TensorRT FP32 | 1 163,662 | +26,34 % |
| GPU TensorRT FP16 | 2 963,642 | +221,76 % |
| GPU `torch.compile` | 880,474 | −4,41 % |
| GPU TorchScript | 1 053,933 | +14,42 % |

Les gains sont calculés par `((débit optimisé − débit eager) / débit eager) × 100`; ils sont dérivés des moyennes sauvegardées. Les résultats d’énergie sont disponibles uniquement pour les configurations GPU (compteur NVML); les mesures CPU RAPL sont absentes. Le rapport détaille les latences, la dispersion et les réserves d’interprétation.

## Ouvrir les notebooks

Les notebooks sont accessibles depuis les badges Colab de chaque fichier ou par leurs liens GitHub ci-dessus. Dans Colab, sélectionner un runtime CPU pour les notebooks 01–02 et un GPU T4 pour 03–04. Exécuter les cellules dans l’ordre **relance les expériences** et peut retélécharger CIFAR‑10 et les poids pré-entraînés; ne pas relancer si l’objectif est seulement de consulter les résultats archivés.

Les cellules d’installation des notebooks installent les dépendances propres à chaque pipeline. Les environnements d’origine étaient Colab; les versions actuelles disponibles dans Colab peuvent différer des versions consignées dans les sorties.

## Reproduire les graphiques et le rapport

La génération des livrables utilise uniquement les agrégats enregistrés dans le CSV; elle ne lance ni benchmark ni notebook :

```bash
python -m pip install -r requirements-report.txt
python scripts/generate_artifacts.py
```

Le CSV est documenté dans [`results/processed/`](results/processed/README.md). Les JSON et archives de résultats bruts auxquels le notebook 05 fait référence ne sont pas présents; aucun fichier brut artificiel n’a été créé. Voir [Reproductibilité](docs/reproductibilite.md) pour les prérequis, les fichiers externes et les limites de reconstruction.

## Structure

```text
notebooks/     quatre pipelines et comparaison globale, sorties conservées
archive/       ancienne version du notebook de comparaison
results/raw/   inventaire des fichiers bruts absents
results/processed/ CSV vérifié dérivé des tableaux sauvegardés
figures/       graphiques régénérables depuis le CSV
rapport/       rapport PDF
docs/          protocole, méthodologie, limites et reproductibilité
scripts/       génération déterministe des graphiques et du PDF
```

## Rapport

Le rapport universitaire est disponible ici : [Rapport_TP1.pdf](rapport/Rapport_TP1.pdf). Il indique l’étudiant **GUIMBETI Japheth**, l’enseignant **M.BENEL MOSTAFA** et l’établissement **EIGSI**.

## Documentation

- [Protocole expérimental](docs/protocole_experimental.md)
- [Méthodologie et résultats](docs/methodologie.md)
- [Limites et interprétation](docs/limites_et_interpretation.md)
- [Reproductibilité](docs/reproductibilite.md)
