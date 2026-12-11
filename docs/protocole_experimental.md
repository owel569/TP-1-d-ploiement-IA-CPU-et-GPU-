# Protocole expérimental observé

Ce document décrit les cellules enregistrées des notebooks; il ne prescrit pas de relancer les mesures. Les paramètres n’ont pas été modifiés dans le cadre de la finalisation.

## Données, modèle et prétraitement

- Jeu de données : CIFAR‑10, partition de test (`train=False`).
- Échantillon : 50 indices choisis sans remise avec `numpy.random.RandomState(42)`. Le hash d’indices enregistré est `3fb089145f7501be08d1825dfa25324f`.
- Modèle : `torchvision.models.resnet18` avec `ResNet18_Weights.IMAGENET1K_V1`, en mode évaluation. Sa tête prédit 1 000 classes ImageNet.
- Prétraitement : redimensionnement bilinéaire vers 224 × 224, conversion tensorielle, normalisation ImageNet (moyennes 0,485/0,456/0,406; écarts-types 0,229/0,224/0,225).
- Taille de batch : 10 images; tenseur complet enregistré de forme (50, 3, 224, 224), type float32.

## Mesures

- 5 passes de chauffe, exclues des mesures.
- 5 exécutions indépendantes par configuration.
- Chaque exécution chronomètre 10 passes sur les 50 images (500 inférences image au total par exécution).
- Le débit est le nombre total d’images divisé par la durée de l’exécution. Le tableau d’origine résume les cinq exécutions par moyenne, écart-type d’échantillon, minimum et maximum.
- La latence batch est la moyenne des durées observées pour les batches de 10 au cours de ces passes. La latence image et la durée d’une passe de 50 images sont également enregistrées.
- Le code commun reçoit des batches CPU et renvoie des logits CPU. Les fonctions d’inférence GPU transfèrent donc les entrées/sorties; l’appel `.cpu()` de TensorRT synchronise le flux. Les mesures GPU ne sont pas un temps noyau seul.
- Les données de sortie des pipelines sont écrites dans des JSON dans `results/`, puis un ZIP peut être téléchargé depuis Colab. Ces JSON/ZIP ne figurent pas dans le dépôt audité.

## Environnements capturés

| Runtime | Informations affichées dans les sorties |
|---|---|
| CPU | Intel Xeon CPU @ 2,20 GHz; 2 CPU; 1 thread PyTorch |
| GPU | NVIDIA Tesla T4; Intel Xeon CPU @ 2,00 GHz; 2 CPU; 1 thread PyTorch; CUDA 13.0; cuDNN 92800; pilote NVIDIA 580.82.07 |

Les notebooks CPU et GPU ne partagent pas une fiche d’environnement strictement identique. Les résultats doivent être comparés au sein de chaque plateforme; ils ne démontrent pas à eux seuls un facteur d’accélération contrôlé entre CPU et GPU.

## Mesure énergétique

Le code utilise le compteur d’énergie NVML pour le GPU et Intel RAPL pour le CPU lorsqu’ils sont accessibles. Les sorties enregistrées signalent explicitement l’échec de lecture RAPL (`/sys/class/powercap/intel-rapl:0/energy_uj`) sur CPU. Les valeurs d’énergie CPU sont donc indisponibles, pas nulles.
