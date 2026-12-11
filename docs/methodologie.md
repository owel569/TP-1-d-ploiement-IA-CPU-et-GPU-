# Méthodologie et résultats vérifiés

Les résultats numériques ci-dessous proviennent des sorties enregistrées des notebooks 01 à 04 et du tableau sauvegardé dans la comparaison v2. Le CSV [benchmark_summary.csv](../results/processed/benchmark_summary.csv) est une transcription agrégée, car les JSON/ZIP bruts ne sont pas inclus dans le dépôt. Aucune valeur n’a été extrapolée.

## Les quatre pipelines

### 1. CPU — PyTorch, ONNX et OpenVINO

Le ResNet‑18 PyTorch eager est exporté en ONNX, puis lu par OpenVINO et compilé sur le plugin CPU avec `PERFORMANCE_HINT=LATENCY`. Le notebook affiche un export ONNX de 3,51 s, `compile_model` d’environ 0,12 s et un temps de construction agrégé de 3,637201 s (export + compilation). Les mesures sauvegardées sont 17,371663 images/s en moyenne (écart-type 0,242900; min. 17,094466; max. 17,625667), une latence moyenne de batch de 575,737421 ms et 66 % de Top‑1 proxy. RAPL n’étant pas lisible, l’énergie CPU n’est pas disponible.

### 2. CPU — `torch.compile` et TorchScript

Le pipeline principal compile le modèle avec `torch.compile(..., backend="inductor")`; le temps mesuré au premier appel est de 34,805976 s. La variante applique `torch.jit.trace`, `torch.jit.freeze` et `torch.jit.optimize_for_inference`; sa mise en place est de 8,208945 s. Les débits moyens enregistrés sont respectivement 14,239246 et 14,343936 images/s. Le baseline eager est 11,958238 images/s. Ces temps de préparation ont des périmètres différents et ne sont pas directement équivalents à une construction ONNX/TensorRT.

### 3. GPU — ONNX et TensorRT

Le graphe est exporté en ONNX, puis parsé et construit en moteur TensorRT. La variante FP16 convertit aussi le graphe ONNX vers FP16 en conservant les types d’entrée/sortie. Le runner reçoit un batch CPU, copie l’entrée en mémoire CUDA, exécute le moteur de façon asynchrone et récupère la sortie sur CPU; ce retour synchronise le flux. Les débits moyens sont 1 163,662484 images/s en FP32 et 2 963,641913 images/s en FP16. Le temps de construction agrégé sauvegardé est respectivement 9,053309 s et 25,453559 s. Pour FP16, le code ne semble pas inclure le temps de conversion ONNX FP16 dans ce champ agrégé; il faut donc lire celui-ci comme un périmètre partiel de préparation, non comme le coût total complet de conversion.

### 4. GPU — `torch.compile` et TorchScript

Le pipeline principal est `torch.compile(..., backend="inductor")`, avec compilation chronométrée au premier appel (19,350266 s). La variante TorchScript trace le modèle sur CUDA, le fige et applique `optimize_for_inference`; le temps de mise en place enregistré est de 1,465983 s. Son intervalle comprend également les appels initiaux visibles dans la cellule. Les débits moyens enregistrés sont 880,473590 et 1 053,933239 images/s, face au baseline eager GPU de 921,077402 images/s.

## Débits, variabilité et gains

| Plateforme et configuration | Débit moyen ± écart-type (images/s) | Min–max (images/s) | Préparation enregistrée (s) |
|---|---:|---:|---:|
| CPU eager | 11,958238 ± 0,002173 | 11,955290–11,960584 | 0,000000 |
| CPU OpenVINO | 17,371663 ± 0,242900 | 17,094466–17,625667 | 3,637201 |
| CPU `torch.compile` | 14,239246 ± 0,233777 | 13,990614–14,567991 | 34,805976 |
| CPU TorchScript | 14,343936 ± 0,185907 | 14,173603–14,636120 | 8,208945 |
| GPU eager | 921,077402 ± 2,739846 | 916,884543–923,826906 | 0,000000 |
| GPU TensorRT FP32 | 1 163,662484 ± 4,971089 | 1 158,160906–1 171,441181 | 9,053309 |
| GPU TensorRT FP16 | 2 963,641913 ± 25,907663 | 2 934,047546–2 996,609319 | 25,453559 |
| GPU `torch.compile` | 880,473590 ± 6,591876 | 873,079200–887,944435 | 19,350266 |
| GPU TorchScript | 1 053,933239 ± 6,559732 | 1 047,553200–1 062,070003 | 1,465983 |

Formules :

- **Accélération** = débit optimisé / débit eager de la même plateforme.
- **Gain de débit (%)** = ((débit optimisé − débit eager) / débit eager) × 100 = (accélération − 1) × 100.

Les gains dérivés des moyennes sauvegardées sont CPU OpenVINO +45,27 %, CPU `torch.compile` +19,07 %, CPU TorchScript +19,95 %, GPU TensorRT FP32 +26,34 %, GPU TensorRT FP16 +221,76 %, GPU `torch.compile` −4,41 % et GPU TorchScript +14,42 %. Les baselines ont par définition une accélération de 1 et un gain de 0 %. Ces calculs n’ajoutent aucune mesure.

## Latence

La latence batch moyenne (batch de 10 images) sauvegardée est de 836,240 ms pour le CPU eager, 575,737 ms pour OpenVINO, 702,422 ms pour CPU `torch.compile`, et 697,240 ms pour CPU TorchScript. Sur GPU, elle est de 10,855 ms pour eager, 8,591 ms TensorRT FP32, 3,372 ms TensorRT FP16, 11,356 ms `torch.compile`, et 9,486 ms TorchScript. Les écarts-types batch correspondants figurent dans le CSV et les graphiques.

La latence par image dans le CSV reprend l’agrégat du tableau sauvegardé. La durée d’une passe complète de 50 images est également conservée dans ce fichier.

## Précision et accord numérique

Le champ Top‑1 proxy vaut 0,66 (66 %) pour toutes les configurations et l’accord des prédictions agrégées avec la référence vaut 1,00 (100 %). La méthode utilise des groupes ImageNet de tailles inégales; cette valeur n’est pas une véritable précision Top‑1 CIFAR‑10. Le maximum d’écart absolu de logits entre chaque pipeline et la référence est conservé dans le CSV; le plus grand est 0,064439 pour TensorRT FP16. Le niveau d’accord de prédictions ne signifie pas que les logits sont identiques.

## Énergie disponible

| Configuration GPU | Énergie moyenne (J/image) ± écart-type | Puissance moyenne (W) |
|---|---:|---:|
| Eager | 0,075206 ± 0,007645 | 69,279776 |
| TensorRT FP32 | 0,057947 ± 0,006023 | 67,434006 |
| TensorRT FP16 | 0,024030 ± 0,005761 | 71,293358 |
| `torch.compile` | 0,077411 ± 0,007432 | 68,155909 |
| TorchScript | 0,063782 ± 0,007689 | 67,218718 |

L’énergie CPU n’est pas disponible car RAPL n’était pas accessible dans les sorties enregistrées. Les mesures GPU proviennent de NVML et peuvent intégrer l’activité du GPU partagée; elles ne mesurent pas nécessairement la seule consommation attribuable au modèle.
