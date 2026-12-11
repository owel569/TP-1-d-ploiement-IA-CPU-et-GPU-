# Limites et interprétation

## Précision : ResNet‑18 ImageNet et CIFAR‑10

Les notebooks utilisent `ResNet18_Weights.IMAGENET1K_V1`, dont la tête renvoie 1 000 logits ImageNet. CIFAR‑10 n’a que 10 classes. Pour comparer à ses étiquettes, le code associe manuellement les indices ImageNet suivants et prend **le maximum des logits de chaque groupe**, puis le maximum entre les dix groupes :

| Classe CIFAR‑10 | Indices ImageNet utilisés | Taille du groupe |
|---|---|---:|
| airplane | 404, 895, 908 | 3 |
| automobile | 436, 468, 511, 609, 627, 656, 661, 751, 817 | 9 |
| bird | `range(7,25)` + `range(80,101)` + `range(127,147)` | 59 |
| cat | 281, 282, 283, 284, 285 | 5 |
| deer | 351, 352, 353 | 3 |
| dog | `range(151,269)` | 118 |
| frog | 30, 31, 32 | 3 |
| horse | 339, 603 | 2 |
| ship | 403, 472, 484, 510, 554, 625, 628, 724, 780, 814, 833, 871, 914 | 13 |
| truck | 555, 569, 675, 717, 734, 864, 867 | 7 |

Les tailles s’étendent de 2 à 118 classes ImageNet. Le maximum d’un groupe plus grand a davantage d’occasions de produire une valeur élevée; ce mécanisme peut donc biaiser la décision en faveur de certains groupes. Les catégories ImageNet ne forment pas non plus une tête CIFAR‑10 entraînée pour ces dix classes.

Ainsi, les 66 % reportés sont une **mesure proxy selon cette agrégation**, sur le sous-échantillon fixe de 50 images. Ils ne doivent pas être annoncés comme une précision Top‑1 CIFAR‑10 standard. L’accord de 100 % signifie seulement que les prédictions de la méthode agrégée concordent avec celles du pipeline de référence sur ces images. Pour évaluer réellement CIFAR‑10, il faudrait, dans une nouvelle expérience autorisée, utiliser une tête adaptée à 10 classes et un protocole d’évaluation approprié; cela n’a pas été fait ici.

## Comparabilité des performances

- Les sorties rapportent des runtimes Colab CPU et GPU et des fréquences CPU nominales différentes (Xeon @ 2,20 GHz et @ 2,00 GHz). Les résultats de notebooks séparés ne constituent pas une comparaison contrôlée CPU contre GPU.
- Les métadonnées GPU identifient une Tesla T4; les sorties de deux notebooks GPU ont des horodatages distincts. L’identité de la session Colab n’est pas établie; des sessions distinctes sont plausibles, mais restent **à vérifier**.
- Les fonctions de mesure prennent un batch CPU et renvoient des logits CPU. Les transferts hôte↔GPU sont inclus; le retour `.cpu()` du runner TensorRT synchronise le flux CUDA. Il ne faut pas interpréter les chiffres comme des temps de calcul GPU seuls.
- Les temps dits de compilation/construction ne couvrent pas les mêmes opérations. Le champ agrégé OpenVINO additionne export ONNX et compilation; TensorRT additionne export et construction de moteur. La conversion ONNX en FP16 est faite en amont et n’est pas ajoutée au champ de build FP16. `torch.compile` mesure un premier appel; TorchScript inclut les opérations de traçage/optimisation et, dans le notebook GPU, des appels initiaux.
- Les sorties présentent cinq exécutions indépendantes, mais ne permettent pas d’établir un contrôle de température, d’horloge, de charge externe ou une répétition sur plusieurs sessions.

## Énergie et résultats manquants

- RAPL est explicitement inaccessible dans les notebooks CPU; l’énergie CPU est indisponible.
- L’énergie GPU issue du compteur NVML peut être influencée par d’autres processus ou par l’activité de la machine partagée.
- Les sorties JSON/ZIP téléchargeables depuis Colab ne sont pas présentes dans le dépôt. Les agrégats conservés sont donc consultables mais les séries brutes au format JSON ne peuvent pas être réanalysées.
- Aucun rapport PDF antérieur, figure exportée indépendante ou fichier CSV/JSON brut n’a été trouvé lors de l’audit; les images intégrées aux sorties notebook, elles, ont été préservées.

## Perspectives

Répéter l’évaluation avec un modèle entraîné pour les dix classes CIFAR‑10, des runtimes matériel documentés et contrôlés, des exports JSON archivés avec leur provenance, et des mesures énergétiques CPU/GPU accessibles et isolées. Ces pistes nécessitent de nouvelles expériences et ne sont pas présentées comme des résultats de ce dépôt.
