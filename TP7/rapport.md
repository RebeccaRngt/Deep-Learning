# RAPPORT TP7

&nbsp;

## Exercice 0 : Mise en place

&nbsp;

0.1)
python       3.10.21
torch        2.14.1+cu130 | CUDA 13.0
torchvision  0.29.2+cu132
tensorboard  2.20.0
GPU          NVIDIA H100 NVL | 100.0 Go | bf16 : True

&nbsp;

## Exercice 1 : Pré-entraîner SimCLR sans étiquettes

&nbsp;

1.1)
- Deux vues identiques (1.5690) : la similarité entre les deux vaut 1. La perte est donc faible, mais pas nulle, car les autres vues peuvent présenter de légères similarités avec l'ancre
- Vues indépendantes (6.3559) : les deux vues n'ont aucun lien. La perte est légèrement supérieure à ln(511) = 6.236 car certains négatifs peuvent avoir des similarités aléatoires.
- Toutes égales (6.2364) : tous les logits sont identiques. La distribution est uniforme, donc la perte vaut ln(511) = 6.2364
La perte initiale est de 6.900, proche de ln(1023) = 6.930 environ. C'est normal, car les poids sont initialisés aléatoirement et les similarités sont proches de zéro.

&nbsp;

1.2) Dimensions et mémoire de la matrice des logits
Pour N = 512 images:
- Dimensions : (2N, 2N) = (1024, 1024)
- Négatifs par ancre : 2N - 2 = 1022
- Mémoire en fp32 : 1024 x 1024 x 4 = 4,19 Mo
La matrice ne représente donc qu'une très petite partie des 2,64 Go de mémoire GPU mesurés (peak_gb). Le reste est principalement utilisé par les activations du ResNet-18, les poids du modèle, les gradients, les états de l'optimisateur et les tenseurs temporaires nécessaires aux calculs

&nbsp;

1.3) La perte dimunue régulièrement passant de 5.4539 à l'époque 1 à 3.0804 à l'époque 30. Les deux courbes continuent donc de progresser à la fin du job. Le modèle n'a pas encore complètement atteint un plateau après 30 époques

&nbsp;

1.4) CIFAR-10 possède 10 classes équilibrées. Environ 1 négatif sur 10 (10%) appartient donc à la même classe que l'ancre, soit environ 102 faux négatifs sur 1022. C'est une source de bruit, car le modèle repousse des images qui appartiennent pourtant à la même classe. Cependant, cela reste acceptable : les vrais positifs et les nombreux vrais négatifs permettent malgré tout d'apprendre des représentations utiles

&nbsp;

1.5) Les vecteurs étant normalisés, la similarité d'une vue avec elle-même vaut: Sii= ZiT x Zi  = 1
Son logit vaut donc : Sii / tau  =1 / 0,2= 5
Sans masquage, l'image serait comparée à elle-même dans le dénominateur de la softmax. Cela ajouterait un terme maximal qui fausserait les probabilités et réduirait l'importance de la vraie paire positive. Le signal contrastif serait perturbé et la qualité des représentations apprises diminuerait

&nbsp;

## Exercice 2 : Évaluer les représentations

&nbsp;

2.1)

| Modèle | Époques | Précision k-NN (h) | Sonde linéaire (h) | Précision tête supervisée |
| ----- | :---: | :---: | :---: | :---: |
| random | - | 39,01 % (0.3901) | 42,64 % (0.4264) | - |
| e30 | 30 | 78,00 % (0.7800) | 81,10 % (0.8110) | - |
| teacher-ep10 | 10 | 66,87 % (0.6687) | 73,15% (0.7593) | - |
| teacher-ep25 | 25 | 70,34 % (0.7034) | 75,93% (0.7593) | - |
| teacher-ep50 | 50 | 72,64 % (0.7034) | 77,51% (0.7700) | - |
| teacher-ep100 | 100 | 71,40 % (0.7140) | 77,51% (0.7751) | - |
| teacher-ep200 | 100 | 75,03 % (0.7503) | 79,57% (0.7957) | - |
| teacher-ep500 | 500 | 87,53 % (0.8753) | 88,87 % (0.8887) | - |
| sup-e30 | 30 | 92,71 % (0.9271) | 92,70 % (0.9270) | 92,60 % (0.9260) |

&nbsp;

2.2)
- La précision progresse globalement avec l'entrainement, malgré une légère baisse du k-NN entre 50 et 100 époques
- La forte progression entre 200 et 500 époques (+12,50 points en k-NN) s'explique notamment par la diminution du taux d'apprentissage, qui permet au modèle de mieux converger
- Notre SimCLR à 30 époques fait mieux que le checkpoint de l'époque 25 : 78,00% contre 70,34% en k-NN et 81,10 % contre 75,93% en sonde. Notre entraînement a terminé son cycle de taux d'apprentissage, contrairement à celui de l'enseignant, prévu sur 500 époques.
SimCLR nécessite un budget d'entraînement important pour atteindre ses meilleurs performances. Un entraînement trop court peut sous-estimer son potentiel

&nbsp;

2.3)

| Espace | Sonde linéaire (100 %) |
| ----- | :---: |
| h (sortie de l'encodeur) | 81,10 % |
| z (sortie de projection) | 76,12 % |

Le constat de l'article SimCLR se vérifie : l'espace h donne une meilleure précision de 4,98 points. Cela s'explique par le fait quela tête de projection apprend à supprimer certaines informations pour rendre les représentations invariantes aux augmentations d'images. L'espace h conserve davantage d'informations utiles à la claissification, contrairement à z, davantage optimisé pour la perte contrastive

&nbsp;

2.4)

Un budget égal peut-être défin de troi façons:
- En nombre d'époques : les deux modèles effectuent 3à époques sur 50 000 images. Ils sont à égalité
- En nombre d'images traitées: Supervisé (30 x 50 000 = 1 500 000 images) et SimCLR (30 x 97 x 1024 = 2 979 840 vues) SimCLR traite donc environ deux 2 fois plus de vues, car chaque image produit deux augmentations
- En temps GPU : SimCLR 10,5 min et Supervisé 3,8 min. SimCLR prend environ 2,76 fois plus temps de temps
Les deux entrainements sont égaux en nombre d'époques, mais pas en nombre d'images traitées ni en temps GPU. SimCLR est plus coûteux en calcul

&nbsp;

2.5)

| Modèle | Etiquettes | Sonde linéaire (h) |
| ----- | :---: | :---: |
| Supervisé | 10 % | 65,26 % |
| SimCLR enseignant (500 ép.) | 10 % | 65,26 % |
| SimCLR enseignant (500 ép.) | 10 % | 65,26 % |
| SimCLR enseignant (500 ép.) | 1 % | 80,70 % |

Avec seulement 10% des étiquettes, SimCLR dépasse le supervisé de 22,07 points. Même avec 1% des étiquettes, il atteint encore 80,70 %. Donc le pré-entrainement auto-supervisé est particulièrement utile lorsqu'on dispose de même beaucoup d'images, ùmais de peu d'étiquettes, Il permet d'apprendre des représentations efficaces avant même utiliser les annotations pour la classification

&nbsp;

2.6) Un ResNet non entraîné atteint déjà 39,01 % en k-NN et 42,64 % en sonde linéaire, au lieu des 10 % atttendus au hasard. Celà s'explique pâr deux raisons:
- achitecture convolutive : même avec des poids aléatoires, les convolutions et les fonctions ReLU extraient des caractéristiques visuelles comme les fomres, les textures et les contours
- Les caractéristiques de CIFAR-10 = les classes possèdent des différences visuelles (couleurs, fonds, ...) que le réseau arrive déjà à représenter
Ainsi, même sans entraînement, les caractéristiques extraites contiennent suffisemment d'informations pour distinguer partiellement les classes

&nbsp;

## Exercice 3 : Température et augmentations

&nbsp;

3.1) 

| Run | k-NN | Alignement | Uniformité | Perte finale |
| ----- | :---: | :---: | :---: | :---: |
| abl-ref | 70,19 % | 0,3566 | -3,6965 | 2,6971 |
| abl-tau005 | 67,63 % | 0,3767 | -3,4433 | 0,7130 |
| abl-tau05 | 66,97 % | 0,2796 | -3,2921 | 4,6796 |
| abl-tau1 | 62,25 % | 0,2391 | -2,7925 | 5,4327 |
| abl-nocolor | 45,90 % | 0,1596 | -3,8430 | 2,0166 |
| abl-nocrop | 43,32 % | 0,0202 | -3,9248 | 1,6042 |

&nbsp;

3.2) 

La température tau = 0,2 donne les meilleurs résultats avec 70,19 % en k-NN
- Tempéature élevée (0,5 ou 1) : la softmax répartir davantage le poids entre les négatifs. Le modèle se concentrer moins sur les négatifs difficiles.
- Température trop faible. (0,05) : le modèle accorde beaucoup de poids aux négatifs les plus similaires qui peuvent être des faux négatifs (images de la même classe)
Une température intermédiaire offre un meilleur équilibre
La température modifie directement l'échelle des logits dans la fonction de perte. Les valeurs de perte ne sont donc pas directement comparables entre différentes températures. Il vaut mieux comparer la précision k-NN et les métriques de représentation

&nbsp;

3.3)
- Sans distorsion de couleur, la précision passe de 70,19 % à 45,90 %
- Sans recadrage, elle tombe à 43,32 %
Ces augmentations sont donc essentiellements pour apprendre de bonnes représentations
Le réseau peut simplement reconnaître les couleurs et les teintes du fond pour identifier deux vue de la même image, au lieu d'apprendre les formes et les caractéristiques des objets

&nbsp;

3.4)
Les tendances sont probablements similaires, mais les écarts de précision peuvent évoluer avec un entraînement plus long et la diminution du taux d'apprentissage. Pour le vérifier, il faudrait relancer les six configurations sur 500 époques avec le même calendrier d'apprentissage. Le coût estimé est d'envieon 155min par run et 925min pour 6 runs. Cela permetterait de vérifier si les conclusions obervées après 10 époques restent valables à long terme

&nbsp;

3.5)
| Run | Micro-batch | Accumulation | Batch effectif | K-NN |
| ----- | :---: | :---: | :---: | :---: |
| abl-b64 | 64 | 1 | 64 | 69,74% |
| abl-b64-acc4 | 64 | 4 | 256 | 69,40% |
| abl-b64 | 256 | 1 | 256 | 70,19 % |

Non, l'accumulation des gradients ne remplace pas un vrai grand batch pour InfoNCE. Elle additionne les gradients de plusieurs micro-batchs, mais chaque calcul de perte utilise toujours seulement 64 images, soit 126 négatifs par ancre, contre 510 avec un vrai batch de 256. Le modèle a donc de moins de négatfs et apprend des représentations légèrement mois performantes. En revanche, l'accumulation consomme moins de mémoire GPU (0,87 Go contre 1,42 Go)

&nbsp;

3.6)
- Avec toutes les augmentations : environ 19,7 à 22,9 s/époque
- Sans recadrage : 18,1 s/époque
- Sans distorsion de couleur : 11,3 s/époque
Les augmentations relentissent l'entrainement car elles demandent des calculs supplémentaires au CPU, notamment pour modifier les images

&nbsp;

## Exercice 4 : Recherche d’images sur CUB-200

&nbsp;

4.1)
Pour des classes parfaitements séparées, les images d'une même classe ont une distance de 0, tandis que celles des autres classes sont à une distance de racine carrée de 2. Avec une marge de 0,2, la perte vaut donc 0, car toutes les contraintes du triplet sont respectées

Résultats sur le jeu de test (seed 0):
| Méthode | Recall@1 | Recall@2 | Recall@4 | Recall@8 |
| ----- | :---: | :---: | :---: | :---: |
| ImageNet | 47,84% | 60,55% | 73,26% | 83,85% |
| Triplet | 46,59% | 59,08% | 71,10% | 81,94% |
| ArcFace | 49,54% | 61,93% | 73,01% | 83,09% |

&nbsp;

4.2)

[Recall@1 de validation pour Triplet et ArcFace](images/courbe_val_recall@1.png)
[Perte d'entrainement pour les deux méthodes](images/courbe_train_loss.png)
[Proportion d'ancres actives pour Triplet](images/courbe_train_active_frac.png)

Meilleures époques:
- Triplet : époque 10 (Recall@1 = 86,07%)
- ArcFace : époque 5 (Recall@1 = 86,91%)
La proportion d'ancres actives diminue au fil de l'entrainement. En effet, de plus en plus de triplets respectent la marge demandée : leur perte deveint null et iles ne produisent plus de gradient

&nbsp;

4.3)
| Méthode | Classes d'entainement | Validation | Test |
| ----- | :---: | :---: | :---: |
| ImageNet | 60,98% | 86,41% | 47,84% |
| Triplet | 80,48% | 86,07% | 46,59% |
| ArcFace | 87,71% | 86,91% | 49,54% |
Ces écarts montrent que les modèles aprennent bien les 80 classes d'entrainement, mais généralisent moins bien aux nouvelles espèces. La validation comporte seulement 20 classes, contre 100 pour le test, ce qui explique aussi son meilleur résultat. La perte d'entrainement ne suiffit pas pour choisir la meilleure époque : elle continue de diminuer alors que la précision de validation peut stagner ou baisser. Il faut donc choisir l'époque selon le Recall@1 de validation pour éviter le surapprentissage

&nbsp;

4.4) Oui, ce recouvrement peut baiser la comparaison, car certaines images de CUB peuvent déjà avoir été veus pendant le pré-entrainement ImageNet. Cela concerne potentiellement toutes les mesures : entrainment, validation et test, notamment la référence ImageNet et les gains du fine-tuning. Pour éviter ce biais, il faudrait utiliser un modèle pé-entrainé sur des images totalement différentes de CUB ou entraîner le modèle depuis zéro

&nbsp;

4.5)
Ecarts de Recall@1 sur le test : 
- Seed 0 : ArcFace (49,54 %) dépasse Triplet (46,59%) de 2,95 points
- Seed 1 : ArcFace (48,31 %) dépasse Triplet (46,83 %) de 1,48 point
Entre deux graines, l'écart est de 0,24 point pour le triplet et 1,23 point pour ArcFace
ArcFace est donc lègèrement meilleur que Triplet, mais l'écart reste modeste et doit être interprété en tenant compte de la variabilité entre gaines
Effet de la marge d'ArcFace:
- Marge 0,3 : Recall@1 validation = 86,91 % , test = 49,54 %
- Marge 0,5 : Recall@1 validation = 8§,07, test = 47,28 %
La marge 0,3 est préférable, car elle donne de meilleurs

&nbsp;

4.6)

| Méthode | Recall@1 validation | Recall@1 test |
| ----- | :---: | :---: |
| ImageNet | - | 47,84% |
| Triplet | 86,24% | 47,72%|
| ArcFace | 87,58% | 50,39% |

ArcFace obtient le meilleur résultat, avec un gain de 2,55 points par rapport à ImageNet. Triplet n'apporte pratiquement aucun gain
La faible gain ne vient pas uniquement d'un muavais réglage, le backbone ResNet-18 est déjà performant grâce au pré-entrainement ImageNet. De plus, le fine-tuning utilise 80 classes d'oiseaux, ce qui limite sa capacité à généraliser aux nouvelles espèces
Pour améliorer les résultats on purrait tester différentes marges et différents lr, augmenter la durée du fine-tuning, utiliser un backbone plus puissant et adapter les augmentations pour mieux préserver les détails des oiseaux, comme les couleurs

&nbsp;

## Exercice 5 : Visualiser et analyser les échecs

&nbsp;

5.1) 

[Capture du projector (UMAP) - encodeur aléatoire](images/projectorUMAP_cifar-10_aleatoire.png)
[Capture du projector (UMAP) - mon SimCLR](images/projectorUMAP_cifar-10_monSimCLR.png)
[Capture du projector (UMAP) - SimCLR de l'enseignant](images/projectorUMAP_cifar-10_teacher.png)
[Capture du projector (UMAP) - supervisé](images/projectorUMAP_cifar-10_supervise.png)


- Encodeur aléatoire (cifar_random) : les 10 classes sont mélangées donc un même nuage, sans séparation claire
- Notre SimCLR (cifar_simclr-e30) : des groupes commencent à apparaître. Les véhicules se rapprochent, mais les animaux restent très mélangés
- SimCL du professeur (cifar_sup-e30) : les classes forment des groupes plus distincts. Quelques rapprochements persistent, notamment entre chat et chien
- Modèle supervisé (cifar_sup-e30) : les classes forment des groupes plus distincts. Quelques rapprochements persistent, comme entre chat et chien
Les animaux sont les classes qui se mélangent le plus, surtout avec les modèles SimCLR. Les véhicules sont égalements proches entre eux. L'encodeur aléatoire mélange toutes les classes, tandis que le modèle supervisé les sépare le mieux.
Les scores k-NN et sonde de l'exo 2 donnent une performance globale, mais ne montrent pas quelles classes sont difficiles à distinguer. UMAP révèle que les véhicules sont mieux séparés que les animaux et que les confusions concernent surtout les classes visuellement proches

&nbsp;

5.2)

[Capture CUB triplet](images/projectorUMAP_cub_triplet.png)
[Capture CUB arcface](images/projectorUMAP_cub_arcface.png)

- Triplet (cub_triplet) : les points forment une structure plus étirée, avec quelques petits groupes isolés. Les voisinages continnent parfois des oiseux d'espèces différentes.
- ArcFace (cub_arcface) : les voisinages semblent légèrement plus cohérents, avec des oiseaux partageant des couleurs et des textures similaires. Cependant, les espèces restent mélangées dans plusieurs zones
ArcFace semble mieux organiser les voisinages locaux que Triplet, sans séparer parfaitement les espèces. Cela correspond à son léger avantage sur les résultats de test : Recall@1 de 49,54% contre 46,59% pour Triplet. Il faut aussi juger les voisinages plutôt que la taille ou la forme globale des amas

&nbsp;

5.3) 

[Failures Triplet](images/failures_triplet.png)
[Failures Arcface](images/failures_arcface.png)

- Espaces très proches : plumages et silhouettes similaires
    - Hypothèse: le modèle ne distingue pas les détails fins
    - Remède : augmenter la résolution et utiliser un backbone plus puissant
- Arrière plan dominant : les voisins partagent le même décor plutôt que la même espèce
    - Hypothèse: le modèle apprend les couleurs et textures du fond
    - Remède : recadrer l'oiseau et varier les arrières-plans
- Pose ou cadrage différents : un même oiseau de face, de dos ou en vol est mal reconnu
    - Hypothèse: le modèle manque d'invariance aux chargements de pose
    - Remède : ajouter des augmentations géométriques
- Mâle et femelle différents : deux individus d'une même espèce ont plumages différents
    - Hypothèse: les différences entre individus sont trop importantes
    - Remède : augmenter K pour mieux représenter la diversité de chaque espèce
- L'oiseau est caché par des branches ou manque de netteté
    - Hypothèse: les détails discriminants ne sont plus visibles
    - Remède : entraîne avec des occultations artificielles modérées

&nbsp;


5.4)
Les projections t-SNE et UMAP sont utiles visualiser les représentations, mais elles ont plusieurs limites:
- Les distances globales ne sont pas fidèles : deux amas éloignés sur l'image ne sont pas forcément très différents dans l'espace d'origine
- La taille des amas peut-être trompeuse : un groupe plus grand n'est pas nécessairement plus dispersé dans l'espace initial
- Les résultats dépendent de paramètres : la graine aléatoire et les hyperparamètres influencent la forme des projections. Pour t-SNE, il s'agit notamment de perplexity ; pour UMAP, de n_neighbors et min_dist
- La réduction en 2D fait perdre de l'information : des points proches sur la figure peuvent être éloignés dans l'espace d'origine et inversement
- Les chevauchements peuvent être trompeurs: ils ne signifient pas toujours que le modèle confond réellement les classes

&nbsp;

## Rapport final

&nbsp;


### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.1 |
| triplet | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8607 | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8048 | 1.2 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8691 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8771 | 1.3 |
| triplet-s1 | triplet | 15 | 5 | 1 | 0.2 | 30.0 | 0.3 | 0.8708 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 0.7429 | 1.8 |
| arcface-s1 | arcface | 15 | 3 | 1 | 0.2 | 30.0 | 0.3 | 0.875 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 0.8046 | 1.8 |
| arcface-m05 | arcface | 15 | 3 | 0 | 0.2 | 30.0 | 0.5 | 0.8607 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 0.8029 | 1.8 |
| triplet-lr3e5 | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8624 | 0.4772 | 0.608 | 0.7338 | 0.8366 | 0.7436 | 1.8 |
| arcface-lr3e5 | arcface | 15 | 15 | 0 | 0.2 | 30.0 | 0.3 | 0.8758 | 0.5039 | 0.6364 | 0.7473 | 0.8418 | 0.8735 | 1.8 |

### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---|---|---|---|---|
| random | random | — | h | 1.0 | 0.3901 | 0.4264 |
| random | random | — | h | 0.1 | 0.3227 | 0.3774 |
| random | random | — | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6382 | 0.6526 |
| e30 | simclr | 30 | h | 1.0 | 0.78 | 0.811 |
| e30 | simclr | 30 | h | 0.1 | 0.7405 | 0.7744 |
| e30 | simclr | 30 | h | 0.01 | 0.6791 | 0.689 |
| e30 | simclr | 30 | z | 1.0 | 0.7693 | 0.7612 |
| e30 | simclr | 30 | z | 0.1 | 0.7367 | 0.7423 |
| e30 | simclr | 30 | z | 0.01 | 0.6876 | 0.6531 |

### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0804 | 0.7804 | 0.2962 | -3.7672 | 20.5 | 10.5 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 19.7 | 3.1 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 22.2 | 3.9 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 22.9 | 3.7 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 14.2 | 2.5 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 11.3 | 2.0 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 18.1 | 3.3 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 22.5 | 3.9 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 14.5 | 3.1 | 0.87 |

### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---|---|---|---|---|
| e30 | 30 | 1.0 | 0 | 0.926 | 3.8 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6456 | 0.7 |

&nbsp;

2)
- Convergence de SimCLR : la perte diminue de 6.8997 à 3.0804 en 30 époques (10,5 min). Le k-NN atteint 78,00% et la sonde linéaire 81,10 %. L'entrainement de l'enseignant continue de progresser jusqu'à 500 époques : k-NN 87,53 % et sonde 88,87 %
- Effet des augmentations : sans distorsion des couleurs , le k-NN tombe à 45,90 %, et sans recadrage à 43,32 %, contre 70,19 % avec les deux augmentations. Elles aident donc le modèle à apprendre des caractéristiques plus pertinentes que les simples couleurs ou la géométrie 
- Evolution des triplets actifs : avec Triplet (lr=1e-4) leur proportion passe de 100% à 71, 34% à l'époque 15. Celà signifie que davantage de triplets respectent la marge. Avec lr = 3e-5, elle reste à 100%, car l'apprentissage est plus lent
- Organisation des espaces : sur CIFAR-10, UMAP montre un fort mélange avec l'encodeur aléatoire, une meilleure spération avec SimCLR et des groupes plus distincts avec le modèle supervisé. Sur CUB-200, ArcFace présente des voisinages légèrement plus cohérents que Triplet, avec un Recall@1 de 49,54 % contre 46,59 %. Les grilles d'échec montrent toutefois des confusions entre espèces proches, des effets d'arrière-plan, de pose et d'occultation

&nbsp;

3)
Pré-entrainement auto-supervisé : Je recommande SimCLR dans ce cas, car un million d'images non annotées permet d'apprendre des représentations sans avoir besoin de toutes les étiquettes. les 5000 images annotées peuvent ensuite servir à entraîner une sonde linéaire ou à affiner le modèle (fine-tuning). Cette approche est particulièrementintéressante si les images appratiennent à un domaine spécifique. En revanche, si un modèle pré-entrainé adapté existe déjà et que le budget de calcul est. limité, le transfert supervisé est plus économique
Perte ppur un moteur de recherche de produits similaires: Je choisirais ArcFace, car elle donne de meilleurs résultats que Triplet sur CUB-200 : Recall@1 de 49,54% contre 46,59% (seed 0) et 50,39 % avec un taux d'apprentissage réduit. Elle permet donc de mieux rapprocher les produits similaires dans l'espace dans l'espace des représentations. Pour la recherche, les images sont transformées en vecteurs normalisés, puis comparées par similarité cosinus. Une blibliothèque comme FAISS permet d'accélérer la recherche sur un grand catalogue

Coût de calcul : sur CUB-200, ArcFace prend environ 1,3 minute pour 15 époques. A grande échelle, le coût augmente avec le nombre d'images, d'époques et la taille du modèle. SimCLR demande aussi davantage de calcul: sur CIFAR-10, environ 10,5 minutes contre 3,8 minutes pour l'entrainement supervisé à budget d'époques égal