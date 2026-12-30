# RAPPORT TP8

&nbsp;

## Exercice 0 : Mise en place

&nbsp;

0.1) Sortie de ex0.sh
python       3.10.21
torch        2.14.1+cu130 | CUDA 13.0
numpy        2.2.6
faiss        1.14.3 | GPU : False
tensorboard  2.20.0
GPU          NVIDIA L4 | 23.7 Go
CPU du job   4 | OMP_NUM_THREADS = 4
ratings.dat  OK (/mnt/hdd/homes/jromero/tp8/ml-1m/ratings.dat)
movies.dat   OK (/mnt/hdd/homes/jromero/tp8/ml-1m/movies.dat)
users.dat    OK (/mnt/hdd/homes/jromero/tp8/ml-1m/users.dat)
FAISS : top-10 identique à torch.topk pour 1.000 des requêtes (12.8 ms pour 1 000 requêtes)

&nbsp;

## Exercice 1 : Préparer MovieLens-1M

&nbsp;

1.1) Le jeu de données a 6040 utilisateurs, 3706 films et 1000209 interactions. Sa densité est de 0,0447 ce qui signifie que les utilisateurs ont noté suelement une petite partie des films disponibles. Chaque utilisateur a donné entre 20 et 2314 notes, avec une médiane de 96 notes. On remarque que certains films sont beaucoup plus populaires que les autres. Il sera donc difficile de battre la popularité, car les films les plus connus ont déjà beaucoup d'interactions

&nbsp;

1.2) On remarque que 53,2 % des interactions consécutives d'un même utilisateur ont exactement la même date. De plus, pour 42,1% des utilisateurs, les deux films ont la même date. Cela signifie qu'on ne peut pas toujours savoir quel film a été vu en dernier. Il faut donc utiliser un départage déterministe, c'est-à-dire toujours la même règle pour obtenir un résultat stable. Ces égalités peuvent poser problème pour le modèle séquentiel, car l'ordre des films peut être incorrect. Le modèle risque donc d'apprendre une mauvaise succession de films

&nbsp;

1.3) Dans le jeu de données complet, on garde toutes les notes, même celles de 1 étoile. On obtient 1000209 interactions. Avec data_r4, on garde seulement les notes supérieures ou égales à 4 étoiles. Il reste alors 575 281 interactions. On remarque donc qu'en appliquant ce seuil, on supprime une partie importante des interactions. Les utilisateurs et les films sont aussi moins nombreux. Le seuil change la définition d'un positif : une note de 4 ou 5 étoiles signifie que l'utilisateur a aimé le film. Les notes plus faibles sont considérées comme négatives ou non positives. L'évaluation mesure donc davantage la capcité du modèle à recommander des films appréciés. Il est mieux de garder toutes les notes car cela permet de conserver toutes les informations et de ne pas perdre les avis négatifs. Cependant, utiliser un seuil de 4 étoiles est interessant si l'objectif est uniquement de recommander des films que les utilisateurs aiment

&nbsp;

## Exercice 2 : Évaluer correctement, et la baseline popularité

&nbsp;

2.1)
Le modèle de popularité a les résultats suivants:
- Recall@10 : 0,0353
- NDCG@10 : 0,0173
- Recall@20 : 0,0636
- NDCG@20 : 0,0244
Cela montre que le modèle arrive à retrouver une petite partie des films attendus, en privilégiant les films les plus populaires

&nbsp;

2.2)
Le HR@10 avec 100 négatifs échantillonnés est de 0,4363, alors que le Recall@10 sur tout le catalogue est seulement 0,0353. L'écart est très important. Cela s'explique par le fait qu'avec seulement 100 films négatifs, le modèle a beaucoup moins de films à classer. Il est donc plus facile de trouver le bon film dans les 10 premiers. Sur tout le catalogue, la difficulté est plus grande. C'est le piège dans 100 négatifs échantillonnés  : les résultats peuvent sembler mielleurs qu'ils ne le sont réellement

&nbsp;

2.3)
Sans retirer les films déjà vus, les résultats diminuent:
- Recall@10 : 0,0164
- NDCG@10 : 0,0085
- Recall@20 : 0,0363
- NDCG@20 : 0,0135
Les résultats sont moins bons car le modèle recommande aussi des films que les les utilisateurs ont déjà vus. Ces films prennent de la place dans le classement et empêchent de recommander de nouveaux films intéressants

&nbsp;

2.4)
Avec le modèle constant, toutes les prédictions sont identiques. Les résultats sont donc de 0 lorsque les ex equo sont comptés contre le modèle. Avec l'option optimistic , les ex aequo sont ignorés dans le calcul. Le modèle obtient alors 1 partout. Cela montre que le résultat dépend beaucoup de la manière de gérer les égalités. Un modèle réem qui peut produire beaucoup d'ex aequo est un modèle qui donne le même score  tous les films, par exemple un modèle constant

&nbsp;

2.5)
Le modèle de popularité obtient:
- Populartié moyenne : 0,4163
- Couverture : 0,0534
- GAP N : 2,8355
- GAP D : 1,6637
- GAP B : 1,0338
On remarque que le modèle recommande uniquement des flms populaires (pct_popular = 1.0). Il utilise donc une toute petite partie du catalogue et favorise fortement les films connus

&nbsp;

## Exercice 3 : Two-Tower, négatifs in-batch et FAISS

&nbsp;

3.1)
Les 5 tests les résultats suivants:
- Utilisateur = film : 0,0492. La perte est très faible, car les vecteurs des utiilisateurs et des films sont très identiques. Le modèle reconnaîte donc facilement les bons films
- Vecteurs indépendants : 6,9315. La perte est supérieure à log(B), car les vecteurs sont aléatoires et ne permettent pas de reconnaître le bon film. La prédiction est donc presque impossible
- Tous égaux : 6,2383. La perte est égale à log(B), car tous les films ont le même score. Le modèle ne peut pas faire différence
- Un film deux fois : 0. La perte est nulle, car les deux films sont identiques. Il n'y a donc aucune difficulté à les reconnaître
- LogQ uniforme : 0,0492. Le résultat est identique au prelier test, car la correction ne change rien lorsque les probabilités sont uniformes

&nbsp;

3.2)
Voici les résultats des 4 modèles testés

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10 |
| ----- | :---: | :---: | :---: | :---: | :---: |
| Popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,4363 |
| sm | 0,0434 | 0,0204 | 0,0808 | 0,0297 | 0,5205 |
| sm-logq | 0,0709 | 0,0394 | 0,1387 | 0,0544 | 0,7008 |
| sm-logq-feat | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,6644 |
| sm-logq-t05 | 0,0775 | 0,0375 | 0,1358 | 0,0521 | 0,6656 |


| Modèle | Pop. moyenne | Couverture | GAP N | GAP D | GAP B | Meilleure époque | Durée (min) |
| ----- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularité | 0,4163 | 5,34% | 2,8355 | &,6637 | 1,0338 | - | - |
| sm | 0,0493 | 99,57% | -0,8794 | -0,7393 | -0,4652 | 5 | 0,39 |
| sm-logq | 0,1948 | 56,26% | 0,1339 | 0,2549 | 0,2732 | 16 | 0,33 |
| sm-logq-feat | 0,1927 | 58,20% | 0,1411 | 0,2396 | 0,2523 | 20 | 0,54 |
| sm-logq-t05 | 0,1814 | 66,03% | 0,0470 | 0,1658 | 0,1964 | 18 | 0,40 |


[Capture de l'évolution du NDCG@10 sur la validation](images/ex3_courbe_NDCG@10.png)


On remarque que sm-logq-feat obtient le meilleur NDCG@10 de validation, avec 0,0463. Le modèle sm-logq reste cependant très proche. Les modèles avec logQ sont meilleurs que le modèle sans correction. La popularité seule reste une bonne référence, mais les modèles appris obtiennent de meilleurs résultats de recommandation

&nbsp;

3.3)
En comparantnsm et sm-logq, on remarque une forte amélioration des résultats:
- Recall@10 passe de 0,0434 à 0,079
- NDCG@10 passe de 0,0204 à 0,0394
La popularité moyenne passe de 0,0493 à 0,1948
- La part de films populaires passe de 23,25% à 86,16%
La correction logQ améliore donc beaucoup la précision, mais les recommandations deviennent aussi beaucoup plus populaires
Cela s'explique par le fait que les négatifs in-batch sont souvent des films populaires, car ils apparaissent plus souvent dans les intéractions. La correction modifie leur poids dans le calcul de la perte et change donc les recommandations obtenues

&nbsp;

3.4)
Avec les features, le Recall@20 sur les films peu populaires passe de 0,0533 à 0,057. Le résultat s'améliore donc légèrement. Le Recall@20 global reste presque identique : 0,1387 sans features contre 0,1386 avec features. Les features peuvent aider pour le cold-start, car elles apportent des informations sur les films même lorsqu'ils ont peu d'interactions. On peut donc dire qu'elles améliorent un peu les recommandations de films peu populaires, mais qu'elles n'apportent pas une grande amélioration des résultats globaux

&nbsp;

3.5)
Les listes obtenues avec FAISS sont identiques à celles de PyTorch pour 100% des utilisateurs. Le Recall@10 est de 0,079
Les temps de recherche sont :
- Recherche en lot de 6040 utilisateurs : 1602 ms
- Temps par utilisateur dans le lot : 265,2 µm
- Recherche d'un seul utilsateur : 0,387 ms
La recherche en lot demande jusqu'à 2 323 voisins, car cetains utilisateurs ont déjà vu beaucoup de films (jusqu'à 2 313). Il faut récupérer plus de 10 films pour pouvoir retirer ceux qui ont déjà été vus et garder 10 recommandations. Ce filtrage demande de calculer et de trier beaucoup plus de résultats. Un index exact suffit ici, car le catalogue ne contient que 3706 films. En revanche, avec 10 millions d'articles, la recherche exacte serait beaucoup trop coûteuse en temps et en caclul. Un index approximatif serait alors plus adapté.

&nbsp;

3.6)
Voici les résultats de l'index IVF selon le nombre de recherches effectuées dans les groupes (nprobe) :

| nprobe | Rappel de l'index | Temps par requête |
| ----- | :---: | :---: |
| 1 | 41,83 % | 2,7 µs |
| 2 | 63,16 % | 2,7 µs |
| 4 | 82,17 % | 2,7 µs |
| 8 | 93,15 % | 2,4 µs |
| 16 | 98,35 % | 2,5 µs |
| 64 | 100 % | 6,6 µs |

Plus le nombre de groupes explorés augmente, plus le rappel se rapproche de 100 %. En contrepartie, le temps de recherche augmente. Je choisirais nprobe = 16, car il permet d'obtenir 98,35 % de rappel avec seulement 2,5 µs par requête. C'est un bon compromis entre rapidité et précision, avec un rappel presque identique à celui de l'index exact

&nbsp;

## Exercice 4 : Pointwise, pairwise, listwise

&nbsp;

4.1)
J'ai calculé la moyenne et l'écart-type des trois graines (0, 1 et 2)

| Perte | NDCG@10 | Recall@10 | Popuarité moyenne |
| ----- | :---: | :---: | :---: |
| BCE | 0,0317 ± 0,0017 | 0,0662 ± 0,0035 | 0,2227 |
| BPR | 0,0312 ± 0,0006 | ,063
0 ± 0,0008 | 0,1697 |
| Softmax | 0,0206 ± 0,0002 | 0,0437 ± 0,0020 | 0,0480 |
| Softmax + logQ | 0,0396 ± 0,0002 | 0,0810 ± 0,0017 | 0,1949 |

Les résultats montrent que Softmax + logQ est la meilleur méthode pour le NDCG@10 et le Recall@10. Les différences entre les pertes sont généralement plus importantes que les différences entre les graines. Par exemple, Softmax + logQ obtient un NDCG@10 supérieur de 0,079 à celui de BCE. Les écarts entres les graines restent assez faibles. Les résultats sont donc plutôt stables

&nbsp;

4.2)
Chaque perte n'utilise pas le ême nombre de négatifs :
- BCE : 1 négatif par positif
- BPR : 1 négatif par positif pour former un triplet
- Softmax : 511 négatifs par positif avec un bacth de 512
- Softmax : 511 négatifs aussi mais avec une correction logQ
Softmax utilise beaucoup plus de négatifs que BCE et BPR. CEla peut expliquer ses meilleurs résultats losqu'on ajoute logQ : le modèle compare chaque positif à beaucoup plus de films. La correction logQ permet aussi de mieux prendre en compte la fréquence des films dans les négatifs du batch


&nbsp;

4.3)
[Capture de la courbe train/easy_frac de BPR](images/ex4_courbe_train_easy_frac.png)

On remarque que les paires faciles augmentent rapidement au début, puis se stabilisent autour 90,7 %. Cela signifie que le modèle apprend rapidemment à distinguer les films positifs des films négatifs faciles. Le problème est que les paires faciles n'apportent presque plus d'informations au modèle. Il reste surtout des paires difficiles à apprendre. C'est le même problème que les triplets faciles vus en séance 7. Pour améliorer cela, je proposerais d'utiliser des négatifs plus difficiles , afin que le modèle continue à apprendre des exemples intéressants

&nbsp;

4.4)
Le classement obtenu avec 100 négatifs échantillonés :

| Perte | NR@10_s100 |
| ----- | :---: |
| Softmax + logQ | 0,7008 |
| BCE | 0,6753 |
| BPR | 0,6543 |
| Softmax | 0,5205 |

Le classement reste le même qu'avec le Recall@10 et le NDCG@10 su tout le catalogue. Softmax + logQ reste donc le meilleur modèle, tandis que Softmax sans correction obtient les moins bons résultats. Cependant, les valeurs de HR@10_s100 sont beaucoup plus élevées que celle du Recall@10 sur tout le catalogue. Comme l'expliquent Krichene et Rendle (2020) l'évaliuation avec des négatifs échantillonés peut donner une image différente des performances réelles. Elle dépend aussi du choix des négatifs et de leur nombre

&nbsp;

## Exercice 5 : SASRec

&nbsp;

5.1)
Le modèle SASRec obtient sur le test :
- Recall@10 : 0,3242
- NDCG@10 : 0,1884
- Popularité moyenne : 0,1299
- Couverture
Il propose donc des recommandations assez variées, avec un popularité moyenne faibke. Pa rapport au modèle e popularité, il fait mieux en couverture (0,6843 contre 0,0534) et recommande des films moins populaires en moyenne (0,1299 contre 0,4163). Je n'ai pas les métriques exactes du meilleur Two-Tower dans les résultats présents ici : je ne peux donc pas faire une comparaison chifrée faible avec lui

[Capture de la courbe du NDCG@10 de validation](images/ex5_courbe_ndcg@10.png)


Le score progresse surtout, puis se stabilise autouir de 0,20. LE meilleur résultat est atteint à l'époque 190

&nbsp;

5.2)
Quand on mélange l'ordre des séquences à chauque époque, les performances chutent fortement, Recall@10 passe de 0,3242 à  0,0722 et NDCG@10 passe de 0,1884 à 0,0354. On perd donc environ 78% du Recall@10 et 81% du NDCG@10. CEla montre que la grande majorité du gain de SASRec vient de l'ordre des interactions: le modèle apprend les habitudes et l'évolution des goûts à partir de la succession des films. Cela rejoint la question 1.2 : une partie des interactions ont exactement la même date. L'ordre réel est donc parfois incertain. mais cela ne veut pas dire que l'ordre n'apporte aucune information. Le mélange détuit aussi les relations temporelles qui sont réellement  présentes

&nbsp;

5.3)
A la première époque, les pertes sont presque identiques:
- ce : 7,6635
- padmask : 7,6632
Mais les résultats de test sont très différents. Avec ce, Le Recall@10 est de 0,3242 et le NDCG@10 de 0,1884. Avec padmask, ils tombent respectivement à 0,0091 et 0,0045. Le modèle avec masque ne semble donc presque rien apprendre
La sportie de test_padmask.py permet de comprendre le problème :
- En mode entraînement, la sortie ne contient pas de NaN
- En mode évaluation, les positions de remplissage de la première séquence produisent des NaN
Comme les sequences sont complétées à gauche, la première position est une position de remplissage. Si on masque toutes les positions de remplissage, cette première position ne peut plus regarder aucune position autorisée. Le mécaniseme d'attention se retrouve alors sans valeur sur laquelle calculer son softmax, ce qui produit des NaN en évaluation. Cela explique les très mauvaises métriques de padmask. Je n'ai toutefois pas le contenu de common.py dans les éléments fournis, donc je ne peux pas confirmer précisement ce que ferait le modèle sans sa dernière ligne dans rank_of_target

&nbsp;

5.4)
FAISS retrouve les mêmes listes que torch.topk pour 99,98% des utilisateurs. Le Recall@10 obtenu est de 0,3242, comme avec le calcul Pytorch. Les deux méthodes donnent donc pratiquement les mêmes résultats. Le produit scalaire non normalisé convient à IndexFlatIP parce que cet index calcule directement le produit scalaire entre les vecteurs. Il n'est pas nécessaire de normaliser les vecteurs si l'on veut reproduire le classement utilisé par le modèle. La normalisation serait nécéssaire si 'lon vouleit comparer les vecteurs avec la similarité cosinus

&nbsp;

## Rapport final

&nbsp;

1)

### results_baselines.csv

| tag | model | split | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop | pop | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 1.0 | 2.8355 | 1.6637 | 1.0338 | 0.0 |
| pop-global | pop | global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.34 | 0.0399 | 1.0 | 8.9161 | 1.7078 | 1.0589 | 0.0 |
| pop | pop | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 1.0 | 2.8355 | 1.6637 | 1.0338 | 0.0 |
| ease | ease | llo | 300 | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 | 0.9539 | 0.5938 | 0.504 | 0.3558 | 0.0383 |

### results_sasrec.csv

| tag | model | split | loss | shuffle | padding_mask | dim | max_len | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ce | sasrec | llo | ce-full | 0 | 0 | 64 | 200 | 0 | 190 | 0.2019 | 1.14 | 0.3242 | 0.1884 | 0.4325 | 0.2158 | 0.8283 | 0.1299 | 0.6843 | 0.6605 | -0.1995 | -0.164 | -0.173 | 0.3435 |
| shuffled | sasrec | llo | ce-full | 1 | 0 | 64 | 200 | 0 | 170 | 0.039 | 1.12 | 0.0722 | 0.0354 | 0.1227 | 0.048 | 0.6866 | 0.1925 | 0.6927 | 0.8112 | 0.0216 | 0.2397 | 0.3105 | 0.0468 |
| padmask | sasrec | llo | ce-full | 0 | 1 | 64 | 200 | 0 | 1 | 0.0049 | 0.01 | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.166 | 0.0545 | 0.6936 | 1.1047 | 0.0767 | -0.5174 | 0.0 |
| ce-global | sasrec | global | ce-full | 0 | 0 | 64 | 200 | 0 | 175 | 0.0599 | 0.98 | 0.0619 | 0.0295 | 0.0958 | 0.038 | 0.5686 | 0.1017 | 0.4622 | 0.6234 | 1.8267 | -0.2358 | -0.1944 | 0.0565 |

### results_tt.csv

| tag | model | split | loss | logq | features | tau | dim | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sm | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 0 | 5 | 0.0265 | 0.39 | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | 0.2325 | -0.8794 | -0.7393 | -0.4652 | 0.105 |
| sm-logq | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 0 | 16 | 0.0444 | 0.33 | 0.079 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.8616 | 0.1339 | 0.2549 | 0.2732 | 0.0533 |
| sm-logq-feat | two-tower | llo | softmax | 1 | 1 | 0.1 | 64 | 0 | 20 | 0.0463 | 0.54 | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.582 | 0.8501 | 0.1411 | 0.2396 | 0.2523 | 0.057 |
| sm-logq-t05 | two-tower | llo | softmax | 1 | 0 | 0.05 | 64 | 0 | 18 | 0.0426 | 0.4 | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.8108 | 0.047 | 0.1658 | 0.1964 | 0.0562 |
| bce | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.037 | 0.7 | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.9065 | 0.4518 | 0.4247 | 0.3854 | 0.0273 |
| bpr | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.0359 | 0.57 | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | 0.8237 | -0.0544 | 0.0789 | 0.1603 | 0.0468 |
| bce-s1 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 1 | 13 | 0.0358 | 0.39 | 0.0664 | 0.0317 | 0.1184 | 0.0447 | 0.6626 | 0.2242 | 0.4811 | 0.9136 | 0.5446 | 0.4317 | 0.371 | 0.0265 |
| bpr-s1 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 1 | 20 | 0.0357 | 0.38 | 0.0637 | 0.031 | 0.1154 | 0.044 | 0.6513 | 0.1701 | 0.5866 | 0.8264 | -0.0326 | 0.0799 | 0.1588 | 0.0391 |
| sm-s1 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 1 | 12 | 0.0251 | 0.4 | 0.0459 | 0.0208 | 0.0821 | 0.0299 | 0.53 | 0.047 | 0.9906 | 0.2175 | -0.8816 | -0.7542 | -0.4839 | 0.1099 |
| sm-logq-s1 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 1 | 17 | 0.0463 | 0.4 | 0.0823 | 0.0397 | 0.1401 | 0.0542 | 0.6967 | 0.1947 | 0.5602 | 0.8619 | 0.1311 | 0.2578 | 0.2663 | 0.0529 |
| bce-s2 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 2 | 14 | 0.0352 | 0.5 | 0.0626 | 0.03 | 0.1093 | 0.0418 | 0.6584 | 0.2216 | 0.4879 | 0.9109 | 0.4561 | 0.4195 | 0.3795 | 0.0269 |
| bpr-s2 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 2 | 20 | 0.0345 | 0.48 | 0.0621 | 0.0318 | 0.1127 | 0.0445 | 0.6497 | 0.1695 | 0.5893 | 0.8198 | -0.0495 | 0.0833 | 0.146 | 0.0456 |
| sm-s2 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 2 | 8 | 0.0261 | 0.4 | 0.0419 | 0.0206 | 0.077 | 0.0294 | 0.5265 | 0.0478 | 0.997 | 0.2219 | -0.88 | -0.7488 | -0.4789 | 0.1062 |
| sm-logq-s2 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 2 | 19 | 0.046 | 0.42 | 0.0816 | 0.0397 | 0.1401 | 0.0543 | 0.6985 | 0.1951 | 0.5615 | 0.8656 | 0.1494 | 0.2562 | 0.2691 | 0.0513 |
| sm-logq-global | two-tower | global | softmax | 1 | 0 | 0.1 | 64 | 0 | 5 | 0.0294 | 0.37 | 0.0398 | 0.0193 | 0.0746 | 0.028 | 0.4559 | 0.1431 | 0.6082 | 0.7654 | 0.6259 | 0.2892 | 0.2913 | 0.0109 |

&nbsp;

2)
Les modèles de popularité ont les biais les plus forts. Leurs GAP sont positifs pour les trois groupes, surtout pour les utilisateurs niche. Ils recommandent donc beaucoup trop de films populaires par rapport à ce que ces utilisateurs regardent. Le two-Tower softmax simple a plutôt des GAP négatifs : il ne favorise pas assez les films populaires par rapport aux profils des groupes. Avec logQ, les GAP deviennent posititfs, mais restent bien plus faibles que ceux de la popularité. SASRec est interessant : ses 3 GAP sont négatifs. Il ne semble donc pas amplifier la popularité et garde une bonne couverture de 0,6843. Le meilleur modèle en NDCG est donc aussi l'un des moins biaisés. En revanche, il faut faire attention : SASRec global a un GAP niche très positif (1,8267), ce qui mpntre que le résultat dépend aussi du protocole de découpage

&nbsp;

3)
Dans ce protocole, les données sont séparées selon une date commune. C'est diff"rent du leave-last-out, où on garde les utilisateurs ayant un historique et on retire leurs dernières interactions pour le test

Les 3 résultats globaux sont :

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10 s100 |
| ----- | :---: | :---: | :---: | :---: | :---: |
| Popularité globale | 0,0568 | 0,0309 | 0,0949 | 0,0405 | 0,4805 |
| Two-Tower global | 0,0398 | 0,0193 | 0,0746 | 0,0280 | 0,4559 |
| SASRec global | 0,0619 | 0,0295 | 0,0958 | 0,0380 | 0,5686 |

Le classement n'est donc pas exactement le même qu'en leave-last-out. En global, SASRec reste devant le Two-Tower, mais le popularité obtient un NDCG@10 légèrement supérieur à SASRec (0,0309 contre 0,0295). En leave-last-out, SASRec est largement meilleur que les autres modèles. Le protocole global est plus proche d'un vrai déploiement, car il respecte une date de coupure commune et peut inclure des utlisateurs qui n'avaient pas encore d'histoire d'entrairement. Je ne peux pas donner le nombre exact d'utilisateurs en validation et en test, n la proportion d'utilsateurs sans histoire : ces informations ne figurent pas dans les sorties partagées ici. Il faut les récupérer dans le journal de ex1.sh. Pour utilisateur sans historique, le Two-Tower basé sur les identifiants ne dispose pas d'un embedding utilisateur appris pour lui. SASRec ne dispose pas non plus d'une séquence passée pour construire une représentation utile. Dans les deux cas, il faut prévoir une solution de repli, par exemple des recommandations populaires ou une étape de collecte des préférences

&nbsp;

4)
Non, le classement en HR@10_s100 n'est pas le même que celui sur tout le catalogue
Par ex, en leave-last-out:
- SASRec est premier avec un HR@10 de 0,8283
- Le Two-Tower logQ arrive ensuite avec 0,7008
- SASRec shuffled obtient 0,6866
- BCE obtient 0,6753
- BPR obtient 0,6543
Mais sur le catalogue complet, SASRec shuffled a un NDCC@10 de 0,0354, supérieur à celui de BCE (0,0334) et BPR (0,0307), tandis que le Two-Tower logQ obtient 0,0394. Les métriques échantillonées peuvent donc changer le classement, car elles ne comparent rapidement, mais il vaut mieux privilégier les mesures sur le catalogue complet pour juger la qualité réelle du classement

&nbsp;

5)
Pour une plateforme avec 10 millions de films et une limite de 50ms par requête, je choisirais une architecture en plusieurs étapes
1. Génération des candidats : utiliser un Two-Tower entraîné avec une perte softmax et une correction logQ. Les négatifs peuvent être les autres films du batch, complétés par des négatifs difficiles. On récupère rapidemment quelques certaines de candidats avec FAISS et un index de recherche approximative
2. Réodonnancemeent : utiliser un modèle séquentiel comme SASRec pour mieux tenir compte de l'historique et de l'ordre des films regardés. Il classe les candidats récupérés à l'étape précédente
3. Filtrage final : retirer les films déjà vus ou indisponibles, puis appliquer les contraines de diversité et de contenu
4. Solution de secours : si l'utilisateur est de nouveau ou n'a pas d'historique, proposer des films populaires ou des recommandations basées sur ses premières préférences
Cette architecture permet de profiter de la rapidité du Two-Tower ppur recher dans un très grand catalogue, puis de la qualité de SASRec pour mieux classer les résultats. Il faut mesurer le temps de chaque étape pou respecter les 50ms. Pou l'évaluation hors ligne, je ferais une coupure temporelle globale, afin de reproduire au mieux les conditions d'un vrai déploiement. Je mesurais les performances sur le catalogue complet et pas seulement avec 100 négatifs échantillonnés. Je garderais aussi une évaluation séparée pour les nouveaux utilisateurs
En plus du Recall et du NDCG, je suivrais:
- La couverture du catalogue et la diversité des recommandations
- La popularité moyenne et les GAP entre les groupe d'utilisateurs
- Le taux de recommandation déjà vues
- Les performance sur les films peu populaires
- La latence moyenne et les temps de réponse élevés
- La qualité selon les profils d'utilisateurs, notamment ceux qui ont peu d'historique

&nbsp;

6.bonus)
La meilleure valeur de régularisation est de λ = 300 avec NDCG@10 validation de 0,0492
Sur le test, EASE obtient : 
- Recall@10 : 0,0972
- NDCG@10 : 0,0476
- Recall@20 : 0,1642
- NDCG@20 : 0,0644
- Coverage : 0,3748
EASE obtient de meilleurs résultats que les variantes Two-Tower, mais reste derrière SASRec en NDCG@10 (0,1884). Il recommande aussi davantage de films différents quele mosèle de popularité (coverage de 0,3748 contre 0,0534)