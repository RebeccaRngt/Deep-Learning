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