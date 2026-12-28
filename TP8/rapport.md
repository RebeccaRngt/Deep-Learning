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