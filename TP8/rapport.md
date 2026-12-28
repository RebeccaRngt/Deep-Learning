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