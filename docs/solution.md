# La solution en détail

Wassim Badraoui, équipe Deezcovery, hackathon Deezer × Unaite des 28 et 29 novembre 2026.

**Résultat : 1er du leaderboard public à la clôture (0,213 : NDCG@50 0,259, Recall@50 0,181, devant 0,211 et 0,210), et 2e au classement final** (seul sur la piste Data Challenge, équipe Deezcovery de 3).

Tous les scores de cette page ont été mesurés pendant le hackathon, sur les données Deezer. Ni ces données ni les fichiers de résultats ne sont dans le dépôt : ils ne sont pas reproductibles ici.

## 1. Le problème

On reçoit le début d'une playlist et il faut proposer les 50 morceaux qui manquent, classés. Le test compte 7 000 playlists notées, plus 128 de contrôle à part. Les 7 000 se répartissent en six situations : titre seul, titre + 1 morceau, 5 morceaux sans titre, 10 morceaux sans titre, titre + 10 morceaux, titre + 25 morceaux pris au hasard.

Le score est la moyenne harmonique de deux mesures sur les 50 propositions : Recall@50 (combien de bons morceaux sont retrouvés) et NDCG@50 (sont-ils en haut de la liste). Pour apprendre, on dispose d'environ un million de playlists et de 8,3 millions de morceaux.

![Le problème](img/02-probleme.png)

## 2. La solution en un coup d'œil

La chaîne est un entonnoir : 8,3 millions de morceaux, puis 1 000 candidats par playlist, puis 256 présélectionnés, puis 50 proposés.

| Étage | Ce qu'il fait | Où dans le code |
|---|---|---|
| Candidats | Les playlists qui ressemblent à la requête votent pour leurs morceaux. On garde les 500 meilleurs, puis 1 000 dans une seconde version. Chaque candidat est décrit par 84 signaux. | `dc/gen_knn.py`, `dc/feats*.py` |
| Scoreurs appris | Des modèles entraînés sur la base seule notent chaque candidat : transformer « début → suite », 18 transformers hybrides, EASE, encodeurs de playlists appris par contraste, paires de morceaux et titre. | `dc/nn_prefix.py`, `dc/s1_prefix.py`, `dc/ease.py`, `explore/cknn2.py`, `dc/pairx.py` |
| Premier tri | LightGBM (`lambdarank`) entraîné hors échantillon en 5 plis, puis une seconde lecture avec le contexte de la liste. | `dc/stack_feats.py`, `dc/stack_prf.py` |
| Re-rangeur final | Des réseaux qui lisent d'un coup les 256 meilleurs candidats et les reclassent : 36 réseaux sur les candidats à 500, 18 sur les candidats à 1 000, moyennés par positions de rang. | `dc/s2_train.py`, `dc/s2_map.py`, `dc/s2_mix.py` |
| Titre seul | Un classeur à part (10 % du test) : titre exact, mots du titre, n-grammes, embeddings de phrase. | `dc/s5_title3.py`, `dc/s5_xfeat.py`, `dc/scout_title_emb.py` |

Les chemins sont relatifs à `data_challenge/`.

Deux réglages d'entraînement comptent dans le résultat final :

- **Masquage de candidats** : pendant l'apprentissage, la moitié des candidats de chaque liste est cachée au hasard (`dc/s2_reaug.py`).
- **Réentraînement final** : des réseaux sont réentraînés avec 20 % de playlists étiquetées en plus (`dc/s2_retrain.py`) : 24 pour le run `f24Rx`, puis six de plus pour `f24Rw`, le run déposé (`scripts/reproduce_final.sh`, `scripts/refit_m2e.sh`).

![L'architecture exacte](img/08-architecture.png)

*Sur cette slide, les réseaux réentraînés ne sont pas les 54 : selon les scripts, 24 pour `f24Rx` et 30 pour `f24Rw`.*

## 3. Le constat qui a orienté le travail

Les bons morceaux manqués sont déjà parmi les candidats ; ils sont mal classés. En bas du top 50 (rangs 41 à 50), 11 % des morceaux proposés sont bons. Hors des candidats, moins de 2 % le sont (mesures du hackathon, leur détail n'est pas archivé dans le dépôt). Ajouter de nouvelles sources de candidats ne rapportait donc rien : tout l'effort est allé dans l'ordre.

## 4. Ce qui a fait monter le score

Chaque ligne est un finaliste, avec son score sur notre validation (`dev`), sur le jeu de contrôle gardé fermé (`holdout`) et, quand il a été déposé, au classement public.

| Finaliste | Ce qu'il ajoute | `dev` | `holdout` | Public |
|---|---|---|---|---|
| `f13a` | Chaîne à arbres de décision, paires et titre | 0,1973 | 0,2023 | |
| `f14c` | Seconde lecture avec le contexte de la liste | 0,1984 | 0,2034 | |
| `f15w2` | Premiers réseaux par liste, en mélange | 0,1996 | 0,2052 | |
| `f17w3` | Voisinage de playlists appris par contraste | 0,2010 | 0,2065 | |
| `f19` | Transformers hybrides et réseaux par liste | 0,2044 | 0,2092 | 0,209 |
| `f20` | Réseaux par liste, deuxième génération | 0,2053 | 0,2101 | 0,210 |
| `f21` | Réseaux par liste, troisième génération | 0,2063 | 0,2109 | |
| `f22` | Classeur « titre seul » sur candidats élargis | 0,2067 | 0,2113 | |
| `f23` | Passage de 500 à 1 000 candidats | 0,2077 | 0,2127 | |
| `f24` | Masquage de la moitié des candidats à l'entraînement | 0,2082 | 0,2133 | 0,212 |
| Réentraînement final | 20 % de playlists étiquetées en plus | non mesurable | 0,2139 | **0,213** |

Le réentraînement final n'a pas de score `dev` parce que `dev` a servi à l'entraîner ; `holdout` est resté seul juge.

Le plus gros levier est la famille des réseaux qui lisent toute la liste : +0,0053 sur `dev` entre `f17w3` et `f21`. Le reste est une addition de gains de +0,0004 à +0,0014.

![Ce qui a fait monter le score](img/05-gains.png)

## 5. Ce qui a été mesuré puis écarté

Ces pistes ont été testées avec la même méthode et n'ont rien apporté de significatif :

- l'audio des morceaux ;
- une sonde par modèle de langage ;
- le choix entre les versions d'un même titre ;
- la recherche de copies de playlists ;
- la complétion d'album ou d'artiste ;
- le style et la langue des morceaux ;
- une correction de la diversité d'artistes dans le top 50 ;
- davantage d'encodeurs (le gain sature autour de 8) ;
- d'autres façons de fusionner les rangs.

## 6. Comment les gains ont été validés

- **Découpage** : les playlists d'entraînement sont séparées en une base (865 000), un jeu d'entraînement des re-rangeurs (100 000 requêtes), trois jeux de 10 000 requêtes (`dev`, `dev_uniform`, `holdout`) et un de 5 000 (`lock`), construits comme le test.
- **Comparaison appariée** : chaque idée est comparée à la meilleure chaîne sur les mêmes playlists. Elle est gardée si l'intervalle à 90 % du gain reste au-dessus de zéro (`dc/harness.py`).
- **Jeu de contrôle** : `holdout` n'est ouvert qu'une fois par finaliste. Les variantes du réentraînement final ont été départagées sur `holdout`, faute de `dev` (il servait à l'entraînement) : 0,2139 peut donc être légèrement optimiste. Le score public obtenu, 0,213, reste la mesure indépendante.
- **Vérification a posteriori** : le jeu de contrôle a prédit le score public deux fois de suite (0,2133 estimé -> 0,212 obtenu ; 0,2139 estimé -> 0,213 obtenu).

![La méthode](img/06-methode.png)

*Slide présentée au hackathon. Une exception : les variantes du réentraînement final ont été départagées sur ce jeu.*

## 7. Une fuite trouvée et non utilisée

En explorant les fichiers, j'ai constaté que le fichier de test est trié par nombre d'albums distincts de la playlist complète. Cet ordre révèle une information sur les morceaux à deviner. Je l'ai mesurée (environ +0,003 sur une chaîne simple, un gain net nul au-dessus de la chaîne finale) et j'ai décidé de ne pas l'utiliser. Aucun dépôt ne s'en sert.

## 8. Pipeline de développement et de tests

Pour livrer cette chaîne (~19 000 lignes de Python et 263 scripts) seul sur la piste en 24 heures, j'ai conçu et piloté un pipeline d'agents IA (décisions, validation et arbitrages humains) structuré en chantiers parallèles qui écrivent tous dans un format de fichiers commun, chacun testé avant d'être branché.

- **Chaîne principale** : candidats, features, re-rangeurs, finalistes et dépôts (`dc/`, `scripts/`) ;
- **exploration** : nouveaux leviers, mesures, relectures du chemin qui fabrique le CSV (`explore/`) ;
- **sondes** : pistes éloignées de la chaîne, contre-contrôle des CSV (`scout/`, `dc/scout_*.py`) ;
- **contre-vérification** : méta-modèle résiduel qui remet en cause chaque finaliste (`dc/ant_meta.py`) ;
- **modèles spécialisés** : scoreurs appris (`dc/s1_*.py`), réseaux par liste (`dc/s2_*.py`), cas du titre seul (`dc/s5_*.py`).

Chaque module est d'abord testé sur des données synthétiques au même schéma (`dc/synth.py`), puis audité contre les fuites (`dc/audit.py`) et mesuré par le harnais. Le calcul lourd a tourné sur deux machines AWS à 2 GPU et sur Modal, avec jusqu'à huit entraînements simultanés. Une soumission par heure était autorisée : 21 heures de dépôts, de 0,172 à 0,213.

![Progression](img/07-progression.png)
