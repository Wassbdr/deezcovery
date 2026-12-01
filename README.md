# Deezcovery : continuation de playlists

![Deviner les 50 morceaux qui manquent : 0,213, 1er du public à la clôture](docs/img/01-titre.png)

**Data Challenge du hackathon Deezer x Unaite (Paris, 28-29 novembre 2026).** On voit le début d'une playlist, il faut deviner les 50 morceaux qui suivent, classés. Seul sur la piste Data Challenge (au sein d'une équipe Deezcovery de 3), je suis passé en 24 heures d'une première soumission à 0,172 à **1er du leaderboard public à la clôture (0,213, devant 0,211 et 0,210), et 2e au classement final**.

| | |
|---|---|
| **Résultat** | **1er du leaderboard public à la clôture (0,213 : NDCG@50 0,259, Recall@50 0,181), 2e au classement final** |
| **Données** | ~1 million de playlists, 8,3 millions de morceaux, 7 128 playlists de test |
| **Chaîne finale** | 8,3 M morceaux -> 1 000 candidats -> 256 présélectionnés -> 50 proposés |
| **Modèles** | voisinage de playlists, EASE, 1 + 18 transformers « début -> suite », 12 encodeurs contrastifs, LightGBM `lambdarank`, 54 réseaux par liste |
| **Validation** | 4 jeux de 10 000 requêtes construits comme le test, bootstrap apparié, contrôle fermé qui a prédit le score public deux fois de suite (0,2133 estimé -> 0,212 obtenu ; 0,2139 estimé -> 0,213 obtenu) |
| **Code** | ~19 000 lignes de Python et 263 scripts produits en 24 h via un pipeline d'agents IA que j'ai conçu et piloté (décisions, validation et arbitrages humains) |

## Le problème

Chaque playlist de test tombe dans l'une de six situations : titre seul, titre + 1 morceau, 5 ou 10 morceaux sans titre, titre + 10 morceaux, titre + 25 morceaux pris au hasard. Il faut rendre 50 morceaux classés, sans répéter ceux qu'on voit. Le score est la moyenne harmonique de Recall@50 (combien de bons morceaux retrouvés) et de NDCG@50 (sont-ils en haut de la liste).

Une seule soumission par heure était autorisée : chaque dépôt devait être mesuré avant d'être envoyé.

## La solution : un entonnoir

![Un entonnoir en trois étages](docs/img/03-entonnoir.png)

| Étage | Ce qu'il fait | Code |
|---|---|---|
| **1. Candidats** | Les playlists qui ressemblent à la requête votent pour leurs morceaux. 500, puis 1 000 candidats par playlist, décrits par 84 signaux. | [`gen_knn.py`](data_challenge/dc/gen_knn.py), [`feats*.py`](data_challenge/dc/) |
| **2. Scoreurs appris** | Transformer causal « début → suite », 18 transformers hybrides, EASE sur 70 000 morceaux, encodeurs de playlists par contraste, paires de morceaux et titre. | [`nn_prefix.py`](data_challenge/dc/nn_prefix.py), [`s1_prefix.py`](data_challenge/dc/s1_prefix.py), [`ease.py`](data_challenge/dc/ease.py), [`cknn2.py`](data_challenge/explore/cknn2.py), [`pairx.py`](data_challenge/dc/pairx.py) |
| **3. Première passe** | LightGBM `lambdarank` hors échantillon en 5 plis, puis relu avec le contexte de la liste. Garde 256 candidats. | [`rerank.py`](data_challenge/dc/rerank.py), [`stack_feats.py`](data_challenge/dc/stack_feats.py), [`stack_prf.py`](data_challenge/dc/stack_prf.py) |
| **4. Réseaux par liste** | Transformer (3 couches, d = 192, 6 têtes) qui lit les 256 candidats d'un coup, avec attention vers les morceaux visibles. La moitié des candidats est cachée à l'entraînement. | [`s2_train.py`](data_challenge/dc/s2_train.py), [`s2_reaug.py`](data_challenge/dc/s2_reaug.py) |
| **5. Mélange** | Moyenne des positions de rang de 54 réseaux et d'un LightGBM, sur les deux arbres de candidats. | [`s2_map.py`](data_challenge/dc/s2_map.py), [`s2_mix.py`](data_challenge/dc/s2_mix.py) |
| **À part : titre seul** | 10 % du test sans aucun morceau : LightGBM dédié sur titre exact, mots, n-grammes, embeddings de phrase. | [`s5_title3.py`](data_challenge/dc/s5_title3.py), [`scout_title_emb.py`](data_challenge/dc/scout_title_emb.py) |

Pour le dernier dépôt, 24 réseaux ont été réentraînés avec 20 % de playlists étiquetées en plus ([`s2_retrain.py`](data_challenge/dc/s2_retrain.py)).

## Le constat qui a tout orienté

![Le bon morceau est déjà dans la liste. Il est mal classé.](docs/img/04-constat.png)

Aux rangs 41 à 50 de notre liste, 11 % des morceaux proposés sont bons ; hors de nos candidats, moins de 2 %. Chercher de nouvelles sources de candidats ne rapportait presque rien : tout l'effort est allé dans le **classement**.

## De 0,172 à 0,213, un dépôt par heure

![De 0,186 à 0,213, marche après marche](docs/img/07-progression.png)

| Finaliste | Ce qu'il ajoute | `dev` | `holdout` | Public |
|---|---|---|---|---|
| `knn_v0` | Voisinage de playlists, réglé par scénario | 0,1678 | | 0,172 |
| `f1` | Premier re-rangeur LightGBM `lambdarank` | 0,1836 | 0,1879 | 0,186 |
| `f13a` | Arbres avec paires de morceaux et titre | 0,1973 | 0,2023 | |
| `f19` | Transformers hybrides et premiers réseaux par liste | 0,2044 | 0,2092 | 0,209 |
| `f20` | Réseaux par liste, deuxième génération | 0,2053 | 0,2101 | 0,210 |
| `f23` | Passage de 500 à 1 000 candidats | 0,2077 | 0,2127 | |
| `f24` | Masquage de la moitié des candidats à l'entraînement | 0,2082 | 0,2133 | 0,212 |
| **`f24Rw`** | **Réentraînement final, 20 % de données en plus** | n/a | **0,2139** | **0,213** |

Le tableau complet des finalistes est dans [`docs/solution.md`](docs/solution.md).

## La méthode : rien n'est déposé sans avoir été mesuré

![Rien n'est déposé sans avoir été mesuré](docs/img/06-methode.png)

- **Validation fidèle au test** : base de 865 000 playlists, 100 000 requêtes pour entraîner les re-rangeurs, et quatre jeux de 10 000 requêtes (`dev`, `dev_uniform`, `holdout`, `lock`) qui reproduisent les six scénarios du test ([`split.py`](data_challenge/dc/split.py)).
- **Comparaison appariée** : chaque idée affronte la meilleure chaîne sur les mêmes playlists ; elle est gardée si l'intervalle à 90 % du bootstrap reste au-dessus de zéro ([`harness.py`](data_challenge/dc/harness.py)).
- **Un contrôle gardé fermé** : `holdout` n'est ouvert qu'une fois par finaliste, jamais pour choisir entre deux idées. Résultat : 0,2133 annoncé pour 0,212 en public, puis 0,2139 pour 0,213.
- **Une fuite trouvée, non utilisée** : le fichier de test est trié par nombre d'albums distincts de la playlist complète, ce qui trahit une partie des réponses. Je l'ai mesurée (+0,003 sur une chaîne simple) puis écartée : aucun dépôt ne s'en sert.

## Ce qui a été mesuré puis écarté

L'audio des morceaux, une sonde par modèle de langage, le choix entre versions d'un même titre, la recherche de copies de playlists, la complétion d'album ou d'artiste, le style et la langue, la diversité d'artistes dans le top 50, davantage d'encodeurs (le gain sature vers 8), d'autres fusions de rangs. Tous testés avec la même méthode, aucun gain significatif.

## Pipeline de développement et de tests

Pour livrer une chaîne de cette taille seul en 24 heures, j'ai monté un pipeline de développement agentique, avec des chantiers parallèles qui écrivent tous dans un format de fichiers commun :

| Chantier | Rôle | Code |
|---|---|---|
| Chaîne principale | Candidats, features, re-rangeurs, finalistes, dépôts horaires | [`dc/`](data_challenge/dc/), [`scripts/`](data_challenge/scripts/) |
| Exploration | Nouveaux leviers, analyses d'erreurs, encodeurs contrastifs | [`explore/`](data_challenge/explore/) |
| Sondes | Pistes éloignées de la chaîne, contre-contrôle des CSV | [`scout/`](data_challenge/scout/), `dc/scout_*.py` |
| Contre-vérification | Méta-modèle résiduel pour remettre en cause les finalistes | [`dc/ant_meta.py`](data_challenge/dc/ant_meta.py) |
| Modèles spécialisés | Scoreurs appris (S1), réseaux par liste (S2), titre seul (S5) | `dc/s1_*`, `dc/s2_*`, `dc/s5_*` |

Chaque module est d'abord testé sur des données synthétiques au même schéma ([`synth.py`](data_challenge/dc/synth.py)), puis audité contre les fuites ([`audit.py`](data_challenge/dc/audit.py)), mesuré par le harnais et revérifié avant d'entrer dans un dépôt.

Le calcul lourd a tourné sur deux machines AWS Spot (2 × 96 Go de VRAM chacune) et sur Modal, avec jusqu'à huit entraînements simultanés ; le portable gardait les données, la validation et les CSV.

## Structure du dépôt

```
deezcovery/
├── README.md                  cette page
├── docs/
│   ├── solution.md            la solution en détail
│   ├── reproduire.md          prétraitement, entraînement, CSV : commandes
│   ├── slides.pdf             les slides de la présentation au jury
│   └── img/                   les slides en images
└── data_challenge/
    ├── dc/                    le cœur de la chaîne (93 modules)
    ├── scripts/               un script par étape réellement lancée (263)
    ├── explore/               analyses et prototypes d'exploration
    ├── scout/                 sondes indépendantes
    ├── eda/                   exploration des données, cache, premières baselines
    ├── evaluate.py            évaluation officielle (fournie par les organisateurs)
    ├── validate_submission.py contrôle de format avant chaque dépôt
    └── pyproject.toml, uv.lock
```

## Démarrage rapide

```bash
cd data_challenge && uv sync && export PYTHONPATH=$PWD
uv run python -m dc.harness score <run> --vs ref_v0          # score local d'un run, par scénario
bash scripts/reproduce_final.sh                              # ordre des étapes de la chaîne finale
```

Le détail, de la donnée brute au CSV validé, est dans [`docs/reproduire.md`](docs/reproduire.md).

## Données

Le jeu de données Deezer était réservé aux participants du hackathon : **aucune donnée, aucun CSV de soumission et aucun secret ne figure dans ce dépôt**. Pour relancer la chaîne, placez les fichiers dans `data/` à la racine (voir [`docs/reproduire.md`](docs/reproduire.md)).
