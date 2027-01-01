# Reproduire

Où se trouvent le prétraitement, l'entraînement et la génération du CSV, et comment les lancer.

## Où est quoi

| Partie | Fichiers (sous `data_challenge/`) |
|---|---|
| Prétraitement des données | `eda/build_cache.py`, `dc/split.py`, `dc/split_more.py`, `dc/build_inv.py`, `dc/build_meta.py`, `dc/build_scale.py` |
| Entraînement du modèle | `dc/gen_*.py` (candidats), `dc/feats*.py` (signaux), `dc/rerank.py` (LightGBM), `dc/s2_prep.py` et `dc/s2_train.py` (réseaux par liste) ; un script par étape lancée dans `scripts/` |
| Génération du CSV | `dc/make_csv.py`, puis `validate_submission.py` |

## Installation

- Python 3.12 et [uv](https://docs.astral.sh/uv/). Les dépendances sont figées dans `data_challenge/pyproject.toml` et `uv.lock`.
- Les étapes à réseaux de neurones demandent en plus PyTorch et un GPU ; le classeur « titre seul » final utilise `sentence-transformers`.
- Les données Deezer ne sont pas dans ce dépôt (réservées aux participants du hackathon). Placez-les dans un dossier `data/` à la racine :

```
deezcovery/
├── data/
│   ├── playlists/train/*.parquet
│   ├── playlists/test-input/*.parquet
│   └── tracks/*.parquet
└── data_challenge/
```

Tout ce que la chaîne produit s'écrit sous `data/` (ignoré par git).

## Sans les données : la démo

`bash data_challenge/demo.sh` rejoue la chaîne courte en réduit sur des données synthétiques (voir le [README](../README.md#démarrage-rapide)). Son score ne dit rien de la qualité sur de vraies playlists.

## 1. Prétraitement

```bash
# depuis la racine du dépôt
uv run --project data_challenge --with duckdb python data_challenge/eda/build_cache.py   # cache en entiers

cd data_challenge && export PYTHONPATH=$PWD
uv run python -m dc.split                    # jeux de validation figés, bases « val » et « full »
EXTRA=70000 uv run python -m dc.split_more   # jeu d'entraînement des re-rangeurs porté à 100 000 requêtes
uv run python -m dc.build_inv                # index inversé morceau → playlists
uv run python -m dc.build_meta               # artiste, album, popularité, embeddings par morceau
uv run python -m dc.build_scale
```

## 2. Entraînement

### Chaîne courte : candidats, signaux, LightGBM

Elle tourne sur une seule machine sans GPU, avec beaucoup de mémoire vive. Un mélange de ce modèle a obtenu 0,198 au classement public (mesuré pendant le hackathon, non reproductible sans les données).

```bash
# depuis data_challenge/, PYTHONPATH=$PWD
SETS="rr_train dev dev_uniform holdout test"

# candidats
uv run python -m dc.gen_title
uv run python -m dc.gen_knn ref
uv run python -m dc.gen_knn_next
uv run python -m dc.gen_prefix
uv run python -m dc.make_run ref_v0 knn_ref

# signaux (84 colonnes par candidat)
uv run python -m dc.feats  $SETS
uv run python -m dc.feats2 $SETS
SRC=v2 DST=v3 uv run python -m dc.feats3 $SETS
SRC=v3 DST=v4 uv run python -m dc.feats3 $SETS
uv run python -m dc.feats5 $SETS
uv run python -m dc.feats6 $SETS
uv run python -m dc.feats8 $SETS

# re-rangeur
uv run python -m dc.rerank m_lgb_v8 --ver v8 --objective lambdarank --n-train 97000 --n-valid 3000 \
    --lr 0.05 --leaves 255 --min-leaf 100 --trunc 120 --rounds 3000 --predict dev dev_uniform holdout test
uv run python -m dc.compose_run m8 m_lgb_v8 ref_v0 title_only --sets dev dev_uniform holdout test
uv run python -m dc.harness score m8 --vs ref_v0      # score local, par scénario
```

### Chaîne complète : celle du score final

```bash
bash scripts/reproduce_final.sh      # affiche l'ordre des étapes et le script de chacune
```

Elle ajoute à la chaîne courte les scoreurs appris, quatre générations de réseaux par liste et le réentraînement final. Elle a demandé deux machines à 2 GPU et environ 14 heures (en-tête de `scripts/reproduce_final.sh`). Les scripts de `scripts/` sont ceux qui ont réellement tourné : ils supposent les données sous `/data/Deezer_Hack/data` (machines AWS) ou `/vol/data` (Modal), à adapter à votre installation. Les outils de lancement des machines (`tools/`) ne sont pas publiés : chaque étape de `scripts/` se lance à la main ou avec n'importe quel ordonnanceur.

## 3. Génération du CSV de soumission

```bash
# depuis data_challenge/, PYTHONPATH=$PWD ; « m8 » est le run produit par la chaîne courte
mkdir -p submissions
uv run python -m dc.make_csv m8 submissions/ma_soumission.csv
uv run python validate_submission.py submissions/ma_soumission.csv
```

Pour le dépôt final, le run s'appelle `f24Rw` : `mkdir -p submissions && uv run python -m dc.make_csv f24Rw submissions/2026-11-29_f24Rw_refit.csv`.

## À savoir

- Les commandes des parties 1 à 3 sont celles des scripts exécutés pendant le hackathon (`scripts/modal_stage1.sh`, `scripts/modal_stage2.sh`), recopiées pour un lancement local. L'enchaînement complet n'a pas été rejoué depuis ce dépôt.
- Le découpage de validation est tiré au hasard avec une graine fixe (`dc/split.py`).
- `evaluate.py` est le script d'évaluation fourni par les organisateurs.
