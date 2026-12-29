# Architecture du code et explications détaillées

Ce document explique comment le code est organisé, comment les données le
traversent, et détaille les parties les plus délicates : construction des variables
sans fuite d'information, réglage des modèles, métriques distribuées. Il se lit
avec le code ouvert à côté : chaque section renvoie aux fonctions concernées.

Le *pourquoi* des choix (résultats, discussion, limites) est dans le rapport
([`reports/rapport.pdf`](../reports/rapport.pdf)). Ce document traite du *comment*.

---

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Organisation des fichiers](#2-organisation-des-fichiers)
3. [Lancer le pipeline](#3-lancer-le-pipeline)
4. [Socle commun : `config.py`, `spark.py`, `utils.py`, `plots.py`](#4-socle-commun)
5. [Étape 1 — Nettoyage : `dataset.py`](#5-étape-1--nettoyage--datasetpy)
6. [Étape 2 — Variables et cible : `features.py`](#6-étape-2--variables-et-cible--featurespy) ← partie centrale
7. [Étape 3 — Analyse exploratoire : `eda.py`](#7-étape-3--analyse-exploratoire--edapy)
8. [Étape 4 — Pipelines et entraînement : `pipelines.py`, `train.py`](#8-étape-4--pipelines-et-entraînement)
9. [Étape 5 — Métriques et évaluation : `metrics.py`, `evaluate.py`](#9-étape-5--métriques-et-évaluation)
10. [Le problème du disque plein pendant le réglage du GBT](#10-le-problème-du-disque-plein-pendant-le-réglage-du-gbt)
11. [Tests](#11-tests)
12. [Recettes : modifier le projet](#12-recettes--modifier-le-projet)
13. [Petit glossaire Spark](#13-petit-glossaire-spark)

---

## 1. Vue d'ensemble

Le projet est un **pipeline en cinq étapes**. Chaque étape est un module Python
exposé comme une commande (`rr-…`). Elle lit les sorties de l'étape précédente
sur disque (Parquet ou JSON) et écrit les siennes. Les étapes ne partagent donc
rien en mémoire : chacune peut être relancée seule.

```
                 Kaggle (archive zip)
                        │  rr-download
                        ▼
  data/raw/  events.csv, item_properties_part{1,2}.csv, category_tree.csv   (~1 Go)
                        │  rr-dataset      (dataset.py)
                        │  schémas explicites, contrôle qualité, nettoyage
                        ▼
  data/interim/  events.parquet (partitionné par mois)
                 item_properties.parquet, category_tree.parquet
                 + reports/metrics/data_quality.json
                        │  rr-features     (features.py)
                        │  variables point-in-time, cible à 7 jours, découpage temporel
                        ▼
  data/processed/  item_features.parquet
                   pairs.parquet (partitionné par split = train | test | excluded)
                   + reports/metrics/features_stats.json
                        │
          ┌─────────────┼──────────────────────────┐
          │ rr-eda      │ rr-train                 │
          │ (eda.py)    │ (modeling/train.py)      │
          ▼             ▼                          │
  reports/figures/  models/{logreg,rf,gbt}/        │
  eda_*.png         (PipelineModel Spark)          │
  eda_stats.json    + reports/metrics/train_*.json │
                        │  rr-evaluate  (modeling/evaluate.py)
                        ▼
  reports/metrics/test_metrics.json, results.md
  reports/figures/eval_*.png
                        │  make report  (reports/build_report.py)
                        ▼
  reports/rapport.pdf   (Typst ; lit les JSON et les figures)
```

**Principe directeur : tout le calcul lourd est fait par Spark.** pandas n'est pas
utilisé. Le driver Python ne rapatrie (`collect()`) que des agrégats de petite taille :
un histogramme de scores, des comptes par heure, des quantiles. Il les utilise pour
tracer les figures ou écrire les JSON.

**Ordres de grandeur :**

| Objet | Taille |
|---|---|
| Événements bruts | 2 756 101 lignes |
| Événements nettoyés | 2 694 458 lignes |
| Propriétés produit | 20 275 902 lignes |
| Couples (visiteur, produit) | 2 109 252 |
| dont train | 1 643 841 |
| dont test | 279 191 |
| dont exclus (zone tampon et fin de période) | 186 220 |
| Taux de positifs | ≈ 0,8 % |

---

## 2. Organisation des fichiers

```
src/retailrocket/
├── config.py          chemins + paramètres de la tâche (horizon, dates, lissage…)
├── spark.py           création de la SparkSession (Java, mémoire, nettoyage des shuffles)
├── utils.py           logger, chronomètre Timer, save_json / load_json
├── plots.py           style matplotlib commun, couleurs par méthode
├── dataset.py         étape 1 : téléchargement, contrôle qualité, nettoyage -> Parquet
├── features.py        étape 2 : table d'apprentissage (variables + cible + split)
├── eda.py             étape 3 : statistiques et figures exploratoires
└── modeling/
    ├── pipelines.py   Pipelines MLlib, grilles d'hyperparamètres, poids de classes
    ├── train.py       étape 4 : réglage (CV / TVS), ré-entraînement, choix du seuil
    ├── metrics.py     métriques distribuées (histogramme de scores -> PR, ROC, AP, F1)
    └── evaluate.py    étape 5 : test, baselines, importances, analyse d'erreurs
tests/
├── conftest.py        SparkSession de test (local[2], 1 Go)
├── test_features.py   garanties anti-fuite des variables
└── test_metrics.py    exactitude des courbes et des métriques au seuil
reports/build_report.py  compile rapport.typ -> rapport.pdf
```

**Dépendances entre modules.** Elles vont toujours dans le même sens, sans cycle :

```
config ◄── spark ◄── dataset, features, eda, train, evaluate
config ◄── plots ◄── eda, evaluate
features (listes de variables, LABEL) ◄── pipelines ◄── train
features (LABEL) ◄── metrics ◄── train, evaluate
```

`features.py` est la **source unique de vérité** des noms de variables
(`COUNT_FEATURES`, `OTHER_NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `LABEL`).
Les Pipelines de `pipelines.py` sont construits à partir de ces listes. Ajouter
une variable à la liste suffit donc à l'injecter dans les trois modèles.

---

## 3. Lancer le pipeline

Les commandes sont déclarées dans `pyproject.toml` (`[project.scripts]`) et
regroupées dans le `Makefile` :

| Commande | Fonction appelée | Durée indicative* |
|---|---|---|
| `make data` → `uv run rr-download` | `dataset.download_main` | selon le réseau |
| `make dataset` → `uv run rr-dataset` | `dataset.main` | < 1 min |
| `make features` → `uv run rr-features` | `features.main` | quelques minutes |
| `make eda` → `uv run rr-eda` | `eda.main` | < 1 min |
| `make train` → `uv run rr-train` | `modeling.train.main` | ≈ 19 min (dont 10 min pour le GBT) |
| `make evaluate` → `uv run rr-evaluate` | `modeling.evaluate.main` | < 1 min |
| `make all` | tout, dans l'ordre | ≈ 30 min |

\* Machine de développement : 14 cœurs, `local[*]`, 8 Go pour le driver.

Chaque `main()` suit le même schéma : analyser les arguments, créer la session
avec `get_spark(...)`, appeler `run(spark)`, puis arrêter Spark dans un `finally`.
Toute la logique est dans `run()` et dans les fonctions qu'elle appelle. Celles-ci
prennent des DataFrames en entrée et en renvoient, ce qui les rend testables
(voir §11).

Options utiles de `rr-train` :

```bash
uv run rr-train --models gbt          # un seul modèle
uv run rr-train --sample 0.1          # 10 % du train : essai rapide
uv run rr-train --parallelism 2       # moins de combinaisons de grille en parallèle
```

---

## 4. Socle commun

### `config.py`

Le fichier regroupe tous les chemins (`data/raw`, `data/interim`…) et tous les
paramètres de la tâche :

| Constante | Valeur | Rôle |
|---|---|---|
| `LABEL_HORIZON_DAYS` | 7 | un couple est positif s'il y a achat ≤ 7 j après t0 |
| `TRAIN_END_DATE` | 2015-08-15 | t0 < cette date → train |
| `TEST_START_DATE` | 2015-08-22 | t0 ≥ cette date → test (jusqu'à fin − 7 j) |
| `SESSION_GAP_MINUTES` | 30 | inactivité qui sépare deux sessions |
| `RATE_SMOOTHING` | 20 | force du lissage bayésien des taux produit |
| `SEED` | 42 | graine de tous les tirages aléatoires |

`PROJ_ROOT` peut être forcé par la variable d'environnement `RR_PROJ_ROOT`.

### `spark.py` — `get_spark()`

La fonction crée une session **locale** et la configure ainsi :

- **`_ensure_java_home()`** : PySpark 4 exige Java 17 ou plus récent. Si
  `JAVA_HOME` est vide, la fonction cherche un JDK Homebrew ou Linux, puis
  interroge `/usr/libexec/java_home`.
- **Fuseau UTC** (`spark.sql.session.timeZone`) : `hour()`, `dayofweek()` et les
  dates de découpage donnent le même résultat sur toutes les machines.
- **64 partitions de shuffle** au lieu de 200 : la valeur par défaut est trop
  fine pour 2,7 M de lignes en local.
- **AQE** (Adaptive Query Execution) : Spark ajuste le plan à l'exécution. Il
  fusionne les partitions trop petites et passe en broadcast les jointures dont
  un côté s'avère petit.
- **Nettoyage des shuffles** (`spark.cleaner.periodicGC.interval=1min`) et
  **répertoire de checkpoint**. Ces deux réglages servent au GBT (voir §10).

Variables d'environnement reconnues :

| Variable | Défaut |
|---|---|
| `SPARK_MASTER` | `local[*]` |
| `SPARK_DRIVER_MEMORY` | `8g` |
| `SPARK_SHUFFLE_PARTITIONS` | `64` |
| `SPARK_CHECKPOINT_DIR` | dossier temporaire |

Les tests s'en servent pour tourner sur `local[2]` avec 1 Go.

### `utils.py` et `plots.py`

- **`Timer`** est un gestionnaire de contexte (`with Timer("x") as t:`). Il
  journalise la durée et la garde dans `t.elapsed`. C'est ainsi que sont mesurés
  les temps de réglage, d'entraînement et d'inférence du rapport.
- **`save_json(..., default=str)`** convertit en texte tout ce que JSON ne sait
  pas représenter (dates, chemins).
- **`plots.py`** fixe un style unique et une couleur par méthode
  (`METHOD_COLORS`). Le GBT a donc la même couleur sur toutes les figures.
  `matplotlib.use("Agg")` permet de tracer sans écran.

---

## 5. Étape 1 — Nettoyage : `dataset.py`

`run()` enchaîne `download()` → `read_raw()` → `clean_events()` →
`clean_item_properties()` → `clean_category_tree()` → écriture Parquet.

**Lecture avec schémas explicites** (`EVENTS_SCHEMA`, etc.). Sans schéma, Spark
lirait tout le fichier une fois de plus pour deviner les types. Le schéma garantit
aussi le typage : un champ mal formé devient `NULL` au lieu de faire basculer toute
la colonne en texte.

**`clean_events()`** fait quatre contrôles. Chacun compte ce qu'il retire, dans le
dictionnaire `quality`, qui devient `data_quality.json` :

1. Lignes invalides : clé manquante ou type d'événement inconnu. 0 ligne trouvée.
2. Doublons exacts (`dropDuplicates`) : 460 lignes.
3. Cohérence `transactionid` ↔ `event` : un achat sans identifiant, ou une vue
   avec identifiant. Ces cas sont comptés, pas corrigés.
4. Visiteurs aberrants : plus de 1 000 événements (`MAX_EVENTS_PER_VISITOR`), ce
   qui signale des robots ou des revendeurs. 30 visiteurs, 61 183 événements.

Le retrait des aberrants utilise une **anti-jointure diffusée** :

```python
dedup.join(F.broadcast(outliers.select("visitorid")), "visitorid", "left_anti")
```

- `left_anti` garde les lignes de gauche **sans** correspondance à droite, ici
  les événements des visiteurs qui ne sont pas dans la liste.
- `broadcast` copie la petite liste (30 identifiants) sur chaque exécuteur. La
  grande table n'a ainsi pas besoin d'être redistribuée (shuffle) sur le réseau.

**Format de sortie.** `events.parquet` est **partitionné par mois** : une lecture
filtrée sur une période ne lit que les dossiers concernés. Les colonnes `ts`
(horodatage) et `event_date` sont ajoutées une fois pour toutes.

---

## 6. Étape 2 — Variables et cible : `features.py`

C'est la partie la plus importante du projet. Une erreur ici crée une **fuite
d'information** : le modèle verrait pendant l'apprentissage des informations
qu'il n'aurait pas en production. Ses scores seraient alors trop beaux pour être vrais.

### 6.1 Unité statistique et cible

Une ligne de la table `pairs` correspond à **un couple (visiteur, produit)**.

- **t0** est la date de la première interaction du visiteur avec le produit.
- **t_buy** est la date du premier achat du produit par ce visiteur, ou `NULL`.
- **label = 1** si `t_buy` existe et `t_buy ≤ t0 + 7 jours`.

La question posée au modèle est : *au vu de ce que l'on sait du couple,
achètera-t-il dans les 7 jours ?*

```
  t0 (1re interaction)                         t0 + 7 j
   │                                              │
   ▼                                              ▼
───●─────●──────●───────────■─────────────────────┼──────────►  temps
  vue   vue   panier      achat (t_buy)           │
   ◄────── fenêtre observée ───────►│             │
                            coupure = min(t_buy, t0 + 7 j)
```

### 6.2 Trois familles de variables, trois garanties

| Famille | Préfixe | Ce qu'elle décrit | Garantie anti-fuite |
|---|---|---|---|
| Couple | `p_` | comportement du visiteur sur ce produit | seulement les vues et paniers dans `[t0, coupure)` |
| Visiteur | `v_` | historique du visiteur, tous produits | cumul **strictement avant t0** |
| Produit | `i_`, `item_` | popularité et propriétés du produit | cumul strictement avant t0 ; propriétés = 1re valeur connue |
| Contexte | `t0_` | heure, jour de la semaine, week-end de t0 | connu à t0 |

### 6.3 Variables point-in-time : `add_point_in_time_stats()`

Il faut calculer, pour chaque événement, ce que le visiteur avait fait
**avant** lui, et ce qui était arrivé au produit **avant** lui. Un simple
`groupBy("visitorid")` donnerait le total sur toute la période, futur compris :
c'est précisément la fuite à éviter.

La solution est une **fonction de fenêtre à cadre glissant** :

```python
before = (Window.unboundedPreceding, -1)
w_v = Window.partitionBy("visitorid").orderBy("timestamp", "ev_order").rowsBetween(*before)
ev.withColumn("v_prev_views", F.coalesce(F.sum("is_view").over(w_v), F.lit(0)))
```

- `partitionBy("visitorid")` : les événements de chaque visiteur forment un
  groupe, traité séparément.
- `orderBy("timestamp", "ev_order")` : dans chaque groupe, les événements sont
  triés dans le temps. `ev_order` (vue < panier < achat) départage deux
  événements simultanés de façon déterministe.
- `rowsBetween(unboundedPreceding, -1)` : pour chaque ligne, le calcul porte sur
  toutes les lignes **depuis le début du groupe jusqu'à la ligne précédente**.
  Le `-1` exclut la ligne courante. C'est ce qui garantit le « strictement avant ».
- Sur la première ligne d'un groupe, le cadre est vide et `sum()` renvoie `NULL`.
  `coalesce(…, 0)` le remplace par 0.

Les mêmes cumuls sont calculés côté produit, avec `partitionBy("itemid")`.

**Exemple** (repris de `tests/test_features.py`) :

| t | visiteur | produit | événement | v_prev_events | v_prev_purchases | v_prev_items | i_prev_views | i_prev_visitors |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 10 | view | 0 | 0 | 0 | 0 | 0 |
| 2 | 1 | 10 | addtocart | 1 | 0 | 1 | 1 | 1 |
| 3 | 1 | 10 | transaction | 2 | 0 | 1 | 1 | 1 |
| 4 | 1 | 20 | view | 3 | 1 | 1 | 0 | 0 |
| 5 | 2 | 20 | view | 0 | 0 | 0 | 1 | 1 |

À t = 4, le visiteur 1 découvre le produit 20. Le modèle sait qu'il a déjà fait
3 événements, acheté une fois et touché un autre produit. Il ne sait rien de ce
qui suit.

**Compter des éléments distincts en fenêtre glissante.** `countDistinct` n'est
pas utilisable sur un cadre glissant. On s'en sort avec une astuce :

- `pair_rank` numérote les événements de chaque couple.
- `first_touch = (pair_rank == 1)` vaut 1 uniquement sur le tout premier contact
  d'un couple.
- Sommer `first_touch` dans la fenêtre du visiteur compte donc les **produits
  distincts** déjà touchés (`v_prev_items`).
- Dans la fenêtre du produit, la même somme compte les **visiteurs distincts**
  (`i_prev_visitors`).

**Lier ces cumuls au couple.** `build_pairs()` garde seulement la ligne
`pair_rank == 1` de chaque couple, c'est-à-dire l'événement à t0. Les cumuls de
cette ligne sont exactement « ce qui était connu à t0 ».

**Coût.** Chaque fenêtre avec un `partitionBy` différent impose un shuffle et un
tri : un pour les couples, un pour les visiteurs, un pour les produits. Le
DataFrame enrichi est donc mis en `persist()`, car `build_pairs()` le relit trois fois.

### 6.4 Fenêtre du couple et cible : `pair_window_features()`

1. Un `groupBy(visitorid, itemid)` donne `t0 = min(timestamp)` et
   `t_buy = min(timestamp des achats)`. L'expression
   `F.when(is_tx == 1, timestamp)` vaut `NULL` hors achats, et `min` ignore les `NULL`.
2. Le label et la **coupure** sont calculés :
   ```python
   cutoff = least(coalesce(t_buy, 2**62), t0 + horizon)
   ```
   `2**62` joue le rôle de « +∞ » quand il n'y a pas d'achat : `least` retient
   alors `t0 + horizon`.
3. On garde les vues et paniers (`is_tx == 0`) **strictement avant la coupure**,
   puis on agrège : nombre de vues, de paniers, d'événements, de sessions, durée,
   date du premier panier.

Pourquoi couper **avant l'achat** ? Sans cela, un positif aurait par construction
plus d'événements qu'un négatif : vues de confirmation, retours sur la page après
l'achat. Le modèle apprendrait à reconnaître l'achat déjà fait.

Pourquoi couper **à l'horizon** ? Positifs et négatifs disposent ainsi de la même
fenêtre d'observation maximale. Le test le vérifie : une vue au jour 8 n'est pas comptée.

**Sessions.** Un événement ouvre une session s'il survient plus de 30 min après
le précédent du même couple. `F.lag("timestamp")` sur la fenêtre du couple donne
l'événement précédent. Le premier événement n'a pas de précédent : `lag` vaut
`NULL`, que `coalesce(…, 1)` remplace par 1, et il ouvre la session n° 1.
`p_n_sessions` est la somme de ces débuts de session.

**Cas particulier.** 558 couples ont un achat comme tout premier événement : c'est
une anomalie de suivi. Ils n'ont aucun signal préalable et `build_pairs()` les exclut.

### 6.5 Taux produit lissés (lissage bayésien)

`i_buy_rate` répond à la question « ce produit se vend-il bien ? ». Le taux brut
`achats / vues` est très bruité pour un produit peu vu : vu une fois et acheté
une fois, il afficherait 100 %. On le **tire vers la moyenne globale** :

```
                 achats_antérieurs + a · prior
i_buy_rate  =  ─────────────────────────────────      a = RATE_SMOOTHING = 20
                   vues_antérieures + a
```

- `prior` est le taux global (achats / vues ≈ 0,73 %). Il est calculé **sur la
  seule période d'entraînement**, pour ne rien emprunter au test.
- Un produit jamais vu reçoit exactement `prior`.
- Le produit vu une fois et acheté une fois reçoit (1 + 20 × 0,0073) / (1 + 20)
  ≈ 5,5 % au lieu de 100 %.
- Avec des milliers de vues, le taux propre du produit domine.

`i_cart_rate` est calculé de la même façon. `a` s'interprète comme un nombre de
« vues fictives » au taux moyen ajoutées à chaque produit.

### 6.6 Propriétés produit : `build_item_features()` et `category_roots()`

Les propriétés sont des **instantanés horodatés**, et un prix peut changer. On
garde la **première valeur connue** de chaque (produit, propriété) : prendre la
dernière risquerait d'utiliser une valeur observée après t0.

- `row_number()` sur `Window.partitionBy("itemid", "property").orderBy("timestamp")`
  numérote les instantanés ; on garde le n° 1.
- `pivot` crée une colonne par propriété et une ligne par produit.
- Le prix (propriété `790`) est stocké sous la forme `n15360.000`. L'expression
  régulière `^n([0-9.]+)` en extrait le nombre.

**`category_roots()`** remonte l'arbre des catégories pour trouver la catégorie
racine et la profondeur de chacune. Spark n'a pas de requête récursive : on
remonte **un niveau par itération**.

```
état initial :  categoryid=3  root=3  cur=2 (parent)  depth=0
itération 1 :   jointure cur=2 -> parent de 2 = 1   =>  root=2  cur=1  depth=1
itération 2 :   jointure cur=1 -> parent de 1 = NULL =>  root=1  cur=NULL depth=2
fin : plus aucune ligne avec cur non nul
```

- La table des parents (environ 1 700 lignes) est diffusée (`broadcast`).
- `localCheckpoint()` **matérialise** le résultat à chaque tour et coupe le
  lignage. Sans lui, le plan de la 12e itération contiendrait 12 jointures
  imbriquées et deviendrait très lent à optimiser.
- La boucle s'arrête dès que toutes les lignes ont atteint leur racine.

Les produits sans propriétés reçoivent des valeurs sentinelles
(`item_root_cat = "unknown"`, profondeur −1) et l'indicateur `item_has_props = 0`.
Le modèle peut ainsi distinguer « inconnu » de « zéro ».

### 6.7 Découpage temporel

```
 mai 2015                        15/08    22/08                  11/09   18/09
   ├──────────── train ────────────┤ tampon ├──────── test ─────────┤ exclu ┤
                                     (7 j)                           (7 j)
```

- **Train** : t0 < 15/08. Un couple démarré le 14/08 au soir peut être acheté
  jusqu'au 21/08, et ses variables ne voient rien au-delà.
- **Tampon** : 7 jours, égal à l'horizon. Les cibles du train sont donc
  entièrement déterminées **avant** le début du test : aucune information du test
  ne fuit vers l'apprentissage.
- **Test** : du 22/08 à `max_ts − 7 j`. Chaque couple du test dispose de 7 jours
  complets pour être observé. Un couple démarré la veille de la fin des données
  serait étiqueté négatif à tort.

La table est écrite **partitionnée par `split`**. `filter("split = 'train'")` ne
lit alors que le dossier `split=train/` : Spark appelle cela le *partition pruning*.

---

## 7. Étape 3 — Analyse exploratoire : `eda.py`

`run()` applique une suite de fonctions `étape(ev, stats)` aux événements mis en
cache. Chaque fonction calcule un agrégat avec Spark, ajoute ses chiffres au
dictionnaire `stats` et trace une figure.

| Fonction | Contenu | Figure |
|---|---|---|
| `events_overview` | volumes par type, entonnoir visiteur | `eda_events_by_type` |
| `daily_activity` | séries quotidiennes, zone tampon en gris | `eda_daily_activity` |
| `hourly_patterns` | vues et taux d'achat par heure | `eda_hourly` |
| `visitor_item_distributions` | loi de puissance, longue traîne | `eda_long_tail` |
| `time_to_purchase` | délai t0 → achat (justifie 7 j) | `eda_time_to_purchase` |
| `pairs_analysis` | taux d'achat selon vues, panier, historique (**train seul**) | `eda_conversion_drivers`, `eda_class_imbalance` |

Les quantiles utilisent `percentile_approx` : un algorithme distribué approché,
avec une précision réglable (`100000`), qui évite un tri global.

---

## 8. Étape 4 — Pipelines et entraînement

### 8.1 Le Pipeline MLlib : `pipelines.py`

Chaque modèle est un `Pipeline` : une suite d'étapes apprises ensemble sur le
train, puis rejouées à l'identique sur le test.

```
pairs (colonnes)
  │ SQLTransformer      log_x = log1p(GREATEST(x, 0))   pour les 15 comptages
  │ StringIndexer       item_root_cat -> indice          (handleInvalid="keep")
  │ OneHotEncoder       indice -> vecteur creux 0/1
  │ VectorAssembler     -> raw_features (54 composantes)
  │ [StandardScaler]    -> features (moyenne 0, écart-type 1)   régression logistique seulement
  ▼ Classifieur         LogisticRegression | RandomForestClassifier | GBTClassifier
```

- **log1p** : les comptages ont une distribution à longue traîne, avec quelques
  visiteurs à plusieurs centaines d'événements. Le logarithme rend leur échelle
  exploitable par un modèle linéaire. Les arbres y sont insensibles, mais le
  prétraitement commun simplifie le code.
- **`handleInvalid="keep"`** : une catégorie absente du train mais présente au
  test reçoit un indice réservé au lieu de provoquer une erreur.
- **Prétraitement dans le Pipeline** : le vocabulaire du `StringIndexer` et les
  moyennes du `StandardScaler` sont appris sur le train seulement. Le modèle
  sauvegardé (`PipelineModel`) contient tout, et l'évaluation n'a qu'à appeler
  `model.transform(test)`.

**Poids de classes : `add_class_weights()`.** Avec 0,8 % de positifs, un modèle
qui prédit toujours « pas d'achat » atteint 99,2 % d'accuracy. On donne à chaque
ligne un poids `w_c = N / (2 · N_c)` :

- w_pos ≈ 61,6 et w_neg ≈ 0,5 ;
- les deux classes pèsent ainsi autant dans la fonction de perte ;
- aucune ligne n'est dupliquée ni supprimée, contrairement au
  sur- ou sous-échantillonnage.

Les trois classifieurs lisent la colonne `class_weight` via `weightCol`.

*Conséquence :* les probabilités sortantes sont celles d'un monde où les classes
seraient équilibrées. Elles sont donc gonflées, et le seuil optimal est proche
de 0,97 au lieu de 0,5 (voir §8.3).

**`ModelSpec`** regroupe pour chaque modèle :

- son nom ;
- son Pipeline ;
- sa grille d'hyperparamètres (`ParamGridBuilder`) ;
- son régleur : `"cv"` pour la régression logistique, `"tvs"` pour les arbres ;
- un plafond de parallélisme, fixé à 1 pour le GBT (voir §10).

### 8.2 Réglage des hyperparamètres : `train.py`

```
train temporel (1,64 M couples)
  │ randomSplit 85 / 15  (graine 42)
  ├── fit (1,40 M) ──► réglage sur la grille ──► meilleure combinaison
  │                    ré-entraînement sur tout fit (chronométré) ──► models/<nom>/
  └── val (0,25 M) ──► choix du seuil de décision (max F1)
```

**CrossValidator** (régression logistique, 10 combinaisons × 3 plis) :

- pour chaque combinaison, Spark entraîne 3 modèles, chacun sur 2/3 de `fit`, et
  évalue chacun sur le tiers restant ;
- le score retenu est la moyenne des trois, lue dans `avgMetrics` ;
- au total, 30 entraînements, un coût acceptable pour un modèle linéaire rapide.

**TrainValidationSplit** (forêt et GBT, 6 et 9 combinaisons) :

- un seul découpage 80/20 de `fit` ;
- le score est lu dans `validationMetrics` ;
- l'estimation est moins stable, mais le coût est 3 fois moindre, ce qui compte
  pour les arbres.

Le critère est l'**AUC-PR** (`BinaryClassificationEvaluator`, `areaUnderPR`),
calculée sur la probabilité de la classe 1. `parallelism` est le nombre de
combinaisons entraînées en même temps, sur des threads côté driver.

**Pourquoi ré-entraîner le meilleur modèle ?** Pendant le réglage, plusieurs
entraînements tournent en parallèle et se partagent les cœurs : leur durée
individuelle ne veut rien dire. Le ré-entraînement seul donne un temps
d'entraînement comparable entre modèles, celui que rapporte le tableau des temps.

`train_<nom>.json` conserve pour chaque modèle :

- la grille complète avec le score de chaque combinaison ;
- les meilleurs paramètres et les paramètres fixés ;
- les temps de réglage et d'entraînement ;
- le seuil retenu et les métriques de validation.

Le rapport lit ces fichiers.

### 8.3 Choix du seuil de décision

Un classifieur renvoie une probabilité, et il faut un seuil pour décider
« achat / pas achat ». `best_f1_threshold()` calcule la courbe F1 sur la
validation et prend le seuil qui la maximise. Il vaut 0,96 à 0,97 selon le modèle.

- Le seuil est choisi sur `val`, que le réglage n'a jamais vu, et **jamais sur
  le test**.
- Un seuil si élevé s'explique par la pondération des classes (§8.1). Le
  classement des couples, et donc l'AUC-PR, ne dépend pas de ce choix. Seules
  les métriques au seuil en dépendent : précision, rappel, F1, matrice de confusion.

---

## 9. Étape 5 — Métriques et évaluation

### 9.1 Métriques distribuées : `metrics.py`

Le test compte 279 191 couples. Pour tracer une courbe PR, il faudrait trier
tous les scores. On évite de les rapatrier :

**`score_histogram()`** arrondit chaque score à 4 décimales puis fait un
`groupBy`. Les valeurs ci-dessous sont illustratives :

```
score arrondi │ positifs │ négatifs
       0.9999 │      312 │       41
       0.9998 │      118 │       37
          …   │      …   │      …
       0.0000 │        3 │   182 004
```

- Le résultat a **au plus 10 001 lignes**, quelle que soit la taille du jeu.
- C'est la seule chose rapatriée sur le driver.
- L'arrondi est la seule approximation : il fixe un pas de 10⁻⁴ entre seuils.

**`curves()`** balaie cet histogramme du score le plus haut au plus bas.

- Abaisser le seuil jusqu'à la case *s* revient à prédire « achat » pour tout
  score ≥ *s*.
- On cumule les positifs dans `tp` et les négatifs dans `fp`.
- Chaque case donne un point : précision = tp/(tp+fp), rappel = tp/P,
  taux de faux positifs = fp/N, et le F1.

**`average_precision()`** calcule l'AP = Σ (Rₖ − Rₖ₋₁) · Pₖ. C'est l'aire sous
la courbe PR « en escalier », sans interpolation.

- Elle diffère légèrement de l'`areaUnderPR` de MLlib, qui interpole
  linéairement entre les points.
- Les deux sont rapportées dans `results.md`.
- Pour le GBT, elles valent 0,4213 et 0,4211.

**`metrics_at_threshold()`** obtient la matrice de confusion en **une seule
agrégation**. Avec `pred` et `label` valant 0 ou 1 :

- `sum(pred·label)` = TP ;
- `sum(pred·(1−label))` = FP ;
- et ainsi de suite pour TN et FN.

**`precision_at_k()`** : `orderBy(desc(score)).limit(k)` est optimisé par Spark
en un *top-k*. Chaque partition ne garde que ses k meilleurs avant fusion, sans
tri global. La P@1000 répond à une question métier : si l'on relance les 1 000
couples les plus probables, combien achètent ?

### 9.2 Évaluation : `evaluate.py`

`run()` :

1. Charge le test et le met en cache.
2. Évalue les **baselines, exprimées comme des scores**. Elles passent ainsi par
   exactement le même code que les modèles :
   - `majority` : score 0 partout, aucun achat prédit ;
   - `cart_rule` : score = `p_has_cart`, soit 1 si le produit a été mis au panier.
3. Pour chaque modèle :
   - recharge le `PipelineModel` et chronomètre `transform` puis `count()` (temps
     d'inférence) ;
   - ne met en cache que les colonnes `keep` : score, label et variables utiles à
     l'analyse d'erreurs, sans les vecteurs ;
   - évalue au **seuil appris pendant l'entraînement**.
4. Extrait les **importances** :
   - coefficients pour la régression logistique, comparables entre eux car les
     variables sont standardisées ;
   - `featureImportances` pour les arbres : réduction d'impureté normalisée.

   Les noms des 54 composantes viennent de `feature_names()`. Elle lit les
   métadonnées `ml_attr` que le `VectorAssembler` écrit dans le schéma : nom et
   position de chaque composante, one-hot compris.
5. Désigne comme **modèle retenu** celui qui a la meilleure AUC-PR, et lance
   l'**analyse d'erreurs** (`error_analysis()`) sur ses prédictions :
   - rappel et précision **par segment** : avec ou sans panier, visiteur connu ou
     nouveau, nombre de vues, déjà acheteur, propriétés connues ;
   - **profil moyen** de chaque case TP, FP, FN, TN, pour décrire un faux positif
     ou un faux négatif typique.
6. Trace les figures `eval_*.png` et écrit `test_metrics.json` et `results.md`.

---

## 10. Le problème du disque plein pendant le réglage du GBT

C'est un comportement de Spark non évident, rencontré pendant le projet. Il
explique deux choix du code.

**Symptôme.** Le réglage du GBT, avec 4 combinaisons en parallèle, a échoué avec
`No space left on device`. Les fichiers temporaires de Spark (`blockmgr-*`)
avaient rempli tout l'espace libre, soit plus de 10 Go.

**Mécanisme.**

- Le GBT est itératif : chaque niveau de chaque arbre déclenche un *shuffle*.
  Pour 200 arbres de profondeur 8, cela fait de l'ordre de 1 600 shuffles par modèle.
- Spark écrit les fichiers de chaque shuffle sur disque. Ils ne sont supprimés
  que lorsque le `ContextCleaner` constate que plus rien ne les référence, à
  l'occasion d'un ramasse-miettes (GC) de la JVM.
- Quand `TrainValidationSplit` entraîne plusieurs combinaisons dans des
  **threads Python** parallèles, des références restent vivantes côté driver.
  Le nettoyeur ne supprime alors plus rien. Un essai réduit l'a montré : 1 689
  shuffles conservés en parallèle, même après un GC forcé, contre un nettoyage
  normal en séquentiel.

**Correctifs :**

1. **`max_parallelism=1` pour le GBT** (`pipelines.py`, appliqué dans
   `train_one`). Les combinaisons sont évaluées l'une après l'autre. Le temps
   perdu est faible, car chaque entraînement de GBT occupe déjà tous les cœurs.
2. **`spark.cleaner.periodicGC.interval=1min`** (`spark.py`) : un GC périodique
   plus fréquent, pour que les shuffles orphelins soient détectés au fil de l'eau.
3. **Répertoire de checkpoint** (`setCheckpointDir`). Il active le
   `checkpointInterval` des arbres MLlib : toutes les 10 itérations, l'état est
   matérialisé et le lignage tronqué, ce qui libère les shuffles des itérations
   précédentes.

La régression logistique et la forêt génèrent bien moins de shuffles : elles
gardent `parallelism=4`.

---

## 11. Tests

`make test` lance les tests sur une SparkSession réduite (`tests/conftest.py`,
fixture `spark` partagée par toute la session de test). Ils portent sur de petits
DataFrames construits à la main, dont on connaît le résultat attendu.

| Test | Ce qu'il garantit |
|---|---|
| `test_point_in_time_stats_strictly_before` | les cumuls visiteur et produit n'incluent **ni l'événement courant ni le futur** ; les distincts sont bien comptés |
| `test_pair_window_truncated_before_purchase_and_horizon` | les vues **après l'achat** et **après 7 jours** sont ignorées ; un achat au jour 8 donne label = 0 ; 2 sessions séparées de 2 h sont comptées |
| `test_category_roots` | racine et profondeur correctes sur un arbre à 3 niveaux et une racine isolée |
| `test_label_horizon_column_types` | le label n'est jamais `NULL` |
| `test_curves_and_average_precision` | courbes PR et AP exactes sur un histogramme calculé à la main |
| `test_threshold_metrics` | matrice de confusion, précision, rappel, seuil et F1 optimaux |

Ces tests protègent les garanties anti-fuite : si une modification future
réintroduit le futur dans une variable, le premier ou le deuxième test échoue.

---

## 12. Recettes : modifier le projet

**Ajouter une variable.**

1. La calculer dans `features.py` : dans `pair_window_features()` si elle décrit
   le couple, dans `add_point_in_time_stats()` si elle décrit l'historique, dans
   `build_pairs()` si elle est dérivée. Respecter les règles anti-fuite du §6.2.
2. Ajouter son nom à `COUNT_FEATURES` si c'est un comptage (elle passera par
   log1p), sinon à `OTHER_NUMERIC_FEATURES`. Les Pipelines la prennent alors en
   compte automatiquement.
3. Lui donner un libellé dans `FEATURE_LABELS` (`evaluate.py`) pour les figures.
4. Relancer : `make features train evaluate`.

**Changer l'horizon ou les dates de découpage.** Modifier `config.py`.
`TEST_START_DATE` doit rester ≥ `TRAIN_END_DATE` + `LABEL_HORIZON_DAYS`, sinon la
zone tampon ne joue plus son rôle. Relancer ensuite à partir de `make features`.

**Ajouter un modèle.**

1. Créer un `ModelSpec` dans `model_specs()`.
2. Ajouter son nom à `MODELS` (`evaluate.py`), ainsi qu'à `METHOD_COLORS` et
   `METHOD_LABELS` (`plots.py`).
3. L'ajouter aux choix de `--models` dans `train.main()`.

**Essai rapide.** `uv run rr-train --sample 0.1 --models logreg` règle le modèle
sur 10 % du train en environ une minute.

---

## 13. Petit glossaire Spark

| Terme | Sens dans ce projet |
|---|---|
| **Transformation / action** | `filter`, `join`, `withColumn` construisent un plan sans rien calculer (évaluation paresseuse). `count`, `collect`, `write` déclenchent le calcul. Le `pred.count()` d'`evaluate.py` sert à cela : forcer le calcul pour le chronométrer. |
| **Shuffle** | redistribution des lignes entre partitions selon une clé (`groupBy`, `join`, `Window.partitionBy`). C'est l'opération la plus coûteuse : écriture disque et réseau. |
| **Broadcast** | copie d'une petite table sur chaque exécuteur ; la jointure se fait sans shuffle de la grande table. |
| **`cache()` / `persist()`** | garde un DataFrame en mémoire après son premier calcul, pour ne pas le recalculer à chaque réutilisation. Utilisé pour `fit`, `val`, le test et les prédictions. |
| **Lignage** | la chaîne des transformations qui permet de recalculer un DataFrame. Il s'allonge à chaque itération d'une boucle. |
| **`localCheckpoint()` / `checkpoint`** | matérialise un DataFrame et oublie son lignage. Indispensable dans les boucles : `category_roots`, itérations du GBT. |
| **Partitionnement Parquet** | un sous-dossier par valeur (`month=2015-06/`, `split=train/`) ; un filtre sur cette colonne ne lit que les dossiers utiles. |
| **Fonction de fenêtre** | calcul sur un groupe de lignes ordonnées sans les fusionner en une seule (contrairement à `groupBy`). Elle donne cumuls, rangs et valeur précédente (`lag`). |
| **AQE** | ré-optimisation du plan pendant l'exécution, selon la taille réelle des données. |
