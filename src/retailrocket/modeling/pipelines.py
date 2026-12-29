"""Définition des Pipelines Spark MLlib et des grilles d'hyperparamètres."""

from __future__ import annotations

from dataclasses import dataclass

import pyspark.sql.functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.feature import (
    OneHotEncoder,
    SQLTransformer,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import DataFrame

from retailrocket import config
from retailrocket.features import (
    CATEGORICAL_FEATURES,
    COUNT_FEATURES,
    LABEL,
    OTHER_NUMERIC_FEATURES,
)

# Noms des colonnes créées par les Pipelines
WEIGHT = "class_weight"  # poids d'échantillon (rééquilibrage des classes)
FEATURES = "features"  # vecteur standardisé (régression logistique seulement)


def feature_input_columns() -> list[str]:
    """Colonnes d'entrée du VectorAssembler (après transformations)."""
    return (
        [f"log_{c}" for c in COUNT_FEATURES]
        + OTHER_NUMERIC_FEATURES
        + [f"{c}_ohe" for c in CATEGORICAL_FEATURES]
    )


def preprocessing_stages() -> list:
    """Étapes communes : log1p des comptages, encodage one-hot, assemblage.

    Ces étapes font partie du Pipeline : elles sont apprises sur le jeu
    d'entraînement (vocabulaire du StringIndexer) et rejouées à l'identique sur
    le test, ce qui évite toute fuite par le prétraitement.
    """
    # log1p écrase la longue traîne des comptages (quelques visiteurs ou produits
    # cumulent des milliers d'événements) ; GREATEST(x, 0) protège de valeurs < 0.
    log_exprs = ", ".join(f"log1p(GREATEST({c}, 0)) AS log_{c}" for c in COUNT_FEATURES)
    log_tf = SQLTransformer(statement=f"SELECT *, {log_exprs} FROM __THIS__")
    # Catégorie racine (texte) -> indice -> vecteur one-hot. handleInvalid="keep"
    # réserve un indice aux catégories inconnues à l'apprentissage (vues au test).
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in CATEGORICAL_FEATURES
    ]
    ohe = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CATEGORICAL_FEATURES],
        outputCols=[f"{c}_ohe" for c in CATEGORICAL_FEATURES],
        handleInvalid="keep",
    )
    # Concatène toutes les variables en un seul vecteur `raw_features` (54
    # composantes), format d'entrée attendu par les classifieurs MLlib.
    assembler = VectorAssembler(
        inputCols=feature_input_columns(), outputCol="raw_features", handleInvalid="keep"
    )
    return [log_tf, *indexers, ohe, assembler]


def add_class_weights(df: DataFrame) -> tuple[DataFrame, float]:
    """Pondération « balanced » : w_c = N / (2 * N_c). Retourne aussi w_pos.

    Avec 0,8 % de positifs, w_pos ≈ 62 et w_neg ≈ 0,5 : chaque classe pèse alors
    autant dans la fonction de perte, sans dupliquer ni supprimer de lignes
    (contrairement au sur- ou sous-échantillonnage).
    """
    pos_rate = df.agg(F.avg(LABEL)).first()[0]
    w_pos = 0.5 / pos_rate
    w_neg = 0.5 / (1.0 - pos_rate)
    return df.withColumn(
        WEIGHT, F.when(F.col(LABEL) == 1, F.lit(w_pos)).otherwise(F.lit(w_neg))
    ), w_pos


@dataclass
class ModelSpec:
    """Tout ce qu'il faut pour régler et entraîner un modèle."""

    name: str
    label: str
    pipeline: Pipeline
    grid: list
    tuner: str  # "cv" (CrossValidator) ou "tvs" (TrainValidationSplit)
    # Plafond du nombre de combinaisons évaluées en parallèle (None = pas de plafond).
    max_parallelism: int | None = None


def model_specs() -> dict[str, ModelSpec]:
    """Les trois modèles comparés, avec leur Pipeline et leur grille de réglage."""
    pre = preprocessing_stages()

    # 1) Régression logistique (modèle linéaire, variables standardisées).
    # La standardisation est faite explicitement par StandardScaler (d'où
    # standardization=False) ; regParam = force de la régularisation,
    # elasticNetParam = mélange L2 (0) / L1 (1).
    scaler = StandardScaler(inputCol="raw_features", outputCol=FEATURES, withMean=True)
    lr = LogisticRegression(
        featuresCol=FEATURES, labelCol=LABEL, weightCol=WEIGHT, maxIter=100, standardization=False
    )
    lr_grid = (
        ParamGridBuilder()
        .addGrid(lr.regParam, [0.0, 1e-5, 1e-4, 1e-3, 1e-2])
        .addGrid(lr.elasticNetParam, [0.0, 0.5])
        .build()
    )

    # 2) Forêt aléatoire (bagging d'arbres). Les arbres n'ont pas besoin de
    # variables standardisées : ils lisent directement `raw_features`.
    rf = RandomForestClassifier(
        featuresCol="raw_features",
        labelCol=LABEL,
        weightCol=WEIGHT,
        seed=config.SEED,
        subsamplingRate=0.7,
        featureSubsetStrategy="sqrt",
        minInstancesPerNode=20,
    )
    rf_grid = (
        ParamGridBuilder().addGrid(rf.numTrees, [50, 100]).addGrid(rf.maxDepth, [8, 12, 16]).build()
    )

    # 3) Gradient-Boosted Trees (boosting d'arbres) : maxIter = nombre d'arbres
    # ajoutés successivement, chacun corrigeant les erreurs des précédents.
    gbt = GBTClassifier(
        featuresCol="raw_features",
        labelCol=LABEL,
        weightCol=WEIGHT,
        seed=config.SEED,
        subsamplingRate=0.8,
        stepSize=0.1,
        minInstancesPerNode=20,
    )
    gbt_grid = (
        ParamGridBuilder()
        .addGrid(gbt.maxIter, [50, 100, 200])
        .addGrid(gbt.maxDepth, [4, 6, 8])
        .build()
    )

    return {
        "logreg": ModelSpec(
            "logreg", "Régression logistique", Pipeline(stages=[*pre, scaler, lr]), lr_grid, "cv"
        ),
        "rf": ModelSpec("rf", "Forêt aléatoire", Pipeline(stages=[*pre, rf]), rf_grid, "tvs"),
        # GBT : combinaisons évaluées séquentiellement. Avec plusieurs fits en parallèle
        # (threads Python), Spark ne libère plus les fichiers de shuffle des itérations
        # (un shuffle par niveau d'arbre) et le disque se remplit ; chaque fit utilise de
        # toute façon déjà tous les cœurs.
        "gbt": ModelSpec(
            "gbt",
            "Gradient-Boosted Trees",
            Pipeline(stages=[*pre, gbt]),
            gbt_grid,
            "tvs",
            max_parallelism=1,
        ),
    }


def classifier_of(spec: ModelSpec):
    """Dernière étape du Pipeline : le classifieur lui-même."""
    return spec.pipeline.getStages()[-1]
