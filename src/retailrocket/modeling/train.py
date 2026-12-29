"""Étape 4 : entraînement et réglage des hyperparamètres.

* Le jeu d'entraînement temporel est découpé aléatoirement en
  « fit » (85 %) et « validation » (15 %).
* Les hyperparamètres sont réglés sur « fit » par validation croisée
  (CrossValidator, 3 plis) pour la régression logistique et par
  TrainValidationSplit (80/20) pour les ensembles d'arbres, plus coûteux.
  Critère : aire sous la courbe précision-rappel (AUC-PR).
* Le meilleur modèle est ré-entraîné sur « fit » (temps mesuré), puis le seuil
  de décision maximisant le F1 est choisi sur « validation ».

Usage : uv run rr-train [--models logreg rf gbt] [--sample 0.2]
"""

from __future__ import annotations

import argparse

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, TrainValidationSplit

from retailrocket import config
from retailrocket.features import LABEL
from retailrocket.modeling.metrics import auc_scores, best_f1_threshold, with_positive_score
from retailrocket.modeling.pipelines import add_class_weights, classifier_of, model_specs
from retailrocket.spark import get_spark
from retailrocket.utils import Timer, logger, save_json

VAL_FRACTION = 0.15


def load_train(spark, sample: float | None = None):
    """Charge le train temporel, ajoute les poids et le coupe en fit / validation.

    Les deux parties sont mises en cache : le réglage les relit des dizaines de fois.
    """
    df = spark.read.parquet(str(config.PAIRS_PARQUET)).filter("split = 'train'")
    if sample:
        df = df.sample(fraction=sample, seed=config.SEED)
    df, w_pos = add_class_weights(df)
    fit, val = df.randomSplit([1 - VAL_FRACTION, VAL_FRACTION], seed=config.SEED)
    return fit.cache(), val.cache(), w_pos


def param_name(p) -> str:
    """Nom court d'un paramètre MLlib (« maxDepth » plutôt que l'objet Param)."""
    return p.name


def train_one(spec, fit, val, folds: int, parallelism: int) -> dict:
    """Règle, ré-entraîne et sauvegarde un modèle ; écrit train_<nom>.json."""
    # `parallelism` = nombre de combinaisons de la grille entraînées en même temps
    # (threads côté driver). Le GBT impose 1 (voir pipelines.model_specs).
    if spec.max_parallelism is not None:
        parallelism = min(parallelism, spec.max_parallelism)
    # Critère de sélection : AUC-PR (adaptée au fort déséquilibre). L'évaluateur
    # accepte le vecteur de probabilités et en lit la composante de la classe 1.
    evaluator = BinaryClassificationEvaluator(
        rawPredictionCol="probability", labelCol=LABEL, metricName="areaUnderPR"
    )
    if spec.tuner == "cv":
        tuner = CrossValidator(
            estimator=spec.pipeline,
            estimatorParamMaps=spec.grid,
            evaluator=evaluator,
            numFolds=folds,
            parallelism=parallelism,
            seed=config.SEED,
        )
    else:
        tuner = TrainValidationSplit(
            estimator=spec.pipeline,
            estimatorParamMaps=spec.grid,
            evaluator=evaluator,
            trainRatio=0.8,
            parallelism=parallelism,
            seed=config.SEED,
        )

    logger.info(
        "[%s] réglage (%s, %d combinaisons, parallelism=%d)...",
        spec.name,
        spec.tuner,
        len(spec.grid),
        parallelism,
    )
    with Timer(f"{spec.name} tuning") as t_tune:
        tuned = tuner.fit(fit)
    # Score de chaque combinaison, dans l'ordre de la grille : moyenne sur les
    # plis (CrossValidator.avgMetrics) ou score sur la part 20 % (TVS).
    scores = tuned.avgMetrics if spec.tuner == "cv" else tuned.validationMetrics
    grid_results = [
        {**{param_name(p): v for p, v in pm.items()}, "auc_pr": s}
        for pm, s in zip(spec.grid, scores, strict=True)
    ]
    best_idx = max(range(len(scores)), key=scores.__getitem__)
    best_params = spec.grid[best_idx]

    # Ré-entraînement du meilleur modèle sur tout « fit », seul et chronométré :
    # pendant le réglage, plusieurs fits tournent en parallèle et leur durée
    # individuelle n'est pas comparable d'un modèle à l'autre.
    with Timer(f"{spec.name} fit") as t_fit:
        model = spec.pipeline.fit(fit, params=best_params)
    model.write().overwrite().save(str(config.MODELS_DIR / spec.name))

    # Seuil de décision : le score qui maximise le F1 sur la validation (le seuil
    # par défaut de 0,5 n'a pas de sens avec des classes pondérées). Le test
    # n'intervient jamais ici.
    val_pred = with_positive_score(model.transform(val)).cache()
    thr, val_f1 = best_f1_threshold(val_pred)
    val_auc = auc_scores(val_pred)
    val_pred.unpersist()

    clf = classifier_of(spec)
    result = {
        "name": spec.name,
        "label": spec.label,
        "tuner": "CrossValidator" if spec.tuner == "cv" else "TrainValidationSplit",
        "grid": grid_results,
        "best_params": {param_name(p): v for p, v in best_params.items()},
        # Paramètres fixés à la main (hors grille), pour la traçabilité
        "fixed_params": {
            p.name: clf.getOrDefault(p)
            for p in clf.params
            if clf.isSet(p) and p.name not in {"featuresCol", "labelCol", "weightCol"}
        },
        "tuning_parallelism": parallelism,
        "tuning_time_s": t_tune.elapsed,
        "train_time_s": t_fit.elapsed,
        "threshold": thr,
        "val_f1": val_f1,
        "val_auc_pr": val_auc["auc_pr"],
        "val_auc_roc": val_auc["auc_roc"],
    }
    save_json(result, config.METRICS_DIR / f"train_{spec.name}.json")
    logger.info(
        "[%s] meilleurs paramètres %s | val AUC-PR=%.4f | seuil=%.4f (F1=%.4f)",
        spec.name,
        result["best_params"],
        val_auc["auc_pr"],
        thr,
        val_f1,
    )
    return result


def main() -> None:
    names = ["logreg", "rf", "gbt"]
    parser = argparse.ArgumentParser(description="Entraînement et réglage des modèles")
    parser.add_argument("--models", nargs="+", default=names, choices=names)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument(
        "--sample", type=float, default=None, help="fraction du train (tests rapides)"
    )
    args = parser.parse_args()

    spark = get_spark("rr-train")
    try:
        specs = model_specs()  # les objets MLlib exigent une SparkSession active
        fit, val, w_pos = load_train(spark, args.sample)
        logger.info("fit=%d  val=%d  poids positif=%.1f", fit.count(), val.count(), w_pos)
        for name in args.models:
            train_one(specs[name], fit, val, args.folds, args.parallelism)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
