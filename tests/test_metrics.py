import pytest

from retailrocket.modeling.metrics import (
    average_precision,
    best_f1_threshold,
    curves,
    metrics_at_threshold,
)


def test_curves_and_average_precision():
    # scores décroissants : (seuil, positifs, négatifs)
    hist = [(0.9, 1, 0), (0.8, 0, 1), (0.7, 1, 0), (0.1, 0, 2)]
    c = curves(hist)
    assert c["recall"] == [0.5, 0.5, 1.0, 1.0]
    assert c["precision"][:3] == [1.0, 0.5, pytest.approx(2 / 3)]
    # AP = 0.5*1 + 0.5*(2/3)
    assert average_precision(c) == pytest.approx(0.5 + 1 / 3)


def test_threshold_metrics(spark):
    df = spark.createDataFrame(
        [(1, 0.9), (0, 0.8), (1, 0.7), (0, 0.1), (0, 0.1)], "label int, score double"
    )
    m = metrics_at_threshold(df, 0.5)
    assert (m.tp, m.fp, m.tn, m.fn) == (2, 1, 2, 0)
    assert m.precision == pytest.approx(2 / 3)
    assert m.recall == 1.0
    thr, f1 = best_f1_threshold(df)
    assert thr == pytest.approx(0.7)
    assert f1 == pytest.approx(0.8)
