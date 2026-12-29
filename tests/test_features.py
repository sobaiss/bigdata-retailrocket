"""Tests des garanties anti-fuite de la construction des variables."""

import pyspark.sql.functions as F

from retailrocket.features import add_point_in_time_stats, category_roots, pair_window_features

MIN = 60_000
DAY = 86_400_000


def _events(spark, rows):
    return spark.createDataFrame(rows, "timestamp long, visitorid int, itemid int, event string")


def test_point_in_time_stats_strictly_before(spark):
    ev = _events(
        spark,
        [
            (1 * MIN, 1, 10, "view"),
            (2 * MIN, 1, 10, "addtocart"),
            (3 * MIN, 1, 10, "transaction"),
            (4 * MIN, 1, 20, "view"),  # 2e produit du visiteur 1
            (5 * MIN, 2, 20, "view"),  # visiteur 2 sur le même produit 20
        ],
    )
    out = {(r.visitorid, r.itemid, r.timestamp): r for r in add_point_in_time_stats(ev).collect()}
    first = out[(1, 10, 1 * MIN)]
    assert first.v_prev_events == 0 and first.i_prev_views == 0 and first.pair_rank == 1
    v1_item20 = out[(1, 20, 4 * MIN)]
    # le visiteur a vu 1 produit, mis 1 panier, acheté 1 fois AVANT cet événement
    assert (v1_item20.v_prev_events, v1_item20.v_prev_carts, v1_item20.v_prev_purchases) == (
        3,
        1,
        1,
    )
    assert v1_item20.v_prev_items == 1
    v2_item20 = out[(2, 20, 5 * MIN)]
    # le produit 20 a été vu une fois avant, par un visiteur distinct
    assert v2_item20.v_prev_events == 0
    assert (v2_item20.i_prev_views, v2_item20.i_prev_visitors) == (1, 1)


def test_pair_window_truncated_before_purchase_and_horizon(spark):
    ev = _events(
        spark,
        [
            # couple (1,10) : acheté à t=10 min ; les vues après achat sont ignorées
            (0, 1, 10, "view"),
            (5 * MIN, 1, 10, "addtocart"),
            (10 * MIN, 1, 10, "transaction"),
            (20 * MIN, 1, 10, "view"),
            # couple (2,10) : acheté après l'horizon de 7 jours -> négatif
            (0, 2, 10, "view"),
            (8 * DAY, 2, 10, "view"),
            (8 * DAY + MIN, 2, 10, "transaction"),
            # couple (3,10) : 2 sessions séparées de plus de 30 min
            (0, 3, 10, "view"),
            (2 * 60 * MIN, 3, 10, "view"),
        ],
    )
    ev = add_point_in_time_stats(ev)
    res = {(r.visitorid, r.itemid): r for r in pair_window_features(ev, 7 * DAY).collect()}

    pos = res[(1, 10)]
    assert pos.label == 1
    assert (pos.p_n_views, pos.p_n_carts, pos.p_n_events) == (1, 1, 2)
    assert pos.p_duration_min == 5.0

    late = res[(2, 10)]
    assert late.label == 0
    assert late.p_n_views == 1  # la vue au jour 8 est hors horizon

    assert res[(3, 10)].p_n_sessions == 2
    assert res[(3, 10)].label == 0


def test_category_roots(spark):
    cats = spark.createDataFrame(
        [(1, None), (2, 1), (3, 2), (4, None)], "categoryid int, parentid int"
    )
    roots = {r.categoryid: (r.root, r.depth) for r in category_roots(cats).collect()}
    assert roots == {1: (1, 0), 2: (1, 1), 3: (1, 2), 4: (4, 0)}


def test_label_horizon_column_types(spark):
    ev = add_point_in_time_stats(_events(spark, [(0, 1, 1, "view")]))
    df = pair_window_features(ev, 7 * DAY)
    assert df.filter(F.col("label").isNull()).count() == 0
