import math
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_exchange_center.constants import ITEMID, LABEL, USERID
from offline.recall.recall_strategies import (
    build_ground_truth,
    build_hot_items,
    evaluate_recall_methods,
    hybrid_merge,
    normalize_scores,
    ndcg_at_k,
)


def test_build_hot_items_prefers_positive_feedback_then_interactions():
    interactions = pd.DataFrame(
        [
            {ITEMID: 1, LABEL: 1},
            {ITEMID: 1, LABEL: 0},
            {ITEMID: 2, LABEL: 1},
            {ITEMID: 2, LABEL: 1},
            {ITEMID: 3, LABEL: 0},
            {ITEMID: 3, LABEL: 0},
            {ITEMID: 3, LABEL: 0},
        ]
    )

    hot_items = build_hot_items(interactions, top_k=3)

    assert [itemid for itemid, _ in hot_items] == [2, 1, 3]
    assert hot_items[0][1] > hot_items[1][1] > hot_items[2][1]


def test_hybrid_merge_normalizes_scores_deduplicates_and_sorts():
    term = [(10, 10.0), (20, 5.0)]
    vector = [(20, 100.0), (30, 50.0)]
    hot = [(40, 1.0)]

    merged = hybrid_merge(term, vector, hot, top_k=4)

    assert [itemid for itemid, _ in merged] == [20, 10, 40, 30]
    assert len({itemid for itemid, _ in merged}) == 4


def test_normalize_scores_handles_equal_values():
    normalized = normalize_scores([(1, 5.0), (2, 5.0)])

    assert normalized == {1: 1.0, 2: 1.0}


def test_ndcg_at_k_rewards_early_hits():
    gt = {2, 4}

    early = ndcg_at_k([2, 1, 4], gt, k=3)
    late = ndcg_at_k([1, 2, 4], gt, k=3)

    assert math.isclose(ndcg_at_k([], gt, k=3), 0.0)
    assert early > late


def test_evaluate_recall_methods_reports_hitrate_recall_and_ndcg():
    gt = build_ground_truth(
        pd.DataFrame(
            [
                {USERID: 1, ITEMID: 10, LABEL: 1},
                {USERID: 1, ITEMID: 11, LABEL: 1},
                {USERID: 2, ITEMID: 20, LABEL: 1},
            ]
        )
    )
    recall_results = {
        "hot": {1: [10, 99], 2: [88]},
        "hybrid": {1: [10, 11], 2: [20]},
    }

    metrics = evaluate_recall_methods(recall_results, gt, k=2)
    rows = {row["method"]: row for row in metrics}

    assert rows["hot"]["HitRate@2"] == 0.5
    assert rows["hot"]["Recall@2"] == round(1 / 3, 4)
    assert rows["hybrid"]["HitRate@2"] == 1.0
    assert rows["hybrid"]["Recall@2"] == 1.0
    assert rows["hybrid"]["NDCG@2"] == 1.0
