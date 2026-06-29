"""统一召回协议、新闻目录和列表指标测试。"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from v2.evaluation.recall_metrics import evaluate_rankings
from v2.recall.catalog import NewsCatalog
from v2.recall.contracts import CandidateBatch, stable_topk


def test_stable_topk_deduplicates_and_breaks_score_ties_by_item_index():
    """同一新闻只保留最高分，分数相同时按整数 ID 稳定排序。"""

    indices, scores = stable_topk(
        np.array([3, 1, 3, 2]),
        np.array([0.8, 0.8, 0.7, 0.9], dtype=np.float32),
        k=3,
    )

    assert indices.tolist() == [2, 1, 3]
    assert scores.tolist() == pytest.approx([0.9, 0.8, 0.8])


def test_candidate_batch_rejects_duplicate_or_invalid_shapes():
    """统一候选协议拒绝 shape 不一致和行内重复新闻。"""

    with pytest.raises(ValueError, match="shape"):
        CandidateBatch(
            query_ids=("q1",),
            news_indices=np.array([[1, 2]], dtype=np.int32),
            scores=np.array([[1.0]], dtype=np.float32),
            source="popular",
        )
    with pytest.raises(ValueError, match="duplicate"):
        CandidateBatch(
            query_ids=("q1",),
            news_indices=np.array([[1, 1]], dtype=np.int32),
            scores=np.array([[1.0, 0.5]], dtype=np.float32),
            source="popular",
        )


def test_news_catalog_maps_ids_and_preserves_first_seen_time():
    """新闻目录应稳定排序，并能判断请求时刻的候选资格。"""

    news = pd.DataFrame(
        {
            "news_id": ["N2", "N1"],
            "category": ["sports", "news"],
            "subcategory": ["nba", "local"],
            "title": ["two", "one"],
            "abstract": ["", "body"],
            "title_entities": [[], []],
            "abstract_entities": [[], []],
        }
    )
    availability = pd.DataFrame(
        {
            "news_id": ["N1", "N2"],
            "first_seen_time": pd.to_datetime(
                ["2019-11-10 00:00:00", "2019-11-12 00:00:00"]
            ),
        }
    )

    catalog = NewsCatalog.from_frames(news, availability)

    assert catalog.news_ids.tolist() == ["N1", "N2"]
    assert catalog.index_of("N2") == 1
    assert catalog.eligible_indices(datetime(2019, 11, 11)).tolist() == [0]


def test_evaluate_rankings_handles_multi_positive_and_excluded_queries():
    """指标按请求宏平均，多正样本按集合计算，空 novel query 被排除。"""

    result = evaluate_rankings(
        rankings=[["B", "X", "A"], ["C", "D"]],
        relevant=[{"A", "B"}, set()],
        catalog_size=5,
        ks=(1, 3),
        excluded=[False, True],
    )

    assert result["query_count"] == 2
    assert result["valid_query_count"] == 1
    assert result["excluded_query_count"] == 1
    assert result["recall@1"] == pytest.approx(0.5)
    assert result["recall@3"] == pytest.approx(1.0)
    assert result["hitrate@1"] == pytest.approx(1.0)
    assert result["mrr@3"] == pytest.approx(1.0)
    expected_ndcg = (1.0 + 1.0 / np.log2(4)) / (1.0 + 1.0 / np.log2(3))
    assert result["ndcg@3"] == pytest.approx(expected_ndcg)
    assert result["coverage@3"] == pytest.approx(3 / 5)
