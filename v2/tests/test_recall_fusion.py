"""召回通道融合、校准和互补性统计测试。"""

import numpy as np
import pytest

from v2.evaluation.complementarity import channel_complementarity
from v2.fusion.recall_fusion import (
    QuantileCalibrator,
    rrf_fuse,
    search_fusion_weights,
    weighted_fuse,
)
from v2.recall.contracts import CandidateBatch


def batch(source: str, indices: list[list[int]], scores: list[list[float]]) -> CandidateBatch:
    """构造固定宽度测试候选。"""

    return CandidateBatch(
        query_ids=("q1", "q2"),
        news_indices=np.asarray(indices, dtype=np.int32),
        scores=np.asarray(scores, dtype=np.float32),
        source=source,
    )


def test_rrf_depends_on_rank_not_raw_score_scale():
    """改变原始分数量纲不应改变 RRF 的结果。"""

    left = batch("left", [[0, 1], [2, 3]], [[0.9, 0.8], [0.8, 0.7]])
    right = batch("right", [[1, 2], [3, 2]], [[900, 1], [70, 2]])
    scaled = batch("right", [[1, 2], [3, 2]], [[9, -100], [0.7, -20]])

    first = rrf_fuse({"left": left, "right": right}, k=3, rrf_k=10)
    second = rrf_fuse({"left": left, "right": scaled}, k=3, rrf_k=10)

    assert first.news_indices.tolist() == second.news_indices.tolist()
    assert np.allclose(first.scores, second.scores)


def test_quantile_calibration_is_fitted_per_channel_and_preserves_padding():
    """分位数校准消除分数量纲差异，padding 仍保持无效。"""

    small = batch("small", [[0, 1], [2, -1]], [[0.1, 0.2], [0.3, -np.inf]])
    large = batch("large", [[0, 1], [2, -1]], [[10, 20], [30, -np.inf]])
    calibrator = QuantileCalibrator.fit({"small": small, "large": large})

    calibrated_small = calibrator.transform("small", small)
    calibrated_large = calibrator.transform("large", large)

    assert np.allclose(
        calibrated_small.scores[:, :1], calibrated_large.scores[:, :1]
    )
    assert calibrated_small.news_indices[1, 1] == -1
    assert np.isneginf(calibrated_small.scores[1, 1])


def test_weight_search_uses_simplex_and_selects_validation_winner():
    """权重搜索只遍历 simplex，并以 Recall、NDCG 的顺序选 validation 最优解。"""

    good = batch("good", [[1, 0], [3, 2]], [[1.0, 0.0], [1.0, 0.0]])
    bad = batch("bad", [[0, 1], [2, 3]], [[1.0, 0.0], [1.0, 0.0]])
    weights, fused, metrics = search_fusion_weights(
        {"good": good, "bad": bad}, [{1}, {3}], k=2, step=0.5
    )

    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["good"] == 1.0
    assert fused.news_indices[:, 0].tolist() == [1, 3]
    assert metrics["recall@2"] == 1.0


def test_empty_channel_does_not_break_weighted_fusion_and_complementarity():
    """空通道不影响有效通道，互补报告能识别独占命中。"""

    useful = batch("useful", [[1, 0], [3, 2]], [[0.9, 0.8], [0.9, 0.8]])
    empty = batch("empty", [[-1, -1], [-1, -1]], [[-np.inf] * 2, [-np.inf] * 2])
    fused = weighted_fuse({"useful": useful, "empty": empty}, {"useful": 0.5, "empty": 0.5}, k=2)
    report = channel_complementarity(
        {"useful": useful, "empty": empty}, [{1}, {3}], k=2
    )

    assert fused.news_indices[:, 0].tolist() == [1, 3]
    assert report["channels"]["useful"]["hit_queries"] == 2
    assert report["channels"]["useful"]["exclusive_hit_queries"] == 2
    assert report["channels"]["empty"]["hit_queries"] == 0
