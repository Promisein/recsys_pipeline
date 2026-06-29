"""RRF、分位数校准、加权融合和 validation 权重搜索。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import log2
from typing import Mapping, Sequence

import numpy as np

from v2.recall.contracts import CandidateBatch, stable_topk


def _validate_channels(channels: Mapping[str, CandidateBatch]) -> tuple[tuple[str, ...], int]:
    """校验通道 query 顺序一致，并返回公共 query ID 和行数。"""

    if not channels:
        raise ValueError("at least one recall channel is required")
    batches = list(channels.values())
    query_ids = batches[0].query_ids
    for name, candidate in channels.items():
        if candidate.query_ids != query_ids:
            raise ValueError(f"query order mismatch in channel {name}")
    return query_ids, len(query_ids)


def _assemble(
    channels: Mapping[str, CandidateBatch],
    score_function,
    *,
    k: int,
    source: str,
) -> CandidateBatch:
    """聚合各通道的单条贡献并稳定生成固定宽度候选矩阵。"""

    query_ids, query_count = _validate_channels(channels)
    output_indices = np.full((query_count, k), -1, dtype=np.int32)
    output_scores = np.full((query_count, k), -np.inf, dtype=np.float32)
    for row in range(query_count):
        totals: dict[int, float] = {}
        for name, candidate in channels.items():
            for rank, (index, score) in enumerate(
                zip(candidate.news_indices[row], candidate.scores[row], strict=True), start=1
            ):
                index = int(index)
                score = float(score)
                if index < 0 or not np.isfinite(score):
                    continue
                contribution = float(score_function(name, rank, score))
                if contribution == 0 or not np.isfinite(contribution):
                    continue
                totals[index] = totals.get(index, 0.0) + contribution
        if totals:
            indices, scores = stable_topk(
                np.fromiter(totals.keys(), dtype=np.int32),
                np.fromiter(totals.values(), dtype=np.float32),
                k,
            )
            output_indices[row, : len(indices)] = indices
            output_scores[row, : len(scores)] = scores
    return CandidateBatch(query_ids, output_indices, output_scores, source)


def rrf_fuse(
    channels: Mapping[str, CandidateBatch], *, k: int = 100, rrf_k: int = 60
) -> CandidateBatch:
    """使用 reciprocal rank fusion 融合，完全忽略原始分数量纲。"""

    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative")
    return _assemble(
        channels,
        lambda _name, rank, _score: 1.0 / (rrf_k + rank),
        k=k,
        source=f"rrf_k{rrf_k}",
    )


@dataclass(frozen=True)
class QuantileCalibrator:
    """保存每个通道仅由 validation 候选拟合的经验分位数分布。"""

    sorted_scores: dict[str, np.ndarray]

    @classmethod
    def fit(
        cls,
        channels: Mapping[str, CandidateBatch],
        *,
        max_points: int = 1001,
    ) -> "QuantileCalibrator":
        """收集各通道有限分数；不读取标签，因此不会改变候选顺序。"""

        _validate_channels(channels)
        if max_points < 2:
            raise ValueError("max_points must be at least 2")
        distributions: dict[str, np.ndarray] = {}
        for name, candidate in channels.items():
            values = candidate.scores[np.isfinite(candidate.scores)]
            ordered = np.sort(values.astype(np.float64, copy=True))
            if len(ordered) > max_points:
                positions = np.linspace(0, len(ordered) - 1, max_points).round().astype(int)
                ordered = ordered[positions]
            distributions[name] = ordered
        return cls(distributions)

    def transform(self, name: str, candidate: CandidateBatch) -> CandidateBatch:
        """把有限原始分数变换到 ``(0, 1]`` 的经验累计概率。"""

        if name not in self.sorted_scores:
            raise KeyError(f"calibrator has no channel {name}")
        distribution = self.sorted_scores[name]
        scores = np.full(candidate.scores.shape, -np.inf, dtype=np.float32)
        valid = (candidate.news_indices >= 0) & np.isfinite(candidate.scores)
        if len(distribution) and valid.any():
            scores[valid] = (
                np.searchsorted(distribution, candidate.scores[valid], side="right")
                / len(distribution)
            ).astype(np.float32)
        return CandidateBatch(
            candidate.query_ids,
            candidate.news_indices.copy(),
            scores,
            candidate.source,
            None if candidate.reason_indices is None else candidate.reason_indices.copy(),
        )

    def to_dict(self) -> dict[str, list[float]]:
        """返回可序列化的校准器参数。"""

        return {name: values.tolist() for name, values in self.sorted_scores.items()}

    @classmethod
    def from_dict(cls, values: Mapping[str, Sequence[float]]) -> "QuantileCalibrator":
        """从冻结配置恢复校准器。"""

        return cls({name: np.asarray(scores, dtype=np.float64) for name, scores in values.items()})


def weighted_fuse(
    channels: Mapping[str, CandidateBatch],
    weights: Mapping[str, float],
    *,
    k: int = 100,
) -> CandidateBatch:
    """按给定非负权重累加已校准通道分数。"""

    missing = sorted(set(channels) - set(weights))
    if missing:
        raise ValueError(f"fusion weights missing channels: {missing}")
    if any(float(weights[name]) < 0 for name in channels):
        raise ValueError("fusion weights cannot be negative")
    total = sum(float(weights[name]) for name in channels)
    if total <= 0:
        raise ValueError("at least one fusion weight must be positive")
    normalized = {name: float(weights[name]) / total for name in channels}
    return _assemble(
        channels,
        lambda name, _rank, score: normalized[name] * score,
        k=k,
        source="weighted",
    )


def _simplex_weights(names: Sequence[str], step: float) -> list[dict[str, float]]:
    """生成权重总和为一的离散 simplex 网格。"""

    if not 0 < step <= 1:
        raise ValueError("weight search step must be in (0, 1]")
    units = round(1.0 / step)
    if not np.isclose(units * step, 1.0):
        raise ValueError("weight step must divide 1 exactly")
    output: list[dict[str, float]] = []
    for values in product(range(units + 1), repeat=len(names)):
        if sum(values) == units:
            output.append({name: value / units for name, value in zip(names, values, strict=True)})
    return output


def _index_metrics(
    candidates: CandidateBatch, relevant: Sequence[set[int]], k: int
) -> dict[str, float]:
    """计算权重搜索所需的整数 ID Recall/NDCG。"""

    recalls: list[float] = []
    ndcgs: list[float] = []
    for row, target in enumerate(relevant):
        if not target:
            continue
        ranking = [int(value) for value in candidates.news_indices[row, :k] if value >= 0]
        recalls.append(len(set(ranking) & target) / len(target))
        dcg = sum(1 / log2(rank + 2) for rank, value in enumerate(ranking) if value in target)
        ideal = sum(1 / log2(rank + 2) for rank in range(min(k, len(target))))
        ndcgs.append(dcg / ideal)
    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def search_fusion_weights(
    channels: Mapping[str, CandidateBatch],
    relevant: Sequence[set[int]],
    *,
    k: int = 100,
    step: float = 0.25,
) -> tuple[dict[str, float], CandidateBatch, dict[str, float]]:
    """在 validation 上搜索校准后加权融合，按 Recall、NDCG 字典序选优。"""

    _, query_count = _validate_channels(channels)
    if len(relevant) != query_count:
        raise ValueError("relevant labels must align with candidate queries")
    names = sorted(channels)
    calibrator = QuantileCalibrator.fit(channels)
    calibrated = {name: calibrator.transform(name, channels[name]) for name in names}
    best: tuple[tuple[float, float, tuple[float, ...]], dict[str, float], CandidateBatch, dict[str, float]] | None = None
    for weights in _simplex_weights(names, step):
        fused = weighted_fuse(calibrated, weights, k=k)
        metrics = _index_metrics(fused, relevant, k)
        # 最后使用固定通道顺序权重作为确定性 tie-break。
        objective = (
            metrics[f"recall@{k}"],
            metrics[f"ndcg@{k}"],
            tuple(weights[name] for name in names),
        )
        if best is None or objective > best[0]:
            best = (objective, weights, fused, metrics)
    assert best is not None
    return best[1], best[2], best[3]
