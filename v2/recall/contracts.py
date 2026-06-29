"""所有召回通道共享的候选数据契约。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def stable_topk(
    news_indices: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """去重后按分数降序、新闻整数 ID 升序返回稳定 Top-K。"""

    if k <= 0:
        raise ValueError("k must be positive")
    if news_indices.shape != scores.shape or news_indices.ndim != 1:
        raise ValueError("news_indices and scores must be aligned 1-D arrays")
    best: dict[int, float] = {}
    for raw_index, raw_score in zip(news_indices, scores, strict=True):
        index = int(raw_index)
        score = float(raw_score)
        if index < 0 or not np.isfinite(score):
            continue
        if index not in best or score > best[index]:
            best[index] = score
    ordered = sorted(best.items(), key=lambda value: (-value[1], value[0]))[:k]
    return (
        np.asarray([value[0] for value in ordered], dtype=np.int32),
        np.asarray([value[1] for value in ordered], dtype=np.float32),
    )


@dataclass(frozen=True)
class CandidateBatch:
    """一组 query 的固定宽度候选索引和分数。-1 表示 padding。"""

    query_ids: tuple[str, ...]
    news_indices: np.ndarray
    scores: np.ndarray
    source: str
    reason_indices: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.news_indices.ndim != 2 or self.news_indices.shape != self.scores.shape:
            raise ValueError("candidate index/score shape mismatch")
        if self.news_indices.shape[0] != len(self.query_ids):
            raise ValueError("query_ids and candidate shape mismatch")
        if self.reason_indices is not None and self.reason_indices.shape != self.news_indices.shape:
            raise ValueError("reason index shape mismatch")
        for row in self.news_indices:
            valid = row[row >= 0]
            if len(valid) != len(set(valid.tolist())):
                raise ValueError("duplicate news index within a query")

    @property
    def query_count(self) -> int:
        """返回 query 数量。"""

        return len(self.query_ids)

    @property
    def width(self) -> int:
        """返回候选矩阵宽度。"""

        return self.news_indices.shape[1]

