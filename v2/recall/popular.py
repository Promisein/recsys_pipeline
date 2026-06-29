"""严格截止时间的时间衰减热门召回。"""

from __future__ import annotations

from datetime import datetime
import math

import numpy as np
import pandas as pd

from .catalog import NewsCatalog
from .contracts import CandidateBatch


class TimeDecayPopular:
    """根据训练点击的新鲜度累加全局新闻热度。"""

    def __init__(self, half_life_hours: float = 24.0):
        if half_life_hours <= 0:
            raise ValueError("half_life_hours must be positive")
        self.half_life_hours = float(half_life_hours)
        self.catalog: NewsCatalog | None = None
        self.scores: np.ndarray | None = None
        self.ranked_indices: np.ndarray | None = None

    def fit(
        self,
        clicks: pd.DataFrame,
        catalog: NewsCatalog,
        *,
        cutoff: datetime | pd.Timestamp,
    ) -> "TimeDecayPopular":
        """仅使用严格早于 cutoff 的点击拟合热度。"""

        cutoff_time = pd.Timestamp(cutoff)
        valid = clicks.loc[pd.to_datetime(clicks["click_time"]) < cutoff_time]
        scores = np.full(len(catalog.news_ids), -np.inf, dtype=np.float32)
        accumulated: dict[int, float] = {}
        decay = math.log(2.0) / self.half_life_hours
        for row in valid[["news_id", "click_time"]].itertuples(index=False):
            index = catalog.id_to_index.get(str(row.news_id))
            if index is None:
                continue
            age_hours = (cutoff_time - pd.Timestamp(row.click_time)).total_seconds() / 3600.0
            accumulated[index] = accumulated.get(index, 0.0) + math.exp(-decay * age_hours)
        for index, score in accumulated.items():
            scores[index] = score
        ranked = sorted(accumulated, key=lambda index: (-accumulated[index], index))
        self.catalog = catalog
        self.scores = scores
        self.ranked_indices = np.asarray(ranked, dtype=np.int32)
        return self

    def retrieve(self, queries: pd.DataFrame, *, k: int = 100) -> CandidateBatch:
        """对每个请求过滤未来新闻后返回热门 Top-K。"""

        if self.catalog is None or self.scores is None or self.ranked_indices is None:
            raise RuntimeError("popular model is not fitted")
        if k <= 0:
            raise ValueError("k must be positive")
        indices = np.full((len(queries), k), -1, dtype=np.int32)
        scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
        for row_index, request_time in enumerate(pd.to_datetime(queries["request_time"])):
            eligible = self.catalog.first_seen_ns <= request_time.value
            # 收满 Top-K 后立即停止；不能先扫描完整热度榜再切片，否则全量
            # validation 会产生 query 数 × 新闻数的十亿级无效 Python 遍历。
            selected: list[int] = []
            for index in self.ranked_indices:
                if eligible[index]:
                    selected.append(int(index))
                    if len(selected) == k:
                        break
            if selected:
                width = len(selected)
                indices[row_index, :width] = selected
                scores[row_index, :width] = self.scores[selected]
        return CandidateBatch(
            query_ids=tuple(queries["query_id"].astype(str)),
            news_indices=indices,
            scores=scores,
            source="popular",
        )
