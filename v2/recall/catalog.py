"""统一新闻目录、ID 映射和请求时刻资格判断。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NewsCatalog:
    """按 news_id 稳定排序的新闻内容与首次可见时间快照。"""

    frame: pd.DataFrame
    news_ids: np.ndarray
    id_to_index: dict[str, int]
    first_seen_ns: np.ndarray

    @classmethod
    def from_frames(
        cls,
        news: pd.DataFrame,
        availability: pd.DataFrame,
    ) -> "NewsCatalog":
        """合并新闻内容和 availability，并建立稳定整数 ID。"""

        if news["news_id"].duplicated().any():
            raise ValueError("news_id must be unique")
        if availability["news_id"].duplicated().any():
            raise ValueError("availability news_id must be unique")
        merged = news.merge(
            availability[["news_id", "first_seen_time"]],
            on="news_id",
            how="left",
            validate="one_to_one",
        ).sort_values("news_id", kind="mergesort").reset_index(drop=True)
        if merged["first_seen_time"].isna().any():
            missing = merged.loc[merged["first_seen_time"].isna(), "news_id"].head(5)
            raise ValueError(f"news without availability: {missing.tolist()}")
        news_ids = merged["news_id"].astype(str).to_numpy()
        return cls(
            frame=merged,
            news_ids=news_ids,
            id_to_index={news_id: index for index, news_id in enumerate(news_ids)},
            first_seen_ns=pd.to_datetime(merged["first_seen_time"]).astype("int64").to_numpy(),
        )

    @classmethod
    def from_parquet(cls, news_path: Path, availability_path: Path) -> "NewsCatalog":
        """从 processed Parquet 文件加载新闻目录。"""

        return cls.from_frames(pd.read_parquet(news_path), pd.read_parquet(availability_path))

    def index_of(self, news_id: str, default: int | None = None) -> int:
        """将 news_id 映射为整数；未知 ID 可返回调用方指定默认值。"""

        if default is None:
            return self.id_to_index[news_id]
        return self.id_to_index.get(news_id, default)

    def eligible_indices(self, request_time: datetime | pd.Timestamp) -> np.ndarray:
        """返回请求时刻已经可见的新闻整数索引。"""

        cutoff = pd.Timestamp(request_time).value
        return np.flatnonzero(self.first_seen_ns <= cutoff).astype(np.int32)

    def encode_ids(self, news_ids: list[str] | tuple[str, ...], unknown: int = -1) -> np.ndarray:
        """批量将字符串新闻 ID 映射为整数。"""

        return np.asarray([self.id_to_index.get(value, unknown) for value in news_ids], dtype=np.int32)


def load_queries(path: Path) -> pd.DataFrame:
    """加载并校验召回 query 的最小字段契约。"""

    frame = pd.read_parquet(path)
    required = {
        "query_id",
        "user_id",
        "request_time",
        "history_news_ids",
        "relevant_news_ids",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"query columns missing: {missing}")
    if frame["query_id"].duplicated().any():
        raise ValueError("query_id must be unique within a stage")
    return frame

