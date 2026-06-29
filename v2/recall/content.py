"""基于新闻文本、类别和实体的确定性内容向量召回。"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .catalog import NewsCatalog
from .contracts import CandidateBatch
from .retrieval import chunked_cosine_topk


def _token(value: Any) -> str:
    """把类别或实体名称转换为适合 TF-IDF 的稳定 token。"""

    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _entity_labels(value: Any) -> list[str]:
    """从 Parquet 嵌套实体数组中提取 label。"""

    if value is None:
        return []
    values = value.tolist() if isinstance(value, np.ndarray) else list(value)
    labels: list[str] = []
    for entity in values:
        if isinstance(entity, dict) and entity.get("label"):
            labels.append(str(entity["label"]))
    return labels


def build_news_text(row: pd.Series) -> str:
    """将标题、摘要、类别和实体拼成可复现的内容模板。"""

    category = _token(row.get("category", "unknown")) or "unknown"
    subcategory = _token(row.get("subcategory", "unknown")) or "unknown"
    labels = _entity_labels(row.get("title_entities")) + _entity_labels(
        row.get("abstract_entities")
    )
    entity_tokens = " ".join(f"entity_{_token(label)}" for label in labels if _token(label))
    return " ".join(
        value
        for value in (
            str(row.get("title", "")),
            str(row.get("abstract", "")),
            f"category_{category}",
            f"subcategory_{subcategory}",
            entity_tokens,
        )
        if value
    ).lower()


class ContentEncoder:
    """TF-IDF + TruncatedSVD 冻结新闻内容编码器。"""

    def __init__(
        self,
        *,
        n_components: int = 128,
        max_features: int = 50_000,
        min_df: int = 2,
        random_seed: int = 20260618,
    ):
        if n_components <= 0 or max_features <= 0 or min_df <= 0:
            raise ValueError("content encoder dimensions must be positive")
        self.n_components = n_components
        self.max_features = max_features
        self.min_df = min_df
        self.random_seed = random_seed
        self.vectorizer: TfidfVectorizer | None = None
        self.reducer: TruncatedSVD | None = None

    def fit_transform(self, catalog: NewsCatalog) -> np.ndarray:
        """拟合内容编码器并返回与 catalog 顺序一致的 L2 向量。"""

        texts = [build_news_text(row) for _, row in catalog.frame.iterrows()]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            min_df=self.min_df,
            sublinear_tf=True,
            dtype=np.float32,
        )
        sparse = self.vectorizer.fit_transform(texts)
        max_reduced = min(sparse.shape[0], sparse.shape[1]) - 1
        if max_reduced >= 1:
            effective = min(self.n_components, max_reduced)
            self.reducer = TruncatedSVD(
                n_components=effective,
                algorithm="randomized",
                n_iter=7,
                random_state=self.random_seed,
            )
            dense = self.reducer.fit_transform(sparse).astype(np.float32, copy=False)
        else:
            dense = sparse.toarray().astype(np.float32, copy=False)
        if dense.shape[1] < self.n_components:
            dense = np.pad(dense, ((0, 0), (0, self.n_components - dense.shape[1])))
        elif dense.shape[1] > self.n_components:
            dense = dense[:, : self.n_components]
        return normalize(dense, norm="l2", copy=False).astype(np.float32, copy=False)


class ContentRecall:
    """按 query history 聚合内容向量并进行全库精确检索。"""

    def __init__(
        self,
        catalog: NewsCatalog,
        news_vectors: np.ndarray,
        *,
        recency_decay: float = 0.9,
        model_version: str = "tfidf-svd",
    ):
        if news_vectors.shape[0] != len(catalog.news_ids):
            raise ValueError("news vector count does not match catalog")
        if not 0 < recency_decay <= 1:
            raise ValueError("recency_decay must be in (0, 1]")
        self.catalog = catalog
        self.news_vectors = np.asarray(news_vectors, dtype=np.float32)
        self.recency_decay = recency_decay
        self.model_version = model_version

    def encode_queries(self, queries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """将每条 query 的有序 history 聚合为 L2 用户内容向量。"""

        vectors = np.zeros((len(queries), self.news_vectors.shape[1]), dtype=np.float32)
        valid = np.zeros(len(queries), dtype=bool)
        for row_index, history in enumerate(queries["history_news_ids"]):
            indices = [
                self.catalog.id_to_index[news_id]
                for news_id in history
                if news_id in self.catalog.id_to_index
            ]
            if not indices:
                continue
            weights = np.asarray(
                [self.recency_decay ** (len(indices) - position - 1) for position in range(len(indices))],
                dtype=np.float32,
            )
            vector = (self.news_vectors[indices] * weights[:, None]).sum(axis=0)
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vectors[row_index] = vector / norm
                valid[row_index] = True
        return vectors, valid

    def retrieve(
        self,
        queries: pd.DataFrame,
        *,
        k: int = 100,
        device: str = "cpu",
        query_batch_size: int = 256,
        catalog_chunk_size: int = 8192,
    ) -> CandidateBatch:
        """检索当时可见新闻；空 history 行保持空候选。"""

        query_vectors, valid = self.encode_queries(queries)
        indices, scores = chunked_cosine_topk(
            query_vectors,
            self.news_vectors,
            k=k,
            query_times_ns=pd.to_datetime(queries["request_time"]).astype("int64").to_numpy(),
            item_first_seen_ns=self.catalog.first_seen_ns,
            query_batch_size=query_batch_size,
            catalog_chunk_size=catalog_chunk_size,
            device=device,
        )
        indices[~valid] = -1
        scores[~valid] = -np.inf
        return CandidateBatch(
            query_ids=tuple(queries["query_id"].astype(str)),
            news_indices=indices,
            scores=scores,
            source="content",
        )
