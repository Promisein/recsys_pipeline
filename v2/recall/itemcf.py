"""基于用户有序点击序列的 ItemCF 召回。"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import pandas as pd

from .catalog import NewsCatalog
from .contracts import CandidateBatch


class ItemCF:
    """带用户长度归一化、局部窗口和距离衰减的新闻协同召回。"""

    def __init__(
        self,
        *,
        cooc_window: int = 10,
        distance_decay: float = 0.85,
        max_sequence_length: int = 50,
        max_neighbors: int = 200,
        history_decay: float = 0.9,
    ):
        if cooc_window <= 0 or max_sequence_length <= 0 or max_neighbors <= 0:
            raise ValueError("ItemCF integer parameters must be positive")
        if not 0 < distance_decay <= 1 or not 0 < history_decay <= 1:
            raise ValueError("decay values must be in (0, 1]")
        self.cooc_window = cooc_window
        self.distance_decay = distance_decay
        self.max_sequence_length = max_sequence_length
        self.max_neighbors = max_neighbors
        self.history_decay = history_decay
        self.catalog: NewsCatalog | None = None
        self.neighbors: dict[int, list[tuple[int, float]]] = {}
        self.neighbor_arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, sequences: pd.DataFrame, catalog: NewsCatalog) -> "ItemCF":
        """从训练阶段用户序列构建归一化 item-item 相似度。"""

        counts: defaultdict[int, float] = defaultdict(float)
        cooc: defaultdict[int, defaultdict[int, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for raw_sequence in sequences["news_ids"]:
            encoded = [
                catalog.id_to_index[news_id]
                for news_id in list(raw_sequence)[-self.max_sequence_length :]
                if news_id in catalog.id_to_index
            ]
            if not encoded:
                continue
            user_weight = 1.0 / math.log(2.0 + len(encoded))
            for item in set(encoded):
                counts[item] += user_weight
            for left_position, left_item in enumerate(encoded):
                right_limit = min(len(encoded), left_position + self.cooc_window + 1)
                for right_position in range(left_position + 1, right_limit):
                    right_item = encoded[right_position]
                    if left_item == right_item:
                        continue
                    distance = right_position - left_position
                    weight = user_weight * (self.distance_decay**distance)
                    cooc[left_item][right_item] += weight
                    cooc[right_item][left_item] += weight
        neighbors: dict[int, list[tuple[int, float]]] = {}
        for item, related in cooc.items():
            values = [
                (other, score / math.sqrt(counts[item] * counts[other]))
                for other, score in related.items()
                if counts[item] > 0 and counts[other] > 0
            ]
            neighbors[item] = sorted(values, key=lambda value: (-value[1], value[0]))[
                : self.max_neighbors
            ]
        self.catalog = catalog
        self.neighbors = neighbors
        # 检索阶段复用紧凑 NumPy 数组，避免每条 query 重复拆解 Python tuple。
        self.neighbor_arrays = {
            item: (
                np.asarray([value[0] for value in values], dtype=np.int32),
                np.asarray([value[1] for value in values], dtype=np.float32),
            )
            for item, values in neighbors.items()
        }
        return self

    def retrieve(self, queries: pd.DataFrame, *, k: int = 100) -> CandidateBatch:
        """聚合 query history 的相似新闻，并保留最大贡献 history 作为解释。"""

        if self.catalog is None:
            raise RuntimeError("ItemCF model is not fitted")
        if k <= 0:
            raise ValueError("k must be positive")
        output_indices = np.full((len(queries), k), -1, dtype=np.int32)
        output_scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
        output_reasons = np.full((len(queries), k), -1, dtype=np.int32)
        for row_index, row in enumerate(queries.itertuples(index=False)):
            history = [
                self.catalog.id_to_index[news_id]
                for news_id in list(row.history_news_ids)[-self.max_sequence_length :]
                if news_id in self.catalog.id_to_index
            ]
            candidate_chunks: list[np.ndarray] = []
            contribution_chunks: list[np.ndarray] = []
            reason_chunks: list[np.ndarray] = []
            for position, history_item in enumerate(history):
                recency = self.history_decay ** (len(history) - position - 1)
                neighbor_indices, neighbor_scores = self.neighbor_arrays.get(
                    history_item,
                    (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)),
                )
                if not len(neighbor_indices):
                    continue
                candidate_chunks.append(neighbor_indices)
                contribution_chunks.append(neighbor_scores * recency)
                reason_chunks.append(
                    np.full(len(neighbor_indices), history_item, dtype=np.int32)
                )
            if not candidate_chunks:
                continue
            candidate_values = np.concatenate(candidate_chunks)
            contributions = np.concatenate(contribution_chunks)
            reasons = np.concatenate(reason_chunks)
            request_ns = pd.Timestamp(row.request_time).value
            eligible = self.catalog.first_seen_ns[candidate_values] <= request_ns
            candidate_values = candidate_values[eligible]
            contributions = contributions[eligible]
            reasons = reasons[eligible]
            if not len(candidate_values):
                continue

            # 一次向量化聚合同一 candidate 的所有 history 贡献。
            unique_candidates, inverse = np.unique(candidate_values, return_inverse=True)
            totals = np.bincount(
                inverse, weights=contributions, minlength=len(unique_candidates)
            )
            # reason 取最大单次贡献；相同时保留原遍历中最先出现的 history。
            original_positions = np.arange(len(candidate_values))
            reason_order = np.lexsort(
                (original_positions, -contributions, candidate_values)
            )
            sorted_candidates = candidate_values[reason_order]
            first = np.r_[True, sorted_candidates[1:] != sorted_candidates[:-1]]
            best_reasons = reasons[reason_order[first]]

            ranking = np.lexsort((unique_candidates, -totals))[:k]
            width = len(ranking)
            output_indices[row_index, :width] = unique_candidates[ranking]
            output_scores[row_index, :width] = totals[ranking].astype(np.float32)
            output_reasons[row_index, :width] = best_reasons[ranking]
        return CandidateBatch(
            query_ids=tuple(queries["query_id"].astype(str)),
            news_indices=output_indices,
            scores=output_scores,
            source="itemcf",
            reason_indices=output_reasons,
        )
