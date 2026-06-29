"""请求级全库召回列表指标。"""

from __future__ import annotations

from collections.abc import Sequence, Set
import math


def _dcg(ranking: Sequence[str], relevant: Set[str], k: int) -> float:
    """计算二值相关性的 DCG@K。"""

    return sum(
        1.0 / math.log2(rank + 2)
        for rank, news_id in enumerate(ranking[:k])
        if news_id in relevant
    )


def evaluate_rankings(
    rankings: Sequence[Sequence[str]],
    relevant: Sequence[Set[str]],
    catalog_size: int,
    *,
    ks: tuple[int, ...] = (50, 100),
    excluded: Sequence[bool] | None = None,
) -> dict[str, float | int]:
    """按请求计算并宏平均 Recall、HitRate、NDCG、MRR 和 Coverage。"""

    if len(rankings) != len(relevant):
        raise ValueError("rankings and relevant length mismatch")
    if catalog_size <= 0 or not ks or any(k <= 0 for k in ks):
        raise ValueError("catalog_size and ks must be positive")
    flags = list(excluded) if excluded is not None else [False] * len(rankings)
    if len(flags) != len(rankings):
        raise ValueError("excluded length mismatch")

    valid_indices = [
        index
        for index, (target, skip) in enumerate(zip(relevant, flags, strict=True))
        if not skip and len(target) > 0
    ]
    result: dict[str, float | int] = {
        "query_count": len(rankings),
        "valid_query_count": len(valid_indices),
        "excluded_query_count": len(rankings) - len(valid_indices),
    }
    for k in sorted(set(ks)):
        recall_values: list[float] = []
        hit_values: list[float] = []
        ndcg_values: list[float] = []
        mrr_values: list[float] = []
        covered: set[str] = set()
        for index in valid_indices:
            ranking = list(dict.fromkeys(rankings[index]))[:k]
            target = relevant[index]
            hits = [news_id for news_id in ranking if news_id in target]
            recall_values.append(len(set(hits)) / len(target))
            hit_values.append(float(bool(hits)))
            ideal_length = min(len(target), k)
            ideal_dcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_length))
            ndcg_values.append(_dcg(ranking, target, k) / ideal_dcg)
            first_rank = next(
                (rank for rank, news_id in enumerate(ranking, start=1) if news_id in target),
                None,
            )
            mrr_values.append(0.0 if first_rank is None else 1.0 / first_rank)
            covered.update(ranking)
        divisor = len(valid_indices)
        result[f"recall@{k}"] = sum(recall_values) / divisor if divisor else 0.0
        result[f"hitrate@{k}"] = sum(hit_values) / divisor if divisor else 0.0
        result[f"ndcg@{k}"] = sum(ndcg_values) / divisor if divisor else 0.0
        result[f"mrr@{k}"] = sum(mrr_values) / divisor if divisor else 0.0
        result[f"coverage@{k}"] = len(covered) / catalog_size
    return result
