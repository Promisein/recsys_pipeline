"""适配 8GB 显存的分块精确余弦 Top-K 检索。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional


def _stable_select(
    scores: torch.Tensor,
    indices: torch.Tensor,
    k: int,
    total_items: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """使用量化分数与 item ID 组成整数键，获得确定性 Top-K。"""

    width = min(k, scores.shape[1])
    finite = torch.isfinite(scores) & (indices >= 0)
    # 1e-7 以内视为相同分数；并列时较小 item ID 的 key 更大。
    quantized = torch.round(torch.where(finite, scores, torch.zeros_like(scores)) * 1e7)
    keys = quantized.to(torch.int64) * (total_items + 1) + (total_items - indices)
    keys = torch.where(finite, keys, torch.full_like(keys, torch.iinfo(torch.int64).min))
    positions = torch.topk(keys, k=width, dim=1, largest=True, sorted=True).indices
    selected_scores = torch.gather(scores, 1, positions)
    selected_indices = torch.gather(indices, 1, positions)
    valid = torch.gather(finite, 1, positions)
    selected_scores = torch.where(
        valid, selected_scores, torch.full_like(selected_scores, -torch.inf)
    )
    selected_indices = torch.where(
        valid, selected_indices, torch.full_like(selected_indices, -1)
    )
    if width < k:
        pad = k - width
        selected_scores = functional.pad(selected_scores, (0, pad), value=-torch.inf)
        selected_indices = functional.pad(selected_indices, (0, pad), value=-1)
    return selected_indices, selected_scores


def chunked_cosine_topk(
    query_vectors: np.ndarray | torch.Tensor,
    item_vectors: np.ndarray | torch.Tensor,
    *,
    k: int,
    query_times_ns: np.ndarray | None = None,
    item_first_seen_ns: np.ndarray | None = None,
    query_batch_size: int = 256,
    catalog_chunk_size: int = 8192,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """分块计算精确 cosine Top-K，并按 query 时间过滤未来新闻。

    返回 shape 为 ``[query_count, k]`` 的整数索引和 float32 分数；
    候选不足时以 ``-1/-inf`` padding。
    """

    if k <= 0 or query_batch_size <= 0 or catalog_chunk_size <= 0:
        raise ValueError("k and batch/chunk sizes must be positive")
    queries = torch.as_tensor(query_vectors, dtype=torch.float32)
    items = torch.as_tensor(item_vectors, dtype=torch.float32)
    if queries.ndim != 2 or items.ndim != 2 or queries.shape[1] != items.shape[1]:
        raise ValueError("query/item vectors must be 2-D with equal dimensions")
    if items.shape[0] == 0:
        raise ValueError("item catalog cannot be empty")
    if (query_times_ns is None) != (item_first_seen_ns is None):
        raise ValueError("query_times_ns and item_first_seen_ns must be supplied together")
    if query_times_ns is not None:
        if len(query_times_ns) != queries.shape[0] or len(item_first_seen_ns) != items.shape[0]:
            raise ValueError("availability arrays do not match vector counts")

    target_device = torch.device(device)
    items = functional.normalize(items, dim=1).to(target_device)
    first_seen = (
        torch.as_tensor(item_first_seen_ns, dtype=torch.int64, device=target_device)
        if item_first_seen_ns is not None
        else None
    )
    all_indices: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    total_items = items.shape[0]

    with torch.inference_mode():
        for query_start in range(0, queries.shape[0], query_batch_size):
            query_end = min(query_start + query_batch_size, queries.shape[0])
            query_batch = functional.normalize(queries[query_start:query_end], dim=1).to(
                target_device
            )
            batch_size = query_end - query_start
            best_indices = torch.empty((batch_size, 0), dtype=torch.int64, device=target_device)
            best_scores = torch.empty((batch_size, 0), dtype=torch.float32, device=target_device)
            query_times = (
                torch.as_tensor(
                    query_times_ns[query_start:query_end],
                    dtype=torch.int64,
                    device=target_device,
                )
                if query_times_ns is not None
                else None
            )
            for item_start in range(0, total_items, catalog_chunk_size):
                item_end = min(item_start + catalog_chunk_size, total_items)
                chunk_scores = query_batch @ items[item_start:item_end].T
                chunk_indices = torch.arange(
                    item_start, item_end, dtype=torch.int64, device=target_device
                ).expand(batch_size, -1)
                if first_seen is not None:
                    eligible = first_seen[item_start:item_end].unsqueeze(0) <= query_times.unsqueeze(1)
                    chunk_scores = chunk_scores.masked_fill(~eligible, -torch.inf)
                local_indices, local_scores = _stable_select(
                    chunk_scores,
                    chunk_indices,
                    k,
                    total_items,
                )
                best_indices, best_scores = _stable_select(
                    torch.cat([best_scores, local_scores], dim=1),
                    torch.cat([best_indices, local_indices], dim=1),
                    k,
                    total_items,
                )
            all_indices.append(best_indices.cpu().numpy().astype(np.int32, copy=False))
            all_scores.append(best_scores.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(all_indices), np.concatenate(all_scores)
