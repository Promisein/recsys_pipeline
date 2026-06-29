"""PyTorch 双塔召回的数据集、模型、损失函数与训练工具。

实现针对 8GB 显存设计：训练支持 AMP、梯度累积和分批编码，物品侧静态特征
只保留一份缓冲区，避免在每个样本中复制内容向量。
"""

from __future__ import annotations

import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset

from v2.recall.catalog import NewsCatalog


class TwoTowerDataset(Dataset):
    """把一行多正样本行为展开成独立的双塔训练样本。

    当前目标不会追加到 history，避免把标签泄漏进用户塔。未知新闻和 padding
    统一编码为 ``-1``；history 右对齐，便于按位置施加时间衰减。
    """

    def __init__(
        self,
        behaviors: pd.DataFrame,
        catalog: NewsCatalog,
        *,
        max_history_length: int = 50,
        exposed_negatives: int = 4,
        seed: int = 42,
    ) -> None:
        if max_history_length <= 0:
            raise ValueError("max_history_length must be positive")
        if exposed_negatives < 0:
            raise ValueError("exposed_negatives cannot be negative")
        required = {
            "request_time",
            "history_news_ids",
            "positive_news_ids",
            "negative_news_ids",
        }
        missing = sorted(required - set(behaviors.columns))
        if missing:
            raise ValueError(f"training behavior columns missing: {missing}")

        self.catalog = catalog
        self.max_history_length = max_history_length
        self.exposed_negatives = exposed_negatives
        self.seed = seed
        self.samples: list[dict[str, Any]] = []

        for row_number, row in behaviors.reset_index(drop=True).iterrows():
            request_time = pd.Timestamp(row["request_time"])
            history = [
                catalog.id_to_index.get(str(news_id), -1)
                for news_id in _as_list(row["history_news_ids"])
            ][-max_history_length:]
            negatives = [
                catalog.id_to_index.get(str(news_id), -1)
                for news_id in _as_list(row["negative_news_ids"])
            ]
            negatives = [index for index in negatives if index >= 0]
            for positive_offset, news_id in enumerate(_as_list(row["positive_news_ids"])):
                positive_index = catalog.id_to_index.get(str(news_id), -1)
                if positive_index < 0:
                    continue
                # 每个展开样本使用独立且可复现的随机流，避免读取顺序改变负样本。
                rng = np.random.default_rng(seed + row_number * 1009 + positive_offset)
                valid_negatives = [index for index in negatives if index != positive_index]
                if len(valid_negatives) > exposed_negatives:
                    selected = rng.choice(
                        valid_negatives, size=exposed_negatives, replace=False
                    ).tolist()
                else:
                    selected = valid_negatives.copy()
                selected.extend([-1] * (exposed_negatives - len(selected)))
                self.samples.append(
                    {
                        "history": history,
                        "positive_index": positive_index,
                        "negative_indices": selected,
                        "hour": request_time.hour,
                        "weekday": request_time.weekday(),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        history = sample["history"]
        padded = [-1] * (self.max_history_length - len(history)) + history
        history_tensor = torch.tensor(padded, dtype=torch.long)
        return {
            "history_indices": history_tensor,
            "history_mask": history_tensor >= 0,
            "positive_index": torch.tensor(sample["positive_index"], dtype=torch.long),
            "negative_indices": torch.tensor(sample["negative_indices"], dtype=torch.long),
            "hour": torch.tensor(sample["hour"], dtype=torch.long),
            "weekday": torch.tensor(sample["weekday"], dtype=torch.long),
        }


def _as_list(value: Any) -> list[Any]:
    """把 Parquet list、NumPy 数组和空值统一成普通 Python list。"""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return list(value)
    return [value]


class TwoTowerModel(nn.Module):
    """共享物品编码器的用户塔与物品塔。

    物品塔融合 ID、类别、子类别和冻结内容向量；用户塔对历史物品向量做
    新近性加权，再拼接小时与星期上下文。最终输出均为 L2 归一化向量。
    """

    def __init__(
        self,
        *,
        item_count: int,
        category_lookup: torch.Tensor,
        subcategory_lookup: torch.Tensor,
        content_lookup: torch.Tensor,
        category_count: int,
        subcategory_count: int,
        embedding_dim: int = 128,
        item_id_dim: int = 64,
        category_dim: int = 16,
        context_dim: int = 8,
        history_decay: float = 0.9,
    ) -> None:
        super().__init__()
        if not 0 < history_decay <= 1:
            raise ValueError("history_decay must be in (0, 1]")
        self.item_count = item_count
        self.embedding_dim = embedding_dim
        self.history_decay = history_decay

        # 索引 0 专供 unknown/padding，真实物品索引整体加一。
        self.item_embedding = nn.Embedding(item_count + 1, item_id_dim, padding_idx=0)
        self.category_embedding = nn.Embedding(
            category_count + 1, category_dim, padding_idx=0
        )
        self.subcategory_embedding = nn.Embedding(
            subcategory_count + 1, category_dim, padding_idx=0
        )
        content_dim = int(content_lookup.shape[1])
        self.content_projection = nn.Linear(content_dim, item_id_dim, bias=False)
        item_input_dim = item_id_dim * 2 + category_dim * 2
        self.item_mlp = nn.Sequential(
            nn.Linear(item_input_dim, embedding_dim),
            nn.ReLU(),
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
        )

        self.hour_embedding = nn.Embedding(24, context_dim)
        self.weekday_embedding = nn.Embedding(7, context_dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(embedding_dim + context_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.register_buffer("category_lookup", category_lookup.long())
        self.register_buffer("subcategory_lookup", subcategory_lookup.long())
        self.register_buffer("content_lookup", content_lookup.float())

    @classmethod
    def from_catalog(
        cls,
        catalog: NewsCatalog,
        content_vectors: np.ndarray,
        **kwargs: Any,
    ) -> "TwoTowerModel":
        """从稳定新闻目录构建类别查找表和内容特征缓冲区。"""

        content = np.asarray(content_vectors, dtype=np.float32)
        if content.ndim != 2 or content.shape[0] != len(catalog.news_ids):
            raise ValueError("content vectors must match catalog item count")
        categories = catalog.frame.get("category", pd.Series([""] * len(catalog.frame)))
        subcategories = catalog.frame.get(
            "subcategory", pd.Series([""] * len(catalog.frame))
        )
        category_values = sorted({str(value) for value in categories.fillna("")})
        subcategory_values = sorted({str(value) for value in subcategories.fillna("")})
        category_map = {value: index + 1 for index, value in enumerate(category_values)}
        subcategory_map = {
            value: index + 1 for index, value in enumerate(subcategory_values)
        }

        category_lookup = torch.zeros(len(catalog.news_ids) + 1, dtype=torch.long)
        subcategory_lookup = torch.zeros(len(catalog.news_ids) + 1, dtype=torch.long)
        category_lookup[1:] = torch.tensor(
            [category_map[str(value)] for value in categories.fillna("")], dtype=torch.long
        )
        subcategory_lookup[1:] = torch.tensor(
            [subcategory_map[str(value)] for value in subcategories.fillna("")],
            dtype=torch.long,
        )
        content_lookup = torch.zeros((len(catalog.news_ids) + 1, content.shape[1]))
        content_lookup[1:] = torch.from_numpy(content)
        return cls(
            item_count=len(catalog.news_ids),
            category_lookup=category_lookup,
            subcategory_lookup=subcategory_lookup,
            content_lookup=content_lookup,
            category_count=len(category_values),
            subcategory_count=len(subcategory_values),
            **kwargs,
        )

    def encode_items(self, item_indices: torch.Tensor) -> torch.Tensor:
        """编码任意 shape 的物品索引，并在最后增加向量维度。"""

        safe_indices = torch.where(item_indices >= 0, item_indices + 1, 0).long()
        safe_indices = safe_indices.clamp(max=self.item_count)
        item_id = self.item_embedding(safe_indices)
        category = self.category_embedding(self.category_lookup[safe_indices])
        subcategory = self.subcategory_embedding(self.subcategory_lookup[safe_indices])
        content = self.content_projection(self.content_lookup[safe_indices])
        vectors = self.item_mlp(torch.cat([item_id, category, subcategory, content], dim=-1))
        return functional.normalize(vectors, dim=-1, eps=1e-8)

    def encode_users(
        self,
        history_indices: torch.Tensor,
        history_mask: torch.Tensor,
        hour: torch.Tensor,
        weekday: torch.Tensor,
    ) -> torch.Tensor:
        """以新近性加权历史和请求时间上下文编码用户。"""

        history_vectors = self.encode_items(history_indices)
        length = history_indices.shape[1]
        positions = torch.arange(length, device=history_indices.device)
        # history 右对齐，因此越靠右权重越高。
        recency = self.history_decay ** (length - 1 - positions)
        weights = history_mask.float() * recency.unsqueeze(0)
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        pooled = (history_vectors * weights.unsqueeze(-1)).sum(dim=1) / denominator
        context = torch.cat(
            [self.hour_embedding(hour.clamp(0, 23)), self.weekday_embedding(weekday.clamp(0, 6))],
            dim=-1,
        )
        return functional.normalize(self.user_mlp(torch.cat([pooled, context], dim=-1)), dim=-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        users = self.encode_users(
            batch["history_indices"], batch["history_mask"], batch["hour"], batch["weekday"]
        )
        positives = self.encode_items(batch["positive_index"])
        negatives = self.encode_items(batch["negative_indices"])
        return users, positives, negatives


def two_tower_loss(
    users: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    *,
    positive_indices: torch.Tensor,
    negative_indices: torch.Tensor,
    temperature: float = 0.07,
    exposed_negative_weight: float = 0.5,
) -> torch.Tensor:
    """计算去除同物品伪负例的 in-batch softmax 与曝光负样本损失。"""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = users @ positives.T / temperature
    same_item = positive_indices[:, None] == positive_indices[None, :]
    diagonal = torch.eye(len(positive_indices), dtype=torch.bool, device=users.device)
    logits = logits.masked_fill(same_item & ~diagonal, -torch.inf)
    in_batch = functional.cross_entropy(
        logits, torch.arange(len(positive_indices), device=users.device)
    )

    valid_negative = negative_indices >= 0
    if negatives.numel() and valid_negative.any():
        negative_logits = torch.einsum("bd,bnd->bn", users, negatives) / temperature
        exposed = functional.softplus(negative_logits)[valid_negative].mean()
    else:
        exposed = users.sum() * 0.0
    return in_batch + exposed_negative_weight * exposed


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """把 DataLoader batch 非阻塞地移动到训练设备。"""

    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def train_two_tower(
    model: TwoTowerModel,
    dataset: TwoTowerDataset,
    *,
    device: str | torch.device,
    epochs: int = 5,
    batch_size: int = 128,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    precision: str = "bf16",
    num_workers: int = 0,
    seed: int = 42,
    checkpoint_path: Path | None = None,
    temperature: float = 0.07,
    exposed_negative_weight: float = 0.5,
    gradient_clip_norm: float = 5.0,
    progress_label: str | None = None,
) -> list[dict[str, float | int]]:
    """训练双塔；默认配置适配 RTX 5060 Laptop 8GB。

    ``batch_size=128`` 与 ``gradient_accumulation_steps=4`` 的有效 batch 为 512。
    CUDA 优先使用 BF16；若指定 FP16，则启用 GradScaler 防止下溢。
    """

    if not dataset:
        raise ValueError("two-tower training dataset is empty")
    if epochs <= 0 or batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise ValueError("epochs, batch size and accumulation steps must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    target_device = torch.device(device)
    model.to(target_device)
    pin_memory = target_device.type == "cuda"
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    use_amp = target_device.type == "cuda" and precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = use_amp and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    logs: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        seen = 0
        if target_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(target_device)

        for step, raw_batch in enumerate(loader, start=1):
            batch = _move_batch(raw_batch, target_device)
            amp_context = (
                torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            )
            with amp_context:
                users, positives, negatives = model(batch)
                loss = two_tower_loss(
                    users,
                    positives,
                    negatives,
                    positive_indices=batch["positive_index"],
                    negative_indices=batch["negative_indices"],
                    temperature=temperature,
                    exposed_negative_weight=exposed_negative_weight,
                )
                scaled_loss = loss / gradient_accumulation_steps
            scaler.scale(scaled_loss).backward()

            should_step = (
                step % gradient_accumulation_steps == 0 or step == len(loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            batch_size_actual = len(batch["positive_index"])
            total_loss += float(loss.detach().cpu()) * batch_size_actual
            seen += batch_size_actual

        peak_memory_mb = (
            torch.cuda.max_memory_allocated(target_device) / (1024**2)
            if target_device.type == "cuda"
            else 0.0
        )
        epoch_log = {
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "seconds": time.perf_counter() - started,
            "peak_memory_mb": peak_memory_mb,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        logs.append(epoch_log)
        if progress_label:
            print(
                f"[{progress_label}] epoch {epoch}/{epochs} "
                f"train_loss={epoch_log['train_loss']:.6f} "
                f"seconds={epoch_log['seconds']:.1f} "
                f"peak_memory_mb={epoch_log['peak_memory_mb']:.1f}",
                file=sys.stderr,
                flush=True,
            )

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "logs": logs,
                "item_count": model.item_count,
                "embedding_dim": model.embedding_dim,
            },
            temporary,
        )
        temporary.replace(checkpoint_path)
    return logs


def encode_all_items(
    model: TwoTowerModel,
    *,
    batch_size: int = 4096,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """分批编码完整新闻库，避免一次性前向传播占满显存。"""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    target_device = torch.device(device)
    model.to(target_device).eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, model.item_count, batch_size):
            indices = torch.arange(
                start, min(start + batch_size, model.item_count), device=target_device
            )
            outputs.append(model.encode_items(indices).float().cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


def encode_query_frame(
    model: TwoTowerModel,
    queries: pd.DataFrame,
    catalog: NewsCatalog,
    *,
    max_history_length: int = 50,
    batch_size: int = 512,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """把召回 query 表编码成用户向量，供完整新闻库检索使用。"""

    target_device = torch.device(device)
    model.to(target_device).eval()
    histories: list[list[int]] = []
    masks: list[list[bool]] = []
    for values in queries["history_news_ids"]:
        encoded = [catalog.id_to_index.get(str(value), -1) for value in _as_list(values)]
        encoded = encoded[-max_history_length:]
        padded = [-1] * (max_history_length - len(encoded)) + encoded
        histories.append(padded)
        masks.append([value >= 0 for value in padded])
    history_tensor = torch.tensor(histories, dtype=torch.long)
    mask_tensor = torch.tensor(masks, dtype=torch.bool)
    request_times = pd.to_datetime(queries["request_time"])
    hours = torch.tensor(request_times.dt.hour.to_numpy(), dtype=torch.long)
    weekdays = torch.tensor(request_times.dt.weekday.to_numpy(), dtype=torch.long)
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(queries), batch_size):
            end = min(start + batch_size, len(queries))
            outputs.append(
                model.encode_users(
                    history_tensor[start:end].to(target_device),
                    mask_tensor[start:end].to(target_device),
                    hours[start:end].to(target_device),
                    weekdays[start:end].to(target_device),
                )
                .float()
                .cpu()
                .numpy()
            )
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
