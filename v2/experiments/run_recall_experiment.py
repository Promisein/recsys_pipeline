"""四路召回的 validation 选参、冻结重训和一次性 test 编排器。

命令行示例：

``python -m v2.experiments.run_recall_experiment --config v2/config/recall.yaml --stage validation``
``python -m v2.experiments.run_recall_experiment --config v2/config/recall.yaml --stage test --frozen ...``
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from v2.evaluation.complementarity import channel_complementarity
from v2.evaluation.recall_metrics import evaluate_rankings
from v2.experiments.recall_state import (
    authorize_test,
    freeze_validation,
    load_recall_config,
    write_test_receipt,
)
from v2.fusion.recall_fusion import (
    QuantileCalibrator,
    rrf_fuse,
    search_fusion_weights,
    weighted_fuse,
)
from v2.recall.catalog import NewsCatalog
from v2.recall.content import ContentEncoder, ContentRecall
from v2.recall.contracts import CandidateBatch
from v2.recall.itemcf import ItemCF
from v2.recall.popular import TimeDecayPopular
from v2.recall.retrieval import chunked_cosine_topk
from v2.recall.two_tower import (
    TwoTowerDataset,
    TwoTowerModel,
    encode_all_items,
    encode_query_frame,
    train_two_tower,
)


def _progress(message: str) -> None:
    """Print line-buffered experiment progress for long-running CLI runs."""

    print(f"[recall] {message}", file=sys.stderr, flush=True)


# 下方 helper 函数尽量保持“无业务副作用”：只做格式转换、路径解析、
# 指标计算或产物写入。这样 validation/test 两条主流程可以复用同一批
# 基础能力，减少因为阶段差异导致的实验口径漂移。
def _json_default(value: Any) -> Any:
    """把 NumPy、Path 和时间类型转换成稳定 JSON 值。"""

    # json.dumps 默认不认识 NumPy 标量；item() 会转成 Python 原生 int/float。
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    # ndarray 出现在指标、权重或审计结果里时，转成嵌套 list 便于落盘。
    if isinstance(value, np.ndarray):
        return value.tolist()
    # Path 统一写成字符串，保证 JSON 文件不依赖运行时对象类型。
    if isinstance(value, Path):
        return str(value)
    # datetime/Timestamp 使用 ISO 8601，便于跨语言读取和人工排查。
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    raise TypeError(f"cannot serialize {type(value)!r}")


def _write_json(path: Path, payload: Any) -> None:
    """原子写入 UTF-8 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    # 先写临时文件再 replace，避免进程中断时留下半截 JSON。
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _resolve(raw_path: str | Path) -> Path:
    """相对路径按项目启动目录解析，绝对路径保持不变。"""

    path = Path(raw_path)
    # 配置文件通常写项目相对路径；这里以当前工作目录作为统一锚点。
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def _paths(config: Mapping[str, Any]) -> dict[str, Path]:
    # 将配置中的所有路径一次性标准化，后续流程只处理 Path 对象。
    return {name: _resolve(value) for name, value in config["paths"].items()}


def _runtime_device(runtime: Mapping[str, Any]) -> str:
    """严格执行配置设备；请求 CUDA 但不可用时立即失败而非悄悄退回 CPU。"""

    device = str(runtime.get("device", "cpu"))
    # 实验配置如果指定 GPU，静默降级会导致耗时、精度或可复现性差异。
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("recall config requests CUDA but PyTorch cannot access the GPU")
    return device


def _load_catalog(paths: Mapping[str, Path]) -> NewsCatalog:
    # catalog 封装新闻 ID、可见时间和索引映射，是所有召回通道的共享基准。
    return NewsCatalog.from_parquet(paths["news"], paths["availability"])


def _align_targets(targets: pd.DataFrame, query_ids: Sequence[str]) -> pd.DataFrame:
    """按候选 query 顺序重排标签，并拒绝重复或缺失标签。"""

    # 指标计算要求每个 query 恰好对应一行标签；重复标签会让召回率被重复计数。
    if targets["query_id"].duplicated().any():
        raise ValueError("target query_id must be unique")
    indexed = targets.assign(query_id=targets["query_id"].astype(str)).set_index("query_id")
    # 候选集合的 query 顺序来自召回通道，必须显式对齐后再计算指标。
    missing = [query_id for query_id in query_ids if query_id not in indexed.index]
    if missing:
        raise ValueError(f"targets missing queries: {missing[:5]}")
    return indexed.loc[list(query_ids)].reset_index()


def _target_sets(
    targets: pd.DataFrame, catalog: NewsCatalog, column: str
) -> list[set[int]]:
    """把字符串标签转换成目录整数 ID，未知标签不计入可召回目标。"""

    # 融合权重搜索直接使用 catalog 内部整数索引，比字符串 ID 更适合矩阵运算。
    # 如果标签新闻不在当前 catalog 中，它本身无法被召回，排除后指标口径更一致。
    return [
        {
            catalog.id_to_index[str(news_id)]
            for news_id in list(values)
            if str(news_id) in catalog.id_to_index
        }
        for values in targets[column]
    ]


def _rankings(candidate: CandidateBatch, catalog: NewsCatalog) -> list[list[str]]:
    """把整数候选矩阵转换成指标函数使用的字符串新闻 ID。"""

    # CandidateBatch 使用 -1 作为 padding；指标函数只接收真实候选 ID。
    return [
        [str(catalog.news_ids[index]) for index in row if index >= 0]
        for row in candidate.news_indices
    ]


def _evaluate(
    candidate: CandidateBatch,
    targets: pd.DataFrame,
    catalog: NewsCatalog,
    cutoffs: tuple[int, ...],
) -> dict[str, dict[str, float | int]]:
    """同时报告允许重复目标的 primary 与排除 history 目标的 novel-only。"""

    # 所有指标都先按 candidate.query_ids 对齐，避免不同通道返回顺序不一致。
    aligned = _align_targets(targets, candidate.query_ids)
    rankings = _rankings(candidate, catalog)
    # primary 衡量整体相关性；novel_only 更关注“历史外新增发现”的召回能力。
    primary = [set(map(str, values)) for values in aligned["primary_relevant_news_ids"]]
    novel = [set(map(str, values)) for values in aligned["novel_relevant_news_ids"]]
    # 某些 query 没有可评价的新颖目标，excluded 会让指标函数跳过这些样本。
    excluded = aligned.get(
        "novel_excluded_query", pd.Series([False] * len(aligned))
    ).astype(bool).tolist()
    return {
        "primary": evaluate_rankings(
            rankings, primary, len(catalog.news_ids), ks=cutoffs
        ),
        "novel_only": evaluate_rankings(
            rankings,
            novel,
            len(catalog.news_ids),
            ks=cutoffs,
            excluded=excluded,
        ),
    }


def _objective(metrics: Mapping[str, Mapping[str, float | int]], k: int) -> tuple[float, float]:
    """以 primary Recall@K、NDCG@K 的字典序作为统一选参目标。"""

    # Python tuple 比较会先比 Recall，再用 NDCG 作为并列时的次级目标。
    primary = metrics["primary"]
    return float(primary[f"recall@{k}"]), float(primary[f"ndcg@{k}"])


def _save_candidate(candidate: CandidateBatch, catalog: NewsCatalog, path: Path) -> None:
    """以宽表 list 列保存候选，避免数千万行 long 表造成无谓磁盘膨胀。"""

    # 每个 query 一行，news_ids/scores/reason_news_ids 以 list 列保存。
    # 这种格式便于人工检查，也避免把 topK 展平成巨大 long table。
    news_ids: list[list[str]] = []
    scores: list[list[float]] = []
    reasons: list[list[str | None]] | None = [] if candidate.reason_indices is not None else None
    for row_number, row in enumerate(candidate.news_indices):
        # 过滤 padding，仅持久化真实候选。
        valid = row >= 0
        news_ids.append([str(catalog.news_ids[index]) for index in row[valid]])
        scores.append(candidate.scores[row_number, valid].astype(float).tolist())
        if reasons is not None and candidate.reason_indices is not None:
            # reason_indices 用于解释候选来源，例如 ItemCF 的触发历史新闻。
            reasons.append(
                [
                    str(catalog.news_ids[index]) if index >= 0 else None
                    for index in candidate.reason_indices[row_number, valid]
                ]
            )
    payload: dict[str, Any] = {
        "query_id": list(candidate.query_ids),
        "news_ids": news_ids,
        "scores": scores,
        "source": [candidate.source] * candidate.query_count,
    }
    if reasons is not None:
        payload["reason_news_ids"] = reasons
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(payload).to_parquet(path, index=False)


def _eligibility_audit(
    candidate: CandidateBatch, queries: pd.DataFrame, catalog: NewsCatalog
) -> dict[str, int]:
    """审计候选是否违反 ``first_seen_time <= request_time``。"""

    # 召回不能使用请求时刻之后才出现的新闻；这是离线实验最重要的防泄漏检查。
    query_by_id = queries.assign(query_id=queries["query_id"].astype(str)).set_index("query_id")
    violations = 0
    valid_candidates = 0
    for query_id, row in zip(candidate.query_ids, candidate.news_indices, strict=True):
        request_ns = pd.Timestamp(query_by_id.loc[query_id, "request_time"]).value
        valid = row[row >= 0]
        valid_candidates += len(valid)
        # catalog.first_seen_ns 与候选整数索引同序，可直接向量化比较。
        violations += int(np.sum(catalog.first_seen_ns[valid] > request_ns))
    if violations:
        raise RuntimeError(f"candidate eligibility audit found {violations} future-news rows")
    return {"valid_candidates": valid_candidates, "future_news_violations": violations}


def _group_metrics(
    candidate: CandidateBatch,
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    catalog: NewsCatalog,
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    """按 history 长度输出融合候选的分组指标。"""

    # 分组指标用于判断融合策略是否只改善了重度用户，而牺牲冷启动或轻度用户。
    query_frame = queries.assign(query_id=queries["query_id"].astype(str)).set_index("query_id")
    aligned_queries = query_frame.loc[list(candidate.query_ids)].reset_index()
    lengths = (
        aligned_queries["history_length"].to_numpy()
        if "history_length" in aligned_queries
        else np.asarray([len(list(value)) for value in aligned_queries["history_news_ids"]])
    )
    # 分桶边界固定写在这里，保证 validation 与 test 报告可直接横向比较。
    groups = {
        "history_0": lengths == 0,
        "history_1_10": (lengths >= 1) & (lengths <= 10),
        "history_11_30": (lengths >= 11) & (lengths <= 30),
        "history_31_plus": lengths >= 31,
    }
    aligned_targets = _align_targets(targets, candidate.query_ids)
    output: dict[str, Any] = {}
    for name, mask in groups.items():
        positions = np.flatnonzero(mask)
        if not len(positions):
            output[name] = {"query_count": 0}
            continue
        # 只切出当前分组的候选矩阵和标签，再复用统一 _evaluate 逻辑。
        subset = CandidateBatch(
            tuple(candidate.query_ids[index] for index in positions),
            candidate.news_indices[positions],
            candidate.scores[positions],
            candidate.source,
        )
        output[name] = _evaluate(
            subset, aligned_targets.iloc[positions], catalog, cutoffs
        )
    return output


def _mean_training_loss_points(training: list[dict[str, Any]]) -> list[tuple[int, float]]:
    """按 epoch 聚合多 seed 训练 loss，供 SVG 诊断图使用。"""

    by_epoch: dict[int, list[float]] = {}
    for seed_log in training:
        for epoch_log in seed_log.get("epochs", []):
            epoch = int(epoch_log["epoch"])
            by_epoch.setdefault(epoch, []).append(float(epoch_log["train_loss"]))
    return [
        (epoch, float(np.mean(values)))
        for epoch, values in sorted(by_epoch.items())
        if values
    ]


def _primary_metric_point(
    metrics: Mapping[str, Mapping[str, float | int]] | None,
    metric: str,
    k: int,
) -> float | None:
    """从 primary 指标中读取 ``recall@K``/``ndcg@K``，缺失时返回 None。"""

    if not metrics:
        return None
    value = metrics.get("primary", {}).get(f"{metric}@{k}")
    return None if value is None else float(value)


def _svg_panel(
    *,
    title: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    x_label: str,
    y_label: str,
    left: int,
    top: int,
    width: int,
    height: int,
) -> list[str]:
    """渲染一个轻量 SVG 折线图面板，不引入 matplotlib 运行依赖。"""

    plot_left = left + 58
    plot_top = top + 34
    plot_width = width - 86
    plot_height = height - 72
    all_points = [point for _, _, points in series for point in points]
    if not all_points:
        all_points = [(0.0, 0.0)]
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_y = min(point[1] for point in all_points)
    max_y = max(point[1] for point in all_points)
    if min_x == max_x:
        min_x -= 1.0
        max_x += 1.0
    if min_y == max_y:
        delta = abs(min_y) * 0.1 or 1.0
        min_y -= delta
        max_y += delta

    def scale_x(value: float) -> float:
        return plot_left + (value - min_x) / (max_x - min_x) * plot_width

    def scale_y(value: float) -> float:
        return plot_top + plot_height - (value - min_y) / (max_y - min_y) * plot_height

    lines = [
        f'<text x="{left}" y="{top + 16}" font-size="16" font-weight="600">{title}</text>',
        f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_top + plot_height}" stroke="#374151" stroke-width="1"/>',
        f'<line x1="{plot_left}" y1="{plot_top + plot_height}" x2="{plot_left + plot_width}" y2="{plot_top + plot_height}" stroke="#374151" stroke-width="1"/>',
        f'<text x="{plot_left}" y="{plot_top + plot_height + 28}" font-size="12" fill="#4b5563">{min_x:g}</text>',
        f'<text x="{plot_left + plot_width - 24}" y="{plot_top + plot_height + 28}" font-size="12" fill="#4b5563">{max_x:g}</text>',
        f'<text x="{plot_left + plot_width / 2 - 28}" y="{plot_top + plot_height + 44}" font-size="12" fill="#4b5563">{x_label}</text>',
        f'<text x="{left}" y="{plot_top + 4}" font-size="12" fill="#4b5563">{max_y:.4f}</text>',
        f'<text x="{left}" y="{plot_top + plot_height}" font-size="12" fill="#4b5563">{min_y:.4f}</text>',
        f'<text x="{left}" y="{plot_top + plot_height / 2}" font-size="12" fill="#4b5563">{y_label}</text>',
    ]
    legend_x = plot_left + plot_width - 130
    legend_y = plot_top + 14
    for offset, (name, color, points) in enumerate(series):
        if not points:
            continue
        path = " ".join(f"{scale_x(x):.1f},{scale_y(y):.1f}" for x, y in points)
        lines.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.4"/>'
        )
        for x, y in points:
            lines.append(
                f'<circle cx="{scale_x(x):.1f}" cy="{scale_y(y):.1f}" r="3.5" fill="{color}"/>'
            )
        y = legend_y + offset * 18
        lines.append(
            f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 18}" y2="{y}" stroke="{color}" stroke-width="2.4"/>'
        )
        lines.append(
            f'<text x="{legend_x + 24}" y="{y + 4}" font-size="12" fill="#111827">{name}</text>'
        )
    return lines


def _write_two_tower_validation_plot(
    tower_trials: Mapping[str, Any],
    *,
    selected_epochs: int,
    k: int,
    path: Path,
) -> None:
    """写出双塔 epoch 搜索诊断图：训练 loss 与 validation 指标。"""

    epoch_trials = list(tower_trials.get("epoch_trials", []))
    selected_trial = next(
        (trial for trial in epoch_trials if int(trial["epochs"]) == selected_epochs),
        epoch_trials[0] if epoch_trials else None,
    )
    loss_points = (
        _mean_training_loss_points(selected_trial.get("training", []))
        if selected_trial
        else []
    )
    recall_points: list[tuple[float, float]] = []
    ndcg_points: list[tuple[float, float]] = []
    for trial in epoch_trials:
        epochs = float(trial["epochs"])
        recall = _primary_metric_point(trial.get("metrics"), "recall", k)
        ndcg = _primary_metric_point(trial.get("metrics"), "ndcg", k)
        if recall is not None:
            recall_points.append((epochs, recall))
        if ndcg is not None:
            ndcg_points.append((epochs, ndcg))

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="560" viewBox="0 0 980 560">',
        '<rect width="980" height="560" fill="#ffffff"/>',
        '<text x="28" y="34" font-size="20" font-weight="700">Two-Tower Validation Epoch Selection</text>',
        f'<text x="28" y="58" font-size="13" fill="#4b5563">selected_epochs={selected_epochs}, objective=primary recall@{k} then ndcg@{k}</text>',
    ]
    lines.extend(
        _svg_panel(
            title="Selected Training Loss",
            series=[("train_loss", "#2563eb", loss_points)],
            x_label="epoch",
            y_label="loss",
            left=28,
            top=86,
            width=924,
            height=210,
        )
    )
    lines.extend(
        _svg_panel(
            title="Validation Metrics by Epoch Grid",
            series=[
                (f"recall@{k}", "#16a34a", recall_points),
                (f"ndcg@{k}", "#dc2626", ndcg_points),
            ],
            x_label="trained epochs",
            y_label="metric",
            left=28,
            top=316,
            width=924,
            height=210,
        )
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_two_tower_test_plot(
    training: list[dict[str, Any]],
    metrics: Mapping[str, Mapping[str, float | int]],
    *,
    k: int,
    path: Path,
) -> None:
    """写出 test 阶段双塔训练 loss 与最终 test 指标图。"""

    loss_points = _mean_training_loss_points(training)
    recall = _primary_metric_point(metrics, "recall", k)
    ndcg = _primary_metric_point(metrics, "ndcg", k)
    metric_points = [
        (1.0, value)
        for value in [recall, ndcg]
        if value is not None
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="560" viewBox="0 0 980 560">',
        '<rect width="980" height="560" fill="#ffffff"/>',
        '<text x="28" y="34" font-size="20" font-weight="700">Two-Tower Frozen Test Diagnostics</text>',
        f'<text x="28" y="58" font-size="13" fill="#4b5563">primary recall@{k}={recall if recall is not None else "n/a"}, ndcg@{k}={ndcg if ndcg is not None else "n/a"}</text>',
    ]
    lines.extend(
        _svg_panel(
            title="Final-Train Loss",
            series=[("train_loss", "#2563eb", loss_points)],
            x_label="epoch",
            y_label="loss",
            left=28,
            top=86,
            width=924,
            height=210,
        )
    )
    lines.extend(
        _svg_panel(
            title="Frozen Test Metrics",
            series=[
                (f"recall@{k}", "#16a34a", [(1.0, recall)] if recall is not None else []),
                (f"ndcg@{k}", "#dc2626", [(1.0, ndcg)] if ndcg is not None else []),
            ],
            x_label="frozen test",
            y_label="metric",
            left=28,
            top=316,
            width=924,
            height=210,
        )
    )
    if not metric_points:
        lines.append('<text x="90" y="420" font-size="14" fill="#4b5563">No test metrics available.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _prepare_behaviors(path: Path, training_queries: pd.DataFrame) -> pd.DataFrame:
    """只保留当前训练阶段 query，兼容 final_train 使用完整行为表。"""

    behaviors = pd.read_parquet(path)
    if "query_id" in behaviors:
        # validation 选参只允许看到 train_fit 的 query，避免把验证期行为混入训练。
        ids = set(training_queries["query_id"].astype(str))
        behaviors = behaviors.loc[behaviors["query_id"].astype(str).isin(ids)].copy()
    return behaviors


def _retrieve_tower(
    model: TwoTowerModel,
    queries: pd.DataFrame,
    catalog: NewsCatalog,
    runtime: Mapping[str, Any],
    max_history_length: int,
    k: int,
    device: str,
) -> CandidateBatch:
    """分批编码双塔用户/新闻并执行带可见性约束的精确检索。"""

    # query_vectors 表示用户侧向量，编码时会截断/补齐历史到 max_history_length。
    query_vectors = encode_query_frame(
        model,
        queries,
        catalog,
        max_history_length=max_history_length,
        batch_size=int(runtime.get("query_encode_batch_size", 512)),
        device=device,
    )
    # item_vectors 与 catalog.news_ids 一一对应，后续 topK 返回的就是 catalog 索引。
    item_vectors = encode_all_items(
        model,
        batch_size=int(runtime.get("item_encode_batch_size", 4096)),
        device=device,
    )
    # 检索阶段同时传入 request_time 与 first_seen_time，屏蔽未来新闻。
    indices, scores = chunked_cosine_topk(
        query_vectors,
        item_vectors,
        k=k,
        query_times_ns=pd.to_datetime(queries["request_time"]).astype("int64").to_numpy(),
        item_first_seen_ns=catalog.first_seen_ns,
        query_batch_size=int(runtime.get("retrieval_query_batch_size", 256)),
        catalog_chunk_size=int(runtime.get("retrieval_catalog_chunk_size", 8192)),
        device=device,
    )
    return CandidateBatch(
        tuple(queries["query_id"].astype(str)), indices, scores, "two_tower"
    )


def _train_tower_seeds(
    *,
    behaviors: pd.DataFrame,
    queries: pd.DataFrame,
    catalog: NewsCatalog,
    content_vectors: np.ndarray,
    channel_config: Mapping[str, Any],
    runtime: Mapping[str, Any],
    model_dir: Path,
    k: int,
    device: str,
) -> tuple[CandidateBatch, list[dict[str, Any]]]:
    """训练所有冻结随机种子，并以固定 RRF=60 组成稳健双塔通道。"""

    # 多 seed 训练用于降低随机初始化与负采样带来的波动；每个 seed 独立产出候选。
    seed_candidates: dict[str, CandidateBatch] = {}
    seed_logs: list[dict[str, Any]] = []
    seeds = list(map(int, channel_config.get("seeds", [42])))
    epochs = int(channel_config.get("epochs", 5))
    for seed_number, seed in enumerate(seeds, start=1):
        _progress(
            f"two_tower seed {seed_number}/{len(seeds)} seed={seed} "
            f"epochs={epochs}: training"
        )
        # Dataset 负责构造正样本、曝光负样本和历史截断，模型只消费张量批次。
        dataset = TwoTowerDataset(
            behaviors,
            catalog,
            max_history_length=int(channel_config.get("max_history_length", 50)),
            exposed_negatives=int(channel_config.get("exposed_negatives", 4)),
            seed=seed,
        )
        # 内容向量作为 item 侧先验，与 ID/category/context embedding 一起进入双塔。
        model = TwoTowerModel.from_catalog(
            catalog,
            content_vectors,
            embedding_dim=int(channel_config.get("embedding_dimension", 128)),
            item_id_dim=int(channel_config.get("item_id_dimension", 64)),
            category_dim=int(channel_config.get("category_dimension", 16)),
            context_dim=int(channel_config.get("context_dimension", 8)),
        )
        checkpoint = model_dir / f"two_tower_seed_{seed}.pt"
        # 训练日志会写入 trials/training，便于回溯每个 epoch 的损失和 checkpoint。
        logs = train_two_tower(
            model,
            dataset,
            device=device,
            epochs=int(channel_config.get("epochs", 5)),
            batch_size=int(runtime.get("train_batch_size", 128)),
            gradient_accumulation_steps=int(
                runtime.get("gradient_accumulation_steps", 4)
            ),
            learning_rate=float(channel_config.get("learning_rate", 1e-3)),
            weight_decay=float(channel_config.get("weight_decay", 1e-4)),
            precision=str(runtime.get("precision", "bf16")),
            num_workers=int(runtime.get("num_workers", 0)),
            seed=seed,
            checkpoint_path=checkpoint,
            temperature=float(channel_config.get("temperature", 0.07)),
            exposed_negative_weight=float(
                channel_config.get("exposed_negative_weight", 0.5)
            ),
            progress_label=f"two_tower seed={seed}",
        )
        _progress(f"two_tower seed={seed}: retrieving candidates")
        # 训练完成后立即用同一模型生成当前阶段 query 的召回候选。
        seed_candidates[str(seed)] = _retrieve_tower(
            model,
            queries,
            catalog,
            runtime,
            int(channel_config.get("max_history_length", 50)),
            k,
            device,
        )
        seed_logs.append({"seed": seed, "checkpoint": str(checkpoint), "epochs": logs})
        del model
        if device.startswith("cuda"):
            # 多 seed 串行训练时主动释放显存，降低下一个 seed OOM 的概率。
            torch.cuda.empty_cache()

    if len(seed_candidates) == 1:
        # 单 seed 时直接作为 two_tower 通道输出，source 名称保持与多 seed 一致。
        only = next(iter(seed_candidates.values()))
        ensemble = CandidateBatch(only.query_ids, only.news_indices, only.scores, "two_tower")
    else:
        # 多 seed 不再重新训练融合模型，使用固定 RRF 做轻量、可复现的 seed ensemble。
        fused = rrf_fuse(seed_candidates, k=k, rrf_k=60)
        ensemble = CandidateBatch(fused.query_ids, fused.news_indices, fused.scores, "two_tower")
    return ensemble, seed_logs


def _fit_channels(
    *,
    config: Mapping[str, Any],
    paths: Mapping[str, Path],
    training_prefix: str,
    queries: pd.DataFrame,
    targets: pd.DataFrame | None,
    catalog: NewsCatalog,
    content_vectors: np.ndarray,
    output_dir: Path,
    tune: bool,
) -> tuple[dict[str, CandidateBatch], dict[str, Any], dict[str, Any]]:
    """训练四路通道；validation 搜索网格，test 使用传入的单点冻结配置。"""

    # 这里是四路召回通道的统一入口：
    # 1. validation 阶段会遍历配置中的候选超参并按指标选最优；
    # 2. test 阶段传入的是 frozen_config 展开的单点超参，因此循环只跑一次。
    runtime = config["runtime"]
    device = _runtime_device(runtime)
    k = int(config["evaluation"].get("candidate_k", max(config["evaluation"]["cutoffs"])))
    cutoffs = tuple(map(int, config["evaluation"]["cutoffs"]))
    objective_k = max(cutoffs)
    training_queries = pd.read_parquet(paths[f"{training_prefix}_queries"])
    # validation 的训练阶段名为 train_fit，但其资产文件沿用 train 前缀。
    asset_prefix = "train" if training_prefix == "train_fit" else training_prefix
    # behaviors/clicks/sequences 分别服务于双塔、热门和 ItemCF。
    behaviors = _prepare_behaviors(paths[f"{asset_prefix}_behaviors"], training_queries)
    clicks = pd.read_parquet(paths[f"{asset_prefix}_clicks"])
    sequences = pd.read_parquet(paths[f"{asset_prefix}_sequences"])
    # 所有基于历史热度/内容的通道都以待召回 query 的最早请求时间作为可见性截断。
    cutoff = pd.to_datetime(queries["request_time"]).min()
    channels: dict[str, CandidateBatch] = {}
    # selected 只记录最终要冻结的超参；trials 记录完整搜索轨迹。
    selected: dict[str, Any] = {}
    trials: dict[str, Any] = {}

    popular_cfg = config["channels"]["popular"]
    popular_values = popular_cfg.get("half_lives_hours", [popular_cfg.get("half_life_hours", 24)])
    popular_trials = []
    _progress(f"{training_prefix}: popular grid has {len(popular_values)} trial(s)")
    for trial_number, half_life in enumerate(popular_values, start=1):
        _progress(
            f"{training_prefix}: popular trial {trial_number}/{len(popular_values)} "
            f"half_life_hours={half_life}"
        )
        # 热门召回只依赖历史点击，并用半衰期控制近期点击权重。
        candidate = TimeDecayPopular(float(half_life)).fit(
            clicks, catalog, cutoff=cutoff
        ).retrieve(queries, k=k)
        metrics = _evaluate(candidate, targets, catalog, cutoffs) if targets is not None else None
        popular_trials.append((float(half_life), candidate, metrics))
    best_popular = max(
        popular_trials,
        key=lambda value: _objective(value[2], objective_k) if value[2] else (0, 0),
    )
    selected["popular"] = {"half_life_hours": best_popular[0]}
    channels["popular"] = best_popular[1]
    trials["popular"] = [
        {"half_life_hours": value, "metrics": metrics} for value, _, metrics in popular_trials
    ]

    item_cfg = config["channels"]["itemcf"]
    windows = item_cfg.get("cooccurrence_windows", [item_cfg.get("cooccurrence_window", 10)])
    decays = item_cfg.get("distance_decays", [item_cfg.get("distance_decay", 0.85)])
    item_trials = []
    item_total = len(windows) * len(decays)
    _progress(f"{training_prefix}: itemcf grid has {item_total} trial(s)")
    item_number = 0
    for window in windows:
        for decay in decays:
            item_number += 1
            _progress(
                f"{training_prefix}: itemcf trial {item_number}/{item_total} "
                f"cooccurrence_window={window} distance_decay={decay}"
            )
            # ItemCF 从用户阅读序列中学习共现；window 控制邻近范围，decay 控制距离衰减。
            model = ItemCF(
                cooc_window=int(window),
                distance_decay=float(decay),
                max_sequence_length=int(item_cfg.get("recent_history_length", 50)),
                max_neighbors=int(item_cfg.get("max_neighbors", 300)),
            ).fit(sequences, catalog)
            candidate = model.retrieve(queries, k=k)
            metrics = _evaluate(candidate, targets, catalog, cutoffs) if targets is not None else None
            item_trials.append((int(window), float(decay), candidate, metrics))
    best_item = max(
        item_trials,
        key=lambda value: _objective(value[3], objective_k) if value[3] else (0, 0),
    )
    selected["itemcf"] = {
        "cooccurrence_window": best_item[0],
        "distance_decay": best_item[1],
    }
    channels["itemcf"] = best_item[2]
    trials["itemcf"] = [
        {"cooccurrence_window": window, "distance_decay": decay, "metrics": metrics}
        for window, decay, _, metrics in item_trials
    ]

    content_cfg = config["channels"]["content"]
    content_trials = []
    content_decays = content_cfg.get("recency_decays", [content_cfg.get("recency_decay", 0.9)])
    _progress(f"{training_prefix}: content grid has {len(content_decays)} trial(s)")
    for trial_number, decay in enumerate(content_decays, start=1):
        _progress(
            f"{training_prefix}: content trial {trial_number}/{len(content_decays)} "
            f"recency_decay={decay}"
        )
        # 内容召回使用预先拟合的文本向量，recency_decay 用于压低较旧新闻。
        candidate = ContentRecall(
            catalog, content_vectors, recency_decay=float(decay)
        ).retrieve(
            queries,
            k=k,
            device=device,
            query_batch_size=int(runtime.get("retrieval_query_batch_size", 256)),
            catalog_chunk_size=int(runtime.get("retrieval_catalog_chunk_size", 8192)),
        )
        metrics = _evaluate(candidate, targets, catalog, cutoffs) if targets is not None else None
        content_trials.append((float(decay), candidate, metrics))
    best_content = max(
        content_trials,
        key=lambda value: _objective(value[2], objective_k) if value[2] else (0, 0),
    )
    selected["content"] = {"recency_decay": best_content[0]}
    channels["content"] = best_content[1]
    trials["content"] = [
        {"recency_decay": decay, "metrics": metrics}
        for decay, _, metrics in content_trials
    ]

    # 双塔通道成本最高，因此只支持一个很小的 epoch 网格；validation 选优后冻结到 test。
    tower_cfg = config["channels"]["two_tower"]
    raw_epoch_values = tower_cfg.get("epoch_values", [tower_cfg.get("epochs", 5)])
    if isinstance(raw_epoch_values, (int, float, str)):
        raw_epoch_values = [raw_epoch_values]
    epoch_values = list(dict.fromkeys(int(value) for value in raw_epoch_values))
    if not epoch_values or any(value <= 0 for value in epoch_values):
        raise ValueError("two_tower epoch_values must contain positive integers")
    tower_runs: list[
        tuple[int, CandidateBatch, list[dict[str, Any]], dict[str, Any] | None]
    ] = []
    _progress(f"{training_prefix}: two_tower epoch grid={epoch_values}")
    for trial_number, epochs in enumerate(epoch_values, start=1):
        _progress(
            f"{training_prefix}: two_tower epoch trial "
            f"{trial_number}/{len(epoch_values)} epochs={epochs}"
        )
        trial_cfg = dict(tower_cfg)
        trial_cfg["epochs"] = epochs
        trial_model_dir = (
            output_dir / "models" / f"two_tower_epochs_{epochs}"
            if len(epoch_values) > 1
            else output_dir / "models"
        )
        tower, tower_logs = _train_tower_seeds(
            behaviors=behaviors,
            queries=queries,
            catalog=catalog,
            content_vectors=content_vectors,
            channel_config=trial_cfg,
            runtime=runtime,
            model_dir=trial_model_dir,
            k=k,
            device=device,
        )
        metrics = _evaluate(tower, targets, catalog, cutoffs) if targets is not None else None
        tower_runs.append((epochs, tower, tower_logs, metrics))

    best_tower = max(
        tower_runs,
        key=lambda value: _objective(value[3], objective_k) if value[3] else (0, 0),
    )
    channels["two_tower"] = best_tower[1]
    selected["two_tower"] = {
        "seeds": list(map(int, config["channels"]["two_tower"].get("seeds", [42]))),
        "epochs": best_tower[0],
        "seed_ensemble_rrf_k": 60,
    }
    trials["two_tower"] = {
        "training": best_tower[2],
        "metrics": best_tower[3],
        "epoch_trials": [
            {"epochs": epochs, "training": logs, "metrics": metrics}
            for epochs, _, logs, metrics in tower_runs
        ],
    }
    return channels, selected, trials


def _content_vectors(
    config: Mapping[str, Any], catalog: NewsCatalog, output_dir: Path
) -> np.ndarray:
    """拟合确定性 TF-IDF/SVD 内容编码，并保存与目录对齐的向量。"""

    # 内容向量被 content 召回和 two_tower item 侧共同使用，统一生成可避免特征不一致。
    content = config["channels"]["content"]
    encoder = ContentEncoder(
        n_components=int(content.get("dimension", 128)),
        max_features=int(content.get("max_features", 50_000)),
        min_df=int(content.get("min_df", 2)),
        random_seed=int(content.get("random_seed", 20260618)),
    )
    vectors = encoder.fit_transform(catalog)
    output_dir.mkdir(parents=True, exist_ok=True)
    # 保存 numpy 原始矩阵，方便后续复查向量维度或复用同一批内容特征。
    np.save(output_dir / "content_vectors.npy", vectors)
    return vectors


def _environment() -> dict[str, Any]:
    """记录运行时与 GPU 信息，便于复现实验。"""

    # 环境快照和指标产物一起落盘，排查不同机器/不同 CUDA 版本的结果差异时有用。
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_bytes": (
            torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
        ),
    }


def run_validation(config_path: Path | str) -> dict[str, Any]:
    """完成四路 validation 选参、融合比较并生成冻结配置。"""

    # validation 是唯一允许搜索超参和选择融合策略的阶段。
    # 一旦 test_receipt 存在，说明最终测试已经完成，此时禁止重跑 validation 覆盖产物。
    config_path = Path(config_path).resolve()
    config = load_recall_config(config_path)
    paths = _paths(config)
    run_dir = paths["output_root"] / str(config["experiment"]["id"])
    _progress(f"validation start experiment_id={config['experiment']['id']}")
    receipt_path = run_dir / "test_receipt.json"
    if receipt_path.exists():
        raise RuntimeError("test already completed; validation artifacts are immutable")
    validation_dir = run_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    catalog = _load_catalog(paths)
    queries = pd.read_parquet(paths["validation_queries"])
    targets = pd.read_parquet(paths["validation_targets"])
    cutoffs = tuple(map(int, config["evaluation"]["cutoffs"]))
    k = int(config["evaluation"].get("candidate_k", max(cutoffs)))
    _progress(
        f"validation loaded queries={len(queries)} candidate_k={k} cutoffs={cutoffs}"
    )

    # shared_models 放跨阶段可解释的共享特征；validation/test 都会写到同一 run 目录下。
    _progress("validation fitting shared content vectors")
    vectors = _content_vectors(config, catalog, run_dir / "shared_models")
    channels, selected, trials = _fit_channels(
        config=config,
        paths=paths,
        training_prefix="train_fit",
        queries=queries,
        targets=targets,
        catalog=catalog,
        content_vectors=vectors,
        output_dir=validation_dir,
        tune=True,
    )
    # 先逐通道评估，便于判断最终融合收益来自哪个通道或是否存在单通道退化。
    channel_metrics = {
        name: _evaluate(candidate, targets, catalog, cutoffs)
        for name, candidate in channels.items()
    }
    for name, candidate in channels.items():
        # 保存每一路候选，方便离线复盘具体 query 的候选来源。
        _progress(f"validation saving channel candidates channel={name}")
        _save_candidate(candidate, catalog, validation_dir / "candidates" / f"{name}.parquet")

    fusion_trials: list[dict[str, Any]] = []
    best_rrf: tuple[tuple[float, float], int, CandidateBatch, dict[str, Any]] | None = None
    _progress("validation searching RRF fusion")
    for rrf_k in config["fusion"].get("rrf_k_values", [60]):
        _progress(f"validation RRF trial rrf_k={rrf_k}")
        # RRF 只使用名次，不依赖不同通道分数是否同尺度。
        candidate = rrf_fuse(channels, k=k, rrf_k=int(rrf_k))
        metrics = _evaluate(candidate, targets, catalog, cutoffs)
        objective = _objective(metrics, max(cutoffs))
        fusion_trials.append({"type": "rrf", "rrf_k": int(rrf_k), "metrics": metrics})
        if best_rrf is None or objective > best_rrf[0]:
            best_rrf = (objective, int(rrf_k), candidate, metrics)
    assert best_rrf is not None

    aligned_targets = _align_targets(targets, next(iter(channels.values())).query_ids)
    primary_indices = _target_sets(
        aligned_targets, catalog, "primary_relevant_news_ids"
    )
    # weighted fusion 需要直接优化通道权重，因此使用整数目标集合做高效搜索。
    _progress("validation searching weighted fusion")
    weights, _, _ = search_fusion_weights(
        channels,
        primary_indices,
        k=k,
        step=float(config["fusion"].get("weight_step", 0.25)),
    )
    # 先做分位数校准，再按权重融合，减少不同通道原始分数尺度差异的影响。
    calibrator = QuantileCalibrator.fit(channels)
    calibrated = {
        name: calibrator.transform(name, candidate) for name, candidate in channels.items()
    }
    weighted = weighted_fuse(calibrated, weights, k=k)
    weighted_metrics = _evaluate(weighted, targets, catalog, cutoffs)
    fusion_trials.append({"type": "weighted", "weights": weights, "metrics": weighted_metrics})

    if _objective(weighted_metrics, max(cutoffs)) > best_rrf[0]:
        final_candidate = weighted
        final_metrics = weighted_metrics
        selected_fusion = {
            "type": "weighted",
            "weights": weights,
            "quantile_calibrator": calibrator.to_dict(),
        }
    else:
        final_candidate = best_rrf[2]
        final_metrics = best_rrf[3]
        selected_fusion = {"type": "rrf", "rrf_k": best_rrf[1]}
    selected["fusion"] = selected_fusion

    # complementarity 衡量各通道命中的互补关系；audit/group_metrics 是质量闸门和公平性观察。
    complementarity = channel_complementarity(channels, primary_indices, k=k)
    audit = _eligibility_audit(final_candidate, queries, catalog)
    groups = _group_metrics(final_candidate, queries, targets, catalog, cutoffs)
    _save_candidate(final_candidate, catalog, validation_dir / "candidates" / "fused.parquet")
    two_tower_plot = validation_dir / "plots" / "two_tower_epoch_selection.svg"
    _write_two_tower_validation_plot(
        trials["two_tower"],
        selected_epochs=int(selected["two_tower"]["epochs"]),
        k=max(cutoffs),
        path=two_tower_plot,
    )
    # metrics.json 是 validation 的主报告；trials.json 保留完整搜索过程。
    metrics_payload = {
        "stage": "validation",
        "channel_metrics": channel_metrics,
        "fusion_trials": fusion_trials,
        "selected_parameters": selected,
        "selected_metrics": final_metrics,
        "eligibility_audit": audit,
        "plots": {"two_tower_epoch_selection": str(two_tower_plot)},
    }
    metrics_path = validation_dir / "metrics.json"
    _write_json(metrics_path, metrics_payload)
    _write_json(validation_dir / "trials.json", trials)
    _write_json(validation_dir / "complementarity.json", complementarity)
    _write_json(validation_dir / "group_metrics.json", groups)
    _write_json(run_dir / "environment.json", _environment())
    _progress(f"validation wrote metrics={metrics_path}")

    frozen_path = run_dir / "frozen_config.json"
    # frozen_config 固化 validation 选择结果和数据切分 manifest，用于授权唯一一次 test。
    freeze_validation(
        config_path,
        selected_parameters=selected,
        validation_metrics=final_metrics,
        manifest_path=paths["split_manifest"],
        output_path=frozen_path,
        extra={"validation_metrics_path": str(metrics_path)},
    )
    _progress(f"validation froze config={frozen_path}")
    return {
        "run_directory": str(run_dir),
        "frozen_config_path": str(frozen_path),
        "metrics_path": str(metrics_path),
        "channel_metrics": channel_metrics,
        "selected_parameters": selected,
        "plots": {"two_tower_epoch_selection": str(two_tower_plot)},
    }


def _config_with_frozen_parameters(
    config: dict[str, Any], selected: Mapping[str, Any]
) -> dict[str, Any]:
    """把网格缩成 validation 选中的单点，供 final_train/test 使用。"""

    # 通过 JSON round-trip 做普通深拷贝，避免修改原始 config 对象。
    copied = json.loads(json.dumps(config))
    # 下列字段从“候选列表”改成“单元素列表”，让 _fit_channels 原循环自然复用。
    copied["channels"]["popular"]["half_lives_hours"] = [
        selected["popular"]["half_life_hours"]
    ]
    copied["channels"]["itemcf"]["cooccurrence_windows"] = [
        selected["itemcf"]["cooccurrence_window"]
    ]
    copied["channels"]["itemcf"]["distance_decays"] = [
        selected["itemcf"]["distance_decay"]
    ]
    copied["channels"]["content"]["recency_decays"] = [
        selected["content"]["recency_decay"]
    ]
    copied["channels"]["two_tower"]["seeds"] = selected["two_tower"]["seeds"]
    copied["channels"]["two_tower"]["epochs"] = selected["two_tower"]["epochs"]
    copied["channels"]["two_tower"]["epoch_values"] = [
        selected["two_tower"]["epochs"]
    ]
    return copied


def run_frozen_test(
    config_path: Path | str, frozen_path: Path | str
) -> dict[str, Any]:
    """以 final_train 重训四路并只执行一次冻结 test 评估。"""

    # test 阶段不再搜索任何超参，只读取 validation 产出的 frozen_config。
    # authorize_test 会校验配置、数据切分 manifest 和 receipt，防止重复或错配测试。
    config_path = Path(config_path).resolve()
    frozen_path = Path(frozen_path).resolve()
    config = load_recall_config(config_path)
    paths = _paths(config)
    run_dir = paths["output_root"] / str(config["experiment"]["id"])
    _progress(f"test start experiment_id={config['experiment']['id']}")
    receipt_path = run_dir / "test_receipt.json"
    frozen = authorize_test(
        frozen_path,
        config_path=config_path,
        manifest_path=paths["split_manifest"],
        receipt_path=receipt_path,
    )
    selected = frozen["selected_parameters"]
    # 将冻结参数写回配置副本，使 _fit_channels 的训练代码与 validation 完全同源。
    test_config = _config_with_frozen_parameters(config, selected)
    test_dir = run_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    catalog = _load_catalog(paths)
    queries = pd.read_parquet(paths["test_queries"])
    targets = pd.read_parquet(paths["test_targets"])
    cutoffs = tuple(map(int, config["evaluation"]["cutoffs"]))
    k = int(config["evaluation"].get("candidate_k", max(cutoffs)))
    _progress(f"test loaded queries={len(queries)} candidate_k={k} cutoffs={cutoffs}")
    vectors = _content_vectors(test_config, catalog, run_dir / "shared_models")
    # final_train 使用更完整的训练数据；targets=None 表示本阶段训练召回时不做选参评估。
    channels, _, training = _fit_channels(
        config=test_config,
        paths=paths,
        training_prefix="final_train",
        queries=queries,
        targets=None,
        catalog=catalog,
        content_vectors=vectors,
        output_dir=test_dir,
        tune=False,
    )

    fusion = selected["fusion"]
    if fusion["type"] == "rrf":
        _progress(f"test applying frozen RRF fusion rrf_k={fusion['rrf_k']}")
        # RRF 融合只需要冻结 rrf_k。
        final_candidate = rrf_fuse(channels, k=k, rrf_k=int(fusion["rrf_k"]))
    elif fusion["type"] == "weighted":
        _progress("test applying frozen weighted fusion")
        # 加权融合必须复用 validation 拟合的分位数校准器和通道权重。
        calibrator = QuantileCalibrator.from_dict(fusion["quantile_calibrator"])
        calibrated = {
            name: calibrator.transform(name, candidate)
            for name, candidate in channels.items()
        }
        final_candidate = weighted_fuse(calibrated, fusion["weights"], k=k)
    else:
        raise ValueError(f"unknown frozen fusion type: {fusion['type']}")

    # 到这里才读取 test targets 做最终评估，保持“先固定模型与融合，再看测试标签”的流程。
    channel_metrics = {
        name: _evaluate(candidate, targets, catalog, cutoffs)
        for name, candidate in channels.items()
    }
    final_metrics = _evaluate(final_candidate, targets, catalog, cutoffs)
    aligned_targets = _align_targets(targets, final_candidate.query_ids)
    primary_indices = _target_sets(
        aligned_targets, catalog, "primary_relevant_news_ids"
    )
    # test metrics.json 直接展开 final_metrics，便于下游脚本按 primary/novel_only 读取。
    metrics_payload = {
        "stage": "test",
        "frozen_config_sha256": frozen.get("config_sha256"),
        "channel_metrics": channel_metrics,
        "fusion": fusion,
        **final_metrics,
        "eligibility_audit": _eligibility_audit(final_candidate, queries, catalog),
        "complementarity": channel_complementarity(channels, primary_indices, k=k),
    }
    metrics_path = test_dir / "metrics.json"
    two_tower_plot = test_dir / "plots" / "two_tower_training.svg"
    _write_two_tower_test_plot(
        training["two_tower"]["training"],
        final_metrics,
        k=max(cutoffs),
        path=two_tower_plot,
    )
    metrics_payload["plots"] = {"two_tower_training": str(two_tower_plot)}
    # training.json 记录 final_train 阶段的训练轨迹，与 validation trials 分开保存。
    _write_json(metrics_path, metrics_payload)
    _write_json(test_dir / "training.json", training)
    _write_json(
        test_dir / "group_metrics.json",
        _group_metrics(final_candidate, queries, targets, catalog, cutoffs),
    )
    for name, candidate in channels.items():
        # 与 validation 一样保存逐通道候选，支持测试集错误分析。
        _save_candidate(candidate, catalog, test_dir / "candidates" / f"{name}.parquet")
    final_path = test_dir / "candidates" / "fused.parquet"
    _save_candidate(final_candidate, catalog, final_path)
    # receipt 是 test 已执行的审计凭证，后续 validation/test 都会用它保护产物不可变。
    write_test_receipt(
        frozen_path,
        metrics_path=metrics_path,
        receipt_path=receipt_path,
        artifacts={"fused_candidates": str(final_path)},
    )
    _progress(f"test wrote metrics={metrics_path}")
    _progress(f"test wrote receipt={receipt_path}")
    return {
        "run_directory": str(run_dir),
        "metrics_path": str(metrics_path),
        "receipt_path": str(receipt_path),
        "plots": {"two_tower_training": str(two_tower_plot)},
    }


def main() -> None:
    # CLI 只负责参数解析和分发；核心逻辑保持在可被测试/导入的函数里。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--frozen", type=Path)
    arguments = parser.parse_args()
    if arguments.stage == "validation":
        result = run_validation(arguments.config)
    else:
        # test 必须显式传入 validation 产出的 frozen_config，避免误用当前配置直接测试。
        if arguments.frozen is None:
            parser.error("--frozen is required for test stage")
        result = run_frozen_test(arguments.config, arguments.frozen)
    # 输出 JSON 便于 shell、CI 或上层编排脚本直接解析产物路径。
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
