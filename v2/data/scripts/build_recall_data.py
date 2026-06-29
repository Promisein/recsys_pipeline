"""构建确定、可追溯的 MIND-small 召回数据产物。

入口负责串联配置校验、流式行为解析、时间切分、用户序列、新闻目录和 manifest。
大规模行为与曝光明细采用批量 Parquet 写入，目录类小表则在内存中合并和排序。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime
import json
from pathlib import Path
import platform
from typing import Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .mind_raw import BehaviorRecord, iter_behaviors, iter_embeddings, iter_news
from .recall_artifacts import (
    merge_embedding_records,
    merge_news_records,
    sha256_file,
    write_parquet_atomic,
)
from .recall_transforms import (
    assign_train_stage,
    build_click_events,
    build_query_rows,
    build_target_rows,
)


class _BatchSink:
    """将字典行按固定批次追加到一个原子发布的 Parquet 文件。"""

    def __init__(self, path: Path, compression: str, batch_size: int = 50_000):
        """初始化输出路径、压缩算法和内存批次上限。"""

        self.path = path
        self.compression = compression
        self.batch_size = batch_size
        self.buffer: list[dict] = []
        self.writer = None
        self.temporary = path.with_name(path.name + ".tmp")
        self.rows = 0
        self.columns = None
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.temporary.exists():
            self.temporary.unlink()

    def append(self, row: dict) -> None:
        """缓存一行；达到批次上限时立即刷盘。"""

        self.buffer.append(row)
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        """把当前内存批次写入临时 Parquet 文件。"""

        if not self.buffer:
            return
        frame = pd.DataFrame.from_records(self.buffer)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            # 第一批锁定 schema 和列顺序，保证后续 row group 结构一致。
            self.writer = pq.ParquetWriter(
                self.temporary,
                table.schema,
                compression=self.compression,
            )
            self.columns = list(frame.columns)
        elif table.schema != self.writer.schema:
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)
        self.rows += len(frame)
        self.buffer.clear()

    def close(self) -> dict:
        """刷盘并原子发布正式文件，返回可写入 manifest 的元数据。"""

        self.flush()
        if self.writer is None:
            raise ValueError(f"no rows written to {self.path}")
        self.writer.close()
        self.writer = None
        self.temporary.replace(self.path)
        return {
            "path": self.path.as_posix(),
            "rows": self.rows,
            "bytes": self.path.stat().st_size,
            "sha256": sha256_file(self.path),
            "columns": self.columns,
        }


def _load_config(config_path: Path) -> dict:
    """读取数据配置并校验流水线依赖的必需分区与时间字段。"""

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for key in ("dataset", "paths", "split", "output", "policies"):
        if key not in config:
            raise ValueError(f"missing config section: {key}")
    for key in (
        "validation_date",
        "test_date",
        "validation_model_cutoff",
        "test_model_cutoff",
    ):
        if key not in config["split"]:
            raise ValueError(f"missing split config: {key}")
    if not config["policies"].get("raw_is_immutable"):
        raise ValueError("raw_is_immutable must be true")
    return config


def _resolve(root: Path, value: str) -> Path:
    """将配置路径约束在项目根目录内，阻止意外越界读写。"""

    path = (root / value).resolve()
    if root.resolve() not in (path, *path.parents):
        raise ValueError(f"configured path escapes project root: {value}")
    return path


def _relative_metadata(metadata: dict, root: Path) -> dict:
    """把产物绝对路径转换为可跨机器复现的项目相对路径。"""

    result = dict(metadata)
    result["path"] = Path(metadata["path"]).resolve().relative_to(root.resolve()).as_posix()
    return result


def _behavior_row(record: BehaviorRecord) -> dict:
    """把强类型行为记录转换为请求级中间表行。"""

    positives = [item.news_id for item in record.candidates if item.label == 1]
    negatives = [item.news_id for item in record.candidates if item.label == 0]
    return {
        "query_id": f"{record.source_split}:{record.impression_id}",
        "impression_id": record.impression_id,
        "user_id": record.user_id,
        "request_time": record.request_time,
        "raw_time": record.raw_time,
        "history_news_ids": list(record.history_news_ids),
        "history_length": len(record.history_news_ids),
        "positive_news_ids": positives,
        "negative_news_ids": negatives,
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "source_split": record.source_split,
        "source_row": record.source_row,
    }


def _candidate_rows(record: BehaviorRecord) -> Iterable[dict]:
    """将一次请求流式展开为逐候选曝光明细。"""

    query_id = f"{record.source_split}:{record.impression_id}"
    for item in record.candidates:
        yield {
            "query_id": query_id,
            "impression_id": record.impression_id,
            "user_id": record.user_id,
            "request_time": record.request_time,
            "news_id": item.news_id,
            "label": item.label,
            "position": item.position,
            "source_split": record.source_split,
            "source_row": record.source_row,
        }


def _observe_availability(evidence: dict, record: BehaviorRecord) -> None:
    """用当前请求更新新闻最早可见时间证据。"""

    def observe(news_id: str, source: str) -> None:
        """保留时间更早、同一时刻来源更保守的证据。"""

        # history 优先表示新闻可能早在观测窗口之前就已存在。
        priority = 0 if source == "history" else 1
        candidate = (record.request_time, priority, source)
        current = evidence.get(news_id)
        if current is None or candidate[:2] < current[:2]:
            evidence[news_id] = candidate

    for news_id in record.history_news_ids:
        observe(news_id, "history")
    for item in record.candidates:
        observe(item.news_id, "impression")


def _update_sequence_state(states: dict, record: BehaviorRecord) -> None:
    """增量维护用户的最早 history 前缀和全部点击事件。"""

    key = (record.request_time, record.source_row)
    state = states.get(record.user_id)
    if state is None:
        state = {
            "earliest_key": key,
            "prefix": list(record.history_news_ids),
            "clicks": [],
            "first_request_time": record.request_time,
            "last_request_time": record.request_time,
        }
        states[record.user_id] = state
    elif key < state["earliest_key"]:
        # 不假设原始文件按时间排序，遇到更早请求时替换序列前缀。
        state["earliest_key"] = key
        state["prefix"] = list(record.history_news_ids)
        state["first_request_time"] = record.request_time
    state["last_request_time"] = max(state["last_request_time"], record.request_time)
    for item in record.candidates:
        if item.label == 1:
            state["clicks"].append(
                (record.request_time, record.source_row, item.position, item.news_id)
            )


def _sequence_frame(states: dict, stage: str, cutoff: datetime) -> pd.DataFrame:
    """把用户增量状态转换为按时间稳定排序的序列表。"""

    rows = []
    for user_id, state in states.items():
        clicks = [value[3] for value in sorted(state["clicks"])]
        prefix = state["prefix"]
        sequence = prefix + clicks
        rows.append(
            {
                "user_id": user_id,
                "stage": stage,
                "cutoff_time": cutoff,
                "news_ids": sequence,
                "sequence_length": len(sequence),
                "prefix_length": len(prefix),
                "observed_click_count": len(clicks),
                "left_censored": bool(prefix),
                "first_request_time": state["first_request_time"],
                "last_request_time": state["last_request_time"],
            }
        )
    return pd.DataFrame(rows)


def _news_entities_frame(news_frame: pd.DataFrame) -> pd.DataFrame:
    """把合并新闻表中的嵌套实体展开为召回可用的实体明细。"""

    rows = []
    for record in news_frame.to_dict("records"):
        for source_field in ("title", "abstract"):
            for position, entity in enumerate(record[f"{source_field}_entities"]):
                rows.append(
                    {
                        "news_id": record["news_id"],
                        "source_field": source_field,
                        "entity_position": position,
                        "label": entity["label"],
                        "entity_type": entity["entity_type"],
                        "wikidata_id": entity["wikidata_id"],
                        "confidence": entity["confidence"],
                        "occurrence_offsets": entity["occurrence_offsets"],
                        "surface_forms": entity["surface_forms"],
                        "source_splits": record["source_splits"],
                    }
                )
    columns = [
        "news_id",
        "source_field",
        "entity_position",
        "label",
        "entity_type",
        "wikidata_id",
        "confidence",
        "occurrence_offsets",
        "surface_forms",
        "source_splits",
    ]
    return pd.DataFrame(rows, columns=columns)


def _write_json_atomic(value: dict, path: Path) -> None:
    """以 UTF-8、稳定键顺序原子写入 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_pipeline(config_path: Path, project_root: Path | None = None) -> dict:
    """执行完整 MIND-small 召回数据构建。

    Args:
        config_path: 数据路径、时间边界和评估策略配置文件。
        project_root: 项目根目录；测试可传入临时目录，生产默认从配置位置推断。

    Returns:
        包含阶段统计、目录规模、运行环境和全部产物身份的 manifest 字典。

    Raises:
        ValueError: 配置矛盾或行为时间超出约定切分。
        FileNotFoundError: 原始数据 manifest 不存在。
    """

    # 第一阶段：加载配置、解析边界并验证日期与模型 cutoff 一致。
    config_path = Path(config_path).resolve()
    root = Path(project_root).resolve() if project_root else config_path.parents[2]
    config = _load_config(config_path)
    paths = {key: _resolve(root, value) for key, value in config["paths"].items()}
    compression = config["output"]["parquet_compression"]
    validation_date = date.fromisoformat(config["split"]["validation_date"])
    test_date = date.fromisoformat(config["split"]["test_date"])
    validation_cutoff = datetime.fromisoformat(
        config["split"]["validation_model_cutoff"]
    )
    test_cutoff = datetime.fromisoformat(config["split"]["test_model_cutoff"])
    if not validation_cutoff.date() == validation_date:
        raise ValueError("validation cutoff and validation date disagree")
    if not test_cutoff.date() == test_date:
        raise ValueError("test cutoff and test date disagree")

    raw_manifest = paths["raw_manifest"]
    if not raw_manifest.is_file():
        raise FileNotFoundError(raw_manifest)
    raw_manifest_sha = sha256_file(raw_manifest)
    config_sha = sha256_file(config_path)

    # 第二阶段：创建中间层、切分层、召回层和目录层输出位置。
    interim = paths["interim_dir"]
    processed = paths["processed_dir"]
    split_dir = processed / "splits"
    recall_dir = processed / "recall"
    catalog_dir = processed / "catalogs"

    # 大表共享流式 sink，避免约 900 万候选曝光一次性驻留内存。
    artifacts: dict[str, dict] = {}
    sinks = {
        "behaviors_train": _BatchSink(interim / "behaviors_train.parquet", compression),
        "behaviors_dev": _BatchSink(interim / "behaviors_dev.parquet", compression),
        "candidates_train": _BatchSink(
            interim / "impression_candidates_train.parquet", compression
        ),
        "candidates_dev": _BatchSink(
            interim / "impression_candidates_dev.parquet", compression
        ),
        "train_fit_queries": _BatchSink(split_dir / "train_fit_queries.parquet", compression),
        "validation_queries": _BatchSink(split_dir / "validation_queries.parquet", compression),
        "final_train_queries": _BatchSink(split_dir / "final_train_queries.parquet", compression),
        "test_queries": _BatchSink(split_dir / "test_queries.parquet", compression),
        "train_clicks": _BatchSink(recall_dir / "train_click_events.parquet", compression),
        "final_train_clicks": _BatchSink(
            recall_dir / "final_train_click_events.parquet", compression
        ),
        "validation_targets": _BatchSink(recall_dir / "validation_targets.parquet", compression),
        "test_targets": _BatchSink(recall_dir / "test_targets.parquet", compression),
    }
    stage_stats = {
        stage: {
            "queries": 0,
            "positive_targets": 0,
            "multi_positive_queries": 0,
            "cold_id_query_rows": 0,
            "empty_history_queries": 0,
            "repeated_history_targets": 0,
            "novel_excluded_queries": 0,
        }
        for stage in ("train_fit", "validation", "final_train", "test")
    }
    availability: dict = {}
    train_sequence_states: dict = {}
    final_sequence_states: dict = {}
    train_behavior_path = paths["train_dir"] / "behaviors.tsv"
    train_users: set[str] = set()
    train_fit_users: set[str] = set()

    # 第三阶段：预扫描建立完整用户集合，冷启动统计不依赖文件原始行顺序。
    for record in iter_behaviors(train_behavior_path, "train"):
        train_users.add(record.user_id)
        if assign_train_stage(record.request_time, validation_date) == "train_fit":
            train_fit_users.add(record.user_id)

    # 第四阶段：扫描官方 train，同时生成 train_fit/validation/final_train 三套口径。
    for record in iter_behaviors(train_behavior_path, "train"):
        stage = assign_train_stage(record.request_time, validation_date)
        if stage == "validation" and record.request_time.date() != validation_date:
            raise ValueError(f"train behavior after validation date: {record.request_time}")
        sinks["behaviors_train"].append(_behavior_row(record))
        for row in _candidate_rows(record):
            sinks["candidates_train"].append(row)
        _observe_availability(availability, record)

        # final_train 包含官方 train 的全部日期，供参数确定后的最终模型训练。
        final_query = build_query_rows([record], "final_train")[0]
        sinks["final_train_queries"].append(final_query)
        final_clicks = build_click_events([record], "final_train")
        for row in final_clicks:
            sinks["final_train_clicks"].append(row)
        _update_sequence_state(final_sequence_states, record)
        final_targets = final_query["relevant_news_count"]
        stage_stats["final_train"]["queries"] += 1
        stage_stats["final_train"]["positive_targets"] += final_targets
        stage_stats["final_train"]["multi_positive_queries"] += final_targets > 1
        stage_stats["final_train"]["empty_history_queries"] += not record.history_news_ids

        query = build_query_rows([record], stage)[0]
        sinks[f"{stage}_queries"].append(query)
        positive_count = query["relevant_news_count"]
        stage_stats[stage]["queries"] += 1
        stage_stats[stage]["positive_targets"] += positive_count
        stage_stats[stage]["multi_positive_queries"] += positive_count > 1
        stage_stats[stage]["empty_history_queries"] += not record.history_news_ids
        if stage == "train_fit":
            for row in build_click_events([record], "train_fit"):
                sinks["train_clicks"].append(row)
            _update_sequence_state(train_sequence_states, record)
        else:
            # 验证冷启动必须相对 train_fit 用户集合判断，不能偷看验证日用户。
            stage_stats[stage]["cold_id_query_rows"] += (
                record.user_id not in train_fit_users
            )
            target = build_target_rows([record], "validation")[0]
            sinks["validation_targets"].append(target)
            stage_stats[stage]["repeated_history_targets"] += target[
                "repeated_history_target_count"
            ]
            stage_stats[stage]["novel_excluded_queries"] += target[
                "novel_excluded_query"
            ]

    # 第五阶段：官方 dev 锁定为最终 test，只允许约定的 2019-11-15 数据。
    dev_behavior_path = paths["dev_dir"] / "behaviors.tsv"
    for record in iter_behaviors(dev_behavior_path, "dev"):
        if record.request_time.date() != test_date:
            raise ValueError(f"dev behavior outside test date: {record.request_time}")
        sinks["behaviors_dev"].append(_behavior_row(record))
        for row in _candidate_rows(record):
            sinks["candidates_dev"].append(row)
        _observe_availability(availability, record)
        query = build_query_rows([record], "test")[0]
        target = build_target_rows([record], "test")[0]
        sinks["test_queries"].append(query)
        sinks["test_targets"].append(target)
        positive_count = query["relevant_news_count"]
        stage_stats["test"]["queries"] += 1
        stage_stats["test"]["positive_targets"] += positive_count
        stage_stats["test"]["multi_positive_queries"] += positive_count > 1
        # 测试冷启动相对完整 final_train 用户集合判断。
        stage_stats["test"]["cold_id_query_rows"] += record.user_id not in train_users
        stage_stats["test"]["empty_history_queries"] += not record.history_news_ids
        stage_stats["test"]["repeated_history_targets"] += target[
            "repeated_history_target_count"
        ]
        stage_stats["test"]["novel_excluded_queries"] += target[
            "novel_excluded_query"
        ]

    # 关闭 sink 才会把临时文件原子替换为正式产物。
    for name, sink in sinks.items():
        artifacts[name] = _relative_metadata(sink.close(), root)

    # 第六阶段：在验证和测试 cutoff 前分别冻结两版用户序列。
    sequence_outputs = (
        (
            "user_sequences_train",
            _sequence_frame(train_sequence_states, "train_fit", validation_cutoff),
            recall_dir / "user_sequences_train.parquet",
        ),
        (
            "user_sequences_final",
            _sequence_frame(final_sequence_states, "final_train", test_cutoff),
            recall_dir / "user_sequences_final.parquet",
        ),
    )
    for name, frame, output_path in sequence_outputs:
        artifacts[name] = _relative_metadata(
            write_parquet_atomic(
                frame,
                output_path,
                sort_by=["user_id"],
                compression=compression,
            ),
            root,
        )

    # 新闻发布时间缺失，使用首次行为证据作为可进入全库召回的时间代理。
    availability_frame = pd.DataFrame(
        [
            {
                "news_id": news_id,
                "first_seen_time": value[0],
                "first_seen_source": value[2],
                "left_censored": value[2] == "history",
            }
            for news_id, value in sorted(availability.items())
        ]
    )
    artifacts["news_availability"] = _relative_metadata(
        write_parquet_atomic(
            availability_frame,
            recall_dir / "news_availability.parquet",
            sort_by=["news_id"],
            compression=compression,
        ),
        root,
    )

    # 第七阶段：合并 train/dev 新闻、实体和 embedding，冲突时立即失败。
    news_records = list(iter_news(paths["train_dir"] / "news.tsv", "train"))
    news_records.extend(iter_news(paths["dev_dir"] / "news.tsv", "dev"))
    news_frame = merge_news_records(news_records)
    news_entities_frame = _news_entities_frame(news_frame)
    entity_records = list(
        iter_embeddings(paths["train_dir"] / "entity_embedding.vec", "train")
    )
    entity_records.extend(
        iter_embeddings(paths["dev_dir"] / "entity_embedding.vec", "dev")
    )
    relation_records = list(
        iter_embeddings(paths["train_dir"] / "relation_embedding.vec", "train")
    )
    relation_records.extend(
        iter_embeddings(paths["dev_dir"] / "relation_embedding.vec", "dev")
    )
    entity_frame = merge_embedding_records(entity_records, "entity_id")
    relation_frame = merge_embedding_records(relation_records, "relation_id")

    # interim 保留规范化结果，catalogs 提供下游召回模块的稳定目录入口。
    catalog_frames = {
        "news": (news_frame, ["news_id"]),
        "news_entities": (
            news_entities_frame,
            ["news_id", "source_field", "entity_position"],
        ),
        "entity_embeddings": (entity_frame, ["entity_id"]),
        "relation_embeddings": (relation_frame, ["relation_id"]),
    }
    for name, (frame, sort_by) in catalog_frames.items():
        for prefix, destination in (
            ("interim", interim / f"{name}.parquet"),
            ("catalog", catalog_dir / f"{name}.parquet"),
        ):
            artifacts[f"{prefix}_{name}"] = _relative_metadata(
                write_parquet_atomic(
                    frame,
                    destination,
                    sort_by=sort_by,
                    compression=compression,
                ),
                root,
            )

    # 第八阶段：manifest 绑定输入、配置、统计、运行库版本及每个产物 SHA256。
    manifest = {
        "dataset": config["dataset"],
        "raw_manifest": {
            "path": raw_manifest.relative_to(root).as_posix(),
            "sha256": raw_manifest_sha,
        },
        "config": {
            "path": config_path.relative_to(root).as_posix(),
            "sha256": config_sha,
            "random_seed": config["output"]["random_seed"],
        },
        "boundaries": config["split"],
        "policies": config["policies"],
        "stages": stage_stats,
        "catalog": {
            "unique_news": len(news_frame),
            "unique_entities": len(entity_frame),
            "unique_relations": len(relation_frame),
            "availability_news": len(availability_frame),
        },
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
        "artifacts": artifacts,
    }
    manifest_path = split_dir / "split_manifest.json"
    _write_json_atomic(manifest, manifest_path)
    return manifest


def main() -> None:
    """解析命令行参数，执行构建并打印阶段级统计。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("v2/config/data.yaml"),
        help="Path to the v2 data YAML configuration.",
    )
    args = parser.parse_args()
    manifest = build_pipeline(args.config)
    print(json.dumps(manifest["stages"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
