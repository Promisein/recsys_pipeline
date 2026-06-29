"""确定性目录合并、Parquet 写入和产物身份计算工具。"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .mind_raw import EmbeddingRecord, NewsRecord


class CatalogConflictError(ValueError):
    """同一目录 ID 在 train/dev 中出现不兼容内容时抛出的异常。"""


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA256，避免把大文件整体读入内存。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet_atomic(
    frame: pd.DataFrame,
    path: Path,
    *,
    sort_by: list[str],
    compression: str,
) -> dict:
    """稳定排序后原子写入单个 DataFrame，并返回产物元数据。

    先写同目录临时文件，再通过文件替换发布，防止中断时留下半成品。
    mergesort 是稳定排序，输入相同即可获得可复现的行顺序。
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values(sort_by, kind="mergesort").reset_index(drop=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        ordered.to_parquet(
            temporary,
            engine="pyarrow",
            compression=compression,
            index=False,
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.as_posix(),
        "rows": len(ordered),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "columns": list(ordered.columns),
    }


def write_parquet_batches_atomic(
    batches: Iterable[pd.DataFrame],
    path: Path,
    *,
    compression: str,
) -> dict:
    """把多个非空 DataFrame 批次流式写入同一 Parquet 文件。

    第一批确定文件 schema，后续批次显式转换到相同 schema；该方式用于控制
    大规模曝光明细的峰值内存，并保留原子发布语义。
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    writer = None
    row_count = 0
    columns = None
    try:
        for frame in batches:
            if frame.empty:
                continue
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary,
                    table.schema,
                    compression=compression,
                )
                columns = list(frame.columns)
            elif table.schema != writer.schema:
                table = table.cast(writer.schema)
            writer.write_table(table)
            row_count += len(frame)
        if writer is None:
            raise ValueError(f"no non-empty batches supplied for {path}")
        writer.close()
        writer = None
        temporary.replace(path)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.as_posix(),
        "rows": row_count,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "columns": columns,
    }


def _entity_dict(entity) -> dict:
    """将不可变实体记录转换成 PyArrow 可序列化的嵌套字典。"""

    value = asdict(entity)
    value["occurrence_offsets"] = list(value["occurrence_offsets"])
    value["surface_forms"] = list(value["surface_forms"])
    return value


def merge_news_records(records: Iterable[NewsRecord]) -> pd.DataFrame:
    """按 news_id 合并 train/dev 新闻，并记录全部来源。

    同一 ID 的内容字段必须完全一致；发生冲突时拒绝选择任意一侧，避免目录内容
    因输入顺序不同而变化。
    """

    grouped: dict[str, dict] = {}
    for record in records:
        comparable = (
            record.category,
            record.subcategory,
            record.title,
            record.abstract,
            record.url,
            record.title_entities,
            record.abstract_entities,
        )
        existing = grouped.get(record.news_id)
        if existing is not None:
            if existing["comparable"] != comparable:
                raise CatalogConflictError(
                    f"conflicting content for news ID {record.news_id}"
                )
            existing["source_splits"].add(record.source_split)
            existing["source_rows"].append(record.source_row)
            continue
        grouped[record.news_id] = {
            "comparable": comparable,
            "news_id": record.news_id,
            "category": record.category,
            "subcategory": record.subcategory,
            "title": record.title,
            "abstract": record.abstract,
            "abstract_missing": record.abstract_missing,
            "url": record.url,
            "title_entities": [_entity_dict(v) for v in record.title_entities],
            "abstract_entities": [_entity_dict(v) for v in record.abstract_entities],
            "source_splits": {record.source_split},
            "source_rows": [record.source_row],
        }
    rows = []
    for value in grouped.values():
        value = dict(value)
        value.pop("comparable")
        value["source_splits"] = sorted(value["source_splits"])
        value["source_rows"] = sorted(value["source_rows"])
        rows.append(value)
    return pd.DataFrame(rows).sort_values("news_id", kind="mergesort").reset_index(drop=True)


def expand_news_entities(records: Iterable[NewsRecord]) -> pd.DataFrame:
    """把新闻中的标题/摘要实体数组展开成逐实体明细表。"""

    rows = []
    for record in records:
        for source_field, entities in (
            ("title", record.title_entities),
            ("abstract", record.abstract_entities),
        ):
            for entity_position, entity in enumerate(entities):
                rows.append(
                    {
                        "news_id": record.news_id,
                        "source_field": source_field,
                        "entity_position": entity_position,
                        "label": entity.label,
                        "entity_type": entity.entity_type,
                        "wikidata_id": entity.wikidata_id,
                        "confidence": entity.confidence,
                        "occurrence_offsets": list(entity.occurrence_offsets),
                        "surface_forms": list(entity.surface_forms),
                        "source_split": record.source_split,
                        "source_row": record.source_row,
                    }
                )
    return pd.DataFrame(rows)


def merge_embedding_records(
    records: Iterable[EmbeddingRecord], id_column: str
) -> pd.DataFrame:
    """按 embedding ID 合并向量，验证重复 ID 的向量完全相同。"""

    grouped: dict[str, dict] = {}
    for record in records:
        vector = np.asarray(record.vector, dtype=np.float32)
        existing = grouped.get(record.embedding_id)
        if existing is not None:
            if not np.array_equal(existing["embedding"], vector):
                raise CatalogConflictError(
                    f"conflicting vector for embedding ID {record.embedding_id}"
                )
            existing["source_splits"].add(record.source_split)
            existing["source_rows"].append(record.source_row)
            existing["had_trailing_tab"] = (
                existing["had_trailing_tab"] or record.had_trailing_tab
            )
            continue
        grouped[record.embedding_id] = {
            id_column: record.embedding_id,
            "embedding": vector,
            "embedding_dimension": len(vector),
            "had_trailing_tab": record.had_trailing_tab,
            "source_splits": {record.source_split},
            "source_rows": [record.source_row],
        }
    rows = []
    for value in grouped.values():
        value = dict(value)
        value["embedding"] = value["embedding"].tolist()
        value["source_splits"] = sorted(value["source_splits"])
        value["source_rows"] = sorted(value["source_rows"])
        rows.append(value)
    return pd.DataFrame(rows).sort_values(id_column, kind="mergesort").reset_index(drop=True)
