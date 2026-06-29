"""确定性 Parquet 写入和 train/dev 目录合并测试。"""

from pathlib import Path

import pandas as pd
import pytest

from v2.data.scripts.mind_raw import EmbeddingRecord, NewsRecord
from v2.data.scripts.recall_artifacts import (
    CatalogConflictError,
    merge_embedding_records,
    merge_news_records,
    sha256_file,
    write_parquet_atomic,
    write_parquet_batches_atomic,
)


def news(news_id, title, split):
    """构造用于目录合并测试的最小新闻记录。"""

    return NewsRecord(
        news_id=news_id,
        category="news",
        subcategory="local",
        title=title,
        abstract="abstract",
        url="https://example.test",
        title_entities=(),
        abstract_entities=(),
        abstract_missing=False,
        source_split=split,
        source_row=1,
    )


def test_write_parquet_atomic_sorts_and_round_trips_list_columns(tmp_path):
    """原子写入应稳定排序、保留列表列并清理临时文件。"""

    frame = pd.DataFrame(
        [
            {"query_id": "q2", "items": ["N2", "N3"]},
            {"query_id": "q1", "items": ["N1"]},
        ]
    )
    path = tmp_path / "nested" / "queries.parquet"

    metadata = write_parquet_atomic(
        frame, path, sort_by=["query_id"], compression="zstd"
    )
    restored = pd.read_parquet(path)

    assert restored["query_id"].tolist() == ["q1", "q2"]
    assert restored["items"].map(list).tolist() == [["N1"], ["N2", "N3"]]
    assert metadata["sha256"] == sha256_file(path)
    assert metadata["rows"] == 2
    assert not Path(str(path) + ".tmp").exists()


def test_write_parquet_batches_atomic_streams_multiple_batches(tmp_path):
    """多个批次应按输入顺序写入同一文件并汇总正确行数。"""

    path = tmp_path / "candidates.parquet"
    batches = [
        pd.DataFrame([{"query_id": "q1", "position": 0}]),
        pd.DataFrame(
            [
                {"query_id": "q2", "position": 0},
                {"query_id": "q2", "position": 1},
            ]
        ),
    ]

    metadata = write_parquet_batches_atomic(batches, path, compression="zstd")
    restored = pd.read_parquet(path)

    assert restored.to_dict("records") == [
        {"query_id": "q1", "position": 0},
        {"query_id": "q2", "position": 0},
        {"query_id": "q2", "position": 1},
    ]
    assert metadata["rows"] == 3
    assert metadata["sha256"] == sha256_file(path)


def test_merge_news_records_tracks_splits_for_identical_rows():
    """train/dev 内容一致的新闻应合并并保留两个来源。"""

    frame = merge_news_records([news("N1", "same", "train"), news("N1", "same", "dev")])

    assert len(frame) == 1
    assert frame.iloc[0]["news_id"] == "N1"
    assert list(frame.iloc[0]["source_splits"]) == ["dev", "train"]


def test_merge_news_records_rejects_content_conflict():
    """同一 news_id 的内容冲突必须显式失败。"""

    with pytest.raises(CatalogConflictError, match="N1"):
        merge_news_records([news("N1", "train title", "train"), news("N1", "dev title", "dev")])


def test_merge_embedding_records_tracks_sources_and_rejects_vector_conflict():
    """相同向量可合并，不同向量不得静默覆盖。"""

    same = [
        EmbeddingRecord("Q1", (0.1, 0.2), False, "train", 1),
        EmbeddingRecord("Q1", (0.1, 0.2), False, "dev", 2),
    ]
    frame = merge_embedding_records(same, "entity_id")

    assert len(frame) == 1
    assert list(frame.iloc[0]["embedding"]) == pytest.approx([0.1, 0.2])
    assert list(frame.iloc[0]["source_splits"]) == ["dev", "train"]

    conflict = same + [EmbeddingRecord("Q1", (9.0, 0.2), False, "dev", 3)]
    with pytest.raises(CatalogConflictError, match="Q1"):
        merge_embedding_records(conflict, "entity_id")
