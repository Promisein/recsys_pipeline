"""召回数据流水线的最小端到端契约测试。"""

import json
from pathlib import Path

import pandas as pd
import yaml

from v2.data.scripts.build_recall_data import build_pipeline


def write_fixture(root: Path) -> Path:
    """在临时目录创建覆盖切分边界的最小 MIND-small 数据。

    fixture 特意包含验证集多正样本、验证冷启动用户 U3 和测试冷启动用户 U2，
    以一个小样本同时验证时间切分、多正样本和两种冷启动基准。
    """

    raw = root / "v2" / "data" / "raw"
    train = raw / "MINDsmall_train"
    dev = raw / "MINDsmall_dev"
    train.mkdir(parents=True)
    dev.mkdir(parents=True)

    news_rows = [
        f"N{i}\tnews\tlocal\tTitle {i}\tAbstract {i}\thttps://example.test/{i}\t[]\t[]"
        for i in range(5)
    ]
    (train / "news.tsv").write_text("\n".join(news_rows) + "\n", encoding="utf-8")
    (dev / "news.tsv").write_text("\n".join(news_rows) + "\n", encoding="utf-8")

    (train / "behaviors.tsv").write_text(
        "1\tU1\t11/13/2019 8:00:00 AM\tN0\tN1-1 N2-0\n"
        "2\tU3\t11/14/2019 8:00:00 AM\tN0 N1\tN2-1 N3-1\n",
        encoding="utf-8",
    )
    (dev / "behaviors.tsv").write_text(
        "1\tU2\t11/15/2019 8:00:00 AM\tN0\tN4-1 N2-0\n",
        encoding="utf-8",
    )

    vector = "\t".join("0.1" for _ in range(100))
    for folder in (train, dev):
        (folder / "entity_embedding.vec").write_text(
            f"Q1\t{vector}\t\n", encoding="utf-8"
        )
        (folder / "relation_embedding.vec").write_text(
            f"R1\t{vector}\t\n", encoding="utf-8"
        )

    manifests = root / "v2" / "data" / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "mind_small_manifest.json").write_text(
        json.dumps({"dataset": {"version": "MIND-small"}}), encoding="utf-8"
    )

    config = {
        "dataset": {
            "name": "MIND-small",
            "time_format": "%m/%d/%Y %I:%M:%S %p",
            "embedding_dimension": 100,
        },
        "paths": {
            "raw_root": "v2/data/raw",
            "raw_manifest": "v2/data/manifests/mind_small_manifest.json",
            "train_dir": "v2/data/raw/MINDsmall_train",
            "dev_dir": "v2/data/raw/MINDsmall_dev",
            "interim_dir": "v2/data/interim",
            "processed_dir": "v2/data/processed",
        },
        "split": {
            "validation_date": "2019-11-14",
            "test_date": "2019-11-15",
            "validation_model_cutoff": "2019-11-14T00:00:00",
            "test_model_cutoff": "2019-11-15T00:00:00",
        },
        "output": {"parquet_compression": "zstd", "random_seed": 20260618},
        "policies": {
            "primary_allow_history_items": True,
            "novel_only_exclude_history_items": True,
            "preserve_repeated_clicks_in_user_sequence": True,
            "raw_is_immutable": True,
        },
    }
    config_path = root / "v2" / "config" / "data.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_build_pipeline_creates_temporal_recall_contract(tmp_path):
    """完整构建应生成约定产物，并满足阶段统计与相关集合契约。"""

    config_path = write_fixture(tmp_path)

    manifest = build_pipeline(config_path, tmp_path)

    split_dir = tmp_path / "v2" / "data" / "processed" / "splits"
    recall_dir = tmp_path / "v2" / "data" / "processed" / "recall"
    interim_dir = tmp_path / "v2" / "data" / "interim"
    # 验证下游训练和评估实际依赖的核心文件全部存在。
    expected = [
        interim_dir / "news.parquet",
        interim_dir / "behaviors_train.parquet",
        interim_dir / "impression_candidates_train.parquet",
        split_dir / "train_fit_queries.parquet",
        split_dir / "validation_queries.parquet",
        split_dir / "final_train_queries.parquet",
        split_dir / "test_queries.parquet",
        recall_dir / "train_click_events.parquet",
        recall_dir / "final_train_click_events.parquet",
        recall_dir / "user_sequences_train.parquet",
        recall_dir / "user_sequences_final.parquet",
        recall_dir / "validation_targets.parquet",
        recall_dir / "test_targets.parquet",
        recall_dir / "news_availability.parquet",
        split_dir / "split_manifest.json",
    ]
    assert all(path.is_file() for path in expected)

    # 同一官方 train 同时派生 train_fit/validation 和完整 final_train。
    assert manifest["stages"]["train_fit"]["queries"] == 1
    assert manifest["stages"]["validation"]["queries"] == 1
    assert manifest["stages"]["validation"]["positive_targets"] == 2
    assert manifest["stages"]["validation"]["cold_id_query_rows"] == 1
    assert manifest["stages"]["final_train"]["queries"] == 2
    assert manifest["stages"]["test"]["queries"] == 1
    assert manifest["stages"]["test"]["cold_id_query_rows"] == 1

    # 两个点击新闻必须作为同一 query 的完整相关集合保留下来。
    validation = pd.read_parquet(split_dir / "validation_queries.parquet")
    assert validation.iloc[0]["relevant_news_count"] == 2
    assert list(validation.iloc[0]["relevant_news_ids"]) == ["N2", "N3"]

    targets = pd.read_parquet(recall_dir / "validation_targets.parquet")
    assert targets.iloc[0]["repeated_history_target_count"] == 0
    assert manifest["artifacts"]
