"""微型数据上的 validation→冻结→一次性 test 端到端测试。"""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from v2.experiments.run_recall_experiment import run_frozen_test, run_validation


def _write_fixture(root: Path) -> Path:
    """生成覆盖四路召回所需字段的微型 Parquet 数据集和配置。"""

    data = root / "data"
    data.mkdir()
    news_ids = ["A", "B", "C", "D", "E", "F"]
    news = pd.DataFrame(
        {
            "news_id": news_ids,
            "category": ["x", "x", "x", "y", "y", "y"],
            "subcategory": ["x1", "x1", "x2", "y1", "y1", "y2"],
            "title": ["alpha", "alpha beta", "beta", "delta", "delta echo", "echo"],
            "abstract": ["news"] * 6,
            "title_entities": [[] for _ in news_ids],
            "abstract_entities": [[] for _ in news_ids],
        }
    )
    availability = pd.DataFrame(
        {
            "news_id": news_ids,
            "first_seen_time": pd.to_datetime(["2019-11-01"] * 6),
        }
    )
    train = pd.DataFrame(
        {
            "query_id": ["tr1", "tr2", "tr3", "tr4"],
            "user_id": ["u1", "u2", "u3", "u4"],
            "request_time": pd.to_datetime(
                ["2019-11-10 08:00", "2019-11-10 09:00", "2019-11-11 08:00", "2019-11-11 09:00"]
            ),
            "history_news_ids": [["A"], ["B"], ["D"], ["E"]],
            "relevant_news_ids": [["B"], ["C"], ["E"], ["F"]],
        }
    )
    behaviors = train.rename(columns={"relevant_news_ids": "positive_news_ids"}).copy()
    behaviors["negative_news_ids"] = [["D", "E"], ["D", "F"], ["A", "B"], ["A", "C"]]
    clicks = pd.DataFrame(
        {
            "news_id": ["B", "C", "E", "F"],
            "click_time": train["request_time"],
        }
    )
    sequences = pd.DataFrame({"news_ids": [["A", "B", "C"], ["D", "E", "F"]]})
    validation = pd.DataFrame(
        {
            "query_id": ["va1", "va2"],
            "user_id": ["v1", "v2"],
            "request_time": pd.to_datetime(["2019-11-12 08:00", "2019-11-12 09:00"]),
            "history_news_ids": [["A", "B"], ["D", "E"]],
            "history_length": [2, 2],
            "relevant_news_ids": [["C"], ["F"]],
        }
    )
    test = validation.copy()
    test["query_id"] = ["te1", "te2"]
    test["request_time"] = pd.to_datetime(["2019-11-13 08:00", "2019-11-13 09:00"])

    def targets(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "query_id": frame["query_id"],
                "primary_relevant_news_ids": frame["relevant_news_ids"],
                "novel_relevant_news_ids": frame["relevant_news_ids"],
                "novel_excluded_query": [False] * len(frame),
            }
        )

    frames = {
        "news": news,
        "availability": availability,
        "train": train,
        "behaviors": behaviors,
        "clicks": clicks,
        "sequences": sequences,
        "validation": validation,
        "validation_targets": targets(validation),
        "test": test,
        "test_targets": targets(test),
    }
    for name, frame in frames.items():
        frame.to_parquet(data / f"{name}.parquet", index=False)
    manifest = data / "manifest.json"
    manifest.write_text('{"fixture": true}', encoding="utf-8")

    config = {
        "experiment": {"id": "e2e"},
        "paths": {
            "news": str(data / "news.parquet"),
            "availability": str(data / "availability.parquet"),
            "train_fit_queries": str(data / "train.parquet"),
            "train_behaviors": str(data / "behaviors.parquet"),
            "train_clicks": str(data / "clicks.parquet"),
            "train_sequences": str(data / "sequences.parquet"),
            "validation_queries": str(data / "validation.parquet"),
            "validation_targets": str(data / "validation_targets.parquet"),
            "final_train_queries": str(data / "train.parquet"),
            "final_train_behaviors": str(data / "behaviors.parquet"),
            "final_train_clicks": str(data / "clicks.parquet"),
            "final_train_sequences": str(data / "sequences.parquet"),
            "test_queries": str(data / "test.parquet"),
            "test_targets": str(data / "test_targets.parquet"),
            "split_manifest": str(manifest),
            "output_root": str(root / "runs"),
        },
        "evaluation": {"cutoffs": [1, 3], "candidate_k": 3},
        "channels": {
            "popular": {"half_lives_hours": [24]},
            "itemcf": {"cooccurrence_windows": [2], "distance_decays": [0.85], "max_neighbors": 10, "recent_history_length": 5},
            "content": {"max_features": 100, "dimension": 4, "recency_decays": [0.9]},
            "two_tower": {"embedding_dimension": 8, "item_id_dimension": 4, "category_dimension": 2, "context_dimension": 2, "max_history_length": 5, "exposed_negatives": 1, "epoch_values": [1, 2], "learning_rate": 0.001, "weight_decay": 0.0, "temperature": 0.1, "exposed_negative_weight": 0.5, "seeds": [7]},
        },
        "fusion": {"rrf_k_values": [10], "weight_step": 0.5},
        "runtime": {"device": "cpu", "precision": "fp32", "train_batch_size": 2, "gradient_accumulation_steps": 1, "item_encode_batch_size": 3, "query_encode_batch_size": 2, "retrieval_query_batch_size": 2, "retrieval_catalog_chunk_size": 3, "num_workers": 0},
    }
    config_path = root / "recall.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_full_validation_freeze_and_single_test(tmp_path: Path):
    """四通道能完成选参、冻结和 test，成功 test 不允许重复运行。"""

    config = _write_fixture(tmp_path)
    validation = run_validation(config)
    frozen = Path(validation["frozen_config_path"])
    assert frozen.is_file()
    assert set(validation["channel_metrics"]) == {"popular", "itemcf", "content", "two_tower"}
    assert validation["selected_parameters"]["two_tower"]["epochs"] in {1, 2}
    assert (
        Path(validation["run_directory"])
        / "validation"
        / "plots"
        / "two_tower_epoch_selection.svg"
    ).is_file()

    result = run_frozen_test(config, frozen)
    assert Path(result["receipt_path"]).is_file()
    metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
    assert "primary" in metrics and "novel_only" in metrics
    assert (
        Path(result["run_directory"])
        / "test"
        / "plots"
        / "two_tower_training.svg"
    ).is_file()
    with pytest.raises(RuntimeError, match="already completed"):
        run_frozen_test(config, frozen)
