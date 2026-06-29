"""PyTorch 双塔数据、模型和训练循环测试。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from v2.recall.catalog import NewsCatalog
from v2.recall.two_tower import (
    TwoTowerDataset,
    TwoTowerModel,
    encode_all_items,
    train_two_tower,
    two_tower_loss,
)


def tower_catalog() -> NewsCatalog:
    """构造双塔测试新闻目录。"""

    news = pd.DataFrame(
        {
            "news_id": ["A", "B", "C", "D"],
            "category": ["x", "x", "y", "y"],
            "subcategory": ["x1", "x1", "y1", "y2"],
            "title": ["a", "b", "c", "d"],
            "abstract": [""] * 4,
            "title_entities": [[] for _ in range(4)],
            "abstract_entities": [[] for _ in range(4)],
        }
    )
    availability = pd.DataFrame(
        {"news_id": ["A", "B", "C", "D"], "first_seen_time": pd.to_datetime(["2019-11-01"] * 4)}
    )
    return NewsCatalog.from_frames(news, availability)


def behavior_fixture() -> pd.DataFrame:
    """构造多正样本和曝光负样本行为。"""

    return pd.DataFrame(
        {
            "query_id": ["q1", "q2"],
            "user_id": ["u1", "u2"],
            "request_time": pd.to_datetime(["2019-11-10 08:00:00", "2019-11-10 09:00:00"]),
            "history_news_ids": [["A"], ["UNKNOWN", "A"]],
            "positive_news_ids": [["B", "C"], ["B"]],
            "negative_news_ids": [["D"], ["C", "D"]],
        }
    )


def test_dataset_expands_positives_without_putting_target_in_history():
    """每个正样本独立训练，当前目标不能被追加到用户 history。"""

    dataset = TwoTowerDataset(
        behavior_fixture(), tower_catalog(), max_history_length=3, exposed_negatives=2, seed=7
    )

    assert len(dataset) == 3
    sample = dataset[0]
    assert sample["positive_index"].item() == tower_catalog().index_of("B")
    assert sample["history_indices"].tolist() == [-1, -1, tower_catalog().index_of("A")]
    assert sample["history_mask"].tolist() == [False, False, True]
    assert sample["positive_index"].item() not in sample["history_indices"].tolist()
    assert sample["negative_indices"].shape == (2,)


def test_model_handles_padding_and_outputs_normalized_vectors():
    """padding/unknown 不应产生异常，用户和物品向量必须 L2 归一化。"""

    catalog = tower_catalog()
    content = np.eye(4, dtype=np.float32)
    model = TwoTowerModel.from_catalog(
        catalog,
        content,
        embedding_dim=8,
        item_id_dim=4,
        category_dim=2,
        context_dim=2,
    )
    history = torch.tensor([[-1, -1, 0], [-1, -1, -1]])
    mask = history >= 0
    users = model.encode_users(history, mask, torch.tensor([8, 9]), torch.tensor([6, 6]))
    items = model.encode_items(torch.tensor([0, 1, -1]))

    assert torch.isfinite(users).all()
    assert torch.isfinite(items).all()
    assert torch.linalg.vector_norm(users[0]).item() == pytest.approx(1.0, rel=1e-5)
    assert torch.linalg.vector_norm(items[:2], dim=1).tolist() == pytest.approx([1.0, 1.0])


def test_duplicate_positive_ids_are_not_in_batch_false_negatives():
    """同批两个相同正样本应被 mask，损失仍保持有限。"""

    users = torch.nn.functional.normalize(torch.randn(2, 8), dim=1)
    positives = torch.nn.functional.normalize(torch.randn(2, 8), dim=1)
    negatives = torch.nn.functional.normalize(torch.randn(2, 1, 8), dim=2)

    loss = two_tower_loss(
        users,
        positives,
        negatives,
        positive_indices=torch.tensor([1, 1]),
        negative_indices=torch.tensor([[2], [3]]),
        temperature=0.1,
        exposed_negative_weight=0.5,
    )

    assert torch.isfinite(loss)


def test_training_runs_one_cpu_epoch_and_writes_checkpoint(tmp_path: Path, capsys):
    """小型数据应在 CPU 完成一个 epoch、记录日志并保存 checkpoint。"""

    catalog = tower_catalog()
    dataset = TwoTowerDataset(
        behavior_fixture(), catalog, max_history_length=3, exposed_negatives=1, seed=7
    )
    model = TwoTowerModel.from_catalog(
        catalog,
        np.eye(4, dtype=np.float32),
        embedding_dim=8,
        item_id_dim=4,
        category_dim=2,
        context_dim=2,
    )
    checkpoint = tmp_path / "tower.pt"

    logs = train_two_tower(
        model,
        dataset,
        device="cpu",
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        precision="fp32",
        num_workers=0,
        seed=7,
        checkpoint_path=checkpoint,
        progress_label="two_tower_test",
    )

    assert checkpoint.is_file()
    assert len(logs) == 1
    assert logs[0]["epoch"] == 1
    assert np.isfinite(logs[0]["train_loss"])
    output = capsys.readouterr().err
    assert "[two_tower_test] epoch 1/1" in output
    assert "train_loss=" in output
    vectors = encode_all_items(model, batch_size=2, device="cpu")
    assert vectors.shape == (4, 8)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
