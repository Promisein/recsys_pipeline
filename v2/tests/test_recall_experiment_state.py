"""召回实验配置冻结与一次性 test 状态机测试。"""

import json
from pathlib import Path

import pytest

from v2.experiments.recall_state import (
    authorize_test,
    freeze_validation,
    load_recall_config,
    write_test_receipt,
)


def write_yaml(path: Path) -> None:
    """写入最小合法召回配置。"""

    path.write_text(
        """
experiment:
  id: fixture
paths:
  split_manifest: manifest.json
evaluation:
  cutoffs: [50, 100]
channels:
  popular: {half_lives: [24]}
  itemcf: {windows: [10]}
  content: {dimension: 8}
  two_tower: {seeds: [1]}
fusion:
  rrf_k_values: [60]
runtime:
  device: cpu
""".strip(),
        encoding="utf-8",
    )


def test_config_schema_rejects_missing_sections(tmp_path: Path):
    """缺少顶层配置段时应立即失败，不能运行到训练中途才发现。"""

    path = tmp_path / "bad.yaml"
    path.write_text("experiment: {id: bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing sections"):
        load_recall_config(path)


def test_freeze_binds_config_and_manifest_hash(tmp_path: Path):
    """冻结产物必须绑定 validation 配置和数据 manifest。"""

    config = tmp_path / "recall.yaml"
    manifest = tmp_path / "manifest.json"
    frozen = tmp_path / "frozen.json"
    write_yaml(config)
    manifest.write_text('{"version": 1}', encoding="utf-8")

    payload = freeze_validation(
        config,
        selected_parameters={"popular_half_life": 24},
        validation_metrics={"recall@100": 0.5},
        manifest_path=manifest,
        output_path=frozen,
    )

    assert frozen.is_file()
    assert len(payload["config_sha256"]) == 64
    assert len(payload["manifest_sha256"]) == 64
    authorize_test(frozen, config_path=config, manifest_path=manifest, receipt_path=tmp_path / "receipt.json")


def test_changed_manifest_and_duplicate_test_are_rejected(tmp_path: Path):
    """数据变化或已有成功 receipt 时，test 授权必须拒绝。"""

    config = tmp_path / "recall.yaml"
    manifest = tmp_path / "manifest.json"
    frozen = tmp_path / "frozen.json"
    receipt = tmp_path / "test_receipt.json"
    metrics = tmp_path / "metrics.json"
    write_yaml(config)
    manifest.write_text('{"version": 1}', encoding="utf-8")
    freeze_validation(
        config,
        selected_parameters={},
        validation_metrics={},
        manifest_path=manifest,
        output_path=frozen,
    )

    manifest.write_text('{"version": 2}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest SHA256"):
        authorize_test(frozen, config_path=config, manifest_path=manifest, receipt_path=receipt)

    manifest.write_text('{"version": 1}', encoding="utf-8")
    authorize_test(frozen, config_path=config, manifest_path=manifest, receipt_path=receipt)
    metrics.write_text(json.dumps({"recall@100": 0.4}), encoding="utf-8")
    write_test_receipt(frozen, metrics_path=metrics, receipt_path=receipt)
    with pytest.raises(RuntimeError, match="already completed"):
        authorize_test(frozen, config_path=config, manifest_path=manifest, receipt_path=receipt)
