"""召回配置校验、validation 冻结和一次性 test 授权。"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


REQUIRED_SECTIONS = {
    "experiment",
    "paths",
    "evaluation",
    "channels",
    "fusion",
    "runtime",
}
REQUIRED_CHANNELS = {"popular", "itemcf", "content", "two_tower"}


def file_sha256(path: Path) -> str:
    """流式计算文件 SHA256，避免把大型 manifest 或指标文件一次读入内存。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    """通过同目录临时文件原子替换 JSON，避免中断后留下半个状态文件。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def load_recall_config(path: Path) -> dict[str, Any]:
    """读取并执行召回实验的最小结构校验。"""

    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("recall config must be a mapping")
    missing = sorted(REQUIRED_SECTIONS - set(payload))
    if missing:
        raise ValueError(f"recall config missing sections: {missing}")
    if not isinstance(payload["channels"], dict):
        raise ValueError("channels must be a mapping")
    missing_channels = sorted(REQUIRED_CHANNELS - set(payload["channels"]))
    if missing_channels:
        raise ValueError(f"recall config missing channels: {missing_channels}")
    cutoffs = payload["evaluation"].get("cutoffs", [])
    if not cutoffs or any(int(value) <= 0 for value in cutoffs):
        raise ValueError("evaluation.cutoffs must contain positive integers")
    return payload


def freeze_validation(
    config_path: Path,
    *,
    selected_parameters: Mapping[str, Any],
    validation_metrics: Mapping[str, Any],
    manifest_path: Path,
    output_path: Path,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """冻结 validation 选参结果，并绑定配置及数据 manifest 的内容哈希。"""

    config_path = Path(config_path)
    manifest_path = Path(manifest_path)
    load_recall_config(config_path)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": file_sha256(config_path),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": file_sha256(manifest_path),
        "selected_parameters": dict(selected_parameters),
        "validation_metrics": dict(validation_metrics),
    }
    if extra:
        payload["extra"] = dict(extra)
    _atomic_json(Path(output_path), payload)
    return payload


def authorize_test(
    frozen_path: Path,
    *,
    config_path: Path,
    manifest_path: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    """校验冻结绑定且不存在成功 receipt，授权一次 test 运行。"""

    frozen_path = Path(frozen_path)
    payload = json.loads(frozen_path.read_text(encoding="utf-8"))
    if payload.get("config_sha256") != file_sha256(Path(config_path)):
        raise RuntimeError("config SHA256 differs from frozen validation config")
    if payload.get("manifest_sha256") != file_sha256(Path(manifest_path)):
        raise RuntimeError("manifest SHA256 differs from frozen validation data")
    receipt_path = Path(receipt_path)
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("status") == "success":
            raise RuntimeError("test already completed successfully for this experiment")
        raise RuntimeError("test receipt already exists with a non-success state; audit it first")
    return payload


def write_test_receipt(
    frozen_path: Path,
    *,
    metrics_path: Path,
    receipt_path: Path,
    artifacts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """仅在指标已完整写出后，原子记录 test 成功凭据及关键文件哈希。"""

    frozen_path = Path(frozen_path)
    metrics_path = Path(metrics_path)
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    receipt_path = Path(receipt_path)
    if receipt_path.exists():
        raise RuntimeError("test receipt already exists")
    payload = {
        "schema_version": 1,
        "status": "success",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_config_path": str(frozen_path.resolve()),
        "frozen_config_sha256": file_sha256(frozen_path),
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": file_sha256(metrics_path),
        "artifacts": dict(artifacts or {}),
    }
    _atomic_json(receipt_path, payload)
    return payload

