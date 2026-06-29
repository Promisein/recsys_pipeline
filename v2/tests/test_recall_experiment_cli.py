"""独立 validation/test CLI 入口测试。"""

import json
import sys
from pathlib import Path

from v2.experiments import run_recall_test, run_recall_validation


def test_validation_cli_delegates_to_validation_runner(monkeypatch, capsys):
    """validation 独立入口只解析 config 并委托给 run_validation。"""

    calls: list[Path] = []

    def fake_run_validation(config: Path) -> dict[str, str]:
        calls.append(config)
        return {"stage": "validation", "config": str(config)}

    monkeypatch.setattr(run_recall_validation, "run_validation", fake_run_validation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_recall_validation",
            "--config",
            "v2/config/recall.yaml",
        ],
    )

    run_recall_validation.main()

    assert calls == [Path("v2/config/recall.yaml")]
    assert json.loads(capsys.readouterr().out) == {
        "stage": "validation",
        "config": str(Path("v2/config/recall.yaml")),
    }


def test_test_cli_delegates_to_frozen_test_runner(monkeypatch, capsys):
    """test 独立入口必须显式接收 frozen 配置并委托给 run_frozen_test。"""

    calls: list[tuple[Path, Path]] = []

    def fake_run_frozen_test(config: Path, frozen: Path) -> dict[str, str]:
        calls.append((config, frozen))
        return {"stage": "test", "frozen": str(frozen)}

    monkeypatch.setattr(run_recall_test, "run_frozen_test", fake_run_frozen_test)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_recall_test",
            "--config",
            "v2/config/recall.yaml",
            "--frozen",
            "v2/experiments/runs/e2e/frozen_config.json",
        ],
    )

    run_recall_test.main()

    assert calls == [
        (
            Path("v2/config/recall.yaml"),
            Path("v2/experiments/runs/e2e/frozen_config.json"),
        )
    ]
    assert json.loads(capsys.readouterr().out) == {
        "stage": "test",
        "frozen": str(Path("v2/experiments/runs/e2e/frozen_config.json")),
    }
