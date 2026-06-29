"""单通道召回调试 CLI 入口测试。"""

import json
import sys
from pathlib import Path

import pytest

from v2.experiments import (
    run_recall_content,
    run_recall_itemcf,
    run_recall_popular,
    run_recall_two_tower,
)
from v2.experiments.run_recall_channel_debug import run_channel_debug
from v2.tests.test_recall_experiment_e2e import _write_fixture


@pytest.mark.parametrize(
    ("module", "channel"),
    [
        (run_recall_popular, "popular"),
        (run_recall_itemcf, "itemcf"),
        (run_recall_content, "content"),
        (run_recall_two_tower, "two_tower"),
    ],
)
def test_channel_debug_cli_delegates_to_shared_runner(
    module, channel: str, monkeypatch, capsys
):
    """四个入口只固定 channel 名，其余行为委托给共享 debug runner。"""

    calls: list[tuple[Path, str, str]] = []

    def fake_run_channel_debug(
        config: Path, *, stage: str, channel: str
    ) -> dict[str, str]:
        calls.append((config, stage, channel))
        return {"stage": stage, "channel": channel, "config": str(config)}

    monkeypatch.setattr(module, "run_channel_debug", fake_run_channel_debug)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            module.__name__.rsplit(".", 1)[-1],
            "--config",
            "v2/config/recall.yaml",
            "--stage",
            "validation",
        ],
    )

    module.main()

    assert calls == [(Path("v2/config/recall.yaml"), "validation", channel)]
    assert json.loads(capsys.readouterr().out) == {
        "stage": "validation",
        "channel": channel,
        "config": str(Path("v2/config/recall.yaml")),
    }


def test_popular_debug_runner_writes_channel_artifacts(tmp_path: Path):
    """共享 runner 可以只运行 popular 通道并写入 debug_channels 产物。"""

    config = _write_fixture(tmp_path)

    result = run_channel_debug(config, stage="validation", channel="popular")

    assert Path(result["candidate_path"]).is_file()
    assert Path(result["metrics_path"]).is_file()
    assert Path(result["trials_path"]).is_file()
    assert Path(result["output_directory"]).parts[-3:] == (
        "validation",
        "debug_channels",
        "popular",
    )
    assert result["selected_parameters"] == {"half_life_hours": 24.0}
    assert "primary" in result["metrics"]
