"""Parquet 小批量预览工具测试。"""

from pathlib import Path

import pandas as pd
import pytest

from v2.tests.parquet_preview import inspect_parquet, main


def write_example(path: Path) -> None:
    """写入包含列表列的八行测试数据。"""

    pd.DataFrame(
        {
            "id": list(range(8)),
            "name": [f"row-{index}" for index in range(8)],
            "items": [[f"N{index}", f"N{index + 1}"] for index in range(8)],
        }
    ).to_parquet(path, index=False)


def test_inspect_parquet_reads_only_requested_preview_rows(tmp_path):
    """默认预览五行，同时返回完整文件行数和 schema。"""

    path = tmp_path / "example.parquet"
    write_example(path)

    preview = inspect_parquet(path)

    assert preview["total_rows"] == 8
    assert preview["preview_rows"] == 5
    assert preview["columns"] == ["id", "name", "items"]
    assert [row["id"] for row in preview["rows"]] == [0, 1, 2, 3, 4]
    assert preview["rows"][0]["items"] == ["N0", "N1"]


def test_inspect_parquet_supports_selected_columns_and_row_limit(tmp_path):
    """调用者可以只读取指定列和指定数量的行。"""

    path = tmp_path / "example.parquet"
    write_example(path)

    preview = inspect_parquet(path, row_limit=2, columns=["name"])

    assert preview["columns"] == ["name"]
    assert preview["rows"] == [{"name": "row-0"}, {"name": "row-1"}]


def test_inspect_parquet_rejects_invalid_arguments(tmp_path):
    """无效行数和不存在的列应给出明确错误。"""

    path = tmp_path / "example.parquet"
    write_example(path)

    with pytest.raises(ValueError, match="row_limit"):
        inspect_parquet(path, row_limit=0)
    with pytest.raises(ValueError, match="missing"):
        inspect_parquet(path, columns=["missing"])


def test_main_prints_human_readable_preview(tmp_path, capsys):
    """命令行入口应打印路径、总行数和前两行 JSON。"""

    path = tmp_path / "example.parquet"
    write_example(path)

    exit_code = main([str(path), "--rows", "2", "--columns", "id", "name"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert f"文件: {path.resolve()}" in output
    assert "总行数: 8" in output
    assert "预览行数: 2" in output
    assert '"name": "row-0"' in output
    assert '"name": "row-2"' not in output
