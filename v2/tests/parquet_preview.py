"""小批量检查任意 Parquet 文件。

默认只读取前 5 行，不会将整个 Parquet 文件加载到内存。

使用示例：

    python v2/tests/parquet_preview.py v2/data/interim/news.parquet
    python v2/tests/parquet_preview.py FILE.parquet --rows 10
    python v2/tests/parquet_preview.py FILE.parquet --columns news_id title
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq


def inspect_parquet(
    path: Path | str,
    *,
    row_limit: int = 5,
    columns: Sequence[str] | None = None,
) -> dict:
    """读取 Parquet 元信息和指定数量的开头记录。

    Args:
        path: 要检查的 Parquet 文件路径。
        row_limit: 最多预览多少行，默认 5 行，必须大于 0。
        columns: 可选列名列表；省略时读取全部列。

    Returns:
        包含路径、总行数、schema、实际预览行数和记录列表的字典。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 行数无效或指定列不存在。
    """

    parquet_path = Path(path).expanduser().resolve()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet 文件不存在: {parquet_path}")
    if row_limit <= 0:
        raise ValueError("row_limit 必须大于 0")

    parquet_file = pq.ParquetFile(parquet_path)
    available_columns = list(parquet_file.schema_arrow.names)
    selected_columns = list(columns) if columns is not None else available_columns
    missing_columns = [name for name in selected_columns if name not in available_columns]
    if missing_columns:
        raise ValueError(
            f"不存在的列: {missing_columns}; 可用列: {available_columns}"
        )

    # iter_batches 只解码所需的第一个小批次，避免 pd.read_parquet 读取整张大表。
    batches = parquet_file.iter_batches(
        batch_size=row_limit,
        columns=selected_columns,
    )
    first_batch = next(batches, None)
    rows = [] if first_batch is None else first_batch.to_pylist()

    return {
        "path": str(parquet_path),
        "total_rows": parquet_file.metadata.num_rows,
        "preview_rows": len(rows),
        "columns": selected_columns,
        "available_columns": available_columns,
        "schema": str(parquet_file.schema_arrow),
        "rows": rows,
    }


def format_preview(preview: dict) -> str:
    """将预览结果格式化为适合终端阅读的中文文本。"""

    records = json.dumps(
        preview["rows"],
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    return "\n".join(
        [
            f"文件: {preview['path']}",
            f"总行数: {preview['total_rows']}",
            f"预览行数: {preview['preview_rows']}",
            f"读取列: {', '.join(preview['columns'])}",
            "",
            "Schema:",
            preview["schema"],
            "",
            "数据预览:",
            records,
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器。"""

    parser = argparse.ArgumentParser(
        description="只读取少量记录，快速检查大型 Parquet 文件。"
    )
    parser.add_argument("path", type=Path, help="Parquet 文件路径")
    parser.add_argument(
        "--rows",
        type=int,
        default=5,
        help="预览行数，默认 5",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        help="只读取指定列，例如 --columns news_id title",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """执行命令行预览并返回进程退出码。"""

    args = build_parser().parse_args(argv)
    preview = inspect_parquet(
        args.path,
        row_limit=args.rows,
        columns=args.columns,
    )
    print(format_preview(preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
