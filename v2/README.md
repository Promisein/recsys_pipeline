# recsys_pipeline V2

V2 当前完成了 MIND-small 召回阶段的数据解析、时间切分与可复现产物构建。原始数据保持只读，生成的 Parquet 文件不提交到 Git；`split_manifest.json` 记录每个产物的路径、行数、列、文件大小和 SHA256。

## 环境与执行

在项目根目录运行：

```powershell
python -m pip install -r v2/requirements.txt
python -m pytest v2/tests -v
python -m v2.data.scripts.build_recall_data --config v2/config/data.yaml
python -m v2.experiments.run_recall_validation --config v2/config/recall.yaml
python -m v2.experiments.run_recall_test --config v2/config/recall.yaml --frozen v2/experiments/runs/<id>/frozen_config.json
```

`run_recall_validation` 会在 validation 上搜索双塔 `epoch_values`，把选中的 `epochs`
冻结到 `frozen_config.json`。`run_recall_test` 只读取冻结后的单点配置，不再调参。
双塔诊断图会写到：

- `v2/experiments/runs/<id>/validation/plots/two_tower_epoch_selection.svg`
- `v2/experiments/runs/<id>/test/plots/two_tower_training.svg`

单通道调试入口只运行指定召回方法，不参与 frozen config 或 test receipt：

```powershell
python -m v2.experiments.run_recall_popular --config v2/config/recall.yaml --stage validation
python -m v2.experiments.run_recall_itemcf --config v2/config/recall.yaml --stage validation
python -m v2.experiments.run_recall_content --config v2/config/recall.yaml --stage validation
python -m v2.experiments.run_recall_two_tower --config v2/config/recall.yaml --stage validation
```

单通道产物写到：

- `v2/experiments/runs/<id>/<stage>/debug_channels/<channel>/candidates.parquet`
- `v2/experiments/runs/<id>/<stage>/debug_channels/<channel>/metrics.json`
- `v2/experiments/runs/<id>/<stage>/debug_channels/<channel>/trials.json`

构建完成后，主要产物位于：

- `v2/data/interim/`：规范化行为、曝光候选、新闻、实体及 embedding。
- `v2/data/processed/splits/`：`train_fit`、`validation`、`final_train`、`test` 查询和切分 manifest。
- `v2/data/processed/recall/`：点击事件、用户序列、评估目标、新闻首次可用时间和召回目录。

详细口径见 [`docs/召回阶段数据处理与切分.md`](docs/召回阶段数据处理与切分.md)。
