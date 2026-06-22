# MIND-small 四路召回训练与评估设计

## 目标

在现有无泄漏时间切分之上，一次性实现时间衰减热门、ItemCF、内容向量、PyTorch 双塔四路召回，以及 RRF 和验证集校准权重融合。所有通道使用同一全库候选资格、Top-K 和评估指标；只在 validation 选择参数，冻结后以 final_train 重建模型，并只成功执行一次 test。

## 全局约束

- 数据：`train_fit → validation` 用于开发；`final_train → test` 用于最终报告。
- 主评估候选必须满足 `first_seen_time <= request_time`，允许历史重复新闻。
- 辅助 `novel_only` 同时过滤 history 和重复历史目标。
- 主指标：Recall、HitRate、NDCG、MRR、Coverage，K 为 50 和 100，按请求宏平均。
- RTX 5060 Laptop 8GB：双塔 BF16/FP16 AMP、梯度累积、分批编码、分块精确 Top-K。
- 不强依赖 FAISS；离线实验用 PyTorch 精确余弦检索，避免 ANN 误差污染模型比较。FAISS 留给在线服务。
- 所有随机种子、配置、数据 manifest SHA256、代码版本、运行库和产物 SHA256 写入实验目录。

## 目录与边界

```text
v2/
├── recall/
│   ├── contracts.py          # 统一召回结果与阶段契约
│   ├── catalog.py            # ID 映射、新闻资格与输入加载
│   ├── popular.py            # 时间衰减热门
│   ├── itemcf.py             # 序列共现 ItemCF
│   ├── content.py            # TF-IDF/SVD 内容向量
│   ├── two_tower.py          # 数据集、模型、训练与编码
│   └── retrieval.py          # GPU/CPU 分块精确 Top-K
├── fusion/
│   └── recall_fusion.py      # RRF、分位数校准、权重搜索
├── evaluation/
│   ├── recall_metrics.py     # 列表指标与分群
│   └── complementarity.py    # Jaccard、交集与独占命中
├── experiments/
│   └── run_recall_experiment.py
└── tests/
    └── test_recall_*.py
```

各模块只依赖稳定接口：通道负责 `fit/retrieve`，融合只消费统一候选结果，评估只消费候选与 target，不读取模型内部状态。

## 统一召回结果

每个通道按 query 输出固定长度 Top-K 数组，并可流式写为 Parquet：

```text
query_id, user_id, request_time, news_id, source,
raw_score, calibrated_score, source_rank,
reason_item_ids, model_version
```

通道内先按新闻去重，再按 `(-score, news_id)` 稳定排序。没有个性化结果时允许空列表；融合层仍使用其他通道，热门是最终兜底。

## 候选资格与精确检索

统一新闻目录按 `news_id` 稳定映射为整数。每个 query 的候选只允许 `first_seen_time <= request_time`。向量通道使用 L2 归一化向量与 inner product，等价于 cosine；按 query batch 和 catalog chunk 分块求 Top-K，单块显存受配置控制。内容可以读取候选新闻文本，但不能读取 validation/test 点击标签。

## 四路召回

### 时间衰减热门

只使用训练阶段 click events：

```text
score(i) = Σ exp(-ln(2) * age_hours / half_life_hours)
```

validation 搜索半衰期 `[12, 24, 48, 72]` 小时，以 Recall@100 优先、NDCG@100 次优。对每个请求过滤当时不可用新闻后取 Top-100。

### ItemCF

使用对应训练阶段的用户序列，最近 50 项参与建模；在局部共现窗口内累加：

```text
cooc(i,j) += user_norm * distance_decay ** |position_i-position_j|
sim(i,j) = cooc(i,j) / sqrt(count(i) * count(j))
```

超长序列由 `1/log(2+length)` 降权。召回时从 query 自身最近 history 聚合邻居分数，保留贡献最大的历史新闻作为 reason。validation 搜索窗口 `[5, 10, 20]` 和距离衰减 `[0.7, 0.85, 1.0]`。

### 内容向量

使用新闻 `title + abstract + category + subcategory + entity labels` 构造文本。第一版采用确定性的 word TF-IDF（1-2 gram、最大 50,000 词）和 TruncatedSVD 128 维，再 L2 归一化。它无需下载外部模型，可复现且能覆盖没有训练点击的新新闻。

query 用户向量由 history 新闻内容向量按从旧到新的位置衰减加权聚合。validation 搜索 recency decay `[0.8, 0.9, 1.0]`。空 history 返回空结果，由热门兜底。

### PyTorch 双塔

物品塔输入：新闻 ID embedding、category/subcategory embedding、冻结的 128 维内容向量，经 MLP 投影为 128 维并 L2 归一化。用户塔对最近 50 条 history 的物品表示做 recency 加权池化，拼接 hour/day context 后投影并归一化。未知 ID 使用显式 UNK。

训练样本来自 train behaviors：每个正点击为一个样本，用户输入是该请求发生前的 history；同曝光未点击新闻采样为 exposed negatives，同时使用 in-batch positives。损失为温度缩放 in-batch softmax，加权 exposed-negative softplus。重复 item 的批内 false negative 被 mask。

资源配置：embedding 128、batch 128、梯度累积 4、AMP BF16（不支持则 FP16）、最多 5 epochs、早停 patience 2、DataLoader workers 4。验证运行 3 个固定种子，报告均值和标准差；最终阶段使用所选 epoch/参数以 3 seeds 重训并对向量得分求均值。

## 融合

### RRF

对四路各 Top-100 求：

```text
score(i) = Σ 1 / (rrf_k + rank_source(i))
```

validation 搜索 `rrf_k=[10,30,60,100]`。

### 校准权重融合

仅用 validation 通道分数拟合每通道经验分位数校准器，将不同量纲映射到 `[0,1]`。对四通道权重以 0.25 步长搜索非负 simplex，目标同样是 Recall@100 优先、NDCG@100 次优。冻结校准参数与权重后直接应用 test，不重新拟合。

## 评估与分析

- primary 和 novel_only 分开报告 Recall/HitRate/NDCG/MRR@50/@100、Coverage@100、有效/排除请求数。
- 分群：cold ID user、empty history、multi-positive；物品按训练点击统计报告 cold/head/long-tail 命中。
- 通道互补性：候选 Jaccard、命中交集、A/B 独占命中。
- 性能：每通道 p50/p95 query latency、空结果率、候选去重前后数量、GPU 峰值显存、训练时间。

指标以手工可验证小样例测试，多正样本按集合处理，稳定排序用于处理分数并列。

## 实验编排与 test 冻结

validation 阶段依次：构建内容特征；搜索热门、ItemCF、内容参数；训练三种子双塔；生成四路候选；搜索 RRF 与校准权重；保存 `frozen_config.yaml` 和 SHA256。

最终阶段验证 frozen config 和 split manifest 哈希，使用 final_train 重建热门、ItemCF 和三种子双塔，生成 test 四路候选并应用冻结融合参数。成功写出 `test_receipt.json` 后，同一实验目录再次执行 test 默认拒绝；技术失败且未生成 receipt 时允许恢复。

```text
v2/experiments/<experiment_id>/
├── config.yaml
├── data_manifest.json
├── validation_metrics.json
├── per_group_metrics.json
├── complementarity.json
├── frozen_config.yaml
├── training_log.csv
├── environment.txt
├── candidates/*.parquet
├── models/*.pt
└── test_receipt.json
```

## 错误处理与验收

- CUDA 不可用且配置要求 CUDA：训练前失败，不静默切 CPU。
- 数据/配置 manifest 哈希变化：拒绝使用旧冻结配置。
- target 为空、候选含未来新闻、重复 news、非法 K：测试和运行时校验失败。
- 每个模块先通过单元测试；小型端到端 fixture 跑通 validation→freeze→test；最后才运行完整 MIND-small。
- 验收标准：一条命令可生成 validation 选择结果和一次 test 报告；所有通道共享数据口径；全套测试通过；产物包含配置、指标、日志、哈希和模型。
