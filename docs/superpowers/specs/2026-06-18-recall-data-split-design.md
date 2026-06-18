# MIND-small 召回数据处理与切分设计

## 目标

把 MIND-small 原始 train/dev 日志转换为可复现、无时间泄漏的召回训练与评估数据。第一阶段支持时间衰减热门、ItemCF、内容向量和双塔召回，并为后续融合、分群评估和排序阶段提供稳定数据契约。

## 评估原则

召回评估采用请求级全库检索：对每个 validation/test impression，基于该请求时刻之前可用的用户历史，从当时可用的新闻全集召回 Top-K，再与该 impression 中 label 为 `1` 的新闻集合比较。

原始 `impressions` 候选列表用于定义正样本、曝光负样本和后续排序任务，但不作为召回搜索范围。只在原始候选中打分属于排序评估，不能证明全库召回能力。

## 时间切分

### 模型选择阶段

| 名称 | 时间范围 | 原始来源 | 用途 |
| --- | --- | --- | --- |
| `train_fit` | 2019-11-09 00:00:19 ～ 2019-11-13 23:59:59 | `MINDsmall_train` | 训练召回模型和统计量 |
| `validation` | 2019-11-14 00:00:00 ～ 2019-11-14 23:59:13 | `MINDsmall_train` | 选择超参数、Top-K、融合权重和负采样策略 |

validation 的标签不得进入训练、热门度、ItemCF、难负样本挖掘或特征拟合。

### 最终测试阶段

完成模型和参数选择后冻结配置：

| 名称 | 时间范围 | 原始来源 | 用途 |
| --- | --- | --- | --- |
| `final_train` | 2019-11-09 00:00:19 ～ 2019-11-14 23:59:13 | 完整 `MINDsmall_train` | 重建最终召回模型与索引 |
| `test` | 2019-11-15 00:00:01 ～ 2019-11-15 23:58:03 | `MINDsmall_dev` | 只运行最终报告 |

任何根据 test 指标进行的参数修改都会使该结果失去最终测试资格。

## 请求与目标契约

每条 validation/test impression 生成一个查询：

```text
query_id
source_split
user_id
request_time
history_news_ids
history_length
relevant_news_ids
relevant_news_count
```

`relevant_news_ids` 是该 impression 中全部 label=`1` 的新闻集合。多点击 impression 保留全部正样本，不只取第一个。

本地数据审计结果：

- validation：30,270 条请求、46,825 个点击目标、8,949 条多点击请求；
- test：73,152 条请求、111,383 个点击目标、21,085 条多点击请求；
- 两部分均没有零正样本请求。

## 新闻可用性

MIND 不提供新闻发布时间。使用以下代理：

```text
first_seen_time(news) =
    news 第一次出现在任一 history 或 impressions 中的请求时间
```

若新闻已出现在数据窗口第一批请求的 history 中，则标记：

```text
left_censored = true
```

这表示新闻在观测窗口开始前已可用，但真实首次出现时间未知。

请求时间为 `t` 时，主召回候选必须满足：

```text
first_seen_time <= t
```

新闻内容可以预先编码，但评估时必须按可用时间过滤。`first_seen_time` 只是数据中的首次可见时间，不能表述为真实发布时间。

## 历史新闻过滤口径

主评估不删除历史新闻，因为本地数据中：

- validation 有 212 个点击目标已在该请求 history 中；
- test 有 188 个点击目标已在该请求 history 中。

如果主评估统一过滤 history，这些目标会天然不可召回。因此同时输出两套口径：

1. `primary`：允许召回历史新闻，相关集合保持 MIND 原始点击标签；
2. `novel_only`：过滤 history，并从相关集合中排除已存在于 history 的重复点击目标。

简历和主实验使用 `primary`，`novel_only` 只用于新颖性分析。两套结果不得混写。

## 训练信号

### 点击事件

从训练窗口的 impression 中提取 label=`1`：

```text
user_id
news_id
click_time
impression_id
source_split
```

该表是时间衰减热门和带时间协同统计的唯一精确时间来源。history 中的新闻没有逐条时间戳，不能用于精确热门度计算。

### 用户序列

避免把 behaviors 每一行重复携带的 history 多次累计。针对每个训练截止点：

1. 找到用户训练窗口内最早的一条请求；
2. 使用该请求的 history 作为窗口开始前的有序前缀，并标记为左截断历史；
3. 按请求时间和原始行号排序，依次追加训练窗口内每条请求确认的正点击；
4. 不重复追加后续请求 history 中已经由前序点击事件解释的项目；
5. 默认保留真实的重复点击，另记录可选的连续重复压缩策略；
6. 记录序列来源、长度、截止时间和是否左截断。

ItemCF 使用该用户级序列构建共现，不能把每行 history 当作独立完整序列重复计数。

### 双塔样本

每条训练 impression 生成：

```text
user_context = 当前请求 history + 请求上下文
positive_items = 同 impression 的 label=1
exposed_negative_items = 同 impression 的 label=0
```

后续实验比较曝光负样本、曝光负样本加 in-batch negatives，以及可选难负样本。validation/test 目标和候选口径不随训练负采样策略改变。

## 各召回通道的数据边界

### 时间衰减热门

只使用训练截止时间前带时间戳的正点击：

```text
pop_score(item, cutoff) =
    sum(exp(-lambda * (cutoff - click_time)))
```

validation 使用 11 月 13 日结束前的点击；test 使用 11 月 14 日结束前的点击。

### ItemCF

- 基于训练截止时间前的用户级有序点击序列；
- 对超长序列用户做归一化；
- 对相邻行为给予更高权重；
- 输出贡献最大的历史新闻用于解释；
- 不读取 validation/test 标签更新共现矩阵。

### 内容向量

新闻表示可使用 title、abstract、category、subcategory 和实体。用户查询向量由请求自身 history 中的新闻向量聚合，因此用户 ID 未在训练集出现时仍可工作。

内容编码可以读取评估新闻的内容，因为内容在候选可用时可被系统索引；但不得读取评估点击标签。候选资格仍受 `first_seen_time <= request_time` 约束。

### 双塔

用户塔使用 history、类别序列、序列长度和允许的上下文；物品塔使用新闻 ID、类别和内容表示。所有 ID 词表、数值归一化和负采样器只在对应训练窗口拟合。

## 冷启动与分群定义

必须区分：

- `cold_id_user`：user ID 未在训练窗口出现；
- `empty_history_user`：当前请求 history 为空；
- `cold_item`：训练窗口中没有正点击；
- `new_content_item`：无训练交互但具有可编码内容；
- `head_item`、`long_tail_item`：按训练点击次数的固定分位点划分。

test 中 64,193 条请求的 user ID 未在完整官方 train 出现。这是请求行数，不是唯一用户数；因此 ID-only 个性化不能作为 test 主方案，必须具备 history 内容聚合和热门降级。

分位点只在训练窗口统计并冻结，不能根据 validation/test 分布临时调整。

## 数据产物

```text
v2/data/interim/
├── news.parquet
├── news_entities.parquet
├── behaviors_train.parquet
├── behaviors_dev.parquet
├── impression_candidates_train.parquet
├── impression_candidates_dev.parquet
├── entity_embeddings.parquet
└── relation_embeddings.parquet

v2/data/processed/
├── splits/
│   ├── split_manifest.json
│   ├── train_fit_queries.parquet
│   ├── validation_queries.parquet
│   ├── final_train_queries.parquet
│   └── test_queries.parquet
├── recall/
│   ├── train_click_events.parquet
│   ├── final_train_click_events.parquet
│   ├── user_sequences_train.parquet
│   ├── user_sequences_final.parquet
│   ├── validation_targets.parquet
│   ├── test_targets.parquet
│   └── news_availability.parquet
└── catalogs/
    ├── news.parquet
    ├── news_entities.parquet
    ├── entity_embeddings.parquet
    └── relation_embeddings.parquet
```

### Interim 表基本要求

- 保留原始 ID、source split 和原始行号；
- 时间解析为统一 timestamp，但保留原始时间字符串；
- 列表字段使用显式 list 类型，不用逗号拼接字符串；
- embedding 使用固定 `float32[100]`；
- train/dev 重复 news 或 embedding ID 必须检查内容冲突后再合并；
- 所有拒绝或修复记录进入质量报告。

### Split manifest

至少记录：

- raw manifest SHA256；
- 代码版本和配置文件 SHA256；
- 四个数据阶段的精确时间边界；
- 输入/输出/过滤行数；
- 唯一用户数、新闻数、请求数和正负样本数；
- 多点击、冷用户、空历史、重复点击目标和不可评估目标数；
- first-seen 与左截断规则；
- history 去重规则；
- 随机种子。

## 指标

主指标：

- Recall@50、Recall@100；
- HitRate@50、HitRate@100；
- NDCG@50、NDCG@100；
- MRR@100；
- Coverage@100。

分析指标：

- primary 与 novel-only；
- cold ID user、empty history user；
- cold/new-content/head/long-tail item；
- 单点击与多点击请求；
- 候选重叠、独占候选和独占命中；
- 候选规模、索引规模和召回延迟。

所有指标按请求计算后再宏平均，并同时记录有效请求数。若 relevant 集合在某口径下为空，该请求不进入该口径的主平均，但必须计入 `excluded_query_count`。

## 验证与防泄漏测试

实现必须覆盖：

1. 时间边界无重叠且 train < validation < test；
2. validation/test impression 不被拆散；
3. 所有 relevant news 在对应请求的原始 impressions 中 label=`1`；
4. 候选新闻满足 `first_seen_time <= request_time`；
5. 热门度和 ItemCF 不读取 cutoff 之后的点击；
6. train 拟合的词表、分位点和归一化参数不读取 validation/test；
7. 多点击请求完整保留；
8. primary 和 novel-only 的目标过滤规则正确；
9. 点击数加未点击数等于曝光候选数；
10. 重复运行生成相同 split manifest 和产物统计。

## 实施顺序

第一阶段只实现数据解析、切分、点击事件、用户序列、新闻可用性、评估查询和指标输入契约。随后依次实现热门、ItemCF、内容向量、双塔和融合，避免在数据口径未稳定前并行堆叠模型。

## 非目标

- 本阶段不训练排序模型；
- 不使用 MIND dev 调参；
- 不把原始 impressions 当作召回全集；
- 不声称 first-seen 是真实发布时间；
- 不在第一版实现滚动多折时间回测；
- 不修改 raw 文件。
