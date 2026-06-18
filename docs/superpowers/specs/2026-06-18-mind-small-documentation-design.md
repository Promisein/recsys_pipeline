# MIND-small 数据文档与 Manifest 设计

## 目标

为 `v2` 建立独立说明文档目录，基于本地实际下载的 MIND-small train/dev 文件生成可复核的数据 manifest，并编写覆盖所有原始字段、用途和后续处理规范的数据字典。

## 输出结构

```text
v2/
├── docs/
│   ├── README.md
│   └── MIND-small数据字典与处理规范.md
└── data/
    └── manifests/
        └── mind_small_manifest.json
```

`v2/docs/` 只存放面向开发者的说明材料；机器可读的数据身份与统计信息继续放在既有的 `v2/data/manifests/`。

## Manifest 结构

`mind_small_manifest.json` 使用 UTF-8 JSON，至少包含：

- 数据集名称、版本和生成时间；
- 官方来源页 `https://msnews.github.io/`；
- train/dev ZIP 的官方直接下载 URL；
- 下载日期，以本地 ZIP 文件最后修改日期为依据，并明确该口径；
- 每个 ZIP 和解压文件的相对路径、字节数、SHA256 与行数；
- train/dev 分别统计的唯一用户数、唯一新闻数、行为行数、曝光候选数、点击数和未点击数；
- combined 汇总，其中用户和新闻跨 split 去重；
- 数据质量计数，包括列数异常、空用户、空历史、空曝光、非法曝光标签和引用不到新闻表的 news ID；
- raw 层过滤规则。

raw 层不删除或改写任何记录。统计时仅解析并报告异常；真正的过滤、映射和样本构造放在后续 interim/processed 流程中。

## 统计定义

- `behavior_rows`：`behaviors.tsv` 物理数据行数，也代表 impression 请求记录数。
- `impression_candidates`：所有 `impressions` 字段中 `news_id-label` token 的总数。
- `clicks`：曝光 token 中 label 为 `1` 的数量。
- `non_clicks`：曝光 token 中 label 为 `0` 的数量。
- `unique_users`：对应统计范围内 `user_id` 去重数量。
- `unique_news`：对应 `news.tsv` 的 `news_id` 去重数量。
- combined 用户和新闻使用 train/dev 集合并集，不直接相加。
- 文件行数按二进制流中的换行记录统计，并处理末行无换行情况。

## 数据字典范围

文档详细解释以下原始输入：

1. `behaviors.tsv`：impression ID、user ID、time、history、impressions。
2. `news.tsv`：news ID、category、subcategory、title、abstract、URL、title entities、abstract entities。
3. `entity_embedding.vec`：实体 ID 和知识图谱实体向量。
4. `relation_embedding.vec`：关系 ID 和知识图谱关系向量。

每个字段说明原始格式、业务含义、推荐系统用途、质量风险、建议数据类型以及后续处理方式。文档还说明时间切分、曝光负样本、历史截断、文本与实体解析、缺失值、防泄漏、train/dev 使用边界和推荐特征流向。

## 来源与证据

字段说明优先采用 MIND 官方页面、官方发布文件和本地样本相互核对。若官方网页无法自动访问，文档明确保留官方链接，并以本地文件的实际列数、JSON 结构和向量维度作为可复核证据，不虚构未出现在数据中的字段。

## 验证

1. 检查 train/dev 所有预期文件存在。
2. 复算所有文件 SHA256 并与 manifest 一致。
3. 验证 JSON 可由 Python 标准库解析。
4. 验证点击数、未点击数之和等于曝光候选数。
5. 验证 combined 去重计数使用集合并集。
6. 抽样检查 behaviors、news、entity embedding 和 relation embedding 的列结构。
7. 检查文档不包含未执行的模型效果或虚构统计。

## 非目标

- 不修改 raw 文件。
- 不在本次任务中生成 interim/processed 数据。
- 不做时间切分、负采样或模型训练。
- 不把文件下载时间误写成数据采集时间或官方发布日期。
