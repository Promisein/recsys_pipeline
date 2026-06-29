# 第 1 章：MovieLens 数据理解与样本构造

## 本章目标

理解原始评分数据如何变成推荐系统训练样本。推荐系统不是直接拿评分表训练模型，而是要先定义业务目标、标签、训练集、测试集和线上评估集。

这个项目把 MovieLens 的显式评分转换为隐式反馈：

- 评分大于 3：正样本。
- 评分小于等于 3：负样本。

然后按用户行为时间序列切分：

- 每个用户最后 10 条行为作为 online evaluation。
- 剩余行为中前 80% 作为 offline train。
- 剩余行为中后 20% 作为 offline test。

## 你要做什么

1. 阅读 `offline/preprocess/s1_data_split.py`。
2. 理解 `ratings.dat` 的字段含义。
3. 跑通样本切分脚本。
4. 检查输出文件 `offline_imp.csv` 和 `online_imp.csv`。
5. 统计正负样本比例、用户数量、item 数量、每个用户行为数量分布。

## 详细步骤

1. 进入预处理目录：

```bash
cd offline/preprocess
python s1_data_split.py
```

2. 观察输出：

- `data_exchange_center/offline/common/offline_imp.csv`
- `data_exchange_center/offline/common/online_imp.csv`

3. 用 pandas 做基础统计：

```python
import pandas as pd

offline = pd.read_csv("data_exchange_center/offline/common/offline_imp.csv")
online = pd.read_csv("data_exchange_center/offline/common/online_imp.csv")

print(offline.shape)
print(online.shape)
print(offline["label"].value_counts(normalize=True))
print(offline["userid"].nunique(), offline["itemid"].nunique())
print(offline.groupby("userid")["itemid"].count().describe())
```

4. 重点理解 `split_data(x)`：

- 它不是随机切分。
- 它按每个用户的时间顺序切分。
- 这样更接近真实场景：用过去预测未来。

## 本章产出物

- `offline_imp.csv` 和 `online_imp.csv` 的统计报告。
- 一张“样本切分流程图”。
- 一段你自己的解释：为什么不能随机切分用户行为数据？

## 验收标准

你需要能回答：

1. 为什么把评分转成点击/未点击形式？
2. 为什么按时间切分比随机切分更合理？
3. `offline test` 和 `online evaluation` 有什么区别？
4. 如果正负样本严重不均衡，会影响什么？

## 二次改造建议

可以补充一个脚本 `analysis/data_profile.py`，输出：

- 用户数。
- item 数。
- 行为数。
- 正负样本比例。
- 用户行为次数分布。
- item 被交互次数分布。

这类数据画像非常适合放进项目报告。

## 简历表达

> 基于 MovieLens 用户评分日志构造隐式反馈样本，按照用户行为时间序列划分训练集、测试集和线上评估集，避免随机切分导致的未来信息泄露。

