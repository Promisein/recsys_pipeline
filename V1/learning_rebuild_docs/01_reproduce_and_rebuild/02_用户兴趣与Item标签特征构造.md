# 第 2 章：用户兴趣与 Item 标签特征构造

## 本章目标

理解用户兴趣特征和 item 标签特征是如何从历史行为中构造出来的。

本项目用电影类型 `genres` 作为 item 标签，并基于用户最近行为构造用户兴趣画像。这里最重要的概念是 point-in-time join，也就是构造训练样本时只能使用行为发生之前的特征。

## 你要做什么

1. 阅读 `offline/preprocess/s2_term_trans.py`。
   1. 理解 `GENRES_MAPPING`。

2. 跑通用户兴趣和 item 标签生成脚本。
3. 检查生成的 pickle 文件。
4. 搞清楚 `imp_term.pkl`、`user_term.pkl`、`item_term.pkl` 的区别。

## 详细步骤

1. 执行脚本：

```bash
cd offline/preprocess
python s2_term_trans.py
```

2. 关注输出文件：

- `user_filter_term.pkl`：用户历史交互 item，用于线上过滤已看过内容。
- `imp_term.pkl`：离线训练样本对应的 point-in-time 用户兴趣。
- `user_term.pkl`：线上使用的最新用户兴趣。
- `item_term.pkl`：item 对应的类型标签。

3. 用 Python 抽样查看：

```python
import pickle

imp = pickle.load(open("data_exchange_center/offline/common/imp_term.pkl", "rb"))
user = pickle.load(open("data_exchange_center/offline_to_online/recall/user_term.pkl", "rb"))
item = pickle.load(open("data_exchange_center/offline_to_online/recall/item_term.pkl", "rb"))

print(list(imp.items())[:3])
print(list(user.items())[:3])
print(list(item.items())[:3])
```

4. 理解 `update_genre_dict`：

- 第一个数字：该 genre 在窗口内出现次数。
- 第二个数字：该 genre 对应正反馈次数。

5. 理解滑动窗口：

- `LAST_N_GENRE_CNT = 10`
- 只统计用户最近一段历史行为，避免太久以前的兴趣污染当前兴趣。

## 本章产出物

- 用户兴趣样例表。
- item 标签样例表。
- point-in-time join 的解释文档。

## 验收标准

你需要能回答：

1. `imp_term.pkl` 和 `user_term.pkl` 为什么不能混用？
2. 什么是特征泄露？
3. 为什么用户兴趣要用最近窗口，而不是全量历史？
4. item 标签召回和用户兴趣画像之间是什么关系？

## 二次改造建议

可以把用户兴趣从简单计数升级为权重兴趣：

- 最近行为权重更高。
- 正反馈权重高于负反馈。
- 按 genre 点击率排序取 top N。

示例：

```text
score(genre) = positive_count / impression_count * log(1 + impression_count)
```

这样你可以在简历中写“构建用户短期兴趣画像，并设计基于行为频次和正反馈率的兴趣权重”。

## 简历表达

> 基于用户历史行为构造 point-in-time 用户兴趣特征，区分离线训练特征与线上最新特征，避免特征泄露，并使用 item genre 标签构建用户兴趣画像。

