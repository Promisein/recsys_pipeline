# 召回模块

实现标签召回（基于类型匹配）和向量召回（基于 FM 矩阵分解），两种召回策略分别产出的 user/item 向量和数据最终导入 Redis 和 Elasticsearch 用于线上服务。

---

## s1_term_recall.py —— 标签召回与离线评估

### 做了什么

1. 加载 `user_term.pkl`、`item_term.pkl`、`user_filter_term.pkl`、`online_imp.csv`
2. 构建 **标签 → 物品列表** 倒排索引（genre → [itemid, ...]）
3. 对每个用户执行标签召回：
   - 通过倒排索引 O(1) 查找用户兴趣标签对应的候选物品
   - 用正反馈率作为标签权重对候选物品打分（越喜欢的标签权重越高）
   - 过滤用户历史已交互物品，排序后截断 TopK
4. 用 `online_imp.csv` 中 label=1 的数据作为 ground truth，计算 **HitRate@K**、**Recall@K**、**Precision@K**
5. 输出召回样例，展示"用户喜欢 XX 类型 → 召回 YY 电影"的可解释链路

### 产物

| 产物 | 路径 | 格式 | 内容 |
|------|------|------|------|
| 评估指标打印 | 控制台 | 文本 | HitRate@K / Recall@K / Precision@K（含趋势分析） |
| `term_recall_metrics.png` | `offline/recall/outputs/` | PNG 图片 | 三项指标随 K 值变化的趋势折线图 |
| 召回样例 | 控制台 | 文本 | Top10 召回结果及命中情况 |

### 运行依赖

- 必须先运行 `offline/preprocess/s2_term_trans.py`

---

## s2_vector_recall.py —— FM 向量召回模型训练

### 做了什么

1. 使用 MFModel（基于 PyTorch Embedding 的矩阵分解模型），仅使用 userid 和 itemid 两个特征
2. 训练 FM（Factorization Machine），AUC = 0.8081
3. 从训练好的模型中提取 user embedding 和 item embedding（16 维）
4. 保存模型 checkpoint 和向量数据，后续用于 Redis（用户向量）+ ES（物品向量索引）

### 产物

| 产物 | 路径 | 格式 | 内容 |
|------|------|------|------|
| `fm.pt` | `data_exchange_center/offline/recall/` | PyTorch Pickle | 训练好的 MFModel 模型 checkpoint |
| `user_vector.pkl` | `data_exchange_center/offline_to_online/recall/` | Pickle List | `{userid: [v1, v2, ..., v16]}` 每个用户的 16 维 embedding |
| `item_vector.pkl` | `data_exchange_center/offline_to_online/recall/` | Pickle List | `{itemid: [v1, v2, ..., v16]}` 每个物品的 16 维 embedding |

### 运行依赖

- 必须先运行 `offline/preprocess/s1_data_split.py`

### 注意事项

- s1_term_recall.py 聚焦于 **离线评估**，不产生线上服务所需的文件（线上用的 user_term/item_term 已由 s2_term_trans.py 产出）
- s2_vector_recall.py 产生线上服务所需的向量文件（user_vector.pkl → Redis / item_vector.pkl → ES）
