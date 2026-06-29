# ItemCF 召回计算详解

本文对应 `v2/recall/itemcf.py` 中的 `ItemCF`。它从用户有序点击序列中学习“新闻与新闻之间的行为关联”，然后根据当前请求的历史新闻扩展候选。

## 1. 核心思想

ItemCF 全称为 Item-based Collaborative Filtering。

它回答的问题是：

> 看过新闻 A 的用户，通常还看过哪些新闻？

它不直接分析标题和摘要，而是利用大量用户的共同阅读行为。例如，新闻 A 和新闻 B 的文本不一定相似，但如果很多用户连续阅读它们，ItemCF 仍可能认为它们相关。

## 2. 两个阶段

```text
fit()
训练用户序列
→ 统计局部共现
→ 距离衰减
→ 用户长度降权
→ 归一化相似度
→ 保存每篇新闻的邻居

retrieve()
请求历史新闻
→ 查找每篇历史新闻的邻居
→ 按历史新近性加权
→ 合并相同候选
→ 过滤未来新闻
→ 返回 Top-K
```

## 3. 参数

```python
ItemCF(
    cooc_window=10,
    distance_decay=0.85,
    max_sequence_length=50,
    max_neighbors=200,
    history_decay=0.9,
)
```

| 参数 | 阶段 | 含义 |
| --- | --- | --- |
| `cooc_window` | 训练 | 两篇新闻在序列中最多相隔多少位置才统计共现 |
| `distance_decay` | 训练 | 序列距离越远，共现贡献越小 |
| `max_sequence_length` | 两者 | 每个用户最多使用最近多少篇历史 |
| `max_neighbors` | 训练 | 每篇新闻最多保存多少个相似邻居 |
| `history_decay` | 召回 | 当前请求中越新的历史新闻贡献越大 |

配置中搜索：

```yaml
cooccurrence_windows: [5, 10, 20]
distance_decays: [0.7, 0.85, 1.0]
max_neighbors: 300
recent_history_length: 50
```

## 4. 训练输入

Validation 阶段使用：

```text
v2/data/processed/recall/user_sequences_train.parquet
```

示例：

| user_id | news_ids |
| --- | --- |
| U1 | `[A, B, C]` |
| U2 | `[A, B]` |
| U3 | `[B, D]` |

`news_ids`是按时间排列的点击序列。

## 5. 用户长度权重

每个用户序列先计算：

$$
w_u=\frac{1}{\log(2+L_u)}
$$

其中 \(L_u\) 是有效序列长度。

代码：

```python
user_weight = 1.0 / math.log(2.0 + len(encoded))
```

作用是防止超长序列用户产生大量新闻组合，支配共现统计。

例如：

$$
L=2,\quad w=\frac{1}{\log4}\approx0.721
$$

$$
L=10,\quad w=\frac{1}{\log12}\approx0.402
$$

长序列仍然参与训练，但每个共现对的贡献较小。

## 6. 新闻出现强度

对每个用户序列：

```python
for item in set(encoded):
    counts[item] += user_weight
```

所以：

$$
count(i)=\sum_{u:i\in sequence_u}w_u
$$

同一用户重复点击同一新闻时，`counts`只增加一次，因为使用了`set(encoded)`。

## 7. 局部窗口和距离衰减

假设：

```text
序列：[A, B, C, D]
cooc_window=2
```

统计：

```text
A-B，距离1
A-C，距离2
B-C，距离1
B-D，距离2
C-D，距离1
```

不统计A-D，因为距离3超过窗口。

共现贡献：

$$
\Delta cooc(i,j)
=w_u\times distance\_decay^d
$$

其中 \(d\) 是两篇新闻的位置距离。

代码同时更新两个方向：

```python
cooc[left_item][right_item] += weight
cooc[right_item][left_item] += weight
```

所以当前相似关系是对称的，不区分“先A后B”和“先B后A”。

## 8. 归一化相似度

最终相似度：

$$
sim(i,j)=
\frac{cooc(i,j)}
{\sqrt{count(i)\times count(j)}}
$$

它借用了余弦相似度的归一化形式。

分子表示两篇新闻共同出现得有多强；分母消除两篇新闻自身热门程度的影响，避免热门新闻与所有新闻都显得相似。

这里不是标准0/1点击向量的严格余弦，因为：

- `counts`带用户长度权重；
- `cooc`还带序列距离衰减；
- 重复出现可能产生多次共现。

因此更准确的名称是“余弦形式的归一化加权共现分数”。

## 9. 完整训练手算

训练序列：

```text
U1：[A, B, C]
U2：[A, B]
```

参数：

```text
cooc_window=2
distance_decay=0.5
```

### 9.1 用户权重

$$
w_1=\frac{1}{\log5}\approx0.621
$$

$$
w_2=\frac{1}{\log4}\approx0.721
$$

### 9.2 出现强度

$$
count(A)=0.621+0.721=1.342
$$

$$
count(B)=0.621+0.721=1.342
$$

$$
count(C)=0.621
$$

### 9.3 共现分数

A-B在两个用户中距离都是1：

$$
cooc(A,B)
=0.621\times0.5+0.721\times0.5
=0.671
$$

A-C只在U1中出现，距离2：

$$
cooc(A,C)=0.621\times0.5^2\approx0.155
$$

B-C只在U1中出现，距离1：

$$
cooc(B,C)=0.621\times0.5\approx0.311
$$

### 9.4 归一化

$$
sim(A,B)=
\frac{0.671}{\sqrt{1.342\times1.342}}
\approx0.500
$$

$$
sim(A,C)=
\frac{0.155}{\sqrt{1.342\times0.621}}
\approx0.170
$$

$$
sim(B,C)=
\frac{0.311}{\sqrt{1.342\times0.621}}
\approx0.340
$$

所以：

```text
A最相似：B 0.500，其次C 0.170
B最相似：A 0.500，其次C 0.340
```

## 10. 邻居截断

每篇新闻的邻居按：

```text
相似度降序
相同分数时新闻索引升序
```

排序，只保存前`max_neighbors`个。

训练产物近似为：

```python
neighbors[A] = [(B, 0.500), (C, 0.170)]
neighbors[B] = [(A, 0.500), (C, 0.340)]
```

实际检索使用`neighbor_arrays`中的紧凑NumPy数组。

## 11. 请求召回

假设当前请求历史：

```text
[A, B]
```

`history_decay=0.9`，则：

```text
A权重：0.9
B权重：1.0
```

候选C同时由A和B贡献：

$$
A\rightarrow C:
0.170\times0.9=0.153
$$

$$
B\rightarrow C:
0.340\times1.0=0.340
$$

总分：

$$
score(C)=0.153+0.340=0.493
$$

一般公式：

$$
score(c)=
\sum_{h\in history}
sim(h,c)\times
history\_decay^{n-position(h)-1}
$$

## 12. 候选合并与解释新闻

同一候选可能由多篇历史新闻召回。代码使用：

```python
np.unique(..., return_inverse=True)
np.bincount(..., weights=contributions)
```

聚合总分。

`reason_indices`保存最大单次贡献对应的历史新闻。

在上例中：

```text
C总分：0.493
最大单次贡献：B→C的0.340
reason=C由B解释
```

可以展示为：

```text
因为你看过B，所以推荐C
```

需要注意，解释新闻只保留一个，但候选总分是所有历史贡献之和。

## 13. 时间过滤

请求召回时要求：

$$
first\_seen(candidate)\le request\_time
$$

未来新闻会在分数聚合前被删除，防止离线数据穿越。

## 14. 空历史和未知历史

如果：

```text
history_news_ids=[]
```

或者历史新闻都不在Catalog中，则没有可扩展邻居，返回：

```text
news_indices=[-1,...,-1]
scores=[-inf,...,-inf]
```

## 15. 优点和局限

### 优点

- 不需要神经网络训练；
- 可以发现文本不同但行为相关的新闻；
- 结果可解释，可以返回贡献历史新闻；
- 对已有点击序列的用户效果通常较好。

### 局限

- 新新闻没有行为共现时难以召回；
- 完全空历史用户没有结果；
- 相似关系是双向的，不能表达严格方向性；
- 当前实现可能重新召回用户已经读过的新闻；
- 参数较多，窗口和衰减需要Validation选取。

## 16. 调试检查点

1. 检查输入序列是否按时间排列；
2. 检查是否只取最近`max_sequence_length`篇；
3. 手算一个用户的`user_weight`；
4. 检查窗口外新闻对是否没有进入`cooc`；
5. 检查距离1的贡献是否大于距离2；
6. 检查归一化分母是否使用两个`counts`的几何平均；
7. 查看`model.neighbors[catalog.index_of("A")]`；
8. 对固定query拆出每个历史新闻的候选贡献；
9. 检查同一候选是否正确求和；
10. 检查`reason_indices`是否对应最大单次贡献；
11. 检查未来新闻是否被过滤。

核心代码位置：

- `v2/recall/itemcf.py:40`：拟合item-item相似度；
- `v2/recall/itemcf.py:89`：按请求历史召回；
- `v2/tests/test_recall_classical.py`：距离衰减和解释新闻测试。

