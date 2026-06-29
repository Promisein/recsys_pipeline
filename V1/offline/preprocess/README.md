# 预处理模块

负责 MovieLens 1M 原始数据的加载、清洗、样本划分、标签构造与特征生成。

---

## s1_data_split.py —— 数据划分脚本

### 做了什么

1. 加载 `ratings.dat` 原始评分数据（UserID / MovieID / Rating / Timestamp）
2. 将显式评分转为隐式反馈标签：评分 > 3 → 正样本（label=1），评分 ≤ 3 → 负样本（label=0）
3. 对每个用户按时间戳排序后，执行时序分层划分：
   - 每个用户最后 10 条行为 → 线上仿真集（istest=2）
   - 剩余行为的前 80% → 离线训练集（istest=0）
   - 剩余行为的后 20% → 离线测试集（istest=1）

### 产物

| 产物 | 路径 | 格式 | 内容 |
|------|------|------|------|
| `offline_imp.csv` | `data_exchange_center/offline/common/` | CSV | 离线训练+测试集，列=[userid, itemid, ts, label, istest] |
| `online_imp.csv` | `data_exchange_center/offline/common/` | CSV | 线上仿真数据，列=[userid, itemid, ts, label] |

### 运行依赖

- 无前置步骤（直接读取原始 `ratings.dat`）

---

## s2_term_trans.py —— 用户标签 / 物品标签 / 行为特征构造

### 做了什么

1. 加载 `movies.dat` 和 `offline_imp.csv`
2. 构造三个关键特征文件，核心是 **point-in-time join** 概念：
   - 离线训练用的行为级特征（`imp_term.pkl`）必须使用行为发生时刻 **之前** 的特征
   - 线上服务用的用户特征（`user_term.pkl`）和物品特征（`item_term.pkl`）使用 **最新** 的特征
3. 通过滑动窗口（最近 10 次行为）统计每个用户对各类型标签的偏好（出现次数 + 正反馈标签和）
4. 行为级特征使用队列模拟时间推进，保证不引入未来信息

### 产物

| 产物 | 路径 | 格式 | 内容 |
|------|------|------|------|
| `user_filter_term.pkl` | `data_exchange_center/offline/common/` | Pickle Dict | `{userid: [itemid1, itemid2, ...]}` 每个用户历史交互过的全部物品，线上召回时用于过滤 |
| `imp_term.pkl` | `data_exchange_center/offline/common/` | Pickle Dict | `{queryid: {genre_code: [次数, 正标签和]}}` 每条行为发生时刻的实时类型偏好，**仅用于离线模型训练** |
| `user_term.pkl` | `data_exchange_center/offline_to_online/recall/` | Pickle Dict | `{userid: {genre_code: [次数, 正标签和]}}` 每个用户最新（统计到最近一条行为）的类型偏好，**用于线上服务和标签召回** |
| `item_term.pkl` | `data_exchange_center/offline_to_online/recall/` | Pickle Dict | `{itemid: set(genre_codes)}` 每部电影的类型标签集合，**用于构建倒排索引和 ES 入库** |

### 运行依赖

- 必须先运行 `s1_data_split.py`
