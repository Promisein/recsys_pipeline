# 排序模块

负责特征工程（one-hot / multi-hot / dense 三类特征）和 DeepFM 排序模型训练。

---

## s1_feature_engi.py —— 特征工程脚本

### 做了什么

1. 加载用户画像（`users.dat`）、电影元数据（`movies.dat`）、离线交互数据（`offline_imp.csv`）、行为级/用户级/物品级标签特征（三个 `.pkl`）
2. 构造三类特征：
   - **One-hot 特征（稀疏 ID 类）**：userid、itemid、gender、age、occupation —— 通过 `get_one_hot_feat()` 编码为从 0 开始的连续整数
   - **Multi-hot 特征（稀疏 Side 类）**：item 的 genres 拆成 18 个独立的 0/1 二值特征（`item_g1` ~ `item_g18`）
   - **Dense 特征（稠密统计类）**：基于 point-in-time join 的用户行为统计特征 —— 每个 genre 的曝光次数（`_imp`）和正反馈次数（`_clk`），共 36 维（18 genres × 2 统计量）
3. 对 dense 特征做 Z-score 标准化（mean=0, std=1）
4. 生成 `feat_meta.pkl`，记录每个特征的位置编号与类别数，供模型训练和 Triton 推理时解析特征布局

### 产物

| 产物 | 路径 | 格式 | 内容 |
|------|------|------|------|
| `train_data.csv` | `data_exchange_center/offline/rank/` | CSV | 离线训练集，含全部 59 维特征 + queryid + label |
| `test_data.csv` | `data_exchange_center/offline/rank/` | CSV | 离线测试集，含全部 59 维特征 + queryid + label |
| `user_entity.csv` | `data_exchange_center/offline_to_online/rank/` | CSV | 线上用的用户特征表（sparse + dense），**不含 label** |
| `item_entity.csv` | `data_exchange_center/offline_to_online/rank/` | CSV | 线上用的物品特征表（sparse），**不含 label** |
| `feat_meta.pkl` | `data_exchange_center/offline_to_online/rank/` | Pickle Dict | 特征元信息，记录每个字段的编号、类别数、属于 user/item、sparse/dense |

### 运行依赖

- 必须先运行 `offline/preprocess/s1_data_split.py` 和 `s2_term_trans.py`

---

## s2_model_train.py —— DeepFM 排序模型训练

### 做了什么

1. 加载 `train_data.csv`、`test_data.csv` 和 `feat_meta.pkl`
2. 构建 DeepFactorizationMachineModel：
   - 稀疏 ID 特征（userid/itemid）→ 高维 Embedding（16 维）
   - 稀疏 Side 特征（genres 的 18 个二值特征）→ 低维 Embedding（2 维）
   - FM 层对稀疏特征做二阶交叉
   - Dense MLP 对稠密特征做非线性变换（隐层 [4]）
   - 注：原始 DeepFM 的 Deep Embedding 部分因效果下降已被移除，模型实际 = **sparse FM + dense MLP**
3. 训练 100 个 epoch（batch_size=1024, lr=0.001, BCELoss, Adam），Early Stop（5 轮不提升）
4. 测试集 AUC = 0.8206

### 产物

| 产物 | 路径 | 格式 | 内容 |
|------|------|------|------|
| `deepfm.pt` | `data_exchange_center/offline/rank/` | PyTorch Pickle | 训练好的 DeepFM 模型 checkpoint（后续转 ONNX 进 Triton） |

### 运行依赖

- 必须先运行 `s1_feature_engi.py`

### 特征布局（模型输入 Tensor 列顺序）

```
[userid, itemid] [gender, age, occupation, item_g1~g18] [user_g1_imp, user_g1_clk, ...user_g18_imp, user_g18_clk]
 ←─── 稀疏 ID ──→ ←────────── 稀疏 Side ─────────────→ ←────────────── dense (36维) ────────────────→
```

此顺序在 `feat_meta.pkl` 中定义，**训练和 Triton 推理时保持一致**。
