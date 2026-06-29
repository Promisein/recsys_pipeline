# TorchFM —— FM 系列算法 PyTorch 实现

基于 [pytorch-fm](https://github.com/rixwew/pytorch-fm) 改造。原始仓库有两个主要局限：

1. 只支持 sparse 特征，不支持 dense 特征
2. 所有 sparse 特征只能设为相同 embedding 维度（违反 "ID embedding 应高维、Side embedding 应低维" 的直觉）

本模块对其做了扩展，使其同时支持 dense 特征和不同维度的 sparse embedding。

---

## model.py —— 模型定义

| 类 | 作用 | 输入 | 输出 |
|-----|------|------|------|
| `FeaturesLinear` | 稀疏特征的一阶线性组合（线性回归部分）：每个字段 Embedding → 求和 + bias | `(batch, num_fields)` Long | `(batch, 1)` |
| `FeaturesEmbedding` | 稀疏特征的 Embedding 查表：用 offsets 机制将所有字段映射到同一张 Embedding 表中，支持不同字段不同维度 | `(batch, num_fields)` Long | `(batch, num_fields, embed_dim)` |
| `FactorizationMachine` | FM 二阶交叉核心算子：计算 ∑(⟨v_i, v_j⟩)，等价于 0.5 × (sum² − sum_of_squares). 支持多个不同维度的 Embedding 列表输入 | `(batch, num_fields, embed_dim)` 或 List | `(batch, 1)` |
| `MultiLayerPerceptron` | 全连接 MLP：线性层 → BN → ReLU → Dropout 堆叠，处理 dense 特征 | `(batch, input_dim)` Float | `(batch, 1)` |
| `FactorizationMachineModel` | 标准 FM 模型：Linear + FM(Embedding) → sigmoid | `(batch, num_fields)` Long | `(batch,)` |
| `DeepFactorizationMachineModel` | **本项目的排序模型**：支持 ID/Side 不同维度 Embedding + dense MLP. 注意原始 DeepFM 的 Deep Embedding 层因拖累效果已被移除，模型结构实际是 sparse FM + dense MLP | `(batch, N_sparse+N_dense)` | `(batch,)` |

---

## train.py —— 训练工具

| 类/函数 | 作用 |
|---------|------|
| `EarlyStopper` | 早停控制器：记录最佳 AUC + 保存模型 checkpoint，连续 `num_trials` 轮不提升则终止 |
| `torch_train()` | 单 epoch 训练循环：前向 → BCELoss → 反向传播 → Adam 更新，带 tqdm 进度条 |
| `torch_test()` | 单 epoch 评估：全量测试集推理 → 计算 AUC |
| `MLDataSet` | 自定义 Dataset 类：将 DataFrame 拆分为 x（特征列）/ y（label 列），供 DataLoader 批量读取 |

---

### 运行依赖

- 仅被 `offline/rank/s2_model_train.py` 和 `offline/recall/s2_vector_recall.py` 通过 import 调用，不独立运行

### 参考

原仓库：[pytorch-fm](https://github.com/rixwew/pytorch-fm) ｜ 文档：<https://rixwew.github.io/pytorch-fm/>
