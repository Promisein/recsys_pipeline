# 第 5 章：排序特征工程与类 DeepFM 模型

## 本章目标

理解排序阶段和召回阶段的区别。

召回负责从大量 item 中快速找出几百个候选；排序负责对候选 item 做更精细的打分，输出最终推荐列表。

本项目排序模型使用 sparse 特征、multi-hot 特征和 dense 行为统计特征，模型结构接近 `sparse FM + dense MLP`，README 中也说明它不是严格意义上的 DeepFM。

## 你要做什么

1. 阅读 `offline/rank/s1_feature_engi.py`。
2. 阅读 `offline/rank/s2_model_train.py`。
3. 理解特征类型：
   - one-hot：userid、itemid、gender、age、occupation。
   - multi-hot：电影 genres。
   - dense：用户历史行为统计。
4. 跑通特征工程和排序模型训练。
5. 记录 AUC 和模型结构。

## 详细步骤

1. 生成排序特征：

```bash
cd offline/rank
python s1_feature_engi.py
```

2. 关注输出：

- `train_data.csv`
- `test_data.csv`
- `user_entity.csv`
- `item_entity.csv`
- `feat_meta.pkl`

3. 训练排序模型：

```bash
python s2_model_train.py --epoch 20 --device cpu
```

4. 关注模型参数：

```python
DeepFactorizationMachineModel(
    sparse_id_dims,
    sparse_side_dims,
    dense_dim,
    embed_dim=16,
    embed_dim_side=2,
    mlp_dims=(4,),
    dropout=0.2
)
```

5. 记录每轮 AUC。

## 本章产出物

- 排序训练集和测试集。
- 特征元数据 `feat_meta.pkl`。
- 排序模型文件 `deepfm.pt`。
- AUC 曲线或训练日志。
- 一份特征说明表。

## 验收标准

你需要能回答：

1. 召回模型和排序模型训练目标有什么不同？
2. sparse 特征为什么需要 embedding？
3. dense 特征为什么要标准化？
4. AUC 是什么？为什么排序模型常用 AUC？
5. 为什么这个项目里的模型不是严格 DeepFM？

## 二次改造建议

建议你增加一个实验对比表：

| 实验 | 特征 | 模型 | AUC |
|---|---|---|---|
| baseline | userid + itemid | FM | ... |
| exp1 | 加 user side info | FM/MLP | ... |
| exp2 | 加 item genres | FM/MLP | ... |
| exp3 | 加历史行为 dense 特征 | 类 DeepFM | ... |

这个表比单纯说“我训练了 DeepFM”更有说服力。

## 简历表达

> 构建排序阶段特征工程，融合用户属性、item 属性、genre multi-hot 特征和用户历史行为统计特征，训练类 DeepFM 排序模型并使用 AUC 评估排序效果。

