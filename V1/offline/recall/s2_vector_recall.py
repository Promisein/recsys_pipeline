import sys
import os

# 将项目根目录加入 Python 搜索路径，保证从 offline/recall 目录直接运行时，
# 也能正确 import data_exchange_center 里的常量和路径配置。
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
import pickle
import torch
import tqdm
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
from data_exchange_center.constants import *
from data_exchange_center.paths import OFFLINE_IMP_PATH, USER_VECTOR_PATH, ITEM_VECTOR_PATH, RECALL_MODEL_PTH_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "offline" / "recall" / "outputs"
LOSS_PLOT_PATH = OUTPUT_DIR / "vector_recall_loss.png"
ROC_PLOT_PATH = OUTPUT_DIR / "vector_recall_roc_auc.png"


def load_data():
    """
    加载 s1_data_split.py 产出的离线交互样本。

    offline_imp.csv 的核心字段：
    - userid：用户 ID。
    - itemid：电影/item ID。
    - ts：行为时间戳。
    - label：隐式反馈标签，rating > 3 为 1，否则为 0。
    - istest：离线训练/测试划分标记，0 表示训练集，1 表示测试集。
    """
    offline_imp = pd.read_csv(OFFLINE_IMP_PATH)
    return offline_imp


def select_device():
    """
    选择训练设备。

    - 如果当前 PyTorch 能检测到 CUDA，则优先使用 GPU。
    - 否则回退到 CPU，保证没有 GPU 的机器也能正常运行脚本。
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_loss_curve(batch_losses, epoch_losses, output_path=LOSS_PLOT_PATH):
    """
    绘制训练 loss 曲线。

    - batch_losses：每个 mini-batch 的 BCE loss，适合观察训练过程中的细粒度波动。
    - epoch_losses：每个 epoch 的平均 BCE loss，适合观察整体收敛趋势。
    """
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(range(1, len(batch_losses) + 1), batch_losses, linewidth=1)
    axes[0].set_title("Batch Training Loss")
    axes[0].set_xlabel("Batch Step")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(range(1, len(epoch_losses) + 1), epoch_losses, marker="o", linewidth=2)
    axes[1].set_title("Epoch Average Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Average BCE Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_roc_curves(roc_records, output_path=ROC_PLOT_PATH):
    """
    绘制每个 epoch 在测试集上的 ROC-AUC 曲线。

    roc_records 中每个元素包含：
    - epoch：当前 epoch 编号。
    - fpr：false positive rate 数组。
    - tpr：true positive rate 数组。
    - auc：当前 epoch 的 AUC 标量。
    """
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    for record in roc_records:
        ax.plot(
            record["fpr"],
            record["tpr"],
            linewidth=1.5,
            label=f"epoch {record['epoch']} AUC={record['auc']:.4f}",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="random")
    ax.set_title("ROC-AUC Curves by Epoch")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


class MFModel(torch.nn.Module):
    """
    用于向量召回的矩阵分解模型。

    模型思想：
    - 给每个用户学习一个 embedding 向量 P[user]。
    - 给每个 item 学习一个 embedding 向量 Q[item]。
    - 用户和 item 的匹配分数用向量点积表示。
    - 点积越大，表示模型认为用户越可能喜欢该 item。

    训练完成后：
    - P 会保存为 user_vector.pkl，作为线上用户向量。
    - Q 会保存为 item_vector.pkl，作为线上 item 向量。
    - 在线召回时可以用用户向量在 ES / 向量索引中找近邻 item。
    """
    def __init__(self, user_cnt, item_cnt):
        super().__init__()
        # 用户 embedding 矩阵，shape = [用户 ID 上限 + 1, embedding 维度]。
        # 这里使用 MAX_USERID + 1，是因为 MovieLens 的 userid 从 1 开始，保留 0 号位避免越界。
        self.P = torch.nn.Embedding(user_cnt, RECALL_EMB_DIM)

        # item embedding 矩阵，shape = [item ID 上限 + 1, embedding 维度]。
        # itemid 同样从 1 开始，因此使用 MAX_ITEMID + 1。
        self.Q = torch.nn.Embedding(item_cnt, RECALL_EMB_DIM)

        # Xavier 初始化让 embedding 初始分布更稳定，避免初始值过大或过小影响训练。
        torch.nn.init.xavier_uniform_(self.P.weight.data)
        torch.nn.init.xavier_uniform_(self.Q.weight.data)

    def forward(self, x):
        """
        前向计算用户-item 的匹配概率。

        参数：
        - x: shape = [batch_size, 2]，第 0 列是 userid，第 1 列是 itemid。

        返回：
        - sigmoid(user_embedding · item_embedding)，取值范围 0~1。
        """
        # Embedding 层要求索引是整数类型；输入由 DataFrame 转 Tensor 后可能是 float。
        # 这里转成 long，兼容 CPU/GPU 上的 Embedding 索引要求。
        x = x.to(torch.long)
        user, item = x[:, 0], x[:, 1]

        # 查表得到当前 batch 的用户向量和 item 向量。
        u_emb = self.P(user)
        i_emb = self.Q(item)

        # 矩阵分解的核心打分：用户向量和 item 向量按维度相乘后求和，即点积。
        y = torch.sum(torch.multiply(u_emb, i_emb), dim=1)

        # 用 sigmoid 把点积分数压到 0~1，便于用 BCELoss 拟合二分类 label。
        return torch.sigmoid(y)


if __name__ == '__main__':
    # 固定随机种子，尽量保证每次训练结果可复现。
    # 注意：不同 PyTorch / CUDA / CPU 环境下仍可能有细微差异。
    seed = 123
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms = True
    device = select_device()
    print(f"training device: {device}")

    # 读取离线行为数据，并按 s1_data_split.py 中的 istest 划分训练集和测试集。
    offline_imp = load_data()
    train_data = offline_imp[offline_imp[ISTEST] == 0].reset_index(drop=True)
    test_data = offline_imp[offline_imp[ISTEST] == 1].reset_index(drop=True)

    # embedding 表大小使用全局最大 ID + 1。
    # 这样可以直接用原始 userid/itemid 作为 embedding 索引，不需要额外做 ID 重映射。
    user_cnt, item_cnt = MAX_USERID+1, MAX_ITEMID+1

    # 构建一个用户-item 正反馈矩阵。
    # 当前脚本里这个矩阵没有参与训练，更多是保留给后续做全量召回评估、
    # 正样本过滤或相似度检查时使用。
    rating_matrix = np.zeros((user_cnt, item_cnt))
    for u, i, l in train_data[[USERID, ITEMID, LABEL]].values:
        if l == 1:
            rating_matrix[u][i] = 1

    # 打乱训练样本，避免模型按用户或时间顺序连续训练导致梯度更新有偏。
    train_data = train_data.sample(frac=1, random_state=seed).reset_index(drop=True)

    # 训练超参数。
    epoch = 10
    batch_size = 1024

    # 初始化矩阵分解模型、二分类损失函数和 Adam 优化器。
    model = MFModel(user_cnt, item_cnt).to(device)
    loss_func = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
    model.train()

    batch_losses = []
    epoch_losses = []
    roc_records = []

    for ep in range(epoch):
        # =========================
        # 训练阶段
        # =========================
        epoch_batch_losses = []
        for i in tqdm.tqdm(range(len(train_data) // batch_size + 1)):
            train_indices = range(i*batch_size, min((i+1)*batch_size, len(train_data)))

            # x 是 [userid, itemid]，target 是隐式反馈 label。
            x = torch.as_tensor(
                train_data.loc[train_indices, [USERID, ITEMID]].values,
                dtype=torch.long,
                device=device,
            )
            target = torch.as_tensor(
                train_data.loc[train_indices, LABEL].values,
                dtype=torch.float32,
                device=device,
            )

            # 前向预测、计算 BCE 损失、反向传播并更新 embedding。
            preds = model(x)
            loss = loss_func(preds, target)
            model.zero_grad()
            loss.backward()
            optimizer.step()
            batch_loss = loss.detach().cpu().item()
            batch_losses.append(batch_loss)
            epoch_batch_losses.append(batch_loss)

        epoch_loss = float(np.mean(epoch_batch_losses))
        epoch_losses.append(epoch_loss)

        # =========================
        # 测试阶段
        # =========================
        # 每个 epoch 后在测试集上计算 AUC，观察模型区分正负样本的能力。
        # AUC 越高，说明正样本整体排在负样本前面的概率越高。
        targets, predicts = list(), list()
        with torch.no_grad():
            for i in tqdm.tqdm(range(len(test_data) // batch_size + 1)):
                test_indices = range(i * batch_size, min((i+1) * batch_size, len(test_data)))
                x = torch.as_tensor(
                    test_data.loc[test_indices, [USERID, ITEMID]].values,
                    dtype=torch.long,
                    device=device,
                )
                target = torch.as_tensor(
                    test_data.loc[test_indices, LABEL].values,
                    dtype=torch.float32,
                    device=device,
                )
                preds = model(x)
                targets.extend(target.detach().cpu().tolist())
                predicts.extend(preds.detach().cpu().tolist())
        auc = roc_auc_score(targets, predicts)
        fpr, tpr, _ = roc_curve(targets, predicts)
        roc_records.append({"epoch": ep, "fpr": fpr, "tpr": tpr, "auc": auc})
        print(f"epoch: {ep}, train loss: {epoch_loss}, test auc: {auc}")

    loss_plot_path = plot_loss_curve(batch_losses, epoch_losses)
    roc_plot_path = plot_roc_curves(roc_records)
    print(f"loss curve saved: {loss_plot_path}")
    print(f"ROC-AUC curves saved: {roc_plot_path}")

    # 保存前把模型转回 CPU，避免在无 GPU 环境加载完整模型时遇到 CUDA 设备依赖。
    model = model.to("cpu")

    # 保存完整模型，后续如果要继续训练或离线复现，可以直接加载该 pt 文件。
    torch.save(model, RECALL_MODEL_PTH_PATH)

    # 保存召回阶段真正需要的向量产物。
    # user_vector.pkl：线上用户向量，写入 Redis 后作为 KNN 查询向量。
    # item_vector.pkl：线上 item 向量，写入 ES 后用于向量近邻召回。
    user_vector = model.P.weight.detach().cpu().numpy()
    item_vector = model.Q.weight.detach().cpu().numpy()
    print(f"user_vector: {user_vector.shape}, item_vector: {item_vector.shape}")
    pickle.dump(user_vector.tolist(), open(USER_VECTOR_PATH, 'wb'), protocol=4)
    pickle.dump(item_vector.tolist(), open(ITEM_VECTOR_PATH, 'wb'), protocol=4)
