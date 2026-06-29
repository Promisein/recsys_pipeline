import sys
import os

# 将项目根目录加入 sys.path，保证从 offline/rank 目录直接运行脚本时，
# 也能正确导入 data_exchange_center 和 offline.torchfm 模块。
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import torch
import pickle
from pathlib import Path
from sklearn.metrics import roc_curve
from data_exchange_center.constants import *
from data_exchange_center.paths import FEAT_META_PATH, TRAIN_DATA_PATH, TEST_DATA_PATH, RANK_MODEL_PTH_PATH
from data_exchange_center.parse_feat_meta import get_feature_def
from offline.torchfm.model import *
from offline.torchfm.train import *

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
LOSS_AUC_PLOT_PATH = OUTPUT_DIR / "rank_loss_auc.png"
ROC_PLOT_PATH = OUTPUT_DIR / "rank_roc_auc.png"
CHECKPOINT_PATH = SCRIPT_DIR.parents[1] / "data_exchange_center" / "offline" / "rank" / "deepfm_checkpoint.pt"
HISTORY_PATH = OUTPUT_DIR / "rank_training_history.pkl"


def resolve_data_path(path):
    """
    将 paths.py 中的相对路径解析成基于当前脚本目录的绝对路径。

    原项目里的路径形如 ../../data_exchange_center/...，
    如果从 IDE 或其他工作目录启动脚本，直接使用相对路径容易写到错误位置。
    """
    path = Path(path)
    if path.is_absolute():
        return path
    return (SCRIPT_DIR / path).resolve()


def load_data():
    """
    加载排序模型训练需要的三类数据。

    - feat_meta.pkl：s1_feature_engi.py 生成的特征元信息，描述特征分组、字段位置、类别数。
    - train_data.csv：离线训练样本，包含 label 和排序特征。
    - test_data.csv：离线测试样本，用于每轮训练后计算 AUC。
    """
    feat_meta = pickle.load(open(resolve_data_path(FEAT_META_PATH), "rb"))
    train_data = pd.read_csv(resolve_data_path(TRAIN_DATA_PATH))
    test_data = pd.read_csv(resolve_data_path(TEST_DATA_PATH))
    return feat_meta, train_data, test_data


def select_device(device_arg):
    """
    选择排序模型训练设备。

    - 命令行显式传入 --device 时，尊重用户指定值，例如 cpu 或 cuda。
    - 未显式传入时，优先使用 CUDA；没有 CUDA 则回退 CPU。
    """
    if device_arg is not None:
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_checkpoint(epoch, model, optimizer, early_stopper, history, checkpoint_path=CHECKPOINT_PATH):
    """
    保存可恢复训练的 checkpoint。

    checkpoint 每隔固定 epoch 保存一次，也会在每个 epoch 结束后覆盖最新状态。
    中途断掉后，重新运行脚本加 --resume 即可从最近保存点继续。
    """
    checkpoint_path = Path(checkpoint_path)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "early_stopper_best_criterion": early_stopper.best_criterion,
                "early_stopper_trial_counter": early_stopper.trial_counter,
                "history": history,
            },
            tmp_path,
        )
        tmp_path.replace(checkpoint_path)
    except Exception as exc:
        print(f"warning: failed to save checkpoint to {checkpoint_path}: {exc}")
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_checkpoint_if_needed(resume, model, optimizer, early_stopper, device):
    """
    如果指定 --resume 且 checkpoint 存在，则恢复模型、优化器、早停器和历史指标。
    """
    if not resume:
        return 0, {"epoch": [], "loss": [], "auc": [], "roc": [], "batch_loss": []}

    if not CHECKPOINT_PATH.exists():
        print(f"resume requested, but checkpoint not found: {CHECKPOINT_PATH}")
        return 0, {"epoch": [], "loss": [], "auc": [], "roc": [], "batch_loss": []}

    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    early_stopper.best_criterion = checkpoint.get("early_stopper_best_criterion", 0)
    early_stopper.trial_counter = checkpoint.get("early_stopper_trial_counter", 0)
    history = checkpoint.get("history", {"epoch": [], "loss": [], "auc": [], "roc": [], "batch_loss": []})
    start_epoch = checkpoint["epoch"] + 1
    print(f"resume from checkpoint: {CHECKPOINT_PATH}, next epoch: {start_epoch}")
    return start_epoch, history


def save_history(history):
    """
    保存训练指标历史，便于后续单独分析或重新画图。
    """
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = HISTORY_PATH.with_suffix(HISTORY_PATH.suffix + ".tmp")
    try:
        with tmp_path.open("wb") as f:
            pickle.dump(history, f, protocol=4)
        tmp_path.replace(HISTORY_PATH)
    except OSError as exc:
        print(f"warning: failed to save training history to {HISTORY_PATH}: {exc}")
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def plot_training_curves(history):
    """
    绘制 Rank 模型训练过程中的 Loss 曲线和 AUC 曲线。
    """
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["epoch"], history["loss"], marker="o", linewidth=2)
    axes[0].set_title("Rank Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Average BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(history["epoch"], history["auc"], marker="o", linewidth=2)
    axes[1].set_title("Rank Test AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(LOSS_AUC_PLOT_PATH, dpi=150)
    plt.close(fig)
    return LOSS_AUC_PLOT_PATH


def plot_roc_curves(history):
    """
    绘制每个 epoch 的 ROC-AUC 曲线。
    """
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    for record in history["roc"]:
        ax.plot(
            record["fpr"],
            record["tpr"],
            linewidth=1.2,
            label=f"epoch {record['epoch']} AUC={record['auc']:.4f}",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="random")
    ax.set_title("Rank ROC-AUC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7)

    fig.tight_layout()
    fig.savefig(ROC_PLOT_PATH, dpi=150)
    plt.close(fig)
    return ROC_PLOT_PATH


def get_dataloader(train_data, test_data, sparse_id_feat, sparse_side_feat, dense_feat):
    """
    根据特征定义构造 PyTorch DataLoader。

    特征分组含义：
    - sparse_id_feat：强 ID 类特征，如 userid、itemid。通常 embedding 维度较大。
    - sparse_side_feat：侧信息 sparse 特征，如 gender、age、occupation、item genres。
    - dense_feat：连续数值特征，如用户历史 genre 的 imp/clk 统计。

    MLDataSet 来自 offline/torchfm/train.py，会把 DataFrame 转成 DeepFM 训练需要的 tensor。
    """
    # 只保留模型需要的列，列顺序必须和 get_feature_def / feat_meta 定义一致。
    train_data = train_data[sparse_id_feat + sparse_side_feat + dense_feat + [LABEL]]
    test_data = test_data[sparse_id_feat + sparse_side_feat + dense_feat + [LABEL]]
    print(f"load feat: {sparse_id_feat + sparse_side_feat + dense_feat}")

    # 将 Pandas DataFrame 包装成 Dataset，内部负责拆分 sparse/dense/label。
    train_dataset = MLDataSet(train_data, sparse_id_feat, sparse_side_feat, dense_feat, LABEL)
    test_dataset = MLDataSet(test_data, sparse_id_feat, sparse_side_feat, dense_feat, LABEL)

    # DataLoader 负责按 batch 迭代样本。
    # 当前没有 shuffle，样本顺序沿用 train_data.csv；如果想增强随机性，可在这里设置 shuffle=True。
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, num_workers=1)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, num_workers=1)
    print(len(train_dataloader), len(test_dataloader))
    return train_dataloader, test_dataloader


if __name__ == '__main__':
    import argparse

    # 训练参数支持命令行覆盖，便于快速调参。
    # 示例：
    # python s2_model_train.py --epoch 50 --learning_rate 0.0005 --device cuda
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint_interval', type=int, default=20)
    args = parser.parse_args()

    # 1. 读取训练超参数。
    device = select_device(args.device)
    print(f"training device: {device}")
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size
    epoch = args.epoch
    seed = args.seed
    checkpoint_interval = args.checkpoint_interval

    # 2. 固定随机种子，尽量保证训练过程可复现。
    # 注意：不同硬件、CUDA、PyTorch 版本下仍可能存在细微差异。
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms = True

    # 3. 加载排序训练数据和特征元信息。
    feat_meta, train_data, test_data = load_data()

    # get_feature_def 会把 feat_meta 解析成模型可直接使用的定义：
    # - sparse_id_dims：ID 类 sparse 特征的类别数列表。
    # - sparse_side_dims：侧信息 sparse 特征的类别数列表。
    # - dense_dim：dense 特征总维度。
    # - sparse_id_feat / sparse_side_feat / dense_feat：对应的特征列名。
    sparse_id_dims, sparse_side_dims, dense_dim, sparse_id_feat, sparse_side_feat, dense_feat = get_feature_def(feat_meta)

    # 根据特征列构造训练集和测试集 DataLoader。
    train_dataloader, test_dataloader = get_dataloader(train_data, test_data, sparse_id_feat, sparse_side_feat, dense_feat)

    # 4. 初始化 DeepFM 排序模型。
    #
    # DeepFM = FM 部分 + DNN 部分：
    # - FM 部分学习二阶特征交叉，适合 userid-itemid、用户画像-item 类型等组合信号。
    # - DNN 部分学习更高阶非线性组合。
    #
    # embed_dim=16：ID 类特征 embedding 维度。
    # embed_dim_side=2：侧信息 sparse 特征 embedding 维度，通常比 ID 特征小。
    # mlp_dims=(4,)：DNN 隐层结构，这里是一个宽度为 4 的隐藏层。
    # dropout=0.2：防止过拟合。
    model = DeepFactorizationMachineModel(sparse_id_dims, sparse_side_dims, dense_dim, embed_dim=16, embed_dim_side=2, mlp_dims=(4,), dropout=0.2).to(device)
    print(model)

    # 二分类排序任务：label=1 表示用户喜欢，label=0 表示不喜欢。
    # 模型输出是 0~1 的点击/喜欢概率，因此使用 BCELoss。
    criterion = torch.nn.BCELoss()

    # Adam 负责参数更新；weight_decay 是 L2 正则，用于抑制过拟合。
    optimizer = torch.optim.Adam(params=model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # EarlyStopper 会监控测试集 AUC。
    # 如果连续若干轮没有提升，就提前停止，并把最佳模型保存到 RANK_MODEL_PTH_PATH。
    early_stopper = EarlyStopper(num_trials=5, save_path=resolve_data_path(RANK_MODEL_PTH_PATH))
    start_epoch, history = load_checkpoint_if_needed(args.resume, model, optimizer, early_stopper, device)

    # 5. 训练循环。
    # 每个 epoch：
    # - torch_train：遍历训练集，反向传播更新模型。
    # - torch_test：在测试集上计算 AUC。
    # - early_stopper：判断是否保存最佳模型或提前停止。
    for i in range(start_epoch, epoch):
        train_loss, batch_losses = torch_train(model, optimizer, train_dataloader, criterion, device)
        auc, targets, predicts = torch_test(model, test_dataloader, device, return_predictions=True)
        fpr, tpr, _ = roc_curve(targets, predicts)
        history["epoch"].append(i)
        history["loss"].append(train_loss)
        history["auc"].append(auc)
        history["batch_loss"].extend(batch_losses)
        history["roc"].append({"epoch": i, "fpr": fpr, "tpr": tpr, "auc": auc})
        save_history(history)
        curve_path = plot_training_curves(history)
        roc_path = plot_roc_curves(history)
        print(f"epoch {i}: test auc: {auc}")
        print(f"epoch {i}: train loss: {train_loss}")
        print(f"curves saved: {curve_path}, {roc_path}")
        continuable = early_stopper.is_continuable(model, auc)
        save_checkpoint(i, model, optimizer, early_stopper, history)
        if (i + 1) % checkpoint_interval == 0:
            node_checkpoint_path = CHECKPOINT_PATH.with_name(f"deepfm_checkpoint_epoch_{i + 1:04d}.pt")
            save_checkpoint(i, model, optimizer, early_stopper, history, node_checkpoint_path)
            print(f"checkpoint saved at epoch {i}: {CHECKPOINT_PATH}")
            print(f"checkpoint node saved: {node_checkpoint_path}")
        if not continuable:
            print(f"test: best auc: {early_stopper.best_criterion}")
            break
