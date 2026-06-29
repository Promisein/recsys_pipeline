import sys
import os
# 向上追溯三层目录，将项目根目录加入Python环境，保证能导入项目自定义模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入PyTorch框架，用于模型加载、张量转换、ONNX导出
import torch
# pathlib用于在导出前创建ONNX模型目录，避免目标目录不存在导致导出失败
from pathlib import Path
# 读取序列化的特征元数据文件
import pickle
# 导入项目路径配置：特征元数据路径、PyTorch模型路径、导出后ONNX模型存放路径
from data_exchange_center.paths import FEAT_META_PATH, RANK_MODEL_PTH_PATH, RANK_MODEL_TRITON_PATH
# 导入工具函数：根据特征元数据构造模型测试输入样本
from data_exchange_center.parse_feat_meta import build_test_samples


def load_data():
    """
    加载前置数据与训练好的模型
    :return: feat_meta 特征元信息, model 训练完成的PyTorch排序模型
    """
    # 读取特征元数据：记录特征维度、字段、类型等信息
    feat_meta = pickle.load(open(FEAT_META_PATH, "rb"))
    # 加载离线训练得到的 .pth 格式PyTorch模型权重与结构。
    # 这里显式指定 map_location="cpu"：
    # 1. PyTorch 2.6 以后 torch.load 默认 weights_only=True，完整模型对象需要 weights_only=False。
    # 2. 训练模型可能保存在CUDA设备上，但ONNX导出通常用CPU样例输入；统一到CPU可避免设备不一致报错。
    try:
        model = torch.load(RANK_MODEL_PTH_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        # 兼容旧版本PyTorch：旧版本没有 weights_only 参数。
        model = torch.load(RANK_MODEL_PTH_PATH, map_location="cpu")
    model = model.to("cpu")
    model.eval()
    return feat_meta, model


if __name__ == "__main__":
    # 加载特征元数据和训练好的排序模型
    feat_meta, model = load_data()
    # 根据特征元数据，构造一组合法的模型输入样本（导出ONNX需要真实输入做推演）
    samples = build_test_samples(feat_meta)
    sample_tensor = torch.as_tensor(samples, dtype=torch.float32, device="cpu")
    Path(RANK_MODEL_TRITON_PATH).parent.mkdir(parents=True, exist_ok=True)

    # 核心：将PyTorch模型导出为ONNX格式
    torch.onnx.export(
        model,                          # 待转换的PyTorch模型
        sample_tensor,                  # 模型示例输入，转为CPU上的PyTorch张量
        RANK_MODEL_TRITON_PATH,         # 导出后的ONNX文件保存路径（给Triton使用）
        input_names=["ml_input"],       # 定义模型输入节点名称
        output_names=["ml_output"],     # 定义模型输出节点名称
        opset_version=12,               # ONNX算子版本，保证算子兼容性
        # 动态轴配置：支持动态batch（线上请求数量不固定，核心配置）
        dynamic_axes={
            "ml_input": {0: "batch"},   # 输入第0维为动态批次维度
            "ml_output": {0: "batch"}   # 输出第0维同步动态批次维度
        }
    )
