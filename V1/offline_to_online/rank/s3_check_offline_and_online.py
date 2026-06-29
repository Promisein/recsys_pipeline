import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
import numpy as np
import pickle
import tritonclient.grpc as triton_client
from data_exchange_center.config import settings
from data_exchange_center.parse_feat_meta import build_test_samples
from data_exchange_center.paths import FEAT_META_PATH, RANK_MODEL_PTH_PATH
np.set_printoptions(precision=6)


def select_device():
    """优先使用GPU做本地PyTorch离线推理；没有CUDA时自动回退CPU。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(device):
    feat_meta = pickle.load(open(FEAT_META_PATH, "rb"))
    try:
        # 先加载到CPU，再转到目标设备。这样既兼容GPU/CPU环境，也避免CUDA不可用时报错。
        model = torch.load(RANK_MODEL_PTH_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        model = torch.load(RANK_MODEL_PTH_PATH, map_location="cpu")
    model = model.to(device)
    model.eval()
    return feat_meta, model


if __name__ == "__main__":

    # build test samples
    device = select_device()
    print(f"offline inference device: {device}")
    feat_meta, model = load_data(device)
    samples = build_test_samples(feat_meta)

    # offline prediction
    with torch.no_grad():
        sample_tensor = torch.as_tensor(samples, dtype=torch.float32, device=device)
        offline_pred = model(sample_tensor).detach().cpu().numpy()

    # online prediction
    client = triton_client.InferenceServerClient(url=settings.triton.grpc_url)
    samples = np.array(samples)
    input_name = "ml_input"
    inputs = [triton_client.InferInput(input_name, samples.shape, "FP32")]
    inputs[0].set_data_from_numpy(samples.astype(np.float32))
    output_name = "ml_output"
    outputs = [triton_client.InferRequestedOutput(output_name)]

    response = client.infer(model_name="ml_rec",
                           inputs=inputs,
                           outputs=outputs)
    online_pred = response.as_numpy(output_name).reshape([-1])
    print(f"offline_pred: {offline_pred}, online_pred: {online_pred}")
