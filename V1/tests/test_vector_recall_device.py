import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from offline.recall.s2_vector_recall import select_device


def test_select_device_prefers_cuda_when_available(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    device = select_device()

    assert device.type == "cuda"


def test_select_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    device = select_device()

    assert device.type == "cpu"
