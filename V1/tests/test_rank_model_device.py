import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from offline.rank.s2_model_train import select_device


def test_select_device_defaults_to_cuda_when_available(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    assert select_device(None) == "cuda"


def test_select_device_defaults_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    assert select_device(None) == "cpu"


def test_select_device_keeps_explicit_override(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    assert select_device("cpu") == "cpu"
