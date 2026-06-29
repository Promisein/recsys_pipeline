import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from offline.recall.s2_vector_recall import plot_loss_curve, plot_roc_curves


def test_plot_loss_curve_writes_png(tmp_path):
    output_path = tmp_path / "loss.png"

    result = plot_loss_curve([0.7, 0.6, 0.5], [0.65, 0.55], output_path)

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_roc_curves_writes_png(tmp_path):
    output_path = tmp_path / "roc.png"
    roc_records = [
        {
            "epoch": 0,
            "fpr": np.array([0.0, 0.5, 1.0]),
            "tpr": np.array([0.0, 0.8, 1.0]),
            "auc": 0.75,
        }
    ]

    result = plot_roc_curves(roc_records, output_path)

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
