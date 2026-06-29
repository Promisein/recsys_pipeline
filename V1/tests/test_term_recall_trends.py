import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from offline.recall.s1_term_recall import build_metric_trend_analysis


def test_build_metric_trend_analysis_summarizes_three_metrics():
    eval_df = pd.DataFrame(
        [
            {"K": 50, "HitRate@K": 0.2, "Recall@K": 0.1, "Precision@K": 0.02},
            {"K": 100, "HitRate@K": 0.3, "Recall@K": 0.15, "Precision@K": 0.015},
        ]
    )

    analysis = build_metric_trend_analysis(eval_df)

    assert "HitRate@K: 0.2000 -> 0.3000" in analysis
    assert "Recall@K: 0.1000 -> 0.1500" in analysis
    assert "Precision@K: 0.0200 -> 0.0150" in analysis
    assert "K=50->100" in analysis
