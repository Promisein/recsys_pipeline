import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from offline.recall.s1_term_recall import print_recall_samples


def test_print_recall_samples_counts_itemid_hits():
    recall_results = {
        1: [(101, 1.0), (202, 0.8), (303, 0.5)],
    }
    user_term = {
        1: {5: [2, 2]},
    }
    gt = {
        1: {202, 404},
    }

    output = io.StringIO()
    with redirect_stdout(output):
        print_recall_samples(recall_results, user_term, gt, n_samples=1)

    assert "命中统计: 1/3 命中" in output.getvalue()
