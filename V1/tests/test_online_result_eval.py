import pytest

from online.main.s4_online_result_eval import (
    OnlineEvalError,
    evaluate_online_recommendations,
    extract_itemids,
    fetch_recommendations,
)


def test_extract_itemids_reads_final_ranked_response():
    response = {
        "request_id": "req-1",
        "item_list": [
            {"itemid": 10, "score": 0.9},
            {"itemid": 20, "score": 0.8},
        ],
    }

    assert extract_itemids(response) == [10, 20]


def test_evaluate_online_recommendations_reports_metrics():
    online_results = {
        1: [10, 20, 30],
        2: [99, 88, 77],
    }
    ground_truth = {
        1: {20, 40},
        2: {77},
    }

    metrics = evaluate_online_recommendations(online_results, ground_truth, k=2)

    assert metrics["method"] == "online"
    assert metrics["users"] == 2
    assert metrics["HitRate@2"] == 0.5
    assert metrics["Recall@2"] == 0.3333
    assert metrics["NDCG@2"] == 0.1934


def test_evaluate_online_recommendations_uses_only_requested_users():
    online_results = {
        1: [10],
    }
    ground_truth = {
        1: {10},
        2: {20},
    }

    metrics = evaluate_online_recommendations(online_results, ground_truth, k=1)

    assert metrics["users"] == 1
    assert metrics["HitRate@1"] == 1.0
    assert metrics["Recall@1"] == 1.0
    assert metrics["NDCG@1"] == 1.0


def test_fetch_recommendations_raises_clear_error_on_bad_status(monkeypatch):
    class FakeResponse:
        status_code = 500
        text = "boom"

        def json(self):
            return {}

    def fake_post(*args, **kwargs):
        return FakeResponse()

    monkeypatch.setattr("online.main.s4_online_result_eval.requests.post", fake_post)

    with pytest.raises(OnlineEvalError, match="userid=7"):
        fetch_recommendations("http://localhost:5000/ml/rec", userid=7, timeout=1.0)
