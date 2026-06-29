import pandas as pd

from data_exchange_center.constants import ITEMID, LABEL, TS, USERID
from online.main.s5_realtime_feedback_eval import (
    build_comparison_rows,
    build_feedback_payloads,
    split_feedback_and_eval_windows,
)


def test_split_feedback_and_eval_windows_uses_early_positive_feedback_and_later_ground_truth():
    online_imp = pd.DataFrame(
        [
            {USERID: 1, ITEMID: 10, LABEL: 1, TS: 1},
            {USERID: 1, ITEMID: 11, LABEL: 0, TS: 2},
            {USERID: 1, ITEMID: 12, LABEL: 1, TS: 3},
            {USERID: 1, ITEMID: 13, LABEL: 1, TS: 4},
            {USERID: 2, ITEMID: 20, LABEL: 1, TS: 1},
            {USERID: 2, ITEMID: 21, LABEL: 1, TS: 2},
        ]
    )

    users, feedback_items, ground_truth = split_feedback_and_eval_windows(
        online_imp,
        feedback_n=1,
        min_eval_items=1,
    )

    assert users == [1, 2]
    assert feedback_items == {1: [10], 2: [20]}
    assert ground_truth == {1: {12, 13}, 2: {21}}


def test_split_feedback_and_eval_windows_skips_users_without_eval_positive_items():
    online_imp = pd.DataFrame(
        [
            {USERID: 1, ITEMID: 10, LABEL: 1, TS: 1},
            {USERID: 1, ITEMID: 11, LABEL: 0, TS: 2},
            {USERID: 2, ITEMID: 20, LABEL: 1, TS: 1},
            {USERID: 2, ITEMID: 21, LABEL: 1, TS: 2},
        ]
    )

    users, feedback_items, ground_truth = split_feedback_and_eval_windows(
        online_imp,
        feedback_n=1,
        min_eval_items=1,
    )

    assert users == [2]
    assert feedback_items == {2: [20]}
    assert ground_truth == {2: {21}}


def test_build_feedback_payloads_uses_rating_five_for_positive_movie_lens_feedback():
    payloads = build_feedback_payloads(userid=1, itemids=[10, 12], request_id="req-1")

    assert payloads == [
        {"userid": 1, "itemid": 10, "rating": 5, "request_id": "req-1"},
        {"userid": 1, "itemid": 12, "rating": 5, "request_id": "req-1"},
    ]


def test_build_comparison_rows_reports_baseline_and_realtime_metrics():
    baseline_results = {1: [10, 20], 2: [30, 40]}
    realtime_results = {1: [20, 99], 2: [30, 77]}
    ground_truth = {1: {20}, 2: {30}}

    rows = build_comparison_rows(
        baseline_results=baseline_results,
        realtime_results=realtime_results,
        ground_truth=ground_truth,
        k=2,
    )

    assert [row["method"] for row in rows] == ["baseline", "realtime"]
    assert rows[0]["HitRate@2"] == 1.0
    assert rows[1]["HitRate@2"] == 1.0
    assert rows[0]["NDCG@2"] < rows[1]["NDCG@2"]
