"""召回时间切分、目标、点击事件与序列转换测试。"""

from datetime import date, datetime

from v2.data.scripts.mind_raw import (
    BehaviorRecord,
    ImpressionCandidate,
)
from v2.data.scripts.recall_transforms import (
    assign_train_stage,
    build_click_events,
    build_news_availability,
    build_query_rows,
    build_target_rows,
    build_user_sequences,
)


def behavior(
    impression_id,
    user_id,
    request_time,
    history,
    candidates,
    *,
    source_split="train",
    source_row=1,
):
    """构造最小 BehaviorRecord，减少各测试与原始 TSV 格式的耦合。"""

    return BehaviorRecord(
        impression_id=str(impression_id),
        user_id=user_id,
        request_time=request_time,
        raw_time=request_time.strftime("%m/%d/%Y %I:%M:%S %p"),
        history_news_ids=tuple(history),
        candidates=tuple(
            ImpressionCandidate(news_id, label, position)
            for position, (news_id, label) in enumerate(candidates)
        ),
        source_split=source_split,
        source_row=source_row,
    )


def test_assign_train_stage_uses_calendar_boundary():
    """验证日零点必须进入 validation，前一分钟仍属于 train_fit。"""

    boundary = date(2019, 11, 14)

    assert assign_train_stage(datetime(2019, 11, 13, 23, 59), boundary) == "train_fit"
    assert assign_train_stage(datetime(2019, 11, 14, 0, 0), boundary) == "validation"


def test_query_and_target_rows_preserve_multi_positive_and_novel_policy():
    """多正样本应全部保留，novel-only 只排除历史中的重复目标。"""

    record = behavior(
        7,
        "U1",
        datetime(2019, 11, 14, 8),
        ["N1", "N2"],
        [("N2", 1), ("N3", 0), ("N4", 1)],
    )

    query = build_query_rows([record], "validation")[0]
    target = build_target_rows([record], "validation")[0]

    assert query["query_id"] == "train:7"
    assert query["history_news_ids"] == ["N1", "N2"]
    assert query["relevant_news_ids"] == ["N2", "N4"]
    assert query["relevant_news_count"] == 2
    assert target["primary_relevant_news_ids"] == ["N2", "N4"]
    assert target["novel_relevant_news_ids"] == ["N4"]
    assert target["repeated_history_target_count"] == 1
    assert target["novel_excluded_query"] is False


def test_novel_target_marks_query_excluded_when_all_clicks_repeat_history():
    """全部正样本均为历史新闻时，该请求不参与 novel-only 指标。"""

    record = behavior(
        8,
        "U1",
        datetime(2019, 11, 14, 9),
        ["N1"],
        [("N1", 1), ("N3", 0)],
    )

    target = build_target_rows([record], "validation")[0]

    assert target["novel_relevant_news_ids"] == []
    assert target["novel_excluded_query"] is True


def test_click_events_extract_every_positive_with_time_and_position():
    """点击事件应保留每个正样本的请求时间和原始曝光位置。"""

    record = behavior(
        9,
        "U1",
        datetime(2019, 11, 13, 10),
        [],
        [("N1", 1), ("N2", 0), ("N3", 1)],
    )

    events = build_click_events([record], "train_fit")

    assert [(event["news_id"], event["candidate_position"]) for event in events] == [
        ("N1", 0),
        ("N3", 2),
    ]
    assert all(event["click_time"] == datetime(2019, 11, 13, 10) for event in events)


def test_news_availability_marks_history_first_evidence_as_left_censored():
    """首次证据来自 history 的新闻应标为观测窗口左截断。"""

    records = [
        behavior(
            1,
            "U1",
            datetime(2019, 11, 9, 8),
            ["N0"],
            [("N1", 1)],
            source_row=1,
        ),
        behavior(
            2,
            "U1",
            datetime(2019, 11, 9, 9),
            ["N0", "N1"],
            [("N2", 1)],
            source_row=2,
        ),
    ]

    rows = build_news_availability(records, datetime(2019, 11, 9, 0))
    by_id = {row["news_id"]: row for row in rows}

    assert by_id["N0"]["first_seen_time"] == datetime(2019, 11, 9, 8)
    assert by_id["N0"]["left_censored"] is True
    assert by_id["N1"]["first_seen_time"] == datetime(2019, 11, 9, 8)
    assert by_id["N1"]["left_censored"] is False


def test_user_sequence_consumes_earliest_history_once_and_preserves_repeat_clicks():
    """用户序列只消费一次初始 history，并保留之后的重复点击。"""

    records = [
        behavior(
            1,
            "U1",
            datetime(2019, 11, 9, 8),
            ["N0"],
            [("N1", 1)],
            source_row=1,
        ),
        behavior(
            2,
            "U1",
            datetime(2019, 11, 9, 9),
            ["N0", "N1"],
            [("N1", 1), ("N2", 1)],
            source_row=2,
        ),
    ]

    row = build_user_sequences(
        records, datetime(2019, 11, 10), "train_fit"
    )[0]

    assert row["news_ids"] == ["N0", "N1", "N1", "N2"]
    assert row["prefix_length"] == 1
    assert row["observed_click_count"] == 3
    assert row["left_censored"] is True
