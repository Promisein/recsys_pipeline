"""召回训练与评估所需的纯时间转换函数。

函数不读写文件、不依赖全局状态，输入原始行为记录，输出可直接写入表格的字典。
将业务转换与 I/O 分离后，时间边界和评估口径可以通过小型单元测试独立验证。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Iterable

from .mind_raw import BehaviorRecord


def assign_train_stage(request_time: datetime, validation_date: date) -> str:
    """按自然日边界把 train 请求分配到拟合集或验证集。"""

    return "validation" if request_time.date() >= validation_date else "train_fit"


def _query_id(record: BehaviorRecord) -> str:
    """组合来源切分与 impression ID，避免 train/dev ID 空间碰撞。"""

    return f"{record.source_split}:{record.impression_id}"


def _positive_news(record: BehaviorRecord) -> list[str]:
    """按原始曝光顺序提取一次请求中的全部点击新闻。"""

    return [item.news_id for item in record.candidates if item.label == 1]


def build_query_rows(
    records: Iterable[BehaviorRecord], stage: str
) -> list[dict]:
    """构造全库召回评估的请求级 query 表。

    ``relevant_news_ids`` 保留所有正样本，而不是假设每个请求只有一个点击。
    """

    rows = []
    for record in records:
        relevant = _positive_news(record)
        rows.append(
            {
                "query_id": _query_id(record),
                "source_split": record.source_split,
                "source_row": record.source_row,
                "stage": stage,
                "user_id": record.user_id,
                "request_time": record.request_time,
                "history_news_ids": list(record.history_news_ids),
                "history_length": len(record.history_news_ids),
                "relevant_news_ids": relevant,
                "relevant_news_count": len(relevant),
            }
        )
    return rows


def build_target_rows(
    records: Iterable[BehaviorRecord], stage: str
) -> list[dict]:
    """同时构造主评估口径和 novel-only 辅助口径的相关集合。

    主口径保留历史中已出现的重复点击；novel-only 口径排除这些新闻。
    若排除后没有正样本，使用 ``novel_excluded_query`` 标记该请求不参与辅助指标。
    """

    rows = []
    for record in records:
        primary = _positive_news(record)
        history = set(record.history_news_ids)
        novel = [news_id for news_id in primary if news_id not in history]
        repeated_count = len(primary) - len(novel)
        rows.append(
            {
                "query_id": _query_id(record),
                "source_split": record.source_split,
                "source_row": record.source_row,
                "stage": stage,
                "request_time": record.request_time,
                "primary_relevant_news_ids": primary,
                "primary_relevant_count": len(primary),
                "novel_relevant_news_ids": novel,
                "novel_relevant_count": len(novel),
                "repeated_history_target_count": repeated_count,
                "novel_excluded_query": len(novel) == 0,
            }
        )
    return rows


def build_click_events(
    records: Iterable[BehaviorRecord], stage: str
) -> list[dict]:
    """把请求展开为逐点击的召回训练正反馈事件。"""

    rows = []
    for record in records:
        for item in record.candidates:
            if item.label != 1:
                continue
            rows.append(
                {
                    "query_id": _query_id(record),
                    "impression_id": record.impression_id,
                    "source_split": record.source_split,
                    "source_row": record.source_row,
                    "stage": stage,
                    "user_id": record.user_id,
                    "news_id": item.news_id,
                    "click_time": record.request_time,
                    "candidate_position": item.position,
                }
            )
    return rows


def build_user_sequences(
    records: Iterable[BehaviorRecord], cutoff: datetime, stage: str
) -> list[dict]:
    """构造严格早于 cutoff 的用户新闻交互序列。

    最早请求自带的 history 作为观测窗口前缀只加入一次，之后追加窗口内点击；
    重复点击不去重，因为它表达用户再次消费同一新闻的真实反馈。
    """

    grouped: dict[str, list[BehaviorRecord]] = defaultdict(list)
    for record in records:
        if record.request_time < cutoff:
            grouped[record.user_id].append(record)

    rows = []
    for user_id, user_records in grouped.items():
        ordered = sorted(
            user_records,
            key=lambda value: (
                value.request_time,
                value.source_split,
                value.source_row,
            ),
        )
        # 后续请求的 history 已包含之前行为，再次拼接会造成交互重复膨胀。
        prefix = list(ordered[0].history_news_ids)
        observed_clicks = []
        for record in ordered:
            observed_clicks.extend(_positive_news(record))
        sequence = prefix + observed_clicks
        rows.append(
            {
                "user_id": user_id,
                "stage": stage,
                "cutoff_time": cutoff,
                "news_ids": sequence,
                "sequence_length": len(sequence),
                "prefix_length": len(prefix),
                "observed_click_count": len(observed_clicks),
                "left_censored": bool(prefix),
                "first_request_time": ordered[0].request_time,
                "last_request_time": ordered[-1].request_time,
            }
        )
    return sorted(rows, key=lambda row: row["user_id"])


def build_news_availability(
    records: Iterable[BehaviorRecord], window_start: datetime
) -> list[dict]:
    """以行为证据推断每条新闻最早可进入召回目录的时间。

    MIND 不提供新闻发布时间，因此使用首次 history/impression 证据作为代理。
    首次只在 history 中出现表示新闻在观测窗口开始前可能已经存在，记为左截断。
    """

    # 参数保留在 API 中，用来显式表达调用方采用的观测窗口起点。
    del window_start
    evidence: dict[str, dict] = {}

    def observe(news_id: str, seen_time: datetime, source: str) -> None:
        """用更早或更保守的来源证据更新单条新闻。"""

        current = evidence.get(news_id)
        # 同一时刻同时出现时优先 history，以保守地标记“可能更早已存在”。
        source_priority = 0 if source == "history" else 1
        if current is None or (seen_time, source_priority) < (
            current["first_seen_time"],
            current["source_priority"],
        ):
            evidence[news_id] = {
                "first_seen_time": seen_time,
                "first_seen_source": source,
                "source_priority": source_priority,
            }

    for record in sorted(
        records,
        key=lambda value: (value.request_time, value.source_split, value.source_row),
    ):
        for news_id in record.history_news_ids:
            observe(news_id, record.request_time, "history")
        for item in record.candidates:
            observe(item.news_id, record.request_time, "impression")

    return [
        {
            "news_id": news_id,
            "first_seen_time": values["first_seen_time"],
            "first_seen_source": values["first_seen_source"],
            "left_censored": values["first_seen_source"] == "history",
        }
        for news_id, values in sorted(evidence.items())
    ]
