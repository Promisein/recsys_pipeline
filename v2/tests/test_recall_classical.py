"""时间衰减热门与 ItemCF 召回测试。"""

from datetime import datetime

import numpy as np
import pandas as pd

from v2.recall.catalog import NewsCatalog
from v2.recall.itemcf import ItemCF
from v2.recall.popular import TimeDecayPopular


def catalog_fixture() -> NewsCatalog:
    """构造四条新闻及不同首次可见时间。"""

    news = pd.DataFrame(
        {
            "news_id": ["A", "B", "C", "D"],
            "category": ["x"] * 4,
            "subcategory": ["y"] * 4,
            "title": ["a", "b", "c", "d"],
            "abstract": [""] * 4,
            "title_entities": [[] for _ in range(4)],
            "abstract_entities": [[] for _ in range(4)],
        }
    )
    availability = pd.DataFrame(
        {
            "news_id": ["A", "B", "C", "D"],
            "first_seen_time": pd.to_datetime(
                ["2019-11-01", "2019-11-01", "2019-11-01", "2019-11-20"]
            ),
        }
    )
    return NewsCatalog.from_frames(news, availability)


def test_popular_ignores_clicks_after_cutoff_and_future_news():
    """热门分数不能读取 cutoff 后点击，召回还要过滤请求时不可见新闻。"""

    catalog = catalog_fixture()
    clicks = pd.DataFrame(
        {
            "news_id": ["A", "A", "B", "D"],
            "click_time": pd.to_datetime(
                [
                    "2019-11-09 00:00:00",
                    "2019-11-09 01:00:00",
                    "2019-11-11 01:00:00",  # cutoff 后，必须忽略
                    "2019-11-09 02:00:00",
                ]
            ),
        }
    )
    model = TimeDecayPopular(half_life_hours=24).fit(
        clicks,
        catalog,
        cutoff=datetime(2019, 11, 10),
    )
    queries = pd.DataFrame(
        {"query_id": ["q1"], "request_time": pd.to_datetime(["2019-11-12"])}
    )

    result = model.retrieve(queries, k=3)

    assert result.news_indices[0, 0] == catalog.index_of("A")
    assert catalog.index_of("B") not in result.news_indices[0]
    assert catalog.index_of("D") not in result.news_indices[0]


def test_popular_half_life_favors_recent_clicks():
    """相同点击次数时，较新的点击应获得更高时间衰减分数。"""

    catalog = catalog_fixture()
    clicks = pd.DataFrame(
        {
            "news_id": ["A", "B"],
            "click_time": pd.to_datetime(
                ["2019-11-01 00:00:00", "2019-11-09 23:00:00"]
            ),
        }
    )
    model = TimeDecayPopular(half_life_hours=24).fit(
        clicks, catalog, cutoff=datetime(2019, 11, 10)
    )

    assert model.scores[catalog.index_of("B")] > model.scores[catalog.index_of("A")]


def test_itemcf_uses_distance_decay_and_returns_reason_item():
    """与历史 A 距离更近的 B 应排在 C 前，并把 A 作为解释新闻。"""

    catalog = catalog_fixture()
    sequences = pd.DataFrame(
        {
            "user_id": ["u1", "u2"],
            "news_ids": [["A", "B", "C"], ["A", "B"]],
        }
    )
    model = ItemCF(
        cooc_window=3,
        distance_decay=0.5,
        max_sequence_length=50,
        max_neighbors=10,
    ).fit(sequences, catalog)
    queries = pd.DataFrame(
        {
            "query_id": ["q1"],
            "request_time": pd.to_datetime(["2019-11-10"]),
            "history_news_ids": [["A"]],
        }
    )

    result = model.retrieve(queries, k=2)

    assert result.news_indices[0].tolist() == [catalog.index_of("B"), catalog.index_of("C")]
    assert result.scores[0, 0] > result.scores[0, 1]
    assert result.reason_indices[0].tolist() == [catalog.index_of("A")] * 2


def test_itemcf_empty_or_unknown_history_returns_padding():
    """没有可识别 history 时返回空候选矩阵，而不是伪造个性化结果。"""

    catalog = catalog_fixture()
    model = ItemCF().fit(
        pd.DataFrame({"user_id": ["u1"], "news_ids": [["A", "B"]]}),
        catalog,
    )
    queries = pd.DataFrame(
        {
            "query_id": ["q1"],
            "request_time": pd.to_datetime(["2019-11-10"]),
            "history_news_ids": [["UNKNOWN"]],
        }
    )

    result = model.retrieve(queries, k=2)

    assert np.all(result.news_indices == -1)
    assert np.isneginf(result.scores).all()
