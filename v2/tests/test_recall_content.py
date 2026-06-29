"""确定性内容向量召回测试。"""

import numpy as np
import pandas as pd

from v2.recall.catalog import NewsCatalog
from v2.recall.content import ContentEncoder, ContentRecall, build_news_text


def content_catalog() -> NewsCatalog:
    """构造语义相近、无关和未来新闻。"""

    news = pd.DataFrame(
        {
            "news_id": ["A", "B", "C", "D"],
            "category": ["food", "food", "sports", "food"],
            "subcategory": ["fruit", "dessert", "nba", "fruit"],
            "title": ["apple fruit", "apple pie", "basketball game", "fresh apple"],
            "abstract": ["healthy red apple", "sweet dessert", "team wins", "new fruit"],
            "title_entities": [
                [{"label": "Apple"}],
                [{"label": "Pie"}],
                [{"label": "NBA"}],
                [],
            ],
            "abstract_entities": [[], [], [], []],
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


def test_build_news_text_contains_category_and_entity_labels():
    """内容模板应显式包含类别和实体，而不只有标题。"""

    row = content_catalog().frame.iloc[0]
    text = build_news_text(row)

    assert "category_food" in text
    assert "subcategory_fruit" in text
    assert "entity_apple" in text


def test_content_encoder_is_deterministic_and_fixed_width():
    """相同随机种子应生成完全一致的固定维度向量。"""

    catalog = content_catalog()
    first = ContentEncoder(n_components=3, min_df=1, random_seed=7).fit_transform(catalog)
    second = ContentEncoder(n_components=3, min_df=1, random_seed=7).fit_transform(catalog)

    assert first.shape == (4, 3)
    assert np.allclose(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)


def test_content_recall_uses_history_and_filters_future_items():
    """苹果历史应召回苹果新闻，且请求时不可见的 D 不能出现。"""

    catalog = content_catalog()
    vectors = ContentEncoder(n_components=3, min_df=1, random_seed=7).fit_transform(catalog)
    model = ContentRecall(catalog, vectors, recency_decay=0.9)
    queries = pd.DataFrame(
        {
            "query_id": ["q1"],
            "request_time": pd.to_datetime(["2019-11-10"]),
            "history_news_ids": [["A"]],
        }
    )

    result = model.retrieve(queries, k=3, device="cpu", catalog_chunk_size=2)
    recalled = [catalog.news_ids[index] for index in result.news_indices[0] if index >= 0]

    assert recalled[0] == "A"
    assert "B" in recalled
    assert "D" not in recalled


def test_content_recall_empty_history_returns_empty_candidates():
    """空 history 没有用户语义，应交由热门兜底。"""

    catalog = content_catalog()
    vectors = ContentEncoder(n_components=2, min_df=1).fit_transform(catalog)
    model = ContentRecall(catalog, vectors)
    queries = pd.DataFrame(
        {
            "query_id": ["q1"],
            "request_time": pd.to_datetime(["2019-11-10"]),
            "history_news_ids": [[]],
        }
    )

    result = model.retrieve(queries, k=2, device="cpu")

    assert np.all(result.news_indices == -1)
    assert np.isneginf(result.scores).all()
