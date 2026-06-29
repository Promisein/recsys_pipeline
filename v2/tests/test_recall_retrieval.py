"""分块精确余弦 Top-K 测试。"""

import numpy as np
import pytest

from v2.recall.retrieval import chunked_cosine_topk


def test_chunked_topk_matches_full_cosine_and_stable_ties():
    """不同 batch/chunk 切法应得到同一精确结果，并按 item ID 打破并列。"""

    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    items = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
        dtype=np.float32,
    )

    indices, scores = chunked_cosine_topk(
        queries,
        items,
        k=3,
        query_batch_size=1,
        catalog_chunk_size=2,
        device="cpu",
    )

    assert indices.tolist() == [[0, 1, 2], [2, 0, 1]]
    assert scores[0].tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert scores[1].tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_chunked_topk_applies_per_query_availability_and_padding():
    """每个请求只能看到 first_seen 不晚于自身时间的新闻。"""

    queries = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    items = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32)

    indices, scores = chunked_cosine_topk(
        queries,
        items,
        k=3,
        query_times_ns=np.array([15, 35], dtype=np.int64),
        item_first_seen_ns=np.array([10, 20, 30], dtype=np.int64),
        query_batch_size=2,
        catalog_chunk_size=2,
        device="cpu",
    )

    assert indices[0].tolist() == [0, -1, -1]
    assert np.isneginf(scores[0, 1:]).all()
    assert indices[1].tolist() == [0, 1, 2]


def test_chunked_topk_rejects_invalid_shapes_and_k():
    """维度不一致或非法 K 应提前失败。"""

    with pytest.raises(ValueError):
        chunked_cosine_topk(np.ones((2, 3)), np.ones((4, 2)), k=1)
    with pytest.raises(ValueError):
        chunked_cosine_topk(np.ones((2, 3)), np.ones((4, 3)), k=0)
