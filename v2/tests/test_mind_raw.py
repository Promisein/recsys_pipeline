"""MIND 原始文件解析契约测试。"""

from datetime import datetime

import pytest

from v2.data.scripts.mind_raw import (
    DataFormatError,
    iter_behaviors,
    iter_embeddings,
    iter_news,
    parse_impression_token,
    parse_mind_time,
)


def test_parse_mind_time_uses_explicit_mind_format():
    """时间解析必须遵循 MIND 的月/日/年和 12 小时制格式。"""

    assert parse_mind_time("11/14/2019 7:01:48 AM") == datetime(
        2019, 11, 14, 7, 1, 48
    )


def test_parse_impression_token_splits_from_right_and_validates_label():
    """候选 token 从右切分，并只接受官方的 0/1 标签。"""

    assert parse_impression_token("N-123-1") == ("N-123", 1)

    with pytest.raises(DataFormatError, match="label"):
        parse_impression_token("N123-2")


def test_iter_behaviors_preserves_multi_positive_and_source_metadata(tmp_path):
    """行为解析应保留多正样本、展示顺序和可追溯来源。"""

    path = tmp_path / "behaviors.tsv"
    path.write_text(
        "42\tU1\t11/14/2019 7:01:48 AM\tN1 N2\tN3-1 N4-0 N5-1\n",
        encoding="utf-8",
    )

    records = list(iter_behaviors(path, "train"))

    assert len(records) == 1
    record = records[0]
    assert record.impression_id == "42"
    assert record.user_id == "U1"
    assert record.history_news_ids == ("N1", "N2")
    assert [item.news_id for item in record.candidates] == ["N3", "N4", "N5"]
    assert [item.label for item in record.candidates] == [1, 0, 1]
    assert [item.position for item in record.candidates] == [0, 1, 2]
    assert record.source_split == "train"
    assert record.source_row == 1


def test_iter_behaviors_rejects_wrong_column_count(tmp_path):
    """列数错误的行为行必须立即失败，不能错位解析。"""

    path = tmp_path / "behaviors.tsv"
    path.write_text("1\tU1\tbad\tonly-four\n", encoding="utf-8")

    with pytest.raises(DataFormatError, match="5 columns"):
        list(iter_behaviors(path, "train"))


def test_iter_news_expands_verified_entity_fields(tmp_path):
    """新闻实体 JSON 应转换为强类型字段，同时显式标记空摘要。"""

    path = tmp_path / "news.tsv"
    entity = (
        '[{"Label":"Seattle","Type":"G","WikidataId":"Q5083",'
        '"Confidence":1.0,"OccurrenceOffsets":[0],"SurfaceForms":["Seattle"]}]'
    )
    path.write_text(
        f"N1\tnews\tlocal\tSeattle title\t\thttps://example.test\t{entity}\t[]\n",
        encoding="utf-8",
    )

    record = list(iter_news(path, "dev"))[0]

    assert record.news_id == "N1"
    assert record.abstract == ""
    assert record.abstract_missing is True
    assert record.title_entities[0].wikidata_id == "Q5083"
    assert record.title_entities[0].occurrence_offsets == (0,)
    assert record.source_split == "dev"


def test_iter_embeddings_ignores_official_trailing_tab(tmp_path):
    """官方尾随制表符不应被误认为第 101 个向量值。"""

    path = tmp_path / "entity_embedding.vec"
    values = "\t".join(str(index / 100) for index in range(100))
    path.write_text(f"Q1\t{values}\t\n", encoding="utf-8")

    record = list(iter_embeddings(path, "train"))[0]

    assert record.embedding_id == "Q1"
    assert len(record.vector) == 100
    assert record.had_trailing_tab is True


def test_iter_embeddings_rejects_wrong_dimension(tmp_path):
    """维度不等于配置值的 embedding 必须被拒绝。"""

    path = tmp_path / "entity_embedding.vec"
    path.write_text("Q1\t0.1\t0.2\t\n", encoding="utf-8")

    with pytest.raises(DataFormatError, match="expected 100"):
        list(iter_embeddings(path, "train"))
