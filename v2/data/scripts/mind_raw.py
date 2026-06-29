"""MIND 原始文本文件的严格只读解析器。

本模块只负责把官方 TSV/VEC 文件转换为带类型的不可变记录，不执行清洗、
过滤或时间切分。解析结果保留来源数据集和原始行号，便于后续产物追溯与报错定位。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Iterator


MIND_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


class DataFormatError(ValueError):
    """原始 MIND 行不符合约定 schema 时抛出的异常。"""


@dataclass(frozen=True)
class ImpressionCandidate:
    """一次曝光中的候选新闻、点击标签及原始展示位置。"""

    news_id: str
    label: int
    position: int


@dataclass(frozen=True)
class BehaviorRecord:
    """从 behaviors.tsv 解析出的单次用户请求。"""

    impression_id: str
    user_id: str
    request_time: datetime
    raw_time: str
    history_news_ids: tuple[str, ...]
    candidates: tuple[ImpressionCandidate, ...]
    source_split: str
    source_row: int


@dataclass(frozen=True)
class EntityAnnotation:
    """新闻标题或摘要中由 MIND 提供的实体链接标注。"""

    label: str
    entity_type: str
    wikidata_id: str
    confidence: float
    occurrence_offsets: tuple[int, ...]
    surface_forms: tuple[str, ...]


@dataclass(frozen=True)
class NewsRecord:
    """从 news.tsv 解析出的新闻内容及实体标注。"""

    news_id: str
    category: str
    subcategory: str
    title: str
    abstract: str
    url: str
    title_entities: tuple[EntityAnnotation, ...]
    abstract_entities: tuple[EntityAnnotation, ...]
    abstract_missing: bool
    source_split: str
    source_row: int


@dataclass(frozen=True)
class EmbeddingRecord:
    """实体或关系 embedding 及其来源元数据。"""

    embedding_id: str
    vector: tuple[float, ...]
    had_trailing_tab: bool
    source_split: str
    source_row: int


def parse_mind_time(value: str) -> datetime:
    """使用官方固定格式解析时间，拒绝自动猜测日期格式。"""

    try:
        return datetime.strptime(value, MIND_TIME_FORMAT)
    except ValueError as exc:
        raise DataFormatError(f"invalid MIND time {value!r}") from exc


def parse_impression_token(token: str) -> tuple[str, int]:
    """将 ``新闻ID-标签`` 解析为新闻 ID 和二值点击标签。

    从右侧切分可兼容自身含有连字符的新闻 ID。
    """

    if "-" not in token:
        raise DataFormatError(f"impression token has no label separator: {token!r}")
    news_id, raw_label = token.rsplit("-", 1)
    if not news_id or raw_label not in {"0", "1"}:
        raise DataFormatError(f"invalid impression label in token: {token!r}")
    return news_id, int(raw_label)


def iter_behaviors(path: Path, source_split: str) -> Iterator[BehaviorRecord]:
    """逐行解析 behaviors.tsv，流式返回请求记录。

    流式接口避免把完整曝光数据一次性载入内存；任何列数、必填字段或标签错误
    都立即失败，防止脏数据静默进入训练集。
    """

    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for source_row, line in enumerate(handle, start=1):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 5:
                raise DataFormatError(
                    f"{path}:{source_row} expected 5 columns, got {len(parts)}"
                )
            impression_id, user_id, raw_time, history, impressions = parts
            if not impression_id or not user_id or not impressions:
                raise DataFormatError(f"{path}:{source_row} missing required behavior field")
            candidates = []
            for position, token in enumerate(impressions.split()):
                news_id, label = parse_impression_token(token)
                candidates.append(ImpressionCandidate(news_id, label, position))
            yield BehaviorRecord(
                impression_id=impression_id,
                user_id=user_id,
                request_time=parse_mind_time(raw_time),
                raw_time=raw_time,
                history_news_ids=tuple(history.split()) if history else (),
                candidates=tuple(candidates),
                source_split=source_split,
                source_row=source_row,
            )


def _parse_entities(value: str, path: Path, source_row: int) -> tuple[EntityAnnotation, ...]:
    """解析并验证 news.tsv 单个实体 JSON 字段。"""

    try:
        raw_entities = json.loads(value)
    except json.JSONDecodeError as exc:
        raise DataFormatError(f"{path}:{source_row} invalid entity JSON") from exc
    if not isinstance(raw_entities, list):
        raise DataFormatError(f"{path}:{source_row} entity JSON must be a list")
    entities = []
    for raw in raw_entities:
        try:
            entities.append(
                EntityAnnotation(
                    label=str(raw["Label"]),
                    entity_type=str(raw["Type"]),
                    wikidata_id=str(raw["WikidataId"]),
                    confidence=float(raw["Confidence"]),
                    occurrence_offsets=tuple(int(v) for v in raw["OccurrenceOffsets"]),
                    surface_forms=tuple(str(v) for v in raw["SurfaceForms"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataFormatError(
                f"{path}:{source_row} invalid entity annotation"
            ) from exc
    return tuple(entities)


def iter_news(path: Path, source_split: str) -> Iterator[NewsRecord]:
    """逐行解析 news.tsv，保留空摘要与实体标注信息。"""

    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for source_row, line in enumerate(handle, start=1):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 8:
                raise DataFormatError(
                    f"{path}:{source_row} expected 8 columns, got {len(parts)}"
                )
            news_id, category, subcategory, title, abstract, url, title_json, abstract_json = parts
            if not news_id or not category or not subcategory or not title:
                raise DataFormatError(f"{path}:{source_row} missing required news field")
            yield NewsRecord(
                news_id=news_id,
                category=category,
                subcategory=subcategory,
                title=title,
                abstract=abstract,
                url=url,
                title_entities=_parse_entities(title_json, Path(path), source_row),
                abstract_entities=_parse_entities(abstract_json, Path(path), source_row),
                abstract_missing=abstract == "",
                source_split=source_split,
                source_row=source_row,
            )


def iter_embeddings(
    path: Path, source_split: str, expected_dimension: int = 100
) -> Iterator[EmbeddingRecord]:
    """逐行解析实体或关系向量，并严格校验向量维度。

    官方 MIND 向量行可能以额外制表符结尾；该空列不是向量值，因此移除它，
    同时用 ``had_trailing_tab`` 保留这一原始格式事实以供审计。
    """

    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for source_row, line in enumerate(handle, start=1):
            body = line.rstrip("\r\n")
            had_trailing_tab = body.endswith("\t")
            parts = body.split("\t")
            # 仅移除官方文件末尾的空列，不能丢弃向量中间的缺失值。
            while parts and parts[-1] == "":
                parts.pop()
            if not parts or not parts[0]:
                raise DataFormatError(f"{path}:{source_row} missing embedding ID")
            values = parts[1:]
            if len(values) != expected_dimension:
                raise DataFormatError(
                    f"{path}:{source_row} expected {expected_dimension} values, "
                    f"got {len(values)}"
                )
            try:
                vector = tuple(float(value) for value in values)
            except ValueError as exc:
                raise DataFormatError(
                    f"{path}:{source_row} contains a non-numeric embedding value"
                ) from exc
            yield EmbeddingRecord(
                embedding_id=parts[0],
                vector=vector,
                had_trailing_tab=had_trailing_tab,
                source_split=source_split,
                source_row=source_row,
            )
