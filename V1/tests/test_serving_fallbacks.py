import json
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from online.utils.dto import ItemInfo, RecData
from online.utils.observability import JsonFormatter, fallback_rank, record_stage


def test_record_stage_stores_elapsed_ms_and_errors():
    rec_data = RecData()

    record_stage(rec_data, "redis", 12.3456)
    record_stage(rec_data, "es", 1.2, error=RuntimeError("boom"))

    assert rec_data.trace.stage_ms["redis_ms"] == 12.35
    assert rec_data.trace.stage_ms["es_ms"] == 1.2
    assert rec_data.trace.errors == ["es: boom"]


def test_fallback_rank_uses_existing_scores_and_marks_fallback():
    rec_data = RecData()
    first = ItemInfo()
    first.itemid = 1
    first.score = 0.2
    second = ItemInfo()
    second.itemid = 2
    second.score = 0.9
    rec_data.item_list = [first, second]

    fallback_rank(rec_data, "triton_error")

    assert [item.itemid for item in rec_data.item_list] == [2, 1]
    assert rec_data.trace.fallback_type == "triton_error"


def test_json_formatter_outputs_structured_log():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request_summary",
        args=(),
        exc_info=None,
    )
    record.event = {"request_id": "req-1", "userid": 1}

    payload = json.loads(formatter.format(record))

    assert payload["level"] == "INFO"
    assert payload["message"] == "request_summary"
    assert payload["request_id"] == "req-1"
    assert payload["userid"] == 1
