import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from online.utils.dto import RecData
from online.utils.feedback_caller import FeedbackCaller
from online.utils.redis_caller import RedisCaller


class FakeRedis:
    def __init__(self):
        self.hashes = {}
        self.sets = {}
        self.lists = {}
        self.expires = {}

    def hget(self, key, field):
        return self.hashes.get(key, {}).get(field)

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def hincrbyfloat(self, key, field, amount):
        value = float(self.hashes.setdefault(key, {}).get(str(field), 0.0)) + float(amount)
        self.hashes[key][str(field)] = str(value)
        return value

    def sadd(self, key, *values):
        self.sets.setdefault(key, set()).update(str(value) for value in values)

    def smembers(self, key):
        return set(self.sets.get(key, set()))

    def lpush(self, key, value):
        self.lists.setdefault(key, []).insert(0, value)

    def ltrim(self, key, start, end):
        values = self.lists.get(key, [])
        self.lists[key] = values[start : end + 1]

    def expire(self, key, ttl):
        self.expires[key] = ttl


def test_feedback_rating_above_three_updates_positive_term_and_filter():
    redis = FakeRedis()
    caller = FeedbackCaller(redis_obj=redis, item_term={1193: {8, 14}})

    result = caller.record_feedback(userid=1, itemid=1193, rating=5, request_id="req-1", ts=123)

    assert result["label"] == 1
    assert redis.sets["rt:user:1:positive_items"] == {"1193"}
    assert redis.sets["rt:user:1:filter"] == {"1193"}
    assert redis.hashes["rt:user:1:term_delta"] == {"8": "1.0", "14": "1.0"}
    event = json.loads(redis.lists["rt:user:1:events"][0])
    assert event["rating"] == 5
    assert event["label"] == 1


def test_feedback_rating_three_or_below_updates_negative_without_positive_term():
    redis = FakeRedis()
    caller = FeedbackCaller(redis_obj=redis, item_term={1721: {5, 8}})

    result = caller.record_feedback(userid=1, itemid=1721, rating=2, request_id="req-2", ts=124)

    assert result["label"] == 0
    assert redis.sets["rt:user:1:negative_items"] == {"1721"}
    assert redis.sets["rt:user:1:filter"] == {"1721"}
    assert "rt:user:1:term_delta" not in redis.hashes


def test_redis_caller_merges_realtime_term_and_filter_without_changing_vector():
    redis = FakeRedis()
    redis.hashes["user1"] = {
        "term": "2,5",
        "vector": "0.1,-0.2,0.3",
        "filter": "123,456",
    }
    redis.sets["rt:user:1:filter"] = {"789"}
    redis.hashes["rt:user:1:term_delta"] = {"8": "2.0", "5": "1.0"}
    caller = RedisCaller(redis_obj=redis)
    rec_data = RecData()
    rec_data.user_info.userid = 1

    caller.call(rec_data)

    assert rec_data.user_info.user_term == [2, 5, 8]
    assert rec_data.user_info.user_filter == [123, 456, 789]
    assert rec_data.user_info.user_vector == [0.1, -0.2, 0.3]
