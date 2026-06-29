import json
import pickle
import time

from data_exchange_center.config import settings
from data_exchange_center.paths import ITEM_TERM_PATH


class FeedbackCaller:
    ttl_seconds = 7 * 24 * 60 * 60
    recent_limit = 50
    event_limit = 200

    def __init__(self, redis_obj=None, item_term=None):
        if redis_obj is None:
            from redis import ConnectionPool, Redis

            pool = ConnectionPool(
                host=settings.redis.host,
                port=settings.redis.port,
                decode_responses=True,
            )
            redis_obj = Redis(connection_pool=pool)
        self.redis_obj = redis_obj
        self.item_term = item_term if item_term is not None else pickle.load(open(ITEM_TERM_PATH, "rb"))

    def record_feedback(self, userid, itemid, rating, request_id=None, ts=None):
        userid = int(userid)
        itemid = int(itemid)
        rating = float(rating)
        if rating < 1 or rating > 5:
            raise ValueError("rating must be between 1 and 5")

        label = 1 if rating > 3 else 0
        ts = int(ts if ts is not None else time.time())
        genres = sorted(int(genre) for genre in self.item_term.get(itemid, set()))
        event = {
            "userid": userid,
            "itemid": itemid,
            "rating": rating,
            "label": label,
            "request_id": request_id,
            "ts": ts,
            "genres": genres,
        }
        self._write_event(userid, itemid, label, event, genres)
        return {
            "status": "ok",
            "userid": userid,
            "itemid": itemid,
            "rating": rating,
            "label": label,
            "updated_genres": genres if label == 1 else [],
        }

    def _write_event(self, userid, itemid, label, event, genres):
        prefix = f"rt:user:{userid}"
        event_json = json.dumps(event, ensure_ascii=False, separators=(",", ":"))

        self.redis_obj.lpush(f"{prefix}:recent_feedback", event_json)
        self.redis_obj.ltrim(f"{prefix}:recent_feedback", 0, self.recent_limit - 1)
        self.redis_obj.expire(f"{prefix}:recent_feedback", self.ttl_seconds)

        self.redis_obj.lpush(f"{prefix}:events", event_json)
        self.redis_obj.ltrim(f"{prefix}:events", 0, self.event_limit - 1)
        self.redis_obj.expire(f"{prefix}:events", self.ttl_seconds)

        self.redis_obj.sadd(f"{prefix}:filter", itemid)
        self.redis_obj.expire(f"{prefix}:filter", self.ttl_seconds)

        item_set_key = "positive_items" if label == 1 else "negative_items"
        self.redis_obj.sadd(f"{prefix}:{item_set_key}", itemid)
        self.redis_obj.expire(f"{prefix}:{item_set_key}", self.ttl_seconds)

        if label == 1:
            term_key = f"{prefix}:term_delta"
            for genre in genres:
                self.redis_obj.hincrbyfloat(term_key, genre, 1.0)
            self.redis_obj.expire(term_key, self.ttl_seconds)
