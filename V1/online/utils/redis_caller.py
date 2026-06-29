import logging

from data_exchange_center.config import settings
from data_exchange_center.constants import (
    RECALL_EMB_DIM,
    RECALL_REDIS_FILTER_KEY,
    RECALL_REDIS_PREFIX,
    RECALL_REDIS_TERM_KEY,
    RECALL_REDIS_VECTOR_KEY,
)
from online.utils.dto import RecData
from online.utils.observability import stage_timer


class RedisCaller:
    def __init__(self, redis_obj=None):
        if redis_obj is None:
            from redis import ConnectionPool, Redis

            pool = ConnectionPool(
                host=settings.redis.host,
                port=settings.redis.port,
                decode_responses=True,
            )
            redis_obj = Redis(connection_pool=pool)
        self.redis_obj = redis_obj

    def call(self, rec_data: RecData) -> None:
        try:
            with stage_timer(rec_data, "redis"):
                self._call(rec_data)
        except Exception as exc:
            userid = rec_data.user_info.userid
            rec_data.user_info.user_term = []
            rec_data.user_info.user_vector = [1] * RECALL_EMB_DIM
            rec_data.user_info.user_filter = []
            rec_data.user_info.is_cold_start = True
            rec_data.user_info.cold_start_reason = "redis_error"
            rec_data.trace.fallback_type = "redis_error_hot_recall"
            logging.exception(f"redis user {userid} failed, fallback to hot recall: {exc}")

    def _call(self, rec_data: RecData) -> None:
        userid = rec_data.user_info.userid
        user_key = RECALL_REDIS_PREFIX + str(userid)
        user_term = self.redis_obj.hget(user_key, RECALL_REDIS_TERM_KEY)
        user_vector = self.redis_obj.hget(user_key, RECALL_REDIS_VECTOR_KEY)
        user_filter = self.redis_obj.hget(user_key, RECALL_REDIS_FILTER_KEY)

        if user_term:
            rec_data.user_info.user_term = [int(v) for v in user_term.split(",") if v]
        else:
            rec_data.user_info.user_term = []
            rec_data.user_info.is_cold_start = True
            rec_data.user_info.cold_start_reason = "empty_user_term"
            logging.warning(f"user {userid} term empty")

        if user_vector:
            rec_data.user_info.user_vector = [float(v) for v in user_vector.split(",") if v]
        else:
            rec_data.user_info.user_vector = [1] * RECALL_EMB_DIM
            rec_data.user_info.is_cold_start = True
            rec_data.user_info.cold_start_reason = "empty_user_vector"
            logging.warning(f"user {userid} vector empty")

        if user_filter:
            rec_data.user_info.user_filter = [int(v) for v in user_filter.split(",") if v]
        else:
            rec_data.user_info.user_filter = []
            logging.warning(f"user {userid} filter empty")

        self._merge_realtime_feedback(rec_data)

        logging.info(f"******user {userid}, redis done******")

    def _merge_realtime_feedback(self, rec_data: RecData) -> None:
        userid = rec_data.user_info.userid
        prefix = f"rt:user:{userid}"

        realtime_filter = self.redis_obj.smembers(f"{prefix}:filter")
        if realtime_filter:
            merged_filter = set(rec_data.user_info.user_filter or [])
            merged_filter.update(int(itemid) for itemid in realtime_filter)
            rec_data.user_info.user_filter = sorted(merged_filter)

        term_delta = self.redis_obj.hgetall(f"{prefix}:term_delta")
        if term_delta:
            current_terms = list(rec_data.user_info.user_term or [])
            seen_terms = set(current_terms)
            realtime_terms = sorted(
                (
                    (int(genre), float(score))
                    for genre, score in term_delta.items()
                    if float(score) > 0
                ),
                key=lambda row: (-row[1], row[0]),
            )
            for genre, _ in realtime_terms:
                if genre not in seen_terms:
                    current_terms.append(genre)
                    seen_terms.add(genre)
            rec_data.user_info.user_term = current_terms
