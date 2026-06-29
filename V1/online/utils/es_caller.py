import logging

import pandas as pd
import urllib3
from elasticsearch import Elasticsearch

from data_exchange_center.config import settings
from data_exchange_center.constants import GENRES, HOT_SCORE, ITEMID, ITEM_ES_INDEX, ITEM_VECTOR, MAX_ITEMID
from data_exchange_center.paths import HOT_ITEM_PATH
from online.utils.dto import ItemInfo, RecData
from online.utils.observability import stage_timer

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class ESCaller:
    def __init__(self):
        self.es_obj = Elasticsearch(
            settings.elasticsearch.url,
            basic_auth=settings.elasticsearch.auth,
            verify_certs=settings.elasticsearch.verify_certs,
        )

    def call(self, rec_data: RecData) -> None:
        try:
            with stage_timer(rec_data, "es"):
                self._call(rec_data)
        except Exception as exc:
            rec_data.trace.fallback_type = "es_error_local_hot"
            logging.exception(f"es user {rec_data.user_info.userid} failed, fallback to local hot: {exc}")
            self.local_hot_recall(rec_data, rec_data.user_info.user_filter)

    def _call(self, rec_data: RecData) -> None:
        user_term = rec_data.user_info.user_term
        user_vector = rec_data.user_info.user_vector
        user_filter = rec_data.user_info.user_filter or []

        if rec_data.user_info.is_cold_start or not user_term:
            self.hot_recall(rec_data, user_filter)
            return

        term_query = {
            "bool": {
                "must": {"terms": {GENRES: user_term, "boost": 0.1}},
                "filter": {"bool": {"must_not": [{"terms": {ITEMID: user_filter}}]}},
            }
        }
        vector_query = {
            "field": ITEM_VECTOR,
            "query_vector": user_vector,
            "k": rec_data.config.recall_size,
            "num_candidates": MAX_ITEMID,
            "boost": 0.9,
            "filter": {"bool": {"must_not": {"terms": {ITEMID: user_filter}}}},
        }

        res = self.es_obj.search(
            index=ITEM_ES_INDEX,
            knn=vector_query,
            query=term_query,
            size=rec_data.config.recall_size,
        )
        seen = set()
        rec_data.item_list = []
        for hit in res["hits"]["hits"]:
            itemid = hit["_source"][ITEMID]
            if itemid in seen:
                continue
            seen.add(itemid)
            item_info = ItemInfo()
            item_info.itemid = itemid
            item_info.score = float(hit.get("_score") or 0.0)
            item_info.recall_source = "hybrid"
            rec_data.item_list.append(item_info)

        if not rec_data.item_list:
            self.hot_recall(rec_data, user_filter)
        logging.info(f"******user {rec_data.user_info.userid}, es done, recall_cnt {len(rec_data.item_list)}******")

    def hot_recall(self, rec_data: RecData, user_filter) -> None:
        filter_set = set(user_filter or [])
        res = self.es_obj.search(
            index=ITEM_ES_INDEX,
            query={"bool": {"must": [{"exists": {"field": HOT_SCORE}}]}},
            sort=[{HOT_SCORE: {"order": "desc"}}],
            size=rec_data.config.recall_size + len(filter_set),
        )
        rec_data.item_list = []
        for hit in res["hits"]["hits"]:
            itemid = hit["_source"][ITEMID]
            if itemid in filter_set:
                continue
            item_info = ItemInfo()
            item_info.itemid = itemid
            item_info.score = float(hit["_source"].get(HOT_SCORE, 0.0))
            item_info.recall_source = "hot"
            rec_data.item_list.append(item_info)
            if len(rec_data.item_list) >= rec_data.config.recall_size:
                break
        logging.info(f"******user {rec_data.user_info.userid}, hot recall done, recall_cnt {len(rec_data.item_list)}******")

    def local_hot_recall(self, rec_data: RecData, user_filter) -> None:
        filter_set = set(user_filter or [])
        rec_data.item_list = []
        hot_df = pd.read_csv(HOT_ITEM_PATH)
        for _, row in hot_df.iterrows():
            itemid = int(row[ITEMID])
            if itemid in filter_set:
                continue
            item_info = ItemInfo()
            item_info.itemid = itemid
            item_info.score = float(row[HOT_SCORE])
            item_info.recall_source = "local_hot"
            rec_data.item_list.append(item_info)
            if len(rec_data.item_list) >= rec_data.config.recall_size:
                break
