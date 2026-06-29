import json
import logging

import pandas as pd
import requests

from data_exchange_center.config import settings
from data_exchange_center.constants import ITEMID, MAX_ITEMID, USERID
from online.utils.dto import RecData
from online.utils.observability import stage_timer


class FeastCaller:
    def __init__(self):
        self.url = settings.feast.url

    def call(self, rec_data: RecData) -> None:
        with stage_timer(rec_data, "feast"):
            self._call(rec_data)

    def _call(self, rec_data: RecData) -> None:
        userid = rec_data.user_info.userid
        request_body = {
            "feature_service": "ml_user",
            "entities": {USERID: [userid]},
        }
        response = requests.post(self.url, data=json.dumps(request_body), timeout=10)
        response.raise_for_status()
        payload = response.json()

        feature_names = payload["metadata"]["feature_names"]
        if len(feature_names) != len(payload["results"]):
            raise ValueError(f"feast user feature num error, user {userid}")

        user_feature = pd.DataFrame()
        for i, col in enumerate(feature_names):
            user_feature[col] = payload["results"][i]["values"]
        rec_data.user_info.user_feature = user_feature.iloc[0].to_dict()
        logging.info(f"******user {userid}, feast done******")

    def get_all_item_feature(self):
        request_body = {
            "feature_service": "ml_item",
            "entities": {ITEMID: [v for v in range(MAX_ITEMID + 1)]},
        }
        response = requests.post(self.url, data=json.dumps(request_body), timeout=30)
        response.raise_for_status()
        payload = response.json()

        feature_names = payload["metadata"]["feature_names"]
        if len(feature_names) != len(payload["results"]) or len(feature_names) == 0:
            logging.error("******feast item feature num error, cannot start server******")
            return None

        all_item_feature = pd.DataFrame()
        for i, col in enumerate(feature_names):
            all_item_feature[col] = payload["results"][i]["values"]
        logging.info("****** feast item feature prefetch done******")
        return all_item_feature
