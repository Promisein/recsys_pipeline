import logging
import pickle
from operator import attrgetter

import numpy as np
import tritonclient.grpc as triton_client

from data_exchange_center.config import settings
from data_exchange_center.parse_feat_meta import get_feature_def
from data_exchange_center.paths import FEAT_META_PATH
from online.utils.dto import RecData
from online.utils.feast_caller import FeastCaller
from online.utils.observability import fallback_rank, stage_timer


class TritonCaller:
    def __init__(self):
        self.url = settings.triton.grpc_url
        feat_meta = pickle.load(open(FEAT_META_PATH, "rb"))
        _, _, _, sparse_id_feat, sparse_side_feat, dense_feat = get_feature_def(feat_meta)

        self.sparse_id_feat = sparse_id_feat
        self.sparse_side_feat = sparse_side_feat
        self.dense_feat = dense_feat
        try:
            self.all_item_feature = FeastCaller().get_all_item_feature()
        except Exception as exc:
            logging.exception(f"triton item feature prefetch failed: {exc}")
            self.all_item_feature = None

    def call(self, rec_data: RecData) -> None:
        try:
            with stage_timer(rec_data, "triton"):
                self._call(rec_data)
        except Exception as exc:
            logging.exception(f"triton user {rec_data.user_info.userid} failed, fallback rank: {exc}")
            fallback_rank(rec_data, "triton_error_recall_score")

    def _call(self, rec_data: RecData) -> None:
        if self.all_item_feature is None or rec_data.user_info.user_feature is None:
            fallback_rank(rec_data, "missing_feature_recall_score")
            return

        all_feature = dict(rec_data.user_info.user_feature)
        n_items = len(rec_data.item_list)
        for i in range(n_items):
            rec_data.item_list[i].item_feature = self.all_item_feature.iloc[rec_data.item_list[i].itemid].to_dict()

        has_none_col = set()
        partition_size = rec_data.config.rank_partition_size
        mb_iter = n_items // partition_size if n_items % partition_size == 0 else n_items // partition_size + 1
        client = triton_client.InferenceServerClient(url=self.url)

        for mb in range(mb_iter):
            samples = []
            for i in range(mb * partition_size, min((mb + 1) * partition_size, n_items)):
                sample = []
                item_feature = rec_data.item_list[i].item_feature
                merged_feature = dict(all_feature)
                merged_feature.update(item_feature)

                for col in self.sparse_id_feat + self.sparse_side_feat:
                    if merged_feature[col] is None:
                        has_none_col.add(col)
                        sample.append(0)
                    else:
                        sample.append(merged_feature[col])
                for col in self.dense_feat:
                    if merged_feature[col] is None:
                        has_none_col.add(col)
                        sample.append(0.0)
                    else:
                        sample.append(merged_feature[col])
                samples.append(sample)

            samples_np = np.array(samples)
            input_name = "ml_input"
            inputs = [triton_client.InferInput(input_name, samples_np.shape, "FP32")]
            inputs[0].set_data_from_numpy(samples_np.astype(np.float32))
            output_name = "ml_output"
            outputs = [triton_client.InferRequestedOutput(output_name)]

            response = client.infer(model_name="ml_rec", inputs=inputs, outputs=outputs)
            online_pred = response.as_numpy(output_name)
            for i in range(mb * partition_size, min((mb + 1) * partition_size, n_items)):
                rec_data.item_list[i].score = online_pred[i - mb * partition_size][0]

        if has_none_col:
            logging.warning(f"triton user {rec_data.user_info.userid} has none col!, {has_none_col}")

        rec_data.item_list = sorted(rec_data.item_list, key=attrgetter("score"), reverse=True)
        logging.info(f"******user {rec_data.user_info.userid}, triton done******")
