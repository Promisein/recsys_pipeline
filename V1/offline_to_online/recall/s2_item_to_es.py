import sys
import os
# 递归向上追溯三层目录，将项目根目录加入Python环境变量
# 保证当前脚本可以正常导入项目内其他模块、常量与路径配置
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Elasticsearch 核心客户端与批量导入工具
from elasticsearch import Elasticsearch
from elasticsearch import helpers
# 加载序列化的物品标签、向量数据
import pickle
# 延时等待，保证ES服务完全启动后再执行操作
import time
# 项目全局常量（索引名、字段名、向量维度、账号密码等）
from data_exchange_center.constants import *
from data_exchange_center.config import settings
# 物品标签、物品向量文件路径
from data_exchange_center.paths import ITEM_TERM_PATH, ITEM_VECTOR_PATH
# 关闭HTTPS不安全请求警告
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import pandas as pd
from offline.recall.recall_strategies import build_hot_items
from data_exchange_center.paths import HOT_ITEM_PATH, OFFLINE_IMP_PATH


def load_data():
    """
    加载物品侧离线数据
    :return: item_dict 物品-标签映射字典, item_vector 物品向量数组
    """
    # 读取物品标签数据：key=物品ID，value=该物品所属类型标签列表
    item_dict = pickle.load(open(ITEM_TERM_PATH, "rb"))
    # 读取MF模型训练产出的物品Embedding向量
    item_vector = pickle.load(open(ITEM_VECTOR_PATH, "rb"))
    offline_imp = pd.read_csv(OFFLINE_IMP_PATH)
    hot_items = build_hot_items(offline_imp)
    pd.DataFrame(hot_items, columns=[ITEMID, HOT_SCORE]).to_csv(HOT_ITEM_PATH, index=False)
    hot_score = {itemid: score for itemid, score in hot_items}
    return item_dict, item_vector, hot_score


if __name__ == '__main__':
    # 加载全量物品标签与向量数据
    item_dict, item_vector, hot_score = load_data()

    # 延时10秒，防止ES容器/服务未完全就绪导致连接失败
    time.sleep(10)

    # 初始化ES客户端
    # 连接地址：本地9200端口，携带账号密码；关闭证书校验（本地测试环境）
    es = Elasticsearch(
        settings.elasticsearch.url,
        basic_auth=settings.elasticsearch.auth,
        verify_certs=settings.elasticsearch.verify_certs,
    )

    # ===================== 1. 创建ES索引 & 定义字段映射 =====================
    # 判断目标物品索引是否存在，不存在则新建
    if not es.indices.exists(index=ITEM_ES_INDEX):
        print(ITEM_ES_INDEX, "need create")
        # 定义索引结构（Mapping），声明每个字段的类型与配置
        create_mapping = {
            "properties": {
                # 物品ID，长整型
                ITEMID: {
                    "type": "long"
                },
                # 物品类型标签，长整型（多标签存储）
                GENRES: {
                    "type": "long"
                },
                # 物品向量字段，专门用于向量检索
                ITEM_VECTOR: {
                    "type": "dense_vector",       # 稠密向量类型
                    "dims": RECALL_EMB_DIM,       # 向量维度，与训练时Embedding维度保持一致
                    "index": True,                # 开启向量索引，支持KNN近邻检索
                    "similarity": "cosine"        # 相似度计算方式：余弦相似度
                },
                HOT_SCORE: {
                    "type": "double"
                }
            }
        }
        # 创建索引并应用字段映射
        es.indices.create(index=ITEM_ES_INDEX, mappings=create_mapping)
        print("create done")
        # 忽略400错误码，避免重复操作报错
        es.options(ignore_status=400)

    # ===================== 2. 清空索引原有数据（防止重复导入） =====================
    # 匹配索引内所有文档
    all_query = {
        "match_all": {}
    }
    # 根据查询条件删除全量历史数据
    es.delete_by_query(index=ITEM_ES_INDEX, query=all_query)

    # ===================== 3. 批量构造数据并导入ES =====================
    # 组装批量写入的文档列表：遍历所有物品，封装ID、标签、向量
    action = [{
        "_index": ITEM_ES_INDEX,    # 指定写入的索引名
        ITEMID: i,                  # 物品ID
        GENRES: list(item_dict[i]), # 物品对应的所有类型标签
        ITEM_VECTOR: item_vector[i], # 物品Embedding向量
        HOT_SCORE: hot_score.get(i, 0.0)
    } for i in item_dict]

    # 使用helpers.bulk批量导入数据，效率远高于单条插入
    helpers.bulk(client=es, actions=action)

    # 延时10秒，等待ES完成数据落盘与索引构建
    time.sleep(10)

    # 查询索引内总文档数，验证导入总量
    total_count = es.search(index=ITEM_ES_INDEX, query=all_query)["hits"]["total"]["value"]
    print("all data count: ", total_count)

    # ===================== 4. 测试标签检索（Term/多标签召回） =====================
    test_genre = 2  # 待测试的类型标签ID，可自行修改
    cnt_true = 0    # 统计本地数据中，包含该标签的物品真实数量

    # 遍历本地原始数据，统计真实数量
    for i in item_dict:
        if test_genre in item_dict[i]:
            cnt_true += 1

    # 构造ES多标签查询：查询包含指定类型标签的文档
    term_query = {
        "terms": {
            GENRES: [test_genre],
            "boost": 0.1  # 权重系数，用于后续组合查询打分
        }
    }
    # 执行标签检索
    res = es.search(index=ITEM_ES_INDEX, query=term_query)
    cnt_hit = res["hits"]["total"]["value"]  # ES检索命中数量

    # 对比真实数量与检索结果，校验标签索引是否正常
    print(f"check term index with genre {test_genre}: true {cnt_true}, hit {cnt_hit}. ",
          "test passed!" if cnt_true == cnt_hit else "test failed!")

    # ===================== 5. 测试向量近邻检索（KNN向量召回） =====================
    test_itemid = 2333  # 待测试的物品ID，可自行修改
    # 取出该物品的向量，作为检索查询向量
    query_vector = item_vector[test_itemid]

    # 构造ES向量KNN查询参数
    vector_query = {
        "field": ITEM_VECTOR,       # 检索依赖的向量字段
        "query_vector": query_vector, # 参考向量
        "k": 20,                    # 最终返回Top20个相似物品
        "num_candidates": 500,       # 粗筛候选集数量，越大召回越全、耗时略增
        "boost": 0.9                # 向量检索打分权重
    }
    # 执行向量近邻检索
    res = es.search(index=ITEM_ES_INDEX, knn=vector_query)
    # 取相似度最高的第一个结果的物品ID
    hit_1_itemid = res["hits"]["hits"][0]["_source"]["itemid"]

    # 校验：自身向量检索，第一个结果理应是物品本身
    print(f"check vector index with id {test_itemid}: true {test_itemid}, hit {hit_1_itemid}. ",
          "test passed!" if hit_1_itemid == test_itemid else "test failed!")

    # ===================== 6. 组合查询：向量召回 + 标签召回 融合 =====================
    # 同时使用KNN向量检索 + 标签检索，实现两路召回融合，线上核心检索逻辑
    print("knn and term combined query result:")
    print(es.search(index=ITEM_ES_INDEX, knn=vector_query, query=term_query))
