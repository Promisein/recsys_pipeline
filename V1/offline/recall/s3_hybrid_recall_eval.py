import os
import pickle
import sys
from pathlib import Path

import pandas as pd

# 将项目根目录加入Python环境，保证可导入跨目录模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入业务常量：用户ID字段名
from data_exchange_center.constants import USERID
# 导入全量数据文件路径配置
from data_exchange_center.paths import (
    HOT_ITEM_PATH,  # 热门物品结果保存路径
    ITEM_TERM_PATH,  # 物品-类别特征数据路径
    ITEM_VECTOR_PATH,  # 物品向量数据路径
    OFFLINE_IMP_PATH,  # 离线曝光交互数据路径
    ONLINE_IMP_PATH,  # 在线曝光交互数据路径
    USER_FILTER_PATH,  # 用户过滤物品列表路径（已曝光/屏蔽物品）
    USER_TERM_PATH,  # 用户-类别偏好统计数据路径
    USER_VECTOR_PATH,  # 用户向量数据路径
)
# 导入召回策略、评估相关工具函数
from offline.recall.recall_strategies import (
    build_genre_inverted_index,  # 构建类别倒排索引
    build_ground_truth,  # 构建评估真值（用户真实点击物品）
    build_hot_items,  # 生成全局热门物品列表
    evaluate_recall_methods,  # 召回效果指标评估函数
    hot_recall_for_user,  # 热门召回
    hybrid_merge,  # 多路召回结果融合
    term_recall_for_user,  # 类别偏好召回
    vector_recall_for_user,  # 向量相似度召回
)

# ===================== 全局配置参数 =====================
# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 评估结果输出目录
OUTPUT_DIR = PROJECT_ROOT / "offline" / "recall" / "outputs"
# 召回指标评估结果CSV路径
EVAL_RESULT_PATH = OUTPUT_DIR / "hybrid_recall_eval.csv"
# 评估指标使用的Top-K数量
EVAL_K = 50
# 单路召回最大返回物品数（融合前候选池大小）
MAX_RECALL_K = 200


def load_data():
    """
    加载所有召回依赖的离线数据
    :return: 依次返回：用户类别统计、物品类别、用户过滤列表、用户向量、物品向量、离线曝光数据、在线曝光数据
    """
    # 读取序列化的特征与统计数据
    user_term = pickle.load(open(USER_TERM_PATH, "rb"))
    item_term = pickle.load(open(ITEM_TERM_PATH, "rb"))
    user_filter = pickle.load(open(USER_FILTER_PATH, "rb"))
    user_vector = pickle.load(open(USER_VECTOR_PATH, "rb"))
    item_vector = pickle.load(open(ITEM_VECTOR_PATH, "rb"))
    # 读取曝光交互表格数据
    offline_imp = pd.read_csv(OFFLINE_IMP_PATH)
    online_imp = pd.read_csv(ONLINE_IMP_PATH)

    return user_term, item_term, user_filter, user_vector, item_vector, offline_imp, online_imp


def main():
    """主函数：执行多路召回 + 结果融合 + 离线评估全流程"""
    # 1. 加载全部数据源
    (
        user_term,
        item_term,
        user_filter,
        user_vector,
        item_vector,
        offline_imp,
        online_imp,
    ) = load_data()

    # 2. 前置数据预处理
    genre2items = build_genre_inverted_index(item_term)  # 构建类别->物品倒排索引
    gt = build_ground_truth(online_imp)  # 基于在线数据构建评估真值
    # 筛选有效评估用户：同时存在真值和在线曝光记录的用户
    eval_users = sorted(set(gt.keys()) & set(online_imp[USERID].unique()))
    hot_items = build_hot_items(offline_imp)  # 基于离线交互生成全局热门物品

    # 3. 创建输出目录（不存在则新建），并保存热门物品结果
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hot_items, columns=["itemid", "hot_score"]).to_csv(HOT_ITEM_PATH, index=False)

    # 4. 初始化召回结果容器：区分四种召回方式
    recall_results = {"hot": {}, "term": {}, "vector": {}, "hybrid": {}}

    # 5. 遍历所有评估用户，逐个执行多路召回
    for userid in eval_users:
        # 单路召回：热门召回、类别召回、向量召回
        hot = hot_recall_for_user(hot_items, user_filter, userid, top_k=MAX_RECALL_K)
        term = term_recall_for_user(userid, user_term, genre2items, user_filter, top_k=MAX_RECALL_K)
        vector = vector_recall_for_user(userid, user_vector, item_vector, user_filter, top_k=MAX_RECALL_K)
        # 多路召回结果加权融合
        hybrid = hybrid_merge(term, vector, hot, top_k=MAX_RECALL_K)

        # 仅保留物品ID，存入结果字典
        recall_results["hot"][userid] = [itemid for itemid, _ in hot]
        recall_results["term"][userid] = [itemid for itemid, _ in term]
        recall_results["vector"][userid] = [itemid for itemid, _ in vector]
        recall_results["hybrid"][userid] = [itemid for itemid, _ in hybrid]

    # 6. 计算各召回方式评估指标：HitRate、Recall、NDCG
    metrics = evaluate_recall_methods(recall_results, gt, k=EVAL_K)
    eval_df = pd.DataFrame(metrics)
    # 保存评估指标到本地文件
    eval_df.to_csv(EVAL_RESULT_PATH, index=False)

    # 7. 控制台打印评估结果
    print("\nRecall method comparison:")
    print(eval_df.to_string(index=False))
    print(f"\nSaved metrics: {EVAL_RESULT_PATH}")
    print(f"Saved hot item baseline: {HOT_ITEM_PATH}")


if __name__ == "__main__":
    # 程序入口
    main()