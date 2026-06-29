import math
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pandas as pd

# 导入数据交换中心的常量（用户ID、物品ID、标签字段名）
from data_exchange_center.constants import ITEMID, LABEL, USERID

# 类型别名：评分物品列表，元素为(物品ID, 评分)元组
ScoredItems = List[Tuple[int, float]]


def normalize_scores(items: Sequence[Tuple[int, float]]) -> Dict[int, float]:
    """
    对物品的评分进行归一化处理（Min-Max标准化），将评分缩放到[0,1]区间

    参数:
        items: 待归一化的物品评分列表，元素为(物品ID, 原始评分)元组

    返回:
        归一化后的评分字典，键为物品ID，值为归一化后的评分
    """
    # 空列表直接返回空字典
    if not items:
        return {}

    # 提取所有评分值
    scores = [score for _, score in items]
    min_score = min(scores)
    max_score = max(scores)

    # 所有评分相同时，归一化值均为1.0
    if max_score == min_score:
        return {int(itemid): 1.0 for itemid, _ in items}

    # 计算评分区间跨度，执行Min-Max归一化
    span = max_score - min_score
    return {
        int(itemid): (float(score) - min_score) / span
        for itemid, score in items
    }


def build_ground_truth(online_imp: pd.DataFrame) -> Dict[int, Set[int]]:
    """
    构建用户真实点击/转化的物品集合（地面真值）

    参数:
        online_imp: 在线曝光数据DataFrame，需包含USERID、ITEMID、LABEL字段
                    LABEL=1表示用户对该物品有正向行为（点击/转化）

    返回:
        地面真值字典，键为用户ID，值为该用户有正向行为的物品ID集合
    """
    gt: Dict[int, Set[int]] = defaultdict(set)
    for _, row in online_imp.iterrows():
        # 仅保留标签为1的正向行为记录
        if int(row[LABEL]) == 1:
            gt[int(row[USERID])].add(int(row[ITEMID]))
    # 转换为普通字典返回（避免defaultdict后续意外行为）
    return dict(gt)


def build_hot_items(interactions: pd.DataFrame, top_k: int | None = None) -> ScoredItems:
    """
    基于物品的交互数据构建热门物品列表，按热度评分排序

    热度评分计算逻辑：正向行为数 * 1e6 + 总交互数，优先按正向行为数排序，其次按总交互数
    （乘以1e6确保正向行为数是主要排序维度）

    参数:
        interactions: 物品交互数据DataFrame，需包含ITEMID、LABEL字段
        top_k: 返回的热门物品数量，None表示返回全部

    返回:
        热门物品列表，元素为(物品ID, 热度评分)元组，按热度降序、物品ID升序排列
    """
    # 按物品分组，统计正向行为数(sum)和总交互数(count)
    grouped = interactions.groupby(ITEMID)[LABEL].agg(["sum", "count"]).reset_index()
    # 计算热度评分
    grouped["hot_score"] = grouped["sum"] * 1000000 + grouped["count"]
    # 按热度降序、物品ID升序排序（ID升序保证结果可复现）
    grouped = grouped.sort_values(["hot_score", ITEMID], ascending=[False, True])
    # 提取物品ID和热度评分并转换为列表
    rows = grouped[[ITEMID, "hot_score"]].values.tolist()
    items = [(int(itemid), float(score)) for itemid, score in rows]
    # 返回top_k个物品（若指定）
    return items if top_k is None else items[:top_k]


def build_genre_inverted_index(item_term: Mapping[int, Iterable[int]]) -> Dict[int, List[int]]:
    """
    构建物品类型(genre)的倒排索引，映射每个类型到对应的物品列表

    参数:
        item_term: 物品-类型映射字典，键为物品ID，值为该物品所属的类型ID列表

    返回:
        类型倒排索引字典，键为类型ID，值为该类型下的物品ID列表
    """
    genre2items: Dict[int, List[int]] = defaultdict(list)
    for itemid, genres in item_term.items():
        for genre in genres:
            genre2items[int(genre)].append(int(itemid))
    return dict(genre2items)


def term_recall_for_user(
        userid: int,
        user_term: Mapping[int, Mapping[int, Sequence[float]]],
        genre2items: Mapping[int, Sequence[int]],
        user_filter: Mapping[int, Iterable[int]],
        top_k: int,
) -> ScoredItems:
    """
    基于用户的类型偏好进行召回（术语/类型召回）

    核心逻辑：计算用户对每个类型的偏好权重（正向行为数/总曝光数），
    对该类型下的物品累加权重作为评分，最终返回评分最高的top_k个物品

    参数:
        userid: 目标用户ID
        user_term: 用户-类型-行为统计字典，结构为：
                   {用户ID: {类型ID: [总曝光数, 正向行为数]}}
        genre2items: 类型倒排索引（类型ID->物品ID列表）
        user_filter: 用户过滤字典，键为用户ID，值为该用户需过滤的物品ID列表（如已曝光/已点击）
        top_k: 召回物品数量

    返回:
        召回的物品列表，元素为(物品ID, 评分)元组，按评分降序、物品ID升序排列
    """
    # 无该用户的类型偏好数据时返回空列表
    if userid not in user_term:
        return []

    # 构建用户过滤物品集合（避免召回已过滤的物品）
    filter_set = set(int(itemid) for itemid in user_filter.get(userid, []))
    item_scores: Dict[int, float] = defaultdict(float)

    # 遍历用户的每个类型偏好
    for genre, values in user_term[userid].items():
        # 行为统计数据不足时跳过（至少需要总曝光数和正向行为数）
        if len(values) < 2:
            continue
        imp_cnt, positive_cnt = float(values[0]), float(values[1])
        # 无曝光时跳过（避免除以0）
        if imp_cnt <= 0:
            continue

        # 计算类型权重：正向行为率（正向行为数/总曝光数）
        genre_weight = positive_cnt / imp_cnt

        # 对该类型下的物品累加权重（跳过过滤物品）
        for itemid in genre2items.get(int(genre), []):
            if itemid not in filter_set:
                item_scores[int(itemid)] += genre_weight

    # 按评分降序、物品ID升序排序，返回top_k个物品
    return sorted(item_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]


def vector_recall_for_user(
        userid: int,
        user_vectors: Sequence[Sequence[float]],
        item_vectors: Sequence[Sequence[float]],
        user_filter: Mapping[int, Iterable[int]],
        top_k: int,
) -> ScoredItems:
    """
    基于用户/物品向量的余弦相似度召回（向量召回）

    核心逻辑：计算用户向量与所有物品向量的点积（余弦相似度近似），
    取相似度最高的top_k个物品（跳过过滤物品）

    参数:
        userid: 目标用户ID
        user_vectors: 所有用户的向量矩阵，索引为用户ID，值为用户向量
        item_vectors: 所有物品的向量矩阵，索引为物品ID，值为物品向量
        user_filter: 用户过滤字典（同term_recall_for_user）
        top_k: 召回物品数量

    返回:
        召回的物品列表，元素为(物品ID, 相似度评分)元组，按评分降序、物品ID升序排列
    """
    # 用户ID超出向量矩阵范围时返回空列表
    if userid < 0 or userid >= len(user_vectors):
        return []

    # 转换为numpy数组（提升计算效率）
    user_vec = np.asarray(user_vectors[userid], dtype=np.float32)
    item_mat = np.asarray(item_vectors, dtype=np.float32)

    # 计算用户向量与所有物品向量的点积（余弦相似度，向量已归一化时等价）
    scores = item_mat @ user_vec

    # 构建用户过滤物品集合
    filter_set = set(int(itemid) for itemid in user_filter.get(userid, []))

    # 筛选有效物品（物品ID>0且未被过滤），生成候选列表
    candidates = [
        (itemid, float(score))
        for itemid, score in enumerate(scores)
        if itemid > 0 and itemid not in filter_set
    ]

    # 按评分降序、物品ID升序排序，返回top_k个物品
    return sorted(candidates, key=lambda x: (-x[1], x[0]))[:top_k]


def hot_recall_for_user(
        hot_items: Sequence[Tuple[int, float]],
        user_filter: Mapping[int, Iterable[int]],
        userid: int,
        top_k: int,
) -> ScoredItems:
    """
    基于热门物品列表的召回（热门召回）

    核心逻辑：从全局热门物品列表中过滤掉用户已过滤的物品，返回前top_k个

    参数:
        hot_items: 全局热门物品列表（同build_hot_items返回值）
        user_filter: 用户过滤字典（同term_recall_for_user）
        userid: 目标用户ID
        top_k: 召回物品数量

    返回:
        召回的热门物品列表，元素为(物品ID, 热度评分)元组
    """
    # 构建用户过滤物品集合
    filter_set = set(int(itemid) for itemid in user_filter.get(userid, []))
    # 过滤物品并取前top_k个
    return [
               (int(itemid), float(score))
               for itemid, score in hot_items
               if int(itemid) not in filter_set
           ][:top_k]


def hybrid_merge(
        term_items: Sequence[Tuple[int, float]],
        vector_items: Sequence[Tuple[int, float]],
        hot_items: Sequence[Tuple[int, float]],
        top_k: int,
        weights: tuple[float, float, float] = (0.4, 0.5, 0.1),
) -> ScoredItems:
    """
    混合合并三种召回结果（类型召回、向量召回、热门召回）

    核心逻辑：先对各召回结果的评分归一化，再按指定权重加权求和，
    最终返回总分最高的top_k个物品

    参数:
        term_items: 类型召回结果列表
        vector_items: 向量召回结果列表
        hot_items: 热门召回结果列表
        top_k: 最终返回的物品数量
        weights: 三种召回结果的权重，顺序为(类型召回权重, 向量召回权重, 热门召回权重)

    返回:
        混合后的物品列表，元素为(物品ID, 加权总分)元组，按总分降序、物品ID升序排列
    """
    # 对各召回结果的评分进行归一化
    term_scores = normalize_scores(term_items)
    vector_scores = normalize_scores(vector_items)
    hot_scores = normalize_scores(hot_items)

    # 收集所有召回结果中的物品ID
    all_itemids = set(term_scores) | set(vector_scores) | set(hot_scores)
    merged = []

    # 计算每个物品的加权总分
    for itemid in all_itemids:
        score = (
                weights[0] * term_scores.get(itemid, 0.0)  # 类型召回权重得分
                + weights[1] * vector_scores.get(itemid, 0.0)  # 向量召回权重得分
                + weights[2] * hot_scores.get(itemid, 0.0)  # 热门召回权重得分
        )
        merged.append((itemid, score))

    # 按总分降序、物品ID升序排序，返回top_k个物品
    return sorted(merged, key=lambda x: (-x[1], x[0]))[:top_k]


def ndcg_at_k(rec_items: Sequence[int], gt_items: Set[int], k: int) -> float:
    """
    计算NDCG@k（归一化折损累积增益），评估召回结果的排序质量

    NDCG公式：DCG@k / IDCG@k
    - DCG@k: 召回列表前k个物品的折损增益（命中物品的增益为1/log2(位置+2)）
    - IDCG@k: 理想折损增益（所有真实命中物品按最优顺序排列的DCG）

    参数:
        rec_items: 召回的物品ID列表（已排序）
        gt_items: 用户真实正向行为的物品ID集合
        k: 评估的Top-k数量

    返回:
        NDCG@k值，范围[0,1]，值越高表示排序质量越好
    """
    # 空召回列表、空真实集合或k<=0时返回0
    if not rec_items or not gt_items or k <= 0:
        return 0.0

    # 计算DCG@k
    dcg = 0.0
    for idx, itemid in enumerate(rec_items[:k]):
        if itemid in gt_items:
            # 位置从0开始，所以分母是log2(idx+2)（如第1位是log2(2)=1，第2位是log2(3)）
            dcg += 1.0 / math.log2(idx + 2)

    # 计算IDCG@k（理想DCG）
    ideal_hits = min(len(gt_items), k)  # 理想命中数为真实物品数和k的较小值
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))

    # 归一化（避免除以0）
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_recall_methods(
        recall_results: Mapping[str, Mapping[int, Sequence[int]]],
        gt: Mapping[int, Set[int]],
        k: int,
) -> List[dict]:
    """
    评估多种召回方法的效果，计算HitRate@k、Recall@k、NDCG@k指标

    指标说明：
    - HitRate@k: 至少命中一个真实物品的用户占比
    - Recall@k: 召回命中的真实物品数占总真实物品数的比例
    - NDCG@k: 所有用户的NDCG@k平均值

    参数:
        recall_results: 召回结果字典，结构为{召回方法名: {用户ID: 召回物品ID列表}}
        gt: 地面真值字典（同build_ground_truth返回值）
        k: 评估的Top-k数量

    返回:
        评估结果列表，每个元素为字典，包含方法名和对应的三个评估指标
    """
    rows = []
    n_users = len(gt)  # 参与评估的用户总数
    total_gt = sum(len(items) for items in gt.values())  # 所有用户的真实物品总数

    # 遍历每种召回方法
    for method, user_results in recall_results.items():
        hit_users = 0  # 至少命中一个真实物品的用户数
        hit_items = 0  # 召回命中的真实物品总数
        ndcg_sum = 0.0  # 所有用户的NDCG@k之和

        # 遍历每个用户的真实数据
        for userid, gt_items in gt.items():
            # 获取该用户的召回结果（取前k个）
            rec_items = list(user_results.get(userid, []))[:k]
            # 计算命中的物品集合
            hits = set(rec_items) & gt_items

            # 更新命中用户数
            if hits:
                hit_users += 1
            # 更新命中物品数
            hit_items += len(hits)
            # 更新NDCG总和
            ndcg_sum += ndcg_at_k(rec_items, gt_items, k)

        # 计算各指标并添加到结果列表
        rows.append(
            {
                "method": method,
                # HitRate@k = 命中用户数 / 总用户数
                f"HitRate@{k}": round(hit_users / n_users, 4) if n_users else 0.0,
                # Recall@k = 命中物品数 / 总真实物品数
                f"Recall@{k}": round(hit_items / total_gt, 4) if total_gt else 0.0,
                # NDCG@k = 所有用户NDCG平均值
                f"NDCG@{k}": round(ndcg_sum / n_users, 4) if n_users else 0.0,
            }
        )
    return rows