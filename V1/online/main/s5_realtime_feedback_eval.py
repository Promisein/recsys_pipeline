# -*- coding: utf-8 -*-
"""
实时反馈评估脚本

该脚本使用 MovieLens online_imp.csv 数据评估实时反馈机制的效果。

核心流程：
1. 将每个用户的保留正反馈交互分为两部分：
   - feedback_window: 早期正反馈物品，通过 /feedback 接口提交（rating=5）
   - eval_window: 后期正反馈物品，作为评估的 Ground Truth

2. 对比提交反馈前后的 /ml/rec 推荐结果：
   - baseline: 提交反馈前的推荐结果
   - realtime: 提交反馈后的推荐结果

3. 计算评估指标（HitRate@K、Recall@K、NDCG@K），分析实时反馈的效果

使用示例：
    python online/main/s5_realtime_feedback_eval.py --limit 100 --feedback-n 2
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
import requests
from tqdm import tqdm

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入项目配置和常量
from data_exchange_center.config import settings
from data_exchange_center.constants import ITEMID, LABEL, TS, USERID
from data_exchange_center.paths import ONLINE_IMP_PATH
from offline.recall.recall_strategies import evaluate_recall_methods
from online.main.s4_online_result_eval import OnlineEvalError, fetch_recommendations

# 项目根目录和输出路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "online" / "main" / "outputs"
REALTIME_EVAL_RESULT_PATH = OUTPUT_DIR / "realtime_feedback_eval.csv"


def split_feedback_and_eval_windows(
    online_imp: pd.DataFrame,
    feedback_n: int,
    min_eval_items: int,
    limit: int | None = None,
) -> tuple[list[int], dict[int, list[int]], dict[int, set[int]]]:
    """
    将用户的正反馈交互划分为反馈窗口和评估窗口

    参数:
        online_imp: 在线交互数据，包含 userid、itemid、label、ts 字段
        feedback_n: 每个用户用于反馈的正反馈物品数量
        min_eval_items: 每个用户用于评估的最少正反馈物品数量
        limit: 限制评估的用户数量，None 表示不限制

    返回:
        tuple: (用户列表, 反馈物品字典, Ground Truth 字典)
            - users: 符合条件的用户 ID 列表
            - feedback_items: {userid: [itemid1, itemid2, ...]} 用于反馈的物品
            - ground_truth: {userid: {itemid1, itemid2, ...}} 用于评估的物品

    异常:
        ValueError: 当 feedback_n 或 min_eval_items 不为正数时抛出

    策略:
        1. 按用户和时间戳排序
        2. 提取每个用户的正反馈物品（label=1）
        3. 前 feedback_n 个物品作为反馈窗口
        4. 剩余物品作为评估窗口
        5. 只保留正反馈物品数量 >= feedback_n + min_eval_items 的用户
    """
    if feedback_n <= 0:
        raise ValueError("feedback_n must be positive")
    if min_eval_items <= 0:
        raise ValueError("min_eval_items must be positive")

    feedback_items: dict[int, list[int]] = {}
    ground_truth: dict[int, set[int]] = {}

    # 按用户和时间戳排序，提取正反馈物品
    for userid, group in online_imp.sort_values([USERID, TS]).groupby(USERID):
        positive_items = [
            int(itemid)
            for itemid in group.loc[group[LABEL] == 1, ITEMID].tolist()
        ]

        # 检查是否有足够的正反馈物品
        if len(positive_items) < feedback_n + min_eval_items:
            continue

        # 划分反馈窗口和评估窗口
        feedback = positive_items[:feedback_n]
        eval_items = set(positive_items[feedback_n:])

        # 再次检查评估窗口是否有足够物品
        if len(eval_items) < min_eval_items:
            continue

        userid = int(userid)
        feedback_items[userid] = feedback
        ground_truth[userid] = eval_items

    # 排序并限制用户数量
    users = sorted(feedback_items)
    if limit is not None:
        users = users[:limit]
        feedback_items = {userid: feedback_items[userid] for userid in users}
        ground_truth = {userid: ground_truth[userid] for userid in users}

    return users, feedback_items, ground_truth


def build_feedback_payloads(userid: int, itemids: Sequence[int], request_id: str | None = None) -> list[dict]:
    """
    构建反馈请求的 payload 列表

    参数:
        userid: 用户 ID
        itemids: 物品 ID 列表
        request_id: 可选的请求 ID，用于追踪

    返回:
        list[dict]: 反馈请求 payload 列表，每个 payload 包含：
            - userid: 用户 ID
            - itemid: 物品 ID
            - rating: 评分（固定为 5，表示正反馈）
            - request_id: 请求 ID（可选）

    注意:
        所有反馈都使用 rating=5，表示用户对这些物品给出了最高评分
    """
    return [
        {
            "userid": int(userid),
            "itemid": int(itemid),
            "rating": 5,
            "request_id": request_id,
        }
        for itemid in itemids
    ]


def post_feedbacks(feedback_url: str, payloads: Sequence[Mapping], timeout: float) -> list[str]:
    """
    批量提交反馈请求到 /feedback 接口

    参数:
        feedback_url: 反馈接口的 URL
        payloads: 反馈请求 payload 列表
        timeout: 请求超时时间（秒）

    返回:
        list[str]: 错误信息列表，空列表表示所有请求都成功

    处理逻辑:
        1. 遍历所有 payload，逐个发送 POST 请求
        2. 检查响应状态码，非 200 视为失败
        3. 捕获网络异常，记录错误信息
        4. 返回所有失败请求的错误信息
    """
    errors: list[str] = []
    for payload in payloads:
        try:
            response = requests.post(feedback_url, json=dict(payload), timeout=timeout)
            if response.status_code != 200:
                errors.append(
                    f"userid={payload.get('userid')} itemid={payload.get('itemid')} "
                    f"bad status={response.status_code}, body={response.text[:200]}"
                )
        except requests.RequestException as exc:
            errors.append(f"userid={payload.get('userid')} itemid={payload.get('itemid')} feedback failed: {exc}")
    return errors


def build_comparison_rows(
    baseline_results: Mapping[int, Sequence[int]],
    realtime_results: Mapping[int, Sequence[int]],
    ground_truth: Mapping[int, set[int]],
    k: int,
) -> list[dict]:
    """
    构建对比评估结果行

    参数:
        baseline_results: 基线推荐结果 {userid: [itemid1, itemid2, ...]}
        realtime_results: 实时反馈后的推荐结果 {userid: [itemid1, itemid2, ...]}
        ground_truth: Ground Truth {userid: {itemid1, itemid2, ...}}
        k: 评估的 Top-K 值

    返回:
        list[dict]: 评估结果行列表，每行包含：
            - method: 方法名称（"baseline" 或 "realtime"）
            - HitRate@K: 命中率
            - Recall@K: 召回率
            - NDCG@K: 归一化折损累计增益
            - users: 评估用户数

    计算逻辑:
        使用 evaluate_recall_methods 函数计算两种方法的评估指标
    """
    rows = evaluate_recall_methods(
        {
            "baseline": baseline_results,
            "realtime": realtime_results,
        },
        ground_truth,
        k=k,
    )
    for row in rows:
        row["users"] = len(ground_truth)
    return rows


def run_realtime_feedback_eval(
    rec_url: str,
    feedback_url: str,
    k: int,
    feedback_n: int,
    min_eval_items: int,
    limit: int | None,
    timeout: float,
) -> pd.DataFrame:
    """
    执行实时反馈评估的主流程

    参数:
        rec_url: 推荐接口 URL
        feedback_url: 反馈接口 URL
        k: 评估的 Top-K 值
        feedback_n: 每个用户用于反馈的正反馈物品数量
        min_eval_items: 每个用户用于评估的最少正反馈物品数量
        limit: 限制评估的用户数量，None 表示不限制
        timeout: 请求超时时间（秒）

    返回:
        pd.DataFrame: 评估结果 DataFrame，包含 baseline 和 realtime 的对比指标

    评估流程:
        1. 加载在线交互数据 online_imp.csv
        2. 划分反馈窗口和评估窗口
        3. 对每个用户执行：
           a. 获取基线推荐结果（提交反馈前）
           b. 提交反馈请求（rating=5）
           c. 获取实时推荐结果（提交反馈后）
        4. 计算并对比两种方法的评估指标
        5. 保存结果到 CSV 文件
        6. 打印评估报告和错误信息
    """
    # 步骤 1: 加载在线交互数据
    online_imp = pd.read_csv(ONLINE_IMP_PATH)

    # 步骤 2: 划分反馈窗口和评估窗口
    users, feedback_items, ground_truth = split_feedback_and_eval_windows(
        online_imp,
        feedback_n=feedback_n,
        min_eval_items=min_eval_items,
        limit=limit,
    )

    # 初始化结果存储
    baseline_results: dict[int, list[int]] = {}
    realtime_results: dict[int, list[int]] = {}
    errors: list[str] = []

    # 打印评估配置信息
    print(f"\nRealtime feedback eval users={len(users)}, feedback_n={feedback_n}, k={k}")

    # 步骤 3: 对每个用户执行评估流程
    for userid in tqdm(users, desc="realtime eval", unit="user", bar_format="{l_bar}{bar:20}{r_bar}"):
        request_id = None

        # 3a. 获取基线推荐结果（提交反馈前）
        try:
            baseline_results[userid] = fetch_recommendations(rec_url, userid, timeout)
        except OnlineEvalError as exc:
            errors.append(str(exc))
            baseline_results[userid] = []

        # 3b. 提交反馈请求
        payloads = build_feedback_payloads(userid, feedback_items[userid], request_id=request_id)
        errors.extend(post_feedbacks(feedback_url, payloads, timeout))

        # 3c. 获取实时推荐结果（提交反馈后）
        try:
            realtime_results[userid] = fetch_recommendations(rec_url, userid, timeout)
        except OnlineEvalError as exc:
            errors.append(str(exc))
            realtime_results[userid] = []

    # 步骤 4: 计算并对比两种方法的评估指标
    rows = build_comparison_rows(baseline_results, realtime_results, ground_truth, k=k)

    # 添加元数据
    for row in rows:
        row["requested_users"] = len(users)
        row["failed_events"] = len(errors)
        row["feedback_n"] = feedback_n
        row["min_eval_items"] = min_eval_items

    # 步骤 5: 保存结果到 CSV 文件
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(REALTIME_EVAL_RESULT_PATH, index=False)

    # 步骤 6: 打印评估报告
    print("\n" + "=" * 60)
    print("Realtime feedback evaluation report")
    print("=" * 60)
    print(result_df.to_string(index=False))
    print(f"\nSaved metrics: {REALTIME_EVAL_RESULT_PATH}")

    # 打印错误信息
    if errors:
        print(f"\nErrors: {len(errors)}")
        for err in errors[:5]:
            print(f"- {err}")

    return result_df


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数

    返回:
        argparse.Namespace: 包含以下参数的命名空间：
            - rec_url: 推荐接口 URL（默认: {settings.flask.url}/ml/rec）
            - feedback_url: 反馈接口 URL（默认: {settings.flask.url}/feedback）
            - k: 评估的 Top-K 值（默认: 50）
            - feedback_n: 每个用户用于反馈的正反馈物品数量（默认: 1）
            - min_eval_items: 每个用户用于评估的最少正反馈物品数量（默认: 1）
            - limit: 限制评估的用户数量，0 表示不限制（默认: 100）
            - timeout: 请求超时时间（秒，默认: 5.0）
    """
    parser = argparse.ArgumentParser(
        description="Evaluate realtime feedback by splitting online_imp.csv into feedback and eval windows."
    )
    parser.add_argument("--rec-url", default=f"{settings.flask.url}/ml/rec")
    parser.add_argument("--feedback-url", default=f"{settings.flask.url}/feedback")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--feedback-n", type=int, default=1)
    parser.add_argument("--min-eval-items", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100, help="0 means all eligible users")
    parser.add_argument("--timeout", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    """
    主函数：解析参数并执行实时反馈评估

    流程:
        1. 解析命令行参数
        2. 将 limit=0 转换为 None（表示不限制用户数量）
        3. 调用 run_realtime_feedback_eval 执行评估
    """
    args = parse_args()
    limit = None if args.limit == 0 else args.limit
    run_realtime_feedback_eval(
        rec_url=args.rec_url,
        feedback_url=args.feedback_url,
        k=args.k,
        feedback_n=args.feedback_n,
        min_eval_items=args.min_eval_items,
        limit=limit,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
