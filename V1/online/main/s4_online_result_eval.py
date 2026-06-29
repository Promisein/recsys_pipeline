# -*- coding: utf-8 -*-
"""
在线推荐结果评估模块

该脚本用于评估线上推荐系统的最终推荐结果质量：
1. 调用运行中的 FastAPI `/ml/rec` 端点获取推荐列表
2. 收集完整在线推荐链返回的 TopN 物品列表
3. 与 `online_imp.csv` 中的真实标签（来自 istest=2 的未来交互数据）进行对比
4. 计算 HitRate、Recall、NDCG 等评估指标

主要流程：
- 加载测试用户及其真实交互数据
- 遍历用户调用推荐 API 获取推荐结果
- 使用 tqdm 显示评估进度
- 计算并输出评估指标
- 保存结果到 CSV 文件
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
import requests
from tqdm import tqdm  # 进度条库，用于显示评估进度

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_exchange_center.config import settings
from data_exchange_center.constants import USERID
from data_exchange_center.paths import ONLINE_IMP_PATH
from offline.recall.recall_strategies import build_ground_truth, evaluate_recall_methods


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "online" / "main" / "outputs"
ONLINE_EVAL_RESULT_PATH = OUTPUT_DIR / "online_result_eval.csv"


class OnlineEvalError(RuntimeError):
    """
    在线评估异常类
    
    当无法获取或解析推荐 API 响应时抛出此异常
    """


def extract_itemids(response_json: Mapping) -> list[int]:
    """
    从推荐 API 响应中提取物品 ID 列表
    
    Args:
        response_json: API 返回的 JSON 数据
        
    Returns:
        物品 ID 列表
        
    Raises:
        OnlineEvalError: 当 item_list 不是列表类型时
    """
    item_list = response_json.get("item_list", [])
    if not isinstance(item_list, list):
        raise OnlineEvalError("response item_list is not a list")

    itemids: list[int] = []
    for item in item_list:
        if not isinstance(item, Mapping) or "itemid" not in item:
            continue
        itemids.append(int(item["itemid"]))
    return itemids


def fetch_recommendations(url: str, userid: int, timeout: float) -> list[int]:
    """
    调用在线推荐 API 获取推荐结果
    
    Args:
        url: 推荐 API 的完整 URL
        userid: 用户 ID
        timeout: 请求超时时间（秒）
        
    Returns:
        推荐物品 ID 列表
        
    Raises:
        OnlineEvalError: 请求失败、响应状态码非 200 或响应非 JSON 格式时
    """
    try:
        response = requests.post(url, json={"userid": int(userid)}, timeout=timeout)
    except requests.RequestException as exc:
        raise OnlineEvalError(f"userid={userid} request failed: {exc}") from exc

    if response.status_code != 200:
        raise OnlineEvalError(
            f"userid={userid} bad status={response.status_code}, body={response.text[:200]}"
        )

    try:
        response_json = response.json()
    except ValueError as exc:
        raise OnlineEvalError(f"userid={userid} response is not JSON") from exc

    return extract_itemids(response_json)


def evaluate_online_recommendations(
    online_results: Mapping[int, Sequence[int]],
    ground_truth: Mapping[int, set[int]],
    k: int,
) -> dict:
    """
    评估在线推荐结果，计算各项指标
    
    Args:
        online_results: 在线推荐结果，key 为用户 ID，value 为推荐物品列表
        ground_truth: 真实标签数据，key 为用户 ID，value 为真实交互物品集合
        k: 评估的 Top-K 值
        
    Returns:
        包含评估指标的字典（HitRate、Recall、NDCG 等）
    """
    eval_ground_truth = {
        int(userid): ground_truth[int(userid)]
        for userid in online_results
        if int(userid) in ground_truth
    }
    metrics = evaluate_recall_methods({"online": online_results}, eval_ground_truth, k=k)
    row = metrics[0] if metrics else {"method": "online"}
    row["users"] = len(online_results)
    return row


def load_eval_users(limit: int | None = None) -> tuple[list[int], dict[int, set[int]]]:
    """
    加载评估用户及其真实交互数据
    
    从 online_imp.csv 加载 istest=2 的未来行为数据，构建真实标签
    
    Args:
        limit: 用户数量限制，None 表示加载全部用户
        
    Returns:
        (用户 ID 列表, 真实标签字典)
    """
    online_imp = pd.read_csv(ONLINE_IMP_PATH)
    ground_truth = build_ground_truth(online_imp)
    users = sorted(ground_truth.keys())
    if limit is not None:
        users = users[:limit]
    return users, ground_truth


def run_online_eval(url: str, k: int, limit: int | None, timeout: float) -> pd.DataFrame:
    """
    执行在线推荐结果评估主流程
    
    Args:
        url: 推荐 API 的完整 URL
        k: 评估的 Top-K 值
        limit: 用户数量限制，None 表示评估全部用户
        timeout: 请求超时时间（秒）
        
    Returns:
        包含评估结果的 DataFrame
    """
    # 加载评估用户和真实标签
    users, ground_truth = load_eval_users(limit=limit)
    online_results: dict[int, list[int]] = {}
    errors: list[str] = []

    # 使用 tqdm 显示评估进度条
    print(f"\n开始评估在线推荐结果，共 {len(users)} 个用户...")
    for userid in tqdm(users, desc="评估进度", unit="用户", bar_format="{l_bar}{bar:20}{r_bar}"):
        try:
            online_results[userid] = fetch_recommendations(url, userid, timeout)
        except OnlineEvalError as exc:
            errors.append(str(exc))
            online_results[userid] = []

    # 计算评估指标
    row = evaluate_online_recommendations(online_results, ground_truth, k=k)
    row["requested_users"] = len(users)
    row["failed_users"] = len(errors)
    row["url"] = url

    # 保存结果到 CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame([row])
    result_df.to_csv(ONLINE_EVAL_RESULT_PATH, index=False)

    # 输出评估报告
    print("\n" + "="*60)
    print("在线推荐结果评估报告")
    print("="*60)
    print(result_df.to_string(index=False))
    print(f"\n评估结果已保存至: {ONLINE_EVAL_RESULT_PATH}")

    # 输出错误信息
    if errors:
        print(f"\n错误统计: 共 {len(errors)} 个请求失败")
        print("\n错误示例（前5条）:")
        for err in errors[:5]:
            print(f"- {err}")

    return result_df


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    
    Returns:
        包含命令行参数的 Namespace 对象
    """
    parser = argparse.ArgumentParser(
        description="评估在线推荐 API (/ml/rec) 的推荐结果质量，与 online_imp.csv 真实标签对比"
    )
    parser.add_argument("--url", default=f"{settings.flask.url}/ml/rec", 
                        help="推荐 API 的完整 URL，默认使用配置文件中的地址")
    parser.add_argument("--k", type=int, default=50, 
                        help="评估的 Top-K 值，默认 50")
    parser.add_argument("--limit", type=int, default=100,
                        help="最大评估用户数，0 表示评估全部用户")
    parser.add_argument("--timeout", type=float, default=5.0, 
                        help="请求超时时间（秒），默认 5.0")
    return parser.parse_args()


def main() -> None:
    """
    主函数：解析参数并执行在线评估
    """
    args = parse_args()
    limit = None if args.limit == 0 else args.limit
    run_online_eval(url=args.url, k=args.k, limit=limit, timeout=args.timeout)


if __name__ == "__main__":
    main()
