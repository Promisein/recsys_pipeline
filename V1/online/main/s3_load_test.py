# -*- coding: utf-8 -*-
"""
推荐系统 API 负载测试工具

该脚本用于对推荐系统在线服务进行简单的压力测试，主要功能：
1. 模拟多个串行请求调用推荐 API（注：这是简单测试，非并发）
2. 记录每个请求的响应时间
3. 计算并输出性能指标（平均延迟、P50/P95延迟、最大延迟等）

测试原理：
---------
1. 单线程串行发送 N 个请求到推荐 API
2. 每个请求记录开始时间，收到响应后计算耗时
3. 统计所有请求的延迟数据
4. 输出关键性能指标

性能指标说明：
- requests: 总请求数
- ok: 成功响应数（HTTP 200）
- errors: 失败请求数（超时、异常、非200响应）
- avg_ms: 平均延迟（所有请求的平均耗时）
- p50_ms: P50延迟（中位数，50%请求在此时间内完成）
- p95_ms: P95延迟（95%请求在此时间内完成，衡量长尾延迟）
- max_ms: 最大延迟（最慢请求的耗时）

使用示例：
    # 默认测试：对用户1发送100次请求
    python s3_load_test.py
    
    # 指定用户和请求数
    python s3_load_test.py --userid 5 --n 1000
    
    # 指定自定义 URL
    python s3_load_test.py --url http://localhost:5000/ml/rec --n 500
"""

import argparse
import json
import os
import statistics
import sys
import time

import requests
from tqdm import tqdm  # 进度条库

# 添加项目根目录到 Python 路径，便于导入共享模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_exchange_center.config import settings  # 全局配置


def percentile(values, p):
    """
    计算指定百分位数
    
    Args:
        values: 数值列表
        p: 百分位（0.0-1.0，如 0.95 表示 P95）
    
    Returns:
        float: 对应百分位的数值
    """
    if not values:
        return 0.0
    # 排序后取对应位置的值
    ordered = sorted(values)
    idx = min(int(len(ordered) * p), len(ordered) - 1)
    return ordered[idx]


def main():
    """
    主函数：执行负载测试
    
    步骤：
    1. 解析命令行参数
    2. 循环发送请求并记录延迟（带进度条）
    3. 计算并输出性能指标
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Simple recommendation API load test.")
    parser.add_argument(
        "--url", 
        default=f"{settings.flask.url}/ml/rec",
        help="推荐 API 的完整 URL，默认从配置文件读取"
    )
    parser.add_argument(
        "--userid", 
        type=int, 
        default=1,
        help="测试使用的用户 ID，默认值为 1"
    )
    parser.add_argument(
        "--n", 
        type=int, 
        default=100,
        help="请求总数，默认 100 次"
    )
    parser.add_argument(
        "--timeout", 
        type=float, 
        default=30.0,
        help="单个请求超时时间（秒），默认 30 秒"
    )
    args = parser.parse_args()

    # 打印测试配置信息
    print(f"===== 负载测试配置 =====")
    print(f"API URL: {args.url}")
    print(f"测试用户: userid={args.userid}")
    print(f"请求次数: {args.n}")
    print(f"超时时间: {args.timeout}s")
    print(f"========================\n")

    # 初始化统计变量
    latencies = []  # 存储每个请求的延迟（毫秒）
    ok = 0          # 成功请求数
    errors = 0      # 失败请求数

    # 循环发送请求（使用 tqdm 显示进度条）
    for idx in tqdm(range(args.n), desc="测试进度", unit="请求"):
        # 记录请求开始时间
        start = time.perf_counter()
        
        try:
            # 发送 POST 请求到推荐 API
            response = requests.post(
                args.url,
                json={"userid": args.userid, "request_id": f"load-{idx}"},
                timeout=args.timeout,
            )
            
            # 检查响应状态码
            if response.status_code == 200:
                ok += 1
            else:
                errors += 1
        
        except Exception:
            # 捕获所有异常（连接超时、网络错误等）
            errors += 1
        
        # 计算并记录延迟（毫秒）
        latencies.append((time.perf_counter() - start) * 1000)

    # 输出测试结果
    print(f"\n===== 测试结果 =====")
    print(f"requests={args.n} ok={ok} errors={errors}")
    print(f"成功率: {ok / args.n * 100:.2f}%")
    print(f"avg_ms={statistics.mean(latencies):.2f}")        # 平均延迟
    print(f"p50_ms={statistics.median(latencies):.2f}")     # P50 延迟（中位数）
    print(f"p95_ms={percentile(latencies, 0.95):.2f}")      # P95 延迟（95%请求在此时间内完成）
    print(f"max_ms={max(latencies):.2f}")                    # 最大延迟
    print(f"======================")


if __name__ == "__main__":
    main()