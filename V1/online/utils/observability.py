# -*- coding: utf-8 -*-
"""
推荐系统可观测性工具模块

该模块提供以下功能：
1. JSON 结构化日志格式化 - 便于日志收集和分析
2. 请求追踪 - 生成唯一请求 ID
3. 阶段计时 - 记录各处理阶段耗时
4. 降级排序 - 当模型推理失败时的兜底排序策略
5. 请求事件构建 - 构建结构化的请求摘要日志

这些工具确保推荐系统的可观测性，便于问题排查和性能监控。
"""

import json
import logging
import time
import uuid
from contextlib import contextmanager


class JsonFormatter(logging.Formatter):
    """
    JSON 日志格式化器
    
    将 Python logging 记录转换为 JSON 格式，便于日志收集系统（如 ELK、Loki）解析和查询。
    
    输出格式：
    {
        "level": "INFO",
        "message": "request_summary",
        "logger": "root",
        "ts": "2024-01-01T12:00:00",
        "event": {...},  # 可选的事件数据
        "exception": "..."  # 可选的异常信息
    }
    """
    
    def format(self, record):
        """
        格式化日志记录为 JSON 字符串
        
        Args:
            record: logging.LogRecord 对象
        
        Returns:
            str: JSON 格式化的日志字符串
        """
        # 基础日志字段
        payload = {
            "level": record.levelname,           # 日志级别 (DEBUG/INFO/WARNING/ERROR)
            "message": record.getMessage(),      # 日志消息
            "logger": record.name,               # 日志器名称
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),  # 时间戳
        }
        
        # 如果有额外的 event 字段，合并到 payload 中
        event = getattr(record, "event", None)
        if isinstance(event, dict):
            payload.update(event)
        
        # 如果有异常信息，添加到 payload
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        
        # 返回 JSON 字符串，确保中文字符正确处理
        return json.dumps(payload, ensure_ascii=False)


def setup_json_logging(level=logging.INFO):
    """
    配置全局日志为 JSON 格式
    
    替换默认的日志处理器，使用 JsonFormatter 输出结构化日志。
    
    Args:
        level: 日志级别，默认 logging.INFO
    """
    # 创建 StreamHandler，输出到控制台
    handler = logging.StreamHandler()
    # 设置 JSON 格式化器
    handler.setFormatter(JsonFormatter())
    
    # 获取根日志器
    root = logging.getLogger()
    # 清除原有处理器，避免重复输出
    root.handlers = [handler]
    # 设置日志级别
    root.setLevel(level)


def new_request_id():
    """
    生成唯一请求 ID
    
    使用 UUID4 生成随机 ID，截取前 16 位作为请求标识。
    
    Returns:
        str: 16 位十六进制字符串
    """
    return uuid.uuid4().hex[:16]


def elapsed_ms(start):
    """
    计算从 start 到当前的耗时（毫秒）
    
    Args:
        start: 开始时间戳（由 time.perf_counter() 返回）
    
    Returns:
        float: 耗时（毫秒），保留两位小数
    """
    return round((time.perf_counter() - start) * 1000, 2)


def record_stage(rec_data, stage, ms, error=None):
    """
    记录单个处理阶段的耗时和错误信息
    
    Args:
        rec_data: RecData 对象，包含追踪信息
        stage: 阶段名称（如 "redis", "es", "feast", "triton"）
        ms: 耗时（毫秒）
        error: 可选的错误信息
    """
    # 记录阶段耗时
    rec_data.trace.stage_ms[f"{stage}_ms"] = round(float(ms), 2)
    # 如果有错误，记录错误信息
    if error is not None:
        rec_data.trace.errors.append(f"{stage}: {error}")


@contextmanager
def stage_timer(rec_data, stage):
    """
    阶段计时器上下文管理器
    
    自动记录某个处理阶段的耗时，无论成功还是失败。
    
    使用示例：
        with stage_timer(rec_data, "redis"):
            redis_caller.call(rec_data)
    
    Args:
        rec_data: RecData 对象，用于存储追踪信息
        stage: 阶段名称
    
    Yields:
        None
    """
    # 记录开始时间
    start = time.perf_counter()
    try:
        # 执行被装饰的代码块
        yield
        # 成功时记录耗时
        record_stage(rec_data, stage, elapsed_ms(start))
    except Exception as exc:
        # 失败时记录耗时和错误信息
        record_stage(rec_data, stage, elapsed_ms(start), error=exc)
        # 重新抛出异常，不影响上层处理
        raise


def fallback_rank(rec_data, fallback_type):
    """
    降级排序策略
    
    当 Triton 推理服务失败或特征缺失时，使用该函数进行兜底排序。
    将召回阶段的分数作为排序依据，确保服务可用性。
    
    排序规则：
    - 对于已有 score 的 item，保持原分数
    - 对于 score 为 None 的 item，赋予一个微小的负数（基于索引）
    - 最终按 score 降序排列
    
    Args:
        rec_data: RecData 对象，包含 item_list
        fallback_type: 降级类型标识（用于日志记录）
    """
    # 设置降级类型标记
    rec_data.trace.fallback_type = fallback_type
    
    # 为未计算分数的 item 分配兜底分数
    for idx, item in enumerate(rec_data.item_list):
        if item.score is None:
            # 分配一个微小的负数，索引越大分数越小
            # 这样可以保持召回顺序的稳定性
            item.score = 0.0 - idx * 1e-9
    
    # 按分数降序排序
    rec_data.item_list = sorted(rec_data.item_list, key=lambda item: item.score, reverse=True)


def build_request_event(rec_data, total_ms):
    """
    构建请求摘要事件
    
    将请求的关键信息整合为结构化字典，用于日志记录和监控。
    
    Args:
        rec_data: RecData 对象，包含完整的请求上下文
        total_ms: 请求总耗时（毫秒）
    
    Returns:
        dict: 请求摘要事件
    """
    event = {
        "request_id": rec_data.trace.request_id,       # 请求唯一标识
        "userid": rec_data.user_info.userid,           # 用户 ID
        "recall_count": len(rec_data.item_list),       # 召回物品数量
        "rank_count": len([item for item in rec_data.item_list if item.score is not None]),  # 成功排序数量
        "total_ms": round(float(total_ms), 2),         # 总耗时
        "fallback_type": rec_data.trace.fallback_type, # 降级类型（如果有）
        "errors": rec_data.trace.errors,               # 错误列表
    }
    
    # 合并各阶段耗时信息
    event.update(rec_data.trace.stage_ms)
    
    return event