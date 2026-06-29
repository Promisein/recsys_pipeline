# -*- coding: utf-8 -*-
"""
推荐系统在线服务 API 入口

该模块基于 FastAPI 构建，实现了完整的推荐系统在线推理流程：
1. 召回层：从 Redis 获取用户画像，从 Elasticsearch 召回候选物品
2. 排序层：从 Feast 获取特征，调用 Triton 进行模型推理排序
3. 响应构建：组装最终推荐结果返回给用户

主要特性：
- 支持冷启动用户处理
- 多层降级策略保证服务可用性
- 完整的请求追踪和日志记录
- JSON 结构化日志便于观测和分析
"""

import logging
import os
import sys
import time
from pathlib import Path

# 添加项目根目录到 Python 路径，便于导入共享模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 第三方依赖导入
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# 项目内部模块导入
from data_exchange_center.config import settings  # 全局配置
from online.utils.dto import RecData  # 数据传输对象
from online.utils.observability import (  # 可观测性工具
    build_request_event,
    elapsed_ms,
    fallback_rank,
    new_request_id,
    setup_json_logging,
)


# 初始化 JSON 格式日志，便于日志收集和分析
setup_json_logging()

# 路径配置
APP_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = APP_DIR.parent / "frontend"

# 创建 FastAPI 应用实例
app = FastAPI(title="Recsys Pipeline API", version="1.0.0")

# 添加 CORS 中间件，允许跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载前端静态资源（如果存在）
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

feedback_caller = None

# 全局调用器实例，采用懒加载方式初始化
redis_caller = None   # Redis 用户画像调用器
es_caller = None      # Elasticsearch 召回调用器
feast_caller = None   # Feast 特征服务调用器
triton_caller = None  # Triton 推理服务调用器


class RecRequest(BaseModel):
    """
    推荐请求数据模型
    
    Attributes:
        userid: 用户 ID，必需字段
        request_id: 请求唯一标识，可选，未提供时自动生成
    """
    userid: int
    request_id: str | None = None


class FeedbackRequest(BaseModel):
    userid: int
    itemid: int
    rating: float
    request_id: str | None = None
    ts: int | None = None


@app.get("/")
def index():
    """
    首页路由，返回前端页面
    
    Returns:
        FileResponse: 返回前端 index.html 文件
    """
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend not found")
    return FileResponse(index_path)


@app.get("/health")
def health():
    """
    健康检查接口
    
    Returns:
        dict: 服务状态信息
    """
    return {"status": "ok", "service": "recsys-fastapi"}


@app.post("/ml/rec")
def ml_rec(rec_request: RecRequest):
    """
    推荐核心接口，处理用户推荐请求
    
    完整推荐流程：
    1. 初始化调用器（懒加载）
    2. 构建请求上下文（RecData）
    3. 召回阶段：获取用户画像，召回候选物品
    4. 排序阶段：获取特征，调用模型推理排序
    5. 构建响应并返回
    
    Args:
        rec_request: 推荐请求对象，包含 userid 和可选的 request_id
    
    Returns:
        dict: 推荐结果，包含 request_id 和推荐物品列表
    
    Raises:
        HTTPException: 500 错误，包含错误详情和空物品列表
    """
    # 确保所有调用器已初始化
    ensure_callers()
    
    # 记录请求开始时间
    start = time.perf_counter()
    rec_data = None
    
    try:
        # 1. 构建推荐请求上下文
        rec_data = build_rec_data(rec_request)
        
        # 2. 召回阶段：从 Redis 获取用户画像，从 ES 召回候选物品
        recall(rec_data)
        
        # 3. 排序阶段：获取特征并调用模型推理
        rank(rec_data)
        
        # 4. 构建响应
        response = build_response(rec_data)
        
        # 记录请求成功日志
        logging.info("request_summary", extra={"event": build_request_event(rec_data, elapsed_ms(start))})
        
        return response
    
    except Exception as exc:
        # 记录异常日志
        logging.exception(f"request failed: {exc}")
        
        # 如果 rec_data 未初始化，创建最小化对象用于记录追踪信息
        if rec_data is None:
            rec_data = RecData()
            rec_data.trace.request_id = rec_request.request_id or new_request_id()
            rec_data.user_info.userid = rec_request.userid
        
        # 记录错误信息
        rec_data.trace.errors.append(f"request: {exc}")
        
        # 记录请求失败日志
        logging.info("request_summary", extra={"event": build_request_event(rec_data, elapsed_ms(start))})
        
        # 返回错误响应
        raise HTTPException(
            status_code=500,
            detail={
                "request_id": rec_data.trace.request_id,
                "item_list": [],
                "error": "internal_error",
            },
        )


@app.post("/feedback")
def feedback(feedback_request: FeedbackRequest):
    ensure_feedback_caller()
    try:
        return feedback_caller.record_feedback(
            userid=feedback_request.userid,
            itemid=feedback_request.itemid,
            rating=feedback_request.rating,
            request_id=feedback_request.request_id,
            ts=feedback_request.ts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def ensure_callers():
    """
    懒加载初始化所有调用器
    
    使用全局变量存储调用器实例，确保每个调用器只初始化一次
    延迟初始化可以加快服务启动速度，避免不必要的资源占用
    """
    global redis_caller, es_caller, feast_caller, triton_caller
    
    # 检查是否已初始化
    if redis_caller is not None:
        return
    
    # 导入调用器类（延迟导入避免循环依赖）
    from online.utils.es_caller import ESCaller
    from online.utils.feast_caller import FeastCaller
    from online.utils.redis_caller import RedisCaller
    from online.utils.triton_caller import TritonCaller
    
    # 初始化各调用器
    redis_caller = RedisCaller()    # Redis 用户画像
    es_caller = ESCaller()          # Elasticsearch 召回
    feast_caller = FeastCaller()    # Feast 特征服务
    triton_caller = TritonCaller()  # Triton 推理服务


def ensure_feedback_caller():
    global feedback_caller
    if feedback_caller is not None:
        return

    from online.utils.feedback_caller import FeedbackCaller

    feedback_caller = FeedbackCaller()


def build_rec_data(rec_request: RecRequest) -> RecData:
    """
    构建推荐请求上下文数据
    
    Args:
        rec_request: 原始请求对象
    
    Returns:
        RecData: 推荐上下文数据对象
    """
    rec_data = RecData()
    # 设置请求 ID，优先使用传入的，否则自动生成
    rec_data.trace.request_id = rec_request.request_id or new_request_id()
    # 设置用户 ID
    rec_data.user_info.userid = rec_request.userid
    return rec_data


def recall(rec_data: RecData) -> None:
    """
    召回阶段：获取用户画像并召回候选物品
    
    流程：
    1. RedisCaller: 从 Redis 获取用户画像（term、vector、filter）
    2. ESCaller: 基于用户画像从 Elasticsearch 召回候选物品
    
    Args:
        rec_data: 推荐上下文数据对象（输入输出参数）
    """
    # 从 Redis 获取用户画像特征
    redis_caller.call(rec_data)
    # 从 Elasticsearch 召回候选物品
    es_caller.call(rec_data)


def rank(rec_data: RecData) -> None:
    """
    排序阶段：获取特征并调用模型推理排序
    
    流程：
    1. FeastCaller: 获取用户特征（允许失败，有降级策略）
    2. TritonCaller: 调用模型推理，对召回物品排序
    3. 降级处理：如果特征获取失败，使用召回分数作为排序依据
    
    Args:
        rec_data: 推荐上下文数据对象（输入输出参数）
    """
    # 获取用户特征（可选，失败时降级）
    try:
        feast_caller.call(rec_data)
    except Exception as exc:
        # 记录降级类型，用于后续降级排序
        rec_data.trace.fallback_type = rec_data.trace.fallback_type or "feast_error_recall_score"
        logging.exception(f"feast user {rec_data.user_info.userid} failed: {exc}")
    
    # 调用 Triton 进行模型推理排序
    triton_caller.call(rec_data)
    
    # 如果有降级标记且存在未计算分数的物品，执行降级排序
    if rec_data.trace.fallback_type and not all(item.score is not None for item in rec_data.item_list):
        fallback_rank(rec_data, rec_data.trace.fallback_type)


def build_response(rec_data: RecData) -> dict:
    """
    构建推荐响应
    
    将内部 RecData 结构转换为对外 API 响应格式
    
    Args:
        rec_data: 推荐上下文数据对象
    
    Returns:
        dict: 标准化的推荐响应
    """
    res = {"request_id": rec_data.trace.request_id, "item_list": []}
    
    # 如果有降级类型，添加到响应中
    if rec_data.trace.fallback_type:
        res["fallback_type"] = rec_data.trace.fallback_type
    
    # 截取前 N 个物品作为最终推荐结果
    for item in rec_data.item_list[: rec_data.config.response_size]:
        res["item_list"].append(
            {
                "itemid": int(item.itemid),
                "score": float(item.score) if item.score is not None else 0.0,
                "source": item.recall_source,  # 召回来源（hybrid/hot/local_hot）
            }
        )
    
    return res


if __name__ == "__main__":
    """
    服务启动入口
    
    使用 uvicorn 运行 FastAPI 应用
    配置从全局 settings 读取
    """
    uvicorn.run(app, host=settings.flask.host, port=settings.flask.port)
