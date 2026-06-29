# 第 8 章：Flask 在线推荐服务复现

## 本章目标

跑通一次完整在线推荐请求。

一个请求进来后，服务需要完成：

1. 解析用户请求。
2. 从 Redis 获取用户召回画像。
3. 从 ES 召回候选 item。
4. 从 Feast 获取用户和 item 排序特征。
5. 调用 Triton 给候选 item 打分。
6. 排序后返回 topN 推荐结果。

## 你要做什么

1. 阅读 `online/main/s1_server.py`。
2. 阅读 `online/utils/redis_caller.py`。
3. 阅读 `online/utils/es_caller.py`。
4. 阅读 `online/utils/feast_caller.py`。
5. 阅读 `online/utils/triton_caller.py`。
6. 启动 Flask 服务并使用 client 调用。

## 详细步骤

1. 确保 Redis、ES、Feast、Triton 都已经启动。

2. 启动 Flask：

```bash
cd online/main
flask --app s1_server.py run --host=0.0.0.0
```

3. 客户端调用：

```bash
cd online/main
python s2_client.py
```

4. 梳理代码调用链：

```text
/ml/rec
  -> build_rec_data
  -> recall
     -> RedisCaller
     -> ESCaller
  -> rank
     -> FeastCaller
     -> TritonCaller
  -> response
```

5. 记录一次完整请求的日志。

## 本章产出物

- 一次完整在线推荐 JSON 返回结果。
- 在线请求链路图。
- 每个 caller 的输入输出说明。
- 服务启动和调用截图。

## 验收标准

你需要能回答：

1. 推荐 API 的输入是什么？输出是什么？
2. Redis、ES、Feast、Triton 的调用顺序是什么？
3. 如果某个服务挂了，当前代码会怎么样？
4. 为什么 item 特征在 `TritonCaller` 初始化时预取？
5. 在线链路中最可能耗时的环节在哪里？

## 二次改造建议

建议你加入：

- 请求耗时日志。
- 每阶段耗时统计。
- 异常捕获和降级策略。
- 配置文件管理服务地址和端口。

例如每次请求输出：

```text
redis_ms=3, es_ms=42, feast_ms=15, triton_ms=20, total_ms=90
```

这会让你的项目更像工程落地项目。

## 简历表达

> 基于 Flask 实现在线推荐 API，串联 Redis 用户画像、Elasticsearch 候选召回、Feast 在线特征查询和 Triton 排序模型推理，完成端到端推荐请求链路。

