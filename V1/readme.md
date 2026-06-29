# 推荐系统离线到在线 Pipeline 复现与二次改造 README

本项目使用 MovieLens-1M 数据集复现一个完整推荐系统链路：离线数据处理、标签召回、向量召回、排序模型训练、离线产物同步到在线服务、FastAPI 推荐 API 实时召回与排序，并提供一个可视化前端页面。

第 9 章二次改造已完成：项目新增统一配置模块、`.env.example`、Docker Compose 依赖启动方式，并将 Redis、Elasticsearch、Feast、Triton、FastAPI 的地址、端口和密码从业务代码中收敛到环境变量配置。

第 10 章二次改造已完成：项目新增召回评估、热门召回 baseline、标签/向量/热门混合召回，以及在线冷启动热门兜底逻辑。

第 11 章二次改造已完成：项目新增请求级结构化日志、阶段耗时统计、异常降级、压测脚本和项目包装说明；在线服务已由 Flask 替换为 FastAPI，并新增浏览器前端。

第 12 章最终验收材料已整理：README 内补充最终验收清单、项目架构图、简历描述和面试回答，方便复现、展示和答辩。

## 1. 项目架构

```text
recsys_pipeline/
├── data_exchange_center/          # 数据交换中心：原始数据、中间产物、模型、统一配置
│   ├── config.py                  # 第 9 章新增：运行时配置治理
│   ├── constants.py               # 字段名、特征映射、模型参数等常量
│   ├── paths.py                   # 数据/模型产物路径
│   ├── offline/                   # 离线阶段产物
│   ├── offline_to_online/         # 待同步到在线侧的召回/排序产物
│   └── online/                    # Feast/Triton 在线服务所需文件
├── offline/
│   ├── preprocess/                # 数据切分、标签构造、用户/物品标签特征
│   ├── recall/                    # 标签召回、FM 向量召回训练
│   ├── rank/                      # 排序特征工程、类 DeepFM 排序模型训练
│   └── torchfm/                   # 改造后的 FM/DeepFM 模型代码
├── offline_to_online/
│   ├── recall/                    # 用户召回数据写入 Redis，物品召回数据写入 ES
│   └── rank/                      # 特征写入 Feast，模型导出 ONNX/Triton
├── online/
│   ├── main/                      # FastAPI 推荐服务、测试 client、压测脚本
│   └── frontend/                  # 浏览器前端页面
│   └── utils/                     # Redis/ES/Feast/Triton 调用封装
├── docker-compose.yml             # 第 9 章改造：统一启动在线依赖
├── .env.example                   # 第 9 章改造：配置模板
└── tests/                         # 回归测试
```

在线架构：

```text
Client
  -> FastAPI /ml/rec
  -> Redis 读取用户标签、用户向量、已交互过滤列表
  -> Elasticsearch 做标签召回 + 向量召回融合
  -> Feast 拉取用户特征与物品特征
  -> Triton 调用排序模型打分
  -> FastAPI 返回 TopN item_list
```

## 2. 数据流

1. 原始数据来自 `data_exchange_center/offline/ml-1m/`：
   `users.dat`、`movies.dat`、`ratings.dat`。
2. `offline/preprocess/s1_data_split.py` 读取评分行为，构造隐式反馈标签：
   评分大于 3 记为正样本，评分小于等于 3 记为负样本。
3. 每个用户按时间排序，最后 10 条行为划为在线模拟集，其余行为按 80%/20% 划分离线训练集和测试集。
4. `offline/preprocess/s2_term_trans.py` 构造用户兴趣标签、物品标签、用户已交互过滤列表，并生成排序训练所需的 point-in-time 特征。
5. `offline/recall/s1_term_recall.py` 评估标签召回。
6. `offline/recall/s2_vector_recall.py` 训练 FM 召回模型，导出用户向量和物品向量。
7. `offline/recall/s3_hybrid_recall_eval.py` 对比 hot、term、vector、hybrid 多路召回效果。
7. `offline/rank/s1_feature_engi.py` 构造排序特征，生成 `train_data.csv`、`test_data.csv` 和 `feat_meta.pkl`。
8. `offline/rank/s2_model_train.py` 训练排序模型，产出 `deepfm.pt`。
9. `offline_to_online/recall/` 将召回产物同步到 Redis 和 Elasticsearch。
10. `offline_to_online/rank/` 将排序特征同步到 Feast，将 PyTorch 模型导出为 ONNX 并放入 Triton model repository。
11. `online/main/s1_server.py` 提供在线推荐接口。

## 3. 数据处理过程

预处理阶段：

- `ratings.dat` 被转换为隐式反馈样本，核心字段包括 `userid`、`itemid`、`rating`、`ts`、`label`、`istest`。
- `istest=0` 表示离线训练集，`istest=1` 表示离线测试集，`istest=2` 表示在线模拟集。
- 用户历史特征采用 point-in-time join，训练样本只能使用行为发生时刻之前的历史，避免特征穿越。

召回阶段：

- 标签召回使用用户最近兴趣类型匹配物品类型。
- 向量召回使用 FM 学习 `userid` 和 `itemid` embedding。
- 用户侧产物写入 Redis：用户兴趣标签、用户向量、已交互过滤列表。
- 物品侧产物写入 Elasticsearch：物品类型标签、物品向量索引。

排序阶段：

- 排序特征包含用户 ID、物品 ID、性别、年龄、职业、电影类型、用户历史行为统计等稀疏/稠密特征。
- 模型是项目内改造后的类 DeepFM：稀疏 FM + 稠密 MLP，并支持 ID 特征和 side-info 特征使用不同 embedding 维度。
- 训练完成后，PyTorch 模型导出为 ONNX，Triton 用于在线推理。

在线服务阶段：

- FastAPI 接收 `userid`。
- Redis 读取用户召回画像。
- ES 用标签检索和 KNN 向量检索生成候选集。
- Feast 返回用户/物品排序特征。
- Triton 批量打分并排序。
- FastAPI 返回推荐结果，浏览器前端可在 `/` 查看。

## 4. 环境准备

建议使用 Python 3.11。PyTorch 建议按本机 CUDA 版本单独安装；如果只用 CPU，可安装 CPU 版本 PyTorch。

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

准备配置文件：

```bash
copy .env.example .env
```

Windows PowerShell 如需修改配置：

```powershell
notepad .env
```

默认配置适合本机复现：

```text
REDIS_HOST=localhost
REDIS_PORT=6379
ES_SCHEME=http
ES_HOST=localhost
ES_PORT=9200
ES_USER=elastic
ES_PASSWORD=changeme
ES_VERIFY_CERTS=false
FEAST_URL=http://localhost:6566/get-online-features
TRITON_GRPC_URL=localhost:8001
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
```

说明：旧代码中的 `ES_KEY` 仍兼容，但新配置统一使用 `ES_PASSWORD`。

## 5. 复现流程

### 5.1 离线预处理

```bash
cd offline/preprocess
python s1_data_split.py
python s2_term_trans.py
```

主要产物：

- `data_exchange_center/offline/common/offline_imp.csv`
- `data_exchange_center/offline/common/online_imp.csv`
- `data_exchange_center/offline/common/imp_term.pkl`
- `data_exchange_center/offline/common/user_filter_term.pkl`
- `data_exchange_center/offline_to_online/recall/user_term.pkl`
- `data_exchange_center/offline_to_online/recall/item_term.pkl`

### 5.2 召回复现

```bash
cd offline/recall
python s1_term_recall.py
python s2_vector_recall.py
python s3_hybrid_recall_eval.py
```

主要产物：

- `data_exchange_center/offline/recall/fm.pt`
- `data_exchange_center/offline_to_online/recall/user_vector.pkl`
- `data_exchange_center/offline_to_online/recall/item_vector.pkl`
- `data_exchange_center/offline_to_online/recall/hot_item.csv`
- `offline/recall/outputs/hybrid_recall_eval.csv`

### 5.3 排序复现

```bash
cd offline/rank
python s1_feature_engi.py
python s2_model_train.py
```

主要产物：

- `data_exchange_center/offline/rank/train_data.csv`
- `data_exchange_center/offline/rank/test_data.csv`
- `data_exchange_center/offline/rank/deepfm.pt`
- `data_exchange_center/offline_to_online/rank/feat_meta.pkl`

### 5.4 启动在线依赖

第 9 章改造后，在线依赖可以用 Docker Compose 统一启动：

```bash
docker compose up -d redis elasticsearch
```

如果后续排序特征和模型产物已经准备好，可以启动全部依赖：

```bash
docker compose up -d
```

查看服务状态：

```bash
docker compose ps
```

### 5.5 同步召回产物到 Redis 和 Elasticsearch

```bash
cd offline_to_online/recall
python s1_user_to_redis.py
python s2_item_to_es.py
```

这一步会：

- 将用户标签、用户向量、过滤列表写入 Redis。
- 在 Elasticsearch 中创建 `item_index`，写入物品标签和物品向量。

### 5.6 同步排序产物到 Feast 和 Triton

```bash
cd offline_to_online/rank
python s1_feature_to_feast.py
python s2_model_to_triton.py
```

然后确保 Feast 和 Triton 已启动：

```bash
docker compose up -d feast triton
```

校验离线 PyTorch 分数和在线 Triton 分数：

```bash
cd offline_to_online/rank
python s3_check_offline_and_online.py
```

### 5.7 启动 FastAPI 推荐 API 和前端

```bash
python online/main/s1_server.py
```

启动后访问前端：

```text
http://localhost:5000/
```

API 健康检查：

```text
http://localhost:5000/health
```

另开终端调用测试 client：

```bash
python online/main/s2_client.py
```

也可以直接请求：

```bash
curl -X POST http://localhost:5000/ml/rec -H "Content-Type: application/json" -d "{\"userid\":1}"
```

## 6. 第 9 章二次改造内容

本次改造目标是“工程化启动与配置治理”，已经完成以下内容：

- 新增 `.env.example`，集中声明 Redis、ES、Feast、Triton、FastAPI 配置。
- 新增 `data_exchange_center/config.py`，统一读取 `.env` 和环境变量。
- 保留 `ES_KEY` 兼容，但推荐使用 `ES_PASSWORD`。
- 改造 `data_exchange_center/paths.py`，路径基于项目根目录生成，不再依赖脚本执行目录。
- 改造在线调用方：
  - `online/utils/redis_caller.py`
  - `online/utils/es_caller.py`
  - `online/utils/feast_caller.py`
  - `online/utils/triton_caller.py`
- 改造离线到在线同步脚本：
  - `offline_to_online/recall/s1_user_to_redis.py`
  - `offline_to_online/recall/s2_item_to_es.py`
  - `offline_to_online/rank/s3_check_offline_and_online.py`
- 改造 FastAPI 启动方式，`online/main/s1_server.py` 可直接按配置启动。
- 改造 client，`online/main/s2_client.py` 使用配置中的 API 地址。
- 更新 `docker-compose.yml`，通过 `docker compose up -d` 统一启动在线依赖。
- 新增 `tests/test_runtime_config.py`，覆盖默认配置、环境变量覆盖、`ES_KEY` 兼容行为。

## 7. 第 10 章二次改造内容

本次改造目标是“召回评估、混合召回和冷启动”，已经完成以下内容：

- 新增 `offline/recall/recall_strategies.py`，沉淀可复用召回策略：
  - 热门召回 `build_hot_items` / `hot_recall_for_user`
  - 标签召回 `term_recall_for_user`
  - 向量召回 `vector_recall_for_user`
  - 混合召回 `hybrid_merge`
  - 评估指标 `HitRate@K`、`Recall@K`、`NDCG@K`
- 新增 `offline/recall/s3_hybrid_recall_eval.py`，输出 hot、term、vector、hybrid 的离线对比表。
- 新增 `data_exchange_center/offline_to_online/recall/hot_item.csv`，作为热门召回 baseline 和冷启动兜底数据。
- 改造 `offline_to_online/recall/s2_item_to_es.py`，写入 ES 时附加 `hot_score` 字段。
- 改造 `online/utils/es_caller.py`，当用户画像为空、Redis 未命中或混合召回为空时，自动按 `hot_score` 进行热门兜底。
- 改造 `online/utils/dto.py` 和 `online/utils/redis_caller.py`，标记冷启动用户。
- 新增 `tests/test_recall_strategies.py`，覆盖热门排序、分数归一化、混合去重排序、NDCG 和多方法评估。

第 10 章离线评估命令：

```bash
cd offline/recall
python s3_hybrid_recall_eval.py
```

输出示例格式：

```text
 method  HitRate@50  Recall@50  NDCG@50
    hot      ...        ...       ...
   term      ...        ...       ...
 vector      ...        ...       ...
 hybrid     ...        ...       ...
```

第 10 章上线同步要求：

```bash
cd offline_to_online/recall
python s2_item_to_es.py
```

这一步会重新创建/更新 ES 中的 `hot_score` 字段。冷启动用户调用在线接口时，如果 Redis 中没有用户标签或用户向量，服务会直接走热门召回，再进入 Feast + Triton 排序。

## 8. 第 11 章二次改造内容

本次改造目标是“日志、压测、降级和项目包装”，已经完成以下内容：

- 新增 `online/utils/observability.py`：
  - JSON 结构化日志 `JsonFormatter`
  - 请求 ID `request_id`
  - 阶段耗时打点 `stage_timer`
  - 请求摘要 `build_request_event`
  - 降级排序 `fallback_rank`
- 改造 `online/main/s1_server.py`：
  - 用 FastAPI 替换 Flask，保留兼容的 `/ml/rec` 接口
  - 新增 `/health`
  - 新增 `/` 前端页面入口
  - 每次 `/ml/rec` 请求生成 `request_id`
  - 记录 `total_ms`
  - 输出 `request_summary` JSON 日志
  - 捕获请求级异常，返回可诊断错误响应
- 改造在线调用链：
  - `RedisCaller` 记录 `redis_ms`，Redis 异常时标记冷启动并走热门召回
  - `ESCaller` 记录 `es_ms`，ES 异常时读取本地 `hot_item.csv` 兜底
  - `FeastCaller` 记录 `feast_ms`
  - `TritonCaller` 记录 `triton_ms`，Triton 或特征不可用时按召回分/热门分排序
- 新增 `online/main/s3_load_test.py`，用于简单压测并输出 `avg/p50/p95/max` 延迟。
- 新增 `online/frontend/index.html`，提供用户 ID 输入、推荐结果表格、请求 ID、fallback 和前端感知延迟展示。
- 新增 `tests/test_serving_fallbacks.py`，覆盖 trace 字段、降级排序和 JSON 日志格式。

请求日志字段：

```text
request_id
userid
recall_count
rank_count
redis_ms
es_ms
feast_ms
triton_ms
total_ms
fallback_type
errors
```

降级策略：

| 故障点 | 降级方式 |
|---|---|
| Redis 失败 | 标记冷启动，转热门召回 |
| 用户画像为空 | 热门召回 |
| ES 失败 | 使用本地 `hot_item.csv` 热门召回 |
| ES 召回为空 | 热门召回 |
| Feast 失败 | 跳过精排特征，进入排序降级 |
| Triton 失败 | 按召回分或热门分排序 |

压测命令：

```bash
cd online/main
python s3_load_test.py --n 100 --userid 1
```

输出格式：

```text
requests=100 ok=100 errors=0
avg_ms=...
p50_ms=...
p95_ms=...
max_ms=...
```

简历表达：

> 为在线推荐服务增加请求级结构化日志、Redis/ES/Feast/Triton 分阶段耗时统计、异常降级和压测脚本；当 Redis、ES、Feast 或 Triton 异常时，服务可退化到热门召回或召回分排序，提升推荐服务的可观测性、稳定性和工程完整度。

## 9. 验证命令

配置治理测试：

```bash
python -m pytest tests/test_runtime_config.py
python -m pytest tests/test_recall_strategies.py
python -m pytest tests/test_serving_fallbacks.py
```

基础语法编译检查：

```bash
python -m compileall data_exchange_center online offline_to_online
```

如果 Redis、Elasticsearch、Feast、Triton 都已启动，并且离线产物已同步，可以用下面命令做端到端验证：

```bash
python online/main/s1_server.py
python online/main/s2_client.py
```

## 10. 第 12 章最终验收与简历材料

本章不再新增实验报告，目标是把项目最终展示材料集中放到 README 中，方便直接用于项目验收、简历撰写和面试复盘。

### 10.1 最终项目 README 验收清单

项目最终能力可以按下面清单验收：

| 模块 | 验收内容 | 对应文件或命令 |
|---|---|---|
| 环境配置 | `.env` 统一管理 Redis、ES、Feast、Triton、FastAPI 配置 | `.env.example`、`data_exchange_center/config.py` |
| 依赖启动 | Docker Compose 一键启动在线依赖 | `docker compose up -d` |
| 离线预处理 | 构造隐式反馈、训练/测试/在线模拟集、用户画像和物品画像 | `offline/preprocess/` |
| 召回评估 | 支持 hot、term、vector、hybrid 多路召回评估 | `offline/recall/s3_hybrid_recall_eval.py` |
| 混合召回 | 线上 ES 融合标签召回、向量召回和热门兜底 | `online/utils/es_caller.py` |
| 冷启动 | Redis 无用户画像或 ES 召回为空时自动走热门召回 | `data_exchange_center/offline_to_online/recall/hot_item.csv` |
| 排序模型 | DeepFM 类模型训练并导出到 Triton | `offline/rank/`、`offline_to_online/rank/` |
| 在线服务 | FastAPI 提供 `/ml/rec`、`/health` 和前端页面 | `online/main/s1_server.py` |
| 前端展示 | 浏览器输入用户 ID，展示推荐列表、请求 ID、fallback 和延迟 | `online/frontend/index.html` |
| 线上结果评估 | 调用真实 `/ml/rec`，用 `online_imp.csv` 未来正反馈评估最终 TopN | `online/main/s4_online_result_eval.py` |
| 可观测性 | JSON 请求日志和 Redis/ES/Feast/Triton 阶段耗时 | `online/utils/observability.py` |
| 降级能力 | Redis、ES、Feast、Triton 异常时尽量返回可用推荐 | `online/utils/*_caller.py` |
| 压测能力 | 输出请求成功数、平均延迟、P50、P95、最大延迟 | `online/main/s3_load_test.py` |
| 回归测试 | 覆盖配置、召回策略、服务降级、FastAPI 入口等 | `python -m pytest tests` |

最终启动顺序：

```powershell
cd C:\Users\Jianing\Desktop\recsys_pipeline
conda activate rsppl
docker compose up -d
python online/main/s1_server.py
```

浏览器访问：

```text
http://localhost:5000/
```

接口文档：

```text
http://localhost:5000/docs
```

### 10.2 项目架构图

整体架构：

```mermaid
flowchart LR
    A["MovieLens-1M 原始数据"] --> B["离线预处理<br/>切分样本、构造标签、用户画像、物品画像"]
    B --> C["召回层<br/>标签召回、FM 向量召回、热门召回、混合评估"]
    B --> D["排序层<br/>特征工程、DeepFM 类模型训练"]
    C --> E["召回产物同步<br/>Redis 用户画像/向量/过滤列表<br/>ES 物品标签/向量/hot_score"]
    D --> F["排序产物同步<br/>Feast 在线特征<br/>Triton ONNX 模型"]
    E --> G["FastAPI 在线推荐服务"]
    F --> G
    G --> H["浏览器前端<br/>用户 ID 输入、推荐列表、延迟、fallback"]
    G --> I["JSON 日志与压测<br/>request_id、阶段耗时、降级原因"]
```

在线请求链路：

```mermaid
sequenceDiagram
    participant UI as 前端页面
    participant API as FastAPI /ml/rec
    participant Redis as Redis
    participant ES as Elasticsearch
    participant Feast as Feast
    participant Triton as Triton

    UI->>API: 提交 userid
    API->>Redis: 读取用户标签、用户向量、已交互过滤列表
    alt Redis 命中
        API->>ES: 标签召回 + 向量召回 + 热门分融合
    else Redis 缺失或异常
        API->>ES: 热门召回兜底
    end
    API->>Feast: 拉取用户和物品排序特征
    API->>Triton: DeepFM 类模型批量打分
    alt Triton 正常
        Triton-->>API: 返回精排分数
    else Triton 或特征异常
        API->>API: 按召回分或热门分降级排序
    end
    API-->>UI: 返回 item_list、request_id、fallback 信息
```

### 10.3 简历描述

简历项目名称：

```text
推荐系统离线到在线 Pipeline 复现与工程化改造
```

简历描述版本一，适合放在项目经历中：

```text
基于 MovieLens-1M 复现推荐系统离线到在线全链路，完成数据预处理、标签召回、FM 向量召回、DeepFM 类排序模型训练、Redis/Elasticsearch/Feast/Triton 在线产物同步，并使用 FastAPI 提供实时推荐接口和浏览器前端展示。二次改造中完成统一配置治理、Docker Compose 依赖启动、混合召回评估、冷启动热门兜底、请求级 JSON 日志、阶段耗时统计、异常降级和压测脚本，提升项目可复现性、可观测性和工程完整度。
```

简历描述版本二，适合更强调工程能力：

```text
负责将离线推荐实验改造为可运行的在线推荐服务：通过 Redis 存储用户画像和过滤列表，Elasticsearch 承载标签/向量/热门混合召回，Feast 提供在线特征，Triton 部署 ONNX 排序模型，FastAPI 编排召回、特征和排序链路。新增 request_id、Redis/ES/Feast/Triton 分阶段耗时、fallback 降级策略和压测脚本，使服务在依赖异常时可退化到热门召回或召回分排序，保证接口尽量返回可用推荐结果。
```

可量化亮点：

- 复现完整推荐链路：离线样本构造、召回、排序、在线同步、实时服务。
- 实现多路召回评估：`hot`、`term`、`vector`、`hybrid`，支持 HitRate、Recall、NDCG 指标。
- 完成在线混合召回：标签召回、向量召回、热门分融合，并支持冷启动兜底。
- 完成工程化治理：统一配置、Docker Compose、FastAPI、前端展示、日志、压测和降级。
- 编写回归测试覆盖核心逻辑，降低后续改造引入回归问题的风险。

### 10.4 面试回答

**问题 1：这个项目整体做了什么？**

这个项目复现了一个推荐系统从离线到在线的完整链路。离线侧先用 MovieLens-1M 构造隐式反馈样本、用户画像和物品画像，然后做标签召回、FM 向量召回和 DeepFM 类排序模型训练。在线侧把用户画像和过滤列表写入 Redis，把物品标签、向量和热门分写入 Elasticsearch，把排序特征写入 Feast，把 ONNX 排序模型部署到 Triton，最后由 FastAPI 编排召回、特征拉取、排序和结果返回。

**问题 2：为什么要做标签召回、向量召回和热门召回？**

标签召回可解释性强，能根据用户兴趣类型快速找候选；向量召回能利用 embedding 表达相似性，覆盖标签匹配不到的候选；热门召回适合作为 baseline 和冷启动兜底。三者结合后，线上服务在正常用户、画像不足用户、依赖异常场景下都有可用候选集。

**问题 3：为什么离线评估里 hot 比 hybrid 指标高，线上还要做混合召回？**

离线评估使用的是 MovieLens-1M 的历史行为切分，热门物品天然容易命中测试集，所以 hot 指标会偏高。但线上不能只推荐热门，否则个性化弱、长尾覆盖差，也无法体现用户兴趣差异。混合召回的价值是兼顾个性化、覆盖率和稳定性，热门召回更适合作为 baseline 与兜底，而不是唯一策略。

**问题 4：线上召回和离线评估为什么不是完全一样？**

离线评估主要验证召回策略本身，用本地数据快速对比 hot、term、vector、hybrid 的指标。线上召回还要考虑服务依赖、查询性能、ES 索引结构、用户过滤、冷启动、异常降级等工程因素，所以线上 ES 使用的是更贴近服务运行的混合查询和兜底逻辑。两者目标不同：离线评估看策略效果，线上链路看可用性、稳定性和实时返回。

**问题 5：排序模型在项目里起什么作用？**

召回阶段负责从全量物品中快速筛出候选，排序阶段负责对候选做更精细的打分。项目里的 DeepFM 类模型同时利用 ID embedding、用户特征、物品特征和历史统计特征，离线训练后导出 ONNX，由 Triton 在线批量推理。这样线上服务可以先召回几十个候选，再用排序模型生成最终 TopN。

**问题 6：你做了哪些工程化改造？**

我做了四类改造。第一是配置治理，把 Redis、ES、Feast、Triton、FastAPI 地址和密码集中到 `.env` 和配置模块。第二是召回增强，新增召回评估、混合召回和冷启动热门兜底。第三是服务治理，加入 JSON 日志、request_id、阶段耗时、异常降级和压测脚本。第四是项目包装，用 FastAPI 替换 Flask，新增健康检查、自动接口文档和浏览器前端。

**问题 7：如果 Redis、ES、Feast 或 Triton 挂了怎么办？**

Redis 异常时，服务把用户标记为冷启动并转向热门召回；ES 异常或召回为空时，读取本地热门物品兜底；Feast 异常时跳过在线特征，交给排序降级逻辑；Triton 异常时不再调用模型分数，而是按召回分或热门分排序。目标不是让每个依赖都强一致成功，而是在异常时尽量返回可用推荐结果。

**问题 8：怎么判断一次请求慢在哪里？**

每次 `/ml/rec` 请求都会生成 `request_id`，并记录 `redis_ms`、`es_ms`、`feast_ms`、`triton_ms`、`total_ms`。如果 `es_ms` 高，说明召回查询慢；如果 `feast_ms` 高，说明特征服务慢；如果 `triton_ms` 高，说明模型推理慢。配合压测脚本的平均延迟、P50、P95 和最大延迟，可以判断性能瓶颈。

**问题 9：FastAPI 替换 Flask 的价值是什么？**

FastAPI 更适合接口型服务，支持 Pydantic 请求校验、自动 OpenAPI 文档和更清晰的路由组织。这个项目保留了原来的 `/ml/rec` 接口兼容性，同时新增 `/health` 和 `/docs`，也让前端可以直接调用同一个服务，不需要额外启动前端服务器。

**问题 10：有没有评估线上最终推荐结果？**

有。新增 `online/main/s4_online_result_eval.py` 会调用真实 `/ml/rec` 接口，拿 FastAPI 最终返回的 TopN 结果，再和 `online_imp.csv` 中由 `istest=2` 切出的未来正反馈做 HitRate、Recall、NDCG 对比。它和离线召回评估不同，线上评估包含 Redis 用户画像、ES 线上召回、Feast 特征、Triton 排序、降级逻辑和 FastAPI 响应构建。

**问题 11：这个项目还有什么可以继续优化？**

可以继续做三类优化。第一是召回层，把 ES 查询参数和多路权重做成可配置，并在线记录不同召回源的贡献。第二是排序层，加入更多行为序列特征或改成 DIN、DCN 等模型。第三是服务层，引入缓存、批量特征拉取优化、Prometheus 指标、灰度实验和 A/B 测试，让项目更接近真实生产推荐系统。

### 10.5 线上最终结果评估

新增脚本：

```text
online/main/s4_online_result_eval.py
```

它和 `offline/recall/s3_hybrid_recall_eval.py` 的区别是：

- `s3_hybrid_recall_eval.py` 评估离线召回策略本身，不经过 FastAPI、Feast、Triton。
- `s4_online_result_eval.py` 调用真实 `/ml/rec` 接口，评估最终线上 TopN 推荐结果。

运行前需要先启动在线依赖和 FastAPI 服务：

```powershell
docker compose up -d
python online/main/s1_server.py
```

然后另开终端执行：

```powershell
python online/main/s4_online_result_eval.py --limit 200 --k 50
```

如果要评估全部 `online_imp.csv` 用户：

```powershell
python online/main/s4_online_result_eval.py --limit 0 --k 50
```

输出指标：

```text
method
HitRate@50
Recall@50
NDCG@50
users
requested_users
failed_users
url
```

结果保存到：

```text
online/main/outputs/online_result_eval.csv
```

这个指标更接近真实线上效果，因为它包含 Redis 用户画像、ES 线上召回、Feast 特征、Triton 排序、降级逻辑和 FastAPI 最终返回结果。

## 11. 常见问题

### ES 密码不一致

如果 Python 代码报 ES 认证失败，检查 `.env` 中的 `ES_PASSWORD` 是否和 Elasticsearch 容器的 `ELASTIC_PASSWORD` 一致。第 9 章改造后推荐统一使用：

```text
ES_PASSWORD=changeme
```

### Feast 启动失败

Feast 依赖 `data_exchange_center/online/feast/user_entity.parquet` 和 `item_entity.parquet`。如果文件不存在，先运行：

```bash
cd offline_to_online/rank
python s1_feature_to_feast.py
```

### Triton 找不到模型

Triton 依赖：

```text
data_exchange_center/online/triton/ml_rec/1/model/model.onnx
```

如果不存在，先运行：

```bash
cd offline_to_online/rank
python s2_model_to_triton.py
```

### 端口冲突

默认端口：

- Redis: `6379`
- Elasticsearch: `9200`
- Feast: `6566`
- Triton: `8000/8001/8002`
- FastAPI/Web UI: `5000`

如需修改端口，先改 `.env`，再同步调整 `docker-compose.yml` 的端口映射。
