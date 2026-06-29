# Docker Compose 一键启动在线依赖

本文档说明如何用根目录的 `docker-compose.yml` 一键启动推荐系统在线依赖服务：

- Redis：存用户召回画像、用户向量、已交互过滤列表。
- Elasticsearch：存 item 标签索引和 item 向量索引。
- Feast：在线特征服务，给排序阶段提供 user/item 特征。
- Triton：在线模型推理服务，部署 DeepFM ONNX 排序模型。

## 1. 改造后解决了什么问题

原来需要手动启动四个服务：

```text
docker run redis
docker run elasticsearch
docker run feast
docker run triton
```

现在统一成：

```bash
docker compose up -d
```

这样服务端口、挂载目录、ES 密码、Feast 启动命令、Triton 模型目录都固定在 `docker-compose.yml` 中。

## 2. 启动前必须准备的离线产物

Docker Compose 只负责启动在线依赖服务，不负责训练模型或生成数据。

启动前建议先完成这些步骤：

### 2.1 预处理和召回产物

```bash
cd offline/preprocess
python s1_data_split.py
python s2_term_trans.py

cd ../recall
python s2_vector_recall.py
```

需要生成：

```text
data_exchange_center/offline/common/offline_imp.csv
data_exchange_center/offline/common/online_imp.csv
data_exchange_center/offline/common/user_filter_term.pkl
data_exchange_center/offline/common/imp_term.pkl
data_exchange_center/offline_to_online/recall/user_term.pkl
data_exchange_center/offline_to_online/recall/item_term.pkl
data_exchange_center/offline_to_online/recall/user_vector.pkl
data_exchange_center/offline_to_online/recall/item_vector.pkl
```

### 2.2 排序特征和排序模型

```bash
cd offline/rank
python s1_feature_engi.py
python s2_model_train.py
```

需要生成：

```text
data_exchange_center/offline/rank/train_data.csv
data_exchange_center/offline/rank/test_data.csv
data_exchange_center/offline/rank/deepfm.pt
data_exchange_center/offline_to_online/rank/user_entity.csv
data_exchange_center/offline_to_online/rank/item_entity.csv
data_exchange_center/offline_to_online/rank/feat_meta.pkl
```

### 2.3 转换 Feast 和 Triton 需要的在线文件

```bash
cd offline_to_online/rank
python s1_feature_to_feast.py
python s2_model_to_triton.py
```

需要生成：

```text
data_exchange_center/online/feast/user_entity.parquet
data_exchange_center/online/feast/item_entity.parquet
data_exchange_center/online/triton/ml_rec/1/model/model.onnx
```

## 3. 一键启动服务

在项目根目录执行：

```bash
docker compose up -d
```

启动后查看状态：

```bash
docker compose ps
```

查看日志：

```bash
docker compose logs -f redis
docker compose logs -f elasticsearch
docker compose logs -f feast
docker compose logs -f triton
```

停止服务：

```bash
docker compose down
```

如果要连 ES 数据卷一起清空：

```bash
docker compose down -v
```

## 4. 服务端口

| 服务 | 容器名 | 端口 | 用途 |
|---|---|---|---|
| Redis | `recsys-redis` | `6379` | 用户召回画像 |
| Elasticsearch | `recsys-es` | `9200` | item 标签和向量索引 |
| Feast | `recsys-feast` | `6566` | 在线排序特征服务 |
| Triton HTTP | `recsys-triton` | `8000` | Triton HTTP API |
| Triton gRPC | `recsys-triton` | `8001` | 项目当前使用的 Triton gRPC API |
| Triton Metrics | `recsys-triton` | `8002` | Triton 指标端口 |

## 5. ES 密码说明

`docker-compose.yml` 默认使用：

```text
ES_KEY=changeme
```

代码中 `data_exchange_center/constants.py` 也默认读取同一个值：

```python
ES_KEY = os.getenv("ES_KEY", "changeme")
```

如果你想换密码，可以在项目根目录创建 `.env`：

```text
ES_KEY=your_password
```

然后重新启动：

```bash
docker compose down -v
docker compose up -d
```

注意：如果你修改了 `.env` 里的 `ES_KEY`，本地执行 Python 脚本时也要设置同样的环境变量，否则 Python 侧仍会使用默认 `changeme`。

PowerShell 示例：

```powershell
$env:ES_KEY="your_password"
python offline_to_online/recall/s2_item_to_es.py
```

## 6. 启动服务后同步数据

服务启动只是空服务，还需要把离线产物写进去。

### 6.1 写 Redis

```bash
cd offline_to_online/recall
python s1_user_to_redis.py
```

写入内容：

```text
user{userid}.term
user{userid}.vector
user{userid}.filter
```

### 6.2 写 Elasticsearch

```bash
cd offline_to_online/recall
python s2_item_to_es.py
```

写入内容：

```text
index: item_index
field: itemid
field: genres
field: item_vector
```

### 6.3 Feast

Compose 中的 Feast 容器会自动执行：

```bash
feast apply
feast materialize-incremental "2100-01-01 00:00:00"
feast serve -h 0.0.0.0 -p 6566
```

所以只要你已经提前生成：

```text
data_exchange_center/online/feast/user_entity.parquet
data_exchange_center/online/feast/item_entity.parquet
```

Feast 容器启动后就会加载特征并提供 HTTP 服务。

这里使用 `2100-01-01 00:00:00` 是为了物化当前 parquet 文件里的全部特征数据，避免在 Docker Compose 中处理不同系统的 `date` 命令差异。

### 6.4 Triton

Compose 中的 Triton 容器会挂载：

```text
data_exchange_center/online/triton -> /models
```

所以只要你已经提前生成：

```text
data_exchange_center/online/triton/ml_rec/1/model/model.onnx
```

Triton 启动后会加载 `ml_rec` 模型。

## 7. 健康检查

### Redis

```bash
docker exec -it recsys-redis redis-cli ping
```

期望输出：

```text
PONG
```

### Elasticsearch

```bash
curl -k -u elastic:changeme https://localhost:9200
```

如果你设置了 `.env`，把 `changeme` 换成你的 `ES_KEY`。

### Feast

```bash
curl http://localhost:6566/health
```

如果 `/health` 不存在，可直接通过项目在线服务或 `online/utils/feast_caller.py` 间接验证。

### Triton

```bash
curl http://localhost:8000/v2/health/ready
```

期望输出为空但 HTTP 状态为 200。

## 8. 推荐使用顺序

完整流程建议按这个顺序：

```bash
# 1. 生成离线数据和模型
cd offline/preprocess
python s1_data_split.py
python s2_term_trans.py

cd ../recall
python s2_vector_recall.py

cd ../rank
python s1_feature_engi.py
python s2_model_train.py

# 2. 生成 Feast/Triton 在线文件
cd ../../offline_to_online/rank
python s1_feature_to_feast.py
python s2_model_to_triton.py

# 3. 启动在线依赖
cd ../..
docker compose up -d

# 4. 写入 Redis 和 ES
cd offline_to_online/recall
python s1_user_to_redis.py
python s2_item_to_es.py

# 5. 校验 Triton 离线/在线一致性
cd ../rank
python s3_check_offline_and_online.py

# 6. 启动 Flask 在线服务
cd ../../online/main
python s1_server.py
```

## 9. 常见问题

### 9.1 Elasticsearch 启动慢

ES 第一次启动会初始化安全配置和数据目录，可能需要几十秒。

查看日志：

```bash
docker compose logs -f elasticsearch
```

### 9.2 ES 密码不对

如果 Python 写 ES 时报认证失败：

1. 检查 `.env` 里的 `ES_KEY`。
2. 检查 `data_exchange_center/constants.py` 默认值。
3. 检查当前 shell 是否设置了环境变量 `ES_KEY`。
4. 如果改过密码，建议执行：

```bash
docker compose down -v
docker compose up -d
```

### 9.3 Feast 启动失败

优先检查这两个文件是否存在：

```text
data_exchange_center/online/feast/user_entity.parquet
data_exchange_center/online/feast/item_entity.parquet
```

如果不存在，先运行：

```bash
cd offline_to_online/rank
python s1_feature_to_feast.py
```

### 9.4 Triton 启动后没有模型

检查 ONNX 是否存在：

```text
data_exchange_center/online/triton/ml_rec/1/model/model.onnx
```

如果不存在，先运行：

```bash
cd offline_to_online/rank
python s2_model_to_triton.py
```
