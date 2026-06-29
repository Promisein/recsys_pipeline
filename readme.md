# recsys_pipeline

本仓库按版本隔离旧版推荐系统与新一轮重构工作。

## 版本说明

### V1：MovieLens 离线到在线推荐 Pipeline

[`V1/`](V1/) 保存迁移前的完整旧项目，包括：

- MovieLens-1M 数据与已有中间产物；
- 数据预处理、标签/向量/热门召回及排序训练代码；
- Redis、Elasticsearch、Feast、Triton 与 FastAPI 在线链路；
- Docker Compose、Python 依赖、测试、分析脚本和旧版学习文档。

本次迁移仅改变项目所在目录，不改变 V1 的算法或服务行为。旧版详细说明见 [`V1/readme.md`](V1/readme.md)。

### v2：MIND 推荐系统升级版本

[`v2/`](v2/) 面向 MIND 曝光日志、多路召回、统一融合、LR/DeepFM/DIN 排序及 FAISS + FastAPI 服务闭环。

当前只建立数据和配置目录契约，尚未实现 MIND 数据处理、模型训练或实验结果，因此不应将 v2 描述为已经完成。

## 运行 V1

进入旧项目目录：

```powershell
cd C:\Users\Jianing\Desktop\recsys_pipeline\V1
```

安装依赖：

```powershell
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

运行完整测试：

```powershell
python -m pytest tests
```

启动在线依赖和服务：

```powershell
docker compose up -d
python online/main/s1_server.py
```

浏览器入口为 `http://localhost:5000/`，API 文档为 `http://localhost:5000/docs`。

## v2 初始目录

```text
v2/
├── data/
│   ├── raw/          # 原始数据，不提交仓库
│   ├── interim/      # 清洗与映射后的中间数据
│   ├── processed/    # 固定切分和训练样本
│   ├── manifests/    # 数据校验值、规模和 schema
│   └── scripts/      # 下载、校验与构建入口
└── config/
    ├── data.yaml
    ├── recall.yaml
    ├── rank.yaml
    └── serving.yaml
```
