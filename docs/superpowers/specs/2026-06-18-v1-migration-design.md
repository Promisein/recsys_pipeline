# recsys_pipeline V1 迁移与 v2 目录初始化设计

## 目标

将当前基于 MovieLens 的旧项目完整迁移到 `V1/`，确保以 `V1` 为工作目录时仍可执行测试和启动在线服务；同时按照重构方案建立 `v2` 的数据与配置目录骨架，并在仓库根目录说明两个版本的职责。

## 目录边界

- 仓库根目录保留 `.git/`、`.gitignore`、仓库协作配置和新的 `README.md`。
- `V1/` 保存旧项目的代码、测试、数据、模型产物、运行配置、Docker Compose 文件、依赖文件和旧版文档。
- `v2/` 仅建立新架构的初始目录和配置文件，不在本次迁移中实现 MIND 数据处理或模型代码。

## V1 运行契约

迁移后旧项目使用以下方式运行：

```powershell
cd C:\Users\Jianing\Desktop\recsys_pipeline\V1
python -m pytest tests
python online/main/s1_server.py
```

旧项目内部通过 `__file__` 计算项目根目录，因此整体移动后路径仍应指向 `V1`。`docker-compose.yml` 与 `.env` 一并进入 `V1`，保证相对卷挂载和环境配置以 `V1` 为基准。

## v2 初始结构

```text
v2/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── manifests/
│   └── scripts/
└── config/
    ├── data.yaml
    ├── recall.yaml
    ├── rank.yaml
    └── serving.yaml
```

空目录使用 `.gitkeep` 保留。四个 YAML 文件使用空对象 `{}` 作为有效且明确的初始内容，避免提前虚构尚未确定的参数。

## 文档

根目录 `README.md` 说明：

- `V1` 是当前可运行的 MovieLens 旧版本；
- `v2` 是面向 MIND 多路召回与序列排序的升级版本骨架；
- V1 的测试、服务启动和 Docker Compose 命令；
- 旧版详细文档位于 `V1/readme.md`。

## 迁移安全与验证

1. 迁移前记录 Git 状态并运行旧项目测试，保存基线结果。
2. 不执行 Git 重置，不覆盖或丢弃任何现有未提交内容。
3. 使用同一 PowerShell 进程逐项移动，排除 `.git`、`.gitignore`、协作配置、`docs`、`V1` 和 `v2`。
4. 迁移后检查旧项目关键文件、数据和模型产物均位于 `V1`。
5. 从 `V1` 重新运行完整测试和 Python 编译检查。
6. 检查 Compose 配置能够从 `V1` 解析；在线依赖未启动时，不把服务实际监听作为无依赖验收条件。

## 非目标

- 不修改旧算法和服务行为。
- 不清理现有未提交改动或生成产物。
- 不实现 v2 的业务代码。
- 不声称需要 Redis、Elasticsearch、Feast 和 Triton 的端到端链路已通过，除非这些依赖实际可用并完成验证。
