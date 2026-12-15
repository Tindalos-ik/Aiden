# Aiden 智能订单客服

## 本地启动

在 Windows PowerShell 中完成下方[配置和依赖](#配置和依赖)，再从仓库根目录运行：

```powershell
.\start.ps1
```

打开[客服工作台](http://127.0.0.1:5173)。后端默认在 `8000` 端口，可查看 [API 文档](http://127.0.0.1:8000/docs)和[健康接口](http://127.0.0.1:8000/api/health)。启动前可用 `$env:FASTAPI_PORT = '8100'` 修改后端端口，脚本会自动更新前端代理。日志在 `backend/.tmp/`，按 `Ctrl+C` 停止应用，MySQL 保持运行。

脚本启动本地 MySQL，补建缺失的表，创建普通演示账号，再启动 API 和网页。首次创建的 `maya@aiden.demo` 和 `chen@aiden.demo` 初始密码都是 `aiden123`。订单等业务记录来自 MySQL。准备示例订单、创建员工或只看网页，请见[前端启动说明](frontend/README.md#本地启动)。

<a name="51-配置和依赖"></a>

## 配置和依赖

准备 uv、Python 3.10+、Node.js/npm、运行中的 Docker Desktop、本地 `mysql:8.4` 镜像和可用的聊天模型服务。在仓库根目录复制缺少的配置，并从本机 npm 缓存准备前端依赖：

```powershell
if (!(Test-Path deploy/.env.mysql)) { Copy-Item deploy/.env.mysql.example deploy/.env.mysql }
if (!(Test-Path backend/.env)) { Copy-Item backend/.env.example backend/.env }
if (!(Test-Path frontend/node_modules)) { npm --prefix frontend ci --offline }
```

在 `deploy/.env.mysql` 设置 MySQL 密码，在两个本地配置中填同一个 `DATABASE_URL`。在 `backend/.env` 填写 `OPENAI_API_KEY`、`OPENAI_MODEL` 和模型服务的 `OPENAI_BASE_URL`。使用 [DeepSeek 示例配置](backend/.env.example)时，设置 `OPENAI_THINKING_MODE=disabled`。

已有后端环境默认放在 `backend/.venv`。如需新建，先备齐 uv 缓存和本机 Python；选择一个空目录，并在同一个 PowerShell 窗口继续启动：

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.tmp/uv-offline'
uv --directory backend lock --offline --no-python-downloads
uv --directory backend sync --offline --no-python-downloads --locked --no-dev
```

需要知识检索时，在同步命令加 `--extra rag`，并准备本地 Embedding 服务、Milvus 和重排模型权重（见 [RAG 与知识库](docs/RAG与知识库.md)）；需要训练或运行[主题分类器](docs/主题分类器.md)时加 `--extra topic-classifier`。

## 模块文档

用户可查本人订单、物流、售后与工单，可咨询商品或政策，也可在会话中联系人工客服。员工可接入对话、处理售后与工单，或审核问题并补充知识。

- [架构总览](docs/架构总览.md)：整体分层、单条消息端到端链路与本地启动说明。
- [API 与鉴权](docs/API与鉴权.md)：FastAPI 路由表、Cookie 会话鉴权、消息幂等事务与 SSE 协议。
- [Agent 编排与工具](docs/Agent编排与工具.md)：LangGraph 主图、多诉求意图识别、单工具隔离、订单核验、对话退款与引用校验。
- [售后、工单与人工客服](docs/售后工单与人工客服.md)：售后申请共用事务、状态机、工单处理与人工客服队列。
- [RAG 与知识库](docs/RAG与知识库.md)：结构化切块、MySQL 与 Milvus 双存储同步、混合检索与重排、数据飞轮与评估维度。
- [主题分类器](docs/主题分类器.md)：17 类多标签体系、中文编码器全参微调、阈值标定与 MySQL 批处理。
- [可观测性](docs/可观测性.md)：Langfuse 写入回调、v2 只读聚合与供应商 Token 统计口径。
- [数据层与数据库](docs/数据层与数据库.md)：22 张 MySQL 表结构、短事务约定与初始化操作。
- [前端架构](docs/前端架构.md)：React 路由与守卫、`remote`/`mock` 适配器、SSE 消费与轮询策略。
- [终端客服演示](demo/README.md)：独立只读 CLI 客服（`aiden_demo`）的架构、隐私隔离、知识逐字核验与运行说明。
- 准备演示知识见 [知识文档清单](backend/knowledge/README.md)，启用历史对话定时挖掘可用 `.\start.ps1 -EnableConversationMining`，开发规范见 [AGENTS.md](AGENTS.md)。
