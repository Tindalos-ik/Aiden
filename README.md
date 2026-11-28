# Aiden 智能订单客服

Aiden 是电商订单与售后客服原型。React 提供用户工作区和员工控制台，FastAPI 处理身份与 HTTP 契约，LangGraph 编排对话，MySQL 保存业务及知识正文，Milvus 提供知识候选召回。

在线流程采用服务端控制的工作流：模型识别诉求和组织回答，服务端选择工具、核验参数和用户归属，执行业务读写。

## 1. 当前功能

| 功能 | 实现方式 |
| --- | --- |
| 登录与对话 | Cookie 登录、用户隔离、会话历史、消息持久化、SSE、停止生成和同键重试 |
| 语义处理 | 九类意图，一轮最多四项有序诉求，逐项授权和汇总 |
| 订单与物流 | 查询本人订单、选择订单、读取数据库物流轨迹；实时商品价格和库存工具尚未接入 |
| 知识问答 | 结构感知切块、dense/BM25 召回、RRF 融合、MySQL 回表、reranker、证据检查和引用 |
| 售后与工单 | 页面退款/退货/换货、允许阶段取消、员工处理；对话支持单商品退款确认，支付退款尚未接入 |
| 站内人工 | 排队、员工接单、双方消息、关闭会话，主要通过轮询同步 |
| 知识运营 | 缺口与负反馈入池、归并审核补库、显式运行的历史对话挖掘、建库控制台 |
| 评估与观测 | 四策略离线评估、在线工作流评估、报告页面、可选 Langfuse 追踪 |
| 旁路主题分类 | 数据准备、训练/评估 CLI、批处理、员工标注与模型控制台，独立于在线意图路由 |

## 2. 一次消息的调用链

```mermaid
graph TD
    ui["React 用户工作区"] --> adapter["mock 或 remote 适配器"]
    adapter --> api["remote HTTP 与 Cookie 鉴权"]
    api --> pair["MySQL 创建消息对并检查幂等"]
    pair --> intent["LangGraph 加载历史并识别诉求"]
    intent --> route["服务端逐项路由与授权"]
    route --> business["本人业务工具"]
    route --> retrieval["Milvus 召回与 MySQL 回表"]
    retrieval --> evidence["精排与证据检查"]
    business --> finish["收尾当前项"]
    evidence --> finish
    route --> finish
    finish -->|还有诉求| route
    finish -->|处理完毕| answer["生成草稿并核验引用"]
    answer --> save["保存最终正文与引用"]
    save --> stream["SSE final 与 done"]
    stream --> ui
```

图中的 HTTP 链适用于 remote。`delta` 实时展示生成草稿，引用核验和保存完成后，`final {text,citations}` 替换正文及引用，`done` 结束请求。停止生成会中止当前对话请求，已提交的售后申请仍保留。

## 3. 技术栈与依赖来源

| 层 | 仓库采用的技术 | 版本与部署依据 |
| --- | --- | --- |
| 前端 | React 18、TypeScript 5.7、Vite 6、React Router 6、TanStack Query 5、Ant Design 5 | [package.json](frontend/package.json) 声明范围，lockfile 记录解析版本 |
| API 与编排 | Python 3.10+、FastAPI、LangChain、LangGraph、OpenAI 兼容模型接口 | [后端 uv 项目](backend/pyproject.toml)；模型服务另行准备 |
| 关系型数据 | MySQL、SQLAlchemy、PyMySQL | 后端基础依赖；[Compose](deploy/compose.mysql.yml) 使用 MySQL 8.4 |
| 检索 | Milvus 2.5+、embedding、原生 BM25、RRF、BGE reranker | `rag` extra；Milvus、权重及模型服务单独部署 |
| 旁路分类 | 独立分类训练与推理依赖 | `topic-classifier` extra，不随基本网站安装完成 |
| 观测 | Langfuse SDK 与员工只读接口 | 公钥、私钥、服务地址三项齐全时启用上报 |

## 4. 最小体验：前端 mock

需要 Node.js/npm。在仓库根目录的 PowerShell 中执行：

```powershell
cd frontend
npm ci
$env:VITE_API_MODE = 'mock'
npm run dev
```

打开 Vite 输出的地址，默认 `http://localhost:5173`。显式设置模式可避免本地 `.env.local` 已选 remote。

| 演示身份 | 账号 | 公开演示密码 |
| --- | --- | --- |
| 林沐言 | `maya@aiden.demo` | `aiden123` |
| 陈屿 | `chen@aiden.demo` | `aiden123` |
| 人工客服 | `staff@aiden.demo` | `aiden123` |

mock 以 `localStorage` 保存演示数据、以 `sessionStorage` 保存标签页身份，可以用同一浏览器的不同标签页演示用户转人工和员工接单。“重置演示”恢复浏览器本地数据。模型回答、订单和售后处理均在浏览器内模拟。

## 5. 真实连接：remote

完整的业务数据、知识文件清单、员工初始化和历史场景记录见 [前端运行说明](frontend/README.md)。

### 5.1 配置和依赖

准备 uv、Python 3.10+、Node.js/npm、Docker Desktop 和本地 `mysql:8.4` 镜像，以及可访问的聊天模型服务。知识问答另需 Milvus、embedding 服务和 reranker 权重。仓库 Compose **仅部署 MySQL**。

仅复制尚不存在的本地配置，不覆盖已有文件：

```powershell
if (!(Test-Path deploy/.env.mysql)) { Copy-Item deploy/.env.mysql.example deploy/.env.mysql }
if (!(Test-Path backend/.env)) { Copy-Item backend/.env.example backend/.env }
if (!(Test-Path frontend/.env.local)) { Copy-Item frontend/.env.example frontend/.env.local }
```

按 [后端配置示例](backend/.env.example) 和 [MySQL 配置示例](deploy/.env.mysql.example) 填写本地值。真实密码、密钥、Cookie 不写回文档、SQL 或示例文件，也不通过日志回显。

| 配置组 | 需要保持一致的约束 |
| --- | --- |
| `DATABASE_URL` | `deploy/.env.mysql` 与 `backend/.env` 相同；账号、库、端口与 MySQL 对应，密码中的 URL 保留字符需要编码 |
| `OPENAI_*` | 密钥、兼容服务地址和模型名有效；在线思考开关与供应商协议兼容，DeepSeek 合成工具历史问题见示例说明 |
| `EMBEDDING_*` | 建库与查询使用相同模型空间、维度、tokenizer 和长度预算 |
| `MILVUS_*` / `RAG_*` | 集合 schema、向量维度、检索策略、reranker 与建库配置一致 |
| `SESSION_COOKIE_*` | 本地 HTTP 可用 `Secure=false`；HTTPS 部署应启用 Secure |
| `LANGFUSE_*` | 公钥、私钥和地址均非空才启用；上报可能含完整消息与工具结果，须审阅访问与保留策略 |
| `VITE_API_*` | 手动运行 remote 时设模式、`/api` 基址和后端代理目标 |

源码及示例默认 BGE-M3、1024 维、8192 tokens；前端文档另有 bge-small、512 维、512 tokens 的独立演示基线。更换模型时使用匹配的新集合并重新向量化，建库与查询保持同一模型空间。

**复用已准备的后端环境。** 在 `backend` 目录运行，先确认 `.venv` 中已有 Python 3.10+ 和所需依赖。`--no-sync` 跳过环境同步和锁检查；下列命令不会安装依赖：

```powershell
cd backend
uv pip check --offline --python .venv/Scripts/python.exe
uv run --offline --no-python-downloads --no-sync python -c 'from app.main import app; print(app.title)'
```

**从缓存重建环境。** 在 `backend` 使用本机已有 Python 和预置的 uv 索引元数据、发行包。项目首次生成锁使用 `uv lock --offline --no-python-downloads`；仅当 uv 成功生成真实 `uv.lock` 后才同步。索引或包不全时保留已有环境，由维护者补齐可信离线缓存。可通过 `UV_CACHE_DIR` 指定预置缓存，使用 `UV_PROJECT_ENVIRONMENT` 选择新目录，避免覆盖现有 `.venv`。

```powershell
# 从仓库根目录，为新环境选择未使用的路径（选一条同步命令）
cd backend
$env:UV_PROJECT_ENVIRONMENT = '.tmp/uv-offline'
uv sync --offline --no-python-downloads --locked --no-dev
# 知识检索、分类和开发工具；省略不需要的 extra
uv sync --offline --no-python-downloads --locked --extra rag --extra topic-classifier
```

开发默认组包含 pytest 和 Pyright。仅在 pytest 已安装时使用 `uv run --no-sync python -m pytest`；原有环境可运行 `uv run --no-sync python -m unittest discover -s tests`，它只发现 `unittest` 测试类。模型权重、[独立 embedding 环境](docs/RAG.md#embedding-服务) 和 Milvus 另行准备。`uv` 的离线选项只约束包与解释器；服务自身仍会连接已配置的数据库和模型端点。

### 5.2 启动前审阅写入

`start.ps1` 会启动 MySQL、执行 `uv run --no-sync python -m scripts.init_database` 并初始化两个普通演示用户。表结构以 `models.py` 的 `Base.metadata` 为唯一来源；初始化读取 `backend/.env`，只在当前数据库中补建缺失模型表，不创建数据库、不清空数据，也不自动修改已有列。

| 操作 | 写入范围与准备事项 |
| --- | --- |
| `start.ps1` | 检查已有后端环境和前端依赖、启动本地 MySQL 镜像、补建缺失模型表、在 `users` 新增缺失演示身份、启动 API/Vite |
| `scripts.init_database` | 在 `backend` 目录执行 `uv run --no-sync python -m scripts.init_database`；仅创建当前数据库缺失的最终模型表，保留现有表与数据 |
| `scripts.init_demo_users` | 新增缺失的 maya/chen 普通用户，保留已有密码；订单另行准备 |
| `scripts.init_staff_user` | 根据显式环境变量新增 `staff` 用户，已有邮箱会拒绝创建 |
| `sql/test.sql` | 导入用户、商品、订单、物流、售后、政策、FAQ、会话、消息、工单及低置信度演示记录；连接时显式选择目标库，固定键冲突保留已有行 |
| 知识导入/向量化 | 按已确认的文件清单写 MySQL 知识块和 Milvus 索引，回填向量状态；素材差异见知识目录 README |

脚本初始化的普通用户是 `maya@aiden.demo` 和 `chen@aiden.demo`，公开初始密码见上表；SQL 演示订单属于 `sql.customer@aiden.test`，不是这两个用户。remote 员工需设置 `AIDEN_STAFF_EMAIL`、`AIDEN_STAFF_NAME`、至少 12 字符的 `AIDEN_STAFF_PASSWORD`，在 `backend/` 显式运行 `uv run --no-sync python -m scripts.init_staff_user`。

### 5.3 根目录启动

确认目标库和配置后，在根目录执行：

```powershell
.\start.ps1
```

可在启动前指定 API 端口，脚本会同步 Vite 代理：

```powershell
$env:FASTAPI_PORT = '8100'
.\start.ps1
```

| 入口 | 默认地址或位置 |
| --- | --- |
| 前端 | `http://127.0.0.1:5173` |
| 存活接口 | `http://127.0.0.1:8000/api/health` |
| OpenAPI | `http://127.0.0.1:8000/docs` |
| 日志 | `backend/.tmp/api.*.log`、`backend/.tmp/vite.*.log` |

`/api/health` 是进程存活接口。脚本不启用 API 自动 reload：重启会中断内存任务、清空控制台任务历史，并清理该 API 自己启动的 embedding 子进程。等待长任务结束再重启。

`Ctrl+C` 清理脚本启动的 API、前端和可选挖掘进程，MySQL 容器保持运行。remote Cookie 在同站点标签页共享；同时演示用户和员工应使用不同浏览器或独立隐私会话。

### 5.4 手动启动与可选挖掘

已完成模型表初始化和数据准备时，分别在两个 PowerShell 窗口启动：

```powershell
# 后端窗口，从仓库根目录进入
cd backend
uv run --no-sync python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# 前端窗口，从仓库根目录进入
cd frontend
$env:VITE_API_MODE = 'remote'
$env:VITE_API_BASE_URL = '/api'
$env:VITE_API_PROXY_TARGET = 'http://127.0.0.1:8000'
npm run dev
```

手动启动不执行模型表或账号初始化。修改 API 端口时同步代理，避开 embedding 默认端口 `8001`；已有进程环境变量可能优先于 `.env`。remote 请求失败不会切回 mock。

历史挖掘默认关闭。需要定时抽取并入库时，在根目录使用：

```powershell
.\start.ps1 -EnableConversationMining
```

该开关启动独立定时挖掘进程，读取 `MINING_*` 配置。抽取、去重和发布流程见 [数据飞轮](docs/数据飞轮.md)。

## 6. 目录与源码入口

| 功能点 | 文件或目录 | 主要符号/结果 |
| --- | --- | --- |
| API 装配 | [main.py](backend/app/main.py) | `app`、`health()`；只注册路由，不在导入时建表 |
| 消息与 SSE | [conversations.py](backend/app/api/routes/conversations.py) | `stream_message()`；用户消息、助手占位、最终消息 |
| 客服编排 | [graph.py](backend/app/agent/graph.py)、`backend/app/agent/nodes/` | `build_support_graph()`、识别、路由、工具执行、生成与保存 |
| 工具注册 | [registry.py](backend/app/services/tools/registry.py) | `SUPPORT_TOOLS`；静态登记能力 |
| 持久化 | `backend/app/persistence/mysql/`、`backend/app/persistence/milvus/` | MySQL 短操作与检索索引访问 |
| 售后与人工 | [售后路由](backend/app/api/routes/service_workflow.py)、[员工路由](backend/app/api/routes/staff.py) | `/api/service`、`/api/staff/service`、`/api/staff/queue` 等 |
| 知识与评估 | `backend/app/services/rag/`、`backend/evals/`、`backend/scripts/` | 建库、召回、审核、挖掘、离线/在线评估 |
| 前端 | `frontend/src/pages/`、`components/`、`api/`、[types.ts](frontend/src/types.ts) | 页面、组件、mock/remote 适配器和契约 |
| 数据库结构与初始化 | [models.py](backend/app/persistence/mysql/models.py)、[init_database.py](backend/scripts/init_database.py)、[test.sql](sql/test.sql) | 最终模型表初始化与显式演示数据；用途不可互换 |
| 本地运行 | [start.ps1](start.ps1)、`deploy/` | 启动进程与 MySQL 配置 |

前端生产构建和预览命令在 `frontend/` 执行 `npm run build`、`npm run preview`。

## 7. 文档导航与维护

| 阅读目的 | 文档 |
| --- | --- |
| 学习顺序、架构与后续计划 | [源码导读](docs/源码导读.md)、[技术学习路线](docs/技术学习路线.md)、[Aiden 架构文档](docs/Aiden.md)、[待办](待办.md) |
| HTTP 与界面 | [FastAPI](docs/FastAPI.md)、[前端实现](docs/前端.md)、[前端运行说明](frontend/README.md) |
| 模型契约与状态图 | [LangChain](docs/LangChain.md)、[LangGraph](docs/LangGraph.md)、[Agent 实现详解](docs/Agent实现详解.md) |
| 识别与授权 | [语义识别与路由](docs/语义识别与意图路由前置层.md)、[工具契约](docs/tools.md) |
| 数据与业务 | [数据库](docs/数据库.md)、[数据层](docs/数据层.md)、[售后与工单](docs/售后与工单.md) |
| 知识与运营 | [RAG](docs/RAG.md)、[Milvus](docs/Milvus.md)、[数据飞轮](docs/数据飞轮.md)、[知识素材说明](backend/knowledge/README.md) |
| 质量与运行证据 | [评估说明](docs/评估说明.md)、[可观测性](docs/可观测性.md)、[人工场景与历史记录](docs/测试回答.md) |
| 旁路研究与训练 | [主题分类器](docs/主题分类器.md)、[模型微调](docs/模型微调.md) |
| 项目讲解与政策参考 | [项目总结](docs/项目总结.md)、[售后政策外部参考](docs/售后政策外部参考.md) |

开发和文档维护遵循 [AGENTS.md](AGENTS.md)。契约变更同时检查前端类型、适配器和后端 schema；历史运行记录按日期与环境保留。
