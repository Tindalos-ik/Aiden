# 前端启动与 remote 演示准备

## 1. 选择运行方式

前端使用 React、TypeScript、Vite、Ant Design、React Router 和 TanStack Query。开发约定见根目录 [AGENTS.md](../AGENTS.md)，页面和协议的开发导航见[前端文档](../docs/前端.md)。

| 模式 | 数据与身份 | 能说明什么 |
| --- | --- | --- |
| `mock`，默认 | 浏览器 localStorage 保存业务数据，sessionStorage 保存当前标签页身份 | 页面、分段输出、售后和人工接管的本地演示 |
| `remote` | FastAPI、MySQL 与服务端 HttpOnly Cookie | 调用实际业务接口；模型与检索仍依赖部署配置 |

remote 失败会显示错误，不切换到 mock。知识运营、主题分类和观测页面在 mock 下不生成虚构服务结果。浏览器不能直接访问数据库，模型密钥也不能放进 `VITE_` 变量。

### 只启动前端

在仓库根目录的 PowerShell 执行：

```powershell
cd frontend
npm ci
npm run dev
```

访问终端打印的地址，通常为 `http://localhost:5173`。显式指定 mock 时，在本地 `frontend/.env.local` 设置并重启 Vite：

```dotenv
VITE_API_MODE=mock
VITE_API_BASE_URL=
```

登录页有演示身份快捷入口。演示账号为 `maya@aiden.demo`、`chen@aiden.demo` 和员工 `staff@aiden.demo`；密码取自仓库公开演示数据 `src/data/demoData.ts`，只用于本地演示。remote 员工须另外创建，不能直接使用 mock 身份。

演示可以依次查看订单、发消息、转人工，在另一个标签页以员工接单并回复。mock 通过 `storage` 事件和 `BroadcastChannel` 同步业务数据；账号菜单可重置演示数据，包含“模拟错误”或“测试错误”的输入可演示失败状态。演示内容仅保存在浏览器，请使用教学文本。

构建与本地预览命令为 `npm run build`、`npm run preview`；preview 用于检查构建产物，生产环境需要另行部署静态文件和 API 转发。

## 2. remote 配置与端口

本地 `frontend/.env.local`：

```dotenv
VITE_API_MODE=remote
VITE_API_BASE_URL=/api
```

`vite.config.ts` 保留 `/api` 前缀并转发到 `http://127.0.0.1:8000`。独立运行时可在前端窗口设置：

```powershell
$env:VITE_API_PROXY_TARGET = 'http://127.0.0.1:8100'
npm run dev
```

API 需在同一目标端口运行；`8100` 只是示例，执行前确认没有其他服务监听。默认端口分工如下：

| 服务 | 地址或端口 | 来源 |
| --- | --- | --- |
| Vite | 5173 | 根启动脚本固定端口；独立 Vite 以终端输出为准 |
| FastAPI | 8000 | 根脚本可由 `FASTAPI_PORT` 修改 |
| MySQL | 宿主 3307 → 容器 3306 | Compose 的 `MYSQL_PORT` 可改 |
| embedding | 8001 | 独立 Python 服务 |
| Milvus | 示例宿主 19531 | 独立部署；健康端口随部署确定 |

普通 HTTP、SSE 和员工 API 均携带 `credentials: 'include'`。remote 登录身份仅从后端 Cookie 恢复；同站点两个普通标签页共享 Cookie，用户和员工并行演示应使用不同浏览器或独立隐私会话。跨域直连需要服务端凭证 CORS 和匹配的 Cookie 配置，当前开发代理不提供生产网关。

## 3. 执行准备命令前确认写入范围

以下为独立 remote 演示准备流程。需要 Python 3.10+、Node.js/npm、Docker Desktop/MySQL 8.4；知识问答还需要支持原生 BM25 的 Milvus 2.5+、embedding、reranker 权重与可用聊天模型。

| 入口 | 写入范围 |
| --- | --- |
| `CREATE DATABASE`、`GRANT` | 新演示库及权限，不删除原库 |
| `alembic upgrade head` | 目标库表、约束、`alembic_version`；`0011` 删除旧 `unanswered_questions`，本流程使用新库 |
| `scripts.init_demo_users` | 仅新增 `users` 的 maya/chen 身份；冲突回滚，不重置已有密码 |
| `sql/test.sql` | `users`、`login_sessions`、`products`、`product_skus`、`orders`、`order_items`、`shipments`、`tracking_events`、`after_sale_requests`、`policies`、`faq`、`conversations`、`messages`、`tickets`、`low_confidence_questions` |
| `scripts.init_staff_user` | 仅新增员工 `users`；邮箱冲突拒绝 |
| `import-markdown`、可选 `import-faq` | `knowledge_chunks`；来源更新可作废旧块并清理旧向量 |
| `vectorize` | 指定 Milvus 集合与 MySQL 块的向量 ID/状态；扫描目标库 pending 块 |
| `start.ps1` | 启动 MySQL，自动迁移、初始化普通演示用户，再启动 API/Vite；不导入业务 SQL、知识，不创建员工 |

`start.ps1 -EnableConversationMining` 另启定时挖掘，会调用模型并写挖掘/知识数据。本基线不启用该参数。API 导入不自动建表；初始化和批次有幂等约束，也仍然属于写操作。

### 3.1 依赖与本地配置

只复制不存在的配置，不覆盖已有文件：

```powershell
# 仓库根目录
if (!(Test-Path deploy/.env.mysql)) { Copy-Item deploy/.env.mysql.example deploy/.env.mysql }
if (!(Test-Path backend/.env)) { Copy-Item backend/.env.example backend/.env }
if (!(Test-Path frontend/.env.local)) { Copy-Item frontend/.env.example frontend/.env.local }
cd backend
if (!(Test-Path .venv/Scripts/python.exe)) { py -3.13 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-db.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
cd ../frontend
npm ci
cd ..
```

编辑未提交的配置，填写实际密码和模型密钥。`backend/.env` 与 `deploy/.env.mysql` 的 `DATABASE_URL` 必须完全相同。聊天至少需要 `OPENAI_API_KEY` 和 `OPENAI_MODEL`；兼容地址由 `OPENAI_BASE_URL` 指定。使用示例 DeepSeek 工具链时显式设置 `OPENAI_THINKING_MODE=disabled`，避免思考模式对 `reasoning_content` 的要求与服务端合成工具消息冲突。不要打印密钥、Cookie、完整连接串或把凭据写进命令历史。

### 3.2 新建独立库并迁移

演示库名使用 `aiden_demo`；若已有数据，先只读审阅，选择另一未使用名称。现有知识可能混有多个版本，单文件导入不会撤回其他来源。更换 Milvus 集合也不会自动重建 MySQL 中已标为 `vectorized` 的块，因此本流程同时使用新库和新集合。

仓库 Compose 只部署 MySQL；先在本地配置好密码，再执行：

```powershell
docker compose --env-file deploy/.env.mysql -f deploy/compose.mysql.yml up -d mysql
docker compose --env-file deploy/.env.mysql -f deploy/compose.mysql.yml exec mysql mysql -u root -p
```

在 MySQL 客户端审阅并执行，应用账号按本机配置调整：

```sql
CREATE DATABASE aiden_demo CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
GRANT ALL PRIVILEGES ON aiden_demo.* TO 'aiden'@'%';
```

执行 `exit;` 回 PowerShell。把两个本地配置的连接串都改向新库。已有数据卷不会因修改 `MYSQL_DATABASE` 自动创建新库。

Alembic 和普通演示用户脚本不自动加载 `.env`，先捕获赋值，缺项立即停止：

```powershell
cd backend
$env:DATABASE_URL = (& .\.venv\Scripts\python.exe -c "import sys; from dotenv import dotenv_values; url=(dotenv_values('.env', interpolate=False).get('DATABASE_URL') or '').strip(); sys.exit('Missing DATABASE_URL in backend/.env') if not url else None; print(url)")
if ($LASTEXITCODE -ne 0 -or !$env:DATABASE_URL) { throw 'Cannot load DATABASE_URL; stop preparation.' }
.\.venv\Scripts\alembic.exe -c alembic.ini heads
# 当前源码迁移 head 为 0012_topic_classification；以下开始写目标库
.\.venv\Scripts\alembic.exe -c alembic.ini upgrade head
.\.venv\Scripts\alembic.exe -c alembic.ini current
.\.venv\Scripts\python.exe -m scripts.init_demo_users
cd ..
```

### 3.3 导入业务演示数据和员工身份

```powershell
# 复制仅写容器文件；数据库写入从客户端 SOURCE 开始
docker compose --env-file deploy/.env.mysql -f deploy/compose.mysql.yml cp sql/test.sql mysql:/tmp/aiden-demo.sql
docker compose --env-file deploy/.env.mysql -f deploy/compose.mysql.yml exec mysql mysql -u aiden -p --database=aiden_demo
```

在 MySQL 客户端确认目标后执行：

```sql
SELECT DATABASE();
SOURCE /tmp/aiden-demo.sql;
SELECT order_no, user_id, status FROM orders;
SELECT policy_key, version, is_active, effective_from, effective_until FROM policies;
```

脚本固定键重复不覆盖，重跑不会恢复初始状态。`messages.citations` 在手工 SQL 中显式写空 JSON 数组，不能依赖 ORM 默认。完成后 `exit;`，再执行 PowerShell 命令。

| remote 身份 | 来源与可用数据 |
| --- | --- |
| `sql.customer@aiden.test` | SQL 测试用户；公开演示密码见 `sql/test.sql` 登录注释；有 `TEST-20260922-001` 耳机 269 元、`TEST-20260918-002` 背包 329 元及 pending 退货 |
| `maya@aiden.demo`、`chen@aiden.demo` | 初始化脚本创建登录身份；SQL 不给两人订单，不能套用 mock 数据 |
| `sql.staff@aiden.test` | 仅预置会话/工单关联，无登录密码 |
| 实际员工 | 操作者显式创建，使用其自行设置的凭据 |

创建员工时，在 `backend` 环境设置 `AIDEN_STAFF_EMAIL`、`AIDEN_STAFF_NAME` 和私下安全输入的 `AIDEN_STAFF_PASSWORD`（至少 12 字符），随后执行：

```powershell
cd backend
.\.venv\Scripts\python.exe -m scripts.init_staff_user
cd ..
```

员工脚本只新增，不覆盖已有邮箱或密码。运行环境中的秘密在使用后应按本机安全流程清除。

SQL 政策和知识素材只用于演示。有效政策要求 active 且 `effective_from <= 当前时间 < effective_until`，结束时间为空时无上界。七天无理由条件按实际申请时间和固定订单日期计算；`demo_refund_policy` 提供质量问题等受理口径，需用户确认提交和员工审核。支付到账由外部支付记录确定。

### 3.4 embedding、Milvus 与精确知识导入

此独立基线采用 **bge-small / 512 维 / 最大 512 tokens**，与 `.env.example` 的 **BGE-M3 / 1024 维 / 8192 tokens** 分开。修改本地 `backend/.env`：

```dotenv
EMBEDDING_BASE_URL=http://127.0.0.1:8001/v1
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
EMBEDDING_DIMENSION=512
EMBEDDING_MAX_SEQ_TOKENS=512
EMBEDDING_TOKENIZER_PATH=
MILVUS_URI=http://127.0.0.1:19531
MILVUS_KNOWLEDGE_COLLECTION=knowledge_demo_bge_small_512
RAG_KNOWLEDGE_DIR=knowledge
RAG_ONLINE_STRATEGY=hybrid_rerank
RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

如果提供 tokenizer 路径，必须是 bge-small 的 `tokenizer.json`；留空使用有安全余量的字符估算。在线/离线保持模型、维度、归一化配置一致，不混用不同模型的同维向量。reranker 在 API 内通过 FlagEmbedding 加载，部署者需提供权重或真实本地模型目录。

`.env` 不覆盖已有进程环境。执行建库和启动前检查旧 `EMBEDDING_*`、`MILVUS_*`、`RAG_*`、`OPENAI_*` 覆盖值，使其与已审阅配置一致；不要打印秘密。新窗口执行迁移时还需重做上面的 `DATABASE_URL` 捕获赋值。

Milvus 由操作者独立部署，需提供完整 standalone 服务；采用外置 etcd/MinIO 时同时准备对应依赖。使用 embedded etcd/local storage 的部署需按该模式配置。宿主健康端口 `9092` 仅是既有演示约定，按实际部署调整：

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:9092/healthz
```

先确认现有服务的模型、维度、Milvus schema。若没有 embedding 服务，另开窗口从 `backend` 启动，首次加载可能下载模型：

```powershell
.\.venv\Scripts\python.exe -m scripts.embedding_server --model BAAI/bge-small-zh-v1.5 --port 8001 --device cpu --max-length 512
```

基线只导入 `backend/knowledge/商品FAQ.md`，全文均为演示口径，不作为正式商家授权。不执行全目录导入，不把其他中英文退货政策、售后手册或商品文档混入基线：

```powershell
cd backend
.\.venv\Scripts\python.exe -m scripts.build_knowledge_base import-markdown --directory ./knowledge --pattern '商品FAQ.md'
.\.venv\Scripts\python.exe -m scripts.build_knowledge_base vectorize
.\.venv\Scripts\python.exe -m scripts.build_knowledge_base stats
.\.venv\Scripts\python.exe -m scripts.build_knowledge_base scan-pending
cd ..
```

CLI 使用 `--pattern`，没有 `--file`。前两条写数据，后两条只读。可选 `import-faq` 默认读取全部 active FAQ，先审阅 `SELECT id, question, answer FROM faq WHERE is_active=1;` 再执行和向量化；主基线无需此阶段。员工控制台选择单文档导入。

## 4. 启动与逐项观察

准备完成后在根目录运行：

```powershell
$env:FASTAPI_PORT = '8100'
.\start.ps1
```

脚本固定前端 `127.0.0.1:5173`，强制 remote、`/api` 与同一后端代理目标；后端使用稳定进程，无自动 reload。修改源码后应等待任务完成并重启。Ctrl+C 清理该脚本启动的 API/Vite/可选挖掘进程，MySQL 保持运行。日志位于 `backend/.tmp/api.*.log` 和 `vite.*.log`。

独立启动可在 `backend` 窗口运行 ` .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8100`，另一个 `frontend` 窗口按第 2 节设代理后 `npm run dev`。长任务期间避免 reload。

建议逐项观察：

1. SQL 用户登录，查询本人两张订单与物流，核对来源归属。
2. 对唯一知识素材提问，打开引用正文及 Markdown 原文链接。
3. 预览售后政策，确认后提交；重复/冲突申请应显示受控业务结果。
4. 转人工、员工接单/回复/结单，用户历史同步；售后和工单在对应页面处理。
5. 员工进入 `/staff/rag`、`/staff/reviews`、`/staff/evals`、`/staff/topics`、`/staff/observability`，按真实可用性观察，不用空结果补造成功。

API health 检查进程响应。模型配置缺失会返回明确 SSE `error`；知识服务、登录、员工权限、分类与 Langfuse 连接按对应入口分别检查。

## 5. 页面与源码导航

| 功能 | 入口与主要文件 |
| --- | --- |
| 登录、身份恢复 | `/login`；`LoginPage.tsx → api/remote.ts → /api/auth/*` |
| 用户对话、引用与反馈 | `/app/:conversationId`；`UserWorkspace.tsx → sendMessageStream/submitFeedback → /api/conversations/*` |
| 人工队列 | `/staff`；`StaffWorkspace.tsx → /api/staff/*`，队列定时轮询 |
| 售后与工单 | `/app/service`、`/staff/service`；`ServicePages.tsx`，处理需显式提交 |
| 知识运营与评估 | `RagConsole.tsx`、`ReviewQueue.tsx`、`RagEvals.tsx → api/rag.ts` |
| 旁路主题分类 | `TopicConsole.tsx → api/topics.ts → /api/topics`；模型由服务端注册并主动选择，不修改在线路由 |
| 观测与用量 | `Observability.tsx → api/observability.ts → /api/observability`；员工只读，展示 Token，不展示金额 |

SSE 的 `delta` 是尚未核验的草稿，`final` 完整替换正文及引用，`done` 才结束；取消请求不回滚已提交的业务操作。协议、缓存/轮询竞争与开发排查详见[前端文档](../docs/前端.md)，观测统计边界见[可观测性](../docs/可观测性.md)，分类数据和训练见[主题分类器](../docs/主题分类器.md)。

## 6. 历史记录与验收范围

原文的 2026-09-30 记录描述过独立演示库/集合的订单物流、知识引用、退款确认、人工接管和越权拒绝代表场景；它未覆盖完整并发、多诉求及全部页面。原文 2026-10-08 记录描述普通用户主题页重定向、API 401/403 与一次授权 `0012` 迁移，员工实际分类和评测仍未完成。后续合成主题实验另见[主题分类器历史记录](../docs/主题分类器.md#历史记录与证据范围)。

