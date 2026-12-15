# Aiden 终端客服演示（`aiden_demo`）

`aiden_demo` 是独立的只读命令行订单客服演示程序，直接对接共享的 MySQL、Milvus、Embedding 与 OpenAI 兼容聊天模型服务。启动时固定单个顾客身份，支持查询本人订单、物流、售后、工单以及检索已授权的公开商品知识，并向标准错误流实时输出脱敏后的执行进度。

## 架构与数据流

```mermaid
graph TD
    CLI["__main__.py<br/>交互 / 管道输入与 Progress 进度输出"] --> Privacy["privacy.py<br/>隐私遮盖与单据临时别名映射"]
    Privacy --> Session["session.py<br/>SupportSession 会话编排与焦点管理"]
    Session --> Intent["intent.py<br/>结构化意图与最多 4 项诉求拆解"]
    Intent --> LLM["model.py<br/>ChatModel (JSON 模式)"]
    Session --> Orders["orders.py<br/>OrderTools (MySQL READ ONLY)"]
    Session --> Knowledge["knowledge.py<br/>KnowledgeTools (Milvus REST + MySQL 回表)"]
    Knowledge --> Emb["Embedding 服务 / Milvus v2"]
    Knowledge --> LLM
    Session --> Compose["槽位化答复生成与程序拼装引文"]
    Compose --> LLM
    Compose --> CLI
```

单轮提问的执行路径：

1. **输入脱敏与编号别名化**：`privacy.model_input()` 将原话中的订单号、售后单号、工单号替换为本轮临时别名（`《编号1》`、`《编号2》`），把真实单号留在本地映射表；邮箱、URL、密钥、UUID、手机号、长数字和带标签隐私信息替换为 `〈已隐去〉`。
2. **结构化意图识别**：`intent.recognize()` 将脱敏文本、最近至多 6 轮历史摘要和本地上下文标志交给模型，返回 1~4 项有序 `Request`。
3. **本地核对与工具调度**：`SupportSession` 结合 `_ground_order()` 与 `_dispatch()` 校验选择模式与引用槽位，只从本地映射表或已验证会话焦点还原真实业务编号，再调用只读数据库工具或懒加载的知识检索工具。
4. **槽位化生成与引文拼装**：`_compose()` 仅将存在工具事实或通过核验的知识证据按槽位编号发给模型生成正文，固定回复、续问提示与 `演示资料参考` 来源列表由程序确定性拼接。

## 模块代码逻辑

### 1. 终端入口与安全进度（[__main__.py](aiden_demo/__main__.py)、[settings.py](aiden_demo/settings.py)）

- 自动加载当前目录 `.env`（进程已有环境变量优先），并禁用第三方库日志，所有终端状态统一由 `Progress.emit()` 输出到 `stderr`。
- 支持 TTY 交互输入与标准输入管道两种运行方式；单轮输入上限 1500 字，输入 `/exit`、`/退出` 或 EOF 正常退出。
- 任意配置缺失或外部服务故障直接中断会话，仅在 `stderr` 输出当前阶段前缀与异常类名，不泄露底层响应、连接串或业务编号。
- `Settings` 在启动时校验 `DATABASE_URL` 与 `AIDEN_DEMO_CUSTOMER_ID`，知识检索客户端在首次命中知识诉求时按需初始化。

### 2. 隐私边界与编号隔离（[privacy.py](aiden_demo/privacy.py)）

| 函数 | 作用 |
| --- | --- |
| `model_input(text)` | 规范化 Unicode，识别带标签或标准前缀的单据号并替换为 `《编号N》`，返回脱敏文本和本地 `dict[int, Reference]` |
| `safe_text(text)` | 去除控制字符并遮盖邮箱、链接、Token、UUID、手机号、长数字与敏感键值对 |
| `historical_text(text)` | 将历史记录中的 `《编号N》` 替换为 `〈此前单据〉`，阻止旧编号作为本轮参数复用 |
| `knowledge_input(text)` | 剥离改写后知识问句中的临时别名与敏感占位符后再送检索 |
| `mask_record_ids(rows)` | 隐藏数据库记录中的 `order_no`、`request_no`、`ticket_no`，以 `序号`（`1..5`）供模型区分多条记录 |

### 3. 意图契约与会话状态（[intent.py](aiden_demo/intent.py)、[session.py](aiden_demo/session.py)）

- **7 类意图（`Goal`）**：`orders`（订单）、`logistics`（物流）、`after_sales`（售后进度）、`tickets`（工单进度）、`knowledge`（商品或规则知识）、`greeting`（问候）、`unsupported`（写操作、转人工、切换身份等不支持诉求）。
- **5 种目标选择模式（`mode`）**：
  - `list`：查询近期列表（最多 5 笔）。
  - `latest`：明确查最新一笔。
  - `option`：按刚列出的序号 `ordinal`（`1..5`）选择订单。
  - `context`：指代当前焦点（如“这单”“它的物流”）。
  - `explicit`：使用本轮原话中提取的临时别名槽位 `order_ref` / `request_ref` / `ticket_ref`。
- **内存上下文**：`SupportSession` 维护最近 6 轮脱敏历史（`deque(maxlen=6)`）、候选订单列表 `_options`、三类单据焦点（`_order_focus` / `_request_focus` / `_ticket_focus`）以及待续目标 `_pending`。无本轮明确编号时，`_ground_order()` 用正则辅助校对中文序数、指代词与列表问法。
- **多单物流引导**：查询物流且未锁定具体订单时，先查近期订单；若仅有 1 笔直接查包裹，多笔则展示待选列表并置 `_pending = "logistics"` 引导用户按序号续问。

### 4. 只读业务查询（[orders.py](aiden_demo/orders.py)）

`OrderTools` 初始化时绑定 1~36 字符的固定 `customer_id`，使用 SQLAlchemy `NullPool` 与 `hide_parameters=True`，每次查询在独立连接内显式开启 `START TRANSACTION READ ONLY`，并在 SQL `WHERE` 子句绑定 `customer_id`：

| 方法 | 查询表与行为 |
| --- | --- |
| `orders(order_no=None)` | 查 `orders` 与 `order_items` 商品总件数，按 `ordered_at DESC` 返回指定单或最近 5 笔 |
| `logistics(order_no)` | 关联 `orders`、`shipments`、`tracking_events`，区分“未找到订单”与“订单暂无包裹” |
| `after_sales(order_no=None, request_no=None)` | 关联 `after_sale_requests` 与 `orders`，返回匹配或最近 5 条售后申请进度 |
| `tickets(ticket_no=None)` | 查 `tickets`，返回匹配或最近 5 条工单进度 |

### 5. 知识检索与逐字原文核验（[knowledge.py](aiden_demo/knowledge.py)）

`KnowledgeTools` 直接通过 `httpx` 调用 Milvus v2 REST 接口（不依赖 pymilvus）并回表校验 MySQL 原文：

1. **集合结构校验**：每次召回前调用 `/v2/vectordb/collections/describe` 核对 `chunk_id` 主键、`source_type`、`source_id`、原生 BM25 `sparse_embedding` 及混合模式下的向量维度。
2. **公开清单过滤与召回**：强制按 `public_sources`（相对 Markdown 路径白名单，拒绝 `README.md` 与路径穿越）构造过滤表达式，支持两种策略：
   - `hybrid`（默认）：用模板 `分类：用户提问\n问题：<query>\n答案：` 请求 `/embeddings` 校验维度后，调用 `/v2/vectordb/entities/hybrid_search` 融合 Dense（COSINE）与 BM25，经 Milvus RRF（`k=60`）取至多 40 条候选。
   - `bm25`：跳过 Embedding 服务，调用 `/v2/vectordb/entities/search` 仅用中文稀疏索引召回。
3. **MySQL 权威回表**：查询 `knowledge_chunks` 中 `source_type='markdown'`、`source_id IN public_sources`、`vector_status='vectorized'` 且 `vector_id = id` 的有效记录，保留排序取前 8 条生成 `[1]..[8]` 候选。
4. **逐字摘录核验**：`check_evidence()` 要求模型输出 `relevant`、`sufficient` 和 `quotes[{citation, quote}]`；`_validate_review()` 严格校验每条 `quote` 必须作为连续逐字子串存在于对应候选正文且编号不重复，未通过则拒答。

### 6. 模型客户端（[model.py](aiden_demo/model.py)）

`ChatModel` 封装 `openai.OpenAI`（超时 35 秒、`max_retries=0`），通过 `ask_json(instruction, data)` 将系统指令与 JSON 业务数据隔离，强制 `response_format={"type": "json_object"}` 并校验 `finish_reason == "stop"`；按 `OPENAI_THINKING_MODE`（`""` / `"enabled"` / `"disabled"`）透传 `extra_body`。

## 配置与运行

### 环境要求

- Windows x64、CPython 3.12、`uv` 与本地离线依赖缓存（按 [uv.lock](uv.lock) 与 [pyproject.toml](pyproject.toml) 离线同步）。

### 环境变量

复制 [.env.example](.env.example) 为 `.env` 并填写实际配置：

| 变量 | 必填条件 | 说明 |
| --- | --- | --- |
| `DATABASE_URL` | 必填 | MySQL 只读连接串（`mysql+pymysql://...`） |
| `AIDEN_DEMO_CUSTOMER_ID` | 必填 | 固定演示顾客 ID（1–36 字符） |
| `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY` | 必填 | OpenAI 兼容聊天模型配置 |
| `OPENAI_THINKING_MODE` | 可选 | `enabled`、`disabled` 或留空 |
| `AIDEN_DEMO_KNOWLEDGE_DATABASE_URL` | 可选 | 知识库 MySQL 连接串，留空复用 `DATABASE_URL` |
| `MILVUS_URI`、`MILVUS_TOKEN`、`MILVUS_KNOWLEDGE_COLLECTION` | 问知识时必填 | Milvus REST 地址、令牌及集合名 |
| `AIDEN_DEMO_PUBLIC_KNOWLEDGE` | 问知识时必填 | 逗号分隔的公开 Markdown 相对路径，默认 `商品FAQ.md` |
| `AIDEN_DEMO_KNOWLEDGE_STRATEGY` | 可选 | `hybrid`（默认）或 `bm25` |
| `EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`EMBEDDING_DIMENSION`、`EMBEDDING_API_KEY` | `hybrid` 策略必填 | 向量服务配置，须与目标 Milvus 集合一致 |

### 运行与测试

在 `demo/` 目录下执行：

```powershell
# 启动交互式客服终端
uv run aiden_demo

# 运行本地单元测试
uv run python -m unittest discover -s tests
```

启动后可连续提问验证上下文与多诉求能力，例如：“我最近买了什么？” → “第二单发货了吗？” → “那单现在到哪了？”。输入 `/exit` 结束会话。
