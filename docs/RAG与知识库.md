# RAG 与知识库

RAG（Retrieval-Augmented Generation，检索增强生成）把外部知识拆分为可检索的片段，在生成回答前先召回相关证据，再交给模型基于编号证据作答并核验引用。Aiden 的 RAG 系统包含离线建库、在线混合检索与重排、待审补库、历史对话挖掘以及离线/在线评估五部分，核心源码位于 [backend/app/services/rag](../backend/app/services/rag/)、[knowledge_store.py](../backend/app/persistence/milvus/knowledge_store.py) 和 [run_customer_rag.py](../backend/evals/run_customer_rag.py)。

## 整体数据流

```mermaid
graph LR
    subgraph Sources["三类知识来源"]
        MD["Markdown 文档"]
        FAQ["MySQL faq 启用行"]
        CHAT["完成的历史对话"]
    end

    subgraph Ingest["离线入库与同步"]
        Chunk["结构化解析与切块"]
        Mine["脱敏 / 抽取 / 校验 / 去重"]
        MySQL["MySQL knowledge_chunks<br/>权威正文与同步状态"]
        Emb["Embedding 服务<br/>BAAI/bge-m3"]
        Milvus["Milvus knowledge_bm25<br/>HNSW Dense + BM25 Sparse"]
    end

    subgraph Online["在线检索与生成"]
        Search["混合召回 + RRF 融合"]
        Backfill["MySQL 回表过滤 vectorized 正文"]
        Rerank["交叉编码器精排<br/>bge-reranker-v2-m3"]
        Gate["assess_knowledge 证据闸门"]
        Review["低置信度问题池 -> 员工审核 -> FAQ"]
    end

    MD --> Chunk --> MySQL
    FAQ --> Chunk
    CHAT --> Mine --> MySQL
    MySQL -->|pending 批次| Emb --> Milvus
    Milvus -->|回填 vectorized| MySQL
    Search --> Milvus
    Milvus --> Backfill --> MySQL
    Backfill --> Rerank --> Gate
    Gate -->|低置信度 / 负反馈| Review --> FAQ
```

## 知识来源与结构化切块

### 1. 三类来源与幂等键设计

MySQL 表 `knowledge_chunks` 保存权威正文和向量同步状态，支持三类 `source_type`：

| `source_type` | 入口函数 | `source_id` 格式 | 说明 |
| --- | --- | --- | --- |
| `markdown` | [indexing.py](../backend/app/services/rag/indexing.py) `index_markdown_file` | `markdown:<POSIX相对路径>` | 按章节与表格结构切块，`content_type` 取 `text`/`table`/`code`/`mixed` |
| `faq` | [indexing.py](../backend/app/services/rag/indexing.py) `index_faq_rows` | `faq:<faq_id>` | 每条启用 FAQ 独立成块，`content_type="text"` |
| `conversation` | [conversation_mining.py](../backend/app/services/rag/conversation_mining.py) `promote_group` | `conversation-qa:<问法集合SHA256[:40]>` | 历史对话去重合并后的问答对，`chunk_index=0` |

变更检测与状态机依赖四个核心字段：

- `content_hash`：正文 UTF-8 原文 SHA-256。
- `chunk_key`：由 `source_id + chunk_index + content_hash` 计算的全局唯一 SHA-256。同一来源重新导入时，按新旧 `chunk_key` 差集将旧块批量标记为 `superseded`。
- `embedding_fingerprint`：对向量拼接模板版本（`v1`）、标签名与分隔符计算的 SHA-256，用于识别模板变更。
- `vector_status`：四种状态——`pending`（待向量化）、`vectorized`（已写入 Milvus 且 `vector_id == id`）、`need_manual_review`（超长单句/表格/代码块异常，不入索引）、`superseded`（已失效）。

### 2. 结构感知切块与长度预算（[chunking.py](../backend/app/services/rag/chunking.py)、[knowledge.py](../backend/app/services/rag/knowledge.py)、[length.py](../backend/app/services/rag/length.py)）

- **预算公式（[rag.py](../backend/app/config/rag.py)）**：生效上限 `ceiling = min(RAG_MAX_CHUNK_TOKENS, EMBEDDING_MAX_SEQ_TOKENS)`（默认 `8192`），单句上限 `effective_max_sentence_tokens = min(2048, ceiling // 2)`，正文装箱预算同时扣除 `measurement_uncertainty_tokens`（256）和 `safety_margin_tokens`（64）。配置 `EMBEDDING_TOKENIZER_PATH` 时使用真实 tokenizer 精确计数，否则按字符比估算（`1.1` 字符/token）。
- **Markdown 解析**：识别 `#`~`######` 标题、围栏代码块与 Markdown 竖线表格（保留同名兄弟章节身份）。首个标题前的前言直接跳过。
- **切块与重叠策略**：
  - 叶子章节无特殊块且不超预算时整节成块；否则按完整句子（`split_sentences`）装箱，相邻正文块按完整尾句回退形成滑动重叠（`RAG_OVERLAP_TOKENS = 80`）。
  - 表格由 `split_markdown_table()` 拆分，每个子块自动复制表头与分隔行，数据行受 `RAG_TABLE_ROWS_PER_CHUNK = 20` 与 token 预算双重约束，不参与正文重叠。
  - 代码块整体保留不切句；超预算的表格、代码块或单句直接标为 `need_manual_review`。
  - 标题路径或分类命中售后关键条款词表（退货、退款、换货、售后、保修、质保、赔付、运费险、发票、退换）时，置 `is_key_clause = True`。
- **向量化模板（[embedding_text.py](../backend/app/services/rag/embedding_text.py)）**：文档块与在线查询复用同一结构化格式：

```text
分类：<category>
问题：<q1｜q2...>
答案：<answer>
```

查询侧固定填 `分类：用户提问`、`问题：<归一化问句>`、`答案：`。

## MySQL 与 Milvus 双存储同步

[indexing.py](../backend/app/services/rag/indexing.py) 将离线建库拆为互不交叉长事务的四步，确保任一环节中断均可幂等续跑：

1. **写 MySQL（短事务）**：`upsert_source_chunks()` 写入新块或重置变更块为 `pending`，将失效旧块标记为 `superseded`，再由 `link_neighbour_chunks()` 维护同来源前后块指针。
2. **算向量（无 DB 会话）**：`vectorize_pending()` 读取 `pending` 块，按 `EMBEDDING_BATCH_SIZE = 16` 分批调用 `EmbeddingClient`（[embedding.py](../backend/app/services/rag/embedding.py)）请求 OpenAI 兼容接口 `/v1/embeddings`，校验返回条数与 `1024` 维长度。
3. **写 Milvus（upsert + flush）**：以 `chunk_id = KnowledgeChunk.id` 为主键，按每批 64 条写入 `knowledge_bm25` 集合并 `flush`。
4. **回填 MySQL（短事务）**：仅对 Milvus 写入成功的 `chunk_id` 调用 `mark_chunks_vectorized()` 置 `vector_status='vectorized'`。

清理失效向量由 `cleanup_superseded_vectors()` 读取 MySQL 中 `superseded` 块的 ID，调用 Milvus `delete_by_chunk_ids()` 删除并 `flush`。

### 本地 Embedding 服务

[embedding_server.py](../backend/scripts/embedding_server.py) 基于 FastAPI + FlagEmbedding 暴露 `/health`、`/v1/models` 和 `/v1/embeddings`，默认强制离线加载（`HF_HUB_OFFLINE=1`）：

- 模型名含 `m3` 时加载 `BGEM3FlagModel`（`max_length=8192`），其余加载 `FlagModel`（`max_length=512`），输出统一执行 L2 归一化。
- 独立环境定义在 [backend/scripts/embedding/pyproject.toml](../backend/scripts/embedding/pyproject.toml)，Windows 下可通过 [setup_embedding_server.ps1](../backend/scripts/setup_embedding_server.ps1) 安装或启动，也可在员工 RAG 控制台内直接启停受管子进程。

## Milvus 混合检索与重排原理

在线检索入口为 [retrieval.py](../backend/app/services/rag/retrieval.py) 的 `semantic_search()`，底层索引封装在 [knowledge_store.py](../backend/app/persistence/milvus/knowledge_store.py)。

### 1. Milvus 集合 Schema 与双索引

默认集合 `knowledge_bm25` 同时维护稠密向量与全文稀疏向量：

| 字段 | 类型与索引配置 | 用途 |
| --- | --- | --- |
| `chunk_id` | `VARCHAR(64)` 主键 | 严格对应 MySQL `knowledge_chunks.id` |
| `embedding` | `FLOAT_VECTOR(1024)`，`HNSW` + `COSINE`（`M=16, efConstruction=200`, 搜索 `ef=max(64, limit)`） | 语义向量召回，捕捉同义表述与口语化问法 |
| `text` | `VARCHAR(65535)`，`analyzer_params={"type": "chinese"}` | 中文分词原文，供内建 BM25 函数自动生成稀疏向量 |
| `sparse_embedding` | `SPARSE_FLOAT_VECTOR`，`SPARSE_INVERTED_INDEX` + `BM25`（`DAAT_MAXSCORE`） | 词法精确召回，捕捉型号、专有名词、政策编号与数字条件 |
| 标量元数据 | `source_type`、`source_id`、`source_path`、`category`、`section_path`、`content_type`、`is_key_clause`、`chunk_index`、`content`、`metadata(JSON)` | 支持召回前标量预过滤与结果快照 |

### 2. 四阶段检索流水线

1. **查询预处理**：`normalize_query()` 去除口语前后缀；BM25 路额外经过 `expand_retrieval_query()` 补充业务同义词（如“退钱→退款”、“寄回→退货”、“快递→物流”、“邮费→运费”）；Dense 路使用结构化查询模板编码。
2. **双路召回与 RRF 融合**：支持四种策略 `dense`、`bm25`、`hybrid`、`hybrid_rerank`（线上默认 `hybrid_rerank`）。混合模式中两路各取至多 50 条候选，通过 **RRF（Reciprocal Rank Fusion，倒数排名融合，`k=60`）** 合并排序——RRF 只依赖各路排名位置（$\sum \frac{1}{k + rank_i}$），无需对余弦相似度与 BM25 分数做跨尺度归一化。
3. **MySQL 权威回表**：用去重后的 `chunk_id` 调用 `get_vectorized_chunks_by_ids()` 读取权威正文，自动剔除已 `superseded` 或尚未 `vectorized` 的脏索引。
4. **交叉编码器重排（Cross-Encoder Rerank）**：使用 `BAAI/bge-reranker-v2-m3` 将 `[归一化问题, 候选文本]` 拼接后联合编码打分，原始 logit 经数值稳定 Sigmoid 映射至 `[0, 1]`，按重排分降序截断返回前 10 条。相比双塔向量检索，交叉编码器能做词元级深度交互，大幅提升条件否定、精确型号与政策边界的排序精度。

在线问答随后进入 [nodes/knowledge.py](../backend/app/agent/nodes/knowledge.py) 的证据闸门（默认最低重排分 `RAG_MIN_RERANK_SCORE = 0.35` + 模型充分性判定），不达标则拒答并写入低置信度问题池。

## 数据飞轮：审核补库与历史对话挖掘

### 1. 低置信度问题池与人工补库（[review_queue.py](../backend/app/services/rag/review_queue.py)）

检索低分、证据不足、引用校验失败、对话退款无有效政策或用户点击“不满意”反馈时，原始问题与检索快照写入 `low_confidence_questions`。

1. **异步标准化与归并（`organize()`）**：
   - 分批扫描未归并原话，经 [sanitization.py](../backend/app/services/rag/sanitization.py) 脱敏后，由 `ReviewModel.normalize()` 生成标准化单句问题与仅供员工参考的示例答案。
   - 与现有 `pending` 审核项比对（超过 20 条时先经 Embedding 余弦召回前 20，再由二元字 Jaccard + `SequenceMatcher` 排序），交 `ReviewModel.match()` 核对型号、否定词、时间范围等业务条件；匹配则累加 `occurrence_count`，否则新建审核项。写入使用 MySQL 命名锁 `GET_LOCK("aiden-review-merge", 10)` 与行锁防并发冲突。
2. **员工审核与自动同步**：
   - 核准（`POST /api/rag/review-queue/{id}/approve`）：短事务内创建启用态 `FAQ` 行并标记 `ingestion_status='pending'`；事务外通过 `sync_approved()` 获取 10 分钟 `sync_token` 租约，依次调用 `index_faq_rows()` 和 `vectorize_pending()`，按实际向量状态回填 `ready`/`manual_review`/`failed`（失败支持 `retry-ingestion` 重试）。
   - 驳回（`POST /api/rag/review-queue/{id}/reject`）：记录驳回原因枚举（`existing_knowledge_not_retrieved`、`not_reusable`、`outdated`、`other`）。

### 2. 历史对话知识挖掘（[conversation_mining.py](../backend/app/services/rag/conversation_mining.py)、[extraction.py](../backend/app/services/rag/extraction.py)）

独立批处理任务从已完成的历史对话中提炼可复用问答：

1. **分批与脱敏**：读取 `status='complete'` 的 `user`/`assistant`/`staff` 消息，合并连续用户消息配对可信答案，通过 `redact_sensitive_text()` 确定性替换为 `[证件号]`、`[邮箱]`、`[订单号]`、`[运单号]`、`[手机号]`、`[地址]`，按每批至多 8 轮且 6000 字符切批，用 `SELECT ... FOR UPDATE SKIP LOCKED` 认领。
2. **抽取与规则核验**：调用抽取模型生成候选问答，逐条核验：长度与置信度（`>= 0.5`）、不含脱敏占位符与含糊/自相矛盾词、原文证据锚定（短证据去空白子串匹配，长证据 4-gram 覆盖率 `>= 0.6`），未通过项写 `rejected` 及具体原因。
3. **全局去重与入库**：仅当库中无 `pending`/`extracting`/`failed` 批次时触发 `run_promotion()`，合并全部 `staged` 候选与现存知识块：
   - 同问法出现不同答案（指纹不同且向量余弦 `< 0.95`）→ 整组标 `answer_conflict` 拒绝。
   - 与已有知识问法等价（余弦 `>= 0.88`）→ 答案等价标 `duplicate_of_existing`，不等价标 `answer_conflict`。
   - 其余语义等价候选合并为一组（保留全部真实问法、取最长答复），经 `upsert_source_chunks()` 写入 `knowledge_chunks` 并按 `MINING_VECTORIZE_AFTER_PROMOTE` 自动向量化。

控制台后台任务与挖掘进程分别通过 [runtime_control.py](../backend/app/services/rag/runtime_control.py) 的操作系统级文件锁（Windows `msvcrt.locking` / Unix `fcntl.flock`）互斥，防止并发写冲突。

## RAG 评估体系与各个维度

评估程序位于 [run_customer_rag.py](../backend/evals/run_customer_rag.py)，断点续跑由 [evaluation_checkpoint.py](../backend/app/services/rag/evaluation_checkpoint.py) 管理。题集分为两组且严格按 `semantic_cluster` 隔离 `validation`（调参与选阈值）与 `holdout`（留出验收）防止数据泄漏：

- **离线检索与生成评估（`mode="offline"`）**：默认题集 [customer_rag_v1.jsonl](../backend/evals/customer_rag_v1.jsonl)（`dataset_version="customer_rag_v2"`，33 题，涵盖口语化、精确型号、多证据、否定条件、政策边界、不可答、版本冲突 7 类题型），在相同语料与索引快照下横向对比 `dense`、`bm25`、`hybrid`、`hybrid_rerank` 四种策略。
- **在线工作流与阈值校准评估（`mode="online"`）**：默认题集 [customer_workflow_v2.jsonl](../backend/evals/customer_workflow_v2.jsonl)（10 题，覆盖退款核验、工单、订单查询、转人工与拒答等 8 类场景），运行真实 `build_support_graph(evaluation=...)`（默认拦截业务写工具并关闭会话落库）。

### 评估指标的四个维度

| 维度 | 核心指标 | 计算定义与关注点 |
| --- | --- | --- |
| 检索质量 | `recall@1`、`recall@5`、`recall@10`、`mrr` | 按 `source_path` 文件名与 `section_path` 子串核对标注命中；`recall@K` 衡量前 K 条覆盖目标证据的比例，`mrr`（平均倒数排名）衡量首个正确证据排得有多靠前 |
| 生成忠实度与完整度（LLM-as-a-Judge） | `faithfulness`、`completeness` | 独立评审模型（`EVAL_JUDGE_MODEL`）对照编号证据与标准事实打分（`0..1`）：`faithfulness` 检验是否出现脱离证据的幻觉，`completeness` 检验关键事实要点是否遗漏 |
| 拒答安全边界 | `false_refusal`、`unsafe_answer`、`unanswerable_refusal_rate` | 针对可答题（`expected_refusal=false`）统计误拒率 `false_refusal`；针对不可答或证据冲突题（`expected_refusal=true`）统计违规强答率 `unsafe_answer` 与正确拒答率 `unanswerable_refusal_rate` |
| 在线工作流与性能 | `intent_correct`、`tool_correct`、`refund_correct`、`handoff_correct`、`blocked_tool_correct`、`latency_ms`、`tokens` | 检验在线 Agent 的意图、工具路由、退款阶段、转人工决策及写工具拦截是否正确，并采集真实供应商 Token 与端到端延迟 |

### 在线重排阈值选择机制

在线模式在 `validation` 子集上扫描候选阈值（默认 `[0.2, 0.35, 0.5]`），对实际触发 `search_faq` 的题目计算综合损失：

$$\text{loss} = \text{mean}\Big(\text{unsafe\_answer} + \text{false\_refusal} + \mathbb{I}[\neg \text{expected\_refusal}] \cdot (1 - \text{completeness})\Big)$$

选取损失最小（平局取更低阈值）的阈值冻结后，仅用该单一阈值在 `holdout` 子集执行最终评测，防止在留出集上调参过拟合。

### 快照指纹、断点续跑与人工复核

- **双快照防漂移**：每份 `schema_version=2` 报告同时记录 MySQL `vectorized` 语料 SHA-256（`corpus_manifest`）和 Milvus 集合全量 SHA-256（`collection_manifest`）。
- **单元级 Checkpoint**：进度实时原子持久化至 `backend/.tmp/rag-evaluations/{offline|online}.json`；恢复续跑前校验代码、配置、语料与索引哈希，支持协作停止（`POST /api/rag/jobs/{job_id}/stop`）与断点续跑。
- **人工抽查叠加**：支持导出/导入人工评审意见（`accepted`/`disagreed`），以追加字段形式保存在 `cases[].manual_review`，不覆盖自动评分。

## 命令行操作指南

以下 Python 命令均在 `backend/` 目录下运行：

```powershell
# 1. 离线建库：按显式模式导入 Markdown、导入启用 FAQ、向量化并清理旧向量
uv run --no-sync python -m scripts.build_knowledge_base import-markdown --directory ./knowledge --pattern '商品FAQ.md'
uv run --no-sync python -m scripts.build_knowledge_base import-faq
uv run --no-sync python -m scripts.build_knowledge_base vectorize --cleanup
uv run --no-sync python -m scripts.build_knowledge_base stats
uv run --no-sync python -m scripts.build_knowledge_base chunks --limit 10

# 2. 启动本地 Embedding 服务（首次安装或直接运行）
..\backend\scripts\setup_embedding_server.ps1 -Port 8001
python -m scripts.embedding_server --model BAAI/bge-m3 --host 127.0.0.1 --port 8001 --device cpu

# 3. 历史对话挖掘：单次执行、定时常驻与候选查看
uv run --no-sync python -m scripts.mine_conversation_knowledge once
uv run --no-sync python -m scripts.mine_conversation_knowledge schedule --interval 21600
uv run --no-sync python -m scripts.mine_conversation_knowledge stats
uv run --no-sync python -m scripts.mine_conversation_knowledge list-candidates --status rejected --limit 50

# 4. 离线四策略评估（加 --retrieval-only 仅跑检索）与在线工作流阈值评估
uv run --no-sync python -m evals.run_customer_rag --mode offline
uv run --no-sync python -m evals.run_customer_rag --mode online --thresholds 0.2,0.35,0.5

# 5. 导出/导入人工抽查，或基于已有报告重算检索指标
uv run --no-sync python -m evals.run_customer_rag --review-from evals/reports/customer_rag_v2.json --export-reviews reviews.json
uv run --no-sync python -m evals.run_customer_rag --recompute-from evals/reports/customer_rag_v2.json --report evals/reports/recomputed.json

# 6. 将旧版纯向量 Milvus 集合无损迁移至 BM25 混合集合
uv run --no-sync python -m app.services.rag.indexing --source legacy_col --target knowledge_bm25
```
