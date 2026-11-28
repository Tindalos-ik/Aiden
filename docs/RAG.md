# RAG：建库、检索与知识维护

## 阅读入口与实现位置

RAG（Retrieval-Augmented Generation）在回答前检索外部知识，再把证据交给生成模型。学习时先分清原文、知识块、检索索引、候选和最终回答：相似度解决相关性，型号、金额和适用条件由后续证据检查处理。

| 阅读目标 | 章节与源码 |
| --- | --- |
| 理解基础概念 | 本文建库和在线链路；[Milvus](Milvus.md) 的向量、BM25、RRF 与精排 |
| 跟踪一次知识查询 | `services/tools/customer.py::search_faq` → `services/rag/retrieval.py::semantic_search` → `persistence/milvus/knowledge_store.py` → `persistence/mysql/knowledge.py::get_vectorized_chunks_by_ids` |
| 跟踪一次知识更新 | `scripts/build_knowledge_base.py` → `services/rag/indexing.py` → MySQL → embedding → Milvus → MySQL 状态回填 |
| 学习质量维护 | 本文历史挖掘、人工审核、评估；[数据飞轮](数据飞轮.md)、[评估说明](评估说明.md) |

以上路径均相对 `backend/app/`，脚本相对 `backend/`。在线图的上下文、工具和 SSE 细节见 [Agent 实现详解](Agent实现详解.md)；框架学习见 [技术学习路线](技术学习路线.md)、[LangChain](LangChain.md)、[LangGraph](LangGraph.md) 和 [FastAPI](FastAPI.md)。协作规范使用仓库 `AGENTS.md`。[Aiden.md](Aiden.md) 含目标设计，具体能力须与现有源码区分。

## 知识来源与可信边界

```mermaid
graph TD
    MD["确认清单中的 Markdown"] --> PARSE["章节解析和结构切块"]
    FAQ["启用的 FAQ"] --> PARSE
    CHAT["完成的历史对话"] --> MINE["脱敏、抽取、校验和全局去重"]
    MINE --> MYSQL["MySQL knowledge_chunks"]
    PARSE --> MYSQL
    REVIEW["问题池经员工核准答案"] --> FAQ
    MYSQL --> EMB["按保存的 embedding_text 编码"]
    EMB --> VECTOR["Milvus dense 和 BM25 索引"]
    VECTOR --> READ["候选 ID 回 MySQL 取正文"]
    READ --> ANSWER["精排、证据检查和引用回答"]
```

- MySQL 保存知识正文、真实问法、来源、章节和向量状态；Milvus 保存检索索引及正文副本。在线回答读取 MySQL 正文。
- 回表只接受仍存在且 `vector_status=vectorized` 的块。这个检查没有额外核验原 FAQ 是否仍启用、文件是否仍有效或商家政策是否获授权。
- `backend/knowledge/` 是演示素材目录。当前 remote 演示 Markdown 清单仅含 `商品FAQ.md`；其内容也须与正式商家政策区分。目录内其他示例可能冲突，禁止直接全量导入。
- Markdown、FAQ、挖掘知识与退款所需的现行 `policies` 分开维护。售后授权及员工审核另走业务流程，外部支付到账需支付系统确认。

## 离线建库

### 入口、调用链和副作用

[`build_knowledge_base.py`](../backend/scripts/build_knowledge_base.py) 提供两阶段处理：导入只写 MySQL，向量化随后统一扫描 pending。Markdown 入口为 `index_markdown_file()`：`parse_markdown_document()` → `build_document_chunks()` / `chunk_section()` → `upsert_source_chunks()` → `link_neighbour_chunks()`。FAQ 入口为 `index_faq_rows()`，每条 FAQ 独立成来源。

在 `backend/` 运行下面命令前，先配置连接并核对目标库、集合及文件清单。代码会加载本地环境，文档不包含真实凭据。

```powershell
# 写 MySQL：精确导入当前演示清单。
uv run --no-sync python -m scripts.build_knowledge_base import-markdown --directory ./knowledge --pattern '商品FAQ.md'
# 可选写 MySQL：先审阅 active FAQ；未给 limit 时导入所有启用行。
uv run --no-sync python -m scripts.build_knowledge_base import-faq
# 调 embedding、写 Milvus、回填 MySQL；处理目标库全部 pending。
uv run --no-sync python -m scripts.build_knowledge_base vectorize
# 只读查看状态与块。
uv run --no-sync python -m scripts.build_knowledge_base stats
uv run --no-sync python -m scripts.build_knowledge_base scan-pending --limit 20
uv run --no-sync python -m scripts.build_knowledge_base chunks --limit 5
# 删除 Milvus 中由 MySQL superseded 记录定位的旧向量。
uv run --no-sync python -m scripts.build_knowledge_base cleanup-vectors
# 补向量后执行同样的清理。
uv run --no-sync python -m scripts.build_knowledge_base vectorize --cleanup
```

CLI 没有 `--file`；精确文件名使用 `--pattern`。默认匹配为 `**/*.md`，会连知识目录 README 一起导入；当前演示不要省略该参数，也不要点控制台 `import-markdown-all`。

`scan-pending` 发现 pending 返回 1，空结果返回 0。`vectorize` 根据本次 scanned/vectorized 是否相等返回 0 或 1，使用 `--limit` 时退出码 0 不证明整个库没有剩余 pending。错误一般返回 2，键盘中断返回 130；状态判断还要查看输出与 MySQL，重复执行写命令依然有写入和模型费用。

### 知识块的数据约束

[`mysql/knowledge.py`](../backend/app/persistence/mysql/knowledge.py) 保存 `knowledge_chunks`，核心字段如下。

| 字段组 | 含义 |
| --- | --- |
| `id`、`chunk_key`、`content_hash` | 稳定块 ID、来源/序号/正文哈希组成的幂等键、内容变更判断 |
| `source_type/source_id/source_path/source_title` | 来源类型、稳定来源标识、相对文件路径及标题 |
| `chunk_index`、`prev_chunk_id/next_chunk_id` | 来源内顺序和相邻块 |
| `category/questions/answer` | 分类、问法列表、权威正文 |
| `embedding_text/embedding_fingerprint` | 实际编码文本及模板指纹 |
| `section_path/content_type/is_key_clause` | 章节、正文类型、关键条款标记 |
| `vector_status/vector_id` | 同步状态及已回填的向量 ID |

Markdown 来源为 `markdown:<相对路径>`，FAQ 为 `faq:<行 ID>`，挖掘知识为 `conversation-qa:<规范化问法集合哈希>`。同一来源重新导入时，以本次块键集合与旧集合的差集标记 `superseded`，无需用创建时间推断旧块。内容变化会产生新块键；内容和模板未变的块保持状态，需重编码的块进入 pending。

向量文本由 [`embedding_text.py`](../backend/app/services/rag/embedding_text.py) 单点定义：

```text
分类：<category>
问题：<问法一>｜<问法二>
答案：<answer>
```

空问法省略整行。章节路径、内容类型、关键条款和邻接指针仅作元数据，不直接加入模板。FAQ 使用真实问题；Markdown 使用当前章节标题作为问法，上级标题路径作为分类，根章节回用文档标题。`is_key_clause` 根据退货、退款、换货、售后、保修等标题关键词标记，可用于精确过滤，当前默认排序不额外给它加权。

在线 query 同样调用模板函数，固定分类为“用户提问”、问题为归一化问题、答案留空。模板指纹只描述字段标签、顺序、分隔符及模板版本，**没有记录 embedding 模型身份**。更换模型不能只依赖内容幂等检查触发重编码。

### 结构切块与预算

[`knowledge.py`](../backend/app/services/rag/knowledge.py) 解析 Markdown 标题、直属正文、表格和代码围栏；缺少标题的文档导入报错，同名标题保留为独立章节。图片内容不进入索引。

[`chunking.py::chunk_section`](../backend/app/services/rag/chunking.py) 的处理规则：

1. 先处理章节直属内容，再递归处理子章节；达到标题深度配置后仍保留子章节。
2. 正文按完整句子装箱。`length.py::split_sentences` 先处理硬换行、中文句末标点，再用受限规则识别西文句点，尽量保留小数及缩写。
3. 每次加入句子都计量拼接后的实际文本。重叠只取上一块新增内容尾部的完整句子，同时满足重叠预算和下一块预算；容纳不了就省略重叠，不输出只有重叠的块。
4. 表格按行拆分，每块复制表头及分隔行，同时受行数和 token 预算约束；表格独立成块，不参与正文重叠。
5. 单句、单行加表头、表头或代码块过长时原样保留并标为 `need_manual_review`，等待人工拆分，不静默截断。这些块只进 MySQL。

长度计量由 [`length.py`](../backend/app/services/rag/length.py) 提供。设置本地 `EMBEDDING_TOKENIZER_PATH` 且安装 `tokenizers` 时精确分词；缺少时使用字符估算。`RAG_REQUIRE_EXACT_TOKENIZER=true` 会在无法精确计量时失败。tokenizer 应匹配实际 embedding 模型。

[`RagSettings`](../backend/app/config/rag.py) 按下式计算预算，其中各结果至少为 1：

- 生效单块上限：`min(RAG_MAX_CHUNK_TOKENS, EMBEDDING_MAX_SEQ_TOKENS)`。
- 生效单句上限：`min(RAG_MAX_SENTENCE_TOKENS, 生效单块上限 // 2)`。
- 正文预算：`min(单块上限 - 计量不确定度 - 安全余量, 单块上限 - 生效单句上限)`。

保持默认余量 256+64 时，512 上限模型对应单句 256、正文 192；8192 上限模型对应单句 2048、正文 6144。切块预算针对正文，最终 embedding 还包含分类与问法标签；部署时一并核对实际 `embedding_text` 和服务编码长度。

| 配置 | 默认值 | 作用 |
| --- | --- | --- |
| `RAG_KNOWLEDGE_DIR` | `knowledge` | 相对 `backend/` 解析 |
| `RAG_MAX_CHUNK_TOKENS` / `RAG_MAX_SENTENCE_TOKENS` | 8192 / 2048 | 单块和单句配置上限 |
| `RAG_OVERLAP_TOKENS` | 80 | 正文完整句重叠预算 |
| `RAG_MEASUREMENT_UNCERTAINTY_TOKENS` / `RAG_SAFETY_MARGIN_TOKENS` | 256 / 64 | 计量余量 |
| `RAG_MAX_HEADING_DEPTH` / `RAG_TABLE_ROWS_PER_CHUNK` | 6 / 20 | 标题处理深度和表格行数 |
| `RAG_ESTIMATOR_CHARS_PER_TOKEN` | 1.1 | 字符估算比例 |
| `RAG_REQUIRE_EXACT_TOKENIZER` | false | 强制精确分词 |

写知识文档时，一个章节集中解释一个问题，标题保留业务实体和条件；表格使用标准 Markdown 表头；不要把关键限制只放进图片或无标点长段。

### 向量状态、重跑和模型切换

| 状态 | 含义与处理 |
| --- | --- |
| `pending` | 等待编码和写索引 |
| `vectorized` | 写索引成功后已回填；在线回表可接受 |
| `need_manual_review` | 无法安全编码，人工修正文档或 FAQ 后重新导入 |
| `superseded` | 该来源旧块已失效，另清理旧向量 |

`indexing.vectorize_pending()` 先短事务读取 pending，关闭 Session 后编码，再向 Milvus upsert，最后短事务 `mark_chunks_vectorized()`。Milvus 主键 `chunk_id` 与 MySQL 块 ID 相同，回填 `vector_id` 也使用该 ID。两库没有共同事务；Milvus 成功后、MySQL 回填前中断，会留下暂时不一致，重跑同主键可覆盖。在线过滤 pending 限制这个窗口影响。

`cleanup_superseded_vectors()` 只知道 MySQL 中留存的作废记录；清空 MySQL 后无法据此发现全部孤儿向量。不要靠清空表进行重建。物理版本统计也不能证明逻辑重复，见 [Milvus 运维](Milvus.md#只读核对与故障排查)。

更换 embedding 模型时，核对模型名、真实维度、序列上限、tokenizer 和归一化方式。即使维度相同也需要重编码；只改集合名后执行 `vectorize` 不会搬运既有 vectorized 块。`indexing.reindex_vectorized()` 可向目标集合重新编码已向量化块，随后补 pending；同模型旧 schema 迁移使用 `migrate_legacy_collection()`，具体命令与副作用见 [Milvus](Milvus.md#更新清理与迁移)。

### Embedding 服务

[`EmbeddingClient`](../backend/app/services/rag/embedding.py) 请求 `{EMBEDDING_BASE_URL}/embeddings`，按响应 `data[].index` 恢复顺序，核对条数、维度，并统一 L2 归一化。配置来源为 `EMBEDDING_BASE_URL/API_KEY/MODEL/DIMENSION/MAX_SEQ_TOKENS/TOKENIZER_PATH/BATCH_SIZE/REQUEST_TIMEOUT`，默认 BGE-M3、1024 维、8192 tokens；实际服务模型通过运行配置和健康接口核对。

[`embedding_server.py`](../backend/scripts/embedding_server.py) 提供本机 HTTP 服务，推理依赖由 [独立 uv 项目](../backend/scripts/embedding/pyproject.toml) 管理。先准备本地权重目录或 Hugging Face 缓存，默认 `D:\hf-cache`，可用 `-HfHome` 指定。仓库根目录的 PowerShell 命令如下：

```powershell
# 已有环境：启动本机 CPU 服务，终端保持开启。
.\backend\scripts\setup_embedding_server.ps1 -UseExisting -Model BAAI/bge-small-zh-v1.5
# 新环境：先在缓存齐全时生成独立项目锁，再使用未占用的目录。
uv lock --project backend/scripts/embedding --offline --no-python-downloads
.\backend\scripts\setup_embedding_server.ps1 -EnvDir D:\aiden-embedding-new
# 在另一终端检查本地服务。
Invoke-RestMethod http://127.0.0.1:8001/health
```

`-Gpu` 选择 CUDA 12.1 依赖和 `cuda:0`；现有 GPU 环境用 `-UseExisting -Gpu`。控制台启动时可通过 `AIDEN_EMBEDDING_PYTHON` 指定独立环境的解释器。

接口为 `GET /health`、`GET /v1/models`、`POST /v1/embeddings`；客户端 base URL 带 `/v1`。服务初始 `dimension=null`，第一次编码后才有实测值；控制台显示“维度待验证”，之后核对实测维度与本地 `EMBEDDING_DIMENSION` 和 Milvus 集合是否一致。

CPU 使用 float32，`--fp16` 用于 GPU 配置。运行耗时、模型内存与吞吐需要在部署机器测量。embedding 启动强制离线加载；找不到已缓存模型时，请指定准备好的本地模型目录或检查 `HF_HOME`。

## 在线混合检索与生成质量控制

```mermaid
graph TD
    USER["用户问题与近期本人对话"] --> INTENT["识别诉求并补全问题"]
    INTENT --> ROUTE["服务端确定工具白名单"]
    ROUTE --> TOOL["合成 search_faq 调用"]
    TOOL --> RECALL["dense 和 BM25 召回、RRF 融合"]
    RECALL --> MYSQL["MySQL 过滤并取权威正文"]
    MYSQL --> RERANK["候选精排"]
    RERANK --> ASSESS["assess_knowledge 核验证据"]
    ASSESS --> GENERATE["generate 回答或拒答"]
    GENERATE --> DRAFT["delta 未核验草稿"]
    GENERATE --> SAVE["保存最终正文与引用快照"]
    SAVE --> FINAL["final 替换草稿，再发 done"]
```

工具由服务端静态注册并按意图合成调用；意图识别不接收知识正文。知识作为当轮工具结果进入生成，历史只保留最终回答与引用快照，追问重新检索。

### 四种检索策略

[`retrieval.py::semantic_search`](../backend/app/services/rag/retrieval.py) 先 `normalize_query()` 去限定口语前后缀并合并空白，保留实体、否定与条件。`expand_retrieval_query()` 仅为 BM25 query 补充业务同义词，dense 编码归一化问题。

| 策略 | 召回与排序 | 分数含义 |
| --- | --- | --- |
| `dense` | query embedding → COSINE 检索 | 原始余弦相似度 |
| `bm25` | 查询字符串 → Milvus 中文 analyzer / BM25 | 关键词相关分数 |
| `hybrid` | dense 与 BM25 → `RRFRanker(60)` | 按排名融合的分数 |
| `hybrid_rerank` | 混合召回 → MySQL → reranker | logit 经 sigmoid 得到 0～1 |

默认混合路径每路最多 50、融合结果最多 50；回表后精排，默认最多返回 10。`RAG_ONLINE_CANDIDATE_LIMIT` 默认 50，最终受 `RAG_ONLINE_RESULT_LIMIT` 与 `RAG_RERANK_LIMIT` 限制，两者默认 10。dense/BM25 单路候选不使用混合路径的 50 封顶。

`category/source_type/source_id/content_type/is_key_clause` 是服务层固定白名单过滤字段，值 JSON 编码后在各路召回前精确匹配。在线工具仅暴露可选 category，缺省查全库。Milvus 返回候选 ID 和策略分数，去重后调用 `get_vectorized_chunks_by_ids()`，过滤 pending、superseded、待审核及孤儿向量。外部调用不跨 MySQL Session 持有连接。

默认 [`_rerank()`](../backend/app/services/rag/retrieval.py) 成对输入归一化问题和 MySQL 分类/问法/答案，使用进程内缓存的 `BAAI/bge-reranker-v2-m3`，避免重复加载权重。重排分数越高表示越相关；该分数与 COSINE、BM25、RRF 的尺度不同，阈值单独校准。

Milvus 2.5+ 的 `text` 只索引答案正文，BM25 function 自动生成 `sparse_embedding`，与 BGE-M3 的模型稀疏输出无关。旧集合缺 BM25 字段时显式要求迁移，不自动修改 schema。

### 证据、引用和错误边界

`customer.py::search_faq` 返回状态、编号结果、原文、来源和章节。`nodes/knowledge.py::make_assess_knowledge` 处理空召回，只对可比较的 rerank 分数应用 `RAG_MIN_RERANK_SCORE`（默认 0.35），再请模型检查型号、时间、金额和条件是否足够。`nodes/answer.py` 生成后核验引用编号：缺引用或编号不存在时改为拒答。编号核验与逐项事实的语义支持检查各有职责。

SSE `delta` 是已经可能展示给用户的未核验草稿；最终核验和保存后的 `final{text,citations}` 替换草稿，正常结束发 `done`。取消不回滚已展示草稿或已提交数据，异常中断应按实际保存状态处理，详见在线接口文档。

受控 `RetrievalError` 区分 `embedding`、`milvus`、`rerank`，页面只获得固定安全建议。工具状态 error 提示服务暂不可用，不自动换检索策略，也不把故障记成知识缺口。证据检查把结构解析错误转为“证据不足”；未捕获的模型/数据库异常走请求错误路径。

使用携带 tools 的 DeepSeek 思考模型时，当前服务端合成工具调用没有既有 `reasoning_content`，应配置 `OPENAI_THINKING_MODE=disabled`；该开关作用于在线 Agent，挖掘客户端另用 `MINING_LLM_*`。

## 历史对话挖掘

### 抽取与入库链

[`conversation_mining.py`](../backend/app/services/rag/conversation_mining.py) 的入口是 `run_pipeline()`：`create_batches_for_run()` → `run_extraction()` → 候选暂存 → `run_promotion()` → `promote_group()` → 可选 `vectorize_pending()`。持久化见 [`mysql/conversation_mining.py`](../backend/app/persistence/mysql/conversation_mining.py)，脱敏与候选校验见 [`sanitization.py`](../backend/app/services/rag/sanitization.py)、[`extraction.py`](../backend/app/services/rag/extraction.py)。

只读 `messages.status=complete` 的 user、assistant、staff 消息；连续用户消息合为一个问题，紧邻其后的完整答案构成一轮，尾部未获回答的问题留到后续。提示词禁止提取个人订单、物流状态、个人承诺和未经证实回答。

批次按完整轮次边界装箱，同时限制轮数和字符数；单轮超长独占一批并记 skipped，等待人工处理。只用 promoted、skipped 批次推进续跑锚点，failed 等待重试，superseded 不推进。批次签名和候选唯一键保证同一窗口重复运行可识别。

调用模型前确定性脱敏证件、邮箱、带标签订单/运单号、手机号和地址；裸编号无法可靠区分商品编号与交易标识，规则无法保证识别全部隐私，须结合候选复核。脱敏结果含固定占位符的问法或答案禁止作为通用知识入库。

模型给出 `question/answer/category/evidence/confidence`。缺字段、问答过长、答案少于 8 字、答案仍为问句、confidence 低于 0.5、含敏感占位符、含糊或互斥答案、无分类、依据不足会被拒绝并保留原因。短依据（不超过 12 字）用子串，其他用 4 字符 n-gram 覆盖率至少 0.6；这些规则检查文本依据，无法独立核准商家政策。网络/解析错误标 failed 供下一轮重试，单条校验拒绝不自动重复抽取。

### 全局去重与状态

所有 run 的 pending、extracting、failed 批次清空后，才对 extracted/ready 的 staged 候选整体去重，`run_id` 仅用于追溯。比较范围包括已有正式知识：同问法答案冲突的候选拒绝；与已有知识问答等价则不重复生成；问法同义且答案等价可合并并保留真实问法。近似相似不做传递闭包，避免连锁合并漂移。

默认问法/答案相似度阈值为 `0.88/0.95`，换模型需重新标定。`MINING_REQUIRE_EMBEDDING_FOR_DEDUPE=false` 时 embedding 不可用会记录降级原因，退回严格文本比较；设 true 时依赖失败终止。此降级只属于挖掘去重，不适用于在线检索。

| 对象 | 状态 |
| --- | --- |
| 批次 | pending → extracting → extracted/ready → promoted 或 skipped；异常为 failed；superseded 为预留状态 |
| 候选 | staged → promoted（回填块 ID）或 rejected（保留原因） |
| 正式知识 | 同一问法集合来源、chunk_index=0，沿用知识块与向量状态 |

运行采用进程文件锁，批次认领用短事务行锁及 `SKIP LOCKED`，模型调用期间不占数据库连接。正常重跑默认把遗留 extracting 重置 pending，`--no-reset-stale` 可关闭；中断后按数据库状态续跑。

### 命令与配置

在 `backend/` 执行，实际调用模型并写候选/知识：

```powershell
# 一轮：抽取、暂存、全局去重、入库，默认随后补向量。
uv run --no-sync python -m scripts.mine_conversation_knowledge
# 仅写暂存，不做全局入库。
uv run --no-sync python -m scripts.mine_conversation_knowledge --staging-only
# 常驻周期任务。
uv run --no-sync python -m scripts.mine_conversation_knowledge --interval 3600
# 只读查看进度。
uv run --no-sync python -m scripts.mine_conversation_knowledge stats
uv run --no-sync python -m scripts.mine_conversation_knowledge list-candidates --status rejected
```

退出码 0 表示本轮结束，1 表示遗留工作，2 表示配置/服务错误，3 表示已有实例，130 表示中断。Ctrl+C 为协作停止，当前批次可继续完成状态写入。`start.ps1` 默认不启用挖掘，须显式 `-EnableConversationMining`；定时进程独立于 API。

| 配置组 | 默认值与用途 |
| --- | --- |
| `MINING_LLM_API_KEY/BASE_URL/MODEL` | 未单配时复用 OPENAI 配置 |
| `MINING_LLM_TIMEOUT/TEMPERATURE/MAX_TOKENS/USE_JSON_MODE` | 180 秒 / 0.0 / 2048 / true |
| `MINING_MAX_TURNS_PER_BATCH/MAX_BATCH_CHARS` | 8 / 6000 |
| `MINING_MAX_CONVERSATIONS_PER_RUN/MAX_BATCHES_PER_RUN` | 20 / 40 |
| `MINING_MAX_QUESTION_CHARS/MAX_ANSWER_CHARS` | 200 / 800 |
| `MINING_INTERVAL_SECONDS/VECTORIZE_AFTER_PROMOTE` | 21600 / true |
| `MINING_QUESTION_SIMILARITY/ANSWER_SIMILARITY` | 0.88 / 0.95 |
| `MINING_MAX_SEMANTIC_QUESTIONS/REQUIRE_EMBEDDING_FOR_DEDUPE` | 500 / false |

定义见 [`config/conversation_mining.py`](../backend/app/config/conversation_mining.py)。表 `conversation_mining_batches` 与 `conversation_qa_candidates` 由最终 ORM 模型定义；在 `backend` 目录执行 `uv run --no-sync python -m scripts.init_database` 可补建缺失表，字段及访问方式见 [数据层](数据层.md)。

## 低置信度问题审核与补库

### 保存当次问题和证据

知识空召回/低重排分记 `retrieval_low_confidence`；模型证据不足或自评 JSON 无法解析记 `generation_insufficient_knowledge`；引用核验失败记 `generation_missing_citation`。`finish_assistant_message()` 在保存最终回答的同一事务写入 `low_confidence_questions`，重复收尾不重复入池。

退款政策缺失入口为 `refund_policy_unavailable`，修复对象是商家 policies；用户不满意反馈为 `user_feedback_unresolved`。反馈接口仅接受 `satisfied/unsatisfied`，核验会话所有者、对应完整回答，首次选择后不可改选；满意只保存反馈。

`nodes/request.py::finish_request()` 为每项诉求冻结原话、检索问题、有序召回块与分数，`messages.retrieval_snapshots` 保存员工专用快照供稍后负反馈复制。普通用户消息接口不返回该字段；审核时不重新检索伪造历史。状态要区分旧记录 `null`、成功检索但零结果 `[]+searched`、未检索 `[]+not_searched`、故障 `[]+error`；最终 citations 不能代表全部召回。

### 整理、批准和同步

`POST /api/rag/jobs/low-confidence-review` 调 [`review_queue.py::organize`](../backend/app/services/rag/review_queue.py)，按 `(created_at,id)` 游标读取未归并原话，脱敏、标准化并产生未核实示例答案。候选过多时先 embedding 缩小，再让模型匹配给定待审 ID；实体、否定、条件和时效不一致不得归并。短事务写入使用命名锁及原始行锁复核候选变化，同一原话首次绑定才增加出现次数。失败记 `processing_error`，原话保持可重试。

员工通过 `/staff/reviews` 查看原话和当次证据：

| 路由 | 输入与作用 |
| --- | --- |
| `GET /api/rag/review-queue`、`/{id}` | 分页列表、统计与详情；全部员工鉴权 |
| `POST /api/rag/review-queue/{id}/approve` | `approved_answer`、可选 category/review_note；人工核准正式答案 |
| `POST /api/rag/review-queue/{id}/reject` | 原因 existing_knowledge_not_retrieved、not_reusable、outdated、other |
| `POST /api/rag/review-queue/{id}/retry-ingestion` | 对已批准项复用关联 FAQ 重试同步 |

审核状态 pending/approved/rejected；已决定记录不能改选。批准与正式 FAQ 插入在同一 MySQL 事务，唯一 faq_id 供重试复用，正式答案来自员工 `approved_answer`。事务外 `sync_approved()` 认领短租约 → `index_faq_rows([faq])` → pending 时 `vectorize_pending()` → 按该 FAQ 当前有效块状态回填。注意此向量化函数扫描库中 pending，可能同时处理其他来源。

同步状态 `not_started/pending/ready/manual_review/failed` 分别表示未开始、未全部向量化、关联有效块全部 vectorized、存在过长块、发生异常。ready 后用原话复问，核对实际召回与引用；manual_review 须先修正内容再重导。运营筛选、去重计数和修复对象见 [数据飞轮](数据飞轮.md)。

## 员工建库控制台

remote 员工入口 `/staff/rag`，接口统一为员工 Cookie 鉴权 `/api/rag`；mock 模式只显示不可建库提示。员工创建流程见 [前端启动说明](../frontend/README.md)，API 启动不会自动创建员工。

| 接口/任务 | 结果与副作用 |
| --- | --- |
| `GET /overview` | 健康状态、配置白名单、文件和数据库状态统计 |
| `GET /preview?file=...` | 用正式解析/切块函数预览，完全不访问数据库和 Milvus |
| `GET /chunks`、`GET /mining` | 查看知识块、批次、候选摘要，不返回原始对话/模型凭据 |
| `GET /milvus` | 实际集合维度、统计和少量标量样本，并回 MySQL 对照 |
| `POST /jobs/import-markdown` | 配置知识目录内单个现有 Markdown 的导入 |
| `POST /jobs/import-faq`、`mine`、`vectorize`、`cleanup` | 分别写知识、挖掘一轮、补索引、删除旧向量 |
| `POST /jobs/evaluate`、`evaluate-online` | 离线/在线评估，见下一节 |
| `GET /jobs` | 当前 API 进程内最近最多 30 项任务 |
| `POST /embedding/start`、`stop` | 仅管理当前 API 进程亲自创建的本地 embedding 子进程 |

写任务返回 202 只表示排队，最终状态需查询；任务冲突返回 409，参数不支持返回 400。控制台 `mine` 明确 `vectorize=False`，随后另触发向量化；CLI 默认可自动补向量。单文档路径必须位于配置知识目录内，浏览器不能指定任意服务器文件或启动命令。

任务线程、任务列表和模型进程句柄存于 API 进程内，重启消失，多 worker 不共享。写任务用本机文件锁，CLI 挖掘另共用挖掘锁；外部知识写入须在维护窗口另行协调。重启后依据 MySQL 状态续跑，评估另有磁盘 checkpoint。

embedding 启动仅支持配置的本地 `http://127.0.0.1:<port>/v1`。解释器来自 `AIDEN_EMBEDDING_PYTHON`；已有外部服务只检查，不接管、不关闭。API shutdown 会关闭自有子进程，部署人员应避免在长评估中重启 API 或启用文件自动 reload。

## 评估体系

离线 `run_customer_rag.py --mode offline` 比较 dense、BM25、hybrid、hybrid_rerank；在线 `--mode online` 执行真实客服图的证据检查、生成和工具链，默认不保存会话、拦截业务写入、人工转接只评估 decision。两类报告分别写 `customer_rag_v2.json` 与 `customer_workflow_v2.json`。

`customer_rag_v1.jsonl` 文件名保留，内容版本已为 customer_rag_v2；题集按 semantic_cluster 隔离 validation/holdout。报告 schema_version=2 保存题集 hash、MySQL vectorized 内容 hash、Milvus schema/向量/BM25 文本 hash，以及两者主键交集的实际来源覆盖。hash 只说明相应快照，无法互相替代或证明业务授权。

网页通过 `/jobs/evaluate`、`evaluate-online` 启动，必须选择 restart/resume；两种 checkpoint 位于 `.tmp/rag-evaluations/{offline|online}.json`。完整执行单元原子保存后才计进度；恢复校验题集、配置、相关代码和未完成任务所需的语料/集合快照。停止先为 stopping，完整单元保存、线程退出后 cancelled；没有回滚已完成调用。所有单位完成后仅需本地汇总，正式报告原子替换成功才提交；失败或取消保留旧报告。

新报告记录 Recall/MRR、Faithfulness、完整性、误拒答、应拒未拒、延迟、token、judge 独立性和人工抽查状态；缺失指标保持未知。阈值只在 validation 选择，冻结后用于 holdout。CLI 独立 judge 与页面共享 judge、恢复、人工抽查及隔离写入操作详见 [评估说明](评估说明.md)。

[旧 15 题报告](../backend/evals/reports/customer_rag_v1.md) 和 JSON 保存当时 512 维小模型与语料的数值。原文还记录两次历史在线场景：库外 MH-LP999 容量问题获得拒答并入池，当时入口 generation_self_check 后来改名 generation_insufficient_knowledge；MH-LP50 场景记录 start、delta、citations、done 和 3 个引用。当前 SSE 使用 delta → final → done，历史事件记录按当时契约阅读。

## 排查顺序

1. 无结果先看工具 status，区分正常零命中与服务故障；受控错误按 embedding、Milvus、rerank 分阶段检查。
2. 核对实际模型、维度、tokenizer、集合 schema；只查看源码默认值不足以判断当前环境。
3. 查看 MySQL pending/manual_review/superseded，按块 ID 与 Milvus 样本核对；row_count 仅作统计参考。
4. 有命中仍拒答时核对目标型号、条件、重排阈值、自评输出和引用编号；相近章节不能补足缺失证据。
5. 审核已通过但未生效时看 ingestion_status、关联 faq_id 和块状态，再区分内容过长、服务故障和召回漏检。
6. 评估异常查看任务当前阶段、checkpoint 兼容提示与旧报告是否仍在；不要删除旧记录掩盖不兼容，也不要为了题集通过扩充当前演示库。

