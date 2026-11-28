# Milvus：部署、索引与检索

## 从文本检索到权威证据

Embedding 把文本映射为固定维度的数值向量。同一模型下，含义相近的文本通常有更接近的方向。模型、输入模板和归一化方式共同定义向量空间，切换模型须重新编码知识。

本项目 MySQL 保存 `knowledge_chunks` 权威正文及同步状态，Milvus 保存 dense/BM25 索引。入口与调用链：

```mermaid
graph TD
    SOURCE["清单中的 Markdown、FAQ、挖掘知识"] --> MYSQL["MySQL 知识块 pending"]
    MYSQL --> EMB["Embedding 编码保存的文本"]
    EMB --> UPSERT["Milvus 同主键 upsert"]
    UPSERT --> FILL["MySQL 回填 vectorized"]
    QUERY["当前问题"] --> SEARCH["dense、BM25 或混合召回"]
    UPSERT --> SEARCH
    SEARCH --> IDS["候选 ID 和原始分数"]
    IDS --> CHECK["MySQL 取正文并检查 vectorized"]
    CHECK --> RANK["可选 reranker 精排"]
    RANK --> AGENT["Agent 证据与引用检查"]
```

代码入口为 [`KnowledgeVectorStore`](../backend/app/persistence/milvus/knowledge_store.py)，业务检索入口为 [`semantic_search`](../backend/app/services/rag/retrieval.py)。完整切块、审核与生成见 [RAG](RAG.md)，学习框架见 [技术学习路线](技术学习路线.md)。

### 相似度、索引与融合

- **COSINE** 衡量方向接近程度，分数越高越相似。教学例子 `(1,0)` 和 `(2,0)` 的余弦为 1，与 `(0,1)` 为 0；它无法表达答案正确率。
- **HNSW** 用分层邻接图近似寻找最近邻，减少全库高维计算。`M=16`、`efConstruction=200` 控制建图，查询 `ef=max(64,候选数)` 控制搜索宽度；这些参数与切块长度、最终返回数不同，需要按规模测量召回与延迟。
- **BM25** 使用词项匹配、词频饱和和长度归一化，适合保留型号等关键词；语义改写可能缺少相同词项。项目使用 Milvus 中文 analyzer 和 BM25 function，从 `text` 自动生成稀疏向量。
- **RRF** 按各路排名融合，贡献可理解为 `1/(60+名次)`，`RRFRanker(60)` 中 60 是平滑参数。两路都排第 3 的候选可能超过单路第 1、另一路第 20 的候选；无需直接相加 COSINE 和 BM25 不同量纲分数。
- **rerank** 将问题与候选正文成对打分，成本较高，因此只对召回候选运行。它由应用进程的 FlagEmbedding 模型执行，与 Milvus 召回分开。

默认两路各最多 50 → RRF 最多 50 → MySQL 回表 → rerank → 最多 10。COSINE、BM25、RRF 和 reranker 分数不可共用阈值；sigmoid 后的 reranker 分数也没有经过正确率校准。

## 部署与健康检查

仓库 `deploy/` 提供 MySQL Compose，`start.ps1` 只负责该部署及项目启动流程，Milvus 需单独准备。当前混合检索需要支持原生 BM25 的 **Milvus 2.5+**；Milvus Lite 无法作为此链路的等价部署。

本地 Standalone 通常由 Milvus、etcd、MinIO 组成，分别负责索引服务、元数据和对象文件存储。etcd 不替代项目 MySQL。下面示例保存到独立部署目录中的 `compose.milvus.yml`；仓库没有自动创建该文件。版本参考 [官方 v2.6.17 Compose](https://github.com/milvus-io/milvus/blob/v2.6.17/deployments/docker/standalone/docker-compose.yml)，其中实际 Milvus 镜像为 v2.6.16。

```yaml
services:
  etcd:
    image: quay.io/coreos/etcd:v3.5.25
    environment:
      ETCD_AUTO_COMPACTION_MODE: revision
      ETCD_AUTO_COMPACTION_RETENTION: "1000"
      ETCD_QUOTA_BACKEND_BYTES: "4294967296"
      ETCD_SNAPSHOT_COUNT: "50000"
    command: etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    volumes:
      - etcd-data:/etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3
  minio:
    image: minio/minio:RELEASE.2024-05-28T17-19-04Z
    environment:
      MINIO_ROOT_USER: ${MILVUS_MINIO_USER:?Set MILVUS_MINIO_USER}
      MINIO_ROOT_PASSWORD: ${MILVUS_MINIO_PASSWORD:?Set MILVUS_MINIO_PASSWORD}
    command: minio server /minio_data --console-address ":9001"
    volumes:
      - minio-data:/minio_data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3
  standalone:
    image: milvusdb/milvus:v2.6.16
    command: ["milvus", "run", "standalone"]
    security_opt:
      - seccomp:unconfined
    environment:
      MINIO_REGION: us-east-1
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
      MINIO_ACCESS_KEY_ID: ${MILVUS_MINIO_USER:?Set MILVUS_MINIO_USER}
      MINIO_SECRET_ACCESS_KEY: ${MILVUS_MINIO_PASSWORD:?Set MILVUS_MINIO_PASSWORD}
    ports:
      - "127.0.0.1:19531:19530"
      - "127.0.0.1:9092:9091"
    volumes:
      - milvus-data:/var/lib/milvus
    depends_on:
      etcd:
        condition: service_healthy
      minio:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
volumes:
  etcd-data:
  minio-data:
  milvus-data:
```

`MINIO_ACCESS_KEY_ID/SECRET_ACCESS_KEY` 是 Milvus 访问 MinIO 的凭据，须与 MinIO 一致，参数定义见 [官方代码](https://github.com/milvus-io/milvus/blob/v2.6.17/pkg/util/paramtable/service_param.go)。它们与应用的 `MILVUS_TOKEN` 分开。示例仅绑定本机端口，未配置面向公网的鉴权、TLS 或高可用。

在保存 Compose 的目录使用 PowerShell：

```powershell
$credential = Get-Credential -Message '输入本地 Milvus MinIO 用户名和密码'
$env:MILVUS_MINIO_USER = $credential.UserName
$env:MILVUS_MINIO_PASSWORD = $credential.GetNetworkCredential().Password
# 不输出展开后的凭据。
docker compose -p aiden-milvus -f ./compose.milvus.yml config --quiet
# 先准备所需本地镜像、核对端口和卷，再创建容器。
docker compose -p aiden-milvus -f ./compose.milvus.yml up -d --pull never
docker compose -p aiden-milvus -f ./compose.milvus.yml ps
Invoke-WebRequest http://127.0.0.1:9092/healthz
```

宿主机 19531 映射容器 19530，是客户端连接端口；9092 映射健康检查 9091。普通停止使用同样 Compose 参数的 `stop`，保留数据卷；删除卷会丢数据。对外部署另需服务端鉴权、网络隔离、资源和恢复设计，填写 token 不会自动开启服务端认证。

## 应用配置与连接

在 `backend` 准备 [后端 uv 项目](../backend/pyproject.toml) 的 `rag` extra，其中包含 `pymilvus>=2.5,<3.0`、分词和 reranker 依赖。已有环境可直接复用；用缓存新建环境见 [根目录 README](../README.md#51-配置和依赖)。

下面是 512 维小模型示例，全部凭据留空或由本地环境提供：

```dotenv
MILVUS_URI=http://127.0.0.1:19531
MILVUS_TOKEN=
MILVUS_KNOWLEDGE_COLLECTION=knowledge_demo_bge_small_512
MILVUS_INSERT_BATCH_SIZE=64
EMBEDDING_BASE_URL=http://127.0.0.1:8001/v1
EMBEDDING_API_KEY=
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
EMBEDDING_DIMENSION=512
EMBEDDING_MAX_SEQ_TOKENS=512
EMBEDDING_BATCH_SIZE=16
RAG_ONLINE_STRATEGY=hybrid_rerank
RAG_ONLINE_CANDIDATE_LIMIT=50
RAG_ONLINE_RESULT_LIMIT=10
RAG_RERANK_LIMIT=10
RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

新演示集合需配套独立演示数据库，具体准备见 [知识目录说明](../backend/knowledge/README.md) 与 [前端启动说明](../frontend/README.md)。旧库 vectorized 状态不会因改集合名重建。源码默认是 BGE-M3 / 1024 / 8192、集合 `knowledge_bm25`；实际运行值通过配置和健康接口核对，更改配置后重启读取它的进程。

[`config/rag.py`](../backend/app/config/rag.py) 加载本地环境，`KnowledgeVectorStore.__init__()` 使用 `MilvusClient(uri=...,token=...)`，此时才导入 pymilvus。只读连接检查使用下面的集合查询；`ensure_collection()` 用于创建或核验集合。

以下 Python 可从 `backend/` 独立执行，只读查看集合：

```python
from pymilvus import MilvusClient
from app.config.rag import rag_settings

client = MilvusClient(uri=rag_settings.milvus_uri, token=rag_settings.milvus_token or "", timeout=3)
try:
    print(client.list_collections(timeout=3))
    name = rag_settings.milvus_collection
    if client.has_collection(collection_name=name, timeout=3):
        print(client.describe_collection(collection_name=name, timeout=3)["collection_name"])
finally:
    client.close()
```

## 集合结构与索引

`ensure_collection()` 集合不存在时创建固定 schema；已存在时 `require_bm25_schema()` 检查 dense 维度和 text/sparse 字段，不自动改表。这不等于逐项验证所有 BM25 function 和索引参数。

| 字段 | 类型/限制 | 用途 |
| --- | --- | --- |
| `chunk_id` | VARCHAR(64)，主键 | MySQL 块 ID，关闭 auto_id |
| `embedding` | FLOAT_VECTOR | 配置维度的 dense 向量 |
| `text` | VARCHAR(65535) | 答案正文副本，启用 chinese analyzer |
| `sparse_embedding` | SPARSE_FLOAT_VECTOR | `text_bm25` function 自动生成 |
| `source_type/source_id` | VARCHAR(32/256) | 来源类型与稳定标识 |
| `source_path` | VARCHAR(1024) | 相对路径，缺失写空字符串 |
| `category/section_path` | VARCHAR(512/1024) | 分类及章节 |
| `content_type` | VARCHAR(32) | 内容类型 |
| `is_key_clause/chunk_index` | BOOL / INT32 | 关键条款及来源内顺序 |
| `content` | VARCHAR(65535) | 可读正文副本 |
| `metadata` | JSON | 问法、邻接块 ID、模板指纹 |

VARCHAR 长度按 UTF-8 字节约束，动态字段关闭。应用写入不传 sparse_embedding。dense 索引为 HNSW/COSINE，参数 M=16、efConstruction=200；稀疏索引为 SPARSE_INVERTED_INDEX/BM25，使用 DAAT_MAXSCORE。

对应 `ensure_collection()` 核心片段，仅用于阅读，省略了其余字段，不能单独创建项目集合：

```python
schema.add_field(TEXT_FIELD, DataType.VARCHAR, max_length=65535,
                 enable_analyzer=True, analyzer_params={"type": "chinese"})
schema.add_field(SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)
schema.add_function(Function(name="text_bm25", input_field_names=[TEXT_FIELD],
                            output_field_names=[SPARSE_FIELD], function_type=FunctionType.BM25))
```

BM25 只索引答案；dense 使用分类、问法、答案的固定模板。BGE-M3 服务当前仅输出 dense，Milvus 稀疏字段来自内置 BM25。

## 写入与中断恢复

### 操作命令

在 `backend/` 核对目标数据库、模型与集合后：

```powershell
# 导入写 MySQL，当前演示只选这个文件。
uv run --no-sync python -m scripts.build_knowledge_base import-markdown --directory ./knowledge --pattern '商品FAQ.md'
# 可选：审阅后读取 active FAQ 并写知识块。
uv run --no-sync python -m scripts.build_knowledge_base import-faq
# 扫描所有 pending，调用 embedding 并写两个存储的同步状态。
uv run --no-sync python -m scripts.build_knowledge_base vectorize
```

向量化需要 MySQL、Milvus 和 embedding，不依赖生成模型/reranker。`need_manual_review` 不参与编码。Markdown 默认目录导入包含所有 `.md`，当前演示必须保留精确文件清单，避免冲突知识混入。

### 服务调用链

[`indexing.vectorize_pending()`](../backend/app/services/rag/indexing.py) 从 MySQL 读 pending，调用 `EmbeddingClient.embed_documents()`，将 `KnowledgeVector` 交给 store.upsert，再调用 `mark_chunks_vectorized()`。模型请求使用保存的 embedding_text；返回按 index 排序并校验条数、维度，统一 L2 归一化。实际模型维度、EMBEDDING_DIMENSION、集合 schema 必须一致。

每行 `chunk_id=item.id`、`embedding=vector`、`content=item.answer`、`text=item.answer`；来源和分类写标量，问法/邻接 ID/模板指纹写 metadata。`upsert()` 按 `MILVUS_INSERT_BATCH_SIZE`（默认 64）分批写入，每批 flush，返回已写入 ID。MySQL 随后回填 `vector_id=id`、`vector_status=vectorized`。

```python
# indexing.vectorize_pending 的写入与回填顺序。
written = active_store.upsert(rows)
vectorized += knowledge_repo.mark_chunks_vectorized(written)
```

MySQL 与 Milvus 无跨库事务，外部模型调用不持有数据库 Session：

- 编码或写 Milvus 失败，未回填块保持 pending。
- Milvus 成功、回填前中断，重跑会重新编码并以同主键覆盖，逻辑主键不增加。
- 在线回表拒绝 pending，防止未回填索引直接进入回答。
- flush 不构成跨库事务，封装未显式指定 consistency level；实际可见性仍须核对。

同主键 upsert 的逻辑幂等不表示零费用、零物理版本或没有副作用，模型仍可能重复调用。

## 查询接口与只读示例

### 标量读取

`read_embeddings()` 按 chunk_id 从旧集合读 dense 向量，主要用于迁移；`inspect()` 查看少量标量样本；二者与相似度搜索分开。过滤 ID 使用 JSON 编码的固定字段表达式，浏览器不直接提交任意 Milvus 表达式。

### dense、BM25 与混合检索

`KnowledgeVectorStore.search()` 使用 `anns_field=embedding`、COSINE、`ef=max(64,limit)`；输入向量须来自建库同模型和 query 模板。`search_bm25()` 使用查询字符串、`anns_field=sparse_embedding`、BM25 metric，不调用 embedding 服务。

`hybrid_search()` 为 dense 与 BM25 分别建立 `AnnSearchRequest`，对每路使用相同标量过滤，`candidate_limit=min(limit,50)`，再 `RRFRanker(60)` 融合，输出也最多 50。上述三个方法只返回 `chunk_id/score/rank`。

业务层 `semantic_search()` 支持 `dense/bm25/hybrid/hybrid_rerank`；非 dense 路径先只读校验 BM25 schema，纯 BM25 不要求 dense 维度匹配。默认路径需要 embedding 和 reranker；embedding 故障不会自动换成 BM25。

### 预过滤、权威回表与精排

固定过滤字段为 `category/source_type/source_id/content_type/is_key_clause`，按精确值匹配，category 不做前缀搜索。值经 JSON 编码后组装为 `field == value`，在各路召回前生效。

候选去重后，调用 [`get_vectorized_chunks_by_ids()`](../backend/app/persistence/mysql/knowledge.py)，只取仍存在且 vectorized 的块，保持候选顺序。superseded、pending、need_manual_review 和孤儿项被排除。此处没有附加核准 FAQ active、政策授权或文件时效的查询。

hybrid_rerank 接着读取 MySQL 分类/问法/答案，交给本地 bge-reranker-v2-m3，将 logit 经稳定 sigmoid 转为 0～1 后排序，最终取 result_limit 与 rerank_limit 较小者。其他策略保留 Milvus 排名，分数只适用于各自策略。

在 `backend/` 可执行以下业务只读示例；仍会请求实际服务并产生计算费用：

```python
from app.services.rag.retrieval import semantic_search

hits = semantic_search("商品出现质量问题，退货运费由谁承担？", limit=3)
for hit in hits:
    print(hit.chunk_id, hit.score, hit.chunk.section_path)
    print(hit.chunk.answer)
```

只检查关键词路径时：

```python
from app.services.rag.retrieval import semantic_search

hits = semantic_search("质量问题 退货 运费", strategy="bm25", limit=3)
for hit in hits:
    print(hit.chunk_id, hit.score, hit.chunk.answer)
```

BM25 示例依然需要 MySQL 和支持 BM25 的 Milvus。受控 `RetrievalError` 分 embedding/milvus/rerank 阶段，服务异常无法解释为正常零命中；未被包装的数据库异常按上层错误路径处理。检索到示例条款也无法替代退款业务授权。

## 更新清理与迁移

### 内容变更与作废

重新导入同一来源会比较内容和模板；旧块键不在本次集合中时标记 superseded，需重编码块为 pending。向量化随后写当前块；不能只修改 Milvus 正文副本而保留旧 dense 向量。

`cleanup_superseded_vectors()` 从 MySQL 作废记录推导 ID，`delete_by_chunk_ids()` 请求删除并 flush，返回请求删除的 ID 数。命令有删除副作用：

```powershell
uv run --no-sync python -m scripts.build_knowledge_base cleanup-vectors
# 或补齐后清理。
uv run --no-sync python -m scripts.build_knowledge_base vectorize --cleanup
```

若已清空 MySQL 知识表，清理器无法找到全部孤儿 ID。重建应明确目标集合和数据范围，避免对正在使用的库做盲目清空。

### 同模型旧 schema 迁移

`indexing.migrate_legacy_collection()` 读取旧 dense 向量及 MySQL 正文，向新 BM25 集合 upsert，不调用 embedding/reranker，不改 MySQL 状态。运行前暂停知识写入，核对来源和目标名称：

```powershell
uv run --no-sync python -m app.services.rag.indexing --source knowledge_legacy --target knowledge_bm25_new --page-size 64
```

源集合缺少 MySQL vectorized 块对应向量时明确报错，不填造向量。目标核验后才切 `MILVUS_KNOWLEDGE_COLLECTION` 并重启进程。

### 更换 embedding 模型

模型改变即使维度相同也须重新编码。模板指纹未包含模型身份，重复 import 不保证 vectorized 块自动变 pending。已有 `indexing.reindex_vectorized()` 可向当前目标集合重编码已向量化块，pending 随后由 `vectorize_pending()` 补齐。它没有 build_knowledge_base 的同名 CLI 子命令，调用前应明确目标集合、模型与维护窗口。

仅换集合名再运行 vectorize 只处理 pending，无法复制旧 vectorized 块；同模型 schema 迁移与换模型重编码需按目的选择。切块预算还须同步模型序列上限和 tokenizer，见 [RAG](RAG.md)。

## 只读核对与故障排查

```powershell
# backend 目录，仅查看 MySQL 状态和配置。
uv run --no-sync python -m scripts.build_knowledge_base stats
uv run --no-sync python -m scripts.build_knowledge_base scan-pending --limit 20
uv run --no-sync python -m scripts.build_knowledge_base chunks --limit 5
```

`scan-pending` 有 pending 时返回 1；`stats` 展示 MySQL 状态及配置中的集合名和维度。Milvus 连接与实际集合信息通过下面的员工接口查询。

员工只读路由 `GET /api/rag/milvus?limit=20&offset=0`：`rag_admin.milvus()` → `admin_console.milvus_snapshot()` → store.inspect() → MySQL `get_chunks_by_ids()` 对照。接口展示实际集合、样本及其 MySQL 状态；连接故障与不存在的集合要区分。

`get_collection_stats().row_count` 可能受 upsert 版本、删除和压缩时序影响，不能当作精确有效块数或重复主键证据。精确覆盖应比较逻辑 chunk_id 与 MySQL vectorized ID 的交集。评估 `evaluation_manifest()` 枚举 schema、向量和 BM25 text 指纹；MySQL 内容指纹独立采集，详见 [评估说明](评估说明.md)。

| 现象 | 检查入口 |
| --- | --- |
| API 可启动，知识请求失败 | pymilvus、embedding、Milvus、reranker 是否按请求实际可用 |
| 连接拒绝 | 容器、19531/19530 映射、MILVUS_URI；健康端口与查询端口分开 |
| Milvus 有行，在线为空 | 精确过滤、候选 ID、MySQL 对应行及 vectorized 状态 |
| 维度不符 | 模型真实输出、EMBEDDING_DIMENSION、集合 schema |
| 缺 text/sparse 字段 | 旧 schema，使用新集合迁移；不会自动修改 |
| 新集合为空且 pending=0 | 既有 vectorized 块需要迁移或重编码 |
| 物理统计比知识块多 | 枚举主键核对，结合压缩/删除，不凭 row_count 判损坏 |
| 结果相关但拒答 | 查看型号和条件、重排阈值、证据自评及引用校验 |
| 请求慢 | 分别测编码、召回、回表、精排，避免无测量归因 |

## 源码导航与历史边界

| 功能 | 文件与入口 |
| --- | --- |
| 配置 | [`config/rag.py`](../backend/app/config/rag.py) / RagSettings |
| schema、读写、查询、指纹 | [`milvus/knowledge_store.py`](../backend/app/persistence/milvus/knowledge_store.py) / KnowledgeVectorStore |
| 编码与文本模板 | [`embedding.py`](../backend/app/services/rag/embedding.py)、[`embedding_text.py`](../backend/app/services/rag/embedding_text.py) |
| 向量化、清理、迁移 | [`indexing.py`](../backend/app/services/rag/indexing.py) |
| 四策略与回表精排 | [`retrieval.py`](../backend/app/services/rag/retrieval.py) / semantic_search |
| 权威知识状态 | [`mysql/knowledge.py`](../backend/app/persistence/mysql/knowledge.py) |
| CLI、员工接口 | [`build_knowledge_base.py`](../backend/scripts/build_knowledge_base.py)、[`rag_admin.py`](../backend/app/api/routes/rag_admin.py) |

原文记录的 **2026-10-07 配置快照**：pymilvus 2.6.17、bge-small-zh-v1.5、512 维、512 tokens、knowledge_bm25、hybrid_rerank；源码默认是 BGE-M3/1024/8192。历史评估的 84 条语料记录见 [v1 报告](../backend/evals/reports/customer_rag_v1.md)，按当时环境阅读。
