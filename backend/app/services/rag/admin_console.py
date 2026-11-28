"""员工建库控制台的进程内任务与本地向量服务管理。

HTTP 只负责排队和读取快照；导入、模型调用及双写都在后台线程执行。任务锁跨本机
API 进程生效，但任务历史只保存在当前 API 进程内，重启后应从 MySQL 状态恢复判断。
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen
from uuid import uuid4

from app.config.rag import BACKEND_DIR, EvaluationConfigurationError, rag_settings
from app.config.settings import settings
from app.persistence.mysql import conversation_mining as mining_repo
from app.persistence.mysql import knowledge as knowledge_repo
from app.services.rag import indexing
from app.services.rag.runtime_control import AlreadyRunningError, MiningRuntimeControl, default_lock_path
from app.services.rag.retrieval import RetrievalError
from app.services.rag.evaluation_checkpoint import (
    MODES, EvaluationCancelled, configuration_version, read_checkpoint, report_path, save_checkpoint,
)

_JOB_TYPES = {"import-markdown", "import-markdown-all", "import-faq", "mine", "vectorize", "cleanup", "evaluate", "evaluate-online", "low-confidence-review"}
_lock = Lock()
_jobs: list[dict[str, Any]] = []
_process: subprocess.Popen[bytes] | None = None
_MAX_HISTORY = 30
_evaluation_contexts: dict[str, dict[str, Any]] = {}


def _now() -> str:
    """返回带 UTC 时区的当前 ISO 时间，统一用于任务与恢复记录时间戳。"""
    return datetime.now(timezone.utc).isoformat()


def _safe_error(exc: Exception) -> str:
    """把异常转为控制台安全提示，避免暴露底层连接地址或凭据。

    参数：
        exc：任务或快照读取时捕获的异常；受控业务异常保留原提示。
    """
    if isinstance(exc, (AlreadyRunningError, EvaluationConfigurationError)):
        return str(exc)
    if isinstance(exc, RetrievalError):
        advice = {
            "embedding": "问题向量生成失败，请检查向量服务是否启动，以及配置模型和维度是否一致。",
            "milvus": "Milvus 集合校验或检索失败，请检查 Milvus 连接、集合和索引配置。",
            "rerank": "重排失败，请检查本地重排模型权重和 FlagEmbedding 运行依赖。",
        }.get(exc.stage, "检索失败，请检查后端检索依赖。")
        return f"RetrievalError：{advice}"
    return f"{type(exc).__name__}：操作失败，请检查后端服务、配置和依赖。"


def list_documents() -> list[str]:
    """只列出配置知识目录中的 Markdown 相对路径，不创建或修改源文件。"""
    root = rag_settings.knowledge_directory.resolve()
    return [
        path.relative_to(root).as_posix()
        for path in indexing.discover_markdown_files(root)
        if path.resolve().is_relative_to(root)
    ]


def _document_path(relative_name: str) -> Path:
    """解析知识目录内的现有 Markdown 路径，越界、类型不符或不存在时拒绝。

    参数：
        relative_name：相对于配置知识目录的文档名称或子路径。
    """
    root = rag_settings.knowledge_directory.resolve()
    path = (root / relative_name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".md" or not path.is_file():
        raise ValueError("文件必须是知识目录内现有的 Markdown 文档")
    return path


def preview_document(relative_name: str) -> dict[str, Any]:
    """使用正式导入的解析与切块规则返回预览，不访问 MySQL 或 Milvus。

    参数：
        relative_name：知识目录内待预览的 Markdown 相对路径，读取前会校验归属。
    """
    from app.services.rag.knowledge import build_document_chunks, parse_markdown_document

    path = _document_path(relative_name)
    parsed = parse_markdown_document(path.read_text(encoding="utf-8"), fallback_title=path.stem)
    if not parsed.sections:
        raise ValueError("Markdown 文档缺少标题，无法按章节切分")
    chunks = build_document_chunks(parsed, source_title=parsed.fallback_title)
    return {
        "file": relative_name,
        "title": parsed.fallback_title,
        "chunks": [
            {
                "index": index,
                "sectionPath": chunk.section_path,
                "category": chunk.category,
                "questions": list(chunk.questions),
                "content": chunk.content,
                "contentType": chunk.content_type,
                "isKeyClause": chunk.is_key_clause,
                "needsManualReview": chunk.needs_manual_review,
                "reviewReason": chunk.review_reason,
            }
            for index, chunk in enumerate(chunks)
        ],
    }


def _health_url() -> tuple[str, int] | None:
    """从已配置 HTTP 地址构造健康检查地址与端口，无有效协议或主机时返回 None。"""
    parsed = urlparse(rag_settings.embedding_base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return f"{parsed.scheme}://{parsed.hostname}:{parsed.port or (443 if parsed.scheme == 'https' else 80)}/health", parsed.port or (443 if parsed.scheme == "https" else 80)


def embedding_status() -> dict[str, Any]:
    """健康检查只探测已配置地址；外部进程即使占用端口也不会获得本应用的控制权。"""
    target = _health_url()
    running = _process is not None and _process.poll() is None
    exit_code = _process.poll() if _process is not None and not running else None
    healthy = False
    model = None
    dimension = None
    dimension_pending = False
    health_error = None
    if target:
        try:
            import json

            with urlopen(target[0], timeout=1.5) as response:
                payload = json.load(response)
            if isinstance(payload, dict):
                model = payload.get("model")
                dimension = payload.get("dimension")
                status_ok = payload.get("status") == "ok"
                model_matches = model == rag_settings.embedding_model
                dimension_pending = status_ok and model_matches and dimension is None
                healthy = (
                    status_ok
                    and model_matches
                    and (dimension_pending or dimension == rag_settings.embedding_dimension)
                )
                if status_ok and not model_matches:
                    health_error = f"模型不一致：服务为 {model}，后端配置为 {rag_settings.embedding_model}"
                elif status_ok and dimension is not None and dimension != rag_settings.embedding_dimension:
                    health_error = (
                        f"向量维度不一致：服务为 {dimension}，后端配置为 {rag_settings.embedding_dimension}"
                    )
        except (OSError, ValueError, URLError):
            pass
    return {
        "healthy": healthy,
        "managed": running,
        "processState": "running" if running else "failed" if exit_code not in {None, 0} else "stopped",
        "exitCode": exit_code,
        "model": model,
        "dimension": dimension,
        "dimensionPending": dimension_pending,
        "healthError": health_error,
        "canStart": bool(target and urlparse(rag_settings.embedding_base_url).hostname in {"127.0.0.1", "localhost"}),
    }


def start_embedding() -> dict[str, Any]:
    """只启动仓库内固定脚本；解释器仅从服务器环境读取，浏览器不能传命令。"""
    global _process
    target = _health_url()
    parsed = urlparse(rag_settings.embedding_base_url)
    if not target or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.scheme != "http" or parsed.path.rstrip("/") != "/v1":
        raise ValueError("仅支持启动配置为本机 http://127.0.0.1:<端口>/v1 的向量服务")
    with _lock:
        if _process is not None and _process.poll() is None:
            raise AlreadyRunningError("本应用启动的向量服务已经在运行")
        if embedding_status()["healthy"]:
            raise AlreadyRunningError("配置端口已有运行中的外部向量服务，请直接使用；控制台不会接管它")
        try:
            with socket.create_connection(("127.0.0.1", target[1]), timeout=0.5):
                raise AlreadyRunningError("配置端口已有其他服务占用；控制台不会接管或停止它")
        except OSError:
            pass
        python = os.getenv("AIDEN_EMBEDDING_PYTHON", "").strip() or (
            r"D:\bge-m3-env\Scripts\python.exe" if os.name == "nt" else sys.executable
        )
        if not Path(python).is_file():
            raise FileNotFoundError("本地向量服务 Python 环境不存在，请在服务器配置 AIDEN_EMBEDDING_PYTHON")
        script = BACKEND_DIR / "scripts" / "embedding_server.py"
        _process = subprocess.Popen(
            [python, str(script), "--model", rag_settings.embedding_model, "--host", "127.0.0.1", "--port", str(target[1])],
            cwd=BACKEND_DIR,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {"state": "starting", "managed": True}


def stop_embedding() -> dict[str, Any]:
    """仅终止当前 API 进程保存的 Popen 句柄，绝不根据端口或 PID 搜索外部服务。"""
    global _process
    with _lock:
        process = _process
        if process is None or process.poll() is not None:
            _process = None
            raise ValueError("没有由本应用启动且仍在运行的向量服务")
        process.terminate()
        _process = None
    return {"state": "stopping", "managed": False}


def stop_owned_embedding_on_shutdown() -> None:
    """API 退出时清理当前进程创建的子进程，不触碰外部服务。"""
    global _process
    with _lock:
        if _process is not None and _process.poll() is None:
            _process.terminate()
        _process = None


def overview() -> dict[str, Any]:
    """数据库统计与配置分开返回，配置白名单不包含连接凭据。"""
    database_error = None
    try:
        chunks = knowledge_repo.count_chunks_by_status()
        batches = mining_repo.count_batches_by_status()
        candidates = mining_repo.count_candidates_by_status()
    except Exception as exc:
        chunks, batches, candidates = {}, {}, {}
        database_error = _safe_error(exc)
    documents_error = None
    try:
        documents = list_documents()
    except (OSError, ValueError) as exc:
        documents = []
        documents_error = _safe_error(exc)
    return {
        "embedding": embedding_status(),
        "chunksByStatus": chunks,
        "batchesByStatus": batches,
        "candidatesByStatus": candidates,
        "milvus": {
            "collection": rag_settings.milvus_collection,
            "dimension": rag_settings.embedding_dimension,
            "metric": "COSINE",
            "index": "HNSW",
        },
        "documents": documents,
        "databaseError": database_error,
        "documentsError": documents_error,
    }


def milvus_snapshot(limit: int = 20, offset: int = 0) -> dict[str, Any]:
    """只读获取 Milvus 样本并回查 MySQL 状态，依赖失败时返回安全错误摘要。

    参数：
        limit：本页最多读取的 Milvus 样本数。
        offset：Milvus 样本分页的起始偏移量。
    """
    from app.persistence.milvus.knowledge_store import KnowledgeVectorStore

    try:
        snapshot = KnowledgeVectorStore().inspect(limit=limit, offset=offset)
    except Exception as exc:
        return {
            "collection": rag_settings.milvus_collection,
            "exists": None,
            "dimension": None,
            "count": None,
            "items": [],
            "error": _safe_error(exc),
            "mysqlError": None,
        }

    rows = snapshot.pop("rows")
    mysql_error = None
    try:
        by_id = {
            row.id: row
            for row in knowledge_repo.get_chunks_by_ids([str(item["chunk_id"]) for item in rows])
        }
    except Exception as exc:
        by_id = {}
        mysql_error = _safe_error(exc)
    return {
        "collection": rag_settings.milvus_collection,
        **snapshot,
        "items": [
            {
                "chunkId": str(item["chunk_id"]),
                "sourceType": item.get("source_type") or "",
                "sourcePath": item.get("source_path") or "",
                "category": item.get("category") or "",
                "sectionPath": item.get("section_path") or "",
                "contentType": item.get("content_type") or "",
                "mysqlStatus": "unavailable" if mysql_error else (
                    by_id[str(item["chunk_id"])].vector_status
                    if str(item["chunk_id"]) in by_id else "missing"
                ),
            }
            for item in rows
        ],
        "error": None,
        "mysqlError": mysql_error,
    }


def mining_snapshot(limit: int = 30) -> dict[str, Any]:
    """返回批次与分状态候选的只读摘要，不返回源消息或模型凭据。

    参数：
        limit：最近批次数及每种候选状态分别最多返回的记录数。
    """
    from sqlalchemy import select
    from app.persistence.mysql.database import get_session_factory
    from app.persistence.mysql.models import ConversationMiningBatch, ConversationQaCandidate

    with get_session_factory()() as session:
        batches = list(session.scalars(
            select(ConversationMiningBatch).order_by(ConversationMiningBatch.updated_at.desc()).limit(limit)
        ))
        items = [
            {
                "id": row.id,
                "runId": row.run_id,
                "status": row.status,
                "turnCount": row.turn_count,
                "candidateCount": row.candidate_count,
                # 持久化错误可能来自外部模型响应；不回传可能包含网关凭据的原始异常文本。
                "error": "此批次处理失败，请检查任务状态后重试" if row.status == "failed" else row.error_message,
                "updatedAt": row.updated_at.isoformat() if row.updated_at else None,
            }
            for row in batches
        ]
        candidates = {}
        for status in ("staged", "promoted", "rejected"):
            rows = session.scalars(
                select(ConversationQaCandidate)
                .where(ConversationQaCandidate.status == status)
                .order_by(ConversationQaCandidate.created_at.desc(), ConversationQaCandidate.id.desc())
                .limit(limit)
            )
            candidates[status] = [
                {
                    "candidate_id": row.id,
                    "question": row.question,
                    "answer": row.answer,
                    "category": row.category,
                    "status": row.status,
                    "rejection_reason": row.rejection_reason,
                }
                for row in rows
            ]
    return {
        "batches": items,
        "candidates": candidates,
    }


def list_chunks(limit: int, offset: int) -> list[dict[str, Any]]:
    """从 MySQL 权威记录读取当前有效块，返回供员工核对的正文与状态。

    参数：
        limit：本页最多返回的知识块数。
        offset：有效知识块分页的起始偏移量。
    """
    rows = knowledge_repo.list_knowledge_chunks(limit=limit, offset=offset)
    return [
        {
            "id": row.id,
            "sourceType": row.source_type,
            "sourcePath": row.source_path,
            "category": row.category,
            "sectionPath": row.section_path,
            "questions": row.questions,
            "content": row.answer,
            "contentType": row.content_type,
            "isKeyClause": row.is_key_clause,
            "vectorStatus": row.vector_status,
            "vectorId": row.vector_id,
        }
        for row in rows
    ]


def _execute_job(kind: str, job: dict[str, Any], control: MiningRuntimeControl, relative_name: str | None) -> None:
    """在后台执行已取得互斥锁的建库或评估任务，最终回写状态并释放锁。

    任务异常转为安全提示；评估仅在允许写入后更新恢复记录，锁释放不依赖记录保存成功。

    参数：
        kind：已校验的任务类型，决定导入、挖掘、向量维护或评估分支。
        job：当前进程共享的任务字典，进度、结果和结束状态写入其中。
        control：启动时已取得控制台文件锁的运行控制对象，由本函数负责释放。
        relative_name：单文档导入的相对路径；其他任务可为空。
    """
    outcome = "failed"
    context = _evaluation_contexts.get(job["id"])
    try:
        if kind == "import-markdown":
            # 文件路径已在 HTTP 接入时校验；执行前再解析一次，防止预览后路径被替换。
            path = _document_path(relative_name) if relative_name else None
            if path is None:
                raise ValueError("请选择知识目录中的 Markdown 文件")
            result = indexing.index_markdown_file(path, relative_path=relative_name)
        elif kind == "import-markdown-all":
            imported = []
            for name in list_documents():
                _set_progress(job, f"导入文档：{name}")
                imported.append(indexing.index_markdown_file(_document_path(name), relative_path=name))
            result = {
                "sources": len(imported),
                "chunks": sum(item.chunks for item in imported),
                "inserted": sum(item.inserted for item in imported),
                "updated": sum(item.updated for item in imported),
                "needManualReview": sum(item.need_manual_review for item in imported),
                "superseded": sum(item.superseded for item in imported),
            }
        elif kind == "import-faq":
            imported = indexing.index_faq_rows(knowledge_repo.list_active_faq_rows())
            result = {
                "sources": len(imported),
                "chunks": sum(item.chunks for item in imported),
                "inserted": sum(item.inserted for item in imported),
                "updated": sum(item.updated for item in imported),
                "needManualReview": sum(item.need_manual_review for item in imported),
                "superseded": sum(item.superseded for item in imported),
            }
        elif kind == "mine":
            from app.services.rag.conversation_mining import run_pipeline
            from app.services.rag.extraction import ConversationExtractionClient

            mining_control = MiningRuntimeControl(default_lock_path())
            mining_control.acquire()
            try:
                # 向量补齐由独立可观察任务触发；挖掘一轮只写候选与正式知识。
                result = run_pipeline(client=ConversationExtractionClient(), vectorize=False,
                                      on_progress=lambda note: _set_progress(job, note))
            finally:
                mining_control.release()
        elif kind == "low-confidence-review":
            from app.services.rag.review_queue import organize

            result = asyncio.run(organize(on_progress=lambda note: _set_progress(job, note)))
        elif kind == "vectorize":
            result = indexing.vectorize_pending()
        elif kind in {"evaluate", "evaluate-online"}:
            # 与建库任务共用锁，避免控制台在评估期间改动知识块和向量。
            _set_progress(job, "正在加载评估程序")
            from evals.run_customer_rag import run, write_report

            # 网页允许同模型评审；完全未配置 judge 时才整组复用客服模型，
            # 避免把独立模型地址与客服密钥拼接成一个错误或泄露凭据的请求。
            judge_options: dict[str, Any] = {}
            if not any(os.getenv(name, "").strip() for name in (
                "EVAL_JUDGE_MODEL", "EVAL_JUDGE_BASE_URL", "EVAL_JUDGE_API_KEY",
            )):
                judge_options = {
                    "judge_model": settings.openai_model,
                    "judge_base_url": settings.openai_base_url,
                    "judge_key_env": "OPENAI_API_KEY",
                }

            def persist_checkpoint(value: dict[str, Any]) -> None:
                """保存完整评估执行单元的恢复记录，并标记本轮已获准写入。

                参数：
                    value：评估程序提交的可变恢复记录，保存前补充停止状态和更新时间。
                """
                # worker 严格兼容检查通过后才允许更新旧记录；失败不得损坏可恢复的原件。
                with _lock:
                    value["status"] = "stopping" if context["stop"].is_set() else "running"
                    value["updatedAt"] = _now()
                    save_checkpoint(value)
                    context["writable"] = True

            report = run(
                collection=rag_settings.milvus_collection,
                mode="online" if kind == "evaluate-online" else "offline",
                allow_shared_judge=True,
                **judge_options,
                checkpoint=context["checkpoint"], on_checkpoint=persist_checkpoint,
                should_stop=context["stop"].is_set,
                on_status=lambda note: _set_progress(job, note),
                on_progress=lambda done, total, _strategy, _case_id: _set_evaluation_progress(
                    job, done, total
                ),
            )
            strategy_count = len(report["strategies"])
            result = {"questions": len(report["cases"]) // strategy_count,
                      "strategies": strategy_count, "generatedAt": report["generated_at"]}
            report["metadata"]["evaluation_run_id"] = context["checkpoint"]["runId"]
            _set_progress(job, "评估结果已汇总，正在写入报告")
            with _lock:
                if context["stop"].is_set():
                    raise EvaluationCancelled()
                write_report(report, report_path(MODES[kind]))
                # 正式报告的原子替换是提交事实；terminal checkpoint 失写不能撤销成功。
                context["checkpoint"]["status"] = "completed"
                context["checkpoint"]["updatedAt"] = _now()
                try:
                    save_checkpoint(context["checkpoint"])
                except Exception:
                    # read_checkpoint 通过同 mode/runId 的正式报告识别 completed。
                    pass
        else:
            result = {"removed": indexing.cleanup_superseded_vectors()}
        with _lock:
            outcome = "failed" if kind == "low-confidence-review" and result["failed"] else "completed"
            job["result"] = [asdict(item) for item in result] if isinstance(result, list) else (
                asdict(result) if hasattr(result, "__dataclass_fields__") else result
            )
            if kind == "low-confidence-review" and result["failed"]:
                job["error"] = f"{result['failed']} 条原话未能归并；保留在原始队列，修复后可重跑。"
    except EvaluationCancelled:
        outcome = "cancelled"
    except Exception as exc:
        with _lock:
            outcome = "failed"
            job["error"] = _safe_error(exc)
    finally:
        with _lock:
            try:
                if context and context["writable"] and outcome != "completed":
                    context["checkpoint"]["status"] = outcome
                    context["checkpoint"]["updatedAt"] = _now()
                    save_checkpoint(context["checkpoint"])
            except Exception as exc:
                outcome = "failed"
                job["error"] = _safe_error(exc)
            finally:
                # 锁生命周期不能依赖 JSON 序列化或 artifact I/O 成功。
                control.release(keep_file=True)
                job["status"] = outcome
                job["finishedAt"] = _now()
                _evaluation_contexts.pop(job["id"], None)


def _set_progress(job: dict[str, Any], note: str) -> None:
    """在进程锁保护下更新任务的短进度文案。

    参数：
        job：需要公开进度的共享任务字典。
        note：后台任务提交的进度说明，最多保留二百个字符。
    """
    with _lock:
        job["progress"] = note[:200]


def _set_evaluation_progress(job: dict[str, Any], completed: int, total: int) -> None:
    """单独更新已完成与总执行单元数，不按耗时估算或虚增计数。

    参数：
        job：需要更新评估进度的共享任务字典。
        completed：评估程序确认已经完整完成的执行单元数。
        total：本轮评估计划执行的单元总数。
    """
    with _lock:
        job["evaluationProgress"] = {"completed": completed, "total": total}


def start_job(kind: str, relative_name: str | None = None,
              evaluation_action: str | None = None) -> dict[str, Any]:
    """校验请求、取得跨进程单任务锁并启动后台线程，返回任务快照。

    评估须明确选择重启或恢复；只有成功持锁才可覆盖旧进度。线程启动失败会清理内存状态并释放锁。

    参数：
        kind：受支持的建库、审核归并、向量维护或评估任务类型。
        relative_name：单文档导入的知识目录相对路径，其他任务无需提供。
        evaluation_action：评估的 restart 或 resume 选择；非评估任务必须为空。
    """
    if kind not in _JOB_TYPES:
        raise ValueError("不支持的任务类型")
    is_evaluation = kind in MODES
    if is_evaluation and evaluation_action not in {"restart", "resume"}:
        raise ValueError("每次评估请选择重新开始或继续上次。")
    if not is_evaluation and evaluation_action is not None:
        raise ValueError("只有离线和在线评估支持恢复选项。")
    if kind == "import-markdown":
        if not relative_name:
            raise ValueError("请选择知识目录中的 Markdown 文件")
        _document_path(relative_name)
    control = MiningRuntimeControl(default_lock_path().with_name("aiden-rag-console.lock"))
    with _lock:
        if any(item["status"] in {"queued", "running", "stopping"} for item in _jobs):
            raise AlreadyRunningError("已有建库任务正在运行，请等待完成")
        control.acquire()
        job: dict[str, Any] = {
            "id": str(uuid4()), "kind": kind, "status": "queued",
            "progress": "等待评估启动" if kind in {"evaluate", "evaluate-online"} else None,
            "createdAt": _now(), "startedAt": None, "finishedAt": None,
            "error": None, "result": None,
        }
        if is_evaluation:
            try:
                mode = MODES[kind]
                checkpoint = read_checkpoint(mode) if evaluation_action == "resume" else None
                if evaluation_action == "resume":
                    if not checkpoint or checkpoint.get("status") == "completed":
                        raise ValueError("没有可恢复的上次评估进度，请选择重新开始。")
                    if checkpoint.get("configuration_version") not in (None, configuration_version(mode)):
                        raise EvaluationConfigurationError("上次评估与当前题集、配置或代码版本不兼容，请选择重新开始。")
                else:
                    checkpoint = {"schema_version": 1, "mode": mode, "runId": job["id"],
                                  "status": "queued", "updatedAt": _now(),
                                  "configuration_version": configuration_version(mode),
                                  "evaluationProgress": {"completed": 0, "total": 0},
                                  "completed_units": {}, "partial_report": None}
                    save_checkpoint(checkpoint)
                job["evaluationProgress"] = dict(checkpoint["evaluationProgress"])
                _evaluation_contexts[job["id"]] = {"checkpoint": checkpoint, "stop": Event(),
                                                   "writable": evaluation_action == "restart"}
            except Exception:
                control.release(keep_file=True)
                raise
        _jobs.insert(0, job)
        del _jobs[_MAX_HISTORY:]

    def worker() -> None:
        """先登记任务开始状态，再执行闭包中已持锁的任务；执行函数负责最终释放锁。"""
        with _lock:
            job["status"] = "stopping" if is_evaluation and _evaluation_contexts[job["id"]]["stop"].is_set() else "running"
            job["startedAt"] = _now()
        _execute_job(kind, job, control, relative_name)

    try:
        Thread(target=worker, name=f"rag-{kind}", daemon=True).start()
    except RuntimeError:
        with _lock:
            _jobs.remove(job)
            _evaluation_contexts.pop(job["id"], None)
        control.release(keep_file=True)
        raise
    return dict(job)


def list_jobs() -> list[dict[str, Any]]:
    """在进程锁保护下返回当前进程任务历史的浅拷贝列表。"""
    with _lock:
        return [dict(job) for job in _jobs]


def stop_evaluation(job_id: str) -> dict[str, Any]:
    """请求评估协作停止，当前完整执行单元保存后才退出并释放任务锁。

    参数：
        job_id：当前 API 进程内尚未结束且报告尚未提交的评估任务标识。
    """
    with _lock:
        job = next((item for item in _jobs if item["id"] == job_id), None)
        if job is None:
            raise LookupError("找不到当前进程中的评估任务。")
        if job["kind"] not in MODES:
            raise ValueError("只有离线和在线评估可以终止。")
        if job["status"] not in {"queued", "running", "stopping"}:
            raise ValueError("评估已退出，无需终止。")
        context = _evaluation_contexts[job_id]
        if context["checkpoint"]["status"] == "completed":
            raise ValueError("评估报告已提交，无需终止。")
        context["stop"].set()
        job["status"] = "stopping"
        job["progress"] = "正在停止：当前执行单元完整保存后退出，请等待。"
        return dict(job)


def evaluation_checkpoints() -> dict[str, Any]:
    """只返回模式摘要；不返回题目/回答/业务原文，不进行外部依赖健康或快照检查。

    无本进程活动任务的遗留 queued/running/stopping 只在响应中解释为 interrupted，
    不改写磁盘；真正启动仍须跨进程文件锁成功，不能覆盖其他 API 进程的活任务。
    """
    result = {}
    for mode in ("offline", "online"):
        summary = {"mode": mode, "exists": False, "resumable": False, "status": "none",
                   "runId": None, "updatedAt": None, "evaluationProgress": None,
                   "reason": "没有可恢复记录；仅本功能上线后启动的新评估保存进度，旧任务无法补录。"}
        try:
            checkpoint = read_checkpoint(mode)
            if checkpoint:
                with _lock:
                    active_job = next((job for job in _jobs if MODES.get(job["kind"]) == mode
                                       and job["status"] in {"queued", "running", "stopping"}), None)
                active = active_job is not None
                status = active_job["status"] if active else checkpoint["status"]
                if not active and status in {"queued", "running", "stopping"}:
                    status = "interrupted"
                compatible = status == "completed" or checkpoint["configuration_version"] == configuration_version(mode)
                resumable = not active and status != "completed" and compatible
                summary.update(exists=True, resumable=resumable, status=status,
                               runId=checkpoint["runId"], updatedAt=checkpoint["updatedAt"],
                               evaluationProgress=checkpoint.get("evaluationProgress"),
                               reason=("评估正在运行或停止，请等待退出。" if active else
                                       "上次评估已完成，无需继续。" if status == "completed" else
                                       "上次进度与当前题集、配置或代码不兼容，请重新开始。" if not compatible else
                                       "可继续上次进度；启动时会校验语料和集合版本。"))
        except (EvaluationConfigurationError, OSError):
            summary.update(exists=True, status="failed", reason="上次进度无法读取，请选择重新开始。")
        result[mode] = summary
    return result
