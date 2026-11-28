"""员工专用 RAG 建库管理接口；沿用登录 Cookie，所有端点先过员工鉴权。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from typing import Literal

from app.api.deps import current_staff
from app.services.rag import admin_console
from app.persistence.mysql import review_queue as review_repo
from app.services.rag import review_queue as review_service
from app.services.rag.runtime_control import AlreadyRunningError

router = APIRouter(prefix="/api/rag", tags=["rag-admin"], dependencies=[Depends(current_staff)])
_EVAL_REPORT = Path(__file__).resolve().parents[3] / "evals" / "reports" / "customer_rag_v1.json"


class StartJobRequest(BaseModel):
    """file 为知识目录相对路径；两种评估必须显式选择 evaluationAction，其余任务禁止该字段。"""

    file: str | None = Field(default=None, max_length=500)
    evaluationAction: Literal["restart", "resume"] | None = None

class ApproveReviewRequest(BaseModel):
    """知识审核通过请求，提供核准答案、可选知识类目和审核备注。"""
    approved_answer: str = Field(min_length=1, max_length=10000)
    category: str | None = Field(default=None, max_length=100)
    review_note: str | None = Field(default=None, max_length=4000)


class RejectReviewRequest(BaseModel):
    """知识审核拒绝请求，要求选择拒绝原因并允许补充审核备注。"""
    rejection_reason: Literal["existing_knowledge_not_retrieved", "not_reusable", "outdated", "other"]
    review_note: str | None = Field(default=None, max_length=4000)


def _review_error(exc: LookupError | review_repo.ReviewConflict) -> HTTPException:
    """返回审核业务对应的 HTTP 异常，对象缺失为 404，审核冲突为 409。

    参数：
        exc：审核仓储或同步服务抛出的对象缺失、状态冲突异常。
    """
    return HTTPException(status_code=404 if isinstance(exc, LookupError) else 409, detail=str(exc))


@router.get("/review-queue")
def list_review_queue(
    status: Literal["pending", "approved", "rejected", "all"] = "pending",
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    sort: Literal["recent", "heat"] = "recent",
    category: str | None = Query(default=None, min_length=1, max_length=100),
    uncategorized: bool = False,
    start_at: datetime | None = None,
    end_at: datetime | None = None,
    issue_type: Literal["knowledge_gap", "retrieval_miss", "policy_gap", "service_failure", "unclassified"] | None = None,
) -> dict:
    """返回员工知识审核队列的分页结果，拒绝互斥类目条件及无效时间区间。

    全部访问均由路由级员工 Cookie 依赖校验。

    参数：
        status：审核状态筛选，all 表示不过滤状态。
        limit：本页最多返回的记录数，范围为 1 至 100。
        offset：从 0 开始的记录偏移。
        sort：按最近更新或问题热度排列。
        category：可选的知识类目筛选，不能与 uncategorized 同时使用。
        uncategorized：是否仅查看没有类目的记录。
        start_at：可选的起始时间，带时区时转为 UTC，无时区时按 UTC 使用。
        end_at：可选的结束时间，须晚于起始时间。
        issue_type：可选的问题类型筛选，如知识缺口或检索未命中。
    """
    # 数据库时间为 UTC naive；浏览器显式时区先换算，未带时区约定为 UTC。
    def utc(value: datetime | None) -> datetime | None:
        """将请求时间转为数据库使用的无时区 UTC，保留空值。

        参数：
            value：队列筛选的可选时间，无时区值约定已经是 UTC。
        """
        return value.astimezone(timezone.utc).replace(tzinfo=None) if value and value.tzinfo else value

    start_at, end_at = utc(start_at), utc(end_at)
    if category is not None and uncategorized:
        raise HTTPException(status_code=422, detail="类目与未分类筛选不能同时选择")
    if start_at is not None and end_at is not None and start_at >= end_at:
        raise HTTPException(status_code=422, detail="开始时间必须早于结束时间")
    return review_repo.list_reviews(status, limit, offset, sort=sort, category=category,
                                    uncategorized=uncategorized, start_at=start_at,
                                    end_at=end_at, issue_type=issue_type)


@router.get("/review-queue/{review_id}")
def review_detail(review_id: str) -> dict:
    """返回审核记录详情；记录不存在时返回 404。

    参数：
        review_id：路径中的知识审核记录 ID。
    """
    try:
        return review_repo.review_detail(review_id)
    except LookupError as exc:
        raise _review_error(exc) from exc


@router.post("/review-queue/{review_id}/approve")
def approve_review(review_id: str, body: ApproveReviewRequest,
                   staff: dict = Depends(current_staff)) -> dict:
    """保存员工核准结果并同步已批准知识，返回同步结果。

    空白答案返回 422，记录缺失或状态冲突返回 404/409。

    参数：
        review_id：路径中待核准的知识审核记录 ID。
        body：核准答案、可选类目和备注，文本保存前去除首尾空白。
        staff：Cookie 校验得到的员工身份，其 ID 记录为审核人。
    """
    answer = body.approved_answer.strip()
    if not answer:
        raise HTTPException(status_code=422, detail="核准答案不能为空")
    category = body.category.strip() or None if body.category is not None else None
    note = body.review_note.strip() or None if body.review_note is not None else None
    try:
        review_repo.approve(review_id, staff["id"], answer, category, note)
        return review_service.sync_approved(review_id)
    except (LookupError, review_repo.ReviewConflict) as exc:
        raise _review_error(exc) from exc


@router.post("/review-queue/{review_id}/reject")
def reject_review(review_id: str, body: RejectReviewRequest,
                  staff: dict = Depends(current_staff)) -> dict:
    """记录员工拒绝决定并返回审核详情；缺失或审核冲突返回 404/409。

    参数：
        review_id：路径中待拒绝的知识审核记录 ID。
        body：拒绝原因及可选备注，备注去除首尾空白后保存。
        staff：Cookie 校验得到的员工身份，其 ID 记录为审核人。
    """
    note = body.review_note.strip() or None if body.review_note is not None else None
    try:
        review_repo.reject(review_id, staff["id"], body.rejection_reason, note)
        return review_repo.review_detail(review_id)
    except (LookupError, review_repo.ReviewConflict) as exc:
        raise _review_error(exc) from exc


@router.post("/review-queue/{review_id}/retry-ingestion")
def retry_ingestion(review_id: str) -> dict:
    """重新同步已核准知识并返回结果；缺失或审核状态冲突返回 404/409。

    参数：
        review_id：路径中需要重试入库的审核记录 ID。
    """
    try:
        return review_service.sync_approved(review_id)
    except (LookupError, review_repo.ReviewConflict) as exc:
        raise _review_error(exc) from exc



@router.get("/evals/customer-rag-v1")
def customer_rag_v1_report(response: Response) -> dict:
    """优先返回新离线评估报告；旧文件仅加历史标记，不冒充当前题集基线。

    参数：
        response：用于写入禁止缓存响应头的 FastAPI 响应对象。
    """
    current = _EVAL_REPORT.with_name("customer_rag_v2.json")
    path = current if current.is_file() else _EVAL_REPORT
    return _read_eval_report(path, response)

def _read_eval_report(path: Path, response: Response) -> dict:
    """读取 JSON 评估报告并禁用缓存，为缺少版本信息的旧报告补充历史标记。

    文件不存在时返回 404；不在此处掩盖 JSON 解析或文件读取错误。

    参数：
        path：服务端预先确定的报告文件路径，不直接接受客户端路径。
        response：用于设置 Cache-Control 为 no-store 的响应对象。
    """
    if not path.is_file():
        raise HTTPException(status_code=404, detail="评估报告不存在")
    response.headers["Cache-Control"] = "no-store"
    with path.open(encoding="utf-8") as report_file:
        report = json.load(report_file)
    if "schema_version" not in report:
        report.update(schema_version=1, legacy=True, evaluation_mode="offline_retrieval",
                      execution_environment="historical_unverified")
    return report


@router.get("/evals/customer-workflow-v2")
def customer_workflow_report(response: Response) -> dict:
    """返回客服工作流评估报告，文件不存在时返回 404。

    参数：
        response：用于设置禁止缓存响应头的 FastAPI 响应对象。
    """
    return _read_eval_report(_EVAL_REPORT.with_name("customer_workflow_v2.json"), response)


@router.get("/overview")
def overview() -> dict:
    """返回检索建库管理总览，由路由级员工身份依赖限制访问。"""
    return admin_console.overview()


@router.get("/milvus")
def milvus(limit: int = Query(default=20, ge=1, le=100), offset: int = Query(default=0, ge=0)) -> dict:
    """返回向量库的分页快照。

    参数：
        limit：本页向量记录上限，范围为 1 至 100。
        offset：从 0 开始的分页偏移。
    """
    return admin_console.milvus_snapshot(limit=limit, offset=offset)


@router.get("/preview")
def preview(file: str = Query(min_length=1, max_length=500)) -> dict:
    """返回知识文档预览；控制台拒绝的文件参数转换为 HTTP 400。

    参数：
        file：知识目录内的文档相对路径，不接受任意本地路径。
    """
    try:
        return admin_console.preview_document(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/chunks")
def chunks(limit: int = Query(default=20, ge=1, le=100), offset: int = Query(default=0, ge=0)) -> dict:
    """返回已登记知识分块的分页列表。

    参数：
        limit：本页分块记录上限，范围为 1 至 100。
        offset：从 0 开始的分页偏移。
    """
    return {"items": admin_console.list_chunks(limit=limit, offset=offset)}


@router.get("/mining")
def mining(limit: int = Query(default=30, ge=1, le=100)) -> dict:
    """返回知识挖掘管理快照。

    参数：
        limit：快照列表读取上限，范围为 1 至 100。
    """
    return admin_console.mining_snapshot(limit=limit)


@router.get("/jobs")
def jobs() -> dict:
    """返回建库和评估后台任务列表。"""
    return {"items": admin_console.list_jobs()}


@router.get("/evals/checkpoints")
def evaluation_checkpoints() -> dict:
    """返回离线和在线评估各自的最后进度摘要，不回传执行单元和业务数据。"""
    return admin_console.evaluation_checkpoints()


@router.post("/jobs/{job_id}/stop", status_code=202)
def stop_evaluation(job_id: str) -> dict:
    """请求评估任务安全退出；202/stopping 不代表模型请求或后台线程已退出。

    未找到任务返回 404，不允许停止的任务返回 400。

    参数：
        job_id：路径中需要请求停止的评估任务 ID。
    """
    try:
        return admin_console.stop_evaluation(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{kind}", status_code=202)
def start_job(kind: str, body: StartJobRequest) -> dict:
    """提交建库或评估后台任务，成功返回 202；并发冲突返回 409，参数错误返回 400。

    参数：
        kind：路径中的后台任务类型，由管理控制台校验允许的类型。
        body：可选知识相对路径及评估重启或续跑动作，按任务类型校验。
    """
    try:
        return admin_console.start_job(kind, body.file, body.evaluationAction)
    except AlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/embedding/start", status_code=202)
def start_embedding() -> dict:
    """启动受管理的本地向量进程并返回 202；重复启动返回 409。

    配置或文件错误返回 400，操作系统启动失败返回不含原始异常文本的 503。
    """
    try:
        return admin_console.start_embedding()
    except AlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"本地向量进程启动失败（{type(exc).__name__}）") from exc


@router.post("/embedding/stop", status_code=202)
def stop_embedding() -> dict:
    """请求停止受管理的本地向量进程并返回 202，不允许停止时返回 409。"""
    try:
        return admin_console.stop_embedding()
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
