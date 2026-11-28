"""员工主题分类 API；HTTP 层不接受本地路径、设备或命令。"""
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from app.api.deps import current_staff
from app.persistence.mysql import topic_classification as repo
from app.services.topic_classification import console
from app.services.topic_classification.taxonomy import LABEL_IDS
from app.services.rag.runtime_control import AlreadyRunningError
router = APIRouter(prefix='/api/topics', tags=['topics'], dependencies=[Depends(current_staff)])

class Cursor(BaseModel):
    """批量分类分页游标，以来源创建时间与来源 UUID 标记继续读取的位置。"""
    model_config = ConfigDict(extra='forbid')
    created_at: datetime
    source_id: UUID
class BatchRequest(BaseModel):
    """批量分类任务输入，指定注册模型、时间范围、读取上限、推理批量及续读游标。"""
    model_config = ConfigDict(extra='forbid')
    model_key: str = Field(min_length=1, max_length=100, pattern=r'^[A-Za-z0-9_-]+$')
    start_at: datetime | None = None
    end_at: datetime | None = None
    limit: int = Field(default=100, ge=1, le=5000)
    batch_size: int = Field(default=32, ge=1, le=500)
    after: Cursor | None = None
class EvaluationRequest(BaseModel):
    """主题评估任务输入，指定注册模型与每次推理的样本批量。"""
    model_config = ConfigDict(extra='forbid')
    model_key: str = Field(min_length=1, max_length=100, pattern=r'^[A-Za-z0-9_-]+$')
    batch_size: int = Field(default=32, ge=1, le=500)

def utc(value):
    """将带时区时间转为无时区 UTC，保留无时区时间和空值。

    参数：
        value：请求或游标中的时间值，None 表示未提供。
    """
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value and value.tzinfo else value

def scope(start_at, end_at):
    """转换起止时间并返回二元组；非正向区间抛出 HTTP 422。

    参数：
        start_at：可选的筛选起始时间，无时区值按数据库 UTC 约定使用。
        end_at：可选的筛选结束时间，须晚于已提供的起始时间。
    """
    start_at, end_at = utc(start_at), utc(end_at)
    if start_at and end_at and start_at >= end_at:
        raise HTTPException(422, detail={'code': 'invalid_time_range', 'message': '开始时间须早于结束时间'})
    return start_at, end_at

def db_call(fn, **kwargs):
    """确认主题表结构可用后调用仓储；数据库异常转换为不含原始错误的 503。

    查询结果时单模型历史可自动选版本，多模型历史未指定版本则返回 422。

    参数：
        fn：待执行的主题仓储查询函数。
        kwargs：传给仓储函数的命名筛选参数，可含 model_version。
    """
    try:
        state = repo.readiness()
        if not state['ready']:
            raise HTTPException(503, detail={'code': 'schema_missing', 'message': '主题表或所需列缺失', **state})
        if fn == repo.result_rows and kwargs.get('model_version') is None:
            versions = repo.model_versions()
            if len(versions) > 1:
                raise HTTPException(422, detail={'code': 'model_version_required', 'message': '多模型历史须显式选择版本'})
            if versions:
                kwargs['model_version'] = versions[0]
        return fn(**kwargs)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, detail={'code': 'database_unavailable', 'message': '数据库未配置或不可用'}) from None

def runtime_call(fn):
    """调用无参控制台操作并返回结果，未知模型转换为 404，其他异常转换为 503。

    参数：
        fn：待执行的无参控制台函数或封装查询条件的闭包。
    """
    try:
        return fn()
    except console.UnknownModel:
        raise HTTPException(404, detail={'code': 'unknown_model_key', 'message': '执行模型未注册，未回退到其他模型'}) from None
    except Exception:
        raise HTTPException(503, detail=console.safe_error('runtime_unavailable')) from None

@router.get('/availability')
def availability(model_key: str | None = Query(None, min_length=1, max_length=100)):
    """返回主题运行环境可用性；所有访问先经路由级员工 Cookie 校验。

    参数：
        model_key：可选的注册执行模型键，用于检查指定模型的可用性。
    """
    return runtime_call(lambda: console.availability(model_key))
@router.get('/jobs')
def jobs():
    """返回控制台记录的主题任务列表，运行环境异常由统一包装转换为 503。"""
    return {'items': runtime_call(console.jobs)}
@router.get('/jobs/{job_id}')
def job_detail(job_id: UUID):
    """从任务列表返回指定任务；不存在时抛出 HTTP 404。

    参数：
        job_id：路径中的主题任务 UUID，与记录中的字符串 ID 比较。
    """
    job = next((j for j in runtime_call(console.jobs) if j['id'] == str(job_id)), None)
    if job is None:
        raise HTTPException(404, detail={'code': 'job_not_found'})
    return job

def launch(kind, params, model_key):
    """启动主题任务并返回任务资料，映射未知模型、并发任务和前置检查失败。

    参数：
        kind：控制台任务类型，此处调用方使用 batch 或 evaluation。
        params：任务执行参数字典，由对应请求体转换而来。
        model_key：必须显式选择的注册模型键，不自动回退其他模型。
    """
    try:
        return console.start(kind, params, model_key=model_key)
    except console.UnknownModel:
        raise HTTPException(404, detail={'code': 'unknown_model_key', 'message': '执行模型未注册，未回退到其他模型'}) from None
    except AlreadyRunningError:
        raise HTTPException(409, detail={'code': 'job_already_running', 'message': '已有主题任务运行'}) from None
    except console.PrerequisitesBlocked as exc:
        raise HTTPException(503, detail={'code': 'prerequisites_blocked', 'checks': exc.checks}) from None
    except Exception:
        raise HTTPException(503, detail=console.safe_error('runtime_unavailable')) from None
@router.post('/jobs/batch', status_code=202)
def start_batch(body: BatchRequest):
    """校验时间并启动批量分类，返回已受理的任务资料及 HTTP 202。

    参数：
        body：包含模型、时间范围、上限、批量大小和可选续读游标的请求体。
    """
    start, end = scope(body.start_at, body.end_at)
    return launch('batch', {'start_at': start.isoformat() if start else None, 'end_at': end.isoformat() if end else None,
                           'limit': body.limit, 'batch_size': body.batch_size,
                           'after': {'created_at': utc(body.after.created_at).isoformat(), 'source_id': str(body.after.source_id)} if body.after else None}, body.model_key)
@router.post('/jobs/evaluation', status_code=202)
def start_evaluation(body: EvaluationRequest):
    """启动指定模型的主题评估任务，返回已受理的任务资料及 HTTP 202。

    参数：
        body：包含注册模型键和推理批量大小的评估请求体。
    """
    return launch('evaluation', {'batch_size': body.batch_size}, body.model_key)

def label_prediction_sources(rows):
    """原地为当前及最新预测补充模型版本来源，并返回同一结果列表。

    参数：
        rows：仓储返回的来源记录列表，可包含 current_prediction 和 latest_prediction。
    """
    versions = {prediction['model_version'] for row in rows for field in ('current_prediction', 'latest_prediction')
                if (prediction := row.get(field)) is not None}
    origins = {version: console.version_source(version) for version in versions}
    for row in rows:
        for field in ('current_prediction', 'latest_prediction'):
            if row.get(field) is not None:
                row[field].update(origins[row[field]['model_version']])
    return rows

@router.get('/results')
def results(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
            model_version: str | None = Query(None, max_length=255), start_at: datetime | None = None,
            end_at: datetime | None = None, topic: str | None = None,
            status: Literal['predicted', 'uncertain', 'unclassified'] | None = None,
            current_prediction: bool | None = None, has_human: bool | None = None):
    """筛选主题来源结果并在内存分页，返回记录、总数和分页参数。

    非法主题返回 422；多模型历史未选择版本时由仓储调用包装拒绝请求。

    参数：
        limit：当前页最多返回的记录数，范围为 1 至 100。
        offset：筛选后列表的起始偏移，从 0 开始。
        model_version：可选的预测模型版本，多版本历史须显式选择。
        start_at：可选的来源起始时间。
        end_at：可选的来源结束时间，须晚于起始时间。
        topic：可选的主题标签，必须属于既定标签集合。
        status：可选的预测、待确认或未分类状态。
        current_prediction：可选的当前预测筛选值，原样交给仓储。
        has_human：可选的人工标注存在性筛选值。
    """
    start, end = scope(start_at, end_at)
    if topic is not None and topic not in LABEL_IDS:
        raise HTTPException(422, detail={'code': 'invalid_topic'})
    rows = db_call(repo.result_rows, model_version=model_version, start_at=start, end_at=end,
                   topic=topic, status=status, current_prediction=current_prediction, has_human=has_human)
    return {'items': label_prediction_sources(rows[offset:offset+limit]), 'total': len(rows), 'limit': limit, 'offset': offset}
@router.get('/results/{source_id}')
def result_detail(source_id: UUID, model_version: str | None = Query(None, max_length=255)):
    """返回指定来源的分类详情并补充预测来源；无记录时返回 404。

    参数：
        source_id：路径中的分类来源 UUID。
        model_version：可选的模型版本，多版本历史时必须指定。
    """
    rows = db_call(repo.result_rows, source_id=str(source_id), model_version=model_version)
    if not rows:
        raise HTTPException(404, detail={'code': 'source_not_found'})
    return label_prediction_sources(rows)[0]
@router.get('/stats')
def stats(model_version: str = Query(min_length=1, max_length=255), start_at: datetime | None = None, end_at: datetime | None = None):
    """返回指定模型与时间范围的分类统计，并附加模型版本来源。

    参数：
        model_version：必须指定的预测模型版本。
        start_at：可选的统计起始时间。
        end_at：可选的统计结束时间，须晚于起始时间。
    """
    start, end = scope(start_at, end_at)
    result = db_call(repo.statistics, model_version=model_version, start_at=start, end_at=end)
    return {**result, **console.version_source(model_version)}
@router.get('/reports')
def reports(model_version: str | None = Query(None, min_length=1, max_length=255)):
    """返回主题评估报告列表，运行环境异常转换为安全的可用性错误。

    参数：
        model_version：可选的报告模型版本筛选。
    """
    return {'items': runtime_call(lambda: console.reports(model_version))}
@router.get('/reports/{report_id}')
def report_detail(report_id: UUID):
    """读取报告详情；缺失返回 404，历史数值或隐私证据无法核验返回 503。

    参数：
        report_id：路径中的主题评估报告 UUID。
    """
    try:
        return console.report_detail(str(report_id))
    except LookupError:
        raise HTTPException(404, detail={'code': 'report_not_found'}) from None
    except Exception:
        raise HTTPException(503, detail={'code': 'report_evidence_unverified', 'message': '历史报告数值或隐私证据无法核验'}) from None
