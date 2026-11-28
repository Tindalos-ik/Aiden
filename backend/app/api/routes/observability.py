"""员工只读接口；上游失败转换为不含敏感内容的可用性响应。"""
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import current_staff
from app.config.settings import settings
from app.services.observability import console

router = APIRouter(prefix='/api/observability', tags=['observability'], dependencies=[Depends(current_staff)])


def filters(start_at: datetime | None = None, end_at: datetime | None = None,
            source: Literal['aiden_support', 'other'] = 'aiden_support',
            model: str | None = Query(default=None, max_length=200),
            intent: Literal['logistics', 'order', 'product', 'refund_return', 'after_sales', 'complaint', 'smalltalk', 'human', 'other'] | None = None,
            status: Literal['success', 'error', 'unknown'] | None = None,
            conversation_id: str | None = Query(default=None, max_length=100),
            message_id: str | None = Query(default=None, max_length=100),
            max_observations: int = Query(default=5000, ge=1, le=10000)) -> dict:
    """校验并转换查询筛选条件，返回控制台服务使用的参数字典。

    默认查询最近 24 小时；时间须带时区，正向区间不得超过 31 天，否则返回 422。

    参数：
        start_at：查询起始时间，省略时取结束时间前 24 小时。
        end_at：查询结束时间，省略时取当前 UTC 时间。
        source：观测来源筛选，默认仅查询 Aiden 客服。
        model：可选的模型名称筛选。
        intent：可选的客服意图分类筛选。
        status：可选的根观测执行状态，转换为 root_status。
        conversation_id：可选的业务会话 ID 筛选。
        message_id：可选的业务消息 ID 筛选。
        max_observations：本次最多读取的观测数量，范围为 1 至 10000。
    """
    if any(value is not None and value.tzinfo is None for value in [start_at, end_at]):
        raise HTTPException(status_code=422, detail='时间必须包含时区')
    end = (end_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    start = (start_at or end - timedelta(hours=24)).astimezone(timezone.utc)
    if start >= end or end - start > timedelta(days=31):
        raise HTTPException(status_code=422, detail='时间范围必须为正且不超过31天')
    return dict(start=start, end=end, source=source, model=model, intent=intent,
                root_status=status, conversation_id=conversation_id, message_id=message_id, limit=max_observations)


@router.get('/status')
def status() -> dict:
    """返回观测服务配置状态、查询上限与隐私约束，不实际验证上游连通性。"""
    return console.envelope('configured_unverified' if settings.langfuse_enabled else 'unconfigured', data={'limits': {'default_hours': 24, 'max_days': 31, 'default_observations': 5000, 'max_observations': 10000}, 'read_api': 'observations_v2', 'privacy': 'no inputs/outputs/prompts/raw metadata', 'async_incomplete': True})


@router.get('/overview')
def overview(params: dict = Depends(filters)) -> dict:
    """返回筛选范围内的观测汇总，沿用控制台服务的可用性响应。

    参数：
        params：filters 依赖校验后的 UTC 时间范围、筛选项和读取上限。
    """
    return console.query(kind='overview', **params)


@router.get('/traces')
def traces(params: dict = Depends(filters), page: int = Query(default=1, ge=1),
           page_size: int = Query(default=20, ge=1, le=100)) -> dict:
    """分页返回调用链列表；访问权限由路由级员工 Cookie 依赖校验。

    参数：
        params：filters 依赖返回的查询范围和筛选参数。
        page：从 1 开始的列表页码。
        page_size：每页记录数，范围为 1 至 100。
    """
    return console.query(kind='traces', page=page, page_size=page_size, **params)


@router.get('/traces/{trace_id}')
def detail(trace_id: str, params: dict = Depends(filters)) -> dict:
    """查询指定调用链详情；ID 格式无效时返回 422，详情查询不限制来源类别。

    参数：
        trace_id：路径中的调用链 ID，仅允许字母、数字、连字符和下划线，至多 100 字符。
        params：filters 校验后的条件，详情仅使用其中的时间范围和读取上限。
    """
    if len(trace_id) > 100 or not all(c.isalnum() or c in '-_' for c in trace_id):
        raise HTTPException(status_code=422, detail='无效 trace ID')
    return console.query(kind='detail', trace_id=trace_id, source='all',
                         limit=params['limit'], start=params['start'], end=params['end'])
