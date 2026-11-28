"""用户售后与工单进度，以及员工处理 API。"""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import current_actor, current_staff
from app.persistence.mysql.database import get_session_factory
from app.persistence.mysql.models import AfterSaleRequest, Order, OrderItem, Policy, Ticket
from app.persistence.mysql.queries import list_user_orders
from app.persistence.mysql.service_workflow import (
    change_request, change_ticket, preview_request, request_data, requests_data,
    submit_request, ticket_data, tickets_data,
)

user_router = APIRouter(prefix="/api/service", tags=["service"])
staff_router = APIRouter(prefix="/api/staff/service", tags=["staff-service"])


class SubmitRequest(BaseModel):
    """用户确认售后申请的请求体，包含订单商品、申请原因、政策证据及幂等提交键。"""
    orderNo: str = Field(min_length=1, max_length=64)
    orderItemId: str = Field(min_length=1, max_length=36)
    requestType: Literal["refund", "return", "exchange"]
    reason: str = Field(min_length=1, max_length=2000)
    policyReference: str = Field(min_length=1, max_length=255)
    policySnapshot: str = Field(pattern=r"^[0-9a-f]{64}$")
    submissionKey: str = Field(min_length=1, max_length=100)
    confirmed: bool
    sourceTicketNo: str | None = Field(default=None, max_length=64)


class Transition(BaseModel):
    """员工处理请求体，包含目标状态、处理备注及工单可关联的售后申请 ID。"""
    status: str = Field(min_length=1, max_length=24)
    note: str = Field(default="", max_length=4000)
    afterSaleRequestId: str | None = Field(default=None, max_length=36)


def _error(exc: Exception) -> HTTPException:
    """将业务异常转换为 HTTP 错误，未找到对象返回 404，其余返回 409。

    参数：
        exc：仓储抛出的对象缺失或业务条件不满足异常。
    """
    return HTTPException(status_code=404 if isinstance(exc, LookupError) else 409, detail=str(exc))


@user_router.get("/orders")
def my_orders(actor: dict = Depends(current_actor)) -> list[dict[str, Any]]:
    """返回当前用户至多 100 条订单及商品摘要，查询结束即释放数据库会话。

    参数：
        actor：Cookie 校验得到的普通用户身份，订单按其 ID 过滤。
    """
    with get_session_factory()() as session:
        return [{"orderNo": row.order_no, "status": row.status,
                 "items": [{"id": item.id, "name": item.product_name_snapshot,
                            "quantity": item.quantity} for item in row.items]}
                for row in list_user_orders(session, actor["id"], limit=100)]


@user_router.get("/orders/{order_no}/after-sale-preview")
def preview(order_no: str, requestType: Literal["refund", "return", "exchange"],
            actor: dict = Depends(current_actor)) -> dict[str, Any]:
    """预览本人订单的指定售后类型及适用政策；业务异常转换为 404 或 409。

    参数：
        order_no：路径中的订单号，须归属当前用户。
        requestType：待预览的退款、退货或换货类型。
        actor：Cookie 校验得到的普通用户身份，用于校验订单归属。
    """
    try:
        with get_session_factory()() as session:
            return preview_request(session, actor["id"], order_no, requestType)
    except (LookupError, ValueError) as exc:
        raise _error(exc) from exc


@user_router.post("/after-sales", status_code=201)
def submit(body: SubmitRequest, actor: dict = Depends(current_actor)) -> dict[str, Any]:
    """在事务中提交售后申请并返回详情及 alreadyExists 幂等标记，成功响应为 201。

    事务正常退出提交，异常退出回滚；对象缺失或业务冲突转换为 404/409。

    参数：
        body：用户确认的订单商品、原因、政策快照、幂等键及可选来源工单。
        actor：Cookie 校验得到的普通用户身份，作为售后申请人。
    """
    try:
        with get_session_factory().begin() as session:
            row, repeated = submit_request(
                session, user_id=actor["id"], order_no=body.orderNo,
                order_item_id=body.orderItemId, request_type=body.requestType,
                reason=body.reason, policy_reference=body.policyReference,
                policy_snapshot_value=body.policySnapshot,
                submission_key=body.submissionKey, confirmed=body.confirmed,
                source_ticket_no=body.sourceTicketNo,
            )
            result = request_data(session, row)
            result["alreadyExists"] = repeated
            return result
    except (LookupError, ValueError) as exc:
        raise _error(exc) from exc


@user_router.get("/after-sales")
def my_requests(actor: dict = Depends(current_actor)) -> list[dict[str, Any]]:
    """返回本人最近至多 100 条售后申请，申请与关联订单均按用户 ID 过滤。

    参数：
        actor：Cookie 校验得到的普通用户身份，限定申请和订单归属。
    """
    with get_session_factory()() as session:
        rows = session.execute(select(AfterSaleRequest, Order.order_no).join(
            Order, Order.id == AfterSaleRequest.order_id).where(
            AfterSaleRequest.user_id == actor["id"], Order.user_id == actor["id"]
        ).order_by(AfterSaleRequest.created_at.desc()).limit(100)).all()
        return requests_data(session, [row for row, _order_no in rows])


@user_router.get("/tickets")
def my_tickets(actor: dict = Depends(current_actor)) -> list[dict[str, Any]]:
    """返回本人最近至多 100 条工单的展示资料。

    参数：
        actor：Cookie 校验得到的普通用户身份，工单按其 ID 过滤。
    """
    with get_session_factory()() as session:
        rows = list(session.scalars(select(Ticket).where(Ticket.user_id == actor["id"])
                                    .order_by(Ticket.created_at.desc()).limit(100)))
        return tickets_data(session, rows)


@user_router.post("/after-sales/{request_id}/cancel")
def cancel(request_id: str, actor: dict = Depends(current_actor)) -> dict[str, Any]:
    """在事务中以用户取消方式变更售后状态，返回详情；缺失或冲突返回 404/409。

    参数：
        request_id：路径中待取消的售后申请 ID。
        actor：Cookie 校验得到的普通用户身份，用于校验申请归属。
    """
    try:
        with get_session_factory().begin() as session:
            return request_data(session, change_request(
                session, request_id, actor["id"], "cancelled", user_cancel=True))
    except (LookupError, ValueError) as exc:
        raise _error(exc) from exc


@staff_router.get("/after-sales")
def staff_requests(_actor: dict = Depends(current_staff)) -> list[dict[str, Any]]:
    """返回最近至多 200 条售后申请，补充商品名称、政策名称和政策正文。

    参数：
        _actor：Cookie 校验得到的员工身份，仅用于限制访问，不按员工过滤申请。
    """
    with get_session_factory()() as session:
        rows = session.execute(select(AfterSaleRequest, Order.order_no,
                                      OrderItem.product_name_snapshot, Policy).join(
            Order, Order.id == AfterSaleRequest.order_id).outerjoin(
            OrderItem, OrderItem.id == AfterSaleRequest.order_item_id).outerjoin(
            Policy, Policy.id == AfterSaleRequest.policy_reference)
        .order_by(AfterSaleRequest.created_at.desc()).limit(200)).all()
        result = []
        enriched = requests_data(session, [row for row, _order_no, _item_name, _policy in rows])
        for data, (_row, _order_no, item_name, policy) in zip(enriched, rows):
            data["itemName"] = item_name
            data["policyName"] = policy.name if policy else None
            data["policyEvidence"] = policy.content if policy else None
            result.append(data)
        return result


@staff_router.post("/after-sales/{request_id}/transition")
def staff_request_transition(request_id: str, body: Transition,
                             actor: dict = Depends(current_staff)) -> dict[str, Any]:
    """在事务中由员工变更售后状态并返回详情；缺失或状态冲突返回 404/409。

    参数：
        request_id：路径中待处理的售后申请 ID。
        body：目标状态与处理备注，此接口不使用工单关联字段。
        actor：Cookie 校验得到的员工身份，记录为操作人。
    """
    try:
        with get_session_factory().begin() as session:
            return request_data(session, change_request(
                session, request_id, actor["id"], body.status, body.note))
    except (LookupError, ValueError) as exc:
        raise _error(exc) from exc


@staff_router.get("/tickets")
def staff_tickets(_actor: dict = Depends(current_staff)) -> list[dict[str, Any]]:
    """返回最近至多 200 条工单的展示资料，供员工工作台处理。

    参数：
        _actor：Cookie 校验得到的员工身份，仅用于限制访问，不按员工过滤工单。
    """
    with get_session_factory()() as session:
        rows = list(session.scalars(select(Ticket).order_by(Ticket.created_at.desc()).limit(200)))
        return tickets_data(session, rows)


@staff_router.post("/tickets/{ticket_id}/transition")
def staff_ticket_transition(ticket_id: str, body: Transition,
                            actor: dict = Depends(current_staff)) -> dict[str, Any]:
    """在事务中由员工变更工单状态及售后关联，返回详情；业务异常返回 404/409。

    参数：
        ticket_id：路径中待处理的工单 ID。
        body：目标状态、处理备注与可选的关联售后申请 ID。
        actor：Cookie 校验得到的员工身份，记录为操作人。
    """
    try:
        with get_session_factory().begin() as session:
            return ticket_data(session, change_ticket(
                session, ticket_id, actor["id"], body.status, body.note, body.afterSaleRequestId))
    except (LookupError, ValueError) as exc:
        raise _error(exc) from exc
