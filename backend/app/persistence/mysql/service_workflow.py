"""售后申请与工单的事务边界；所有状态变更在持有行锁时完成。"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

from sqlalchemy import or_, select, tuple_
from sqlalchemy.orm import Session

from app.persistence.mysql.models import (
    AfterSaleRequest, Conversation, Message, Order, OrderItem, Policy, Ticket, User,
    utc_now_naive,
)

REQUEST_TYPES = {"refund": "退款", "return": "退货", "exchange": "换货"}

TICKET_RESOLUTION_REMINDER = "您好，您提交的工单已处理完成，请查看处理结果。"
REQUEST_TRANSITIONS = {
    "pending": {"approved", "rejected", "cancelled"},
    "approved": {"processing", "awaiting_external_refund", "cancelled"},
    "processing": {"completed"},
}
TICKET_TRANSITIONS = {"open": {"in_progress"}, "in_progress": {"resolved", "closed"}, "resolved": {"closed"}}


def _iso(value: Any) -> str | None:
    """把可空时间格式化为带 Z 后缀的字符串。

    参数：
        value：按 UTC 约定保存的时间对象；None 返回 None。
    """
    return f"{value.isoformat()}Z" if value is not None else None


def _request_data(row: AfterSaleRequest, order_no: str | None,
                  products: list[dict[str, Any]]) -> dict[str, Any]:
    """组合申请行、公开订单号与商品快照，返回前端申请字典。

    参数：
        row：待序列化的售后申请实体。
        order_no：已验证同用户归属的公开订单号，缺失时可为空。
        products：对应订单行的购买快照列表。
    """
    return {
        "id": row.id, "requestNo": row.request_no, "userId": row.user_id,
        "orderId": row.order_id, "orderNo": order_no, "orderItemId": row.order_item_id,
        "products": products,
        "requestType": row.request_type, "reason": row.reason, "status": row.status,
        "requestedAmount": str(row.requested_amount) if row.requested_amount is not None else None,
        "policyReference": row.policy_reference, "reviewedById": row.reviewed_by_id,
        "reviewedAt": _iso(row.reviewed_at), "processingAt": _iso(row.processing_at),
        "processingById": row.processing_by_id, "resolvedById": row.resolved_by_id,
        "resolvedAt": _iso(row.resolved_at), "decisionNote": row.decision_note,
        "createdAt": _iso(row.created_at), "updatedAt": _iso(row.updated_at),
    }


def _ticket_data(row: Ticket, request: dict[str, Any] | None) -> dict[str, Any]:
    """组合工单与可选售后上下文，返回前端工单字典。

    参数：
        row：待序列化的工单实体。
        request：同用户关联申请的字典，缺失时商品与订单信息留空。
    """
    return {
        "id": row.id, "ticketNo": row.ticket_no, "userId": row.user_id,
        "conversationId": row.conversation_id, "issueType": row.issue_type,
        "description": row.description, "status": row.status,
        "assignedStaffId": row.assigned_staff_id,
        "afterSaleRequestId": row.after_sale_request_id,
        "products": request["products"] if request else [],
        "orderNo": request["orderNo"] if request else None,
        "afterSaleRequestNo": request["requestNo"] if request else None,
        "acceptedAt": _iso(row.accepted_at), "resolvedAt": _iso(row.resolved_at),
        "closedAt": _iso(row.closed_at), "closedById": row.closed_by_id,
        "resolutionNote": row.resolution_note, "createdAt": _iso(row.created_at),
        "updatedAt": _iso(row.updated_at),
    }


def requests_data(session: Session, rows: list[AfterSaleRequest]) -> list[dict[str, Any]]:
    """批量读取同用户订单的购买快照；旧订单级申请保留全部商品，按输入顺序返回。

    参数：
        session：调用方管理的数据库会话。
        rows：需要转换的申请实体列表，空列表不查询。
    """
    if not rows:
        return []
    contexts: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    snapshots = session.execute(select(AfterSaleRequest.id, Order.order_no, OrderItem).join(
        Order, (Order.id == AfterSaleRequest.order_id) &
        (Order.user_id == AfterSaleRequest.user_id)).outerjoin(
        OrderItem, (OrderItem.order_id == Order.id) & or_(
            AfterSaleRequest.order_item_id.is_(None),
            OrderItem.id == AfterSaleRequest.order_item_id)
    ).where(AfterSaleRequest.id.in_([row.id for row in rows])).order_by(OrderItem.id))
    for request_id, order_no, item in snapshots:
        _, products = contexts.setdefault(request_id, (order_no, []))
        if item is not None:
            products.append({
                "id": item.id, "name": item.product_name_snapshot,
                "skuName": item.sku_name_snapshot,
                "specification": item.specification_snapshot,
                "quantity": item.quantity, "lineTotal": str(item.line_total),
            })
    return [_request_data(row, *contexts.get(row.id, (None, []))) for row in rows]


def request_data(session: Session, row: AfterSaleRequest) -> dict[str, Any]:
    """返回单个申请的前端字典，商品快照沿用批量读取规则。

    参数：
        session：用于读取订单和商品快照的数据库会话。
        row：待转换的售后申请实体。
    """
    return requests_data(session, [row])[0]


def tickets_data(session: Session, rows: list[Ticket]) -> list[dict[str, Any]]:
    """仅通过同用户申请关联商品，按工单输入顺序返回，不依赖售后列表分页。

    参数：
        session：当前事务会话，关联值取自实体以兼容未自动刷新的变更。
        rows：需要转换的工单实体列表。
    """
    if not rows:
        return []
    # 使用当前事务内的关联值，兼容 autoflush=False 下刚关联申请的状态流转响应。
    links = {(row.after_sale_request_id, row.user_id) for row in rows if row.after_sale_request_id}
    if not links:
        return [_ticket_data(row, None) for row in rows]
    linked = list(session.scalars(select(AfterSaleRequest).where(
        tuple_(AfterSaleRequest.id, AfterSaleRequest.user_id).in_(links))))
    requests = requests_data(session, linked)
    by_request = {(request["id"], request["userId"]): request for request in requests}
    return [_ticket_data(row, by_request.get((row.after_sale_request_id, row.user_id))) for row in rows]


def ticket_data(session: Session, row: Ticket) -> dict[str, Any]:
    """返回单个工单及其同用户申请上下文。

    参数：
        session：用于加载关联申请和商品的数据库会话。
        row：待转换的工单实体。
    """
    return tickets_data(session, [row])[0]


def _active_policies(session: Session, kind: str) -> list[Policy]:
    """按申请种类匹配当前有效政策，返回最近生效的至多五条。

    参数：
        session：当前只读数据库会话。
        kind：REQUEST_TYPES 支持的退款、退货或换货英文标识。
    """
    now = utc_now_naive()
    name = REQUEST_TYPES[kind]
    return list(session.scalars(select(Policy).where(
        Policy.is_active.is_(True), Policy.effective_from <= now,
        or_(Policy.effective_until.is_(None), Policy.effective_until > now),
        or_(Policy.name.contains(name, autoescape=True),
            Policy.policy_key.contains(kind, autoescape=True)),
    ).order_by(Policy.effective_from.desc(), Policy.created_at.desc(), Policy.id.desc()).limit(5)))


def policy_snapshot(policy: Policy) -> str:
    """计算政策内容、版本及生效边界的摘要，同 ID 修改后也须重新确认。

    参数：
        policy：需要生成确认快照摘要的商家政策实体。
    """
    fields = [policy.id, policy.policy_key, policy.name, policy.version, policy.content,
              bool(policy.is_active), _iso(policy.effective_from), _iso(policy.effective_until)]
    return sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _link_ticket(session: Session, user_id: str, ticket_no: str, request_id: str) -> None:
    """锁定本人公开工单并关联申请；已有其他关联时抛出 ValueError。

    参数：
        session：调用方事务会话，本函数不提交。
        user_id：工单必须属于的用户主键。
        ticket_no：需要关联的公开工单编号。
        request_id：目标申请主键，由调用方负责确认其归属。

    工单缺失时抛出 LookupError。
    """
    ticket = session.scalar(select(Ticket).where(
        Ticket.ticket_no == ticket_no, Ticket.user_id == user_id).with_for_update())
    if ticket is None:
        raise LookupError("工单不存在")
    if ticket.after_sale_request_id not in (None, request_id):
        raise ValueError("工单已关联其他申请")
    ticket.after_sale_request_id = request_id


def preview_request(session: Session, user_id: str, order_no: str, kind: str) -> dict[str, Any]:
    """返回本人订单行与适用政策；预览不授权写入，类型或订单不符时抛出异常。

    参数：
        session：调用方管理的数据库会话。
        user_id：订单所有者主键。
        order_no：需要申请售后的公开订单号。
        kind：退款、退货或换货的英文类型标识。
    """
    if kind not in REQUEST_TYPES:
        raise ValueError("不支持的申请类型")
    order = session.scalar(select(Order).where(Order.user_id == user_id, Order.order_no == order_no))
    if order is None:
        raise LookupError("订单不存在")
    items = list(session.scalars(select(OrderItem).where(OrderItem.order_id == order.id)))
    policies = _active_policies(session, kind)
    return {
        "orderId": order.id, "orderNo": order.order_no, "orderStatus": order.status,
        "items": [{"id": item.id, "name": item.product_name_snapshot,
                   "quantity": item.quantity, "lineTotal": str(item.line_total)} for item in items],
        "policies": [{"id": policy.id, "name": policy.name, "version": policy.version,
                      "content": policy.content, "snapshot": policy_snapshot(policy)} for policy in policies],
    }


def submit_request(
    session: Session, *, user_id: str, order_no: str, order_item_id: str,
    request_type: str, reason: str, policy_reference: str, submission_key: str,
    confirmed: bool, policy_snapshot_value: str, source_ticket_no: str | None = None,
    confirmation_message_id: str | None = None,
) -> tuple[AfterSaleRequest, bool]:
    """在调用方事务内锁用户与政策，复核归属和确认后创建 pending 申请。

    参数：
        session：由调用方负责提交或回滚的事务会话。
        user_id：申请用户主键，锁定该用户行以串行处理并发申请。
        order_no：必须属于该用户的公开订单号。
        order_item_id：必须属于该订单的商品行主键。
        request_type：REQUEST_TYPES 支持的申请类型。
        reason：申请原因，去除两端空白后须为 1 至 2000 字符。
        policy_reference：用户确认的政策主键，不接受 FAQ 代替授权。
        submission_key：最长 100 字符的非空幂等键，同用户重用时申请字段必须一致。
        confirmed：用户是否明确确认提交，须为真。
        policy_snapshot_value：确认时政策摘要，须与当前有效政策一致。
        source_ticket_no：可选本人公开工单号，成功或复用申请时关联该工单。
        confirmation_message_id：可选当前 streaming 助手消息主键；提供时核验上一轮确认阶段与用户原文。

    返回申请实体及是否复用已有申请。订单、商品缺失抛出 LookupError；
    内容、状态、政策或确认不符抛出 ValueError。退款不在此执行外部支付操作。
    """
    if not confirmed or request_type not in REQUEST_TYPES:
        raise ValueError("请先确认申请类型及提交意愿")
    if not reason.strip() or len(reason.strip()) > 2000:
        raise ValueError("请填写不超过 2000 字的申请原因")
    if not submission_key or len(submission_key) > 100:
        raise ValueError("缺少有效幂等键")
    session.execute(select(User.id).where(User.id == user_id).with_for_update()).scalar_one()
    duplicate = session.scalar(select(AfterSaleRequest).where(
        AfterSaleRequest.user_id == user_id, AfterSaleRequest.submission_key == submission_key))
    if duplicate is not None:
        original_order_no = session.scalar(select(Order.order_no).where(Order.id == duplicate.order_id))
        if (duplicate.request_type, duplicate.reason, duplicate.policy_reference,
            duplicate.order_item_id, original_order_no) != (
            request_type, reason.strip(), policy_reference, order_item_id, order_no):
            raise ValueError("幂等键已用于另一项申请")
        if source_ticket_no:
            _link_ticket(session, user_id, source_ticket_no, duplicate.id)
        return duplicate, True
    order = session.scalar(select(Order).where(Order.user_id == user_id, Order.order_no == order_no))
    if order is None:
        raise LookupError("订单不存在")
    item = session.scalar(select(OrderItem).where(OrderItem.id == order_item_id, OrderItem.order_id == order.id))
    if item is None:
        raise LookupError("订单商品不存在")
    if order.status in {"pending", "cancelled"}:
        raise ValueError("当前订单状态不能提交售后申请")
    # 锁政策行，避免复核与写入之间政策被并发修改；FAQ 引用不再授予写入权限。
    policy = session.scalar(select(Policy).where(Policy.id == policy_reference).with_for_update())
    now = utc_now_naive()
    if (policy is None or not policy.is_active or policy.effective_from > now
            or (policy.effective_until is not None and policy.effective_until <= now)
            or not (REQUEST_TYPES[request_type] in policy.name or request_type in policy.policy_key)
            or policy_snapshot(policy) != policy_snapshot_value):
        raise ValueError("政策已变化或失效，请重新查询并确认")
    if confirmation_message_id is not None:
        current = session.scalar(select(Message).join(Conversation).where(
            Conversation.user_id == user_id,
            Message.id == confirmation_message_id,
            Message.sender_role == "assistant", Message.status == "streaming",
        ))
        if current is None:
            raise ValueError("确认消息不存在")
        previous = session.scalar(select(Message).where(
            Message.conversation_id == current.conversation_id,
            Message.sender_role == "assistant", Message.status == "complete",
            Message.created_at < current.created_at,
        ).order_by(Message.created_at.desc()).limit(1))
        context = (previous.workflow_state or {}).get("refund") if previous else None
        if not isinstance(context, dict) or (
            context.get("stage"), context.get("order_no"), context.get("reason"),
            context.get("policy_id"), context.get("policy_snapshot")) != (
                "confirm", order_no, reason.strip(), policy_reference, policy_snapshot_value):
            raise ValueError("缺少已核对的政策与申请确认")
        user_message = session.scalar(select(Message).where(
            Message.conversation_id == current.conversation_id,
            Message.sender_role == "user", Message.created_at < current.created_at,
        ).order_by(Message.created_at.desc()).limit(1))
        if user_message is None or user_message.content.strip() != "确认提交":
            raise ValueError("请按上一轮提示明确回复“确认提交”")
    existing = session.scalar(select(AfterSaleRequest).where(
        AfterSaleRequest.user_id == user_id, AfterSaleRequest.order_id == order.id,
        or_(AfterSaleRequest.order_item_id == item.id, AfterSaleRequest.order_item_id.is_(None)),
        AfterSaleRequest.status.in_(("pending", "approved", "processing", "awaiting_external_refund")),
    ).with_for_update())
    if existing is not None:
        if existing.request_type != request_type:
            raise ValueError("该商品已有其他类型的未结束售后申请")
        if source_ticket_no:
            _link_ticket(session, user_id, source_ticket_no, existing.id)
        return existing, True
    digest = sha256(f"{user_id}:{submission_key}".encode()).hexdigest()[:32].upper()
    row = AfterSaleRequest(
        request_no="AS" + digest, user_id=user_id, order_id=order.id,
        order_item_id=item.id, request_type=request_type, reason=reason.strip(),
        status="pending", submission_key=submission_key, policy_reference=policy_reference,
    )
    session.add(row)
    session.flush()
    if source_ticket_no:
        _link_ticket(session, user_id, source_ticket_no, row.id)
    return row, False


def change_request(session: Session, request_id: str, actor_id: str, status: str,
                   note: str = "", *, user_cancel: bool = False) -> AfterSaleRequest:
    """锁定申请并按状态表推进，保存相应操作者与时间，不自行提交事务。

    参数：
        session：调用方负责提交或回滚的事务会话。
        request_id：目标售后申请主键。
        actor_id：操作人主键；用户取消时必须是申请所有者，员工身份由上层验证。
        status：目标状态，须满足 REQUEST_TRANSITIONS 及申请类型限制。
        note：处理说明；拒绝、处理中和完成状态要求非空。
        user_cancel：是否按用户取消路径验证归属，只允许转 cancelled。

    返回更新实体；缺失或用户归属不符抛出 LookupError，非法转换抛出 ValueError。
    退款只允许等待外部退款，不能在此标为 processing 或 completed。
    """
    row = session.scalar(select(AfterSaleRequest).where(AfterSaleRequest.id == request_id).with_for_update())
    if row is None or (user_cancel and row.user_id != actor_id):
        raise LookupError("申请不存在")
    if status not in REQUEST_TRANSITIONS.get(row.status, set()) or (user_cancel and status != "cancelled") or (not user_cancel and status == "cancelled"):
        raise ValueError("非法的申请状态转换")
    if row.request_type == "refund" and status in {"processing", "completed"}:
        raise ValueError("退款需由外部支付系统执行，当前不能标记为已完成")
    if row.request_type != "refund" and status == "awaiting_external_refund":
        raise ValueError("只有退款申请可进入待外部退款状态")
    if status in {"rejected", "processing", "completed"} and not note.strip():
        raise ValueError("请填写处理说明")
    now = utc_now_naive()
    row.status = status
    row.decision_note = note.strip() or row.decision_note
    if status in {"approved", "rejected"}:
        row.reviewed_by_id, row.reviewed_at = actor_id, now
    if status in {"processing", "awaiting_external_refund"}:
        row.processing_at, row.processing_by_id = now, actor_id
    if status in {"completed", "rejected", "cancelled"}:
        row.resolved_at, row.resolved_by_id = now, actor_id
    return row


def change_ticket(session: Session, ticket_id: str, actor_id: str, status: str,
                  note: str = "", after_sale_request_id: str | None = None) -> Ticket:
    """锁定工单并核验接手员工后推进状态，解决时向同用户会话追加完成提醒。

    参数：
        session：调用方管理的事务会话，本函数不提交。
        ticket_id：需要变更的工单主键。
        actor_id：操作员工主键；首次接手后只有该员工可继续处理。
        status：目标状态，须满足 TICKET_TRANSITIONS。
        note：本次处理结果；解决或关闭时须有本次或已有说明。
        after_sale_request_id：可选同用户售后申请主键，不能替换已有其他申请关联。

    返回更新实体；资源缺失抛出 LookupError，状态、归属或说明冲突抛出 ValueError。
    """
    row = session.scalar(select(Ticket).where(Ticket.id == ticket_id).with_for_update())
    if row is None:
        raise LookupError("工单不存在")
    if status not in TICKET_TRANSITIONS.get(row.status, set()):
        raise ValueError("非法的工单状态转换")
    if after_sale_request_id:
        request = session.scalar(select(AfterSaleRequest).where(
            AfterSaleRequest.id == after_sale_request_id,
            AfterSaleRequest.user_id == row.user_id))
        if request is None:
            raise LookupError("关联申请不存在")
        if row.after_sale_request_id and row.after_sale_request_id != request.id:
            raise ValueError("工单已关联其他申请")
    if row.status == "open":
        if status != "in_progress" or row.assigned_staff_id not in (None, actor_id):
            raise ValueError("工单已由其他员工接手")
        row.assigned_staff_id, row.accepted_at = actor_id, utc_now_naive()
    elif row.assigned_staff_id != actor_id:
        raise ValueError("仅接手员工可处理工单")
    if status in {"resolved", "closed"} and not note.strip() and not row.resolution_note:
        raise ValueError("请填写处理结果")
    if after_sale_request_id:
        row.after_sale_request_id = request.id
    row.status = status
    row.resolution_note = note.strip() or row.resolution_note
    if status == "resolved":
        now = utc_now_naive()
        row.resolved_at = now
        conversation = session.get(Conversation, row.conversation_id)
        if conversation is not None and conversation.user_id == row.user_id:
            reminder = Message(conversation_id=row.conversation_id, sender_role="assistant",
                               content=TICKET_RESOLUTION_REMINDER, status="complete", created_at=now)
            session.add(reminder)
            conversation.last_message_preview = TICKET_RESOLUTION_REMINDER[:120]
            conversation.updated_at = now
    if status == "closed":
        row.closed_at, row.closed_by_id = utc_now_naive(), actor_id
    return row
