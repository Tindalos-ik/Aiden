"""退款对话的正式申请写入工具；参数由服务端图状态构造。"""

import json
from hashlib import sha256
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from sqlalchemy import select

from app.persistence.mysql.database import get_session_factory
from app.persistence.mysql.models import Order, OrderItem
from app.persistence.mysql.service_workflow import preview_request, submit_request
from app.services.tools._results import _DATABASE_UNAVAILABLE, log_tool_failure


@tool
def query_refund_policy(
    order_no: str,
    user_id: Annotated[str, InjectedState("user_id")],
) -> str:
    """只读取本人订单可用的当前有效商家退款政策；示例知识文档不授予提交权限。

    参数：
        order_no：需要预览退款政策的本人订单号。
        user_id：由已认证图状态注入的当前用户标识。

    返回政策 JSON；订单不可用与查询故障分别返回 invalid 和 error。
    """
    try:
        with get_session_factory()() as session:
            preview = preview_request(session, user_id, order_no, "refund")
            policies = preview["policies"]
        return json.dumps({"status": "ok", "policies": policies}, ensure_ascii=False)
    except LookupError:
        return json.dumps({"status": "invalid", "policies": []}, ensure_ascii=False)
    except _DATABASE_UNAVAILABLE as exc:
        log_tool_failure("query_refund_policy", exc)
        return json.dumps({"status": "error", "policies": []}, ensure_ascii=False)


@tool
def submit_after_sale(
    order_no: str,
    reason: str,
    policy_id: str,
    policy_snapshot: str,
    user_id: Annotated[str, InjectedState("user_id")],
    conversation_id: Annotated[str, InjectedState("conversation_id")],
    assistant_message_id: Annotated[str, InjectedState("assistant_message_id")],
    refund_authorized: Annotated[bool, InjectedState("refund_authorized")],
) -> str:
    """只在上一轮有效商家政策和本轮明确确认均被服务端核验后提交退款申请。

    参数：
        order_no：当前用户需要退款的订单号。
        reason：提交给售后工作流的退款原因。
        policy_id：上一轮已展示并确认的商家政策引用。
        policy_snapshot：已确认政策内容的快照，用于核对政策是否变化。
        user_id：已认证图状态注入的当前用户标识。
        conversation_id：图状态注入的会话标识，用于生成幂等提交键。
        assistant_message_id：本轮助手消息标识，关联确认并参与幂等提交键。
        refund_authorized：服务端图状态注入的确认结果，必须严格为 True。

    在事务中仅为单商品订单提交退款，返回申请号与重复提交标志；失败时回滚。
    """
    if refund_authorized is not True:
        return json.dumps({"status": "invalid", "message": "尚未确认提交申请"}, ensure_ascii=False)
    try:
        with get_session_factory().begin() as session:
            order = session.scalar(select(Order).where(Order.user_id == user_id, Order.order_no == order_no))
            if order is None:
                raise LookupError("订单不存在")
            items = list(session.scalars(select(OrderItem).where(OrderItem.order_id == order.id)))
            if len(items) != 1:
                raise ValueError("该订单包含多件商品，请在售后申请页面选择具体商品后提交")
            key = "dialogue:" + sha256(f"{conversation_id}:{assistant_message_id}".encode()).hexdigest()
            row, repeated = submit_request(
                session, user_id=user_id, order_no=order_no, order_item_id=items[0].id,
                request_type="refund", reason=reason, policy_reference=policy_id,
                policy_snapshot_value=policy_snapshot,
                submission_key=key, confirmed=True,
                confirmation_message_id=assistant_message_id,
            )
            return json.dumps({"status": "ok", "request_no": row.request_no,
                               "request_status": row.status, "already_exists": repeated}, ensure_ascii=False)
    except (LookupError, ValueError) as exc:
        status = "policy_changed" if str(exc) == "政策已变化或失效，请重新查询并确认" else "invalid"
        return json.dumps({"status": status, "message": str(exc)}, ensure_ascii=False)
    except _DATABASE_UNAVAILABLE as exc:
        log_tool_failure("submit_after_sale", exc)
        return json.dumps({"status": "error", "message": "申请提交暂时失败，请稍后重试"}, ensure_ascii=False)
