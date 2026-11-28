"""将当前用户的客服诉求登记为待处理工单。"""

from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from app.persistence.mysql.ticket_write import create_user_ticket
from app.services.tools._results import _DATABASE_UNAVAILABLE, json_result, log_tool_failure

_ISSUE_TYPES = frozenset({"after_sales", "complaint", "human"})
_TOOL_ERROR = "工单登记暂时无法完成，请稍后重试。"


@tool
def create_ticket(
    issue_type: str,
    description: str,
    user_id: Annotated[str, InjectedState("user_id")],
    conversation_id: Annotated[str, InjectedState("conversation_id")],
    assistant_message_id: Annotated[str, InjectedState("assistant_message_id")],
) -> str:
    """登记无法直接办理的售后异常、投诉或人工请求，返回工单号、状态和类型。

    身份和本轮助手消息由已认证的图状态注入，不接受模型填写。
    登记只产生待处理工单，不代表退款、退货或换货申请已提交。

    参数：
        issue_type：工单类型，仅允许售后异常、投诉或人工请求对应的固定标识。
        description：诉求描述，去除首尾空白后须非空且不超过四千字符。
        user_id：已认证图状态注入的当前用户标识。
        conversation_id：图状态注入的所属会话标识。
        assistant_message_id：图状态注入的本轮助手消息标识，用于关联登记操作。
    """
    if issue_type not in _ISSUE_TYPES:
        return json_result({"status": "invalid", "message": "不支持该工单类型。"})
    normalized_description = description.strip()
    if not normalized_description or len(normalized_description) > 4000:
        return json_result({"status": "invalid", "message": "请提供不超过 4000 字的诉求描述。"})

    try:
        ticket = create_user_ticket(
            user_id=user_id,
            conversation_id=conversation_id,
            assistant_message_id=assistant_message_id,
            issue_type=issue_type,
            description=normalized_description,
        )
        return json_result(
            {
                "status": "ok",
                "ticket_no": ticket.ticket_no,
                "ticket_status": ticket.status,
                "issue_type": ticket.issue_type,
                "already_exists": ticket.already_exists,
            }
        )
    except (LookupError, *_DATABASE_UNAVAILABLE) as exc:
        log_tool_failure("create_ticket", exc)
        return json_result({"status": "error", "message": _TOOL_ERROR})
