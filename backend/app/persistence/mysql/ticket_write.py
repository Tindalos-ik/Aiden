"""工单登记写入；只操作已有的 tickets 表。"""

from __future__ import annotations

from hashlib import sha256
from typing import NamedTuple

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.persistence.mysql.database import get_session_factory
from app.persistence.mysql.models import Conversation, Message, Ticket


class TicketSummary(NamedTuple):
    """工具可公开的工单字段，不包含数据库主键或身份。"""

    ticket_no: str
    status: str
    issue_type: str
    already_exists: bool = False


def _ticket_no(assistant_message_id: str) -> str:
    """从助手消息生成稳定公开工单号，不暴露内部消息 ID。

    参数：
        assistant_message_id：决定幂等工单编号的助手消息主键。
    """
    return "TK" + sha256(assistant_message_id.encode("utf-8")).hexdigest()[:32].upper()


def _owned_ticket(
    session: Session, ticket_no: str, conversation_id: str, user_id: str
) -> Ticket | None:
    """同时按公开编号、会话和用户读取工单，未匹配返回 None。

    参数：
        session：当前查询使用的数据库会话。
        ticket_no：精确匹配的公开工单编号。
        conversation_id：工单必须关联的会话主键。
        user_id：工单必须属于的用户主键。
    """
    return session.scalar(
        select(Ticket).where(
            Ticket.ticket_no == ticket_no,
            Ticket.conversation_id == conversation_id,
            Ticket.user_id == user_id,
        )
    )


def _register_ticket(
    session: Session,
    *,
    ticket_no: str,
    user_id: str,
    conversation_id: str,
    assistant_message_id: str,
    issue_type: str,
    description: str,
) -> TicketSummary:
    """在调用方事务内核验助手归属，复用已有工单或新增 open 工单并刷新主键。

    参数：
        session：调用方持有的写事务会话，本函数不自行提交。
        ticket_no：由助手消息确定的公开幂等编号。
        user_id：工单及会话所有者的用户主键。
        conversation_id：工单来源会话主键。
        assistant_message_id：必须属于该用户该会话的助手消息主键。
        issue_type：已由上层校验的工单问题类别。
        description：需要工作人员处理的问题描述。

    返回公开工单摘要；归属缺失抛出 LookupError。
    """
    # 注入状态也必须在写入边界核验，防止错配状态把工单登记到其他会话。
    owned_assistant = session.scalar(
        select(Message.id)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
            Message.id == assistant_message_id,
            Message.conversation_id == conversation_id,
            Message.sender_role == "assistant",
        )
    )
    if owned_assistant is None:
        raise LookupError("会话或助手消息不存在")

    existing = _owned_ticket(session, ticket_no, conversation_id, user_id)
    if existing is not None:
        return TicketSummary(existing.ticket_no, existing.status, existing.issue_type, True)

    ticket = Ticket(
        ticket_no=ticket_no,
        conversation_id=conversation_id,
        user_id=user_id,
        issue_type=issue_type,
        description=description,
        status="open",
    )
    session.add(ticket)
    session.flush()
    return TicketSummary(ticket.ticket_no, ticket.status, ticket.issue_type)


def create_user_ticket(
    *,
    user_id: str,
    conversation_id: str,
    assistant_message_id: str,
    issue_type: str,
    description: str,
) -> TicketSummary:
    """核验会话和助手消息归属后登记待处理工单。

    工单号由助手消息 ID 决定。相同消息再次执行返回已有工单，并发同消息由
    唯一键兜底。不更新会话状态，也不创建退款退货申请或人工接单记录。

    参数：
        user_id：工单所属用户主键。
        conversation_id：产生工单的用户会话主键。
        assistant_message_id：本轮助手消息主键，用于归属核验及幂等编号。
        issue_type：须为 after_sales、complaint 或 human，正式售后申请走独立路径。
        description：原样写入工单的问题描述。
    """
    if issue_type not in {"after_sales", "complaint", "human"}:
        raise ValueError("该诉求应使用正式售后申请路径")
    ticket_no = _ticket_no(assistant_message_id)
    try:
        with get_session_factory().begin() as session:
            return _register_ticket(
                session,
                ticket_no=ticket_no,
                user_id=user_id,
                conversation_id=conversation_id,
                assistant_message_id=assistant_message_id,
                issue_type=issue_type,
                description=description,
            )
    except IntegrityError:
        # 并发重试可能同时通过预检查；唯一键失败后开启新事务读取赢家。
        with get_session_factory()() as session:
            existing = _owned_ticket(session, ticket_no, conversation_id, user_id)
            if existing is None:
                raise
            return TicketSummary(existing.ticket_no, existing.status, existing.issue_type, True)
