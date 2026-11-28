"""收尾单项诉求，冻结工具证据与检索快照，推进索引并清除不可跨项复用的权限。"""

from typing import Any

from langchain_core.messages import ToolMessage

from app.agent.messages import _latest_user_text, tool_payload
from app.agent.nodes.knowledge import finite_rerank_score
from app.agent.state import SupportState


def _retrieval_snapshot(
    payload: dict[str, Any] | None, original: str, question: str,
) -> dict[str, Any]:
    """冻结本项检索状态、查询和有序证据，供反馈与问题池复用。

    参数：
        payload：本项知识工具结果；没有执行检索时为 None。
        original：核对后的用户原问片段。
        question：实际传给知识工具的补全问题。
    """
    snapshot = {
        "original_question": original,
        "retrieval_query": None,
        "retrieval_status": "not_searched",
        "retrieval_snapshot": [],
    }
    if payload is None:
        return snapshot
    snapshot.update(
        retrieval_query=question.strip()[:500],
        retrieval_status="searched" if payload.get("status") == "ok" else "error",
        retrieval_snapshot=[
            {
                "rank": rank,
                "chunk_id": str(row.get("chunkId") or ""),
                "content": str(row.get("answer") or ""),
                "source": row.get("sourcePath") or row.get("sourceUrl") or "FAQ",
                "section": str(row.get("sectionPath") or ""),
                "score": finite_rerank_score(row.get("score")),
            }
            for rank, row in enumerate(payload.get("results", []), 1)
            if isinstance(row, dict)
        ],
    )
    return snapshot


def finish_request(state: SupportState) -> dict[str, Any]:
    """冻结当前项的工具事实、引用和退款阶段，推进到下一项诉求。

    参数：
        state：含当前诉求索引、工具消息起点及各节点处理结果的图状态。

    返回追加后的结果列表与重置状态；工具 JSON 非法时记录错误状态，
    当前索引已超出诉求列表时返回空更新。检索快照保留有限数值分数，排除布尔值和非有限值。
    """
    index = state.get("request_index", 0)
    requests = state.get("requests", [])
    if index >= len(requests):
        return {}
    request = requests[index]
    messages = state["messages"]
    question = request["completed_question"]
    tool_results = [
        {"name": message.name, "payload": tool_payload(message)}
        for message in messages[state["request_tool_start"]:]
        if isinstance(message, ToolMessage)
    ]
    faq_payload = next((
        tool["payload"] for tool in reversed(tool_results) if tool["name"] == "search_faq"
    ), None)
    source_text = _latest_user_text(messages)
    # 多诉求只保存可逐字核对的原话片段，防止把检索证据归到其他诉求。
    quote = (request.get("original_question_quote") or "").strip()
    if quote and quote in source_text:
        original = quote
    else:
        original = source_text if len(requests) == 1 else question.strip()
    result = {
        "question": question,
        "intent": request["intent"],
        "goal": request["goal"],
        "direct_reply": state.get("direct_reply", ""),
        "tools": tool_results,
        "retrieval": _retrieval_snapshot(faq_payload, original, question),
        "citations": state.get("citations", []),
        "handoff": state.get("handoff_requested", False),
        "low_confidence": state.get("request_low_confidence"),
        "refund_phase": state.get("refund_phase", ""),
        "refund_order_no": state.get("refund_order_no", ""),
        "refund_reason": state.get("refund_reason", ""),
        "refund_policy_id": state.get("refund_policy_id", ""),
        "refund_policy_snapshot": state.get("refund_policy_snapshot", ""),
        "refund_request_type": state.get("refund_request_type", "refund"),
    }
    return {
        "request_results": [*state.get("request_results", []), result],
        "request_index": index + 1,
        "allowed_tools": [],
        "direct_reply": "",
        "citations": [],
        "request_low_confidence": None,
        "handoff_requested": False,
        "refund_authorized": False,
        "refund_phase": "",
        "refund_policy_id": "",
    }
