"""审核当前诉求的知识召回分数与证据充分性，生成引用快照或知识不足记录。"""

import json
import math
import re
from typing import Any

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.graph.state import StateNode

from app.agent.messages import _content_as_text, _latest_user_text
from app.agent.prompt import _KNOWLEDGE_REFUSAL
from app.agent.state import SupportState
from app.config.rag import rag_settings
from app.config.settings import settings


def _faq_tool_payload(messages: list[BaseMessage], start: int = 0) -> dict[str, Any] | None:
    """倒序读取指定消息范围内最近的知识检索结果，解析错误转为错误状态。

    参数：
        messages：含模型和工具消息的图消息序列；历史消息不会加载为 ToolMessage。
        start：当前诉求工具消息的起始索引，防止误用前序诉求的检索结果。

    没有 search_faq 消息时返回 None。
    """
    for message in reversed(messages[start:]):
        if isinstance(message, ToolMessage) and message.name == "search_faq":
            try:
                payload = json.loads(_content_as_text(message.content))
            except (TypeError, ValueError):
                return {"status": "error", "results": []}
            return payload if isinstance(payload, dict) else {"status": "error", "results": []}
    return None

def _citation_rows(results: list[dict[str, Any]]) -> list[dict[str, object]]:
    """将知识结果转换为可持久化、可在消息历史展示的来源快照。

    参数：
        results：按工具返回顺序排列的知识条目；缺少 chunkId 的条目不生成引用行。

    编号沿用原始列表位置，从 1 开始，保留内容、章节及本地或网络来源。
    """
    return [
        {
            "number": index,
            "chunkId": str(item["chunkId"]),
            "sectionPath": str(item.get("sectionPath") or ""),
            "content": str(item.get("answer") or ""),
            "sourcePath": item.get("sourcePath"),
            "sourceUrl": item.get("sourceUrl"),
        }
        for index, item in enumerate(results, 1)
        if item.get("chunkId")
    ]


def make_assess_knowledge(model: Runnable[LanguageModelInput, BaseMessage], evaluation: dict[str, Any] | None) -> StateNode[SupportState, None]:
    """绑定模型和检索阈值，创建生成回答之前的知识证据审核节点。

    参数：
        model：判断证据能否直接回答当前问题的模型，调用时不提供业务工具。
        evaluation：可选评估配置，threshold 可覆盖在线最低重排分数。
    """
    async def assess_knowledge(state: SupportState) -> dict[str, Any]:
        """依次检查检索状态、有效分数和模型充分性结论，未通过时关闭知识答复。

        参数：
            state：含当前诉求、消息起点及知识检索结果的图状态。

        返回引用快照或受控拒答与知识不足记录；没有知识工具结果则不更新状态。
        """
        payload = _faq_tool_payload(state.get("messages", []), state.get("request_tool_start", 0))
        if payload is None:
            return {}
        await adispatch_custom_event(
            "support_progress", {"stage": "validation", "message": "正在核验证据是否足以回答"}
        )
        original = (
            state["requests"][state["request_index"]]["completed_question"].strip()
            or _latest_user_text(state.get("messages", []))
        )

        def refuse(entrypoint: str, reason: str) -> dict[str, Any]:
            """生成拒答状态及待记录的问题信息，不在此处写入问题池。

            参数：
                entrypoint：知识不足发生阶段的固定标识。
                reason：拒答的具体依据，来自检索检查或模型证据判断。
            """
            return {
                "direct_reply": _KNOWLEDGE_REFUSAL,
                "citations": [],
                "request_low_confidence": {
                    "original_question": original,
                    "entrypoint": entrypoint,
                    "reason": reason,
                },
            }

        if payload.get("status") != "ok":
            return {"direct_reply": "抱歉，知识检索暂时不可用，请稍后重试。", "citations": []}
        results = [item for item in payload.get("results", []) if isinstance(item, dict)]
        if not results:
            return refuse("retrieval_low_confidence", "知识库没有召回可用的证据")
        # 非重排检索的 score 为 None；只对可用的 rerank 分数应用该阈值。
        scores = [
            item["score"] for item in results
            if isinstance(item.get("score"), (int, float))
            and not isinstance(item["score"], bool)
            and math.isfinite(item["score"])
        ]
        highest_score = max(scores) if scores else None
        threshold = (evaluation.get("threshold", rag_settings.online_min_rerank_score)
                     if evaluation is not None else rag_settings.online_min_rerank_score)
        if highest_score is not None and highest_score < threshold:
            return refuse(
                "retrieval_low_confidence",
                f"最高重排分数 {highest_score:.3f} 低于阈值 {threshold:.2f}",
            )

        question = original
        check_messages = [
            SystemMessage(content=(
                "你是知识证据充分性检查器。只判断给定证据能否直接回答用户问题，不能使用常识或模型记忆补足。"
                "型号、时间、金额、条件不一致时必须判不能。只输出合法 JSON，"
                '包含布尔字段 "sufficient" 和简短原因字段 "reason"。'
            )),
            HumanMessage(content=json.dumps({"question": question, "evidence": results}, ensure_ascii=False)),
        ]
        try:
            cost_intent = state["requests"][state["request_index"]]["intent"]
            check = await model.ainvoke(
                check_messages,
                config=(
                    {
                        "metadata": {"cost_intent": cost_intent},
                        "run_name": f"cost_intent_{cost_intent}",
                    }
                    if settings.langfuse_enabled else None
                ),
            )
            raw = _content_as_text(check.content).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
            verdict = json.loads(raw)
            if not isinstance(verdict, dict) or verdict.get("sufficient") is not True:
                reason = str(verdict.get("reason") or "模型判断证据不足") if isinstance(verdict, dict) else "模型判断证据不足"
                return refuse("generation_insufficient_knowledge", reason)
        except (TypeError, ValueError):
            return refuse("generation_insufficient_knowledge", "证据充分性自评结果无法解析")
        return {"citations": _citation_rows(results)}

    return assess_knowledge
