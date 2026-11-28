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

from app.agent.messages import _content_as_text, _latest_user_text, tool_payload
from app.agent.prompt import _KNOWLEDGE_REFUSAL
from app.agent.state import SupportState
from app.config.rag import rag_settings
from app.config.settings import settings


def faq_tool_message(messages: list[BaseMessage], start: int) -> ToolMessage | None:
    """在路由阶段只定位当前诉求最近的知识工具消息，证据节点再读取正文。

    参数：
        messages：含模型和工具消息的图消息序列。
        start：当前诉求工具消息的起始索引，排除前序诉求的检索结果。
    """
    return next((message for message in reversed(messages[start:])
                 if isinstance(message, ToolMessage) and message.name == "search_faq"), None)


def finite_rerank_score(value: object) -> int | float | None:
    """提供证据审核和检索快照共同使用的有效重排分数。

    参数：
        value：工具返回的 score，非精排为空；布尔值及非有限数值也按空处理。
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def evidence_rejection(raw: str) -> str | None:
    """读取证据自评结果；只有 JSON 对象中布尔值 true 可以打开闸门。

    参数：
        raw：模型返回的文本，兼容包有 Markdown 代码围栏的 JSON。
    """
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        return "证据充分性自评结果无法解析"
    if not isinstance(verdict, dict):
        return "模型判断证据不足"
    if verdict.get("sufficient") is not True:
        return str(verdict.get("reason") or "模型判断证据不足")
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

        返回引用快照或受控拒答与知识不足记录；缺少当前项的检索消息时报告图状态异常。
        """
        messages = state["messages"]
        message = faq_tool_message(messages, state["request_tool_start"])
        if message is None:
            raise RuntimeError("证据审核缺少当前诉求的检索结果。")
        payload = tool_payload(message)
        request = state["requests"][state["request_index"]]
        await adispatch_custom_event(
            "support_progress", {"stage": "validation", "message": "正在核验证据是否足以回答"}
        )
        original = request["completed_question"].strip() or _latest_user_text(messages)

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
        highest_score = max((score for item in results
                             if (score := finite_rerank_score(item.get("score"))) is not None), default=None)
        threshold = (evaluation.get("threshold", rag_settings.online_min_rerank_score)
                     if evaluation is not None else rag_settings.online_min_rerank_score)
        if highest_score is not None and highest_score < threshold:
            return refuse(
                "retrieval_low_confidence",
                f"最高重排分数 {highest_score:.3f} 低于阈值 {threshold:.2f}",
            )

        check_messages = [
            SystemMessage(content=(
                "你是知识证据充分性检查器。只判断给定证据能否直接回答用户问题，不能使用常识或模型记忆补足。"
                "型号、时间、金额、条件不一致时必须判不能。只输出合法 JSON，"
                '包含布尔字段 "sufficient" 和简短原因字段 "reason"。'
            )),
            HumanMessage(content=json.dumps({"question": original, "evidence": results}, ensure_ascii=False)),
        ]
        cost_intent = request["intent"]
        check = await model.ainvoke(check_messages, config={
            "metadata": {"cost_intent": cost_intent},
            "run_name": f"cost_intent_{cost_intent}",
        } if settings.langfuse_enabled else None)
        # 模型调用故障由 SSE 错误边界处理；只有返回的判定文本能成为证据审核结果。
        if (reason := evidence_rejection(_content_as_text(check.content))) is not None:
            return refuse("generation_insufficient_knowledge", reason)
        return {"citations": _citation_rows(results)}

    return assess_knowledge
