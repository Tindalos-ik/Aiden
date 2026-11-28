"""拆分本轮客服诉求，复核意图、原话与目标组合，并授予逐项工具或人工路由权限。"""

import json
import logging
from typing import Any

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError
from langgraph.graph.state import StateNode

from app.agent.intent import (
    IntentClassification,
    MULTI_REQUEST_PROMPT,
    SemanticExtraction,
    SupportRequest,
    SupportRequests,
)
from app.agent.messages import _contains_exact_identifier, _content_as_text, _latest_user_text
from app.agent.order_routing import _semantic_route
from app.agent.order_selection import _parse_order_list, _previous_order_list
from app.agent.prompt import _FALLBACK_REPLY, _INTENT_FORMAT_REPLY, _TOO_MANY_REQUESTS
from app.agent.refund import _route_refund_request
from app.agent.service_intent import ServiceExtraction
from app.agent.state import SupportState
from app.config.settings import settings


logger = logging.getLogger(__name__)

_SERVICE_TOOL_BY_GOAL = {
    "policy": "search_faq",
    "after_sale_status": "query_after_sale",
    "ticket_status": "query_ticket",
    "create_ticket": "create_ticket",
}

_MIN_INTENT_CONFIDENCE = 0.55

_REQUEST_GOALS = {
    "order": {"order"},
    "logistics": {"logistics"},
    "product": {"product"},
    "refund_return": {"policy", "after_sale_status", "ticket_status", "create_ticket"},
    "after_sales": {"policy", "after_sale_status", "ticket_status", "create_ticket"},
    "complaint": {"ticket_status", "create_ticket"},
    "human": {"ticket_status", "other"},
    "smalltalk": {"smalltalk"},
    "other": {"other"},
}

def _service_route(
    classification: IntentClassification, result: ServiceExtraction, messages: list[BaseMessage]
) -> dict[str, Any]:
    """将服务目标映射到固定工具，并清除未出现在本轮原文中的业务编号。

    参数：
        classification：已核对的意图和置信度，保留在服务语义状态中。
        result：政策、售后或工单处理目标及候选编号的结构化结果。
        messages：当前会话消息，用最近用户原文逐字核验完整业务编号。

    返回语义状态、补全问题与固定工具白名单，不执行工具。
    """
    current_text = _latest_user_text(messages)
    data = result.model_dump()
    for key in ("order_no", "request_no", "ticket_no"):
        value = data[key]
        if not value or not _contains_exact_identifier(current_text, value):
            data[key] = None
    return {
        "semantic_result": {
            "classification": classification.model_dump(),
            "service": data,
        },
        "completed_question": data["completed_question"].strip(),
        "allowed_tools": [_SERVICE_TOOL_BY_GOAL[result.goal]],
        "direct_reply": "",
        "order_lookup_pending": False,
    }

def _route_request(
    request: SupportRequest, messages: list[BaseMessage],
    same_turn_order_options: list[str] | None = None,
    refund_context: dict[str, str] | None = None,
) -> dict[str, Any]:
    """按已核对的业务目标选择订单查询、知识、服务或退款处理分支。

    参数：
        request：当前独立诉求，包含意图、处理目标、实体与澄清信息。
        messages：会话消息，用于原文核验和订单引用解析。
        same_turn_order_options：前序诉求本轮已核验的订单选项，供列表选择复用。
        refund_context：上一条已保存助手消息恢复的退款状态；缺省按无上下文处理。

    返回当前项的状态增量，必要编号或问题不清楚时收回相应工具权限。
    """
    if request.goal == "other":
        return {"allowed_tools": [], "direct_reply": _FALLBACK_REPLY}
    if request.intent == "refund_return" and request.goal == "create_ticket":
        return _route_refund_request(request, messages, same_turn_order_options,
                                     refund_context or {})
    classification = IntentClassification(intent=request.intent, cofidence=request.cofidence)
    if request.goal in {"order", "logistics", "product", "smalltalk"}:
        extraction = SemanticExtraction.model_validate(request.model_dump(include={
            "completed_question", "entities", "needs_clarification", "clarification_question",
        }))
        return _semantic_route(
            classification, extraction, messages,
            same_turn_order_options=same_turn_order_options,
        )
    service = ServiceExtraction(
        goal=request.goal,
        completed_question=request.completed_question,
        order_no=request.entities.order_no,
        request_no=request.request_no,
        ticket_no=request.ticket_no,
    )
    routed = _service_route(classification, service, messages)
    if request.needs_clarification and request.goal in {"after_sale_status", "create_ticket"}:
        routed["allowed_tools"] = []
        routed["direct_reply"] = "请补充这项请求所需的完整业务编号或具体问题。"
    return routed


def _unrecognized_turn(reply: str) -> dict[str, Any]:
    """关闭本轮业务工具，将识别失败或超限提示交给最终生成节点。

    参数：
        reply：向用户展示的固定提示。
    """
    return {"requests": [], "request_index": 0, "request_results": [], "direct_reply": reply}


def _structured_messages(
    messages: list[BaseMessage], prompt: str, schema: type[SupportRequests],
) -> list[BaseMessage]:
    """构造只含阶段提示、结构定义与非系统历史的识别输入，不提供业务工具。

    参数：
        messages：供识别参考的消息列表，原有系统消息会被移除。
        prompt：当前结构化识别阶段的受控提示文本。
        schema：提供 JSON Schema 的结果模型类，用于限制模型输出字段和类型。
    """
    history = [message for message in messages if not isinstance(message, SystemMessage)]
    instruction = (
        prompt
        + "\n\n只输出一个符合以下 JSON Schema 的 JSON 对象，不要添加 Markdown 或说明：\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )
    return [SystemMessage(content=instruction), *history]

def make_recognize_intent(json_model: Runnable[LanguageModelInput, BaseMessage]) -> StateNode[SupportState, None]:
    """绑定非流式 JSON 模型，创建有序多诉求识别节点。

    参数：
        json_model：已绑定 JSON 响应格式的识别模型，不用于向客户端流式输出正文。
    """
    async def recognize_intent(state: SupportState) -> dict[str, Any]:
        """先识别本轮原话，格式失败重试一次，必要时借助历史理解指代。

        参数：
            state：含会话消息及已恢复退款上下文的图状态。

        发送识别进度；超过四项或多诉求缺少可信原话片段时返回固定提示，
        正常时初始化诉求列表、结果和本轮查询缓存。
        """
        await adispatch_custom_event(
            "support_progress", {"stage": "recognition", "message": "正在识别您的服务诉求"}
        )
        history = state["messages"]
        current_text = _latest_user_text(history)
        current = HumanMessage(content=current_text)
        current_only = _structured_messages([current], MULTI_REQUEST_PROMPT, SupportRequests)
        cost_config = {
            "metadata": {"cost_bucket": "intent_classification"},
            "run_name": "cost_bucket_intent_classification",
        } if settings.langfuse_enabled else None
        for attempt in (1, 2):
            if attempt == 2:
                current_only[0] = SystemMessage(content=(
                    str(current_only[0].content)
                    + "\n请修正上次响应，输出符合字段约束的完整 JSON 对象。"
                ))
            response = await json_model.ainvoke(current_only, config=cost_config)
            try:
                requests = SupportRequests.model_validate_json(_content_as_text(response.content))
            except ValidationError as exc:
                # 仅记录错误类型和字段位置；直接使用 schema 的数量错误，无需再解析 JSON。
                issues = exc.errors(include_input=False)
                logger.warning("Intent result rejected (attempt %d): %s", attempt, [
                    f"{'.'.join(map(str, issue['loc']))}:{issue['type']}" for issue in issues[:5]
                ])
                if any(issue["loc"] == ("requests",) and issue["type"] == "too_long" for issue in issues):
                    return _unrecognized_turn(_TOO_MANY_REQUESTS)
            else:
                break
        else:
            return _unrecognized_turn(_INTENT_FORMAT_REPLY)

        # 只有订单指代、退款续办或本轮表达不明时才带历史重试。
        if len(history) > 2 and (
            state.get("refund_context")
            or _previous_order_list(history) is not None
            or any(item.intent == "other" or item.needs_clarification for item in requests.requests)
        ):
            response = await json_model.ainvoke(
                _structured_messages(history, MULTI_REQUEST_PROMPT, SupportRequests), config=cost_config,
            )
            try:
                requests = SupportRequests.model_validate_json(_content_as_text(response.content))
            except ValidationError:
                logger.warning("Contextual intent result rejected; using current-message result")
        if len(requests.requests) > 1 and any(
            not item.original_question_quote or item.original_question_quote.strip() not in current_text
            for item in requests.requests
        ):
            # 多诉求必须能追溯到本轮各自的原话片段。
            return _unrecognized_turn(_INTENT_FORMAT_REPLY)
        recognized_intents = [
            {"intent": item.intent, "goal": item.goal} for item in requests.requests
        ]
        if settings.langfuse_enabled:
            from langfuse import get_client

            get_client().update_current_trace(metadata={"recognized_intents": recognized_intents})
        return {
            "requests": [item.model_dump() for item in requests.requests],
            "request_index": 0, "request_results": [], "query_cache": [],
            "direct_reply": "",
        }

    return recognize_intent


def route_intent(state: SupportState) -> dict[str, Any]:
    """复核当前诉求的目标、置信度和操作原话，再授予工具或人工路由权限。

    参数：
        state：含有序诉求、当前索引、前序结果、查询缓存及退款上下文的图状态。

    返回当前项的状态增量；人工队列变更留待答复保存事务提交，
    每轮最多尝试一次登记工单，并在切换到非退款办理项时清除退款授权。
    """
    requests = state.get("requests", [])
    index = state.get("request_index", 0)
    if index >= len(requests):
        return {"allowed_tools": []}

    messages = state["messages"]
    # 每项从关闭工具权限和空引用开始；后面的路由仅开放当前目标所需的工具。
    base = {
        "allowed_tools": [], "handoff_requested": False, "citations": [],
        "request_tool_start": len(messages), "cached_tool_hit": False,
    }
    try:
        request = SupportRequest.model_validate(requests[index])
    except ValidationError:
        return {**base, "direct_reply": _FALLBACK_REPLY}
    if request.goal not in _REQUEST_GOALS[request.intent] or (
        request.cofidence < _MIN_INTENT_CONFIDENCE and request.intent != "smalltalk"
    ):
        logger.warning(
            "Intent route rejected: intent=%s goal=%s confidence=%.2f",
            request.intent, request.goal, request.cofidence,
        )
        return {**base, "direct_reply": _FALLBACK_REPLY}
    if request.intent == "other":
        logger.warning("Intent classified as other: goal=%s confidence=%.2f", request.goal, request.cofidence)

    transfer = request.intent == "human" and request.goal == "other"
    register_ticket = request.goal == "create_ticket" and request.intent != "refund_return"
    if transfer or register_ticket:
        quote = (request.action_quote or "").strip()
        if not quote or quote not in _latest_user_text(messages):
            return {**base, "direct_reply": (
                "请明确说明是否需要转接人工客服。" if transfer
                else "请明确说明是否需要我登记人工处理工单。"
            )}
        if transfer:
            # 队列状态在 save_answer 的事务内提交。
            return {**base, "handoff_requested": True,
                    "direct_reply": "已进入人工客服队列，客服接单后会在本会话回复。"}
    if request.goal == "create_ticket" and any(
        cached.get("name") == "create_ticket" for cached in state.get("query_cache", [])
    ):
        return {**base, "direct_reply": "本轮已尝试登记一项处理请求；其他办理诉求请另发一条消息。"}

    same_turn_order_options = next((
        options
        for result in reversed(state.get("request_results", []))
        if (options := _parse_order_list(result.get("direct_reply", ""))) is not None
    ), None)
    routed = _route_request(
        request, messages,
        same_turn_order_options=same_turn_order_options,
        refund_context=state.get("refund_context", {}),
    )
    if request.intent != "refund_return" or request.goal != "create_ticket":
        routed.update(refund_phase="", refund_authorized=False, refund_order_no="", refund_reason="", refund_policy_id="")
    return {**base, **routed}
