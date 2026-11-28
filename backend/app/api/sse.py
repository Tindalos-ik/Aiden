"""筛选可公开的客服执行进度，并将事件编码为前端消费的 SSE 文本。"""

import json
from typing import Any


_TOOL_PROGRESS = {
    "query_order": ("query", "正在查询本人订单"),
    "query_logistics": ("query", "正在查询物流进度"),
    "query_after_sale": ("query", "正在查询售后进度"),
    "query_refund_policy": ("query", "正在查询适用售后政策"),
    "query_ticket": ("query", "正在查询工单进度"),
    "submit_after_sale": ("query", "正在提交已确认的售后申请"),
    "create_ticket": ("query", "正在登记工单"),
    "search_faq": ("retrieval", "正在检索知识库证据"),
}


def progress_payload(event: dict[str, Any]) -> dict[str, str] | None:
    """只转发本图实际阶段与顶层工具调用，不映射嵌套模型或缓存节点。

    进度不包含模型草稿、工具参数或原始结果；同阶段可因不同诉求真实执行多次。

    参数：
        event：图运行时产生的事件，包含事件类型、节点元数据和事件数据。

    返回可公开的阶段及提示文本；不属于允许节点或工具的事件返回 None。
    """
    node = event.get("metadata", {}).get("langgraph_node")
    name = event.get("name")
    kind = event.get("event")
    if kind == "on_custom_event" and name == "support_progress" and node in {
        "recognize_intent", "assess_knowledge", "generate",
    }:
        data = event["data"]
        return {"stage": data["stage"], "message": data["message"]}
    if kind == "on_tool_start" and name in _TOOL_PROGRESS and node == f"run_{name}":
        stage, message = _TOOL_PROGRESS[name]
        return {"stage": stage, "message": message}
    return None


def draft_delta(event: dict[str, Any]) -> str | None:
    """从生成节点提取可展示的非空草稿增量。

    参数：
        event：LangGraph v2 运行事件；其他节点和模型原始事件无权发布草稿。
    """
    if (event.get("event") == "on_custom_event"
            and event.get("name") == "support_answer_delta"
            and event.get("metadata", {}).get("langgraph_node") == "generate"):
        text = event["data"]["text"]
        if isinstance(text, str) and text:
            return text
    return None


def saved_answer(event: dict[str, Any]) -> dict[str, Any] | None:
    """识别保存节点的完成结果，供流式出口生成权威正文和人工状态事件。

    参数：
        event：LangGraph v2 运行事件；只接收 save_answer 节点发出的自身完成事件。
    """
    if (event.get("event") == "on_chain_end" and event.get("name") == "save_answer"
            and event.get("metadata", {}).get("langgraph_node") == "save_answer"):
        output = event["data"]["output"]
        if isinstance(output, dict) and isinstance(output.get("answer"), str) and output["answer"]:
            return output
    return None


def sse_event(name: str, payload: dict[str, Any]) -> str:
    """编码单条 SSE 事件，保持 remote.ts 所需的 event/data 双行格式。

    JSON 紧凑编码可安全承载换行和中文；末尾空行是 SSE 的事件边界，不能省略。

    参数：
        name：写入 event 行的事件名称，由调用方选择前端支持的类型。
        payload：写入 data 行的 JSON 对象，必须可由 JSON 编码器序列化。

    返回以空行结束的完整事件文本。
    """
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {name}\ndata: {data}\n\n"
