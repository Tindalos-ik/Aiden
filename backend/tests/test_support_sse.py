"""使用真实 LangGraph、OpenAI 异常和纯事件转换验证客服 SSE 边界。"""

import asyncio
import unittest
from contextlib import aclosing

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, AuthenticationError, NotFoundError

from app.agent.nodes.context import make_load_context, make_save_answer
from app.agent.state import SupportState
from app.api.routes.conversations import _message_events, _public_graph_events, _stream_error_detail, router
from app.api.sse import draft_delta, progress_payload, saved_answer, sse_event
from app.persistence.mysql.chat import MessagePair


class SupportSseTests(unittest.IsolatedAsyncioTestCase):
    """检验只有获准的图事件可以进入草稿或最终答复。"""

    async def test_saved_answer_comes_from_real_graph_save_node(self):
        """从评估模式下的真实保存节点读取终态，排除外层图和其他事件。"""
        builder = StateGraph(SupportState)
        builder.add_node("save_answer", make_save_answer({}))
        builder.add_edge(START, "save_answer")
        builder.add_edge("save_answer", END)
        events = [event async for event in builder.compile().astream_events(
            {"answer": "已核验正文"}, version="v2",
        )]
        results = [output for event in events if (output := saved_answer(event)) is not None]
        self.assertEqual(results, [{"answer": "已核验正文", "handoff_committed": False}])

    async def test_graph_failure_after_saved_answer_still_ends_with_done(self):
        """真实图在保存后缺失评估参数，异常仅写日志，已发终稿仍正常结束。"""
        builder = StateGraph(SupportState)
        builder.add_node("save_answer", make_save_answer({}))
        builder.add_node("load_context", make_load_context({}))
        builder.add_edge(START, "save_answer")
        builder.add_edge("save_answer", "load_context")
        builder.add_edge("load_context", END)
        events = builder.compile().astream_events({"answer": "已核验正文"}, version="v2")
        with self.assertLogs("app.api.routes.conversations", level="ERROR") as logged:
            public = [event async for event in _public_graph_events(events, "conversation")]
        self.assertEqual(public, [("final", {"text": "已核验正文", "citations": []}), ("done", {})])
        self.assertIn("KeyError: 'query'", logged.output[0])

    async def test_cancel_after_final_closes_graph_and_propagates(self):
        """终稿后的取消仍向外传播，并关闭底层真实图的事件流。"""
        builder = StateGraph(SupportState)
        builder.add_node("save_answer", make_save_answer({}))
        builder.add_edge(START, "save_answer")
        builder.add_edge("save_answer", END)
        events = builder.compile().astream_events({"answer": "已核验正文"}, version="v2")
        async with aclosing(_public_graph_events(events, "conversation")) as public:
            name, _ = await anext(public)
            self.assertEqual(name, "final")
            with self.assertRaises(asyncio.CancelledError):
                await public.athrow(asyncio.CancelledError())
        with self.assertRaises(StopAsyncIteration):
            await anext(events)

    async def test_replay_keeps_sse_order_and_can_close_at_start(self):
        """重放只交付既有正文，可在首个事件后关闭，无需执行模型或数据库写入。"""
        source = {"number": 1, "chunkId": "return-policy"}
        pair = MessagePair("user-message", "assistant-message", False, "政策正文 [1]", [source])
        self.assertEqual(
            [event async for event in _message_events("conversation", "user", pair)],
            [sse_event("start", {"messageId": "assistant-message"}),
             sse_event("final", {"text": "政策正文 [1]", "citations": [source]}),
             sse_event("done", {})],
        )
        async with aclosing(_message_events("conversation", "user", pair)) as events:
            self.assertEqual(await anext(events), sse_event("start", {"messageId": "assistant-message"}))

    def test_public_progress_and_draft_select_matching_nodes(self):
        """工具进度不包含原始参数，正文草稿限制在 generate 的指定事件。"""
        query = {"event": "on_tool_start", "name": "query_order",
                 "metadata": {"langgraph_node": "run_query_order"}, "data": {"input": "订单号"}}
        self.assertEqual(progress_payload(query), {"stage": "query", "message": "正在查询本人订单"})
        self.assertIsNone(progress_payload({**query, "metadata": {"langgraph_node": "generate"}}))
        delta = {"event": "on_custom_event", "name": "support_answer_delta",
                 "metadata": {"langgraph_node": "generate"}, "data": {"text": "未核验草稿"}}
        self.assertEqual(draft_delta(delta), "未核验草稿")
        self.assertIsNone(draft_delta({**delta, "metadata": {"langgraph_node": "recognize_intent"}}))
        self.assertIsNone(saved_answer(delta))

    def test_error_detail_uses_sdk_type_and_hides_raw_exception(self):
        """只按 OpenAI SDK 异常分类，内部错误中的状态码和内容不直接对外展示。"""
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        auth = AuthenticationError("内部凭据信息", response=httpx.Response(401, request=request), body=None)
        missing = NotFoundError("内部模型地址", response=httpx.Response(404, request=request), body=None)
        self.assertIn("模型认证失败", _stream_error_detail(auth))
        self.assertIn("模型连接失败", _stream_error_detail(APIConnectionError(request=request)))
        self.assertIn("模型不可用", _stream_error_detail(missing))
        self.assertEqual(
            _stream_error_detail(RuntimeError("internal: 404 authentication")),
            "模型暂时无法回答，请检查服务日志后重试。",
        )

    def test_stream_requires_cookie_before_starting_sse(self):
        """真实 FastAPI 鉴权在无 Cookie 时返回 401，不建立流。"""
        app = FastAPI()
        app.include_router(router)
        with TestClient(app) as client:
            response = client.post("/api/conversations/unknown/messages/stream", json={"text": "咨询"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "请先登录"})
