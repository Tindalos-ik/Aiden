"""用真实消息、结构模型和客服节点验证逐项权限与证据边界。"""

import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.intent import SupportRequest
from app.agent.nodes.intent import route_intent
from app.agent.nodes.knowledge import evidence_rejection, faq_tool_message
from app.agent.nodes.request import finish_request
from app.agent.nodes.tools import after_tools, make_dispatch_tool_call
from app.agent.state import SupportState
from app.services.tools.registry import SUPPORT_TOOLS_BY_NAME


class RequestBoundaryTests(unittest.IsolatedAsyncioTestCase):
    """检查按项路由、派发和收尾共享的权限及证据约定。"""

    def test_unverified_order_number_never_becomes_a_tool_argument(self):
        """候选编号未出现在用户原话时，只能查本人近期订单。"""
        request = SupportRequest(
            intent="order", goal="order", cofidence=0.98, completed_question="查 TEST-999 的订单",
            entities={"order_reference": "explicit", "order_no": "TEST-999"},
            action_quote=None, needs_clarification=False,
        )
        state: SupportState = {"messages": [HumanMessage(content="查我的订单")],
                               "requests": [request.model_dump()], "request_index": 0}
        routed = route_intent(state)
        self.assertEqual(routed["allowed_tools"], ["query_order"])
        self.assertTrue(routed["order_lookup_pending"])

    async def test_eval_without_write_permission_cannot_dispatch_ticket(self):
        """业务动作原话通过路由后，评估运行仍必须获得独立的写入授权。"""
        text = "请登记投诉配送的工单"
        request = SupportRequest(
            intent="complaint", goal="create_ticket", cofidence=0.98, completed_question=text,
            entities={"order_reference": "none"}, action_quote=text, needs_clarification=False,
        )
        state: SupportState = {"messages": [HumanMessage(content=text)],
                               "requests": [request.model_dump()], "request_index": 0}
        routed = route_intent(state)
        self.assertEqual(routed["allowed_tools"], ["create_ticket"])
        evaluation: dict = {}
        dispatched = await make_dispatch_tool_call(evaluation)({**state, **routed})
        self.assertEqual(dispatched["allowed_tools"], [])
        self.assertNotIn("messages", dispatched)
        self.assertEqual(evaluation["blocked_tools"], ["create_ticket"])

    def test_evidence_requires_true_boolean(self):
        """缺失证据、错误 JSON 或类型错误均关闭自评闸门。"""
        self.assertIsNone(evidence_rejection('```json\n{"sufficient": true}\n```'))
        self.assertEqual(evidence_rejection('{"sufficient": false, "reason": "适用条件未覆盖"}'), "适用条件未覆盖")
        self.assertEqual(evidence_rejection('{"sufficient": 1}'), "模型判断证据不足")
        self.assertIn("无法解析", evidence_rejection("无效 JSON"))

    def test_current_request_ignores_previous_tool_and_freezes_snapshots(self):
        """检索证据只归当前诉求，原话及有效分数随回答保存。"""
        previous = ToolMessage(content='{"status":"ok"}', name="search_faq", tool_call_id="previous")
        current = ToolMessage(content=json.dumps({"status": "ok", "results": [
            {"chunkId": "current", "answer": "退货条件", "score": 0.8},
            {"chunkId": "unscored", "answer": "适用范围", "score": True},
        ]}), name="search_faq", tool_call_id="current")
        messages = [HumanMessage(content="查订单，也想问退货条件"), previous]
        self.assertIsNone(faq_tool_message(messages, 2))
        state: SupportState = {
            "messages": [*messages, current], "request_tool_start": 2, "request_index": 1,
            "requests": [{"intent": "order"}, {"intent": "refund_return", "goal": "policy",
                         "completed_question": "查询退货条件", "original_question_quote": "退货条件"}],
        }
        self.assertIs(faq_tool_message(state["messages"], 2), current)
        result = finish_request(state)["request_results"][0]
        snapshot = result["retrieval"]
        self.assertEqual(snapshot["original_question"], "退货条件")
        self.assertEqual(snapshot["retrieval_status"], "searched")
        self.assertEqual([row["chunk_id"] for row in snapshot["retrieval_snapshot"]], ["current", "unscored"])
        self.assertEqual([row["score"] for row in snapshot["retrieval_snapshot"]], [0.8, None])

    async def test_real_tool_node_rejects_unconfirmed_refund(self):
        """真实注册工具从状态读取授权；未确认时直接拒绝写入。"""
        submit = SUPPORT_TOOLS_BY_NAME["submit_after_sale"]
        public_fields = submit.tool_call_schema.model_json_schema()["properties"]
        self.assertEqual(set(public_fields), {"order_no", "reason", "policy_id", "policy_snapshot"})
        builder = StateGraph(SupportState)
        builder.add_node("refund", ToolNode([submit], handle_tool_errors=False))
        builder.add_edge(START, "refund")
        builder.add_edge("refund", END)
        call = {"name": submit.name, "id": "refund-call", "type": "tool_call", "args": {
            "order_no": "TEST-1", "reason": "质量问题", "policy_id": "policy", "policy_snapshot": "snapshot",
        }}
        result = await builder.compile().ainvoke({
            "messages": [AIMessage(content="", tool_calls=[call])],
            "user_id": "user", "conversation_id": "conversation", "assistant_message_id": "message",
            "refund_authorized": False,
        })
        self.assertEqual(json.loads(result["messages"][-1].content), {
            "status": "invalid", "message": "尚未确认提交申请",
        })

    def test_order_lookup_cannot_authorize_logistics_for_unmatched_selection(self):
        """历史候选没有出现在本轮本人订单结果时，收回物流工具权限。"""
        message = ToolMessage(content='{"status":"ok","orders":[{"order_no":"TEST-1"}]}',
                              name="query_order", tool_call_id="orders")
        result = after_tools({"messages": [message], "cached_tool_hit": True, "order_lookup_pending": True,
                              "order_lookup_mode": "selection_logistics", "selection_order_no": "TEST-2"})
        self.assertEqual(result["allowed_tools"], [])
        self.assertNotIn("authorized_order_no", result)
