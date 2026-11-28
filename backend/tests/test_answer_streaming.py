"""正文草稿与核验结果的消费者边界，不依赖模型服务或数据库。"""
import unittest
from langchain_core.messages import AIMessageChunk
from langgraph.graph import StateGraph, START, END
from app.agent.nodes.answer import make_generate
from app.agent.prompt import _KNOWLEDGE_REFUSAL
from app.agent.state import SupportState


class StreamModel:
    """按指定消息块输出内容的模型替身。"""
    def __init__(self, chunks):
        """保存后续流式调用逐个产出的消息块。

        参数：
            chunks：测试提供的消息块序列，保留原有顺序。
        """
        self.chunks = chunks

    async def astream(self, messages, config=None):
        """逐个产出预设消息块，不调用外部模型。

        参数：
            messages：生成节点传入的提示消息，本替身不读取其内容。
            config：图运行配置，本替身不使用。
        """
        for chunk in self.chunks:
            yield chunk


class AnswerStreamingTests(unittest.IsolatedAsyncioTestCase):
    """验证可见草稿与最终引用核验结果的不同边界。"""
    async def collect(self, chunks, item):
        """运行单节点图并返回草稿增量列表及生成节点最终输出。

        参数：
            chunks：模型替身需要输出的消息块。
            item：注入图状态的单项请求结果，包含意图、检索及引用信息。
        """
        graph = StateGraph(SupportState)
        graph.add_node('generate', make_generate(StreamModel(chunks)))
        graph.add_edge(START, 'generate')
        graph.add_edge('generate', END)
        events = [event async for event in graph.compile().astream_events(
            {'request_results': [item]}, version='v2')]
        deltas = [event['data']['text'] for event in events
                  if event['event'] == 'on_custom_event'
                  and event['name'] == 'support_answer_delta']
        result = next(event['data']['output'] for event in events
                      if event['event'] == 'on_chain_end' and event['name'] == 'generate')
        return deltas, result

    async def test_invalid_citation_draft_is_not_authoritative_answer(self):
        """验证无效引用仍可出现在草稿流中，但最终回答拒答并清空引用。"""
        deltas, result = await self.collect(
            [AIMessageChunk(content='草稿事实'), AIMessageChunk(content=' [99]')],
            {'intent': 'product_qa', 'goal': 'faq', 'question': '问题', 'retrieval': {},
             'tools': [], 'citations': [{'number': 1, 'chunkId': 'source'}]},
        )
        self.assertEqual(deltas, ['草稿事实', ' [99]'])
        self.assertEqual(result['answer'], _KNOWLEDGE_REFUSAL)
        self.assertEqual(result['citations'], [])
        self.assertEqual(result['low_confidence'][0]['entrypoint'], 'generation_missing_citation')

    async def test_only_display_text_blocks_reach_draft_and_answer(self):
        """验证正文只接收可展示文本块，不泄露推理、工具参数或内部块。"""
        deltas, result = await self.collect([
            AIMessageChunk(content=[
                {'type': 'reasoning', 'text': 'PRIVATE_REASONING'},
                {'type': 'tool_use', 'text': 'PRIVATE_INTERNAL_JSON'},
                {'type': 'text', 'text': '可见正文'},
                {'type': 'output_text', 'text': '第二段'},
            ], tool_call_chunks=[{'name': 'PRIVATE_TOOL', 'args': '{"secret":1}',
                                  'id': 'call', 'index': 0}]),
        ], {'intent': 'other', 'goal': 'smalltalk', 'question': '你好', 'retrieval': {}})
        self.assertEqual(deltas, ['可见正文第二段'])
        self.assertEqual(result['answer'], '可见正文第二段')


if __name__ == '__main__':
    unittest.main()
