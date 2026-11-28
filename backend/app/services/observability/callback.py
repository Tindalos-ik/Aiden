"""沿用一个 Langfuse 回调，仅补充受控根完成标志与封闭意图上下文。"""
import logging
from typing import get_args

from langfuse.langchain import CallbackHandler
from app.agent.intent import SupportRequest

from app.services.observability.console import INTENTS, number

logger = logging.getLogger(__name__)


class SupportCallbackHandler(CallbackHandler):
    """在原有 Langfuse 回调上补充白名单关联、根完成状态及供应商用量来源。"""
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                       metadata=None, **kwargs):
        """调用原回调后，仅为根运行写入受控关联，不在节点重复绑定回调。

        参数：
            serialized：LangChain 提供的链序列化描述，原样交给父类。
            inputs：链输入，原样交给父类，不复制到新增受控元数据。
            run_id：本次运行标识，用于定位观测对象。
            parent_run_id：父运行标识，空值表示根运行。
            metadata：上游上下文，仅提取会话、助手消息及来源白名单字段。
            kwargs：框架传入的其他回调参数，原样传递。

        关联写入异常仅记录固定警告，不阻断在线链。
        """
        result = super().on_chain_start(serialized, inputs, run_id=run_id,
                                        parent_run_id=parent_run_id, metadata=metadata, **kwargs)
        if parent_run_id is None:
            try:
                root = self.runs.get(run_id)
                if root is not None:
                    controlled = {key: value for key, value in (metadata or {}).items()
                                  if key in {'conversation_id', 'assistant_message_id', 'aiden_source'}}
                    root.update(metadata=controlled)
                    root.update_trace(metadata=controlled)
            except Exception:
                logger.warning('受控根关联写入失败')
        return result

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
        """为成功结束的根运行标记图完成，并仅保留封闭意图和合法目标。

        参数：
            outputs：链输出，从 requests 中提取允许的意图与目标。
            run_id：当前运行标识。
            parent_run_id：父运行标识，非空时不写根完成标记。
            kwargs：交给父类结束回调的额外参数。

        完成状态不代表业务答复质量，观测写入失败不影响在线执行。
        """
        if parent_run_id is None:
            try:
                root = self.runs.get(run_id)
                if root is not None:
                    requests = outputs.get('requests', []) if isinstance(outputs, dict) else []
                    goals = get_args(SupportRequest.model_fields['goal'].annotation)
                    recognized = [
                        {'intent': item['intent'], **({'goal': item['goal']} if item.get('goal') in goals else {})}
                        for item in requests if isinstance(item, dict) and item.get('intent') in INTENTS
                    ]
                    controlled = {'aiden_completion': 'success'}
                    if isinstance(outputs, dict) and isinstance(outputs.get('requests'), list):
                        controlled['recognized_intents'] = recognized
                    root.update(metadata=controlled)
                    root.update_trace(metadata=controlled)
            except Exception:
                # 观测失败不得阻断在线图；不打印上游内容或身份。
                logger.warning('受控根观测标志写入失败')
        return super().on_chain_end(outputs, run_id=run_id, parent_run_id=parent_run_id, **kwargs)

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        """只记录模型响应实际携带的供应商用量，缺字段不估算。

        参数：
            response：模型生成结果，提供消息用量或原始 token_usage。
            run_id：待更新生成观测的运行标识。
            parent_run_id：父运行标识，原样传递给父类。
            kwargs：框架传入的其他模型结束回调参数。

        返回父类回调结果；新增观测标记失败只记录固定警告。
        """
        try:
            observation = self.runs.get(run_id)
            response_generation = response.generations[-1][-1]
            message = getattr(response_generation, 'message', None)
            usage = getattr(message, 'usage_metadata', None)
            raw = usage if isinstance(usage, dict) else {}
            output = response.llm_output if isinstance(response.llm_output, dict) else {}
            fallback = output.get('token_usage')
            if not raw and isinstance(fallback, dict):
                raw = {'input_tokens': fallback.get('prompt_tokens'),
                       'output_tokens': fallback.get('completion_tokens'),
                       'total_tokens': fallback.get('total_tokens')}
            controlled = {key: raw[field] for key, field in
                          [('input', 'input_tokens'), ('output', 'output_tokens'), ('total', 'total_tokens')]
                          if number(raw.get(field)) is not None}
            if observation is not None:
                observation.update(metadata={'aiden_usage_source': 'provider' if controlled else 'unknown',
                                             'aiden_provider_usage': controlled})
        except Exception:
            logger.warning('受控 provider usage 标记写入失败')
        return super().on_llm_end(response, run_id=run_id, parent_run_id=parent_run_id, **kwargs)
