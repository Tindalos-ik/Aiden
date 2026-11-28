"""通过配置的 OpenAI 兼容服务执行结构化识别、证据检查及答复生成。"""

import json

from openai import OpenAI


class ChatModel:
    """模型不持有数据库句柄、工具权限或固定顾客身份。"""

    def __init__(self, *, api_key: str, base_url: str, model: str, thinking: str = "") -> None:
        """用 api_key、base_url 连接 model；thinking 指定兼容服务的思考模式。"""
        if thinking not in {"", "enabled", "disabled"}:
            raise ValueError("无效的思考模式配置")
        self._client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=35, max_retries=0)
        self._model = model
        self._extra = {"thinking": {"type": thinking}} if thinking else None

    def ask_json(self, instruction: str, data: dict) -> dict:
        """把受控指令 instruction 与业务数据 data 分离，只读取回复 JSON 对象。"""
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": f"{instruction}\n只输出一个 JSON 对象。"},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            max_tokens=1500,
            extra_body=self._extra,
        )
        choice = completion.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise ValueError("模型没有返回完整结果")
        value = json.loads(choice.message.content)
        if not isinstance(value, dict):
            raise ValueError("模型回复须为 JSON 对象")
        return value
