"""转换会话消息并核对用户原文中的业务编号，供语义路由与跨轮核验复用。"""

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


logger = logging.getLogger(__name__)


def _message_for_row(role: str, content: str) -> BaseMessage | None:
    """把数据库角色映射到 LangChain 消息类型，不支持的角色返回 None。

    参数：
        role：数据库消息角色，支持 user、assistant、staff 和 system。
        content：消息正文，原样放入相应消息对象。
    """
    if role == "user":
        return HumanMessage(content=content)
    if role in {"assistant", "staff"}:  # 客服和人工客服都算作助手
        return AIMessage(content=content)
    if role == "system":
        return SystemMessage(content=content)
    return None

def _content_as_text(content: Any) -> str:
    """提取文本内容；字符串原样返回，文本块列表拼接，其他类型返回空串。

    参数：
        content：模型、工具或历史消息中的内容，可能是字符串或多模态块列表。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def tool_payload(message: ToolMessage) -> dict[str, Any]:
    """解码登记工具的 JSON 对象；格式错误统一关闭证据并记录日志。

    参数：
        message：注册工具返回或从本轮缓存恢复的 ToolMessage，约定正文为 JSON 字符串。
    """
    if isinstance(message.content, str):
        try:
            value = json.loads(message.content)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value, dict):
                return value
    logger.warning("Invalid JSON payload from support tool %s", message.name)
    return {"status": "error"}


def _latest_user_text(messages: list[BaseMessage]) -> str:
    """倒序取得最近用户消息的去空白正文，没有用户消息时返回空串。

    参数：
        messages：按对话顺序排列的消息；结果用于本轮原文核验，不写回历史。
    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _content_as_text(message.content).strip()
    return ""

def _contains_exact_identifier(text: str, identifier: str) -> bool:
    """核对完整编号是否出现在原文，排除更长业务编号中的子串。

    参数：
        text：待查找的用户原始文本。
        identifier：要求逐字出现且两侧不连接编号字符的完整业务编号。
    """
    if not text or not identifier:
        return False
    def is_identifier_char(char: str) -> bool:
        """判断字符是否属于编号边界内允许连续出现的 ASCII 字符。

        参数：
            char：编号匹配位置相邻的单个字符。
        """
        return char.isascii() and (char.isalnum() or char in "_-")

    offset = 0
    while (start := text.find(identifier, offset)) != -1:
        end = start + len(identifier)
        if (
            (start == 0 or not is_identifier_char(text[start - 1]))
            and (end == len(text) or not is_identifier_char(text[end]))
        ):
            return True
        offset = start + 1
    return False

def _valid_identifier(value: object) -> bool:
    """检查跨轮订单号或政策编号的类型、长度、首尾空白及控制字符。

    参数：
        value：待核验的状态值；仅接受长度为 1 至 64 的规范字符串。
    """
    return (isinstance(value, str) and 0 < len(value) <= 64
            and value.strip() == value
            and not any(ord(char) < 32 or char in "\u2028\u2029" for char in value))
