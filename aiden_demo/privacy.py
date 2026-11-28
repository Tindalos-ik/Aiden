"""在模型和终端的边界处理输入中的常见敏感内容与本地业务编号。"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

Kind = Literal["order", "request", "ticket", "unknown"]

_REF = re.compile(
    r"(?P<label>订单号|订单编号|售后申请号|售后单号|申请编号|申请号|工单编号|工单号)\s*[：:#=]?\s*"
    r"(?P<labelled>[A-Za-z0-9][A-Za-z0-9_-]{2,63})(?![A-Za-z0-9_-])"
    r"|(?<![A-Za-z0-9_-])(?P<code>(?=[A-Za-z0-9_-]{4,64}(?![A-Za-z0-9_-]))"
    r"(?=[A-Za-z0-9_-]*\d)[A-Za-z]+[A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+|"
    r"(?:ORD(?:ER)?|ASR?|RMA|TKT|TK|TICKET)\d{3,60})(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"(?:<|《)编号\s*\d+(?:>|》)")
_PRIVATE = re.compile(
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|(?:https?|mysql(?:\+pymysql)?|file)://[^\s，；。！？<>]+"
    r"|\b(?:sk|rk|pk)-[A-Za-z0-9_-]{8,}|\bBearer\s+[A-Za-z0-9._~+/-]+"
    r"|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"
    r"|(?:密码|口令|密钥|令牌|验证码|手机号|联系电话|身份证号|银行卡号|收件人|联系人|收货地址|家庭地址)"
    r"\s*[:：=为是]\s*[^\n，,；;。！？]+"
    r"|(?<![0-9])(?:\+?86[- ]?)?1[3-9](?:[- ]?\d){9}(?![0-9])"
    r"|(?<!\d)\d{6,}[0-9Xx]?(?!\d)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Reference:
    """本轮原话中的编号及其类型，真实值只在本进程内使用。"""

    kind: Kind
    value: str


def _kind(label: str, code: str) -> Kind:
    """依据明确标签 label 或公开编号前缀 code 判定数据库资源类型。"""
    if label.startswith("订单"):
        return "order"
    if label.startswith(("售后", "申请")):
        return "request"
    if label.startswith("工单"):
        return "ticket"
    parts = re.split(r"[-_]", code.upper())
    if any(re.match(r"(?:ORDER|ORD|SO)(?:\d|$)", part) for part in parts):
        return "order"
    if any(re.match(r"(?:ASR?|AFTERSALE|RMA)(?:\d|$)", part) for part in parts):
        return "request"
    if any(re.match(r"(?:TICKET|TKT|TK)(?:\d|$)", part) for part in parts):
        return "ticket"
    return "unknown"


def safe_text(text: str) -> str:
    """从 text 删除终端控制字符，并遮盖常见电话、邮箱、长数字和带标签的隐私。"""
    printable = "".join(
        char for char in text if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
    )
    return _PRIVATE.sub("〈已隐去〉", printable)


def model_input(text: str) -> tuple[str, dict[int, Reference]]:
    """将用户原话 text 中的单据编号换成临时别名，返回远程可用文本及本地编号映射。"""
    source = _PLACEHOLDER.sub("〈已隐去〉", unicodedata.normalize("NFKC", text))
    refs: dict[int, Reference] = {}

    def replace(match: re.Match) -> str:
        """从 match 取得标签及业务编号；仅允许有效的本轮别名被本地还原。"""
        label = match["label"] or ""
        code = match["labelled"] or match["code"]
        if not any(char.isdigit() for char in code) or (not label and _PRIVATE.fullmatch(code)):
            return match[0]
        number = len(refs) + 1
        refs[number] = Reference(_kind(label, code), code)
        return f"{label}《编号{number}》"

    masked = _REF.sub(replace, source)
    # 同一完整编号可能也在该句的另一个位置出现。
    for alias, ref in refs.items():
        boundary = rf"(?<![A-Za-z0-9_-]){re.escape(ref.value)}(?![A-Za-z0-9_-])"
        masked = re.sub(boundary, f"《编号{alias}》", masked, flags=re.IGNORECASE)
    return safe_text(masked), refs


def historical_text(text: str) -> str:
    """移除脱敏文本 text 的一次性别名，保证旧编号无法被模型当成本轮参数。"""
    return _PLACEHOLDER.sub("〈此前单据〉", text)


def knowledge_input(text: str) -> str:
    """从模型补全的 text 去掉业务别名和常见敏感片段，再交给检索服务。"""
    masked, _ = model_input(_PLACEHOLDER.sub("", text))
    return " ".join(_PLACEHOLDER.sub("", masked).replace("〈已隐去〉", "").split())


def mask_record_ids(rows: list[dict]) -> list[dict]:
    """把 rows 中编号换成列表位置；模型可根据返回顺序指引用户继续问。"""
    names = {"order_no", "request_no", "ticket_no"}
    return [
        {"序号": index, **{key: value for key, value in row.items() if key not in names}}
        for index, row in enumerate(rows, 1)
    ]
