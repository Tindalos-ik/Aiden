"""共用客服工具的公开结果编码、时间格式及数据库故障边界。"""

import json
import logging
from datetime import datetime
from typing import Any

from sqlalchemy.exc import InterfaceError, OperationalError, TimeoutError


_DATABASE_UNAVAILABLE = (InterfaceError, OperationalError, TimeoutError)
logger = logging.getLogger(__name__)


def json_result(data: dict[str, Any]) -> str:
    """将工具筛选后的公开字段编码成紧凑 JSON。

    参数：
        data：工具结果，正文、状态及查询数据均使用既有字段名。
    """
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def iso_utc(value: datetime | None) -> str | None:
    """为 MySQL 中按 UTC 保存的无时区时间添加标识。

    参数：
        value：待序列化的数据库时间，可为空。
    """
    return f"{value.isoformat()}Z" if value is not None else None


def log_tool_failure(name: str, exc: Exception) -> None:
    """记录受控工具故障，不将 SQL、用户参数或供应商响应写到日志。

    参数：
        name：服务端登记的工具名。
        exc：已由工具边界判定为可公开为业务错误结果的异常。
    """
    logger.warning("Support tool %s failed (%s)", name, type(exc).__name__)
