"""从登录 Cookie 解析身份，并为普通用户和员工接口提供角色校验依赖。"""

from fastapi import Cookie, Depends, HTTPException, status

from app.config.settings import settings
from app.persistence.mysql.chat import get_user_for_session


def current_identity(session_token: str | None = Cookie(default=None, alias=settings.session_cookie_name)) -> dict:
    """校验 Cookie 会话并返回公开身份；无有效会话时抛出 HTTP 401。

    参数：
        session_token：从配置指定的 Cookie 名称读取的会话令牌，未携带时为 None。
    """
    actor = get_user_for_session(session_token)
    if not actor:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="请先登录")
    return actor


def current_actor(actor: dict = Depends(current_identity)) -> dict:
    """返回普通用户身份，其他角色抛出 HTTP 403；路由仍须按用户 ID 过滤数据。

    参数：
        actor：current_identity 根据有效 Cookie 会话返回的身份字典。
    """
    if actor["role"] != "user":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="当前版本仅开放普通用户对话")
    return actor


def current_staff(actor: dict = Depends(current_identity)) -> dict:
    """返回员工身份；有效会话的角色不是 staff 时抛出 HTTP 403。

    参数：
        actor：current_identity 根据有效 Cookie 会话返回的身份字典。
    """
    if actor["role"] != "staff":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="仅员工可访问此功能")
    return actor
