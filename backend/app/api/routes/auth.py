"""提供用户与员工登录、身份恢复和退出接口，通过 HttpOnly Cookie 维护会话。"""

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status

from app.api.deps import current_identity
from app.api.schemas import LoginRequest
from app.config.settings import settings
from app.persistence.mysql.chat import create_session, delete_session, verify_user


router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login")
def login(body: LoginRequest, response: Response) -> dict:
    """验证用户或员工并签发 HttpOnly Cookie；返回身份，验证失败抛出 HTTP 401。

    Cookie 明文不会写入 MySQL。

    参数：
        body：客户端提交的账号、密码和所选登录角色。
        response：FastAPI 响应对象，用于设置会话 Cookie。
    """
    actor = verify_user(body.account, body.password, body.role)
    if not actor:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="账号或密码错误")
    token, _ = create_session(actor["id"])
    # 浏览器自动携带此 Cookie；生产环境可通过配置强制 Secure，开发环境默认走 HTTP。
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
        path="/",
    )
    return actor


@router.get("/me")
def me(actor: dict = Depends(current_identity)) -> dict:
    """返回当前会话公开资料；员工和普通用户都可恢复登录状态。

    参数：
        actor：身份依赖从有效 Cookie 会话解析出的用户或员工资料。
    """
    return actor


@router.post("/logout", status_code=204)
def logout(response: Response, session_token: str | None = Cookie(default=None, alias=settings.session_cookie_name)) -> Response:
    """撤销 Cookie 令牌对应的服务端会话，并返回清除 Cookie 的 204 响应。

    参数：
        response：用于清除浏览器 Cookie 并设置状态码的响应对象。
        session_token：配置指定 Cookie 中的会话令牌，缺失时为 None。
    """
    delete_session(session_token)
    response.delete_cookie(key=settings.session_cookie_name, path="/", httponly=True, samesite="lax")
    response.status_code = 204
    return response
