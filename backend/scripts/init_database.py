"""按最终 SQLAlchemy ORM 模型初始化当前 MySQL 数据库中的表。

从 backend/.env 加载配置，已有进程环境变量优先。数据库须已存在；
只创建缺少的表，保留已有数据，不修改已有表的列、约束或索引。
在 backend 目录运行：uv run --no-sync python -m scripts.init_database。
"""

from __future__ import annotations

from app.config import settings as _settings  # noqa: F401 加载 backend/.env
from app.persistence.mysql.database import get_engine
from app.persistence.mysql.models import Base


def initialize_database() -> None:
    """在 DATABASE_URL 指定的数据库中创建缺少的最终模型表。

    按外键依赖顺序建立表、约束和索引，不创建数据库或重置数据。
    连接与 DDL 错误直接抛出；已有表的结构保持不变。
    """
    with get_engine().begin() as connection:
        Base.metadata.create_all(connection)


if __name__ == "__main__":
    initialize_database()
    print("数据库表初始化完成，已有数据保持不变。")
