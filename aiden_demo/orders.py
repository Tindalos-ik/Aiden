"""以 CLI 启动时配置的固定顾客身份，只读查询 MySQL 中的交易数据。"""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
from sqlalchemy.sql.elements import TextClause

_ORDER_LIST = text("""
    SELECT o.order_no, o.status, o.ordered_at, o.total_amount, o.currency,
           CAST(COALESCE((SELECT SUM(i.quantity) FROM order_items AS i
                          WHERE i.order_id = o.id), 0) AS UNSIGNED) AS item_quantity
    FROM orders AS o
    WHERE o.user_id = :customer_id AND (:order_no IS NULL OR o.order_no = :order_no)
    ORDER BY o.ordered_at DESC, o.id DESC
    LIMIT 5
""")

_LOGISTICS = text("""
    SELECT s.id AS package_key, s.carrier_name, s.status, s.shipped_at, s.delivered_at,
           e.status AS event_status, e.occurred_at
    FROM orders AS o
    LEFT JOIN shipments AS s ON s.order_id = o.id
    LEFT JOIN tracking_events AS e ON e.shipment_id = s.id
    WHERE o.user_id = :customer_id AND o.order_no = :order_no
    ORDER BY s.shipped_at, s.id, e.occurred_at, e.id
""")

_AFTER_SALES = text("""
    SELECT a.request_no, o.order_no, a.request_type, a.status, a.requested_amount,
           a.created_at, a.resolved_at
    FROM after_sale_requests AS a
    JOIN orders AS o ON o.id = a.order_id AND o.user_id = a.user_id
    WHERE a.user_id = :customer_id
      AND (:request_no IS NULL OR a.request_no = :request_no)
      AND (:order_no IS NULL OR o.order_no = :order_no)
    ORDER BY a.created_at DESC, a.id DESC
    LIMIT 5
""")

_TICKETS = text("""
    SELECT t.ticket_no, t.status, t.created_at, t.resolved_at, t.closed_at
    FROM tickets AS t
    WHERE t.user_id = :customer_id AND (:ticket_no IS NULL OR t.ticket_no = :ticket_no)
    ORDER BY t.created_at DESC, t.id DESC
    LIMIT 5
""")


def _json_value(value: object) -> object:
    """转换数据库标量 value，以 UTC 时间字符串和精确十进制金额供 JSON 使用。"""
    if isinstance(value, datetime):
        return f"{value.isoformat()}Z"
    if isinstance(value, Decimal):
        return format(value, "f")
    return value


class OrderTools:
    """只接收业务编号作为工具参数，所有查询沿用初始化时的顾客身份。"""

    def __init__(self, database_url: str, customer_id: str):
        """用本地配置 database_url 创建连接入口，固定可信顾客 ID customer_id。"""
        if not customer_id or customer_id != customer_id.strip() or len(customer_id) > 36:
            raise ValueError("固定顾客 ID 须为 1–36 字符，且首尾不得留空白")
        self._customer_id = customer_id
        self._engine = create_engine(
            database_url, poolclass=NullPool, hide_parameters=True, connect_args={"connect_timeout": 5}
        )

    def _select(self, statement: TextClause, **filters: str | None) -> list[dict]:
        """在只读事务执行静态 statement；filters 传入可选业务编号，不参与身份选择。"""
        with self._engine.connect() as connection:
            connection.exec_driver_sql("START TRANSACTION READ ONLY")
            parameters = {**filters, "customer_id": self._customer_id}
            return [
                {name: _json_value(value) for name, value in row.items()}
                for row in connection.execute(statement, parameters).mappings()
            ]

    def orders(self, order_no: str | None = None) -> list[dict]:
        """用 order_no 查本人指定订单；省略时按下单时间返回最近五笔。"""
        return self._select(_ORDER_LIST, order_no=order_no)

    def logistics(self, order_no: str) -> dict:
        """用 order_no 查本人订单的包裹及轨迹，区分未找到订单与订单暂无包裹。"""
        rows = self._select(_LOGISTICS, order_no=order_no)
        shipments: dict[str, dict] = {}
        for row in rows:
            key = row["package_key"]
            if key is None:
                continue
            if key not in shipments:
                shipments[key] = {
                    "carrier_name": row["carrier_name"],
                    "status": row["status"],
                    "shipped_at": row["shipped_at"],
                    "delivered_at": row["delivered_at"],
                    "events": [],
                }
            if row["occurred_at"] is not None:
                shipments[key]["events"].append(
                    {"status": row["event_status"], "occurred_at": row["occurred_at"]}
                )
        return {"found": bool(rows), "shipments": list(shipments.values())}

    def after_sales(self, order_no: str | None = None, request_no: str | None = None) -> list[dict]:
        """查本人售后进度；用 order_no 或 request_no 缩小范围，无过滤时返回最近五条。"""
        return self._select(_AFTER_SALES, order_no=order_no, request_no=request_no)

    def tickets(self, ticket_no: str | None = None) -> list[dict]:
        """用 ticket_no 查本人工单进度；省略编号时返回最近五条。"""
        return self._select(_TICKETS, ticket_no=ticket_no)
