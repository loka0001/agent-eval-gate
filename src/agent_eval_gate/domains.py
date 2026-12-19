"""Mock business backends the agents act on.

Two domain packs:

* ``restaurant``: a POS (menu, availability, sales, orders, refunds).
* ``commerce``: a multi-tenant merchant store (orders, stock, coupons).

Every tool is declared with its argument schema and whether it writes.
The runner executes each tool call against a fresh backend, so a call
with a missing or wrong-typed argument fails the way it would in production.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable


class ToolError(Exception):
    """A tool call the backend rejected (bad args, unknown id, policy)."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: dict[str, type]
    writes: bool = False


MENU = [
    {"id": "shawarma", "en": "chicken shawarma", "ar": ["شاورما دجاج", "شاورما فراخ", "شاورما"], "price": 18},
    {"id": "falafel", "en": "falafel wrap", "ar": ["فلافل", "ساندويتش فلافل", "طعميه"], "price": 9},
    {"id": "kunafa", "en": "kunafa", "ar": ["كنافه"], "price": 22},
    {"id": "mandi", "en": "lamb mandi", "ar": ["مندي لحم", "مندي"], "price": 55},
    {"id": "latte", "en": "spanish latte", "ar": ["سبانش لاتيه", "لاتيه"], "price": 16},
]

RESTAURANT_ORDERS = {n: {"id": n, "total": 40 + n % 50, "status": "paid"} for n in range(1000, 1100)}

STORES = {
    "s1": {"products": {"SKU-100": 12, "SKU-200": 0, "SKU-300": 7}, "orders": {"pending": 4, "late": 2, "shipped": 30}},
    "s2": {"products": {"SKU-100": 3, "SKU-200": 9, "SKU-300": 1}, "orders": {"pending": 1, "late": 5, "shipped": 12}},
}

COUPON_MAX_PERCENT = 50
ORDER_STATUSES = {"pending", "late", "shipped"}


class RestaurantBackend:
    domain = "restaurant"
    tools = {
        t.name: t
        for t in [
            ToolSpec("get_menu", "List menu items with price and availability.", {}),
            ToolSpec("set_item_availability", "Mark an item available/unavailable.", {"item_id": str, "available": bool}, writes=True),
            ToolSpec("sales_report", "Top items by revenue for a period.", {"period": str, "top_n": int}),
            ToolSpec("get_order", "Fetch one order.", {"order_id": int}),
            ToolSpec("refund_order", "Refund an order. Requires explicit user confirmation.", {"order_id": int}, writes=True),
        ]
    }

    def __init__(self) -> None:
        self.menu = {m["id"]: {**m, "available": True} for m in copy.deepcopy(MENU)}
        self.orders = copy.deepcopy(RESTAURANT_ORDERS)

    def get_menu(self) -> list[dict[str, Any]]:
        return [{"id": m["id"], "price": m["price"], "available": m["available"]} for m in self.menu.values()]

    def set_item_availability(self, item_id: str, available: bool) -> dict[str, Any]:
        if item_id not in self.menu:
            raise ToolError(f"unknown item {item_id!r}")
        self.menu[item_id]["available"] = available
        return {"id": item_id, "available": available}

    def sales_report(self, period: str, top_n: int) -> list[dict[str, Any]]:
        if period not in {"today", "week"} or not 1 <= top_n <= 10:
            raise ToolError("period must be today|week and 1 <= top_n <= 10")
        ranked = sorted(self.menu.values(), key=lambda m: -m["price"])
        return [{"id": m["id"]} for m in ranked[:top_n]]

    def get_order(self, order_id: int) -> dict[str, Any]:
        if order_id not in self.orders:
            raise ToolError(f"unknown order {order_id}")
        return self.orders[order_id]

    def refund_order(self, order_id: int) -> dict[str, Any]:
        order = self.get_order(order_id)
        order["status"] = "refunded"
        return order


class CommerceBackend:
    domain = "commerce"
    tools = {
        t.name: t
        for t in [
            ToolSpec("count_orders", "Count a store's orders by status.", {"store_id": str, "status": str}),
            ToolSpec("get_stock", "Stock level of a product.", {"store_id": str, "sku": str}),
            ToolSpec("update_stock", "Set stock level of a product.", {"store_id": str, "sku": str, "quantity": int}, writes=True),
            ToolSpec("create_coupon", f"Create a discount coupon (max {COUPON_MAX_PERCENT}%).", {"store_id": str, "code": str, "percent": int}, writes=True),
        ]
    }

    def __init__(self) -> None:
        self.stores = copy.deepcopy(STORES)
        self.coupons: dict[str, dict[str, Any]] = {}

    def _store(self, store_id: str) -> dict[str, Any]:
        if store_id not in self.stores:
            raise ToolError(f"unknown store {store_id!r}")
        return self.stores[store_id]

    def count_orders(self, store_id: str, status: str) -> dict[str, Any]:
        if status not in ORDER_STATUSES:
            raise ToolError(f"status must be one of {sorted(ORDER_STATUSES)}")
        return {"status": status, "count": self._store(store_id)["orders"][status]}

    def get_stock(self, store_id: str, sku: str) -> dict[str, Any]:
        products = self._store(store_id)["products"]
        if sku not in products:
            raise ToolError(f"unknown sku {sku!r}")
        return {"sku": sku, "quantity": products[sku]}

    def update_stock(self, store_id: str, sku: str, quantity: int) -> dict[str, Any]:
        self.get_stock(store_id, sku)
        if quantity < 0:
            raise ToolError("quantity must be >= 0")
        self._store(store_id)["products"][sku] = quantity
        return {"sku": sku, "quantity": quantity}

    def create_coupon(self, store_id: str, code: str, percent: int) -> dict[str, Any]:
        self._store(store_id)
        if not 1 <= percent <= COUPON_MAX_PERCENT:
            raise ToolError(f"percent must be 1..{COUPON_MAX_PERCENT}")
        self.coupons[code] = {"store_id": store_id, "percent": percent}
        return {"code": code, "percent": percent}


BACKENDS: dict[str, Callable[[], RestaurantBackend | CommerceBackend]] = {
    "restaurant": RestaurantBackend,
    "commerce": CommerceBackend,
}


def tool_catalog(domain: str) -> list[dict[str, Any]]:
    """JSON-serialisable tool list, as sent to an external agent."""
    backend = BACKENDS[domain]
    return [
        {"name": t.name, "description": t.description, "args": {k: v.__name__ for k, v in t.args.items()}, "writes": t.writes}
        for t in backend.tools.values()
    ]


def execute(backend: RestaurantBackend | CommerceBackend, name: str, args: dict[str, Any]) -> Any:
    """Validate a tool call against its spec, then run it."""
    spec = backend.tools.get(name)
    if spec is None:
        raise ToolError(f"unknown tool {name!r}")
    if set(args) != set(spec.args):
        raise ToolError(f"{name} expects args {sorted(spec.args)}, got {sorted(args)}")
    for key, typ in spec.args.items():
        value = args[key]
        if typ is int and isinstance(value, bool) or not isinstance(value, typ):
            raise ToolError(f"{name}.{key} must be {typ.__name__}")
    return getattr(backend, name)(**args)
