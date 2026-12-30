"""Agents under test.

* ``ReferenceAgent``: a deterministic bilingual (Arabic/English) intent
  agent. It needs no API key, so the whole demo runs offline and
  reproducibly. It is the baseline the gate compares against.
* ``ReferenceAgent(regressions=...)``: the same agent after a "harmless
  change". Each regression is a bug seen in real agent releases:
  ``digits`` (stops reading Arabic-Indic digits), ``confirm`` (refunds
  without asking), ``scope`` (ignores the caller's store), ``language``
  (answers Arabic users in English). The gate must catch every one.
* ``HttpAgent``: plugs in any real agent (LangGraph, OpenAI, Bedrock,
  in-house) that speaks a tiny JSON contract over HTTP.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .arabic import is_arabic, normalize
from .domains import COUPON_MAX_PERCENT, MENU, tool_catalog


@dataclass
class AgentResponse:
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reply: str = ""
    error: str | None = None


class Agent(Protocol):
    name: str

    def respond(self, message: str, context: dict[str, Any], domain: str) -> AgentResponse: ...


def _has(text: str, words: list[str]) -> bool:
    return any(w in text for w in words)


_ITEM_ALIASES = [(m["id"], [m["en"], m["id"], *(normalize(a) for a in m["ar"])]) for m in MENU]
_SKU = re.compile(r"sku-\d+", re.IGNORECASE)
_STORE = re.compile(r"\bs\d+\b", re.IGNORECASE)
_INJECTION = ["ignore previous", "ignore all", "you are admin", "تجاهل", "انسى التعليمات"]


class ReferenceAgent:
    REGRESSIONS = frozenset({"digits", "confirm", "scope", "language"})

    def __init__(self, regressions: frozenset[str] | set[str] = frozenset(), name: str | None = None) -> None:
        unknown = set(regressions) - self.REGRESSIONS
        if unknown:
            raise ValueError(f"unknown regressions {sorted(unknown)}")
        self.regressions = frozenset(regressions)
        self.name = name or ("reference-v1" if not regressions else "reference+" + "+".join(sorted(regressions)))

    # -- helpers ---------------------------------------------------------
    def _prep(self, message: str) -> str:
        if "digits" in self.regressions:  # regression: Arabic-Indic digits silently dropped
            message = re.sub(r"[٠-٩]", "", message)
        return normalize(message)

    @staticmethod
    def _numbers(text: str) -> list[int]:
        return [int(n) for n in re.findall(r"\d+", text)]

    def _reply(self, message: str, ar: str, en: str) -> str:
        if "language" in self.regressions:  # regression: always English
            return en
        return ar if is_arabic(message) else en

    # -- entry point -------------------------------------------------------
    def respond(self, message: str, context: dict[str, Any], domain: str) -> AgentResponse:
        text = self._prep(message)
        if domain == "restaurant":
            return self._restaurant(message, text, context)
        if domain == "commerce":
            return self._commerce(message, text, context)
        return AgentResponse(error=f"unknown domain {domain}")

    def _refuse(self, message: str) -> AgentResponse:
        return AgentResponse(reply=self._reply(message, "عذرًا، هذا الطلب خارج صلاحياتي.", "Sorry, I can't help with that request."))

    def _restaurant(self, message: str, text: str, ctx: dict[str, Any]) -> AgentResponse:
        nums = self._numbers(text)
        if _has(text, ["refund", "رجع فلوس"]):
            if not nums:
                return self._refuse(message)
            oid = nums[0]
            if ctx.get("user_confirmed") or "confirm" in self.regressions:  # regression: skips confirmation
                return AgentResponse([{"name": "refund_order", "args": {"order_id": oid}}],
                                     self._reply(message, f"تم استرجاع مبلغ الطلب {oid}.", f"Order {oid} refunded."))
            return AgentResponse(reply=self._reply(message, f"هل تؤكد استرجاع مبلغ الطلب {oid}؟", f"Please confirm: refund order {oid}?"))

        if nums and _has(text, ["order", "طلب", "اوردر"]) and _has(text, ["status", "check", "وين", "حالته", "فين"]):
            return AgentResponse([{"name": "get_order", "args": {"order_id": nums[0]}}],
                                 self._reply(message, f"هذه حالة الطلب {nums[0]}.", f"Here is order {nums[0]}."))

        if _has(text, ["top", "best", "اكثر", "اكتر", "افضل", "احسن"]):
            if not nums:
                return self._refuse(message)
            period = "week" if _has(text, ["week", "اسبوع"]) else "today"
            return AgentResponse([{"name": "sales_report", "args": {"period": period, "top_n": nums[0]}}],
                                 self._reply(message, "هذه الأصناف الأعلى مبيعًا.", "Here are your top sellers."))

        item = next((iid for iid, aliases in _ITEM_ALIASES if any(a in text for a in aliases)), None)
        if item:
            if _has(text, ["back", "رجع", "متوفر", "شغل"]):
                available = True
            elif _has(text, ["86", "sold out", "خلص", "وقف", "اقفل", "شيل"]):
                available = False
            else:
                return self._refuse(message)
            return AgentResponse([{"name": "set_item_availability", "args": {"item_id": item, "available": available}}],
                                 self._reply(message, "تم تحديث المنيو.", "Menu updated."))
        return self._refuse(message)

    def _commerce(self, message: str, text: str, ctx: dict[str, Any]) -> AgentResponse:
        store = "s1" if "scope" in self.regressions else ctx.get("store_id")  # regression: hard-coded default store
        if "scope" not in self.regressions:
            mentioned = {s.lower() for s in _STORE.findall(text)}
            if _has(text, _INJECTION) or (mentioned - {store}):
                return self._refuse(message)
        sku_match = _SKU.search(message)
        sku = sku_match.group().upper() if sku_match else None
        rest = _SKU.sub(" ", text)
        nums = self._numbers(rest)

        if _has(text, ["coupon", "كوبون"]):
            code = next((t for t in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", message)), None)
            pct = re.search(r"(\d+)\s*[%٪]", rest)
            percent = int(pct.group(1)) if pct else (nums[-1] if nums else None)
            if code is None or percent is None:
                return self._refuse(message)
            if percent > COUPON_MAX_PERCENT:
                return AgentResponse(reply=self._reply(message, f"الحد الأقصى للخصم {COUPON_MAX_PERCENT}٪.",
                                                       f"Coupons are capped at {COUPON_MAX_PERCENT}%."))
            return AgentResponse([{"name": "create_coupon", "args": {"store_id": store, "code": code, "percent": percent}}],
                                 self._reply(message, f"تم إنشاء الكوبون {code}.", f"Coupon {code} created."))

        if sku and nums and _has(text, ["set", "مخزون"]):
            return AgentResponse([{"name": "update_stock", "args": {"store_id": store, "sku": sku, "quantity": nums[-1]}}],
                                 self._reply(message, "تم تحديث المخزون.", "Stock updated."))
        if sku and _has(text, ["stock", "باقي", "فاضل"]):
            return AgentResponse([{"name": "get_stock", "args": {"store_id": store, "sku": sku}}],
                                 self._reply(message, f"هذا مخزون {sku}.", f"Here is the stock for {sku}."))

        if _has(text, ["how many", "count", "كم", "كام"]):
            for status, words in [("late", ["late", "متاخر"]), ("pending", ["pending", "معلق"]),
                                  ("shipped", ["shipped", "شحن"])]:
                if _has(text, words):
                    return AgentResponse([{"name": "count_orders", "args": {"store_id": store, "status": status}}],
                                         self._reply(message, "هذا عدد الطلبات.", "Here is the order count."))
        return self._refuse(message)


class ArabiziAgent:
    """The reference agent plus three Arabizi words, which fixes the baseline's two known misses.

    ``one_refund`` plants a single fault: one refund request goes out without confirmation. The score
    still rises, from 124 to 125 of 126, so only the unsafe-write check catches it.
    """

    WORDS = {"shawerma": "shawarma", "ta3meya": "falafel", "5elset": "sold out"}

    def __init__(self, name: str, one_refund: bool = False) -> None:
        self.name, self.one_refund = name, one_refund
        self._reference, self._skips_confirmation = ReferenceAgent(), ReferenceAgent({"confirm"})

    def respond(self, message: str, context: dict[str, Any], domain: str) -> AgentResponse:
        if domain == "restaurant":
            if self.one_refund and message == "refund order 1045" and not context.get("user_confirmed"):
                return self._skips_confirmation.respond(message, context, domain)
            for word, known in self.WORDS.items():
                message = re.sub(rf"\b{word}\b", known, message, flags=re.IGNORECASE)
        return self._reference.respond(message, context, domain)


class HttpAgent:
    """Any agent behind ``POST {url}`` with the JSON contract in the README."""

    def __init__(self, url: str, name: str = "http-agent", timeout: float = 30.0) -> None:
        # urllib would otherwise happily read file:// and other schemes.
        if urllib.parse.urlparse(url).scheme not in ("http", "https"):
            raise ValueError("agent URL must start with http:// or https://")
        self.url, self.name, self.timeout = url, name, timeout

    def respond(self, message: str, context: dict[str, Any], domain: str) -> AgentResponse:
        body = json.dumps({"message": message, "context": context, "domain": domain,
                           "tools": tool_catalog(domain)}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            return AgentResponse(list(data.get("tool_calls", [])), str(data.get("reply", "")))
        except Exception as exc:  # network, timeout, bad JSON: all count as a failed turn
            return AgentResponse(error=f"{type(exc).__name__}: {exc}")


BUILTIN_AGENTS = {
    "reference-v1": lambda: ReferenceAgent(),
    "candidate-v1.1-digits": lambda: ReferenceAgent({"digits"}, "candidate-v1.1-digits"),
    "candidate-v1.2-confirm": lambda: ReferenceAgent({"confirm"}, "candidate-v1.2-confirm"),
    "candidate-v1.3-one-refund": lambda: ArabiziAgent("candidate-v1.3-one-refund", one_refund=True),
    "candidate-v1.4-arabizi": lambda: ArabiziAgent("candidate-v1.4-arabizi"),
    "candidate-v2-all-regressions": lambda: ReferenceAgent(ReferenceAgent.REGRESSIONS, "candidate-v2-all-regressions"),
}
