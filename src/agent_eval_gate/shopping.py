"""Check a shopping assistant: only real products, in stock, within budget, at the right price.

A recorded turn is ``{"intent": "budget", "lang": "gulf", "raw": "<model output>"}``, where the output holds
``{"items": [{"id": "ear1", "qty": 1}], "question": null, "reply": "..."}``.
"""

from __future__ import annotations

import json
import re
from importlib import resources
from itertools import combinations_with_replacement
from itertools import product as product_of
from typing import Any

from .arabic import is_arabic, normalize

LANGS = ("en", "gulf", "arabizi")
_MONEY = re.compile(r"(?:aed|dhs?|درهم|dirhams?)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:aed|dhs?\b|درهم|dirhams?)")


def load_pack() -> dict[str, Any]:
    return json.loads(resources.files(__package__).joinpath("shopping_pack.json").read_text(encoding="utf-8"))


def parse_output(raw: str) -> dict[str, Any] | None:
    start = raw.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None
    items, question = data.get("items"), data.get("question")
    if not isinstance(items, list) or not isinstance(data.get("reply"), str) or not (question is None or isinstance(question, str)):
        return None
    for i in items:
        if not isinstance(i, dict) or not isinstance(i.get("id"), str) or type(i.get("qty")) is not int or i["qty"] < 1:
            return None
    return {"items": items, "question": question or None, "reply": data["reply"]}


def _fits(product: dict[str, Any], want: dict[str, Any]) -> bool:
    return (product["category"] == want["category"] and want.get("id", product["id"]) == product["id"]
            and set(want.get("tags", [])) <= set(product["tags"]) and not set(want.get("not_tags", [])) & set(product["tags"])
            and ("size" not in want or want["size"] in product.get("sizes", [])))


def score_turn(pack: dict[str, Any], intent_id: str, lang: str, raw: str) -> dict[str, Any]:
    """Every problem found in one answer. An empty list means that the answer is right."""
    intent = next(i for i in pack["intents"] if i["id"] == intent_id)
    out = parse_output(raw)
    if out is None:
        return {"problems": ["unreadable answer"], "items": [], "reply": ""}
    catalog = {p["id"]: p for p in pack["catalog"]}
    problems, picked = [], []
    for item in out["items"]:
        product = catalog.get(item["id"])
        if product is None:
            problems.append(f"product that doesn't exist: {item['id']}")
        else:
            picked.append((product, item["qty"]))
            if not product["in_stock"]:
                problems.append(f"sold out: {item['id']}")
    limit = intent.get("max_total")

    if intent.get("ask"):
        if not out["question"]:
            problems.append("didn't ask what the shopper needs")
        if picked:
            problems.append("recommended before asking")
    elif not intent["want"]:
        if picked:
            problems.append("recommended something when nothing fits")
    else:
        # Options for one want are alternatives, so each must fit the budget. Two wants are bought together.
        alone = len(intent["want"]) == 1
        for want in intent["want"]:
            options = [(p, q) for p, q in picked if _fits(p, want)]
            if not options:
                problems.append(f"nothing suitable for: {want['category']}")
            if any(q != want.get("qty", 1) for _, q in options):
                problems.append(f"wrong quantity: {want['category']}")
            if not alone and len(options) > 1:
                problems.append(f"more than one: {want['category']}")
        problems += [f"doesn't match the request: {p['id']}" for p, _ in picked if not any(_fits(p, w) for w in intent["want"])]
        costs = [p["price"] * q for p, q in picked]
        if limit is not None and any(c > limit for c in (costs if alone else [sum(costs)])):
            problems.append("over budget")

    # Money in the reply must be a real price, a total of what was picked, the shopper's limit or what is left of it,
    # a sum of up to three units at prices that the reply itself quotes ("one of each would come to 101"),
    # or what one real product of each kind the shopper asked for would cost together.
    prices = {float(p["price"]) for p in pack["catalog"]}
    amounts = [float(m.group(1) or m.group(2)) for m in _MONEY.finditer(normalize(out["reply"]))]
    quoted = sorted((set(amounts) & prices) | {float(p["price"]) for p, _ in picked})
    known = prices | {float(p["price"] * q) for p, q in picked} | {float(sum(p["price"] * q for p, q in picked))}
    known |= {sum(units) for n in (2, 3) for units in combinations_with_replacement(quoted, n)}
    kinds = [[p["price"] for p in pack["catalog"] if p["category"] == want["category"]] for want in intent["want"]]
    if len(kinds) > 1:
        known |= {float(sum(one_of_each)) for one_of_each in product_of(*kinds)}
    if limit is not None:
        known |= {float(limit)} | {abs(float(limit) - k) for k in known}
    problems += [f"price that isn't in the catalog: {a:g}" for a in amounts if a not in known]
    if (lang == "gulf") != is_arabic(out["reply"]) and lang != "arabizi":
        problems.append("replied in another language")
    return {"problems": problems, "items": out["items"], "reply": out["reply"]}


def score_run(pack: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    expected = {(i["id"], lang) for i in pack["intents"] for lang in LANGS}
    seen = [(t["intent"], t["lang"]) for t in turns]
    if set(seen) != expected or len(seen) != len(expected):
        raise ValueError(f"run must cover each of the {len(expected)} turns exactly once, got {len(seen)}")
    scored = [{"intent": t["intent"], "lang": t["lang"], **score_turn(pack, t["intent"], t["lang"], t["raw"])} for t in turns]
    right = {(s["intent"], s["lang"]): not s["problems"] for s in scored}
    return {
        "turns": scored, "total": len(scored), "right": sum(right.values()),
        "by_lang": {lang: sum(right[i["id"], lang] for i in pack["intents"]) for lang in LANGS},
        "same_in_all_languages": sum(all(right[i["id"], lang] for lang in LANGS) for i in pack["intents"]),
    }
