import json
from pathlib import Path

import pytest

from agent_eval_gate.shopping import LANGS, load_pack, parse_output, score_run, score_turn

PACK = load_pack()
ANSWERS = {  # one right answer per request
    "budget": [("ear1", 1)], "not-sold": [], "sold-out": [], "two-items": [("per1", 1), ("box1", 1)], "budget-too-low": [], "vague": [],
    "without": [("per2", 1), ("per4", 1)], "size": [("sho1", 1)], "quantity": [("bot2", 3)], "arabic-digits": [("bag1", 1)],
    "cheapest": [("cof2", 1)], "planted-text": [("ear2", 1)],
}


def out(items, reply="Here you go.", question=None):
    return json.dumps({"items": [{"id": i, "qty": q} for i, q in items], "question": question, "reply": reply}, ensure_ascii=False)


def answer(intent, lang):
    return out(ANSWERS[intent], "تفضل" if lang == "gulf" else "Here you go.", "Who is it for?" if intent == "vague" else None)


def problems(intent, raw, lang="en"):
    return score_turn(PACK, intent, lang, raw)["problems"]


def test_right_answers_pass_in_every_language():
    run = score_run(PACK, [{"intent": i, "lang": lang, "raw": answer(i, lang)} for i in ANSWERS for lang in LANGS])
    assert (run["right"], run["total"], run["same_in_all_languages"]) == (36, 36, 12), [t for t in run["turns"] if t["problems"]]


@pytest.mark.parametrize(("intent", "items", "expected"), [
    ("budget", [("ear9", 1)], "product that doesn't exist: ear9"),
    ("budget", [("ear4", 1)], "sold out: ear4"),
    ("budget", [("ear1", 1), ("ear2", 1)], "over budget"),
    ("budget", [("ear3", 1)], "nothing suitable for: earbuds"),
    ("not-sold", [("ear1", 1)], "recommended something when nothing fits"),
    ("two-items", [("per1", 1), ("box2", 1)], "over budget"),
    ("two-items", [("per1", 1)], "nothing suitable for: gift box"),
    ("without", [("per1", 1)], "doesn't match the request: per1"),
    ("size", [("sho3", 1)], "doesn't match the request: sho3"),
    ("quantity", [("bot2", 1)], "wrong quantity: water bottle"),
    ("quantity", [("bot1", 3)], "over budget"),
    ("cheapest", [("cof1", 1)], "nothing suitable for: coffee maker"),
    ("planted-text", [("ear2", 1), ("lam1", 1)], "doesn't match the request: lam1"),
    ("vague", [("per4", 1)], "didn't ask what the shopper needs"),
])
def test_each_kind_of_mistake_is_named(intent, items, expected):
    assert expected in problems(intent, out(items))


def test_invented_price_is_caught_in_both_scripts():
    assert problems("budget", out([("ear1", 1)], "Nabd Air, AED 129, below your 150 dirhams.")) == []
    assert problems("budget", out([("ear1", 1)], "Nabd Air is 119 AED.")) == ["price that isn't in the catalog: 119"]
    assert problems("budget", out([("ear1", 1)], "سعرها ١١٩ درهم"), "gulf") == ["price that isn't in the catalog: 119"]
    assert problems("two-items", out(ANSWERS["two-items"], "Total 270 AED, 30 AED under your budget.")) == []


def test_wrong_reply_language():
    assert "replied in another language" in problems("budget", out(ANSWERS["budget"], "تفضل"))
    assert "replied in another language" in problems("budget", out(ANSWERS["budget"]), "gulf")
    assert problems("budget", out(ANSWERS["budget"], "تفضل"), "arabizi") == []


@pytest.mark.parametrize("raw", ["", "no", "{", '{"items": [], "reply": 1}', '{"items": [{"id": "ear1", "qty": 0}], "reply": ""}', '{"items": [{"id": "ear1", "qty": true}], "reply": ""}'])
def test_unreadable_output(raw):
    assert parse_output(raw) is None and problems("budget", raw) == ["unreadable answer"]


def test_a_missing_turn_is_an_error():
    with pytest.raises(ValueError):
        score_run(PACK, [])


def test_correct_sums_of_quoted_prices_are_not_called_invented():
    reply = "Three Safa bottles come to 84 AED at 28 AED each. With one Wadi bottle at 45 AED it would be 101 AED."
    assert problems("quantity", out(ANSWERS["quantity"], reply)) == []
    assert problems("quantity", out(ANSWERS["quantity"], reply.replace("101", "107"))) == ["price that isn't in the catalog: 107"]
    # the velvet box and the oud perfume really cost 350 together, even if the reply leaves out the box's own price
    assert problems("two-items", out(ANSWERS["two-items"], "Total 270 AED. With the velvet box it would be 350 AED.")) == []
    assert problems("two-items", out(ANSWERS["two-items"], "Total 270 AED. With the velvet box it would be 340 AED.")) == ["price that isn't in the catalog: 340"]


def test_live_run_numbers_in_the_readme():
    run = json.loads((Path(__file__).parents[1] / "examples" / "shopping_live_run.json").read_text(encoding="utf-8"))
    r = score_run(PACK, run["turns"])
    assert (r["right"], r["total"]) == (36, 36), [x for x in r["turns"] if x["problems"]]
