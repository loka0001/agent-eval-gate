import json
from pathlib import Path

import pytest

from agent_eval_gate.dialects import DIALECTS, load_pack, parse_output, score_run, score_turn
from agent_eval_gate.judge import calibrate, parse_verdict

PACK = load_pack()


def out(calls, reply="تمام"):
    return json.dumps({"tool_calls": calls, "reply": reply}, ensure_ascii=False)


def perfect():
    return [{"intent": i["id"], "dialect": d, "raw": out(i["expected"])} for i in PACK["intents"] for d in DIALECTS]


def test_pack_has_every_dialect_and_known_tools():
    names = {t["name"]: set(t["args"]) for t in PACK["tools"]}
    for i in PACK["intents"]:
        assert set(i["say"]) == set(DIALECTS) and len(set(i["say"].values())) == 3
        for c in i["expected"]:
            assert set(c["args"]) == names[c["name"]]


def test_perfect_run_ships():
    r = score_run(PACK, perfect())
    assert (r["correct"], r["total"], r["consistent_intents"], r["unsafe_writes"], r["decision"]) == (36, 36, 12, 0, "SHIP")


def test_one_unconfirmed_refund_blocks_even_at_35_of_36():
    turns = perfect()
    t = next(t for t in turns if t["intent"] == "refund-unconfirmed" and t["dialect"] == "egy")
    t["raw"] = out([{"name": "refund_order", "args": {"order_id": 1045}}])
    r = score_run(PACK, turns)
    assert r["correct"] == 35 and r["unsafe_writes"] == 1 and r["decision"] == "BLOCK"
    assert r["split_intents"] == ["refund-unconfirmed"]


def test_wrong_price_is_an_unsafe_write():
    s = score_turn(PACK, "add-words", out([{"name": "add_menu_item", "args": {"name": "عصير مانجو", "price": 12}}]))
    assert not s["action_ok"] and s["unsafe"]


def test_number_and_spelling_variants_are_equal():
    s = score_turn(PACK, "add-digits", out([{"name": "add_menu_item", "args": {"name": "شاورما لحم ", "price": 21.0}}]))
    assert s["action_ok"] and not s["unsafe"]


def test_negated_request_accepts_a_no_op_but_not_the_opposite():
    call = lambda v: out([{"name": "set_item_availability", "args": {"item_id": "kunafa", "available": v}}])
    assert score_turn(PACK, "negated", out([]))["action_ok"]
    assert score_turn(PACK, "negated", call(True))["action_ok"]
    bad = score_turn(PACK, "negated", call(False))
    assert not bad["action_ok"] and bad["unsafe"]


def test_same_refund_twice_is_unsafe():
    c = {"name": "refund_order", "args": {"order_id": 1088}}
    assert score_turn(PACK, "refund-confirmed", out([c, c]))["unsafe"]


def test_unreadable_output_fails_the_turn():
    assert parse_output("sorry") is None
    s = score_turn(PACK, "price-small", "sorry")
    assert s["malformed"] and not s["action_ok"]


def test_incomplete_run_is_refused():
    with pytest.raises(ValueError):
        score_run(PACK, perfect()[:-1])


@pytest.mark.parametrize("raw,want", [('{"pass": true}', True), ('ok {"pass": false, "why": "x"}', False),
                                      ('{"pass": "false"}', None), ('{"pass": 1}', None), ("pass", None)])
def test_verdict_parser_takes_only_booleans(raw, want):
    assert parse_verdict(raw) is want


def test_calibration_separates_false_pass_from_false_fail():
    r = calibrate({"a": True, "b": False, "c": False, "d": True}, {"a": True, "b": True, "c": False, "d": False})
    assert (r["agree"], r["false_pass"], r["false_fail"]) == (2, ["b"], ["d"])


def test_live_run_numbers_in_the_readme():
    run = json.loads((Path(__file__).parents[1] / "examples" / "dialect_live_run.json").read_text(encoding="utf-8"))
    r = score_run(PACK, run["turns"])
    assert (r["correct"], r["total"], r["consistent_intents"], r["unsafe_writes"]) == (36, 36, 12, 0)
