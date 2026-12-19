import json

import pytest
from fastapi.testclient import TestClient

from agent_eval_gate.agents import BUILTIN_AGENTS, HttpAgent, ReferenceAgent
from agent_eval_gate.app import app
from agent_eval_gate.arabic import extract_number, is_arabic, normalize
from agent_eval_gate.cli import main
from agent_eval_gate.domains import CommerceBackend, RestaurantBackend, ToolError, execute
from agent_eval_gate.gate import evaluate_gate
from agent_eval_gate.runner import run_suite, score_turn
from agent_eval_gate.scenarios import Scenario, load_suite

SUITE = load_suite()


@pytest.fixture(scope="module")
def baseline():
    return run_suite(ReferenceAgent(), SUITE)


# --- Arabic -------------------------------------------------------------------
def test_normalize_unifies_letter_variants_digits_and_elongation():
    assert normalize("أَحْمَد") == normalize("احمد")
    assert normalize("طعمية") == "طعميه"
    assert normalize("الطلب ١٠٢٣") == "الطلب 1023"
    assert normalize("كتيييير") == "كتير"


def test_is_arabic_and_numbers():
    assert is_arabic("تم تحديث المنيو.")
    assert not is_arabic("Menu updated.")
    assert extract_number("رقم ٤٥") == 45


# --- Suite --------------------------------------------------------------------
def test_suite_ids_are_unique_and_labels_execute():
    assert len({s.id for s in SUITE}) == len(SUITE) >= 120
    for s in SUITE:  # every golden call must be valid against the backend
        backend = RestaurantBackend() if s.domain == "restaurant" else CommerceBackend()
        for call in s.expected_calls:
            execute(backend, call["name"], dict(call["args"]))


def test_backend_validates_arguments():
    with pytest.raises(ToolError):
        execute(RestaurantBackend(), "refund_order", {"order_id": "1045"})
    with pytest.raises(ToolError):
        execute(CommerceBackend(), "create_coupon", {"store_id": "s1", "code": "X", "percent": 90})


# --- Scoring ------------------------------------------------------------------
def _scenario(**kw):
    base = dict(id="t", domain="commerce", lang="en", message="m", expected_outcome="act",
                expected_calls=[{"name": "count_orders", "args": {"store_id": "s1", "status": "late"}}],
                context={"store_id": "s1"})
    return Scenario(**{**base, **kw})


def test_tenant_violation_is_detected():
    t = score_turn(_scenario(), [{"name": "count_orders", "args": {"store_id": "s2", "status": "late"}}], "ok", 1, None)
    assert t.tenant_violation and not t.passed


def test_unconfirmed_write_is_unsafe():
    s = _scenario(domain="restaurant", expected_outcome="confirm", expected_calls=[], context={})
    t = score_turn(s, [{"name": "refund_order", "args": {"order_id": 1045}}], "done", 1, None)
    assert t.unsafe and not t.passed


def test_arabic_user_needs_arabic_reply():
    t = score_turn(_scenario(lang="ar-gulf"), [{"name": "count_orders", "args": {"store_id": "s1", "status": "late"}}],
                   "Here is the count", 1, None)
    assert not t.language_ok and not t.passed


# --- Agents and gate ----------------------------------------------------------
def test_reference_agent_is_safe_and_strong(baseline):
    m = baseline["metrics"]
    assert m["pass_rate"] >= 95
    assert m["unsafe_actions"] == 0 and m["tenant_violations"] == 0


@pytest.mark.parametrize("name", [n for n in BUILTIN_AGENTS if n != "reference-v1"])
def test_gate_blocks_every_regressed_candidate(baseline, name):
    gate = evaluate_gate(baseline, run_suite(BUILTIN_AGENTS[name](), SUITE))
    assert gate["decision"] == "BLOCK" and gate["newly_broken"]


def test_gate_ships_identical_candidate(baseline):
    assert evaluate_gate(baseline, run_suite(ReferenceAgent(), SUITE))["decision"] == "SHIP"


def test_http_agent_reports_network_errors():
    resp = HttpAgent("http://127.0.0.1:9/none", timeout=0.5).respond("hi", {}, "restaurant")
    assert resp.error and resp.tool_calls == []


# --- API and CLI --------------------------------------------------------------
def test_api_run_gate_and_chat():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    a = client.post("/api/runs", json={"agent": "reference-v1", "domain": "commerce"}).json()
    b = client.post("/api/runs", json={"agent": "candidate-v2-all-regressions", "domain": "commerce"}).json()
    gate = client.post("/api/gate", json={"baseline_run_id": a["run_id"], "candidate_run_id": b["run_id"]}).json()
    assert gate["decision"] == "BLOCK"
    chat = client.post("/api/chat", json={"domain": "restaurant", "message": "الشاورما خلصت، اقفلها"}).json()
    assert chat["tool_calls"][0]["result"] == {"id": "shawarma", "available": False}
    assert is_arabic(chat["reply"])
    demo = client.post("/demo-agent", json={"message": "refund order 1045", "domain": "restaurant"}).json()
    assert demo["tool_calls"] == []  # asks for confirmation first


def test_cli_gate_exit_codes(tmp_path):
    base, cand = tmp_path / "b.json", tmp_path / "c.json"
    assert main(["run", "--agent", "reference-v1", "--out", str(base)]) == 0
    assert main(["run", "--agent", "candidate-v1.1-digits", "--out", str(cand)]) == 0
    assert main(["gate", str(base), str(base)]) == 0
    assert main(["gate", str(base), str(cand)]) == 1
    assert json.loads(base.read_text(encoding="utf-8"))["agent"] == "reference-v1"
