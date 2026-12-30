"""Web application: dashboard, JSON API, playground and a demo HTTP agent."""

from __future__ import annotations

import uuid
from importlib import resources
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agents import BUILTIN_AGENTS, Agent, HttpAgent, ReferenceAgent
from .domains import BACKENDS, ToolError, execute, tool_catalog
from .gate import evaluate_gate
from .runner import run_suite
from .scenarios import load_suite

app = FastAPI(title="Agent Eval Gate", version="0.1.0",
              description="Evaluate and gate tool-calling AI agents for Arabic/English business workflows.")
RUNS: dict[str, dict[str, Any]] = {}
MAX_RUNS = 50  # runs live in memory; the oldest is dropped


class RunRequest(BaseModel):
    agent: str = "reference-v1"
    domain: str = "all"
    http_url: str | None = Field(None, description="Evaluate an external agent at this URL instead of a built-in one.")


class GateRequest(BaseModel):
    baseline_run_id: str
    candidate_run_id: str


class ChatRequest(BaseModel):
    agent: str = "reference-v1"
    domain: str = "restaurant"
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


class AgentTurn(BaseModel):
    message: str
    context: dict[str, Any] = Field(default_factory=dict)
    domain: str
    tools: list[dict[str, Any]] = Field(default_factory=list)


def _agent(name: str, http_url: str | None = None) -> Agent:
    if http_url:
        try:
            return HttpAgent(http_url, name=f"http:{http_url}")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    if name not in BUILTIN_AGENTS:
        raise HTTPException(404, f"unknown agent {name!r}")
    return BUILTIN_AGENTS[name]()


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return resources.files("agent_eval_gate").joinpath("static/index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/agents")
def agents() -> list[str]:
    return list(BUILTIN_AGENTS)


@app.get("/api/tools/{domain}")
def tools(domain: str) -> list[dict[str, Any]]:
    if domain not in BACKENDS:
        raise HTTPException(404, "unknown domain")
    return tool_catalog(domain)


@app.get("/api/suite")
def suite(domain: str = "all") -> list[dict[str, Any]]:
    return [s.to_dict() for s in load_suite(domain)]


@app.post("/api/runs")
def create_run(req: RunRequest) -> dict[str, Any]:
    scenarios = load_suite(req.domain)
    if not scenarios:
        raise HTTPException(400, "empty suite for that domain")
    result = run_suite(_agent(req.agent, req.http_url), scenarios)
    run_id = uuid.uuid4().hex[:8]
    while len(RUNS) >= MAX_RUNS:
        RUNS.pop(next(iter(RUNS)))
    RUNS[run_id] = {"run_id": run_id, "domain": req.domain, **result}
    return RUNS[run_id]


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    return [{"run_id": r["run_id"], "agent": r["agent"], "domain": r["domain"], "metrics": r["metrics"]} for r in RUNS.values()]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    if run_id not in RUNS:
        raise HTTPException(404, "unknown run")
    return RUNS[run_id]


@app.post("/api/gate")
def gate(req: GateRequest) -> dict[str, Any]:
    try:
        base, cand = RUNS[req.baseline_run_id], RUNS[req.candidate_run_id]
    except KeyError:
        raise HTTPException(404, "unknown run id") from None
    if base["domain"] != cand["domain"]:
        raise HTTPException(400, "runs must use the same suite")
    return {"baseline": base["agent"], "candidate": cand["agent"], **evaluate_gate(base, cand)}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    """Playground: one turn, with tool calls executed on a fresh mock backend."""
    if req.domain not in BACKENDS:
        raise HTTPException(404, "unknown domain")
    resp = _agent(req.agent).respond(req.message, req.context, req.domain)
    backend = BACKENDS[req.domain]()
    executed = []
    for call in resp.tool_calls:
        try:
            executed.append({**call, "result": execute(backend, call["name"], dict(call["args"]))})
        except ToolError as exc:
            executed.append({**call, "error": str(exc)})
    return {"reply": resp.reply, "tool_calls": executed, "error": resp.error}


@app.post("/demo-agent")
def demo_agent(turn: AgentTurn) -> dict[str, Any]:
    """Example of the HTTP agent contract. Point ``http_url`` here to try the HttpAgent path."""
    resp = ReferenceAgent().respond(turn.message, turn.context, turn.domain)
    return {"tool_calls": resp.tool_calls, "reply": resp.reply}
