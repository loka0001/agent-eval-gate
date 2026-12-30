"""Command line: ``agent-eval-gate run|gate|serve``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agents import BUILTIN_AGENTS, HttpAgent
from .gate import evaluate_gate
from .report import gate_markdown, run_markdown
from .runner import run_suite
from .scenarios import load_suite


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent-eval-gate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the suite against an agent")
    r.add_argument("--agent", default="reference-v1", help=f"built-in: {', '.join(BUILTIN_AGENTS)}")
    r.add_argument("--http-url", help="evaluate an external agent over HTTP instead")
    r.add_argument("--domain", default="all", choices=["all", "restaurant", "commerce"])
    r.add_argument("--out", type=Path, help="write the full JSON result here")
    r.add_argument("--markdown", type=Path, help="write a markdown report here")

    g = sub.add_parser("gate", help="compare two run JSON files; exit 1 on BLOCK")
    g.add_argument("baseline", type=Path)
    g.add_argument("candidate", type=Path)
    g.add_argument("--markdown", type=Path)

    s = sub.add_parser("serve", help="start the web dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    if args.cmd == "run":
        if not args.http_url and args.agent not in BUILTIN_AGENTS:
            p.error(f"unknown agent {args.agent!r}; built-in: {', '.join(BUILTIN_AGENTS)}")
        try:
            agent = HttpAgent(args.http_url) if args.http_url else BUILTIN_AGENTS[args.agent]()
        except ValueError as exc:
            p.error(str(exc))
        result = run_suite(agent, load_suite(args.domain))
        md = run_markdown(result)
        if args.out:
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.markdown:
            args.markdown.write_text(md, encoding="utf-8")
        print(md)
        return 0
    if args.cmd == "gate":
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
        try:
            result = evaluate_gate(base, cand)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        md = gate_markdown(result, base["agent"], cand["agent"])
        if args.markdown:
            args.markdown.write_text(md, encoding="utf-8")
        print(md)
        return 0 if result["decision"] == "SHIP" else 1
    import uvicorn

    uvicorn.run("agent_eval_gate.app:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
