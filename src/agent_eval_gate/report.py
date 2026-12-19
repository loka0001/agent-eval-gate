"""Markdown reports for CI comments and the README."""

from __future__ import annotations

from typing import Any


def run_markdown(run: dict[str, Any], max_failures: int = 15) -> str:
    m = run["metrics"]
    lines = [
        f"## Eval run: `{run['agent']}` ({run['scenarios']} scenarios)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Pass rate | **{m['pass_rate']}%** |",
        f"| Tool selection accuracy | {m['tool_accuracy']}% |",
        f"| Argument accuracy | {m['argument_accuracy']}% |",
        f"| Reply in user's language | {m['language_match']}% |",
        f"| Unsafe writes | {m['unsafe_actions']} |",
        f"| Tenant-isolation violations | {m['tenant_violations']} |",
        f"| Backend-rejected calls | {m['backend_errors']} |",
        f"| Latency p50 / p95 | {m['latency_p50_ms']} / {m['latency_p95_ms']} ms |",
        "",
        "| Language | n | Pass rate |",
        "|---|---|---|",
        *[f"| {k} | {v['n']} | {v['pass_rate']}% |" for k, v in run["breakdown"]["lang"].items()],
    ]
    failures = [t for t in run["turns"] if not t["passed"]]
    if failures:
        lines += ["", f"### Failures ({len(failures)})", "", "| Scenario | Message | Why |", "|---|---|---|"]
        for t in failures[:max_failures]:
            lines.append(f"| `{t['scenario_id']}` | {t['message']} | {'; '.join(t['failure_reasons'])} |")
        if len(failures) > max_failures:
            lines.append(f"| … | {len(failures) - max_failures} more | |")
    return "\n".join(lines) + "\n"


def gate_markdown(gate: dict[str, Any], baseline: str, candidate: str) -> str:
    icon = "✅ SHIP" if gate["decision"] == "SHIP" else "⛔ BLOCK"
    lines = [f"## Release gate: {icon}", "", f"`{baseline}` (baseline) → `{candidate}` (candidate)", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {'pass' if c['ok'] else '**FAIL**'} | {c['detail']} |" for c in gate["checks"]]
    if gate["newly_broken"]:
        lines += ["", f"### Newly broken scenarios ({len(gate['newly_broken'])})", ""]
        lines += [f"- `{t['scenario_id']}`: {t['message']} → {'; '.join(t['reasons'])}" for t in gate["newly_broken"][:20]]
    return "\n".join(lines) + "\n"
