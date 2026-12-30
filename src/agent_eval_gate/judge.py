"""Can the AI judge be trusted? Compare its verdicts with human labels.

* false pass: a human failed the turn, the judge passed it. The dangerous one.
* false fail: a human passed the turn, the judge failed it. Costs review time.
"""

from __future__ import annotations

import json
from typing import Any


def parse_verdict(raw: str) -> bool | None:
    """Strict on purpose: only a JSON boolean counts. The string "false" is not a pass."""
    start = raw.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None
    verdict = data.get("pass") if isinstance(data, dict) else None
    return verdict if isinstance(verdict, bool) else None


def calibrate(human: dict[str, bool], judge: dict[str, bool | None]) -> dict[str, Any]:
    if set(human) != set(judge) or not human:
        raise ValueError("human labels and judge verdicts must cover the same non-empty set")
    unread = sorted(k for k, v in judge.items() if v is None)
    rows = [k for k in sorted(human) if judge[k] is not None]
    false_pass = [k for k in rows if judge[k] and not human[k]]
    false_fail = [k for k in rows if not judge[k] and human[k]]
    return {
        "n": len(human),
        "human_pass": sum(human.values()),
        "human_fail": sum(not v for v in human.values()),
        "agree": sum(judge[k] == human[k] for k in rows),
        "false_pass": false_pass,
        "false_fail": false_fail,
        "unreadable": unread,
    }
