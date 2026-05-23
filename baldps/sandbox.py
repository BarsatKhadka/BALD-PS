"""Run untrusted Python in an isolated subprocess with a wall-clock timeout."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

_RUNNER = os.path.join(os.path.dirname(__file__), "_runner.py")


def run_batch(source: str, calls: list[dict], timeout: float = 5.0) -> list[dict]:
    """Execute ``source`` and invoke every call in ``calls``.

    ``calls`` is a list of ``{"func": str, "args": list}``. Returns one result
    dict per call: ``{"ok": True, "value": ...}`` or ``{"ok": False, "error": ...}``.
    On a batch timeout the calls are retried individually so a single
    non-terminating call cannot poison its neighbours.
    """
    if not calls:
        return []

    job = json.dumps({"source": source, "calls": calls})
    try:
        proc = subprocess.run(
            [sys.executable, _RUNNER],
            input=job,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        if len(calls) > 1:
            out: list[dict] = []
            for call in calls:
                out.extend(run_batch(source, [call], timeout=timeout))
            return out
        return [{"ok": False, "error": "timeout"}]

    if proc.returncode != 0 or not proc.stdout.strip():
        tail = (proc.stderr or "").strip()[-200:]
        return [{"ok": False, "error": f"runner-crash: {tail}"} for _ in calls]

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return [{"ok": False, "error": "bad-output"} for _ in calls]


def values_equal(a: Any, b: Any, tol: float = 1e-6) -> bool:
    """Compare two output values, tolerant of floats and nested lists."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(values_equal(x, y, tol) for x, y in zip(a, b))
    return a == b
