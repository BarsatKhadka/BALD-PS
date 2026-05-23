"""Subprocess sandbox entry point.

Reads a JSON job ``{"source": str, "calls": [{"func": str, "args": list}]}``
from stdin, executes ``source`` in a fresh namespace, invokes each call, and
writes a JSON list of result dicts to stdout. One isolated process per job
keeps LLM-generated code from corrupting the parent.
"""
import json
import sys
import traceback


def main() -> None:
    job = json.load(sys.stdin)
    source = job["source"]
    calls = job["calls"]

    namespace: dict = {}
    try:
        exec(compile(source, "<sandbox>", "exec"), namespace)
    except Exception:  # noqa: BLE001 - the module itself failed to load
        err = "module-error: " + traceback.format_exc().strip().splitlines()[-1]
        json.dump([{"ok": False, "error": err} for _ in calls], sys.stdout)
        return

    results = []
    for call in calls:
        fn = namespace.get(call["func"])
        if not callable(fn):
            results.append({"ok": False, "error": "no-func: " + call["func"]})
            continue
        try:
            value = fn(*call["args"])
        except Exception:  # noqa: BLE001 - runtime error inside the call
            line = traceback.format_exc().strip().splitlines()[-1]
            results.append({"ok": False, "error": line})
            continue
        try:
            json.dumps(value)
            results.append({"ok": True, "value": value})
        except (TypeError, ValueError):
            # Non-serialisable result: keep its repr so callers can still see it.
            results.append({"ok": True, "value": repr(value), "repr": True})

    json.dump(results, sys.stdout)


if __name__ == "__main__":
    main()
