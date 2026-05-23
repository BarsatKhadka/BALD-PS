"""Stage 7: certify the surviving spec with an implementation ensemble.

If K independently written implementations all behave identically on every
test, the spec is tight enough that implementation choices do not matter -- the
security guarantee. If they disagree, the spec still has a hole, and the
disagreeing input is a fresh discriminating probe to feed back into stage 3.
"""
from __future__ import annotations

from .sandbox import values_equal
from .specs import Implementation


def certify(task: dict, impls: list[Implementation], canonical_outputs: list) -> dict:
    """Run the ensemble on the hidden tests and measure agreement.

    Returns ``agreement`` (fraction of tests where every implementation agrees),
    ``correct_fraction`` (fraction of (impl, test) pairs matching the canonical),
    and ``holes`` (test inputs where the ensemble disagreed -- spec is leaky).
    """
    tests = task["tests"]
    rows: list[list] = []  # rows[impl][test] = value or None
    for impl in impls:
        results = impl.run(tests)
        rows.append([r["value"] if r.get("ok") else None for r in results])

    agree_count = 0
    holes: list = []
    correct_pairs = 0
    total_pairs = 0
    for ti, args in enumerate(tests):
        column = [rows[ii][ti] for ii in range(len(impls))]
        first = column[0]
        unanimous = all(values_equal(v, first) for v in column)
        if unanimous:
            agree_count += 1
        else:
            holes.append(args)
        for value in column:
            total_pairs += 1
            if values_equal(value, canonical_outputs[ti]):
                correct_pairs += 1

    n_tests = len(tests) or 1
    return {
        "agreement": agree_count / n_tests,
        "correct_fraction": correct_pairs / (total_pairs or 1),
        "holes": holes,
        "n_impls": len(impls),
        "n_tests": len(tests),
    }
