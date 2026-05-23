"""Evaluation metrics.

A spec is judged against the oracle (the canonical solution) on every probe and
every hidden test: it must agree about which inputs are legal, accept the true
output, and reject wrong ones. This is the ground-truth check the active loop is
trying to reach without ever seeing the tests.

Two metrics, deliberately:

* ``spec_is_correct`` -- the strict, binary verdict: the spec must agree with the
  oracle on *every* checked input. This is what a tight specification means.
* ``spec_score``      -- the graded version: the *fraction* of checks the spec
  passes. The binary verdict is harsh on an LLM-written spec that is right
  almost everywhere; the graded score shows how close it came.
"""
from __future__ import annotations

from .oracle import SimulatedOracle
from .sandbox import values_equal
from .specs import Spec, is_consistent


def _checks(spec: Spec, task: dict, probes: list[dict], oracle: SimulatedOracle):
    """Yield one boolean per (input, oracle-answer) consistency check."""
    items: list[tuple[list, list]] = [(p["args"], list(p["outputs"])) for p in probes]
    items += [(args, []) for args in task["tests"]]
    for args, candidates in items:
        answer = oracle.peek(args)  # does not count as a query
        if answer["valid"]:
            truth = answer["output"]
            if not any(values_equal(c, truth) for c in candidates):
                candidates = candidates + [truth]
        assessment = spec.assess_one(args, candidates)
        yield is_consistent(assessment, answer, candidates)


def spec_is_correct(
    spec: Spec, task: dict, probes: list[dict], oracle: SimulatedOracle
) -> bool:
    """True iff the spec is consistent with the oracle on *every* checked input."""
    return all(_checks(spec, task, probes, oracle))


def spec_score(
    spec: Spec, task: dict, probes: list[dict], oracle: SimulatedOracle
) -> float:
    """Fraction of consistency checks the spec passes (1.0 == fully correct)."""
    results = list(_checks(spec, task, probes, oracle))
    return sum(results) / len(results) if results else 1.0
