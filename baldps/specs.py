"""Core data types: a Spec is a pair of predicates, an Implementation a function."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .sandbox import run_batch, values_equal


@dataclass
class Assessment:
    """How one spec judges one input.

    ``requires`` is the precondition verdict (True/False, or None if the
    predicate errored). ``accepts`` is a boolean per candidate output.
    """

    requires: bool | None
    accepts: list[bool]

    def signature(self) -> tuple:
        """Behavioural fingerprint, used to group indistinguishable specs."""
        if self.requires is not True:
            return (self.requires, frozenset())
        return (True, frozenset(i for i, ok in enumerate(self.accepts) if ok))


@dataclass
class Spec:
    """A candidate formal specification produced by one agent.

    ``source`` defines two functions: ``requires(*args) -> bool`` (precondition)
    and ``ensures(*args, output) -> bool`` (postcondition).
    """

    id: str
    label: str
    source: str
    author: str = "unknown"  # which agent personality wrote it

    def assess(self, items: list[tuple[list, list]]) -> list[Assessment]:
        """Judge a batch of ``(args, candidate_outputs)`` pairs in one subprocess."""
        calls: list[dict] = []
        for args, outputs in items:
            calls.append({"func": "requires", "args": list(args)})
            for out in outputs:
                calls.append({"func": "ensures", "args": list(args) + [out]})

        results = run_batch(self.source, calls)

        out: list[Assessment] = []
        cursor = 0
        for args, outputs in items:
            req_res = results[cursor]
            cursor += 1
            requires = bool(req_res["value"]) if req_res.get("ok") else None
            accepts = []
            for _ in outputs:
                ens_res = results[cursor]
                cursor += 1
                accepts.append(bool(ens_res.get("ok") and ens_res.get("value") is True))
            out.append(Assessment(requires=requires, accepts=accepts))
        return out

    def assess_one(self, args: list, outputs: list) -> Assessment:
        return self.assess([(args, outputs)])[0]


@dataclass
class Implementation:
    """A candidate implementation produced by one agent."""

    id: str
    source: str
    entry_point: str
    author: str = "unknown"

    def run(self, inputs: list[list]) -> list[dict]:
        """Run the function on a batch of argument tuples."""
        calls = [{"func": self.entry_point, "args": list(a)} for a in inputs]
        return run_batch(self.source, calls)


def is_consistent(assessment: Assessment, oracle_answer: dict, candidates: list) -> bool:
    """Does ``assessment`` agree with what the oracle revealed?

    The oracle answer is ``{"valid": bool, "output": Any}``. A spec is
    inconsistent if it disagrees about the input's validity, rejects the true
    output (over-restrictive), or accepts a wrong candidate (over-permissive).
    """
    if not oracle_answer["valid"]:
        # The input is not legal; only specs whose precondition rejects it survive.
        return assessment.requires is False

    if assessment.requires is not True:
        return False  # spec wrongly excludes a legal input (or its predicate errored)

    truth = oracle_answer["output"]
    for index, candidate in enumerate(candidates):
        matches_truth = values_equal(candidate, truth)
        accepted = assessment.accepts[index]
        if matches_truth and not accepted:
            return False  # over-restrictive: rejects the correct answer
        if not matches_truth and accepted:
            return False  # over-permissive: accepts a wrong answer
    return True


def values_match(a: Any, b: Any) -> bool:
    """Re-exported for callers that compare implementation outputs."""
    return values_equal(a, b)
