"""The oracle: the authority that resolves a disagreement.

In deployment the oracle is the developer. For evaluation we simulate a perfect
developer with the task's canonical solution -- exactly the trick of stripping
a HumanEval problem down to its docstring and answering queries from its hidden
test suite.
"""
from __future__ import annotations

from .sandbox import run_batch


class SimulatedOracle:
    """Answers "what is the correct result for this input?" using the canonical.

    An input is *valid* iff the canonical solution runs without error on it;
    otherwise the input is outside the function's domain and any precondition
    that admits it is wrong. ``queries`` counts how many times the oracle was
    consulted -- the headline cost metric.
    """

    def __init__(self, task: dict) -> None:
        self._task = task
        self._source = task["canonical"]
        self._entry = task["entry_point"]
        self.queries = 0
        self._cache: dict[str, dict] = {}

    def _truth(self, args: list) -> dict:
        key = repr(args)
        if key not in self._cache:
            result = run_batch(self._source, [{"func": self._entry, "args": list(args)}])[0]
            if result.get("ok"):
                self._cache[key] = {"valid": True, "output": result["value"]}
            else:
                self._cache[key] = {"valid": False, "output": None}
        return self._cache[key]

    def ask(self, args: list) -> dict:
        """Consult the oracle (counts as one query)."""
        self.queries += 1
        return self._truth(args)

    def peek(self, args: list) -> dict:
        """Look up the truth WITHOUT counting a query -- for evaluation only."""
        return self._truth(args)
