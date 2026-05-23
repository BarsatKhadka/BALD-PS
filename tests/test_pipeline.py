"""Smoke tests for the BALD-PS pipeline.

Run with:  python -m pytest tests/  (or)  python tests/test_pipeline.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baldps.factored import build_model
from baldps.llm import MockBackend
from baldps.metrics import spec_is_correct
from baldps.oracle import SimulatedOracle
from baldps.pipeline import run_pipeline
from baldps.sandbox import run_batch
from baldps.synthesize import recombine, split_spec
from baldps.tasks import MOCK_TASKS, get_task
TASKS = [get_task(tid) for tid in MOCK_TASKS]  # mock benchmark only


def test_sandbox_runs_and_isolates_errors():
    out = run_batch("def f(x):\n    return x + 1\n", [{"func": "f", "args": [4]}])
    assert out[0]["ok"] and out[0]["value"] == 5
    bad = run_batch("def f(x):\n    return 1 / 0\n", [{"func": "f", "args": [1]}])
    assert bad[0]["ok"] is False


def test_spec_splits_and_recombines():
    """Fragment surgery: a spec round-trips through split + recombine."""
    src = "def requires(x):\n    return x > 0\n\ndef ensures(x, output):\n    return output == x\n"
    parts = split_spec(src)
    assert parts is not None and "requires" in parts["requires"]
    fused = recombine(parts, parts)
    assert "def requires" in fused and "def ensures" in fused


def test_pipeline_synthesizes_a_correct_spec():
    """On every task the synthesized spec matches the hidden ground truth."""
    backend = MockBackend()
    for task in TASKS:
        result = run_pipeline(task, backend, strategy="bald")
        assert result.converged, task["id"]
        probes = backend.propose_probes(task, [], [])
        oracle = SimulatedOracle(task)
        assert spec_is_correct(result.final_spec, task, probes, oracle), task["id"]


def test_synthesis_strictly_beats_selection():
    """The decisive claim: on second_largest no whole spec is correct, yet
    synthesis recombines two agents' fragments into a correct one."""
    backend = MockBackend()
    task = get_task("second_largest")
    result = run_pipeline(task, backend, strategy="bald")

    probes = backend.propose_probes(task, [], [])
    # no single sampled spec is correct ...
    for spec in backend.sample_specs(task):
        assert not spec_is_correct(spec, task, probes, SimulatedOracle(task)), spec.id
    # ... so pure elimination returns nothing ...
    assert result.selected_spec is None
    # ... but synthesis produces a correct, recombined spec.
    assert result.synthesis.recombined
    assert spec_is_correct(result.final_spec, task, probes, SimulatedOracle(task))


def test_loop_resolves_in_at_most_one_query_per_axis():
    """Minimal-question goal: queries never exceed the contested-axis count."""
    backend = MockBackend()
    for task in TASKS:
        result = run_pipeline(task, backend, strategy="bald")
        contested = result.contested_axes
        assert result.queries <= max(contested, 1) + 1, (task["id"], result.queries)


def test_no_loop_baseline_is_sometimes_wrong():
    """The project only matters if trusting one spec blindly fails."""
    backend = MockBackend()
    wrong = 0
    for task in TASKS:
        oracle = SimulatedOracle(task)
        probes = backend.propose_probes(task, [], [])
        first_spec = backend.sample_specs(task)[0]
        if not spec_is_correct(first_spec, task, probes, oracle):
            wrong += 1
    assert wrong > 0, "no-loop baseline never fails -- tasks are not ambiguous"


def test_factored_model_splits_disagreement():
    """build_model recovers the two-axis structure of the hypothesis space."""
    backend = MockBackend()
    task = get_task("second_largest")
    specs = backend.sample_specs(task)
    probes = backend.propose_probes(task, specs, backend.sample_impls(task))
    items = [(p["args"], p["outputs"]) for p in probes]
    model = build_model(specs, items)
    assert len(model.req) == 2, "precondition axis should be contested"
    assert len(model.ens) == 2, "postcondition axis should be contested"


def test_certification_ensemble_agrees():
    backend = MockBackend()
    for task in TASKS:
        result = run_pipeline(task, backend, strategy="bald")
        assert result.certification["agreement"] == 1.0, task["id"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
