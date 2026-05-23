"""Walk through the pipeline on a single task, printing every stage.

    python demo.py                      # find_max_index, mock backend
    python demo.py second_largest       # the synthesis-vs-selection task
    python demo.py truncate_number --backend openai
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baldps.llm import get_backend
from baldps.metrics import spec_is_correct
from baldps.oracle import SimulatedOracle
from baldps.pipeline import run_pipeline
from baldps.tasks import TASKS, get_task


def main() -> None:
    parser = argparse.ArgumentParser(description="BALD-PS single-task demo")
    parser.add_argument("task", nargs="?", default="find_max_index")
    parser.add_argument("--backend", default="mock", choices=["mock", "openai"])
    parser.add_argument("--strategy", default="bald", choices=["bald", "random"])
    args = parser.parse_args()

    known = {t["id"] for t in TASKS}
    if args.task not in known:
        print(f"unknown task {args.task!r}. choose from: {', '.join(sorted(known))}")
        raise SystemExit(1)

    backend = get_backend(args.backend)
    task = get_task(args.task)
    result = run_pipeline(task, backend, strategy=args.strategy, verbose=True)

    synth = result.synthesis
    print("\n--- result ---")
    print(f"contested axes : {result.contested_axes} "
          f"(precondition: {result.init_req_classes} readings, "
          f"postcondition: {result.init_ens_classes} readings)")
    print(f"oracle queries : {result.queries}")
    print(f"converged      : {result.converged}")
    print(f"synthesized    : {synth.spec.label}")
    print(f"                 {synth.note}")
    if result.selected_spec is not None:
        print(f"elimination    : would return {result.selected_spec.id} "
              f"({result.selected_spec.author})")
    else:
        print("elimination    : returns nothing -- no single agent's spec is "
              "consistent with the evidence")

    # Confront the synthesized spec with the hidden ground truth.
    probes = backend.propose_probes(task, [], [])
    correct = spec_is_correct(synth.spec, task, probes, SimulatedOracle(task))
    print(f"spec correct   : {'yes' if correct else 'NO'}")

    cert = result.certification or {}
    print(
        f"certification  : {cert.get('n_impls', 0)} implementations, "
        f"ensemble agreement {cert.get('agreement', 0) * 100:.0f}% "
        f"on {cert.get('n_tests', 0)} hidden tests"
    )
    if cert.get("holes"):
        print(f"  spec holes detected at: {cert['holes']}")


if __name__ == "__main__":
    main()
