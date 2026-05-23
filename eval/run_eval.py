"""Evaluation harness.

For each task we report:

  1. Query cost      -- BALD vs random vs no-loop.
  2. Correctness     -- binary ``spec_is_correct`` and graded ``spec_score`` for
                        three regimes (no-loop / selection / synthesis), the
                        central ablation.
  3. Tightness       -- symmetric mutation-equivalence (spec-kill, impl-catch,
                        their harmonic mean), the novel validation metric.

Optional, gated by flags:
  --ablation   adds a four-condition grid {full, -interview, -resynth, -both}.
  --direct-gpt adds a one-shot LLM baseline (writes the spec without a loop).

Usage::

    python eval/run_eval.py                              # offline mock benchmark
    python eval/run_eval.py --backend openai --seeds 8
    python eval/run_eval.py --backend openai --ablation --direct-gpt
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from math import isnan

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baldps.llm import get_backend
from baldps.metrics import spec_is_correct, spec_score
from baldps.oracle import SimulatedOracle
from baldps.pipeline import run_pipeline
from baldps.specs import Spec
from baldps.synthesize import split_spec
from baldps.tasks import LIVE_ONLY_TASKS, MOCK_TASKS, TASKS, get_task
from baldps.validate import symmetric_tightness


def _bar(label: str) -> None:
    print("\n" + label)
    print("-" * len(label))


def _fmt_rate(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and isnan(x)) else f"{x:.2f}"


# --------------------------------------------------------------------------- #
# main per-task evaluation
# --------------------------------------------------------------------------- #
def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return (max(0.0, center - half), min(1.0, center + half))


def _mcnemar(a_wins: int, b_wins: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes.

    ``a_wins`` = tasks where method A is correct and B is not.
    ``b_wins`` = tasks where B is correct and A is not.
    """
    from math import comb
    n = a_wins + b_wins
    if n == 0:
        return 1.0
    k = min(a_wins, b_wins)
    # Two-tailed probability under the null that each disagreement is a coin flip.
    p_one = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * p_one)


def _paired_wins(rows_a: list[bool], rows_b: list[bool]) -> tuple[int, int, int]:
    """Per-task pairing: (only-A-correct, only-B-correct, both-or-neither)."""
    only_a = sum(1 for a, b in zip(rows_a, rows_b) if a and not b)
    only_b = sum(1 for a, b in zip(rows_a, rows_b) if b and not a)
    same = len(rows_a) - only_a - only_b
    return only_a, only_b, same


def evaluate(backend_name: str, task_ids: list[str], seeds: int,
             ablation: bool, direct_gpt: bool, specmind: bool,
             verbose: bool) -> None:
    backend = get_backend(backend_name)
    tasks = [get_task(t) for t in task_ids]

    rows = []
    ablation_rows = []
    direct_rows = []
    specmind_rows = []
    for task in tasks:
        specs = backend.sample_specs(task)
        impls = backend.sample_impls(task)
        probes = backend.propose_probes(task, specs, impls)

        bald = run_pipeline(task, backend, strategy="bald", verbose=verbose)

        # random sweep -- query counts only
        rand_q = []
        for s in range(seeds):
            rand = run_pipeline(
                task, backend, strategy="random", seed=s,
                interview=False, resynth=False,
            )
            rand_q.append(rand.queries)

        synthesis_ok = spec_is_correct(bald.final_spec, task, probes, SimulatedOracle(task))
        synthesis_score = spec_score(bald.final_spec, task, probes, SimulatedOracle(task))
        selection_ok = (
            bald.selected_spec is not None
            and spec_is_correct(bald.selected_spec, task, probes, SimulatedOracle(task))
        )
        noloop_ok = spec_is_correct(specs[0], task, probes, SimulatedOracle(task))
        noloop_score = spec_score(specs[0], task, probes, SimulatedOracle(task))

        tight = symmetric_tightness(bald.final_spec, impls, probes)

        rows.append(dict(
            task=task["id"], axes=bald.contested_axes,
            bald_q=bald.queries,
            rand_q_mean=statistics.mean(rand_q),
            rand_q_sd=statistics.pstdev(rand_q) if seeds > 1 else 0.0,
            synthesis_ok=synthesis_ok, synthesis_score=synthesis_score,
            selection_ok=selection_ok, noloop_ok=noloop_ok, noloop_score=noloop_score,
            recombined=bald.synthesis.recombined,
            converged=bald.converged,
            agreement=bald.certification["agreement"] if bald.certification else 0.0,
            spec_kill=tight["spec_kill"], impl_catch=tight["impl_catch"],
            tightness=tight["tightness"],
        ))

        if ablation:
            ablation_rows.append({
                "task": task["id"],
                "conditions": _ablation_grid(task, backend, probes),
            })

        if direct_gpt:
            src = backend.direct_spec(task)
            if src is not None and split_spec(src) is not None:
                d_spec = Spec("DIRECT", "one-shot LLM", src, "direct-gpt")
                d_ok = spec_is_correct(d_spec, task, probes, SimulatedOracle(task))
                d_score = spec_score(d_spec, task, probes, SimulatedOracle(task))
            else:
                d_ok, d_score = False, 0.0
            direct_rows.append({"task": task["id"], "ok": d_ok, "score": d_score})

        if specmind:
            sm_oracle = SimulatedOracle(task)
            sm_src = backend.specmind_baseline(task, sm_oracle, max_rounds=8)
            if sm_src is not None and split_spec(sm_src) is not None:
                sm_spec = Spec("SM", "SpecMind-style baseline", sm_src, "specmind")
                sm_ok = spec_is_correct(sm_spec, task, probes, SimulatedOracle(task))
                sm_score = spec_score(sm_spec, task, probes, SimulatedOracle(task))
            else:
                sm_ok, sm_score = False, 0.0
            specmind_rows.append({
                "task": task["id"], "ok": sm_ok, "score": sm_score,
                "queries": sm_oracle.queries,
            })

    _report(rows, seeds, backend_name)
    if ablation:
        _report_ablation(ablation_rows)
    if direct_gpt:
        _report_direct(direct_rows)
        _paired_report("synthesis", [r["synthesis_ok"] for r in rows],
                       "direct-GPT", [r["ok"] for r in direct_rows])
    if specmind:
        _report_specmind(specmind_rows)
        _paired_report("synthesis", [r["synthesis_ok"] for r in rows],
                       "SpecMind",   [r["ok"] for r in specmind_rows])


# --------------------------------------------------------------------------- #
# ablation: synthesis correctness under each {interview, resynth} setting
# --------------------------------------------------------------------------- #
_CONDITIONS = [
    ("full",        True,  True),
    ("-interview",  False, True),
    ("-resynth",    True,  False),
    ("-both",       False, False),
]


def _ablation_grid(task: dict, backend, probes: list[dict]) -> list[dict]:
    out = []
    for label, intv, rs in _CONDITIONS:
        r = run_pipeline(task, backend, strategy="bald",
                         interview=intv, resynth=rs)
        ok = spec_is_correct(r.final_spec, task, probes, SimulatedOracle(task))
        score = spec_score(r.final_spec, task, probes, SimulatedOracle(task))
        out.append({"label": label, "queries": r.queries, "ok": ok, "score": score})
    return out


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _report(rows, seeds, backend_name):
    _bar(f"Per-task results  (backend: {backend_name})")
    header = (
        f"{'task':<17}{'axes':>5}{'q.b':>5}{'q.r':>10}"
        f"{'no-loop':>9}{'select':>8}{'synth':>7}{'grade':>7}"
        f"{'kill':>6}{'catch':>7}{'tight':>7}"
    )
    print(header)
    print("-" * len(header))
    mark = {True: "yes", False: "NO"}
    for r in rows:
        print(
            f"{r['task']:<17}{r['axes']:>5}{r['bald_q']:>5}"
            f"{r['rand_q_mean']:>6.2f}±{r['rand_q_sd']:.2f}"
            f"{mark[r['noloop_ok']]:>9}{mark[r['selection_ok']]:>8}"
            f"{mark[r['synthesis_ok']]:>7}{r['synthesis_score']:>7.2f}"
            f"{_fmt_rate(r['spec_kill']):>6}{_fmt_rate(r['impl_catch']):>7}"
            f"{_fmt_rate(r['tightness']):>7}"
        )

    n = len(rows)
    rescued = sum(r["synthesis_ok"] and not r["selection_ok"] for r in rows)
    _bar("Summary")
    print(f"tasks evaluated:                   {n}")
    print(f"avg oracle queries (BALD):         {_mean(r['bald_q'] for r in rows):.2f}")
    print(
        f"avg oracle queries (random):       {_mean(r['rand_q_mean'] for r in rows):.2f}"
        f"   (mean of {seeds} seeds/task)"
    )
    print("avg oracle queries (no loop):      0.00")
    print(f"avg contested axes per task:       {_mean(r['axes'] for r in rows):.2f}")
    print()
    k_syn = sum(r["synthesis_ok"] for r in rows)
    k_sel = sum(r["selection_ok"] for r in rows)
    k_nol = sum(r["noloop_ok"] for r in rows)
    lo_s, hi_s = _wilson_ci(k_syn, n)
    lo_e, hi_e = _wilson_ci(k_sel, n)
    lo_n, hi_n = _wilson_ci(k_nol, n)
    print(
        f"spec correct (binary) -- synthesis:        {k_syn}/{n}  "
        f"(Wilson 95% CI: {lo_s:.2f}-{hi_s:.2f})"
    )
    print(
        f"spec correct (binary) -- selection only:   {k_sel}/{n}  "
        f"(Wilson 95% CI: {lo_e:.2f}-{hi_e:.2f})"
    )
    print(
        f"spec correct (binary) -- no-loop baseline: {k_nol}/{n}  "
        f"(Wilson 95% CI: {lo_n:.2f}-{hi_n:.2f})"
    )
    print()
    print(
        f"graded spec score -- synthesis:    "
        f"{_mean(r['synthesis_score'] for r in rows) * 100:.1f}%"
    )
    print(
        f"graded spec score -- no-loop:      "
        f"{_mean(r['noloop_score'] for r in rows) * 100:.1f}%"
    )
    print()
    print(
        f"symmetric tightness (synthesis):   "
        f"mean={_mean_nan(r['tightness'] for r in rows):.2f}  "
        f"spec-kill={_mean_nan(r['spec_kill'] for r in rows):.2f}  "
        f"impl-catch={_mean_nan(r['impl_catch'] for r in rows):.2f}"
    )
    print()
    print(f"tasks needing a recombination:     {sum(r['recombined'] for r in rows)}/{n}")
    print(f"tasks synthesis rescued:           {rescued}/{n}   (selection failed, synthesis succeeded)")
    print(
        f"ensemble agreement (certified):    "
        f"{_mean(r['agreement'] for r in rows) * 100:.1f}%"
    )


def _report_ablation(ablation_rows):
    _bar("Ablation: synthesis correctness across {interview, resynth} settings")
    header = f"{'condition':<14}{'queries':>9}{'binary':>11}{'graded':>9}"
    print(header)
    print("-" * len(header))
    n = len(ablation_rows)
    for i, (label, _, _) in enumerate(_CONDITIONS):
        ok = sum(1 for row in ablation_rows if row["conditions"][i]["ok"])
        score = _mean(row["conditions"][i]["score"] for row in ablation_rows)
        q = _mean(row["conditions"][i]["queries"] for row in ablation_rows)
        print(f"{label:<14}{q:>9.2f}{ok:>8}/{n:<2}{score * 100:>8.1f}%")


def _report_direct(direct_rows):
    _bar("Direct-GPT baseline: one-shot spec, no loop, no oracle")
    n = len(direct_rows)
    ok = sum(1 for r in direct_rows if r["ok"])
    lo, hi = _wilson_ci(ok, n)
    score = _mean(r["score"] for r in direct_rows)
    print(f"spec correct -- direct-gpt:     {ok}/{n}  (Wilson 95% CI: {lo:.2f}-{hi:.2f})")
    print(f"graded spec score -- direct-gpt:{score * 100:>6.1f}%")


def _report_specmind(specmind_rows):
    _bar("SpecMind-style baseline: multi-turn LLM refinement, no factoring")
    n = len(specmind_rows)
    ok = sum(1 for r in specmind_rows if r["ok"])
    lo, hi = _wilson_ci(ok, n)
    score = _mean(r["score"] for r in specmind_rows)
    q = _mean(r["queries"] for r in specmind_rows)
    print(f"spec correct -- specmind:       {ok}/{n}  (Wilson 95% CI: {lo:.2f}-{hi:.2f})")
    print(f"graded spec score -- specmind:  {score * 100:>6.1f}%")
    print(f"avg oracle queries -- specmind: {q:.2f}")


def _paired_report(name_a: str, ok_a: list[bool], name_b: str, ok_b: list[bool]):
    """Per-task paired test: McNemar two-sided p-value + win/loss breakdown."""
    only_a, only_b, same = _paired_wins(ok_a, ok_b)
    p = _mcnemar(only_a, only_b)
    print(f"  paired vs {name_b}: {name_a} wins {only_a}, ties {same}, "
          f"{name_b} wins {only_b}, McNemar p={p:.3f}")


def _mean(it):
    xs = list(it)
    return sum(xs) / len(xs) if xs else 0.0


def _mean_nan(it):
    xs = [x for x in it if not (isinstance(x, float) and isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="BALD-PS evaluation harness")
    parser.add_argument("--backend", default="mock", choices=["mock", "openai"])
    parser.add_argument("--task", help="evaluate a single task id")
    parser.add_argument("--seeds", type=int, default=20,
                        help="random-strategy seeds to average over")
    parser.add_argument("--ablation", action="store_true",
                        help="run the {interview, resynth} ablation grid too")
    parser.add_argument("--direct-gpt", action="store_true",
                        help="evaluate a one-shot LLM baseline (no loop)")
    parser.add_argument("--specmind", action="store_true",
                        help="evaluate a SpecMind-style multi-turn LLM baseline")
    parser.add_argument("--verbose", action="store_true", help="print the query trace")
    args = parser.parse_args()

    if args.task:
        task_ids = [args.task]
    elif args.backend == "mock":
        task_ids = list(MOCK_TASKS)
    else:
        task_ids = [t["id"] for t in TASKS]
    evaluate(args.backend, task_ids, args.seeds, args.ablation,
             args.direct_gpt, args.specmind, args.verbose)


if __name__ == "__main__":
    main()
