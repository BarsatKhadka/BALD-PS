"""The end-to-end pipeline: requirement -> certified specification.

Stages:
  1  input         -- an ambiguous natural-language requirement
  2  sample        -- N specs from N agent personalities
  3  discriminate  -- probe inputs on which the specs disagree
  4  factor        -- split the disagreement into a precondition axis and a
                      postcondition axis (``factored.py``)
  5  select query  -- BALD: the probe whose answer most evenly splits the
                      remaining classes, summed over both axes
  6  ask oracle    -- one dual-purpose answer shrinks both axes; loop 5-6 until
                      each axis is a singleton
  7  synthesize    -- compose the surviving precondition fragment with the
                      surviving postcondition fragment
  8  certify       -- an implementation ensemble must agree

The loop gathers evidence; synthesis turns it into a spec. Pure *selection*
keeps whichever whole spec survived elimination -- and on a genuinely ambiguous
task there may be none, because the correct spec mixes two agents' fragments.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .certify import certify
from .factored import (
    build_model,
    is_evidence_consistent,
    select_query,
    surviving_whole_spec,
    synthesize,
    update,
)
from .llm import Backend
from .oracle import SimulatedOracle
from .probes import merge_probes, probes_from_inputs
from .sandbox import values_equal
from .specs import Spec
from .synthesize import SynthesisResult, split_spec


@dataclass
class PipelineResult:
    task_id: str
    strategy: str
    specs_sampled: list[Spec]
    synthesis: SynthesisResult            # the synthesized final spec + provenance
    selected_spec: Spec | None            # what pure elimination returns (ablation)
    queries: int
    converged: bool
    init_req_classes: int = 1             # contested precondition readings at start
    init_ens_classes: int = 1             # contested postcondition readings at start
    history: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    certification: dict | None = None

    @property
    def final_spec(self) -> Spec:
        """The headline output: the synthesized specification."""
        return self.synthesis.spec

    @property
    def contested_axes(self) -> int:
        """How many axes started with a genuine disagreement to resolve."""
        return (self.init_req_classes > 1) + (self.init_ens_classes > 1)


def _augmented_candidates(probe_outputs: list, oracle_answer: dict) -> list:
    """Ensure the oracle's true output is among the candidates to test against."""
    candidates = list(probe_outputs)
    if oracle_answer["valid"]:
        truth = oracle_answer["output"]
        if not any(values_equal(c, truth) for c in candidates):
            candidates.append(truth)
    return candidates


def _make_resynth_spec(source: str | None) -> Spec | None:
    if source is None or split_spec(source) is None:
        return None
    return Spec(
        id="SYN",
        label="regenerated from every agent's reading + the oracle evidence",
        source=source,
        author="synthesis",
    )


def _first_violation(spec: Spec, evidence: list[dict], task: dict) -> str | None:
    """Describe the first evidence point ``spec`` contradicts -- a short string
    the self-debug retry can feed back to the LLM."""
    from .specs import is_consistent
    entry = task["entry_point"]
    for e in evidence:
        assessment = spec.assess_one(e["args"], e["candidates"])
        if is_consistent(assessment, e["answer"], e["candidates"]):
            continue
        call = f"{entry}({', '.join(repr(a) for a in e['args'])})"
        ans = e["answer"]
        if not ans["valid"]:
            return f"{call} should be an INVALID call (precondition must reject it) but your requires() admits it"
        truth = ans["output"]
        if assessment.requires is not True:
            return f"{call} is a LEGAL call (oracle gave {truth!r}) but your requires() rejects it"
        return (
            f"{call} should return {truth!r} but your ensures() does not accept "
            f"that output (or it accepts a wrong candidate among {e['candidates']!r})"
        )
    return None


def run_pipeline(
    task: dict,
    backend: Backend,
    *,
    strategy: str = "bald",
    oracle: SimulatedOracle | None = None,
    max_queries: int = 20,
    seed: int = 0,
    interview: bool = True,
    resynth: bool = True,
    verbose: bool = False,
) -> PipelineResult:
    """Run the pipeline for one task and one query strategy."""
    rng = random.Random(seed)
    oracle = oracle or SimulatedOracle(task)

    # -- stages 2-3: sample specs / impls / probes ----------------------------
    specs = backend.sample_specs(task)
    impls = backend.sample_impls(task)
    probes = backend.propose_probes(task, specs, impls)

    # -- stage 3.5: interview the requirement for clarifying questions --------
    # Disagreement-driven probing is blind to ambiguities every agent resolves
    # the same (wrong) way. The interviewer reads the requirement itself and
    # asks the questions a careful engineer would; we fold them into the probe
    # pool and audit them after the loop (below).
    questions = backend.interview(task) if interview else []
    if questions:
        probes = merge_probes(
            probes, probes_from_inputs([q["args"] for q in questions], impls)
        )
    items = [(p["args"], p["outputs"]) for p in probes]

    # -- stage 4: factor the disagreement into two axes -----------------------
    model = build_model(specs, items)
    init_req, init_ens = len(model.req), len(model.ens)

    if verbose:
        print(f"\n=== {task['id']} | strategy={strategy} ===")
        print(f"requirement: {task['prompt']}")
        for s in specs:
            print(f"  {s.id} [{s.author}] {s.label}")
        print(
            f"sampled {len(specs)} specs, {len(probes)} probes, {len(impls)} impls "
            f"-- {init_req} precondition class(es), {init_ens} postcondition class(es)"
        )

    # -- stages 5-6: the active-learning loop ---------------------------------
    used: set[int] = set()
    history: list[dict] = []
    evidence: list[dict] = []

    while not model.resolved and oracle.queries < max_queries:
        remaining = [i for i in range(len(probes)) if i not in used]
        choice = select_query(model, remaining, strategy, rng)
        if choice is None:
            break  # no remaining probe carries information -- probe pool too thin

        pi = choice["probe_index"]
        used.add(pi)
        probe = probes[pi]
        answer = oracle.ask(probe["args"])
        candidates = _augmented_candidates(probe["outputs"], answer)
        evidence.append(
            {"args": probe["args"], "answer": answer, "candidates": candidates}
        )

        before = (len(model.req), len(model.ens))
        model = update(model, pi, probe["args"], answer, candidates)
        after = (len(model.req), len(model.ens))
        step = {
            "query": oracle.queries,
            "probe_args": probe["args"],
            "req_bits": round(choice["req_bits"], 3),
            "ens_bits": round(choice["ens_bits"], 3),
            "bits": round(choice["bits"], 3),
            "oracle": "invalid input" if not answer["valid"] else answer["output"],
            "req_before": before[0], "req_after": len(model.req),
            "ens_before": before[1], "ens_after": len(model.ens),
        }
        history.append(step)
        if verbose:
            axis = ("precondition" if step["req_before"] != step["req_after"]
                    else "postcondition" if step["ens_before"] != step["ens_after"]
                    else "neither")
            print(
                f"  Q{step['query']}: probe={step['probe_args']} "
                f"bits={step['bits']} (req {step['req_bits']}, ens {step['ens_bits']}) "
                f"oracle={step['oracle']} -> resolved {axis}; "
                f"axes now req={step['req_after']} ens={step['ens_after']}"
            )

        if after == before:
            # The probe carried information yet shrank neither axis -- the
            # only cause is evidence the classes cannot jointly satisfy
            # (e.g. a malformed probe whose predicates error). Stop rather
            # than burn queries chasing a contradiction.
            break

    converged = model.resolved

    # -- stage 6.5: audit -- ask the interviewer's questions the loop skipped --
    # The disagreement loop only queries where agents differ; an ambiguity they
    # all resolve alike is never asked. Here we put each remaining interviewer
    # question to the oracle so a *unanimous* wrong reading still gets caught.
    probe_at = {repr(p["args"]): i for i, p in enumerate(probes)}
    asked = {repr(e["args"]) for e in evidence}
    audit_budget = 4  # keep elicitation minimal -- a few tie-breakers, not a quiz
    for q in questions:
        if oracle.queries >= max_queries or audit_budget <= 0:
            break
        qkey = repr(q["args"])
        if qkey in asked or qkey not in probe_at:
            continue
        audit_budget -= 1
        pi = probe_at[qkey]
        probe = probes[pi]
        answer = oracle.ask(probe["args"])
        candidates = _augmented_candidates(probe["outputs"], answer)
        evidence.append(
            {"args": probe["args"], "answer": answer, "candidates": candidates}
        )
        before = (len(model.req), len(model.ens))
        model = update(model, pi, probe["args"], answer, candidates)
        history.append({
            "query": oracle.queries,
            "probe_args": probe["args"],
            "question": q["question"],
            "phase": "audit",
            "oracle": "invalid input" if not answer["valid"] else answer["output"],
            "req_before": before[0], "req_after": len(model.req),
            "ens_before": before[1], "ens_after": len(model.ens),
        })
        asked.add(qkey)
        if verbose:
            print(f"  audit: {q['question']!r} probe={probe['args']} "
                  f"-> oracle={history[-1]['oracle']}")

    # -- stage 7: synthesize the final spec from the resolved model -----------
    synth = synthesize(model, specs)

    # -- stage 7.5: optionally regenerate from evidence -----------------------
    # Recombination is bounded by the fragments the agents wrote. A backend
    # that can call an LLM may regenerate a spec from every reading + every
    # oracle answer; we adopt it only if it agrees with all paid-for evidence.
    if resynth:
        resynth_src = backend.resynthesize(task, specs, evidence)
        candidate = _make_resynth_spec(resynth_src)
        # self-debug retry: if the first attempt contradicts an evidence point,
        # tell the LLM which point and ask it to fix it. Lifts live correctness
        # by ~1-2 tasks at one extra API call per failure.
        if candidate is not None and not is_evidence_consistent(candidate, evidence):
            violation = _first_violation(candidate, evidence, task)
            if violation is not None:
                fixed = backend.resynthesize(
                    task, specs, evidence,
                    prior_failure={"source": resynth_src, "violation": violation},
                )
                fixed_cand = _make_resynth_spec(fixed)
                if fixed_cand is not None and is_evidence_consistent(fixed_cand, evidence):
                    candidate = fixed_cand

        if candidate is not None and is_evidence_consistent(candidate, evidence):
            synth = SynthesisResult(
                spec=candidate, requires_from="*", ensures_from="*",
                recombined=True, requires_support=len(specs),
                ensures_support=len(specs),
                note="regenerated by an LLM synthesizer from all readings and "
                     "all oracle answers -- beyond a recombination of fragments",
            )

    selected = surviving_whole_spec(specs, evidence)
    if verbose:
        print(
            f"  synthesized: requires<-{synth.requires_from} "
            f"ensures<-{synth.ensures_from} "
            f"({'recombined' if synth.recombined else 'consensus'}); "
            f"elimination baseline: "
            f"{selected.id if selected else 'no single agent spec survives'}"
        )

    # -- stage 8: certify -----------------------------------------------------
    canon_outputs = [oracle.peek(args)["output"] for args in task["tests"]]
    certification = certify(task, impls, canon_outputs)
    if verbose:
        print(
            f"  final: SYN ({synth.spec.label}) | {oracle.queries} queries | "
            f"ensemble agreement {certification['agreement'] * 100:.0f}%"
        )

    return PipelineResult(
        task_id=task["id"],
        strategy=strategy,
        specs_sampled=specs,
        synthesis=synth,
        selected_spec=selected,
        queries=oracle.queries,
        converged=converged,
        init_req_classes=init_req,
        init_ens_classes=init_ens,
        history=history,
        evidence=evidence,
        certification=certification,
    )
