"""Specification validation by *symmetric mutation equivalence*.

The certification step (``certify.py``) checks the **agreement** of the
implementation ensemble on the hidden tests; this module checks the much
stronger property that **spec and code mutually pin each other down**:

  * **spec-mutation kill rate** -- the fraction of *non-equivalent* one-edit
    perturbations of the spec that the implementation ensemble refutes (some
    impl produces a value the original spec accepted but the mutant rejects,
    or the mutant disagrees on whether some impl-runnable input is legal).
    A tight spec lets few of its own perturbations slip past the impls.

  * **impl-mutation catch rate** -- the fraction of *non-equivalent* one-edit
    perturbations of each implementation that the (unmutated) spec rejects.
    A spec that catches most impl mutants is a tight characterisation of the
    intended behaviour.

  * **symmetric tightness** -- the harmonic mean of the two rates. A single
    number on [0, 1]: 1.0 means the spec exactly characterises the impl
    ensemble's behaviour on the probe pool, modulo equivalent perturbations.

Equivalent mutants (those whose behaviour is indistinguishable from the
original on the probe pool) are excluded from both denominators -- the
standard mutation-testing convention.
"""
from __future__ import annotations

from math import nan, isnan

from .mutate import mutants
from .sandbox import values_equal
from .specs import Implementation, Spec


def _impl_consensus(impls: list[Implementation], args: list):
    """Return the output every impl produces on ``args``, or ``None`` if they
    disagree or any crashes."""
    values = []
    for impl in impls:
        r = impl.run([args])[0]
        if not r.get("ok"):
            return None
        values.append(r["value"])
    first = values[0]
    return first if all(values_equal(v, first) for v in values) else None


# --------------------------------------------------------------------------- #
# spec mutations: does the impl ensemble witness any disagreement?
# --------------------------------------------------------------------------- #
def spec_mutation_kill_rate(
    spec: Spec, impls: list[Implementation], probes: list[dict]
) -> float:
    candidate_muts = mutants(spec.source)
    if not candidate_muts:
        return nan
    items = [(p["args"], list(p["outputs"])) for p in probes]
    original_assess = spec.assess(items)
    # impl consensus per probe (and its index in the candidate output list)
    consensus: list = []
    for probe in probes:
        c = _impl_consensus(impls, probe["args"])
        if c is None:
            consensus.append(None)
            continue
        ci = next(
            (i for i, cand in enumerate(probe["outputs"]) if values_equal(cand, c)),
            None,
        )
        consensus.append((c, ci))

    actionable = 0
    killed = 0
    for m_src in candidate_muts:
        try:
            mutant_assess = Spec("M", "", m_src).assess(items)
        except Exception:  # noqa: BLE001 - broken mutant: trivially distinct
            actionable += 1
            killed += 1
            continue
        verdict = _spec_mutant_verdict(original_assess, mutant_assess, consensus)
        if verdict is None:
            continue  # behaviourally equivalent -- exclude from denominator
        actionable += 1
        if verdict:
            killed += 1
    return killed / actionable if actionable else nan


def _spec_mutant_verdict(orig, mut, consensus):
    """``None`` if mutant ≡ original on every probe, else whether the impls
    witness the disagreement."""
    differs = False
    witnessed = False
    for idx, (o, m) in enumerate(zip(orig, mut)):
        if o.requires == m.requires and o.accepts == m.accepts:
            continue
        differs = True
        # Witness: precondition disagreement on a probe the impls actually run.
        if (o.requires is True) != (m.requires is True) and consensus[idx] is not None:
            witnessed = True
            break
        if consensus[idx] is None or o.requires is not True:
            continue
        _, ci = consensus[idx]
        if ci is None:
            continue
        if o.accepts[ci] != m.accepts[ci]:
            witnessed = True
            break
    return None if not differs else witnessed


# --------------------------------------------------------------------------- #
# implementation mutations: does the spec catch any divergent behaviour?
# --------------------------------------------------------------------------- #
def impl_mutation_catch_rate(
    spec: Spec, impls: list[Implementation], probes: list[dict]
) -> float:
    actionable = 0
    caught = 0
    for impl in impls:
        for m_src in mutants(impl.source):
            verdict = _impl_mutant_verdict(
                spec, impl, Implementation("M", m_src, impl.entry_point), probes
            )
            if verdict is None:
                continue  # equivalent
            actionable += 1
            if verdict:
                caught += 1
    return caught / actionable if actionable else nan


def _impl_mutant_verdict(
    spec: Spec,
    original: Implementation,
    mutant: Implementation,
    probes: list[dict],
):
    """``None`` if mutant ≡ original on every admitted probe, else whether the
    spec catches the divergence."""
    inputs = [p["args"] for p in probes]
    if not inputs:
        return None
    orig_results = original.run(inputs)
    mut_results = mutant.run(inputs)
    differs = False
    caught = False
    for i, args in enumerate(inputs):
        a_in = spec.assess_one(args, [])
        if a_in.requires is not True:
            continue  # spec doesn't admit this input
        o, m = orig_results[i], mut_results[i]
        same = (
            (o.get("ok") and m.get("ok") and values_equal(o["value"], m["value"]))
            or (not o.get("ok") and not m.get("ok"))
        )
        if same:
            continue
        differs = True
        if not m.get("ok"):  # mutant crashed on a legal input -- caught
            caught = True
            break
        # mutant produced a value -- is the spec OK with it?
        a = spec.assess_one(args, [m["value"]])
        if not (a.accepts and a.accepts[0]):
            caught = True
            break
    return None if not differs else caught


# --------------------------------------------------------------------------- #
# the symmetric summary
# --------------------------------------------------------------------------- #
def symmetric_tightness(
    spec: Spec, impls: list[Implementation], probes: list[dict]
) -> dict:
    """Symmetric mutation-equivalence summary.

    Returns ``{"spec_kill", "impl_catch", "tightness"}``. Any rate may be
    ``nan`` if no actionable mutations exist on that side; the harmonic mean
    falls back to the other rate in that case.
    """
    s_kill = spec_mutation_kill_rate(spec, impls, probes)
    i_catch = impl_mutation_catch_rate(spec, impls, probes)
    if isnan(s_kill) and isnan(i_catch):
        f = nan
    elif isnan(s_kill):
        f = i_catch
    elif isnan(i_catch):
        f = s_kill
    elif s_kill + i_catch < 1e-12:
        f = 0.0
    else:
        f = 2 * s_kill * i_catch / (s_kill + i_catch)
    return {"spec_kill": s_kill, "impl_catch": i_catch, "tightness": f}
