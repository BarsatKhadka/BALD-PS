"""The factored hypothesis space -- the heart of the method.

A specification is two predicates, so disagreement between agents lives on two
*independent* axes:

  * the **precondition axis** -- which inputs are legal (``requires``);
  * the **postcondition axis** -- which outputs are correct (``ensures``).

We model the hypothesis space as the product

    H  =  {requires-class}  x  {ensures-class}

where a *class* groups predicate fragments that behave identically on the probe
pool. Crucially, every oracle answer is **dual-purpose**: its validity verdict
shrinks the precondition axis, and -- if the input is valid -- its true output
shrinks the postcondition axis. One question can therefore resolve information
on both axes at once.

Active learning (BALD) picks the probe whose answer most evenly splits the
remaining classes, summed over both axes. The loop stops when each axis is a
singleton; the final spec is *synthesized* by composing the surviving
precondition fragment with the surviving postcondition fragment -- a cell of H
that no single agent need have written.

This is what makes the method converge in a minimal number of tie-breaker
questions and still recover a correct spec the agents only got *partly* right.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .query import entropy
from .sandbox import values_equal
from .specs import Spec, is_consistent
from .synthesize import (
    SynthesisResult,
    ensures_only,
    rank_id,
    recombine,
    requires_only,
    split_spec,
)


@dataclass
class Class:
    """One behavioural class on one axis -- a set of fragments that agree."""

    kind: str            # "requires" or "ensures"
    sig: tuple           # behavioural signature over the probe pool
    members: list[str]   # spec ids whose fragment falls in this class
    rep: str             # representative spec id (smallest)
    parts: dict          # split_spec() output of the representative

    @property
    def weight(self) -> int:
        """Prior mass: uniform over agents, so a class is as heavy as its size."""
        return len(self.members)


@dataclass
class FactoredModel:
    req: list[Class]
    ens: list[Class]
    parts: dict          # spec id -> split_spec() output (None if unparseable)
    unparseable: list[str]

    @property
    def resolved(self) -> bool:
        return len(self.req) <= 1 and len(self.ens) <= 1


# --------------------------------------------------------------------------- #
# building the model
# --------------------------------------------------------------------------- #
def build_model(specs: list[Spec], probe_items: list[tuple[list, list]]) -> FactoredModel:
    """Split every spec and group the fragments into behavioural classes."""
    parts = {s.id: split_spec(s.source) for s in specs}
    unparseable = [sid for sid, p in parts.items() if p is None]

    req_groups: dict[tuple, list[str]] = {}
    ens_groups: dict[tuple, list[str]] = {}
    for s in specs:
        p = parts[s.id]
        if p is None:
            continue
        r_assessed = Spec(s.id, "", requires_only(p)).assess(probe_items)
        e_assessed = Spec(s.id, "", ensures_only(p)).assess(probe_items)
        r_sig = tuple(a.requires for a in r_assessed)
        e_sig = tuple(
            frozenset(i for i, ok in enumerate(a.accepts) if ok) for a in e_assessed
        )
        req_groups.setdefault(r_sig, []).append(s.id)
        ens_groups.setdefault(e_sig, []).append(s.id)

    def _classes(kind: str, groups: dict) -> list[Class]:
        out = []
        for sig, members in groups.items():
            rep = min(members, key=rank_id)
            out.append(Class(kind, sig, sorted(members, key=rank_id), rep, parts[rep]))
        return sorted(out, key=lambda c: rank_id(c.rep))

    return FactoredModel(
        req=_classes("requires", req_groups),
        ens=_classes("ensures", ens_groups),
        parts=parts,
        unparseable=unparseable,
    )


# --------------------------------------------------------------------------- #
# query selection -- BALD over both axes at once
# --------------------------------------------------------------------------- #
def _axis_entropy(classes: list[Class], key) -> float:
    """Member-weighted entropy of the partition a probe induces on one axis."""
    blocks: dict = {}
    for c in classes:
        blocks.setdefault(key(c), 0)
        blocks[key(c)] += c.weight
    return entropy(list(blocks.values()))


def score_probe(model: FactoredModel, pi: int) -> dict:
    """Information (bits) a probe's answer yields, split across the two axes."""
    req_e = _axis_entropy(model.req, lambda c: c.sig[pi]) if len(model.req) > 1 else 0.0
    ens_e = _axis_entropy(model.ens, lambda c: c.sig[pi]) if len(model.ens) > 1 else 0.0
    return {"probe_index": pi, "req_bits": req_e, "ens_bits": ens_e,
            "bits": req_e + ens_e}


def select_query(
    model: FactoredModel,
    remaining: list[int],
    strategy: str = "bald",
    rng: random.Random | None = None,
) -> dict | None:
    """Pick the next probe.

    ``bald``   -- maximise total information across both axes.
    ``random`` -- choose uniformly among probes that carry any information.
    """
    scored = [score_probe(model, pi) for pi in remaining]
    scored = [s for s in scored if s["bits"] > 1e-9]
    if not scored:
        return None
    if strategy == "random":
        return (rng or random).choice(scored)
    if strategy == "bald":
        best = max(s["bits"] for s in scored)
        return min(
            (s for s in scored if abs(s["bits"] - best) < 1e-9),
            key=lambda s: s["probe_index"],
        )
    raise ValueError(f"unknown strategy {strategy!r}")


# --------------------------------------------------------------------------- #
# updating the model with one oracle answer
# --------------------------------------------------------------------------- #
def update(
    model: FactoredModel,
    pi: int,
    args: list,
    answer: dict,
    candidates: list,
) -> FactoredModel:
    """Shrink both axes using one dual-purpose oracle answer."""
    valid = answer["valid"]

    # precondition axis: keep classes whose verdict matches the validity
    req_kept = [c for c in model.req if c.sig[pi] is valid]
    req = req_kept or model.req  # never collapse to empty (faulty-backend guard)

    # postcondition axis: only a *valid* input constrains ``ensures``
    if valid:
        ens_kept = []
        for c in model.ens:
            assessed = Spec(c.rep, "", ensures_only(c.parts)).assess_one(args, candidates)
            if is_consistent(assessed, answer, candidates):
                ens_kept.append(c)
        ens = ens_kept or model.ens
    else:
        ens = model.ens

    # Once the precondition is pinned, postcondition distinctions that only
    # appear on now-illegal inputs are moot -- merge those classes away so the
    # model can actually reach a resolved state.
    if len(req) == 1:
        ens = _project_ensures(ens, req[0].sig)

    return FactoredModel(req=req, ens=ens, parts=model.parts,
                         unparseable=model.unparseable)


def _project_ensures(ens: list[Class], req_sig: tuple) -> list[Class]:
    """Re-group ``ensures`` classes ignoring probes the precondition rejects.

    Probe columns where ``requires`` is not ``True`` are masked to ``None``, so
    two classes that differ only on illegal inputs collapse into one.
    """
    admitted = {i for i, v in enumerate(req_sig) if v is True}
    groups: dict[tuple, list[Class]] = {}
    for c in ens:
        masked = tuple(v if i in admitted else None for i, v in enumerate(c.sig))
        groups.setdefault(masked, []).append(c)
    merged: list[Class] = []
    for masked, members in groups.items():
        rep = min(members, key=lambda c: rank_id(c.rep))
        ids = sorted({m for c in members for m in c.members}, key=rank_id)
        merged.append(Class("ensures", masked, ids, rep.rep, rep.parts))
    return sorted(merged, key=lambda c: rank_id(c.rep))


# --------------------------------------------------------------------------- #
# synthesis -- read the final spec off the resolved cell of H
# --------------------------------------------------------------------------- #
def synthesize(model: FactoredModel, specs: list[Spec]) -> SynthesisResult:
    """Compose the surviving precondition fragment with the surviving postcondition.

    If an axis has not fully resolved, the consensus class (the one the most
    agents share) is taken -- a maximum-a-posteriori read of that axis.
    """
    by_id = {s.id: s for s in specs}

    if not model.req or not model.ens:
        first = specs[0]
        return SynthesisResult(
            spec=first, requires_from=first.id, ensures_from=first.id,
            recombined=False, requires_support=1, ensures_support=1,
            note="factored model empty; fell back to a sampled spec",
        )

    req_pick = max(model.req, key=lambda c: (c.weight, -rank_id(c.rep)))
    ens_pick = max(model.ens, key=lambda c: (c.weight, -rank_id(c.rep)))

    recombined = req_pick.rep != ens_pick.rep
    source = recombine(req_pick.parts, ens_pick.parts)
    if recombined:
        label = (
            f"synthesized: precondition from {req_pick.rep} "
            f"({by_id[req_pick.rep].author}), postcondition from {ens_pick.rep} "
            f"({by_id[ens_pick.rep].author})"
        )
        note = ("recombined two agents' fragments -- this exact reading was "
                "written by no single agent")
    else:
        label = f"synthesized: {by_id[req_pick.rep].author}'s reading, oracle-confirmed"
        note = "the resolved cell coincides with one agent's whole spec"

    spec = Spec(id="SYN", label=label, source=source, author="synthesis")
    return SynthesisResult(
        spec=spec, requires_from=req_pick.rep, ensures_from=ens_pick.rep,
        recombined=recombined, requires_support=req_pick.weight,
        ensures_support=ens_pick.weight, note=note,
    )


def is_evidence_consistent(spec: Spec, evidence: list[dict]) -> bool:
    """Does ``spec`` agree with every oracle answer collected so far?

    Used both to find the elimination baseline and to vet an LLM-regenerated
    spec before adopting it -- a regeneration that contradicts a paid-for
    answer is rejected outright.
    """
    for e in evidence:
        assessed = spec.assess_one(e["args"], e["candidates"])
        if not is_consistent(assessed, e["answer"], e["candidates"]):
            return False
    return True


def surviving_whole_spec(
    specs: list[Spec], evidence: list[dict]
) -> Spec | None:
    """What pure *elimination* would return: a sampled spec consistent with all
    evidence, or ``None`` if no single agent's spec is.

    This is the selection baseline the synthesis ablation is measured against.
    """
    for s in specs:
        if is_evidence_consistent(s, evidence):
            return s
    return None
