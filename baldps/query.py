"""Stage 4: pick the most informative query (BALD).

Each candidate probe partitions the surviving specs into behavioural classes.
The probe whose partition has the highest entropy splits the hypotheses most
evenly, so the oracle's answer eliminates the most specs in expectation -- one
full bit per query at best. This is Bayesian Active Learning by Disagreement
applied to a uniform prior over specs.
"""
from __future__ import annotations

import math
import random

from .specs import Assessment, Spec


def entropy(group_sizes: list[int]) -> float:
    """Shannon entropy (bits) of a partition given its class sizes."""
    total = sum(group_sizes)
    if total == 0:
        return 0.0
    h = 0.0
    for size in group_sizes:
        if size:
            p = size / total
            h -= p * math.log2(p)
    return h


def partition(specs: list[Spec], assessments: dict[str, Assessment]) -> dict[tuple, list[str]]:
    """Group specs by their behavioural signature on one probe."""
    groups: dict[tuple, list[str]] = {}
    for spec in specs:
        sig = assessments[spec.id].signature()
        groups.setdefault(sig, []).append(spec.id)
    return groups


def score_probes(
    specs: list[Spec],
    probe_indices: list[int],
    assessments: dict[str, list[Assessment]],
) -> list[dict]:
    """For every probe still in play, return its discriminating power."""
    scored = []
    for pi in probe_indices:
        groups = partition(specs, {s.id: assessments[s.id][pi] for s in specs})
        if len(groups) < 2:
            continue  # everyone agrees -- this probe teaches nothing
        scored.append(
            {
                "probe_index": pi,
                "entropy": entropy([len(v) for v in groups.values()]),
                "groups": groups,
            }
        )
    return scored


def select_query(
    specs: list[Spec],
    probe_indices: list[int],
    assessments: dict[str, list[Assessment]],
    strategy: str = "bald",
    rng: random.Random | None = None,
) -> dict | None:
    """Choose the next probe to query.

    ``bald``   -- maximise entropy of the induced partition (active learning).
    ``random`` -- pick uniformly among discriminating probes (baseline).
    Returns the chosen score dict, or None if no probe discriminates.
    """
    scored = score_probes(specs, probe_indices, assessments)
    if not scored:
        return None
    if strategy == "random":
        return (rng or random).choice(scored)
    if strategy == "bald":
        best = max(s["entropy"] for s in scored)
        # tie-break deterministically on probe order for reproducibility
        return min((s for s in scored if s["entropy"] == best), key=lambda s: s["probe_index"])
    raise ValueError(f"unknown strategy {strategy!r}")
