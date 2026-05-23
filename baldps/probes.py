"""Structural probe generation.

Stage 3 needs *discriminating inputs* -- inputs on which the candidate specs
disagree. An LLM "adversary" can propose them, but a single stochastic call is
unreliable: it routinely misses the empty list, the singleton, the tie, the
negative number -- exactly the silent edge cases the whole method targets.

This module derives those edge cases *deterministically* from the shape of the
inputs the task already mentions (its example arguments). It is the safety net
that makes probe coverage independent of one lucky LLM sample; both backends
merge its output with whatever probes they propose themselves.
"""
from __future__ import annotations

from .sandbox import values_equal
from .specs import Implementation


def _variants(x: object) -> list:
    """Edge-case mutations of one argument value, type-directed."""
    vs: list = []
    if isinstance(x, bool):  # bool before int -- bool *is* an int in Python
        vs += [True, False]
    elif isinstance(x, list):
        nums = x and all(
            isinstance(e, (int, float)) and not isinstance(e, bool) for e in x
        )
        vs += [[], x[:1]]
        if x:
            vs += [[x[0], x[0]], list(reversed(x))]   # ties, reordering
        if nums:
            vs += [[-abs(e) for e in x], [0], [0, 0]]  # signs, zeros
    elif isinstance(x, int):
        vs += [0, 1, -1, -abs(x) if x else -3, x]
    elif isinstance(x, float):
        vs += [0.0, 1.0, -abs(x), x, round(x) + 0.5]
    elif isinstance(x, str):
        vs += ["", x[:1], x.swapcase(), x + " ", x + x]
    return vs


def structural_inputs(seed_args: list[list]) -> list[list]:
    """Edge-case argument lists derived from the task's example inputs.

    Single-argument functions only (every bundled task is one-argument); a
    multi-argument signature simply yields no structural probes.
    """
    out: list[list] = []
    seen: set[str] = set()
    for args in seed_args:
        if len(args) != 1:
            continue
        for value in _variants(args[0]):
            candidate = [value]
            key = repr(candidate)
            if key not in seen:
                seen.add(key)
                out.append(candidate)
    return out


def normalize_inputs(raw_inputs: list, n_params: int) -> list[list]:
    """Coerce LLM-proposed inputs into well-formed argument lists.

    The probe prompt asks for "the argument list for one call", but models are
    inconsistent: for a one-argument function some return ``[[5, 5]]`` (correct)
    and some return ``[5, 5]`` (the bare value). Since every call must supply
    exactly ``n_params`` arguments, any item of the wrong length is the bare
    value and is wrapped once.
    """
    out: list[list] = []
    for item in raw_inputs:
        if isinstance(item, list) and len(item) == n_params:
            out.append(item)
        else:
            out.append([item])
    return out


def probes_from_inputs(
    inputs: list[list], impls: list[Implementation]
) -> list[dict]:
    """Pair each input with the candidate outputs the implementation ensemble
    produces on it.

    A probe is kept even when every implementation errors on the input (the
    empty list is the canonical case): zero candidate outputs still leaves the
    precondition disagreement, which is exactly what the loop should resolve.
    """
    probes: list[dict] = []
    for args in inputs:
        outputs: list = []
        for impl in impls:
            result = impl.run([args])[0]
            if result.get("ok"):
                value = result["value"]
                if not any(values_equal(value, o) for o in outputs):
                    outputs.append(value)
        probes.append({"args": args, "outputs": outputs})
    return probes


def merge_probes(*pools: list[dict]) -> list[dict]:
    """Concatenate probe pools, dropping duplicate input argument lists."""
    merged: list[dict] = []
    seen: set[str] = set()
    for pool in pools:
        for probe in pool:
            key = repr(probe["args"])
            if key not in seen:
                seen.add(key)
                merged.append(probe)
    return merged
