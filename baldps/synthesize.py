"""Fragment surgery: split a spec into predicates and recombine them.

A spec is two predicates -- ``requires`` (precondition) and ``ensures``
(postcondition). The correct specification need not be any single agent's: one
agent may pin the precondition while another pins the postcondition. To exploit
that we must be able to lift each predicate out of its spec and recombine it
with a foreign one.

The factored active-learning model that drives this lives in ``factored.py``;
this module is just the AST-level surgery it relies on.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

from .specs import Spec

_TRIVIAL_REQUIRES = "def requires(*_a):\n    return True\n"
_TRIVIAL_ENSURES = "def ensures(*_a):\n    return True\n"


@dataclass
class SynthesisResult:
    """The synthesized spec plus the provenance that justifies it."""

    spec: Spec
    requires_from: str        # spec id contributing the precondition
    ensures_from: str         # spec id contributing the postcondition
    recombined: bool          # requires and ensures came from *different* specs
    requires_support: int     # how many agents share the chosen precondition reading
    ensures_support: int      # how many agents share the chosen postcondition reading
    note: str = ""


def split_spec(source: str) -> dict | None:
    """Lift ``requires`` / ``ensures`` (and any helpers) out of a spec's source.

    Returns ``{"requires", "ensures", "helpers"}`` or ``None`` if the source
    does not parse or is missing a predicate.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    requires = ensures = None
    helpers: list[str] = []
    for node in tree.body:
        seg = ast.get_source_segment(source, node)
        if seg is None:
            continue
        if isinstance(node, ast.FunctionDef) and node.name == "requires":
            requires = seg
        elif isinstance(node, ast.FunctionDef) and node.name == "ensures":
            ensures = seg
        else:
            helpers.append(seg)  # imports, helper defs, module constants
    if requires is None or ensures is None:
        return None
    return {"requires": requires, "ensures": ensures, "helpers": helpers}


def _join(*blocks: str) -> str:
    return "\n\n".join(b.strip() for b in blocks if b and b.strip()) + "\n"


def requires_only(parts: dict) -> str:
    """Source exercising one ``requires`` fragment in isolation."""
    return _join("\n".join(parts["helpers"]), parts["requires"], _TRIVIAL_ENSURES)


def ensures_only(parts: dict) -> str:
    """Source exercising one ``ensures`` fragment in isolation."""
    return _join("\n".join(parts["helpers"]), _TRIVIAL_REQUIRES, parts["ensures"])


def recombine(req_parts: dict, ens_parts: dict) -> str:
    """Compose a precondition fragment with a (possibly foreign) postcondition."""
    helpers = list(dict.fromkeys(req_parts["helpers"] + ens_parts["helpers"]))
    return _join("\n".join(helpers), req_parts["requires"], ens_parts["ensures"])


def rank_id(spec_id: str) -> int:
    """Order ids S1, S2, ... deterministically (non-numeric ids sort last)."""
    digits = "".join(c for c in spec_id if c.isdigit())
    return int(digits) if digits else 10_000
