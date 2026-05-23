"""One-edit AST mutators for Python predicates and implementations.

Given a source string, ``mutants(src)`` returns up to ``limit`` mutated sources,
each differing from the original by *exactly one* local edit. The operator set
is modelled on classical mutation-testing tools (PIT, mutmut, Mutpy):

  * comparison operator flip      (``==`` <-> ``!=``,  ``<`` <-> ``>=``, ...)
  * comparison operator swap      (``==`` -> ``is``, ``in`` -> ``==``)
  * boolean-op flip               (``and`` <-> ``or``)
  * binary-arithmetic flip        (``+`` <-> ``-``, ``*`` <-> ``//`` ...)
  * augmented-assignment flip     (``+=`` <-> ``-=``, ``*=`` <-> ``//=`` ...)
  * unary-operator flip           (``-x`` <-> ``+x``, ``~x`` -> ``+x``)
  * boolean-constant flip         (``True`` <-> ``False``)
  * integer constant +/- 1        (one mutant per direction)
  * subscript off-by-one          (``a[i]`` -> ``a[i+1]`` / ``a[i-1]``;
                                   slice bounds shifted by one)
  * identifier / attribute swap   (``min`` <-> ``max``, ``sum`` <-> ``len``,
                                   ``all`` <-> ``any``, ``sorted`` <-> ``reversed``,
                                   ``strip`` <-> ``lstrip`` etc.)

This is the mutation-testing vocabulary applied to *Python predicates*. The
validation criterion in ``validate.py`` decides whether each such mutation
changes spec-vs-implementation agreement -- a tight spec lets few mutations
slip past.
"""
from __future__ import annotations

import ast

_CMP_FLIPS = {
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE, ast.GtE: ast.Lt,
    ast.Gt: ast.LtE, ast.LtE: ast.Gt,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is,
    ast.In: ast.NotIn, ast.NotIn: ast.In,
}

# Secondary comparison swap -- not an inverse, but a distinct operator with
# different semantics (identity vs equality, membership vs equality).
_CMP_SWAPS = {
    ast.Eq: ast.Is,
    ast.NotEq: ast.IsNot,
    ast.In: ast.Eq,
}

_BIN_FLIPS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
    ast.Mod: ast.Mult,
}

# Augmented-assignment flips share the BinOp op-classes.
_AUG_FLIPS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
    ast.Div: ast.Mult,
}

# Secondary augmented-assignment swap (``*=`` -> ``/=``) -- distinct from
# the primary flip which sends ``*=`` -> ``//=``.
_AUG_SWAPS = {
    ast.Mult: ast.Div,
}

# Unary-operator flips: ``-x`` <-> ``+x``, ``~x`` -> ``+x``.
_UNARY_FLIPS = {
    ast.USub: ast.UAdd,
    ast.UAdd: ast.USub,
    ast.Invert: ast.UAdd,
}

# Identifier swaps -- catches mutations where the value comes from a builtin
# call rather than an operator (``s.lower()`` <-> ``s.upper()`` etc.).
_NAME_FLIPS = {
    "lower": "upper", "upper": "lower",
    "casefold": "upper",
    "min": "max", "max": "min",
    "first": "last", "last": "first",
    "sum": "len", "len": "sum",
    "all": "any", "any": "all",
    "sorted": "reversed", "reversed": "sorted",
    "strip": "lstrip", "lstrip": "rstrip", "rstrip": "strip",
}


def _int_const(value: int) -> ast.Constant:
    return ast.Constant(value=value)


def _shift(node: ast.AST, delta: int) -> ast.AST:
    """Wrap ``node`` in a BinOp adding/subtracting one."""
    op = ast.Add() if delta > 0 else ast.Sub()
    return ast.BinOp(left=node, op=op, right=_int_const(abs(delta)))


def _subscript_sites(node: ast.Subscript) -> list[str]:
    """Return the list of subscript mutation kinds available on ``node``.

    The walk-order contract requires this to be deterministic given the node.
    """
    kinds: list[str] = []
    slc = node.slice
    if isinstance(slc, ast.Slice):
        # a[i:j] or a[i:j:k] -- shift lower up by 1 and upper down by 1
        if slc.lower is not None:
            kinds.append("slice_lower_plus")
        if slc.upper is not None:
            kinds.append("slice_upper_minus")
    else:
        # a[i] -- simple index; we can always add or subtract 1
        kinds.append("idx_plus")
        kinds.append("idx_minus")
    return kinds


def _apply_subscript(node: ast.Subscript, kind: str) -> None:
    slc = node.slice
    if kind == "idx_plus":
        node.slice = _shift(slc, +1)
    elif kind == "idx_minus":
        node.slice = _shift(slc, -1)
    elif kind == "slice_lower_plus":
        slc.lower = _shift(slc.lower, +1)
    elif kind == "slice_upper_minus":
        slc.upper = _shift(slc.upper, -1)


def _iter_sites(tree: ast.AST):
    """Yield ``(node, kind, payload)`` tuples for each mutation point.

    Used by both ``_collect_sites`` (to count) and ``_apply_kth`` (to mutate
    the *k*-th site). Walking the AST in the same order on every fresh parse
    keeps mutation indices stable -- the k-th site of one parse names the
    same edit as the k-th site of any other parse of the same source.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                t = type(op)
                if t in _CMP_FLIPS:
                    yield (node, "cmp_flip", i)
                if t in _CMP_SWAPS:
                    yield (node, "cmp_swap", i)
        elif isinstance(node, ast.BoolOp):
            yield (node, "bool", None)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_FLIPS:
            yield (node, "binop", None)
        elif isinstance(node, ast.AugAssign):
            t = type(node.op)
            if t in _AUG_FLIPS:
                yield (node, "aug_flip", None)
            if t in _AUG_SWAPS:
                yield (node, "aug_swap", None)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_FLIPS:
            yield (node, "unary", None)
        elif isinstance(node, ast.Subscript):
            for kind in _subscript_sites(node):
                yield (node, kind, None)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                yield (node, "const_bool", None)
            elif isinstance(node.value, int) and not isinstance(node.value, bool):
                yield (node, "const_int_plus", None)
                yield (node, "const_int_minus", None)
        elif isinstance(node, ast.Attribute) and node.attr in _NAME_FLIPS:
            yield (node, "attr", None)
        elif isinstance(node, ast.Name) and node.id in _NAME_FLIPS:
            yield (node, "name", None)


def _collect_sites(tree: ast.AST) -> list[tuple]:
    return list(_iter_sites(tree))


def _apply_kth(tree: ast.AST, k: int) -> bool:
    """Apply the *k*-th mutation in walk order; return True on success."""
    for idx, (node, kind, payload) in enumerate(_iter_sites(tree)):
        if idx != k:
            continue
        if kind == "cmp_flip":
            op = node.ops[payload]
            node.ops[payload] = _CMP_FLIPS[type(op)]()
        elif kind == "cmp_swap":
            op = node.ops[payload]
            node.ops[payload] = _CMP_SWAPS[type(op)]()
        elif kind == "bool":
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        elif kind == "binop":
            node.op = _BIN_FLIPS[type(node.op)]()
        elif kind == "aug_flip":
            node.op = _AUG_FLIPS[type(node.op)]()
        elif kind == "aug_swap":
            node.op = _AUG_SWAPS[type(node.op)]()
        elif kind == "unary":
            node.op = _UNARY_FLIPS[type(node.op)]()
        elif kind in ("idx_plus", "idx_minus", "slice_lower_plus", "slice_upper_minus"):
            _apply_subscript(node, kind)
        elif kind == "const_bool":
            node.value = not node.value
        elif kind == "const_int_plus":
            node.value += 1
        elif kind == "const_int_minus":
            node.value -= 1
        elif kind == "attr":
            node.attr = _NAME_FLIPS[node.attr]
        elif kind == "name":
            node.id = _NAME_FLIPS[node.id]
        else:
            return False
        return True
    return False


def mutants(source: str, limit: int = 24) -> list[str]:
    """Yield up to ``limit`` one-edit mutants of the source.

    Mutants whose source fails to round-trip through ``ast.unparse`` are
    silently dropped (rare; some constructs lose information). Identity
    mutations -- where the edit produces source identical to the original --
    are also dropped.
    """
    try:
        first = ast.parse(source)
    except SyntaxError:
        return []
    n = len(_collect_sites(first))
    out: list[str] = []
    original_norm = ast.unparse(first)
    for k in range(min(n, limit)):
        tree = ast.parse(source)
        if not _apply_kth(tree, k):
            continue
        try:
            mutated = ast.unparse(tree)
        except Exception:  # noqa: BLE001 - unparse failure is non-fatal
            continue
        if mutated != original_norm and mutated not in out:
            out.append(mutated)
    return out
