"""Hand-authored stand-in for live LLM agents.

Each entry replays what a real ensemble of persona agents *would* return for a
bundled task: several specifications that disagree on edge cases, an
implementation ensemble, and a pool of probe inputs with candidate outputs.
This makes the whole pipeline and the evaluation reproducible and offline.

The disagreements are deliberate and realistic -- they are exactly the silent
edge cases (empty input, ties, sign conventions, case-folding) that an
ambiguous natural-language requirement leaves unresolved.
"""
from __future__ import annotations

# --------------------------------------------------------------------------- #
# find_max_index -- "Return the index of the maximum element."
#   ambiguity: empty list? ties -> first / last / any occurrence?
# --------------------------------------------------------------------------- #
_FMI_SPECS = [
    {
        "id": "S1",
        "author": "Edge-Case Lawyer",
        "label": "empty list returns -1; ties -> first occurrence",
        "source": '''
def requires(lst):
    return True

def ensures(lst, output):
    if len(lst) == 0:
        return output == -1
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if not (0 <= output < len(lst)):
        return False
    mx = max(lst)
    if lst[output] != mx:
        return False
    return all(lst[i] != mx for i in range(output))
''',
    },
    {
        "id": "S2",
        "author": "Literalist",
        "label": "non-empty required; ties -> first occurrence",
        "source": '''
def requires(lst):
    return len(lst) > 0

def ensures(lst, output):
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if not (0 <= output < len(lst)):
        return False
    mx = max(lst)
    if lst[output] != mx:
        return False
    return all(lst[i] != mx for i in range(output))
''',
    },
    {
        "id": "S3",
        "author": "Happy-Path Pragmatist",
        "label": "non-empty required; ties -> last occurrence",
        "source": '''
def requires(lst):
    return len(lst) > 0

def ensures(lst, output):
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if not (0 <= output < len(lst)):
        return False
    mx = max(lst)
    if lst[output] != mx:
        return False
    return all(lst[i] != mx for i in range(output + 1, len(lst)))
''',
    },
    {
        "id": "S4",
        "author": "Generalist",
        "label": "non-empty required; ties -> any occurrence accepted",
        "source": '''
def requires(lst):
    return len(lst) > 0

def ensures(lst, output):
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if not (0 <= output < len(lst)):
        return False
    return lst[output] == max(lst)
''',
    },
]
_FMI_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": "def find_max_index(lst):\n    return lst.index(max(lst))\n",
    },
    {
        "id": "I2",
        "author": "Explicit",
        "source": (
            "def find_max_index(lst):\n"
            "    best = 0\n"
            "    for i in range(len(lst)):\n"
            "        if lst[i] > lst[best]:\n"
            "            best = i\n"
            "    return best\n"
        ),
    },
    {
        "id": "I3",
        "author": "Functional",
        "source": (
            "def find_max_index(lst):\n"
            "    m = max(lst)\n"
            "    return [i for i, x in enumerate(lst) if x == m][0]\n"
        ),
    },
]
_FMI_PROBES = [
    {"args": [[3, 1, 3]], "outputs": [0, 2]},
    {"args": [[]], "outputs": [-1, 0]},
    {"args": [[1, 2, 2]], "outputs": [1, 2]},
    {"args": [[5]], "outputs": [0]},
]

# --------------------------------------------------------------------------- #
# longest -- "Return the longest string from a list of strings."
#   ambiguity: empty list? ties -> first / last?
# --------------------------------------------------------------------------- #
_LONG_SPECS = [
    {
        "id": "S1",
        "author": "Happy-Path Pragmatist",
        "label": "empty -> None; ties -> last longest",
        "source": '''
def requires(strings):
    return True

def ensures(strings, output):
    if len(strings) == 0:
        return output is None
    if output not in strings:
        return False
    m = max(len(s) for s in strings)
    if len(output) != m:
        return False
    for s in reversed(strings):
        if len(s) == m:
            return s == output
    return False
''',
    },
    {
        "id": "S2",
        "author": "Defensive Engineer",
        "label": "non-empty required; ties -> first longest",
        "source": '''
def requires(strings):
    return len(strings) > 0

def ensures(strings, output):
    if output not in strings:
        return False
    m = max(len(s) for s in strings)
    if len(output) != m:
        return False
    for s in strings:
        if len(s) == m:
            return s == output
    return False
''',
    },
    {
        "id": "S3",
        "author": "Literalist",
        "label": "empty -> None; ties -> first longest",
        "source": '''
def requires(strings):
    return True

def ensures(strings, output):
    if len(strings) == 0:
        return output is None
    if output not in strings:
        return False
    m = max(len(s) for s in strings)
    if len(output) != m:
        return False
    for s in strings:
        if len(s) == m:
            return s == output
    return False
''',
    },
]
_LONG_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": (
            "def longest(strings):\n"
            "    if not strings:\n"
            "        return None\n"
            "    return max(strings, key=len)\n"
        ),
    },
    {
        "id": "I2",
        "author": "Explicit",
        "source": (
            "def longest(strings):\n"
            "    best = None\n"
            "    for s in strings:\n"
            "        if best is None or len(s) > len(best):\n"
            "            best = s\n"
            "    return best\n"
        ),
    },
    {
        "id": "I3",
        "author": "Functional",
        "source": (
            "def longest(strings):\n"
            "    if len(strings) == 0:\n"
            "        return None\n"
            "    m = max(len(s) for s in strings)\n"
            "    return next(s for s in strings if len(s) == m)\n"
        ),
    },
]
_LONG_PROBES = [
    {"args": [["a", "bb", "cc"]], "outputs": ["bb", "cc"]},
    {"args": [[]], "outputs": [None, "a"]},
    {"args": [["x", "y"]], "outputs": ["x", "y"]},
]

# --------------------------------------------------------------------------- #
# below_zero -- "Detect if the balance goes below zero."
#   ambiguity: strictly below vs at-or-below zero? ever vs final balance?
# --------------------------------------------------------------------------- #
_BZ_SPECS = [
    {
        "id": "S1",
        "author": "Happy-Path Pragmatist",
        "label": "checks only the final balance",
        "source": '''
def requires(operations):
    return True

def ensures(operations, output):
    if not isinstance(output, bool):
        return False
    return output == (sum(operations) < 0)
''',
    },
    {
        "id": "S2",
        "author": "Literalist",
        "label": "True if balance is ever strictly below zero",
        "source": '''
def requires(operations):
    return True

def ensures(operations, output):
    if not isinstance(output, bool):
        return False
    bal = 0
    ever = False
    for op in operations:
        bal += op
        if bal < 0:
            ever = True
    return output == ever
''',
    },
    {
        "id": "S3",
        "author": "Edge-Case Lawyer",
        "label": "True if balance ever reaches zero or below",
        "source": '''
def requires(operations):
    return True

def ensures(operations, output):
    if not isinstance(output, bool):
        return False
    bal = 0
    ever = False
    for op in operations:
        bal += op
        if bal <= 0:
            ever = True
    return output == ever
''',
    },
]
_BZ_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": (
            "def below_zero(operations):\n"
            "    bal = 0\n"
            "    for op in operations:\n"
            "        bal += op\n"
            "        if bal < 0:\n"
            "            return True\n"
            "    return False\n"
        ),
    },
    {
        "id": "I2",
        "author": "Explicit",
        "source": (
            "def below_zero(operations):\n"
            "    bal = 0\n"
            "    flag = False\n"
            "    for op in operations:\n"
            "        bal += op\n"
            "        if bal < 0:\n"
            "            flag = True\n"
            "    return flag\n"
        ),
    },
    {
        "id": "I3",
        "author": "Functional",
        "source": (
            "import itertools\n"
            "def below_zero(operations):\n"
            "    prefixes = itertools.accumulate(operations)\n"
            "    return any(p < 0 for p in prefixes)\n"
        ),
    },
]
_BZ_PROBES = [
    {"args": [[1, -2, 5]], "outputs": [True, False]},
    {"args": [[1, -1, 2]], "outputs": [True, False]},
    {"args": [[2, 3]], "outputs": [True, False]},
]

# --------------------------------------------------------------------------- #
# sum_to_n -- "Return the sum of all integers from 1 to n."
#   ambiguity: is n = 0 legal? are negative n legal?
# --------------------------------------------------------------------------- #
_SUM_SPECS = [
    {
        "id": "S1",
        "author": "Literalist",
        "label": "n >= 0 legal; standard closed form",
        "source": '''
def requires(n):
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0

def ensures(n, output):
    return output == n * (n + 1) // 2
''',
    },
    {
        "id": "S2",
        "author": "Defensive Engineer",
        "label": "requires n >= 1 (rejects zero)",
        "source": '''
def requires(n):
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1

def ensures(n, output):
    return output == n * (n + 1) // 2
''',
    },
    {
        "id": "S3",
        "author": "Happy-Path Pragmatist",
        "label": "off-by-one: sums 1..n-1",
        "source": '''
def requires(n):
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0

def ensures(n, output):
    return output == (n - 1) * n // 2
''',
    },
]
_SUM_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": "def sum_to_n(n):\n    return n * (n + 1) // 2\n",
    },
    {
        "id": "I2",
        "author": "Functional",
        "source": "def sum_to_n(n):\n    return sum(range(1, n + 1))\n",
    },
    {
        "id": "I3",
        "author": "Explicit",
        "source": (
            "def sum_to_n(n):\n"
            "    total = 0\n"
            "    for i in range(1, n + 1):\n"
            "        total += i\n"
            "    return total\n"
        ),
    },
]
_SUM_PROBES = [
    {"args": [5], "outputs": [15, 10]},
    {"args": [0], "outputs": [0, 1]},
    {"args": [1], "outputs": [1, 0]},
]

# --------------------------------------------------------------------------- #
# truncate_number -- "Return the decimal (fractional) part of a number."
#   ambiguity: for negatives, which fractional-part convention?
# --------------------------------------------------------------------------- #
_TRUNC_SPECS = [
    {
        "id": "S1",
        "author": "Generalist",
        "label": "fractional part via modulo (always in [0,1))",
        "source": '''
def requires(number):
    return True

def ensures(number, output):
    return abs(output - (number % 1.0)) < 1e-6
''',
    },
    {
        "id": "S2",
        "author": "Happy-Path Pragmatist",
        "label": "fractional part via truncation toward zero",
        "source": '''
def requires(number):
    return True

def ensures(number, output):
    return abs(output - (number - int(number))) < 1e-6
''',
    },
    {
        "id": "S3",
        "author": "Edge-Case Lawyer",
        "label": "fractional part of the absolute value",
        "source": '''
def requires(number):
    return True

def ensures(number, output):
    frac = abs(number) - int(abs(number))
    return abs(output - frac) < 1e-6
''',
    },
]
_TRUNC_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": "def truncate_number(number):\n    return number % 1.0\n",
    },
    {
        "id": "I2",
        "author": "Explicit",
        "source": (
            "def truncate_number(number):\n"
            "    whole = number // 1\n"
            "    return number - whole\n"
        ),
    },
    {
        "id": "I3",
        "author": "Functional",
        "source": (
            "import math\n"
            "def truncate_number(number):\n"
            "    return number - math.floor(number)\n"
        ),
    },
]
_TRUNC_PROBES = [
    {"args": [-2.3], "outputs": [0.7, -0.3, 0.3]},
    {"args": [2.7], "outputs": [0.7]},
    {"args": [-0.25], "outputs": [0.75, -0.25, 0.25]},
]

# --------------------------------------------------------------------------- #
# count_distinct -- "Count the number of distinct characters in a string."
#   ambiguity: case-sensitive? do non-letters count?
# --------------------------------------------------------------------------- #
_CD_SPECS = [
    {
        "id": "S1",
        "author": "Literalist",
        "label": "case-sensitive count of distinct characters",
        "source": '''
def requires(s):
    return True

def ensures(s, output):
    return output == len(set(s))
''',
    },
    {
        "id": "S2",
        "author": "Happy-Path Pragmatist",
        "label": "case-insensitive count of distinct characters",
        "source": '''
def requires(s):
    return True

def ensures(s, output):
    return output == len(set(s.lower()))
''',
    },
    {
        "id": "S3",
        "author": "Edge-Case Lawyer",
        "label": "case-insensitive, letters only",
        "source": '''
def requires(s):
    return True

def ensures(s, output):
    return output == len(set(c for c in s.lower() if c.isalpha()))
''',
    },
]
_CD_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": "def count_distinct(s):\n    return len(set(s.lower()))\n",
    },
    {
        "id": "I2",
        "author": "Explicit",
        "source": (
            "def count_distinct(s):\n"
            "    seen = set()\n"
            "    for c in s.lower():\n"
            "        seen.add(c)\n"
            "    return len(seen)\n"
        ),
    },
    {
        "id": "I3",
        "author": "Functional",
        "source": "def count_distinct(s):\n    return len({c for c in s.casefold()})\n",
    },
]
_CD_PROBES = [
    {"args": ["a b"], "outputs": [3, 2]},
    {"args": ["Aa"], "outputs": [1, 2]},
    {"args": ["abc"], "outputs": [3]},
]

# --------------------------------------------------------------------------- #
# second_largest -- "Return the second largest element in a list of integers."
#   ambiguity 1 (precondition):  is a list of length < 2 a legal call?
#   ambiguity 2 (postcondition): do duplicates count?  [3,3,1] -> 3 or 1?
#
# No agent's *whole* spec is correct: S1 has the right precondition but the
# wrong postcondition, S2 the reverse, S3 neither. Pure elimination therefore
# returns no correct spec -- the correct spec is the recombination S1.requires
# + S2.ensures, which only synthesis can produce.
# --------------------------------------------------------------------------- #
_SL_SPECS = [
    {
        "id": "S1",
        "author": "Edge-Case Lawyer",
        "label": "needs >=2 elements; ties count as distinct values",
        "source": '''
def requires(lst):
    return isinstance(lst, list) and len(lst) >= 2

def ensures(lst, output):
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    distinct = sorted(set(lst))
    if len(distinct) < 2:
        return False
    return output == distinct[-2]
''',
    },
    {
        "id": "S2",
        "author": "Generalist",
        "label": "any non-empty list; duplicates kept (positional order)",
        "source": '''
def requires(lst):
    return isinstance(lst, list) and len(lst) >= 1

def ensures(lst, output):
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if len(lst) < 2:
        return False
    return output == sorted(lst)[-2]
''',
    },
    {
        "id": "S3",
        "author": "Happy-Path Pragmatist",
        "label": "any non-empty list; ties count as distinct values",
        "source": '''
def requires(lst):
    return isinstance(lst, list) and len(lst) >= 1

def ensures(lst, output):
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    distinct = sorted(set(lst))
    if len(distinct) < 2:
        return False
    return output == distinct[-2]
''',
    },
]
_SL_IMPLS = [
    {
        "id": "I1",
        "author": "Idiomatic",
        "source": "def second_largest(lst):\n    return sorted(lst)[-2]\n",
    },
    {
        "id": "I2",
        "author": "Explicit",
        "source": (
            "def second_largest(lst):\n"
            "    ordered = sorted(lst)\n"
            "    return ordered[len(ordered) - 2]\n"
        ),
    },
    {
        "id": "I3",
        "author": "Functional",
        "source": "def second_largest(lst):\n    return sorted(lst, reverse=True)[1]\n",
    },
]
_SL_PROBES = [
    {"args": [[3, 3, 1]], "outputs": [3, 1]},   # postcondition: duplicates?
    {"args": [[5]], "outputs": [5]},            # precondition: singleton legal?
    {"args": [[2, 2]], "outputs": [2]},         # postcondition: all-equal list
    {"args": [[5, 3]], "outputs": [3]},         # agreement probe
]


REGISTRY: dict[str, dict] = {
    "find_max_index": {"specs": _FMI_SPECS, "impls": _FMI_IMPLS, "probes": _FMI_PROBES},
    "longest": {"specs": _LONG_SPECS, "impls": _LONG_IMPLS, "probes": _LONG_PROBES},
    "below_zero": {"specs": _BZ_SPECS, "impls": _BZ_IMPLS, "probes": _BZ_PROBES},
    "sum_to_n": {"specs": _SUM_SPECS, "impls": _SUM_IMPLS, "probes": _SUM_PROBES},
    "truncate_number": {
        "specs": _TRUNC_SPECS,
        "impls": _TRUNC_IMPLS,
        "probes": _TRUNC_PROBES,
    },
    "count_distinct": {"specs": _CD_SPECS, "impls": _CD_IMPLS, "probes": _CD_PROBES},
    "second_largest": {"specs": _SL_SPECS, "impls": _SL_IMPLS, "probes": _SL_PROBES},
}
