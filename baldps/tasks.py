"""The benchmark dataset.

Each task is an *ambiguous* natural-language requirement (the ``prompt``) plus a
hidden ground truth: a ``canonical`` reference solution and a ``tests`` suite.
The pipeline only ever sees ``prompt`` and ``signature``; the canonical solution
and tests stand in for a perfect developer oracle, exactly as a HumanEval hidden
test suite encodes the author's true intent.
"""
from __future__ import annotations

TASKS: list[dict] = [
    {
        "id": "find_max_index",
        "signature": "find_max_index(lst)",
        "entry_point": "find_max_index",
        "prompt": "Return the index of the maximum element in a list of integers.",
        "canonical": "def find_max_index(lst):\n    return lst.index(max(lst))\n",
        "tests": [
            [[3, 1, 3]],
            [[5]],
            [[1, 2, 3]],
            [[-1, -2, -3]],
            [[2, 2, 1]],
            [[4, 1, 4, 4]],
        ],
    },
    {
        "id": "longest",
        "signature": "longest(strings)",
        "entry_point": "longest",
        "prompt": "Return the longest string from a list of strings.",
        "canonical": (
            "def longest(strings):\n"
            "    if not strings:\n"
            "        return None\n"
            "    m = max(len(s) for s in strings)\n"
            "    for s in strings:\n"
            "        if len(s) == m:\n"
            "            return s\n"
        ),
        "tests": [
            [["a"]],
            [["a", "bb", "cc"]],
            [[]],
            [["xx", "y", "zz"]],
            [["abc"]],
        ],
    },
    {
        "id": "below_zero",
        "signature": "below_zero(operations)",
        "entry_point": "below_zero",
        "prompt": (
            "You're given a list of deposit and withdrawal operations on a bank "
            "account that starts with zero balance. Detect if the balance goes "
            "below zero."
        ),
        "canonical": (
            "def below_zero(operations):\n"
            "    bal = 0\n"
            "    for op in operations:\n"
            "        bal += op\n"
            "        if bal < 0:\n"
            "            return True\n"
            "    return False\n"
        ),
        "tests": [
            [[1, -2, 5]],
            [[1, -1, 2]],
            [[]],
            [[-1]],
            [[5, -3, -3]],
            [[1, 2, 3]],
        ],
    },
    {
        "id": "sum_to_n",
        "signature": "sum_to_n(n)",
        "entry_point": "sum_to_n",
        "prompt": "Return the sum of all integers from 1 to n.",
        "canonical": (
            "def sum_to_n(n):\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be non-negative')\n"
            "    return n * (n + 1) // 2\n"
        ),
        "tests": [[0], [1], [5], [10], [3]],
    },
    {
        "id": "truncate_number",
        "signature": "truncate_number(number)",
        "entry_point": "truncate_number",
        "prompt": "Given a floating point number, return its decimal (fractional) part.",
        "canonical": "def truncate_number(number):\n    return number % 1.0\n",
        "tests": [[2.7], [-2.3], [4.0], [0.5], [-0.25]],
    },
    {
        "id": "count_distinct",
        "signature": "count_distinct(s)",
        "entry_point": "count_distinct",
        "prompt": "Count the number of distinct characters in a string.",
        "canonical": "def count_distinct(s):\n    return len(set(s.lower()))\n",
        "tests": [["Aa"], ["a b"], ["abc"], [""], ["Hello"]],
    },
    {
        # The decisive task for *synthesis vs selection*. Two ambiguities pull
        # on different predicates: whether a <2-element list is legal (the
        # precondition) and whether duplicates count toward "second largest"
        # (the postcondition). No single agent gets both right, so elimination
        # returns no correct spec -- only a recombination is correct.
        "id": "second_largest",
        "signature": "second_largest(lst)",
        "entry_point": "second_largest",
        "prompt": "Return the second largest element in a list of integers.",
        "canonical": "def second_largest(lst):\n    return sorted(lst)[-2]\n",
        "tests": [
            [[5, 3]],
            [[3, 3, 1]],
            [[1, 2, 3, 4]],
            [[-1, -2]],
            [[2, 2]],
            [[7, 1, 7]],
        ],
    },
    # --- HumanEval-style live-eligible tasks --------------------------------
    # Single-argument signatures with canonicals encoding the most natural
    # reading; each prompt deliberately leaves the contested edge cases unsaid.
    # These tasks have no mock_registry entries -- they exercise the live
    # backend only.
    {
        "id": "factorial",
        "signature": "factorial(n)",
        "entry_point": "factorial",
        "prompt": "Return the factorial of n.",
        "canonical": (
            "def factorial(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool) or n < 0:\n"
            "        raise ValueError('n must be a non-negative integer')\n"
            "    r = 1\n"
            "    for i in range(2, n + 1):\n"
            "        r *= i\n"
            "    return r\n"
        ),
        "tests": [[0], [1], [5], [10], [3]],
    },
    {
        "id": "is_prime",
        "signature": "is_prime(n)",
        "entry_point": "is_prime",
        "prompt": "Return True if n is a prime number, False otherwise.",
        "canonical": (
            "def is_prime(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool) or n < 2:\n"
            "        return False\n"
            "    for i in range(2, int(n ** 0.5) + 1):\n"
            "        if n % i == 0:\n"
            "            return False\n"
            "    return True\n"
        ),
        "tests": [[2], [3], [4], [17], [1], [0], [-3], [25]],
    },
    {
        "id": "reverse_words",
        "signature": "reverse_words(s)",
        "entry_point": "reverse_words",
        "prompt": "Return the input string with the order of its space-separated words reversed.",
        "canonical": "def reverse_words(s):\n    return ' '.join(reversed(s.split()))\n",
        "tests": [["hello world"], [""], ["one"], ["a b c"], ["  a  b  "]],
    },
    {
        "id": "digit_sum",
        "signature": "digit_sum(n)",
        "entry_point": "digit_sum",
        "prompt": "Return the sum of the decimal digits of n.",
        "canonical": (
            "def digit_sum(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool):\n"
            "        raise TypeError('n must be an integer')\n"
            "    return sum(int(c) for c in str(abs(n)))\n"
        ),
        "tests": [[0], [123], [-456], [9], [10000]],
    },
    {
        "id": "sum_squares",
        "signature": "sum_squares(numbers)",
        "entry_point": "sum_squares",
        "prompt": "Return the sum of the squares of all numbers in the input list.",
        "canonical": "def sum_squares(numbers):\n    return sum(x * x for x in numbers)\n",
        "tests": [[[]], [[1, 2, 3]], [[-1, -2]], [[0]], [[5]]],
    },
    {
        "id": "decimal_to_binary",
        "signature": "decimal_to_binary(n)",
        "entry_point": "decimal_to_binary",
        "prompt": "Convert n to its binary representation as a string.",
        "canonical": (
            "def decimal_to_binary(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool) or n < 0:\n"
            "        raise ValueError('n must be a non-negative integer')\n"
            "    return bin(n)[2:]\n"
        ),
        "tests": [[0], [1], [2], [10], [255]],
    },
    {
        "id": "vowel_count",
        "signature": "vowel_count(s)",
        "entry_point": "vowel_count",
        "prompt": "Count the number of vowels in the string.",
        "canonical": (
            "def vowel_count(s):\n"
            "    return sum(1 for c in s.lower() if c in 'aeiou')\n"
        ),
        "tests": [["hello"], ["AEIOU"], [""], ["xyz"], ["bcdfg"]],
    },
    {
        "id": "flip_case",
        "signature": "flip_case(s)",
        "entry_point": "flip_case",
        "prompt": "Return the input string with the case of every letter flipped.",
        "canonical": "def flip_case(s):\n    return s.swapcase()\n",
        "tests": [["Hello"], [""], ["abc"], ["ABC123"], ["MixedCase"]],
    },
    {
        "id": "unique_sorted",
        "signature": "unique_sorted(lst)",
        "entry_point": "unique_sorted",
        "prompt": "Return the unique elements of the input list, sorted in ascending order.",
        "canonical": "def unique_sorted(lst):\n    return sorted(set(lst))\n",
        "tests": [[[]], [[1, 2, 1, 3]], [[3, 3, 3]], [[-1, -2, -1]], [[5]]],
    },
    {
        "id": "last_word",
        "signature": "last_word(s)",
        "entry_point": "last_word",
        "prompt": "Return the last whitespace-separated word in the string.",
        "canonical": (
            "def last_word(s):\n"
            "    parts = s.split()\n"
            "    if not parts:\n"
            "        raise ValueError('input contains no words')\n"
            "    return parts[-1]\n"
        ),
        "tests": [["hello world"], ["one"], ["  hello  world  "], ["a b c d"], ["test"]],
    },
    {
        "id": "count_negative",
        "signature": "count_negative(numbers)",
        "entry_point": "count_negative",
        "prompt": "Return the count of negative numbers in the list.",
        "canonical": (
            "def count_negative(numbers):\n"
            "    return sum(1 for x in numbers if x < 0)\n"
        ),
        "tests": [[[]], [[1, 2, 3]], [[-1, -2, -3]], [[0, 0, 0]], [[-1, 0, 1]], [[-5]]],
    },
    {
        "id": "mean",
        "signature": "mean(numbers)",
        "entry_point": "mean",
        "prompt": "Return the arithmetic mean of the list of numbers.",
        "canonical": (
            "def mean(numbers):\n"
            "    if not numbers:\n"
            "        raise ValueError('cannot take mean of empty list')\n"
            "    return sum(numbers) / len(numbers)\n"
        ),
        "tests": [[[1, 2, 3]], [[4]], [[-1, 1]], [[0, 0, 0]], [[1, 2, 3, 4, 5]]],
    },
    {
        "id": "factor_count",
        "signature": "factor_count(n)",
        "entry_point": "factor_count",
        "prompt": "Return the number of positive divisors of n.",
        "canonical": (
            "def factor_count(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool) or n < 1:\n"
            "        raise ValueError('n must be a positive integer')\n"
            "    return sum(1 for i in range(1, n + 1) if n % i == 0)\n"
        ),
        "tests": [[1], [2], [6], [12], [13], [36]],
    },
    {
        "id": "compress",
        "signature": "compress(s)",
        "entry_point": "compress",
        "prompt": "Run-length encode the string: each run of identical characters becomes the character followed by the run length.",
        "canonical": (
            "def compress(s):\n"
            "    if not s:\n"
            "        return ''\n"
            "    out = []\n"
            "    prev = s[0]\n"
            "    count = 1\n"
            "    for c in s[1:]:\n"
            "        if c == prev:\n"
            "            count += 1\n"
            "        else:\n"
            "            out.append(prev + str(count))\n"
            "            prev = c\n"
            "            count = 1\n"
            "    out.append(prev + str(count))\n"
            "    return ''.join(out)\n"
        ),
        "tests": [["aaabb"], [""], ["a"], ["abc"], ["aabbcc"], ["aaaa"]],
    },
    {
        "id": "binary_to_decimal",
        "signature": "binary_to_decimal(s)",
        "entry_point": "binary_to_decimal",
        "prompt": "Convert a binary string to its decimal integer value.",
        "canonical": (
            "def binary_to_decimal(s):\n"
            "    if not s or any(c not in '01' for c in s):\n"
            "        raise ValueError('input must be a non-empty binary string')\n"
            "    return int(s, 2)\n"
        ),
        "tests": [["0"], ["1"], ["101"], ["1111"], ["10000000"], ["1010101"]],
    },
    {
        "id": "nth_fibonacci",
        "signature": "nth_fibonacci(n)",
        "entry_point": "nth_fibonacci",
        "prompt": "Return the n-th Fibonacci number.",
        "canonical": (
            "def nth_fibonacci(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool) or n < 0:\n"
            "        raise ValueError('n must be a non-negative integer')\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
        ),
        "tests": [[0], [1], [2], [5], [10], [15]],
    },
    {
        "id": "is_balanced",
        "signature": "is_balanced(s)",
        "entry_point": "is_balanced",
        "prompt": "Return True if every opening parenthesis '(' in the string has a matching closing parenthesis ')'.",
        "canonical": (
            "def is_balanced(s):\n"
            "    depth = 0\n"
            "    for c in s:\n"
            "        if c == '(':\n"
            "            depth += 1\n"
            "        elif c == ')':\n"
            "            depth -= 1\n"
            "            if depth < 0:\n"
            "                return False\n"
            "    return depth == 0\n"
        ),
        "tests": [[""], ["()"], ["(())"], ["(()"], [")("], ["((()))"], ["abc"]],
    },
    {
        "id": "mode",
        "signature": "mode(lst)",
        "entry_point": "mode",
        "prompt": "Return the most frequently occurring element in the list.",
        "canonical": (
            "def mode(lst):\n"
            "    if not lst:\n"
            "        raise ValueError('cannot take mode of empty list')\n"
            "    counts = {}\n"
            "    for x in lst:\n"
            "        counts[x] = counts.get(x, 0) + 1\n"
            "    best = max(counts.values())\n"
            "    for x in lst:\n"
            "        if counts[x] == best:\n"
            "            return x\n"
        ),
        "tests": [[[1]], [[1, 2, 2, 3]], [[1, 1, 2, 2]], [[5, 5, 5]], [[-1, -1, 2]], [[3, 1, 2, 1, 3, 1]]],
    },
    {
        "id": "first_unique_char",
        "signature": "first_unique_char(s)",
        "entry_point": "first_unique_char",
        "prompt": "Return the first character in the string that appears exactly once.",
        "canonical": (
            "def first_unique_char(s):\n"
            "    counts = {}\n"
            "    for c in s:\n"
            "        counts[c] = counts.get(c, 0) + 1\n"
            "    for c in s:\n"
            "        if counts[c] == 1:\n"
            "            return c\n"
            "    raise ValueError('no unique character')\n"
        ),
        "tests": [["a"], ["aabb"], ["abca"], ["leetcode"], ["loveleetcode"], ["aabbccd"]],
    },
    {
        "id": "is_perfect_square",
        "signature": "is_perfect_square(n)",
        "entry_point": "is_perfect_square",
        "prompt": "Return True if n is a perfect square.",
        "canonical": (
            "def is_perfect_square(n):\n"
            "    if not isinstance(n, int) or isinstance(n, bool) or n < 0:\n"
            "        return False\n"
            "    r = int(n ** 0.5)\n"
            "    return any((r + d) * (r + d) == n for d in (-1, 0, 1))\n"
        ),
        "tests": [[0], [1], [4], [9], [10], [16], [-4], [25]],
    },
    {
        "id": "remove_duplicates",
        "signature": "remove_duplicates(lst)",
        "entry_point": "remove_duplicates",
        "prompt": "Return the list with duplicate elements removed, keeping the first occurrence of each.",
        "canonical": (
            "def remove_duplicates(lst):\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for x in lst:\n"
            "        if x not in seen:\n"
            "            seen.add(x)\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
        "tests": [[[]], [[1, 2, 3]], [[1, 1, 1]], [[3, 1, 2, 1, 3]], [[-1, -1, 0, 1]], [[5]]],
    },
    {
        "id": "sum_evens",
        "signature": "sum_evens(lst)",
        "entry_point": "sum_evens",
        "prompt": "Return the sum of the even integers in the list.",
        "canonical": (
            "def sum_evens(lst):\n"
            "    return sum(x for x in lst if x % 2 == 0)\n"
        ),
        "tests": [[[]], [[1, 2, 3, 4]], [[1, 3, 5]], [[2, 4, 6]], [[-2, -1, 0, 1]], [[0]]],
    },
]

# The hand-authored mock registry covers only the seven original tasks; the
# rest are live-only and require the OpenAI backend.
MOCK_TASKS: list[str] = [
    "find_max_index", "longest", "below_zero", "sum_to_n",
    "truncate_number", "count_distinct", "second_largest",
]
LIVE_ONLY_TASKS: list[str] = [t["id"] for t in TASKS if t["id"] not in MOCK_TASKS]

TASKS_BY_ID: dict[str, dict] = {t["id"]: t for t in TASKS}


def get_task(task_id: str) -> dict:
    return TASKS_BY_ID[task_id]
