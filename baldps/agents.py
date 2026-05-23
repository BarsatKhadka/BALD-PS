"""Agent personalities.

Stage 2 of the pipeline samples a *distribution* of specifications. Rather than
only varying temperature, we vary the *persona*: each agent reads the same
ambiguous requirement through a different interpretive lens, so the
disagreements they produce are meaningful (empty input? ties? boundaries?)
instead of random noise.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Personality:
    name: str
    blurb: str          # one-line description, shown in traces
    system_prompt: str
    temperature: float


# --- Spec-writing personalities -------------------------------------------------
# Each turns the requirement into requires()/ensures() predicates, but they
# disagree on exactly the silent edge cases that hide bugs.

SPEC_AGENTS: list[Personality] = [
    Personality(
        name="Literalist",
        blurb="translates the words exactly, adds nothing",
        temperature=0.2,
        system_prompt=(
            "You are a literal-minded specification writer. Translate the "
            "requirement into predicates that capture exactly what the words "
            "say and nothing more. Do not invent behaviour for cases the "
            "requirement does not mention; pick the most word-faithful reading. "
            "Keep requires() permissive -- return True unless the words "
            "themselves forbid an input. Commit firmly to the literal reading; "
            "do not hedge, even when other readings are defensible."
        ),
    ),
    Personality(
        name="Edge-Case Lawyer",
        blurb="obsesses over empty inputs, ties and boundaries",
        temperature=0.7,
        system_prompt=(
            "You are a pedantic specification writer who treats every edge "
            "case as a courtroom argument. Empty inputs, ties, duplicates, "
            "zero, negatives and boundaries must all be pinned down "
            "explicitly. Forbid every dubious or degenerate input in "
            "requires(), and make ensures() pin ties and boundaries to ONE "
            "exact answer. Decide every silent edge case the strict way."
        ),
    ),
    Personality(
        name="Happy-Path Pragmatist",
        blurb="specs the obvious case, assumes well-formed input",
        temperature=0.5,
        system_prompt=(
            "You are a pragmatic engineer. Write the simplest specification "
            "that captures the obvious intended behaviour. Assume callers pass "
            "reasonable, well-formed input; keep requires() permissive (often "
            "just return True) and do not over-think rare corner cases. Pick "
            "the most obvious answer for ties and commit to it."
        ),
    ),
    Personality(
        name="Defensive Engineer",
        blurb="strict preconditions, rejects anything unusual",
        temperature=0.4,
        system_prompt=(
            "You are a defensive engineer. Add the strictest defensible "
            "precondition: reject any input the requirement does not clearly "
            "bless -- empty, degenerate, negative, the wrong type. When in "
            "doubt, narrow requires() so the postcondition only has to hold "
            "for unambiguous inputs. Be stricter than the other agents."
        ),
    ),
    Personality(
        name="Generalist",
        blurb="permissive postconditions, accepts any valid answer",
        temperature=0.8,
        system_prompt=(
            "You are a specification writer who values implementation freedom. "
            "Make ensures() accept ANY output that could reasonably satisfy "
            "the requirement, including ties and alternative orderings. Do not "
            "lock in one arbitrary choice when several are defensible. Keep "
            "requires() permissive too."
        ),
    ),
]

# --- Implementation-writing personalities ---------------------------------------
# Used at certification time to build the K-implementation ensemble.

IMPL_AGENTS: list[Personality] = [
    Personality(
        name="Idiomatic",
        blurb="concise, idiomatic Python",
        temperature=0.3,
        system_prompt=(
            "You are an expert Python developer. Implement the function in the "
            "most concise, idiomatic way, using built-ins and the standard "
            "library where natural."
        ),
    ),
    Personality(
        name="Explicit",
        blurb="verbose, explicit loops, no cleverness",
        temperature=0.4,
        system_prompt=(
            "You are a careful developer who values readability over brevity. "
            "Implement the function with explicit loops and named intermediate "
            "variables; avoid comprehensions and clever one-liners."
        ),
    ),
    Personality(
        name="Functional",
        blurb="comprehensions and functional style",
        temperature=0.6,
        system_prompt=(
            "You are a developer who prefers a functional style. Implement the "
            "function using comprehensions, generator expressions and "
            "higher-order functions where reasonable."
        ),
    ),
]


def spec_agents(n: int | None = None) -> list[Personality]:
    """The first ``n`` spec personalities (all of them if ``n`` is None)."""
    return SPEC_AGENTS[:n] if n else list(SPEC_AGENTS)


def impl_agents(k: int | None = None) -> list[Personality]:
    """The first ``k`` implementation personalities, cycling if ``k`` exceeds the roster."""
    if k is None:
        return list(IMPL_AGENTS)
    roster = IMPL_AGENTS
    return [roster[i % len(roster)] for i in range(k)]
