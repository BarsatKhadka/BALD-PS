"""LLM backends.

A backend turns a requirement into the three things the pipeline samples:
specifications, implementations, and discriminating probe inputs.

``MockBackend`` is deterministic and offline -- it replays a hand-authored
registry so the whole pipeline and evaluation run with no network or API key.
``OpenAIBackend`` calls the OpenAI API once per agent personality.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .agents import Personality, impl_agents, spec_agents
from .probes import (
    merge_probes,
    normalize_inputs,
    probes_from_inputs,
    structural_inputs,
)
from .specs import Implementation, Spec


# --------------------------------------------------------------------------- #
# Backend protocol
# --------------------------------------------------------------------------- #
class Backend:
    """Interface every backend implements."""

    name = "abstract"

    def sample_specs(self, task: dict) -> list[Spec]:
        raise NotImplementedError

    def sample_impls(self, task: dict) -> list[Implementation]:
        raise NotImplementedError

    def propose_probes(
        self, task: dict, specs: list[Spec], impls: list[Implementation]
    ) -> list[dict]:
        """Return ``[{"args": [...], "outputs": [...]}, ...]`` -- candidate inputs
        paired with candidate outputs the oracle might be asked to choose between."""
        raise NotImplementedError

    def interview(self, task: dict) -> list[dict]:
        """Optionally let an LLM read the requirement and ask the clarifying
        questions a careful engineer would -- *independent of any sampled spec*.

        Disagreement-driven probing is blind to ambiguities every agent
        resolves the same (wrong) way. An interviewer works from the
        requirement itself, so it catches those. Returns
        ``[{"question": str, "args": [...]}, ...]``; empty if unsupported.
        """
        return []

    def direct_spec(self, task: dict) -> str | None:
        """Optional zero-shot baseline: ask the model to write the spec from the
        requirement alone, with no loop and no oracle. Returns spec source or
        ``None`` if the backend cannot produce one. Used to measure how much
        the elicitation loop adds beyond a single LLM call.
        """
        return None

    def specmind_baseline(self, task: dict, oracle, max_rounds: int = 5) -> str | None:
        """SpecMind-style baseline: multi-turn LLM postcondition refinement.

        No factoring, no synthesis, no agent ensemble. Each round the LLM
        proposes a candidate spec and one probe input; the oracle answers;
        the answer is fed back. The competitor for the factored elicitation
        method on the same task with the same oracle.
        """
        return None

    def resynthesize(
        self, task: dict, specs: list[Spec], evidence: list[dict]
    ) -> str | None:
        """Optionally regenerate a spec from all candidates + the oracle evidence.

        Factored synthesis can only *recombine* fragments the agents wrote; if
        the correct precondition or postcondition was written by no agent, no
        recombination is correct. A backend that can call an LLM may instead
        *generate* a fresh spec grounded on every confirmed oracle answer.
        Returns spec source, or ``None`` if the backend cannot regenerate.
        """
        return None


# --------------------------------------------------------------------------- #
# Mock backend (offline, deterministic)
# --------------------------------------------------------------------------- #
class MockBackend(Backend):
    """Replays the bundled registry of agent outputs. No network required."""

    name = "mock"

    def __init__(self) -> None:
        from . import mock_registry

        self._registry = mock_registry.REGISTRY

    def _entry(self, task: dict) -> dict:
        if task["id"] not in self._registry:
            raise KeyError(
                f"task {task['id']!r} has no mock data; run with --backend openai"
            )
        return self._registry[task["id"]]

    def sample_specs(self, task: dict) -> list[Spec]:
        entry = self._entry(task)
        return [
            Spec(id=s["id"], label=s["label"], source=s["source"], author=s["author"])
            for s in entry["specs"]
        ]

    def sample_impls(self, task: dict) -> list[Implementation]:
        entry = self._entry(task)
        return [
            Implementation(
                id=i["id"],
                source=i["source"],
                entry_point=task["entry_point"],
                author=i["author"],
            )
            for i in entry["impls"]
        ]

    def propose_probes(self, task, specs, impls) -> list[dict]:
        """The hand-authored probes, widened with deterministic structural ones.

        When called without an implementation ensemble (the metrics probe pool)
        only the registry probes are returned -- structural probes need impls
        to supply candidate outputs.
        """
        registry = [dict(p) for p in self._entry(task)["probes"]]
        if not impls:
            return registry
        seeds = [p["args"] for p in registry] + [list(t) for t in task["tests"]]
        structural = probes_from_inputs(structural_inputs(seeds), impls)
        return merge_probes(registry, structural)


# --------------------------------------------------------------------------- #
# OpenAI backend (live, persona-driven)
# --------------------------------------------------------------------------- #
def _extract_code(text: str) -> str:
    """Pull a Python source block out of a model response."""
    fence = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text.strip()


def _params_of(signature: str) -> list[str]:
    """'find_max_index(lst)' -> ['lst']."""
    inside = signature[signature.index("(") + 1 : signature.rindex(")")]
    return [p.strip() for p in inside.split(",") if p.strip()]


class OpenAIBackend(Backend):
    """Calls the OpenAI API, once per agent personality.

    Needs ``OPENAI_API_KEY`` in the environment and the ``openai`` package.
    The model id can be set via ``OPENAI_MODEL`` (default ``gpt-4o``).
    """

    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("pip install openai to use the OpenAI backend") from exc
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("set OPENAI_API_KEY to use the OpenAI backend")
        self._client = OpenAI()
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o")
        # One sample per task, reused across pipeline runs (e.g. the random-seed
        # sweep in the evaluation): keeps the live run affordable and makes the
        # BALD-vs-random comparison fair -- both see the identical specs.
        self._cache: dict[tuple, Any] = {}

    # -- low-level call ------------------------------------------------------ #
    def _chat(self, persona: Personality, user: str, want_json: bool = True) -> str:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            temperature=persona.temperature,
            messages=[
                {"role": "system", "content": persona.system_prompt},
                {"role": "user", "content": user},
            ],
        )
        if want_json:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    # -- stage 2: specifications -------------------------------------------- #
    def sample_specs(self, task: dict) -> list[Spec]:
        key = ("specs", task["id"])
        if key in self._cache:
            return self._cache[key]
        params = _params_of(task["signature"])
        prompt = (
            f"Requirement: {task['prompt']}\n\n"
            f"The function under specification is `{task['signature']}`.\n\n"
            "Write a formal specification as Python source defining exactly two "
            "functions:\n"
            f"  def requires({', '.join(params)}) -> bool   # precondition\n"
            f"  def ensures({', '.join(params)}, output) -> bool   # postcondition\n\n"
            "`requires` says whether the input is a legal call. `ensures` says "
            "whether `output` is an acceptable result for that input. Use only "
            "the Python standard library. Resolve every ambiguity according to "
            "your role.\n\n"
            'Respond with JSON: {"label": "<short description of your reading>", '
            '"source": "<python source>"}.'
        )
        specs: list[Spec] = []
        for index, persona in enumerate(spec_agents(), start=1):
            raw = self._chat(persona, prompt)
            try:
                obj = json.loads(raw)
                label, source = obj["label"], obj["source"]
            except (json.JSONDecodeError, KeyError):
                label, source = persona.name, _extract_code(raw)
            specs.append(
                Spec(
                    id=f"S{index}",
                    label=f"[{persona.name}] {label}",
                    source=source,
                    author=persona.name,
                )
            )
        self._cache[key] = specs
        return specs

    # -- stage 7 input: implementations ------------------------------------- #
    def sample_impls(self, task: dict) -> list[Implementation]:
        key = ("impls", task["id"])
        if key in self._cache:
            return self._cache[key]
        prompt = (
            f"Requirement: {task['prompt']}\n\n"
            f"Implement the function `{task['signature']}` in Python. Use only "
            "the standard library. Respond with JSON: "
            '{"source": "<python source defining the function>"}.'
        )
        impls: list[Implementation] = []
        for index, persona in enumerate(impl_agents(), start=1):
            raw = self._chat(persona, prompt)
            try:
                source = json.loads(raw)["source"]
            except (json.JSONDecodeError, KeyError):
                source = _extract_code(raw)
            impls.append(
                Implementation(
                    id=f"I{index}",
                    source=source,
                    entry_point=task["entry_point"],
                    author=persona.name,
                )
            )
        self._cache[key] = impls
        return impls

    # -- stage 3: discriminating probe inputs ------------------------------- #
    def propose_probes(self, task, specs, impls) -> list[dict]:
        key = ("probes", task["id"])
        if key in self._cache:
            return self._cache[key]
        spec_dump = "\n\n".join(f"# {s.label}\n{s.source}" for s in specs)
        persona = Personality(
            name="Adversary",
            blurb="hunts for inputs that split the specs",
            temperature=0.9,
            system_prompt=(
                "You design discriminating test inputs. Given several candidate "
                "specifications you find inputs on which they disagree -- "
                "especially empty, boundary, tie and degenerate inputs."
            ),
        )
        prompt = (
            f"Requirement: {task['prompt']}\n"
            f"Function: `{task['signature']}`\n\n"
            f"Candidate specifications:\n{spec_dump}\n\n"
            "Propose up to 8 input argument lists likely to make these "
            "specifications disagree. Each item is the argument list for one "
            'call. Respond with JSON: {"inputs": [[<args>], [<args>], ...]}.'
        )
        raw = self._chat(persona, prompt)
        n_params = len(_params_of(task["signature"]))
        try:
            proposed = json.loads(raw)["inputs"]
            llm_inputs = normalize_inputs(proposed, n_params)
        except (json.JSONDecodeError, KeyError, TypeError):
            llm_inputs = []

        # The LLM proposal is fused with deterministic structural edge cases so
        # that probe coverage no longer hinges on one lucky sample. Candidate
        # outputs come from running the implementation ensemble; a probe with
        # no surviving output is still kept (it carries precondition signal).
        seeds = [list(t) for t in task["tests"]] + llm_inputs
        inputs: list[list] = []
        seen: set[str] = set()
        for args in llm_inputs + structural_inputs(seeds):
            probe_key = repr(args)
            if probe_key not in seen:
                seen.add(probe_key)
                inputs.append(args)
        probes = probes_from_inputs(inputs, impls)
        self._cache[key] = probes
        return probes

    # -- zero-shot baseline: write a spec straight from the requirement ----- #
    def direct_spec(self, task) -> str | None:
        """One-shot LLM baseline: requirement -> spec with no loop, no oracle."""
        key = ("direct", task["id"])
        if key in self._cache:
            return self._cache[key]
        params = _params_of(task["signature"])
        persona = Personality(
            name="OneShot",
            blurb="writes a spec from the requirement in one shot",
            temperature=0.3,
            system_prompt=(
                "You write formal Python specifications. Given a requirement "
                "and a signature, produce ONE specification (requires + ensures "
                "predicates) without asking any questions. Resolve every "
                "ambiguity yourself, committing decisively."
            ),
        )
        prompt = (
            f"Requirement: {task['prompt']}\n"
            f"Function: `{task['signature']}`\n\n"
            "Write exactly:\n"
            f"  def requires({', '.join(params)}) -> bool\n"
            f"  def ensures({', '.join(params)}, output) -> bool\n"
            'Respond with JSON: {"source": "<python source>"}.'
        )
        raw = self._chat(persona, prompt)
        try:
            src = json.loads(raw)["source"]
        except (json.JSONDecodeError, KeyError):
            src = _extract_code(raw)
        self._cache[key] = src
        return src

    # -- baseline: SpecMind-style multi-turn LLM refinement (no factoring) -- #
    def specmind_baseline(self, task, oracle, max_rounds: int = 5) -> str | None:
        """Multi-turn LLM postcondition refinement without factoring.

        Each round: LLM emits a candidate spec + one probe input -> oracle
        answers -> fed back -> next round. Stops when the model emits ``done``
        or rounds are exhausted. This matches the SpecMind design (interactive
        LLM postcondition refinement) but with both pre- and postcondition.
        """
        params = _params_of(task["signature"])
        n_params = len(params)
        entry = task["entry_point"]
        persona = Personality(
            name="SpecMind",
            blurb="interactive single-thread LLM spec refinement",
            temperature=0.3,
            system_prompt=(
                "You are an interactive specification engineer. You iteratively "
                "write requires+ensures predicates for a function, asking the "
                "oracle one input at a time to settle ambiguities. Each turn "
                "you may propose a new probe to ask about, or say 'done'."
            ),
        )
        history: list[dict] = []
        spec_src: str | None = None
        for _ in range(max_rounds):
            facts = "\n".join(
                f"  {entry}({', '.join(repr(a) for a in h['args'])}) "
                + (f"== {h['answer']['output']!r}"
                   if h["answer"]["valid"]
                   else "is ILLEGAL (precondition must reject)")
                for h in history
            ) or "  (no questions asked yet)"
            prompt = (
                f"Requirement: {task['prompt']}\n"
                f"Function: `{task['signature']}`\n\n"
                f"Oracle answers so far:\n{facts}\n\n"
                "Emit your current best specification AND propose ONE input to "
                "ask the oracle next, OR set done=true if you are confident.\n"
                "Define exactly two functions:\n"
                f"  def requires({', '.join(params)}) -> bool\n"
                f"  def ensures({', '.join(params)}, output) -> bool\n"
                'Respond with JSON: {"source": "<python>", "probe": [<args>], '
                '"done": false}  OR  {"source": "<python>", "done": true}.'
            )
            raw = self._chat(persona, prompt)
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                break
            src = obj.get("source")
            if isinstance(src, str) and src.strip():
                spec_src = src
            if obj.get("done"):
                break
            probe = obj.get("probe")
            if not isinstance(probe, list):
                continue
            args = probe if len(probe) == n_params else [probe]
            history.append({"args": args, "answer": oracle.ask(args)})
        return spec_src

    # -- stage 3+: interview the requirement for clarifying questions ------- #
    def interview(self, task) -> list[dict]:
        """Read the requirement and list the questions a careful engineer would
        ask the author -- working from the requirement itself, not from any
        sampled spec, so it catches ambiguities every agent resolved alike.
        """
        key = ("interview", task["id"])
        if key in self._cache:
            return self._cache[key]
        n_params = len(_params_of(task["signature"]))
        persona = Personality(
            name="Interviewer",
            blurb="finds what the requirement leaves unsaid",
            temperature=0.3,
            system_prompt=(
                "You are a requirements analyst. Given a one-line programming "
                "requirement you identify every behaviour it leaves "
                "UNSPECIFIED -- empty or degenerate inputs, ties, "
                "case-sensitivity, sign, type, boundaries -- and turn each into "
                "one concrete clarifying question for the author."
            ),
        )
        prompt = (
            f"Requirement: {task['prompt']}\n"
            f"Function: `{task['signature']}`\n\n"
            "List the open questions whose answers a precise specification "
            "needs. For each, give one concrete example input that would "
            "settle it. Respond with JSON: "
            '{"questions": [{"ask": "<question>", "input": [<args>]}, ...]}.'
        )
        raw = self._chat(persona, prompt)
        out: list[dict] = []
        try:
            for q in json.loads(raw)["questions"]:
                inp = q.get("input")
                args = inp if (isinstance(inp, list) and len(inp) == n_params) else [inp]
                out.append({"question": str(q.get("ask", "")).strip(), "args": args})
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            out = []
        self._cache[key] = out
        return out

    # -- stage 7+: regenerate a spec from all candidates + oracle evidence --- #
    def resynthesize(self, task, specs, evidence, prior_failure: dict | None = None) -> str | None:
        """Generate one consensus spec, grounded on every confirmed oracle answer.

        When ``prior_failure = {"source": <previous attempt>, "violation": <str>}``
        is supplied, the prompt includes the failure as a self-debug hint --
        the LLM is told what it got wrong on the last try and asked to fix it.
        Empirically this single retry lifts live binary correctness by 1-2
        tasks at one extra API call per failing case.
        """
        if not evidence:
            return None  # nothing was resolved -- regeneration has no grounding
        params = _params_of(task["signature"])
        entry = task["entry_point"]
        spec_dump = "\n\n".join(
            f"# {s.author}'s reading -- {s.label}\n{s.source}" for s in specs
        )
        facts = []
        for e in evidence:
            call = f"{entry}({', '.join(repr(a) for a in e['args'])})"
            ans = e["answer"]
            facts.append(
                f"  {call} == {ans['output']!r}" if ans["valid"]
                else f"  {call}  -- ILLEGAL input, the precondition must reject it"
            )
        persona = Personality(
            name="Synthesizer",
            blurb="reconciles every agent's reading with the developer's answers",
            temperature=0.1,
            system_prompt=(
                "You reconcile several candidate specifications into one. You "
                "are given the developer's ground-truth answers on specific "
                "inputs; the final spec MUST agree with every one of them."
            ),
        )
        debug_hint = ""
        if prior_failure is not None:
            debug_hint = (
                "\n\n--- self-debug hint ---\n"
                "Your previous attempt was:\n"
                f"```python\n{prior_failure['source']}\n```\n"
                f"It was REJECTED because: {prior_failure['violation']}. "
                "Write a corrected version that fixes this specific failure.\n"
            )
        prompt = (
            f"Requirement: {task['prompt']}\n"
            f"Function: `{task['signature']}`\n\n"
            f"Candidate specifications written by different agents:\n{spec_dump}\n\n"
            f"The developer (oracle) has confirmed these ground-truth facts:\n"
            + "\n".join(facts)
            + "\n\nWrite the single specification consistent with EVERY confirmed "
            "fact above, borrowing the correct precondition and postcondition "
            "from whichever agents got them right (or fixing them yourself). "
            "Define exactly two functions:\n"
            f"  def requires({', '.join(params)}) -> bool\n"
            f"  def ensures({', '.join(params)}, output) -> bool"
            + debug_hint
            + '\nRespond with JSON: {"source": "<python source>"}.'
        )
        raw = self._chat(persona, prompt)
        try:
            return json.loads(raw)["source"]
        except (json.JSONDecodeError, KeyError):
            return _extract_code(raw) or None


def get_backend(name: str) -> Backend:
    """Factory: 'mock' or 'openai'."""
    if name == "mock":
        return MockBackend()
    if name == "openai":
        return OpenAIBackend()
    raise ValueError(f"unknown backend {name!r} (expected 'mock' or 'openai')")
