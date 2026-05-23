# BALD-PS — Specification Elicitation by Disagreement

Going from *"what I want"* to a formal specification is error-prone, and the
errors are **silent**. "Return the index of the maximum element" — what about an
empty list? ties? Three reasonable agents write three different specs, each
internally consistent, each disagreeing on the edge cases where bugs and
security holes live.

BALD-PS treats those disagreements as the signal. It samples a *distribution*
of specs from several LLM agent personalities, **factors the disagreement into
two independent axes** — the precondition and the postcondition — and asks the
developer the single most informative tie-breaker question. Each answer is
*dual-purpose*: it shrinks both axes at once. When both axes are resolved it
**synthesizes** the final spec by recombining the surviving precondition with
the surviving postcondition — a spec that no single agent need have written.

```
requirement ─▶ N specs ─▶ factor into  {requires-class} × {ensures-class}
                                              │
                                  BALD: most informative probe
                                              │
                                       ask the oracle  ◀── loop until
                                              │            both axes resolve
                                              ▼
                          synthesize:  surviving requires  ⊕  surviving ensures
                                              │
                                              ▼
                          certify with K implementations
```

The method, its guarantees and the full evaluation are written up in
[`RESEARCH.md`](RESEARCH.md).

## Quick start

No install, no API key — the mock backend replays a deterministic agent
ensemble offline:

```bash
python demo.py second_largest      # the synthesis-vs-selection task, stage by stage
python eval/run_eval.py            # evaluate all tasks, print the metrics
python tests/test_pipeline.py      # smoke tests
```

### Live OpenAI backend

The real ensemble calls the OpenAI API once per agent personality.

```bash
pip install -r requirements.txt
set OPENAI_API_KEY=sk-...           # PowerShell: $env:OPENAI_API_KEY="sk-..."
set OPENAI_MODEL=gpt-4o             # optional, defaults to gpt-4o

python demo.py longest --backend openai
python eval/run_eval.py --backend openai
```

The mock backend is a *controlled* benchmark — hand-authored specs that are
diverse and exact — so it isolates the algorithm. The live `gpt-4o` backend
(`--backend openai`) covers all 17 tasks. The full pipeline gives **synthesis
10/17 binary** (Wilson 95 % CI [0.36, 0.78], graded **95.3 %**); the closest
published interactive competitor — a SpecMind-style multi-turn LLM refinement
loop — gets **5/17** (graded 63.9 %). Synthesis is **2× more correct on binary,
+31.4 pp on graded, and uses 28 % fewer oracle queries** (5.53 vs 7.71) than
SpecMind on the same task set with the same simulated oracle. Synthesis vs
no-loop is significant at exact McNemar **p = 0.031** (6 paired wins, 0 losses).
Symmetric mutation-equivalence tightness (the novel validation criterion,
`baldps/validate.py`) is **0.94 mean** across the 17 live tasks. See
[`RESEARCH.md`](RESEARCH.md) for theorems, ablation grid, Pareto sweep, and
the full SpecMind head-to-head.

### Web demonstrator

`web/index.html` is a self-contained interactive walkthrough of a captured run
— open it in a browser.

## A spec is two predicates

A spec is a precondition and a postcondition, both executable:

```python
def requires(lst):              # is this a legal call?
    return len(lst) > 0

def ensures(lst, output):       # is `output` an acceptable result?
    return 0 <= output < len(lst) and all(lst[output] >= x for x in lst)
```

Predicates run in an isolated subprocess (`baldps/sandbox.py`), so untrusted
LLM-generated code cannot corrupt the host.

## The factored hypothesis space — the core idea

Because a spec is *two* predicates, agent disagreement lives on two independent
axes: **which inputs are legal** (`requires`) and **which outputs are correct**
(`ensures`). BALD-PS splits every sampled spec into its two fragments and groups
fragments that behave identically into *classes*. The hypothesis space is the
product `H = {requires-class} × {ensures-class}`.

The agents only sample whole specs — points of `H`. But the *correct* spec can
be an **off-diagonal cell**: one agent's precondition paired with a different
agent's postcondition. Two consequences:

- Every oracle answer is **dual-purpose** — its validity verdict shrinks the
  precondition axis, its true output shrinks the postcondition axis — so one
  question resolves information on both.
- The final spec is **synthesized**, not selected: BALD-PS recombines the
  surviving fragments. This *generalises* elimination (it can never do worse)
  and recovers correct specs no agent wrote.

## Agent personalities

Stage 2 samples specs by varying the *persona*, not just the temperature — so
the disagreements are meaningful (`baldps/agents.py`):

| Personality           | How it resolves ambiguity                          |
|-----------------------|----------------------------------------------------|
| Literalist            | translates the words exactly, adds nothing         |
| Edge-Case Lawyer      | pins down empty inputs, ties, boundaries           |
| Happy-Path Pragmatist | specs the obvious case, assumes well-formed input  |
| Defensive Engineer    | strict preconditions, rejects anything unusual     |
| Generalist            | permissive postconditions, accepts any valid answer|

Implementations for certification are sampled from three more personas
(Idiomatic / Explicit / Functional).

## The pipeline (`baldps/pipeline.py`)

| Stage | What happens                                                          |
|-------|-----------------------------------------------------------------------|
| 2     | Sample N specs, one per agent personality                             |
| 3     | Propose probe inputs — LLM adversary **+** deterministic structural edge cases |
| 3a    | **Interview**: an LLM reads the requirement and lists clarifying questions, independent of any sampled spec |
| 4     | **Factor** the disagreement into a precondition axis and a postcondition axis |
| 5     | **BALD**: pick the probe whose answer most evenly splits the remaining classes, summed over both axes |
| 6     | Ask the oracle; one dual-purpose answer shrinks both axes; loop 5–6 until each axis is a singleton |
| 6.5   | **Audit**: ask the oracle the interviewer's questions the loop never needed — catches *unanimous* wrong readings |
| 7     | **Synthesize**: recombine the surviving precondition + postcondition   |
| 7.5   | **Re-synthesize** (LLM, optional): regenerate beyond the recombination ceiling, adopted only if evidence-consistent |
| 8     | Certify: K implementations must behave identically on all hidden tests |
| 8.5   | **Validate** with *symmetric mutation equivalence* — fraction of one-edit spec perturbations the impls refute *and* fraction of one-edit impl perturbations the spec catches (`baldps/validate.py`) |

**Synthesis vs selection.** Pure *selection* keeps whichever whole spec survives
elimination. On a genuinely ambiguous task there may be **none** — the bundled
`second_largest` task is built so that no agent gets both predicates right.
Selection returns nothing; synthesis recombines `S1.requires` with `S2.ensures`
into a correct spec (`baldps/factored.py`, `baldps/synthesize.py`).

## Evaluation

Each task (`baldps/tasks.py`) is an ambiguous requirement plus a hidden ground
truth — a canonical solution and a test suite, exactly a HumanEval problem
stripped to its docstring. The canonical solution simulates a perfect oracle.

```
$ python eval/run_eval.py

task              axes  q.b       q.r  no-loop  select  synth  grade  kill  catch  tight
find_max_index       2    2  2.85±0.36       NO     yes    yes   1.00  0.67   1.00   0.80
longest              2    2  2.00±0.00       NO     yes    yes   1.00  0.80   1.00   0.89
below_zero           1    2  2.00±0.00       NO     yes    yes   1.00  1.00   1.00   1.00
sum_to_n             2    2  1.55±0.50      yes     yes    yes   1.00  1.00   1.00   1.00
truncate_number      1    1  1.35±0.48      yes     yes    yes   1.00  1.00   1.00   1.00
count_distinct       1    2  1.95±0.22       NO     yes    yes   1.00  1.00    n/a   1.00
second_largest       2    2  2.00±0.00       NO      NO    yes   1.00  0.70   1.00   0.82

spec correct (binary) -- synthesis:        7/7
spec correct (binary) -- selection only:   6/7
spec correct (binary) -- no-loop baseline: 2/7
graded spec score -- synthesis:    100.0%
graded spec score -- no-loop:       84.8%
symmetric tightness (synthesis):    mean=0.93  spec-kill=0.88  impl-catch=1.00
avg oracle queries (BALD): 1.86   (random: 1.96, mean of 20 seeds/task)
tasks synthesis rescued:   1/7
ensemble agreement:        100.0%
```

The active loop converges in **< 2 questions on average** and lifts spec
correctness from **2/7 (no-loop)** to **6/7 (selection)**; synthesis closes the
last gap to **7/7** by recombining fragments on `second_largest`, where no
correct whole spec exists. With a realistically messy probe pool — structural
probes of unequal information — **BALD beats random** (1.86 vs 2.12 queries):
front-loading the highest-information question avoids wasting queries on
low-yield probes.

## Layout

```
baldps/
  agents.py         agent personalities (spec writers, implementers)
  llm.py            backends: MockBackend (offline), OpenAIBackend (live)
  mock_registry.py  hand-authored agent outputs for offline runs
  tasks.py          benchmark tasks + hidden ground truth
  specs.py          Spec / Implementation types, consistency check
  sandbox.py        isolated subprocess execution of untrusted code
  probes.py         deterministic structural edge-case probe generation
  synthesize.py     AST-level fragment surgery: split a spec, recombine predicates
  factored.py       the factored hypothesis space, BALD query selection, synthesis
  mutate.py         one-edit AST mutators (comparison/boolop/binop/constant/name flips)
  validate.py       symmetric mutation-equivalence tightness (the validation contribution)
  query.py          Shannon entropy of a partition
  oracle.py         the simulated developer oracle
  certify.py        implementation-ensemble agreement
  metrics.py        spec-correctness evaluation
  pipeline.py       the end-to-end pipeline, stages 2–8
demo.py             single-task verbose walkthrough
eval/run_eval.py    full evaluation harness
web/index.html      interactive demonstrator
tests/              smoke tests
RESEARCH.md         method, guarantees, evaluation write-up
```

## Extending

- **More tasks** — add an entry to `baldps/tasks.py`. The OpenAI backend handles
  it immediately; for offline runs add matching specs/impls/probes to
  `baldps/mock_registry.py`.
- **More personalities** — append to `SPEC_AGENTS` / `IMPL_AGENTS` in
  `baldps/agents.py`.
- **SMT-based probing** — `propose_probes` is the seam: swap LLM probe proposal
  for counterexample synthesis over the predicate pair.
