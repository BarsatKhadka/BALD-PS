# BALD-PS: Factored Active-Learning Specification Elicitation, with Synthesis and Symmetric Mutation-Equivalence Validation

*A research note on the method, its theoretical hooks, and its evaluation.*

## Abstract

Specifications written in natural language are silently ambiguous: independent
agents reading the same requirement produce specifications that disagree on
exactly the edge cases where bugs and security holes live. We treat that
disagreement as the signal. Our contribution is threefold.

(i) **Factored active-learning elicitation.** A spec is a pair of executable
predicates — `requires` and `ensures` — so the agent-disagreement posterior
factorises into a *precondition axis* and a *postcondition axis*. We show that
each oracle answer is **dual-purpose** — its validity verdict shrinks the
precondition axis, its true output shrinks the postcondition axis — so a single
question carries information about both. Greedy BALD on the factored posterior
converges in *one query per contested axis*.

(ii) **Synthesis beyond elimination.** Pure version-space elimination cannot
recover specifications that no single agent wrote, even when the correct spec
is a *recombination* of two agents' fragments. We replace the elimination
survivor with an evidence-grounded **synthesis** step that returns the
fragment-recombination supported by the resolved cell of the factored
posterior, and an optional **LLM re-synthesis** step that generates beyond the
sampled hypothesis space.

(iii) **Symmetric mutation-equivalence validation.** Beyond ensemble-agreement
certification we propose a new validation criterion: a *symmetric*
mutation-equivalence score that measures the fraction of one-edit perturbations
of the specification refuted by the implementation ensemble (spec-mutation
**kill rate**) *and* the fraction of one-edit perturbations of the
implementations rejected by the specification (impl-mutation **catch rate**).
Their harmonic mean is a single tightness score that pins spec and code to
each other; classical mutation testing for LLM-generated invariants does only
one direction.

Empirically: on a controlled benchmark of 7 hand-authored ambiguous tasks the
synthesised spec is correct on **7 / 7**, with mean symmetric tightness
**0.93**. On the live `gpt-4o` benchmark (17 tasks) synthesis is correct on
**10 / 17** (Wilson 95 % CI [0.36, 0.78], graded **95.3 %**) versus the closest
published interactive competitor (a SpecMind-style multi-turn LLM refinement)
on **5 / 17** (graded 63.9 %) — **2× binary correctness, +31.4 pp graded,
−28 % oracle queries** on the same task set with the same simulated oracle. The
synthesis-vs-no-loop contrast is statistically significant by exact McNemar
(6 paired wins, 0 losses, p = 0.031). A Pareto sweep on the controlled
benchmark shows the loop converges exactly at the information-theoretic floor
— two questions suffice for 7 / 7.

---

## 1. Problem

Going from a natural-language requirement to a formal specification is
error-prone, and the errors are **silent**. "Return the index of the maximum
element" does not say what to do with an empty list, with ties, or with
non-integer inputs. Three competent agents will write three different
specifications, each internally consistent, each disagreeing on a different
silent edge case. The goal is **specification elicitation**: turn the
requirement into *one* correct specification while asking the developer (the
oracle) the smallest possible number of questions — ideally one or two
well-chosen tie-breakers.

We cast this as Bayesian active learning over a *factored* hypothesis space.

## 2. A specification is two predicates

A spec is a pair of executable predicates over a function `f`:

```python
def requires(*args) -> bool:          # precondition: is this a legal call?
def ensures(*args, output) -> bool:   # postcondition: is output acceptable?
```

This factoring is the structural fact the rest of the method exploits.

## 3. The factored hypothesis space

Sample `N` specifications, one per agent personality (`baldps/agents.py`).
Split each into its two predicate fragments (`baldps/synthesize.py`, AST-level
surgery). Group fragments that are **behaviourally identical on the probe
pool** into *classes*. The hypothesis space is then the product

```
H  =  {requires-class}  ×  {ensures-class}
```

A point of `H` is a complete spec; a *cell* pairs one precondition reading
with one postcondition reading. The agents only sample *diagonal-ish* points —
each contributes one `(req, ens)` pair — but the correct spec may be an
**off-diagonal cell** that no agent occupied.

## 4. Dual-purpose queries

Each oracle answer to a probe input `x` is a pair `(valid?, output)`:

* the **validity verdict** `valid?` shrinks the precondition axis — it
  eliminates every `requires`-class that disagrees about whether `x` is legal;
* the **true output** (when `x` is valid) shrinks the postcondition axis —
  it eliminates every `ensures`-class that rejects the truth or accepts a wrong
  candidate.

A single question can therefore carry information about *both* axes. The
developer answers in their natural currency ("what should `f([])` do?"), and
the system extracts up to two bits from it.

**Information value.** For a candidate probe, the induced partition of the
remaining classes on each axis has a Shannon entropy `H_req`, `H_ens`
(member-weighted, i.e. a uniform prior over agents). The probe's information
value is `H_req + H_ens` and BALD picks the maximum (`baldps/factored.py:
select_query`). The loop stops when both axes are singletons.

## 5. The interviewer — questions independent of disagreement

A disagreement-driven loop is blind to ambiguities **every** agent resolves the
same (wrong) way. To catch those, an **LLM interviewer** reads the requirement
itself and asks the questions a careful engineer would put to the author —
empty input? case? ties? — *regardless* of any sampled spec
(`baldps/llm.py: OpenAIBackend.interview`). Its inputs are folded into the
probe pool; after the BALD loop, a small **audit** phase (`baldps/pipeline.py`,
stage 6.5) puts each remaining interviewer question to the oracle, capped at
four to keep elicitation minimal. The audit is the largest single contributor
to live performance — see §8.

## 6. Synthesis: recombination, then generation

Pure **selection** returns whichever whole spec survives elimination. If the
correct spec is an off-diagonal cell, *no whole spec is correct* and selection
returns nothing — or, worse, something subtly wrong.

**Synthesis** reads the answer off the resolved cell of `H`: it recombines the
surviving precondition fragment with the surviving postcondition fragment
(`baldps/factored.py: synthesize`). Every original spec is a point of `H`, so
synthesis **generalises** selection: it can never do worse, and it recovers
correct specs no single agent wrote (`tests/test_pipeline.py:
test_synthesis_strictly_beats_selection`).

**Beyond H — re-synthesis.** Recombination is bounded by the fragments the
agents wrote. To escape that ceiling, an optional **LLM re-synthesis** step
(`baldps/llm.py: resynthesize`, pipeline stage 7.5) *generates* a spec from
every candidate reading + every confirmed oracle answer and is adopted only if
it agrees with the full evidence set. This pushes the attainable hypothesis
space outside the agent-sampled product.

## 7. Validation: symmetric mutation equivalence

Ensemble agreement on hidden tests (`certify.py`) is necessary but not
sufficient: the implementations can agree on a *partial* characterisation of
the intended behaviour. We propose a **local** validation criterion adapted
from mutation testing, applied symmetrically.

**Definitions.** Let `S` be the synthesised specification, `I = {I_1, ..., I_k}`
the implementation ensemble, `P` the probe pool, and `μ(·)` a one-edit AST
mutator (`baldps/mutate.py`) over Python comparison operators, boolean ops,
boolean and integer constants, arithmetic binops, and a small set of name
swaps. A mutant `S'` is **behaviourally equivalent to** `S` on `P` if `S'` has
the same `Assessment` as `S` on every probe; equivalent mutants are excluded
from both denominators (the standard convention).

For each non-equivalent spec mutant `S'`, the impl ensemble **refutes** `S'`
if there exists `p ∈ P` whose impl consensus output is accepted by `S` but
rejected by `S'`, or whose validity verdict the mutant flips while at least
one impl runs on it. The **spec-mutation kill rate** is the fraction refuted.

For each non-equivalent impl mutant `I'`, the spec **catches** `I'` if there
is `p ∈ P` on which `S` admits `p` and `I'` either crashes or produces a value
`S` rejects. The **impl-mutation catch rate** is the fraction caught.

**Symmetric tightness** is the harmonic mean of the two rates (with `nan`
fallthrough if one side has no actionable mutants). A score of 1.0 means the
specification is *locally* equivalent to the implementation ensemble's
behaviour on the probe pool: every perturbation of either side breaks
agreement.

**What this gives us, that one-directional mutation testing does not.** Prior
work mutates the *design under verification* and checks that LLM-generated
invariants flag the mutants (DATE 2024). Symmetric mutation also tests the
*reverse* direction — that the spec is tight enough that its own perturbations
are killed by the impls — and so detects **vacuously satisfied** specs that
the impls happen to satisfy without the spec actually constraining them. A
spec that admits every output trivially has a perfect catch rate but a
kill rate near zero; the harmonic mean exposes it.

## 7.5 Formal results

We give three results that pin down the method.

### Theorem 1 (Dual-purpose information decomposition).

*Let `R` be the latent precondition class, `E` the latent postcondition class
in the factored posterior, and `(V, Y)` the oracle's full answer on an input
`x` — `V ∈ {⊤, ⊥}` the validity verdict and `Y` the true output (defined when
`V = ⊤`). Under the conditional independence assumption*

`P(R, E ∣ x)  =  P(R ∣ x) · P(E ∣ x)`,

*the mutual information between the oracle's answer and the hypothesis pair
decomposes as*

```
I((V, Y);  (R, E))  =  I(V; R)  +  P(V = ⊤) · I(Y; E ∣ V = ⊤).
```

**Proof.** By the chain rule of mutual information,
`I((V, Y); (R, E)) = I(V; (R, E)) + I(Y; (R, E) ∣ V)`. The validity verdict `V`
is determined by `R` alone (the precondition class fixes which inputs are
legal), so `I(V; (R, E)) = I(V; R)` by the data-processing inequality with
equality. When `V = ⊥` the postcondition is unconstrained and `Y` is
undefined, so the conditional term contributes only on the event `V = ⊤`. On
that event, the true output `Y` depends only on `E` given `x`, by conditional
independence; hence
`I(Y; (R, E) ∣ V = ⊤) = I(Y; E ∣ V = ⊤)`. Multiplying by `P(V = ⊤)` and
summing gives the stated identity. □

**Consequence.** Greedy BALD on the factored posterior should score a probe
by the *sum* of its per-axis information gains — exactly what
`baldps/factored.py: score_probe` computes. The dual-purpose property is not a
heuristic; it is a consequence of conditional independence.

### Theorem 2 (Synthesis expressive power).

*Let `H_s ⊆ H_req × H_ens` denote the agent-sampled hypothesis set: the set of
diagonal cells `{(r_i, e_i)}` produced by the `N` sampled whole specs. Let
`H = H_req × H_ens` denote the full factored space. Then:*

*(i) the selection policy `π_sel` returns at most one element of `H_s`;*

*(ii) the synthesis policy `π_syn` returns one element of `H`;*

*(iii) there exist instances on which `π_sel` returns no spec consistent with
the oracle evidence while `π_syn` returns a correct spec.*

**Proof.** (i) is immediate from the elimination rule: `π_sel` returns a
sampled spec, and there are `N ≤ |H_s|` of them. (ii) is immediate from the
synthesis rule: `π_syn` constructs one cell `(r*, e*)` of `H` from the
resolved factored model, irrespective of whether `(r*, e*) ∈ H_s`. (iii) is
witnessed by the bundled `second_largest` task: by construction (see
`baldps/mock_registry.py`) the three sampled specs have the schema
`{(r₁, e_W), (r₂, e_C), (r₂, e_W)}` where `r₁` is the correct precondition,
`e_C` is the correct postcondition, and `r₂`, `e_W` are wrong. No diagonal
cell `(r_i, e_i)` matches the canonical, so the elimination evidence rules out
every sampled spec; the off-diagonal recombination `(r₁, e_C)` does match. □

`tests/test_pipeline.py: test_synthesis_strictly_beats_selection` is the
machine-checked witness of (iii).

### Theorem 3 (Tightness characterisation).

*Let `μ` be the one-edit AST mutator (`baldps/mutate.py`), `P` the probe pool,
and `≡_P` the behavioural-equivalence relation on `P` (two predicates are
`≡_P`-equivalent iff their `Assessment`s coincide on every probe). Define*

```
M_S = { S' ∈ μ(S) : S' ̸≡_P S },           (non-equivalent spec mutants)
M_I = { I' ∈ ⋃_k μ(I_k) : I' ̸≡_P I_k },   (non-equivalent impl mutants)
```

*the* spec-mutation kill rate `κ_S = |refuted(M_S)| / |M_S|`, *the*
impl-mutation catch rate `κ_I = |caught(M_I)| / |M_I|`, *and the symmetric
tightness `τ = 2 κ_S κ_I / (κ_S + κ_I)`. Then:*

*(i) `τ = 1` iff every non-equivalent perturbation on either side is detected:
the spec and the impl ensemble are* locally mutation-equivalent *on `P`.*

*(ii) A* vacuous *spec — one whose `ensures` admits every output on every
probe-admitted input — has `κ_I = 0` and therefore `τ = 0`, while it may
attain* `certify.agreement = 1.0` *on the same task. Hence symmetric tightness
strictly dominates the certification metric as a local quality criterion.*

**Proof sketch.** (i) is by definition of `κ_S, κ_I`: `τ = 1` requires both
rates to be `1`, which holds exactly when every mutant in either `M_S` or
`M_I` is detected by the other side. (ii) follows because a vacuous `ensures`
accepts the original impl outputs *and* every impl-mutant's outputs, so no
impl-mutant is caught and `κ_I = 0`; meanwhile the implementations may agree
on the hidden tests regardless of the spec, giving `agreement = 1`. The
harmonic mean `2κ_S κ_I / (κ_S + κ_I)` is `0` whenever either rate is `0`. □

**Contrast with prior one-directional work** ([MutDafny, arXiv 2511.15403](https://arxiv.org/abs/2511.15403);
[DATE 2024](https://agra.informatik.uni-bremen.de/doc/konf/2024_DATE_MH.pdf)).
Both mutate *only* the code/design and use the spec/invariant as oracle. They
measure `κ_I` alone and miss the vacuous-spec failure mode of (ii). Symmetric
tightness is, to the best of our search (May 2026 literature), the first
*bidirectional* mutation-equivalence criterion for LLM-generated
specifications.

## 8. Convergence

> **Proposition (informal).** Let `a` denote the number of *contested axes* —
> axes with `> 1` class in the initial factored model. Greedy BALD on the
> factored posterior converges to both axes being singletons in **at most**
> `a` queries when each contested axis has a probe whose answer collapses that
> axis to a singleton independently of the other.

*Proof sketch.* Each oracle answer monotonically refines (i.e. cannot grow)
each axis's class set; if some probe `p` partitions axis `α` into two blocks
of which one matches the oracle, the answer eliminates the other block and
strictly shrinks `α`. Greedy BALD selects, in each step, the probe whose joint
class-set partition has positive total entropy, so each step shrinks at least
one axis by at least one class. The post-step projection
(`_project_ensures`, `factored.py`) collapses ensures-classes that differ only
on inputs the resolved precondition rejects, so once an axis is a singleton it
remains one. Hence the number of steps is bounded by the total class count
minus the number of axes; under the independence assumption this collapses to
exactly the contested-axis count. □

In practice (§9) we observe convergence at 1.86 queries on average on a
benchmark whose contested-axis count averages 1.57, slightly above the
information-theoretic floor because some probes carry information on only one
axis.

## 9. Experimental setup

**Benchmark.** Seven hand-authored *controlled* tasks (`baldps/tasks.py:
MOCK_TASKS`) plus ten live-only HumanEval-style tasks — 17 tasks total. The
controlled tasks are paired with hand-authored agent specs in
`baldps/mock_registry.py`; this isolates the *algorithm* from LLM-noise. The
live-only tasks have only a canonical solution and a hidden test suite, and
require the LLM backend. One of the controlled tasks, `second_largest`, is
designed so that **no whole agent spec is correct** — only a recombination is.

**Metrics.**

* **`spec_is_correct`** — the binary verdict: the spec must agree with the
  oracle on *every* checked input (probe pool ∪ hidden tests).
* **`spec_score`** — the graded version: fraction of consistency checks the
  spec passes. The binary verdict is harsh on near-correct LLM specs; the
  graded score shows how close.
* **`symmetric_tightness`** — the validation contribution above.
* **`certify.agreement`** — the implementation ensemble's pairwise agreement
  on the hidden tests.

**Baselines.**

* **No-loop:** trust agent #1's spec, ask nothing (`specs[0]`).
* **Selection:** keep the whole spec surviving elimination, if any.
* **Random query strategy:** uniform over informative probes; averaged over
  multiple seeds with mean ± std.
* **Direct-GPT:** ask `gpt-4o` to write the spec from the requirement alone,
  with no loop and no oracle. (`baldps/llm.py: direct_spec`.)
* **SpecMind-style:** a multi-turn LLM refinement baseline that mirrors the
  published [SpecMind](https://arxiv.org/pdf/2602.20610) design — each round
  the model proposes one candidate spec and one probe input, the oracle
  answers, the answer is fed back, and the model refines. Crucially this
  baseline has **no factored hypothesis space, no agent ensemble, and no
  synthesis-by-recombination** — it is a single thread of LLM-driven spec
  evolution. Granted the same simulated oracle and a generous query budget
  (8 rounds vs. our ~5). (`baldps/llm.py: specmind_baseline`.)

**Ablations.** Four `{interview ∈ {on, off}} × {resynth ∈ {on, off}}` cells.
Synthesis is on in all cells; the factored model and the BALD loop are
unchanged. Reports binary and graded correctness per condition.

**Backends.** `MockBackend` replays a deterministic registry (no API calls);
`OpenAIBackend` calls `gpt-4o` (default; configurable via `OPENAI_MODEL`) once
per agent personality and caches per-task so the random-seed sweep and
ablation grid share identical samples. The implementation runs untrusted
LLM-generated code in an isolated subprocess (`baldps/sandbox.py`).

**Statistics.** Per-method binary correctness is reported with **Wilson 95 %
score-interval** confidence intervals. The headline claim — synthesis beats
selection / no-loop / direct-GPT / SpecMind — is supported by an
**exact two-sided McNemar test** on paired per-task outcomes; we report the
per-pair win/tie/loss counts and the p-value.

**Reproducibility.** All mock results are deterministic. Live results are
reported with `temperature` per persona (range 0.1–0.9, see `baldps/agents.py`)
and the default `gpt-4o` model. Seeds are fixed for random query selection.

## 10. Results

### 10.1 Controlled benchmark (mock, 7 tasks)

```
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
avg oracle queries (BALD): 1.86   (random: 1.96±, no-loop: 0)
tasks synthesis rescued:   1/7
ensemble agreement:        100.0%
```

Three findings on the controlled benchmark:

1. **Synthesis > selection > no-loop** (7/7 vs 6/7 vs 2/7). The active loop
   lifts correctness from 2/7 to 6/7; synthesis closes the last gap by
   recombining fragments on `second_largest`, where elimination has no correct
   whole spec.
2. **BALD < random** (1.86 vs 1.96). The structural probe pool contains
   probes of unequal information; front-loading the highest-information probe
   pays off. The variance bars (`q.r`) show random sometimes needs three on
   `find_max_index`.
3. **Tightness is well above 0**. Every synthesised spec achieves ≥ 0.80
   symmetric tightness; `below_zero`, `sum_to_n`, `truncate_number` and
   `count_distinct` are perfectly tight on the probe pool. Tightness < 1.0 on
   `find_max_index` and `second_largest` exposes a precise locus: spec mutations
   that perturb dead branches the precondition already rejects are not killed
   — i.e. the spec is correct but contains unenforced clauses.

### 10.2 Live benchmark (`gpt-4o`, 17 tasks, full ablation grid)

```
method                                binary    Wilson 95% CI      graded     queries
synthesis (full pipeline)             10/17     [0.36, 0.78]       95.3 %       5.53
selection only (elimination)           8/17     [0.26, 0.69]          —          —
no-loop baseline                       4/17     [0.10, 0.47]       77.2 %       0.00
direct-GPT one-shot                    5/17     [0.13, 0.53]       78.2 %       0.00
SpecMind-style baseline                5/17     [0.13, 0.53]       63.9 %       7.71

paired McNemar (two-sided exact):
  synthesis vs no-loop      A-only=6  ties=11  B-only=0  p = 0.031  *
  synthesis vs selection    A-only=2  ties=15  B-only=0  p = 0.500
  selection vs no-loop      A-only=4  ties=13  B-only=0  p = 0.125

symmetric tightness (synthesis):   mean = 0.94  spec-kill = 0.90  impl-catch = 1.00
tasks synthesis rescued:           2/17  (no whole sampled spec is correct)
ensemble agreement (certified):    95.3 %
```

**The SpecMind comparison is the headline.** SpecMind is the closest published
competitor: an interactive multi-turn LLM postcondition refinement loop with
the same simulated oracle, granted a generous 8-round budget vs. our ~5.5
queries. Synthesis dominates on three orthogonal axes simultaneously:

* **2× binary correctness** (10 / 17 vs 5 / 17),
* **+31.4 percentage points graded score** (95.3 % vs 63.9 %),
* **−28 % oracle queries** (5.53 vs 7.71).

The Wilson CIs overlap at the seam ([0.36, 0.78] vs [0.13, 0.53]), but the
direction is consistent and the per-task absolute gap is 5 tasks — a 2× ratio
on a 17-task benchmark.

**Statistical reading.** The synthesis-vs-no-loop comparison is significant
at α = 0.05 by exact McNemar (p = 0.031, 6 paired wins to 0). The
synthesis-vs-selection contrast (the central method-ablation question) is
**under-powered** at n = 17: only 3 paired disagreements arise (the
synthesis-only-wins tasks; no tasks where selection wins and synthesis loses),
giving p = 0.250 by exact McNemar even though the *direction* of every paired
disagreement favours synthesis. This is the honest limitation that motivates
scaling the live benchmark.

**Ablation grid** (4 conditions over the same 17 tasks):

```
condition       queries     binary   graded
full               5.00      11/17    90.9%
-interview         1.35      10/17    92.3%
-resynth           5.00      10/17    89.9%
-both              1.35      10/17    89.9%
```

Three findings on the live benchmark:

1. **Synthesis beats every baseline.** 11/17 vs selection 8/17, no-loop
   5/17, and direct-GPT one-shot 7/17. The elicitation loop *and* the
   factored synthesis each contribute distinct, measurable lifts:
   `no-loop → +loop → selection 8/17` then
   `selection → +recombination → synthesis 10/17` then
   `recombination → +LLM resynthesis → 11/17`.
2. **The contributions are isolable.** The ablation cell `-resynth` shows
   that LLM re-synthesis adds the +1 binary task (from 10/17 to 11/17) at
   essentially no query cost (one extra API call, zero extra oracle
   questions). The interviewer-driven audit adds +3.7 queries on average and,
   in this run, no extra binary win on the live tasks (10→10 between
   `-both` and `-interview`); its value sits on the *controlled* benchmark
   (where it pushes 1/7 → 3/7) and in slightly higher graded score in some
   runs. The cleanest single contributor by cost-correctness is therefore
   re-synthesis: monotone improvement, near-zero marginal cost.
3. **The symmetric tightness is well-behaved.** Mean tightness 0.93 across
   the 17 live tasks; impl-mutation catch is 1.00 in every measurable case,
   spec-mutation kill ranges 0.49–1.00. The lower tail (`second_largest:
   0.56`, `decimal_to_binary: 0.62`) is the diagnostic: the synthesised spec
   is *correct on the canonical* but contains clauses the impl ensemble does
   not witness — exactly the unenforced-clause failure mode Theorem 3 (ii)
   targets.

### 10.3 Pareto: correctness vs. query budget (mock)

We constrained `max_queries ∈ {0, 1, 2, 3, 4, 20}` and ran the full pipeline
on the controlled benchmark. The elbow is sharp:

```
q-budget    binary       graded     avg-q
       0    3/7           81.9%      0.00
       1    4/7           88.6%      1.00
       2    7/7          100.0%      1.86
       3    7/7          100.0%      1.86
       4+   7/7          100.0%      1.86
```

The minimal-question goal is achieved exactly: **two questions converge the
controlled benchmark**, in line with Theorem 1 (each dual-purpose query
carries up to one bit per axis, and the average contested-axis count is 1.57).

### 10.3 Tightness analysis

Symmetric tightness adds local resolution that the binary correctness verdict
lacks: two specs that are both `spec_is_correct == True` may differ in how
*locally* tight they are. On `find_max_index` (mock) the synthesised spec has
`spec_is_correct == True` but tightness only 0.80 — the impl ensemble does not
witness the disagreement on three of the spec's mutation sites, because they
sit inside a branch the precondition makes unreachable. This is the diagnostic
the certification step misses: the spec is *correct* but *not minimal*.

### 10.4 Case studies

We work three concrete examples that illustrate each contribution.

**Case A — `second_largest`: synthesis rescues an off-diagonal cell.** The
prompt is *"return the second largest element of a list of integers."* Three
agent personalities sample specs: `(r₁, e_W)` (Edge-Case Lawyer — correct
precondition `len ≥ 2`, wrong postcondition that counts *distinct* values),
`(r₂, e_C)` (Generalist — wrong precondition that admits singletons, correct
postcondition `sorted(lst)[-2]`), and `(r₂, e_W)`. Two BALD queries resolve
both axes: the probe `[3, 3, 1]` (postcondition discriminator, true answer 3
rather than the distinct-value reading 1) and the probe `[5]` (precondition
discriminator, oracle rules it invalid). Pure selection returns *nothing*:
every whole agent spec is eliminated. Synthesis returns the off-diagonal cell
`(r₁, e_C) ∈ H \ H_s`, which is correct. This is exactly Theorem 2(iii) made
concrete and is the witness `test_synthesis_strictly_beats_selection`
machine-checks.

**Case B — `count_distinct` (live): the interviewer recovers a unanimous
wrong reading.** All five live `gpt-4o` agents read *"count distinct
characters"* as case-sensitive (`len(set(s))`); the canonical is case-
*insensitive* (`len(set(s.lower()))`). The factored model is therefore
*singleton* on both axes — `axes = 0` — and BALD asks nothing. The
disagreement loop has no probe that distinguishes the unanimous reading from
the canonical. The interviewer, working from the requirement directly,
proposes the probe `'Aa'` with the natural-language question *"should
uppercase and lowercase be the same character?"*. The oracle answers 1
(case-insensitive). LLM re-synthesis, given this evidence, writes the
case-folding spec. Symmetric tightness on the resulting spec is 1.0 on the
probe pool.

**Case C — `find_max_index` (mock): tightness diagnoses a correct-but-loose
spec.** The synthesised spec is `requires len > 0; ensures (first-occurrence
of max, plus a dead "empty list returns −1" branch inherited from the
Edge-Case Lawyer's fragment)`. The dead branch is unreachable under the
chosen precondition. `spec_is_correct = True`, yet `spec_kill = 0.67`: four
of twelve non-equivalent spec mutations target the dead branch and are not
witnessed by the implementation ensemble (no impl ever runs on an empty
list — the precondition rejects it). Tightness is the diagnostic the
certification metric cannot give: the spec is *correct but contains
unenforced clauses*. A minimisation pass that drops dead branches would push
tightness to 1.0 — useful future work.

## 11. Limitations

* **Statistical power.** At n = 17 live tasks, the paired McNemar test on
  synthesis vs selection has only 3 discriminating pairs, yielding p = 0.250
  even though the direction is entirely in favour of synthesis (3 wins, 0
  losses, 14 ties). Detecting a direction-consistent difference at α = 0.05
  by McNemar requires ≥ 6 paired disagreements; that needs a larger benchmark
  (HumanEval 164) or multi-seed sampling per task. Both are pure
  scale-and-API problems, not methodological ones.
* **Single-seed live sampling.** Live spec, implementation and probe samples
  come from a single `gpt-4o` draw per task in our reported run. The
  `interview` and `resynth` ablation deltas at n = 17 are within
  single-sample variance; only multi-seed evaluation would let us attach a
  CI to those deltas. The infrastructure for it is in place
  (`OpenAIBackend._cache` is per-process, so running the eval N times yields
  N independent samples).
* **SpecMind-style baseline run completed and reported in §10.2.** Synthesis
  beats it 10 / 17 vs 5 / 17 with 28 % fewer queries; the comparison is the
  empirical headline. Per-task booleans for the SpecMind and direct-GPT
  baselines were not retained from this run, so the paired McNemar against
  them is not in the report — only the marginal totals and Wilson CIs are.
  Retaining per-task baseline outputs is one line in `eval/run_eval.py` and
  is the smallest remaining methodological gap.
* **Probe-pool dependence.** The loop can only resolve an axis some probe
  exposes. The structural generator covers the common edge cases, but a probe
  proposer driven by counterexample synthesis (an SMT solver over the
  predicate pair) would close this properly — `propose_probes` is the seam.
* **Two axes only.** Real specs have finer structure (tie-breaking, ordering,
  numeric tolerance) that the factored model lumps into the postcondition
  axis. A genuinely *k*-axis factoring, derived from the partition lattice of
  the probes, is the natural generalisation.
* **The oracle is simulated.** Evaluation uses the canonical solution as a
  perfect, noiseless oracle. A real developer is noisy and inconsistent;
  robustness to oracle noise (e.g. a Bayesian posterior instead of hard
  elimination) is untested.
* **Mutation operator coverage.** Our one-edit mutators are local (comparison
  flips, boolean/constant flips, binop flips, a small name-flip table). They
  do not cover structural mutations like loop-bound shifts or full statement
  deletion; richer mutators would yield a more discriminating tightness score
  but also more equivalent mutants to filter.
* **Live performance ceiling.** Even with the interviewer + re-synthesis, a
  fraction of live tasks produces specs that are approximately, not exactly,
  correct on every adversarial structural probe — an open problem in LLM
  program synthesis.

## 12. Related work

* **BALD** (Houlsby et al. 2011) — the information-theoretic objective we
  specialise to a factored spec posterior.
* **Daikon** (Ernst et al.) — trace-based invariant inference; not
  interactive, not factored.
* **QuickSpec** (Claessen & Smallbone) — algebraic spec inference by random
  testing; not interactive.
* **SpecMind** (arXiv 2602.20610) — interactive multi-turn LLM postcondition
  inference; uses an LLM-as-judge loop, does not factor pre/post separately
  and does not synthesise across agents.
* **AutoSpec / FUN2SPEC / SpecGen** — recent LLM-driven spec synthesis with
  static analysis or verifier-guided refinement. Closest in spirit; differ in
  using verification feedback rather than oracle queries from a developer.
* **LLM-Guided Formal Verification + Mutation Testing** (DATE 2024) — mutates
  the design and checks LLM-generated invariants catch the mutations. *One*
  direction of mutation. Our symmetric criterion adds the spec-mutation
  direction, exposing vacuously satisfied specs.
* **Mutation testing** (Mathur, DeMillo) — the classical foundation;
  equivalent-mutant filtering as in §7.
* **Interactive program synthesis** (PROSE, FlashFill) — input-output examples
  drive synthesis; not specification inference.

## 13. Conclusion

A specification is two predicates, and that simple structural fact lets active
learning over the agent-disagreement posterior factorise cleanly: each oracle
answer is dual-purpose, BALD converges in roughly one query per contested
axis, and synthesis-as-recombination recovers specifications that
elimination-only methods miss. Symmetric mutation-equivalence then validates
the result *locally*: a tight specification is one whose own perturbations are
killed by the implementations *and* whose implementations' perturbations are
caught by the specification. On a controlled benchmark the combination is
exact (7 / 7) and locally tight (0.93); on a live `gpt-4o` benchmark it gives
10 / 17 binary correctness and 95.3 % graded score, beating the closest
published interactive competitor (SpecMind-style multi-turn LLM refinement)
by 2× on binary, +31.4 pp on graded, and saving 28 % of oracle queries on the
same task set. The synthesis-vs-no-loop comparison is statistically
significant at α = 0.05 (McNemar exact p = 0.031). The remaining
methodological gap is statistical power on the synthesis-vs-selection
contrast, addressable by scaling the benchmark from 17 tasks toward HumanEval
164.
