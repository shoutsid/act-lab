# Learning Computational Topology During Pretraining: A Negative Result, an Early-Training Architecture Screen, and a Reproducibility Method

**James Summerill**
`act-lab`, 2026

---

## Abstract

We set out to test whether a language model's computational topology can be
*learned during pretraining* rather than fixed in advance: grow, prune, merge,
split, rewire and re-type the model's layers and experts while it trains, and
select mutations with a cheap probe-loss controller. The hypothesis is **not
established**. On a 285M-parameter sparse-of-record MoE trained on real text, the
adaptive controller beat a matched random-churn baseline on 6 of 12 seeds; the
pre-registered quality bar was 10 of 12, and the verdict was
`PASS_COST_ONLY_NO_DEMONSTRATED_EDGE`. A separate do-nothing arm showed that
mutation *in general* did not pay either (5 of 12, p = 0.806). The project then
pivoted to a narrower question the evidence could answer — does architecture
materially change training efficiency at these scales, and is a better
architecture findable by search? — and found a real but **early-training** effect:
at 78M parameters and 1,200 steps (2.4M tokens, ~0.03 tokens/parameter), an
8-candidate matched design spans 0.2462 nats against 0.0148 nats of seed noise
(seed-matched p ≤ 5e-06), attributed to residual-stream width (−0.1843 nats) and
depth (+0.0824 nats, shallow beating deep). At 10× the training the effect decays
to −0.0645 and +0.0209 nats and the winning architecture changes. We therefore
relabel the architecture result **early-training architecture screening**, not a
scaling law. The third contribution is methodological: a record in which every
load-bearing number recomputes from its ledger (379/379), every committed decision
record regenerates byte-for-byte from its own documented command (10/10), and the
analysis rule is written before the data exists. We report the failures first
because they are the part that is actually established.

---

## Contributions

1. **A controlled negative result on learned computational topology.** Adaptive
   probe-loss selection did not beat matched random churn at the declared scale
   (6/12 against a 10/12 bar), and mutation in general did not beat doing nothing
   (5/12, p = 0.806). The control was later audited and found to share a candidate
   pool with the treatment; the corrected reading is stated in §1.3.
2. **An early-training architecture screen, with its limit measured.** At 78M
   parameters and 2.4M tokens, a matched 8-candidate design spans 0.2462 nats
   against 0.0148 nats of seed noise; the effect is attributed to residual width
   and depth, and decays ~3× over 10× the training with the winner changing. We
   label it *early-training screening*, not an architecture law.
3. **A reproducibility method that a stranger can run.** 379/379 documented claims
   recompute from their ledgers, 10/10 decision records regenerate byte-for-byte
   from their own commands, and a five-minute CPU script recomputes the paper's
   headline numbers with no GPU or network.

## 1. What failed: learned computational topology

### 1.1 The hypothesis and the control

The founding hypothesis was that adaptive topology improves capability per FLOP.
The prediction was that an adaptive selector beats matched random churn on final
held-out loss, under an identical training schedule, an identical mutation count
and cadence, and a matched mutation budget. The treatment is a probe-loss
controller: at each structural event it enumerates feasible expert grow/prune
mutations, scores a capped candidate set on held-out batches, and applies the
lowest-loss candidate. The control draws uniformly from the same budget.

This is a reasonable, testable design. It is also the design that failed, and the
failure is worth stating plainly before any positive result.

### 1.2 The declared-scale result

The declared block is a 285M-parameter model (134M active by routing) trained on
24.576M tokens of TinyStories per arm, 6,000 steps, 12 seeds (15024–15035). The
pre-registered quality bar was 10 of 12 adaptive wins. On that block:

| arm comparison | wins | bar |
|---|---|---|
| adaptive − random (matched churn) | 6 / 12 | 10 |
| adaptive − null (do nothing) | 9 / 12 | 10 |
| loss-blind pool-matched control | 7 / 12 | 10 |

The declared verdict is `PASS_COST_ONLY_NO_DEMONSTRATED_EDGE` (exit 2): the cost
criterion passed (search FLOPs 0.0951% of training FLOPs against a 5% band), but
Gate 4 was withheld on the quality premise. Neither arm cleared the bar, and the
two were indistinguishable.

A later declared-shape block (seeds 15036–15047) measured the two terms of the
decomposition directly:

| term | wins | mean Δ (nats) | exact one-sided p | bar |
|---|---|---|---|---|
| adaptive − random | 9 / 12 | −0.013136 | 0.072998 | 10 |
| random − null | 5 / 12 | −0.002608 | 0.806152 | 10 |

So `adaptive − null = (adaptive − random) + (random − null)` = −0.015744 nats,
with both terms in the predicted direction and neither clearing its bar. There is
no mechanism claim to make, and this paper does not make one.

### 1.3 The substrate audit, and why the early passes were fragile

The negative result is not the only thing the project learned. A later audit of
the harness found that the original control was not what it claimed to be. The
adaptive and random arms differed in **two** ways — which candidates could be
mutated (a capped pool) and how one was chosen from it — not one. A loss-blind
control that ignored the probe entirely and chose uniformly *from the same pool*
also beat random churn (80/128, p = 0.003), against the registered argmin
controller's 88/128 (p = 1.3e-05) and an inverted argmax control's 64/128
(p = 0.535). Roughly 29–40% of the apparent selection edge was attributable to the
candidate pool — at depth 4, to concentrating mutations on layer 0 — not to
selection skill.

A second audit found the original harness shared a global RNG across arms, so a
mutation in one arm perturbed the other arm's rebuild. The factor map was re-run
with the coupling fixed: 9 of 10 verdict labels reproduced, every effect size moved
toward the treatment, and the one label flip was a threshold pass that fails
family-wise correction and is therefore a null in both directions. The re-run was
**not** pre-registered, and the record says so.

The lesson generalises beyond this project: a "matched" control is a claim about
the *distribution* of interventions, not just their count. If the treatment can
only reach a subset of the space, the control must be restricted to the same
subset or the comparison measures location, not selection.

### 1.4 What the negative result is worth

At the declared scale, on this corpus, with this controller, adaptive topology did
not beat random churn, and random churn did not beat doing nothing. This is a
non-demonstration, not a proof of absence: the effects are small, the seeds share
one ~40M-token stream, and the declared vocabulary (32,768) exceeded the stream's
token ids (≤8,191), so 24,576 embedding rows never trained. The honest summary is
that the programme spent its budget and did not find the thing it was looking for.

---

## 2. What the architecture screen found — and its limits

### 2.1 The matched screen

After the topology axis closed, the project asked a narrower question: at a
**matched total-parameter budget**, does architecture materially change training
efficiency? The v2 design holds total parameters to ×1.08 (75.0M–81.1M) while
deliberately spreading active parameters ×4.51, and trains 8 candidates on 3 seeds
at 1,200 steps (2.4M tokens).

| quantity | value |
|---|---|
| spread across 8 matched candidates | **0.2462 nats** |
| mean within-architecture seed std | 0.0148 nats |
| spread in seed-noise units | 16.59 |
| seed-matched blocked permutation | **p ≤ 5e-06** (design floor 6.2e-10) |
| unpaired one-way ANOVA | F = 83.2 on (7, 16) df |

A crossed factorial then attributes the effect. On six seed blocks (42–47):

| gene | effect (nats) | seed-blocked p |
|---|---|---|
| hidden size (H896 − H512) | **−0.1843** | 5e-06 (floor) |
| depth (D14 − D5) | **+0.0824** | 5e-06 (floor) |
| depth × width interaction | **+0.0827** | 0.03125 (six-seed floor) |

Read: wider residual streams help, deeper models hurt at this horizon, and the
depth penalty depends on width. Active-parameter count shows no association with
loss across a ×4.5 range.

### 2.2 The limit that matters: this is early training

Every number above is measured at 1,200 steps, which for an 80M-parameter model is
**2.46M tokens — about 0.03 tokens per parameter**. A compute-optimal budget is
roughly 20 tokens per parameter; even GPT-3-like training is ~1.7. The 10× horizon
arm trains 12,000 steps (24.6M tokens, ~0.31 tokens/parameter) and measures the
decay directly:

| quantity | 1,200 steps | 12,000 steps | decay |
|---|---|---|---|
| hidden size | −0.1843 | **−0.0645** (p = 0.001543, at floor) | 2.86× |
| depth | +0.0824 | **+0.0209** (p = 0.003086) | 3.94× |
| spread | 0.3018 | 0.1059 | 2.85× |

The signs survive and the depth effect is still ~19× its own seed noise, so this is
not "everything washes out." But the **winner changes** (Spearman 0.90 across the
8 candidates), the 10× arm has only 2 seeds, and an effect of 0.02 nats at a
realistic horizon is a much smaller claim than 0.08 at a 2.4M-token proxy. The
pre-registered rule, not the screen, decides the branch — and the branch it lands
on is "the ordering holds, the winner does not."

We therefore relabel the architecture phase **early-training architecture
screening**. It is a statement about relative loss after a fixed, small number of
optimizer steps at 78M parameters, not about converged architecture quality. The
literature predicts exactly the pattern we see: at convergence, prior work favours
deep-narrow over shallow-wide at fixed parameters (Tay et al. 2021; Petty et al.
2023), while width winning is consistent with early-training behaviour (Levine et
al. 2020).

### 2.3 Two further limits

**The "search" is a factorial ablation, not a search.** Eight candidates in a
crossed design is a well-controlled screen. No search algorithm was run against a
target-horizon objective, so the question "is a better architecture findable by
search?" is not answered. The next phase would have to run one.

**"Active parameters" is not a FLOP count here.** The model's forward computes
*every* expert densely and then gathers the top-k (`src/act/model/v0_moe.py`). For
one candidate, contracted FLOPs/token are 159M against 513M dense-runtime
FLOPs/token — a 3.2× gap. The v2 conclusion that active parameters do not explain
loss is therefore less surprising than it sounds: dense compute varies only 1.29×
across that zoo. The ledgers record both numbers; the prose should use the dense
one when talking about cost.

**The head axis is level-dependent and reading-dependent.** The head-paired design
holds width fixed and varies head count, which is free at a fixed hidden size
(attention parameters are `4·hidden²` however the heads divide it). At wide width
(H=896) more heads help: the pooled six-seed arm gives −0.0553 nats with 12/12
paired units negative, and the fresh-seed confirmation gives −0.0643 nats with
6/6 negative (exact pair-level p = 0.03125, its floor at six pairs). At narrow
width (H=512) the effect is +0.0084 and non-significant (5/7 signs). But the
"12 pairs" are two per seed across six seeds, so the honest *seed-level* test is
6/6, p = 0.03125 — not the 12-pair p = 4.9e-04 the pair-level test reports. The
defensible sentence is: the head effect is small (~0.02–0.06 nats, at most a third
of width), real only at wide width, and its significance moves with the unit of
analysis. This is the error the preregistration in §5 corrects.

---

## 3. The reproducibility method

The third contribution is not a result about language models. It is a way of
running a small research programme so that its claims can be checked by a stranger,
and it is the part of this repository that transfers to any future question.

### 3.1 Every number recomputes from its ledger

`scripts/verify_record.py` recomputes every load-bearing number in the findings and
the README from the committed ledgers. It currently checks **379 claims, and all
379 agree**. A claim that drifts from its record fails the suite. This is stronger
than "the code that produced the number is in the repo": it is "the number in the
prose is the number the ledger contains, at the stated precision."

### 3.2 Every record regenerates from its own documented command

`scripts/check_record_freshness.py` parses each arm's analysis command out of its
own `NOTES.md`, executes it against that arm's ledgers in a scratch tree, and diffs
the result against what is committed. `decision.md` must match byte-for-byte; it
currently does for **10/10 arms**, including the Monte-Carlo ones, whose draws are
seeded. A record that cannot be regenerated is a record that cannot be audited.

### 3.3 The suite pins the record, not just the code

The test suite is ~2,255 tests and runs in ~2.5 minutes on CPU. Roughly a third of
its effort recomputes recorded results from their per-seed ledgers and compares
them with the constants the report states. The tests are therefore a second,
independent path from ledger to claim.

### 3.4 Pre-register before the spend — where it holds, and where it does not

The later studies do this cleanly: the rule, the branch thresholds and the
acceptance criteria are committed *before* the seed block they judge (for example,
the section 5.72 pool term is registered in commit `65591ea`, before its first
null seed). The architecture phase does **not** meet that bar: its `NOTES.md`
files and ledgers were bulk-committed after the data existed, and the public
repository was created after the work, so its history cannot establish what was
written when. We say so rather than claiming otherwise. The method is a standard to
be met, and this project met it unevenly.

### 3.5 What the method is not

`verify_record.py` recomputes claims from the same ledgers and, for some
statistics, imports the same functions that produced the record. It catches
transcription drift, not statistical error. `check_record_freshness.py` proves
reproducibility, not validity. Neither is a substitute for independent replication
on new data. The method buys auditability; it does not buy truth.

---

### 3.6 What the method costs, and what it does not buy

The checks are cheap: `verify_record.py` runs in about a second,
`check_record_freshness.py` in under a minute, and the suite in ~2.5 minutes on
CPU. The expensive part is the *discipline*, not the tooling: every claim must be
written so that it can be recomputed, every arm must carry a command that
regenerates its record, and every rule must be committed before the run. That is a
tax on the pace of exploration, and this project paid it unevenly — the later
studies meet it, the architecture phase does not. The honest accounting is that
the method made the negative result credible and the architecture result
checkable, and it did not make either result larger.

Two failure modes are worth naming because this project hit both. First, a
verifier that recomputes from the same ledgers can be circular: it catches
transcription drift, not a wrong statistic. Second, a test that pins a recorded
constant can pass on the machine that wrote it and fail everywhere else; three
such tests failed on this project's first green-CI attempt, all for
platform-float reasons, and the fix was a stated relative tolerance rather than
bit-exact equality. Reproducibility is a property of the *record plus the
environment*, and the environment has to be pinned or the tolerance stated.

## 4. Threats to validity

- **Scale and data.** The largest models are ~100M parameters on TinyStories. The
  architecture screen trains 0.03–0.31 tokens/parameter. Nothing here is evidence
  about frontier capability or about converged architecture quality.
- **Seeds.** The headline architecture tests rest on 3–6 seeds. Several p-values
  sit at the design floor (six-seed sign tests floor at 0.031); the 12-pair head
  contrast is pseudo-replicated (2 pairs per seed). These are exploratory, not
  confirmatory, results.
- **Precision.** The 10× horizon rows are fp16 on T4; the 1,200-step record is
  fp32. The measured offset at the shared length is −0.0030 nats mean, small
  against the effects it carries, and primary contrasts are read within one
  precision.
- **Implementation.** In the V0 path, only expert grow/prune changes compute.
  `split_expert` is a grow with a new id, `merge_experts` deletes, `rewire_layer`
  edits a field the V0 block does not read, and `change_module` is ignored unless
  opted in. The "topology" that was actually searched is expert count.
- **One seed for the language-model proof.** The 20.9M-parameter TinyStories model
  reaches 1.6228 nats (perplexity 5.07) on one seed, at the final step, on ~7,190
  held-out tokens. It demonstrates the training path; it is not a capability
  result.

---

## 5. What would change our minds

The programme's own gate chain says what reopens it, and we agree with it:

1. **A genuinely new controller hypothesis**, pre-registered on fresh seeds with
   its own bar and its own outcome bands — not more seeds on the 9/12 contrast,
   which would be optional stopping against a bar already read.
2. **A real-token-budget architecture experiment.** The width/depth screen must be
   repeated at ≥2B tokens (≥25 tokens/parameter) with 3–6 seeds before any claim
   about architecture quality is made. This is the single experiment that would
   move the paper from "early-training screening" to "architecture finding." It
   needs a GPU budget this project did not have.
3. **A matched-initialization, seed-blocked analysis.** The adaptive and random
   arms must share an initialization per seed (the code now enforces this; see
   §6), and the primary test must be the seed-blocked exact permutation, with the
   pair-level test reported only as descriptive and a stated multiplicity
   correction.

The pre-registration for (2) and (3) is committed at
`docs/preregistration-architecture-horizon.md`, before any run.

---

## 6. Reproducing the headline numbers in five minutes

No GPU, no training, no downloads:

```bash
PYTHONPATH=src python scripts/reproduce_headline.py
```

This reads the committed ledgers, recomputes the three headline quantities — the
0.2462-nat matched spread, the −0.1843/+0.0824 attribution and its 10× decay, and
the 9/12 declared-scale negative — and exits non-zero if any of them has drifted.
The full record checks are:

```bash
PYTHONPATH=src python scripts/verify_record.py
PYTHONPATH=src python scripts/check_record_freshness.py --strict-rank
PYTHONPATH=src python -m pytest -q
```

The pairing fix referenced in §5 is a one-line change to the initialization
identity (`src/act/training/v0_session.py`): every arm now shares the random arm's
init seed, so an adaptive-vs-random per-seed delta measures the treatment rather
than initialization noise. A test pins the property so it cannot regress.

---

## 7. Conclusion

We set out to learn a language model's computational topology during pretraining
and did not. That is the headline, and it is the part of this work that is
established: a pre-registered, adequately powered negative result at a declared
scale, with the control audited and the audit's correction recorded rather than
buried. The pivot produced one real but narrow positive result — at 78M parameters
and a small token budget, residual-stream width helps and depth hurts — and the
10× horizon arm shows that result decaying by ~3× and changing its winner, which
is why we call it early-training screening and register, rather than run, the
experiment that would settle it.

The third thing this project produced is the method: a record in which every
load-bearing number recomputes from its ledger, every decision record regenerates
from its own command, and the rule is committed before the data. That method is
what makes the negative result worth reading. A negative result without it is an
anecdote; with it, it is a fact about a specific design at a specific scale, and a
reader can check it.

If there is one lesson to carry forward, it is that the *control* deserves as much
scrutiny as the treatment. The original factor map's passes were partly a candidate
pool, not a selection policy, and only an audit of the control found it. The
architecture screen's headline is partly an early-training artefact, and only a
longer-horizon arm found it. In both cases the finding was in the record; what was
missing was the comparison that would have made it visible sooner. Pre-registering
that comparison is the whole game.

## Appendix A: method details

**Model.** `V0MoECausalLM` is a decoder-only transformer with RMSNorm, rotary
position embeddings, tied input/output embeddings, and a mixture-of-experts
feed-forward. Each MoE layer holds 4–16 experts; the router selects the top-`k`
(typically 2) and softmax-weights them. The forward pass computes *every* expert
densely and then gathers the selected rows (`src/act/model/v0_moe.py`), so
"active parameters" is a routing statistic rather than a FLOP count — the ledgers
therefore record both contracted and dense-runtime FLOPs per token. Sequence
mixers are attention, a gated-delta-net recurrence, or a hybrid schedule.

**The genome and its mutations.** A run's architecture is an
`ArchitectureGenome`: per layer, the mixer type, expert count, expert ids and
width, active-expert count, and the residual input edges. The mutation operators
are `grow_expert`, `prune_expert`, `clone_expert`, `split_expert`,
`merge_experts`, `rewire_layer`, `change_module` and `toggle_layer`. In the V0
path only grow/prune change compute; the others are genome-level operations whose
effect the V0 block does not read unless explicitly opted in. This is the gap
between the framing and the implementation that the substrate audit found, and
it is why the paper says the searched space is expert count.

**The controller.** At each structural event the adaptive arm enumerates feasible
mutations, caps the candidate set (`probe_candidate_cap`, default 4), scores each
candidate by rebuilding from the current weights and measuring loss on held-out
probe batches, and applies the lowest-loss candidate. The random arm draws
uniformly over the same budget. The probe's search FLOPs are booked per candidate
and reported as a fraction of training FLOPs.

**Training.** AdamW with warmup and cosine decay, gradient clipping, batch 2 ×
context 1024 for the architecture arms and batch 2 × context 2048 for the declared
real-text block. Every run is seeded; the token stream, probe batches and
validation batches come from separate seeded generators so a resume is
bit-identical.

**Analysis.** The primary architecture test is a seed-blocked exact permutation
over the design's blocks (`blocked_permutation_test`); the crossed factorial uses
`crossed_contrast`; the declared-scale comparisons use an exact one-sided binomial
sign test with the bar fixed in advance. Pair-level tests are reported but, after
the head-axis error in §2.3, are descriptive only.

## Appendix B: related work

- **Width vs depth at fixed parameters.** Tay et al., *Scale Efficiently* (2021),
  and Petty et al. (2023) report that at convergence deep-narrow configurations
  are competitive with or better than shallow-wide ones at matched parameters.
  Our 1,200-step screen finds the opposite sign, and the 10× horizon arm shows
  that sign decaying toward the literature's regime. That is the central reason we
  label the result early-training.
- **Wide residual streams.** Levine et al. (2020) find width helps at short
  horizons; our width effect is consistent with that.
- **Attention heads.** Bhojanapalli et al. (2020) describe a low-rank head
  bottleneck; our level-dependent head effect (helpful at H=896, null at H=512) is
  consistent with it, though our head test is underpowered.
- **Mixture-of-experts and conditional computation.** The model here is a gated
  ensemble rather than a sparse-compute MoE: all experts run. That choice makes
  the architecture comparison cleaner (no routing-dependent FLOPs) but means the
  "active parameter" axis is notional, and it is why the paper reports dense
  runtime FLOPs.
- **Negative results and reproducibility.** The record discipline here is closest
  in spirit to registered reports and to artifact-evaluation tracks: the rule is
  committed before the run, the analysis is code, and the claim is recomputed from
  the ledger rather than transcribed.

## Appendix: provenance of every number in this paper

| number | source |
|---|---|
| 0.2462 nats, 0.0148 seed std, p ≤ 5e-06 | `artifacts/arch-zoo-100m-v2/ranked.json` |
| −0.1843 / +0.0824 / +0.0827 nats | `artifacts/arch-zoo-100m-v3-crossed/ranked.json` |
| −0.0645 / +0.0209 / 0.1059 nats at 12,000 steps | `artifacts/arch-zoo-100m-v3-crossed-horizon10x/ranked.json` |
| 9/12, mean −0.013136, p 0.072998 | `artifacts/study-summaries/real-text-declared-12.json` |
| 5/12, mean −0.002608, p 0.806152 | `artifacts/study-summaries/real-text-null-12.json` |
| `PASS_COST_ONLY_NO_DEMONSTRATED_EDGE`, 0.0951% cost | `artifacts/study-summaries/gate4-verdict.json` |
| 379/379 claims, 10/10 records | `scripts/verify_record.py`, `scripts/check_record_freshness.py` |
| 1.6228 nats / perplexity 5.07 | `artifacts/real-lm/report.json` |
| head effect −0.0553 nats (H=896, 12/12 pairs, 6 seeds) | `artifacts/arch-zoo-100m-v4-head-paired/ranked.json` |
| head effect −0.0643 nats (H=896, 6/6, fresh seeds) | `artifacts/arch-zoo-100m-v4-head-paired-confirm/ranked.json` |

Every row is recomputed by `scripts/reproduce_headline.py` and
`scripts/verify_record.py`.
