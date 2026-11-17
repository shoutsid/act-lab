# What this programme established, and what it did not

**A cross-study synthesis, 2026-11-17.** This document joins the findings that are
already recorded and machine-checked elsewhere; it introduces no new number. Every
figure below is recomputed from its ledger by `scripts/verify_record.py`, and the
per-arm evidence lives where the README says it does.

## 1. The original hypothesis is not established

ACT asked whether a language model's computational topology can be **learned during
pretraining** rather than fixed in advance. The answer the record supports is no, at
the scale and under the controls this project could afford:

| test | result | where |
|---|---|---|
| random topology churn vs a fixed model | no reliable improvement on real text | report §5 series; `artifacts/real-text-declared/` |
| adaptive selector vs random churn | **9 of 12** paired seeds favour adaptive, mean `−0.013136` nats, exact one-sided p = **0.072998** against a 10-of-12 bar | report §5.70 |
| random churn vs doing nothing | **5 of 12**, mean `−0.002608` nats, p = **0.806152** | report §5.72 |
| Gate 4 quality premise | `PASS_COST_ONLY_NO_DEMONSTRATED_EDGE`; Gate 4 withheld | `artifacts/study-summaries/gate4-verdict.json` |

The decomposition is the honest summary: `adaptive − null` = `adaptive − random` +
`random − null` = `−0.013136` + `−0.002608` = `−0.015744`, with 9 of 12 pairs and a
p of 0.073. Both terms are in the predicted direction for the adaptive selector and
neither clears its bar; the pool term is statistically indistinguishable from zero.
There is no mechanism claim to make, and the record does not make one.

## 2. Architecture does matter — narrowly, and with a measured decay

The programme's pivot was to a question the evidence can answer: at a matched
parameter budget, does architecture materially change training efficiency? At 78M
parameters and 1,200 steps (2.4M tokens) it does:

| quantity | value |
|---|---|
| spread across 8 matched candidates | **0.2462 nats**, against 0.0148 nats of seed noise |
| seed-matched exact test | p <= 5e-06 |
| residual-stream width (H896 − H512) | **−0.1836 nats** |
| depth (D14 − D5) | **+0.0783 nats**, i.e. shallow beats deep |
| depth × width interaction | **+0.0827 nats** |
| active-parameter count | no association across a ×4.5 range |

Two qualifications matter more than the headline. First, the levers are not
independent: the depth penalty depends on width, which is why a search has to mutate
them jointly. Second, the effect sizes are **length-specific**. At 10× the training
(12,000 steps, 24.6M tokens) on a byte-identical candidate set:

| quantity | 1,200 steps | 12,000 steps | decay |
|---|---|---|---|
| depth | +0.0842 | **+0.0209** (p = 0.003086) | 4.03× |
| width | −0.1928 | **−0.0645** (p = 0.001543, at floor) | 2.99× |
| spread | 0.3085 | 0.1059 | 2.91× ≈ 1.38× per doubling |

The signs survive and the depth effect is still **18.9× its own seed noise**, so this
is not "everything washes out". But an effect of 0.02 nats at a realistic horizon is
a much smaller claim than 0.08 at a 2.4M-token proxy, and the ordering is only
qualifiedly stable: Spearman 0.90 with the **winner changing**. That is why the
pre-registered rule, not the screen, decides the branch.

The head axis is the one part of this attribution that is **level-dependent and
reading-dependent**. At wide width (H=896) more heads help by −0.0553 nats with all
12 paired units negative; at narrow width (H=512) the effect is +0.0084 and
non-significant. On the pooled six seeds the interaction resolves in favour of the
level dependence under held-out and final-training loss, but the trajectory average
lands on "the three-seed agreement was seed luck", and the pooled head contrast is
p = 0.0115 against a declared 0.01. The defensible sentence is: **the head effect is
small (~0.02 nats, at most a third of width) and its significance moves with the loss
read**, which is why the search recommendation rests on the level split rather than on
that p-value.

## 3. The code-model result is real and small

The distillation campaign completed under a matched budget and data: both students
trained on the same 46.08M tokens over the same 15.36M teacher-labelled tokens, from
the same seed, differing only in objective.

| role | bits/byte | HumanEval pass@1 |
|---|---|---|
| Llama 1.3B teacher | 0.6380 | 0.000 |
| GPTBigCode 164M baseline | 0.5372 | 0.006 |
| V0MoE distilled student (166.4M total / 81.5M active) | 0.9496 | 0.000 |
| V0MoE cross-entropy control (same budget) | 1.0338 | 0.000 |

Distillation beats the matched cross-entropy control by **+0.0842 bits/byte**
(95% CI +0.0827 to +0.0857; 2,459 of 2,518 windows). That is a clean, well-controlled
objective result. It is also **not a capability result**: both students are far behind
the much smaller dense baseline, and HumanEval pass@1 is at or near zero for every
student row. The gain is in fitting the teacher's distribution, not in learning to
code.

## 4. What is worthy here

1. **A controlled negative result on adaptive topology.** The original hypothesis was
   not confirmed, and the record says so rather than reframing it. The declared-shape
   real-text block is the strongest form: 9 of 12, p = 0.073, Gate 4 withheld, and the
   pool term separately measured as indistinguishable from zero.
2. **A horizon-stable architecture attribution at 78M.** Width is the lever, depth is
   second and shallow wins, the two interact, active parameters do not explain loss,
   and the effects survive 10× training with measured decay. The effect sizes are
   small, but they are real, replicated on fresh seeds, and bounded by exact tests
   with printed floors.
3. **A matched objective comparison for a code model.** Distillation's +0.0842 bpb
   over cross-entropy at identical budget is the kind of result that is easy to get
   wrong and hard to get clean; here the arms are identical except for the objective,
   and the interval is tight.
4. **The record machinery itself.** Pre-registration before spend, exact permutation
   tests with their floors printed beside every p, refusal to pool different
   precisions or configurations, byte-for-byte record regeneration, and a verifier
   that recomputes every load-bearing number. This is the part of the repository that
   transfers to any future question, and it is why the negative results are credible.

## 5. What is not worthy, and should not be claimed

- **No capability claim.** The largest models are ~100M parameters on TinyStories; the
  code students score at or near zero on HumanEval. Nothing here is evidence about
  frontier capability, and the README says so.
- **No scaling law.** The decay is measured over 400 → 12,000 steps at one scale. The
  1.38×-per-doubling rate is a description of this range, not a law, and the horizon
  arm's own spread is the only point at 10×.
- **No learned topology.** Mutation and selection did not produce a reliable edge at
  the declared scale; the architecture result is about fixed structure, not about
  topology being learned.
- **No search win over the manual finalists.** The architecture search found the same
  levers the factorial arms identified; it did not demonstrate that search beats a
  well-chosen manual design at this budget.

## 6. The live questions, and what they cost

| question | why it is live | cost |
|---|---|---|
| Does the head effect survive 12,000 steps? | the only free architecture lever, measured at a floor on 12 units at 1,200 steps | **≈8.4 billed h** (registered: `arch-zoo-100m-v4-head-paired-horizon12k`) |
| Does a 400-step screen rank the 12,000-step winner? | **Answered: yes.** The 400-step ranking preserved the 12,000-step winner; the arm's `decision.md` carries the correlation and its exact permutation p. | `artifacts/arch-zoo-screen-validity-12k/` |
| Does width's advantage hold at a larger scale? | every result here is 78M/12k at most; the width-control design is the gate for going further | a new budget, not a remainder |
| Does the real-text 9/12 replicate? | it is short of its bar and the third wave disagrees with the first two | optional stopping against a bar already read; the report does not recommend it |

The screen arm has landed; the head arm is the remaining spend in the week
(10.79 GPU-hours, refreshing 2026-11-21). Both were registered before their runs
existed.

## 7. Threats to validity

- **Scale and data.** TinyStories, 78M parameters, 12,000 steps. The findings are
  relative effects at these scales, not absolute capability.
- **Precision.** The horizon rows are fp16 on T4; the 1,200-step record is fp32. The
  measured offset at the shared length is −0.0030 nats mean (range −0.0257 to
  +0.0104), small against the effects it carries, and the primary horizon contrasts
  are read within one precision.
- **Screening bias.** Several early arms promoted candidates on short runs. The v1
  finalists were confirmed on fresh seeds to remove the selection coupling; the
  remaining arms are flat designs.
- **Multiple readings.** Where a rule moves with the loss field, the record prints the
  movement and names the pre-registered reading rather than choosing after the fact.
  The head axis is the clearest case.

## 8. Bottom line

The programme did not establish its founding hypothesis, and it now says so with a
pre-registered, adequately powered negative result rather than a narrative. What it
did establish is narrower and defensible: at 78M parameters and a realistic horizon,
architecture matters through residual-stream width and depth, the effects are small
and decay predictably, active parameters do not explain them, and a matched
distillation objective beats cross-entropy by a measurable margin without producing a
capable code model. The most valuable output is the method — a record in which every
number recomputes and every branch was written before the data existed.
