# arch-zoo-100m-v4-head-paired-horizon12k — Does the Free Head Lever Survive 10× the Training?

**Design:** `head-paired`, depth **fixed at 10**, `hidden_size` 512 × 896,
`attention_heads` 8 × 16, 4 base configurations (8 candidates), total parameters
matched to 78M ±5%, plan `flat` at **12,000 steps**, seeds **54/55/56/57**, context
1024, batch 2, **fp16 autocast**, on **Kaggle T4×2**, two sweeps per session — via
`scripts/kaggle_queue.py --queue archzoo --archzoo-arm head-horizon12k`.

## The question, and the two numbers it joins

`arch-zoo-100m-v4-head-paired` and its confirmation established a **level-dependent**
head effect at 1,200 steps on six seeds:

| view at 1,200 steps | value |
|---|---|
| paired head contrast at `hidden_size=896` | **−0.0553 nats**, 12 negative / 0 positive, exact p = 4.88e-04 (its 12-unit floor) |
| paired head contrast at `hidden_size=512` | +0.0084 nats, p = 0.373, 5 negative / 7 positive |
| factorial `hidden_size` on the pooled six seeds | −0.1617 nats, Monte-Carlo p = 5e-06 (procedure floor) |

So the lever is width, and head count is worth something only at wide width. The
question this arm asks is the one no arm has asked of the head axis: **does that
−0.0553 nats survive 10× the training?**

It is not a formality, because the phase has now measured what happens to the other
two levers at this length. On the byte-identical crossed design,
`arch-zoo-100m-v3-crossed-horizon10x` measured:

| quantity | 1,200 steps | 12,000 steps |
|---|---|---|
| depth main effect (deep − shallow) | +0.0842 | **+0.0209** (p = 0.003086, floor 0.001543) |
| width main effect (H896 − H512) | −0.1928 | **−0.0645** (p = 0.001543, at floor) |
| spread | 0.3085 | 0.1059 |

2.91× over the 3.32 doublings from 1,200 to 12,000 is **1.38× per doubling**. Applied
to the head effect, the point prediction is −0.0553 / 1.38³·³² ≈ **−0.019 nats** at
12,000. That is the number the arm is built to measure rather than assume, and the
rule below does not depend on it.

Why it matters for the search: v4's reading was "add heads at wide width, they cost
nothing". If that effect is an early-training artifact it should be withdrawn from the
search programme before the search spends mutations on it. If it survives, it is the
phase's only architecture lever that is genuinely free at fixed parameters, and the
recommendation carries a length with it.

## Design integrity

The candidate set is the **byte-identical** `arch-zoo-100m-v4-head-paired` set: same
4 base configurations, same 8 genomes, same total and active parameters within each
pair, verified by `--dry-run` into a scratch artifacts root before launch (the two
`zoo_definition.json` files differ in `experiment_id` alone). Seeds 54–57 are fresh:
42–44 are v1/v2/v3, 45–47 the crossed confirmation, 48–50 the head-paired parent, and
51–53 its confirmation. Nothing in this phase has seen 54–57.

**Verified before launch:** the dry run emitted the same 8 candidates, in the same
order, with identical genomes and cost axes as `arch-zoo-100m-v4-head-paired`
(`experiment_id` alone differs), and the stream check admitted the 26.6M tokens a
12,000-step run needs against the 40.0M-token stream.

Only the training length and the host differ from the parent arm. Precision is fp16,
the same as the other horizon arm, and the primary contrast is read **within one
precision**: every 12,000-step row is compared to another 12,000-step row, so no
cross-precision comparison enters the branch. The 1,200-step fp16 anchor is not
retrained here; the parent's 1,200-step rows are fp32 and are read *beside* this arm
as the decay reference, never pooled with it.

Four seeds, not three, because the quota arithmetic makes the fourth free: a T4×2
session bills by the hour, a seed takes 8 runs × 0.524 h = 4.19 h, and two seeds run
in parallel on the two cards. Two sessions carry four seeds for the same **8.4 billed
hours** that three seeds would cost in two sessions, with the third seed leaving one
card idle. Eight H=896 units also lower the exact floor from 2/2⁶ to 2/2⁸.

## Pre-registered decision rule (numeric)

Written before any of this arm's rows exist. The primary is the **paired level split
at `hidden_size=896`**: 2 pairs × 4 seeds = **8 within-pair differences**, each the
difference between candidates that differ in nothing but head count. Exact sign
permutation, two-sided, floor **2/2⁸ = 0.0078**.

| outcome | condition | reading |
|---|---|---|
| **head effect persists at wide width** | mean difference < 0 and exact p < 0.05 | the 1,200-step level split is horizon-stable to 10×; "add heads at wide width, they cost nothing" stands at this scale and the search may mutate the free axis with `hidden_size` |
| **head effect reverses at wide width** | mean difference >= 0 and exact p < 0.05 | the 1,200-step sign was early-training dynamics; the search recommendation is **withdrawn** and the record is amended, not overwritten |
| **head effect washes out by 12,000** | exact p >= 0.05, either sign | the head axis is horizon-limited at wide width; no head mutation is recommended, and the free lever is a 1,200-step phenomenon only |

The floor is a property of eight units, so the resolution is stated rather than
discovered: **only 8 of 8 differences in one direction clear 0.05** (p = 0.0078). A
7-of-8 split is 0.070 and lands on "washes out". That is deliberately a strict test:
the 1,200-step evidence was 12 of 12, and an effect that flips even one pair at 10×
should not carry a recommendation into the search.

Secondary readings, reported whatever the primary says:

- **The paired level split at `hidden_size=512`** (8 units, same floor), so the level
  dependence is measured at both levels rather than inferred from the wide one.
- **The pooled head contrast** over 16 units, exact (2¹⁶ = 65,536 sign vectors are
  enumerable), as the average effect with its own floor. If the levels disagree in
  sign the pooled number is an average of opposite effects, and the split is what says
  so.
- **The factorial view** on `hidden_size × attention_heads`, four seed blocks: the
  width main effect at 12,000 (sign, nats, p) as a fourth replication of §2c, and the
  interaction. With four seeds the seed-blocked interaction floor is 2/2⁴ = 0.125, so
  the interaction is descriptive only and is reported as such.
- **Per-pair effects**, so one pair driving the contrast is visible rather than
  averaged away.
- **The loss reading**: the rule re-read over held-out loss, final training loss and
  the trajectory average, as the other arms in this phase do. An effect present on
  training loss and absent on held-out loss did not generalise, and that is reported
  beside the branch rather than left for a reader to find.
- **Measured throughput per pair**, because "free" is a cost claim: attention
  parameters are `4 * hidden²` however the width is divided, but more heads means more
  kernel launches. The parent arm's ledgers record `measured_tokens_per_s`; this arm
  reports it per pair rather than assuming the wall clock is identical.
- **Ordering and decay**: Spearman between the 8 candidates' 12,000-step means and the
  parent's 1,200-step means on the same 8 architectures, and the head effect's
  per-doubling decay set beside the horizon arm's 1.38×.

Preconditions: all four seeds complete at 12,000 (8 rows each). A seed that stops
mid-sweep is dropped and named by the analyzer, and the floor follows the unit count
(3 seeds: 6 units, 0.031; 2 seeds: 4 units, 0.125 — **no branch can be reached**).
The branch is read only from a complete arm.

## Cost

32 runs × 0.524 h = **16.77 GPU-hours of compute**, measured from the horizon arm's
own `by_stage.12000` rows (8.383 h for 16 runs), not assumed. On T4×2 that is two
sessions of 4.19 h, **≈8.4 billed hours** because Kaggle bills the session, not each
card. The screen-validity arm beside this one costs ≈0.4 h, so the pair spends
**≈8.8 of the 10.79 GPU-hours** left in the week that refreshes 2026-11-21, leaving
~2 h of margin.

The arm is registered under the horizon phase's 15 GPU-hour cap, not the
architecture-search phase's closed 10–20 cap; the horizon phase has spent 9.22 h on
the crossed arm, and this arm carries it to 26.0 h, which is an overrun of that cap
and is declared here rather than discovered in a cost table afterwards. The case for
spending it anyway: the head axis is the only live architecture lead, its 1,200-step
effect sits at a floor on 12 units, and the alternative use of the remaining week is
nothing — the quota expires on 2026-11-21.

## How to analyse it

```
PYTHONPATH=src python scripts/arch_zoo_analyze.py \
  --experiment-id arch-zoo-100m-v4-head-paired-horizon12k \
  --samples 200000 --write
```

That command writes `decision.md` and `ranked.json` from this arm's ledgers. The
paired level split and the factorial view are both printed; the branch is read from
the H=896 row against the table above. `--head-rule` is **not** passed: that rule was
declared for the confirmation arm's six-seed interaction test, whose branch depends on
a seed-blocked p at 2/2⁶, and applying it here would label a question this design did
not pre-register. The quantities this arm's rule needs are in the standard paired
split, recomputed by `scripts/verify_record.py`.

The analysis path is the parent arm's, already validated end to end on a synthetic
design with planted effects (12 units recovered at the exact floor); the only change
here is the length and the seed count. So a failure when the real numbers arrive is a
result about the design rather than about the tooling.

## Status

**Pre-registered 2026-11-17, before any run existed.** Launch is two sessions of two
seeds on the same kernel (`--seeds 54,55`, then `--seeds 56,57`); the driver merges the
second session's ledgers into the same experiment directory. The branch is read only
when all 32 rows exist. The chain is `scripts/run_registered_horizon_arms.sh`, which
runs the screen arm first and refuses the head arm's hours if that launch path fails.
