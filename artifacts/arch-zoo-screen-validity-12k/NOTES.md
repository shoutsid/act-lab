# arch-zoo-screen-validity-12k — Does a 400-Step Screen Rank the 12,000-Step Winner?

**Design:** `crossed`, factors `depth × hidden_size`, 2 levels each, 2 replicates
(8 candidates), total parameters matched to 78M ±5%, zoo seed 42 — **the
byte-identical candidate set of `arch-zoo-100m-v3-crossed-horizon10x`** — plan
`flat` at **400 steps**, seeds **42/43**, context 1024, batch 2, **fp16 autocast**,
on **Kaggle T4×2**, one sweep per device — via
`scripts/kaggle_queue.py --queue archzoo --archzoo-arm screen-validity-400`.

## Why this is worth 0.4 GPU-hours

The search programme's economics rest on a short screen: train every candidate
briefly, promote the survivors, and pay the long length only for a few. The phase has
measured that this is risky at the lengths it has tried:

- `arch-zoo-100m-v1` found its **400-step screen picked the wrong winner** at 1,200
  steps, which is why every later arm uses a `flat` plan for its headline (§3).
- `arch-zoo-100m-v3-crossed-horizon10x` found the 1,200 → 12,000 ordering reasonably
  stable (**Spearman 0.90**) but **the winner changed**, which is why its
  pre-registered rule, not its screen, decides the branch.

What has never been measured is the cheap end directly: **does a 400-step ranking
predict the 12,000-step ranking?** If it does, screening is valid at the horizon the
search actually trains for and the flat plans can be economised. If it does not, the
record has a measured reason to keep paying for flat arms, and any search that
screens at 400 steps is selecting on something other than the final ordering.

This arm is cheap because the long rows already exist: the horizon arm trained this
exact candidate set at 12,000 steps on these exact seeds under fp16, so only the
400-step side has to be bought.

## What is compared

| side | source | steps | precision | seeds |
|---|---|---|---|---|
| short | this arm | 400 | fp16 | 42/43 |
| long | `arch-zoo-100m-v3-crossed-horizon10x` | 12,000 | fp16 | 42/43 |

**Verified before launch:** the dry run emitted the same 8 candidates, in the same
order, with identical genomes and cost axes as the horizon arm (`experiment_id` alone
differs), and the stream check admitted the 2.8M tokens a 400-step run needs.

Both sides are the same 8 genome names from the same zoo seed, with the same context,
batch and token stream. The comparison is therefore **within one precision and one
candidate set**; nothing is pooled and no loss is compared across precisions. The
quantity is the **rank correlation of the 8 candidate means**, not a loss difference.

## Pre-registered decision rule (numeric)

Written before this arm's rows exist. Primary: exact Spearman rank correlation between
the 8 candidates' 400-step mean held-out loss and their 12,000-step mean held-out
loss, both over seeds 42/43, computed by `scripts/arch_zoo_analyze.py
--rank-against arch-zoo-100m-v3-crossed-horizon10x`. The exact null distribution is
the 8! = 40,320 relabellings of one ranking, so a p-value is computable, but the rule
is declared on the effect size and the p is reported beside it.

| outcome | condition | reading |
|---|---|---|
| **screen is valid** | Spearman >= 0.80 **and** the 400-step winner is the 12,000-step winner | a 400-step screen ranks the horizon ordering; the search may screen cheaply at this scale, and the phase's flat plans can be relaxed for future sweeps |
| **screen is directionally useful** | 0.50 <= Spearman < 0.80 | the screen carries signal but not the ordering; it may be used to discard clearly bad candidates, never to choose the winner |
| **screen is invalid** | Spearman < 0.50 | the 400-step ranking says little about the 12,000-step ranking; screening at this length selects on something else, and flat plans are the measured choice for headline readings |

Reported whatever the primary says: the winner at each length, top-3 overlap, the
per-candidate table, the exact permutation p (floor 2/40,320 = 4.96e-05), and the
spread at each length. The winner condition is part of "valid" because the search's
promotion decision is a winner decision; a high rho with a changed winner is exactly
the case the horizon arm already recorded at 1,200 → 12,000.

## Cost

8 candidates × 2 seeds × 400 steps = 16 runs. At the measured 400-step rate
(0.046 h/run), that is **0.74 GPU-hours of compute**, and **≈0.37 billed hours** in
one T4×2 session with one seed per card, plus startup. The token cost is
16 × 400 × 2 × 1024 = 13.1M tokens, well inside one epoch of the 40.0M-token stream.

## How to analyse it

```
PYTHONPATH=src python scripts/arch_zoo_analyze.py \
  --experiment-id arch-zoo-screen-validity-12k \
  --rank-against arch-zoo-100m-v3-crossed-horizon10x --write
```

The first half writes this arm's own record at 400 steps; `--rank-against` reads the
horizon arm's 12,000-step ledgers **beside** this arm, never pooled, and renders the
8-candidate comparison into `decision.md`. The reference directory must hold its
12,000-step ledgers, which it does in the committed record.

## Status

**Pre-registered 2026-11-17, before any run existed.** One session of two seeds, run
first by `scripts/run_registered_horizon_arms.sh` because it is the cheap test of the
launch path the head arm uses. The branch is read only when all 16 rows exist; a
partial arm is reported over the seeds that finished with the gap named.
