# Pre-registration: the architecture-horizon experiment (Gate 5 candidate)

**Status: registered, not run.** This document fixes the rule, the seeds, the
analysis and the decision branches *before* any run exists, so the reading cannot
be chosen after the numbers land. It is the pre-registration promised by
`docs/PAPER.md` section 5. No compute has been spent against it; the project's
remaining GPU quota does not cover it, and that is recorded rather than papered
over.

## Why this experiment exists

The architecture screen in `docs/PAPER.md` section 2 is measured at **2.4M tokens
for an 80M-parameter model — about 0.03 tokens per parameter**. The 10× horizon arm
reaches 0.31 tokens/parameter and already shows the effect decaying by ~3× and the
winning architecture changing. A compute-optimal budget is ~20 tokens/parameter.
Until the screen is repeated near that regime, the architecture result is a
statement about early training, not about architecture quality.

This experiment is the single run that would move the claim. It is registered here
so that when a budget exists, the decision is mechanical.

## The question

At a fixed total-parameter budget, does the width/depth ordering measured at 1,200
steps hold at a realistic token budget, and does the winning architecture survive?

## Design

| field | value |
|---|---|
| candidates | the **byte-identical 8-candidate crossed set** of `arch-zoo-100m-v3-crossed` (verified by `--dry-run` before launch) |
| total parameters | matched to 78M ±5% |
| context / batch | 1024 / 2 |
| steps | **100,000** (≈205M tokens per run, ≈2.6 tokens/parameter) |
| seeds | **6**, fresh (never used in screening or confirmation): 60–65 |
| plan | `flat` — every candidate at the final length on every seed; no successive halving |
| precision | fp16 on T4×2, with the fp32 1,200-step anchor re-measured on the same seeds for the precision offset |
| cost | 8 candidates × 6 seeds × 100,000 steps; projected from the measured 10× arm at ~0.5 s/step/run on T4×2 |

If the full 100,000 steps is not affordable in one campaign, the fallback is
**25,000 steps (≈51M tokens, ≈0.65 tokens/parameter) at 6 seeds**, and the result
is quoted with that length. No intermediate length may be reported as if it were
the registered one.

## Primary analysis (fixed before the run)

1. **Seed-blocked exact permutation test** on the 8 candidates × 6 seeds
   (`blocked_permutation_test`), primary statistic = values, not ranks.
2. **Crossed contrast** (`crossed_contrast`) for the `depth` and `hidden_size`
   main effects and their interaction, on the 6 seed blocks.
3. **Pair-level contrasts are descriptive only.** The `paired_contrast_test` result
   is printed beside the seed-blocked test and may not be cited as the primary p.
   This is the correction of the head-axis error in `docs/PAPER.md` section 2.3,
   where 12 pairs from 6 seeds were read as 12 independent units.
4. **Multiplicity.** Three primary quantities (two main effects, one interaction)
   are tested; the Holm–Bonferroni correction at family-wise α = 0.05 is applied
   and the corrected values are what the branches below read.

## Pre-registered branches

| branch | condition | reading |
|---|---|---|
| **A. ordering holds, winner holds** | depth main effect > 0 and width < 0, both Holm-corrected p < 0.05, and the 1,200-step winner is still top-1 | the screen is a valid proxy at this horizon; the early-training label can be dropped for this family |
| **B. ordering holds, winner changes** | signs and significance as A, but the winner differs | the ranking transfers, the selection does not; a search must screen at the target length, not a proxy |
| **C. ordering decays below the bar** | either main effect fails the Holm-corrected bar | the 1,200-step attribution is horizon-limited; `docs/PAPER.md` section 2 is amended to say so and no architecture-quality claim is made |
| **D. ordering reverses** | either sign flips and is significant | the early-training reading was wrong in direction; the record is amended, not overwritten |

The branch is read by `scripts/arch_zoo_analyze.py` with the registered rule flags,
not by prose.

## Matched initialization (the pairing fix)

Every arm in this experiment shares the random arm's initialization identity. The
code change that enforces this is in `src/act/training/v0_session.py`
(`arm_seed = config.seed * 10 + 1` for every mode). Before this change the adaptive
arm used offset 2, so every earlier adaptive-vs-random per-seed delta carried an
initialization difference on top of the treatment. `tests/test_v0_session.py`
pins the property so it cannot regress.

## What this experiment does not do

- It does not test a *search algorithm*; it is still a factorial screen. A search
  run against the target-horizon objective is a separate registration.
- It does not test the original topology hypothesis; that axis is closed at the
  declared scale (`docs/PAPER.md` section 1).
- It does not license a capability claim at any scale.
