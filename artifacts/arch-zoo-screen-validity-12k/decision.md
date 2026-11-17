# Architecture Zoo Decision

**ARCHITECTURE EFFECT ESTABLISHED - spread 0.8093 nats, blocked permutation (monte-carlo) p=8e-05.**

Next step: Proceed to evolutionary architecture search (arch-evo-100m-v1), and confirm the finalists on seeds never used in screening first so the selection coupling is removed. The crossed factorial attributes it to `hidden_size` (-0.3983 nats, p=0.001543), with `depth` real but smaller; spend the search budget there. This design measured one training length. The spread does fall with training - 2.22x over 400 -> 1200 steps on a matched design, 1.65x per doubling - but seed noise falls with it, so the ordering and the signal-to-noise did not move over that range. Quote any effect size with its length, and confirm the ordering holds at the horizon the search actually trains for.

## Ranked at 400 steps (mean held-out validation loss)

| Rank | Architecture | Mean val loss | Runs |
|---|---|---|---|
| 1 | `xlohi_D5_H896_E4_A4_W1536` | 3.4780 | 2 |
| 2 | `xlohi_D5_H896_E16_A2_W384` | 3.4795 | 2 |
| 3 | `xhihi_D14_H896_E8_A6_W128` | 3.5823 | 2 |
| 4 | `xhihi_D14_H896_E4_A2_W288` | 3.5896 | 2 |
| 5 | `xlolo_D5_H512_E12_A2_W1152` | 3.6847 | 2 |
| 6 | `xlolo_D5_H512_E16_A6_W832` | 3.7544 | 2 |
| 7 | `xhilo_D14_H512_E4_A4_W1024` | 3.9963 | 2 |
| 8 | `xhilo_D14_H512_E16_A2_W256` | 4.2873 | 2 |

## Evidence

- Architecture spread (best to worst): 0.8093 nats
- Mean within-architecture seed std: 0.0376 nats (descriptive; a range over architectures is not a test statistic)
- Spread in seed-noise units: 21.51
- Seed-matched test (blocked permutation (monte-carlo)): p=8e-05 over 2 blocks x 8 architectures; design floor 2.48e-05, procedure resolution 5e-06
- Unpaired one-way ANOVA (unpaired): F=61.96 on (7, 8) df, p=0.0000

## Spread against training length (common architecture set)

| Steps | Architectures | Spread | Seed std | Spread in seed-noise units | Best |
|---|---|---|---|---|---|
| 400 | 8 | 0.8093 | 0.0376 | 21.51 | `xlohi_D5_H896_E4_A4_W1536` |

## Rank agreement against another experiment's ledgers

`arch-zoo-100m-v3-crossed-horizon10x` read beside this arm (never pooled): 400 -> 12000 steps over 8 architectures, Spearman **+0.929**; winner preserved: **yes**; top-3 overlap: **2 of 3**.

- exact rank-permutation p: 0.0022321 over 40,320 permutations (two-sided floor 4.96e-05)
- best at 400: `xlohi_D5_H896_E4_A4_W1536`
- best at 12000: `xlohi_D5_H896_E4_A4_W1536`
- spread 0.8093 -> 0.1059 nats

| Candidate | 400 loss | 12000 loss | rank | rank |
|---|---|---|---|---|
| `xhihi_D14_H896_E4_A2_W288` | 3.5896 | 1.6503 | 4 | 3 |
| `xhihi_D14_H896_E8_A6_W128` | 3.5823 | 1.6579 | 3 | 4 |
| `xhilo_D14_H512_E16_A2_W256` | 4.2873 | 1.7067 | 8 | 7 |
| `xhilo_D14_H512_E4_A4_W1024` | 3.9963 | 1.7216 | 7 | 8 |
| `xlohi_D5_H896_E16_A2_W384` | 3.4795 | 1.6416 | 2 | 2 |
| `xlohi_D5_H896_E4_A4_W1536` | 3.4780 | 1.6158 | 1 | 1 |
| `xlolo_D5_H512_E12_A2_W1152` | 3.6847 | 1.7014 | 5 | 6 |
| `xlolo_D5_H512_E16_A6_W832` | 3.7544 | 1.6941 | 6 | 5 |

## Which axis moves with loss (exploratory)

| Axis | Spearman | p | Range | Ratio |
|---|---|---|---|---|
| total parameters | -0.548 | 0.1710 | 77.6M .. 81.3M | 1.05x |
| active parameters | -0.381 | 0.3599 | 21.3M .. 78.5M | 3.69x |
| active / total parameters | -0.311 | 0.4576 | 0.265 .. 1 | 3.77x |
| contracted FLOPs/token | -0.095 | 0.8401 | 159M .. 584M | 3.67x |
| dense-runtime FLOPs/token | +0.024 | 0.9768 | 497M .. 642M | 1.29x |
| measured throughput | +0.024 | 0.9768 | 9.38k .. 16k | 1.71x |
| depth | +0.436 | 0.2000 | 5 .. 14 | 2.80x |
| hidden size | -0.873 | 0.0714 | 512 .. 896 | 1.75x |
| attention heads | -0.873 | 0.0714 | 8 .. 14 | 1.75x |
| expert count | +0.275 | 0.4375 | 4 .. 16 | 4.00x |
| active experts | -0.077 | 1.0000 | 2 .. 6 | 3.00x |
| expert width | -0.190 | 0.6646 | 128 .. 1.54k | 12.00x |

*12 axes tested uncorrected; treat any single marginal p-value as a hypothesis, not a result. Exact p-values are enumerated over n! arrangements and are not comparable to a chi-square test.*

**Confounding structure.** Among 12 spread axes, `hidden size` tracks loss most strongly, but it moves with `attention heads` (+1.00) at |rho| >= 0.7, so this set cannot separate them.

## Structural genes fitted together

Standardised least squares over 8 architectures: R2 = 0.869, model p = 0.00045 against a permutation null (20000 draws). Coefficients are nats per standard deviation of that gene, holding the others fixed.

| Gene | beta | p | Range |
|---|---|---|---|
| hidden_size | -0.669 | 0.1067 | 512 .. 896 |
| depth | +0.593 | 0.1718 | 5 .. 14 |
| expert_count | +0.237 | 0.6385 | 4 .. 16 |
| attention_heads | — | — | identical to `hidden_size` (rho=+1.0000), so it carries no separate information |

*Coefficients are standardised and each p-value is two-sided against a permutation null, but predictors are collinear by construction here, so a coefficient surviving the model does not mean the underlying lever is identified. Use a designed set to separate them.*

A gene can be significant alone and not here, or the reverse. Neither table is a lever ranking: the only design that ranks levers is one that varies them independently by construction.

## Crossed factorial: which gene is doing the work

`depth` x `hidden_size`, both at two levels, every cell populated on every one of its 2 seeds. Unlike the marginal associations above, each main effect here is an average over both levels of the other gene, so the two are separable even when the zoo correlates them.

| depth \ hidden_size | 512 | 896 |
|---|---|---|
| **depth=5** | 3.7195 | 3.4787 |
| **depth=14** | 4.1418 | 3.5860 |

| Gene | Main effect | p | Method | Assignments | Procedure floor |
|---|---|---|---|---|---|
| `depth` | +0.2648 nats | 0.001543 | exact | 1296 | **at floor** — 0.001543 |
| `hidden_size` | -0.3983 nats | 0.001543 | exact | 1296 | **at floor** — 0.001543 |

Both main effects sit on their procedure floor — the observed re-splitting was matched only by its own mirror, so the exact test over this design's 1296-assignment null cannot report anything smaller. Such a p-value says *this separation is the largest the design can express*, not how significant the effect would be at a larger size.

The effect *size* is the interpretable quantity here (`main effect` in nats, and its step-equivalent below); the p-value is bounded by the design rather than by the evidence.

- `depth` main effect by level of the other gene: 512: +0.4223, 896: +0.1072
- `hidden_size` main effect by level of the other gene: 5: -0.2408, 14: -0.5558

Interaction: +0.3150 nats.

| test | null | p |
|---|---|---|
| re-split within blocks | no main effect *and* no interaction (conservative) | 0.1204 |
| seed-blocked sign | seeds exchangeable, symmetric contrasts | 0.5 (procedure floor 0.5) |
| paired t (reference) | normal contrasts | 0.06201 |

The seed-blocked test is **at its floor**: 0.5 is the most extreme p 2 seeds can express, so every seed agreeing is the strongest that test can say. Resolving the interaction further needs more seeds, not a different test; each extra seed costs ~1.1 GPU-hours.

Per-seed interaction: +0.2843, +0.3458 — every seed agrees on the sign, which is what the seed-blocked test measures.

The re-split test assumes no main effect either, so it is conservative for the interaction alone and a large value there does not rule an interaction out; the seed-blocked test is the better-calibrated one and its floor is 2/2^seeds. Treat a consistent sign across every seed with a large re-split p as a lead that more seeds would settle, not as evidence against.

## Seed-matched contrast against the best architecture

| Candidate | Mean delta | Paired seeds |
|---|---|---|
| `xlohi_D5_H896_E16_A2_W384` | +0.0015 | [42, 43] |
| `xhihi_D14_H896_E8_A6_W128` | +0.1043 | [42, 43] |
| `xhihi_D14_H896_E4_A2_W288` | +0.1117 | [42, 43] |
| `xlolo_D5_H512_E12_A2_W1152` | +0.2067 | [42, 43] |
| `xlolo_D5_H512_E16_A6_W832` | +0.2764 | [42, 43] |
| `xhilo_D14_H512_E4_A4_W1024` | +0.5184 | [42, 43] |
| `xhilo_D14_H512_E16_A2_W256` | +0.8093 | [42, 43] |

## Seeds per architecture

```json
{
  "xlolo_D5_H512_E12_A2_W1152": [
    42,
    43
  ],
  "xlolo_D5_H512_E16_A6_W832": [
    42,
    43
  ],
  "xlohi_D5_H896_E16_A2_W384": [
    42,
    43
  ],
  "xlohi_D5_H896_E4_A4_W1536": [
    42,
    43
  ],
  "xhilo_D14_H512_E16_A2_W256": [
    42,
    43
  ],
  "xhilo_D14_H512_E4_A4_W1024": [
    42,
    43
  ],
  "xhihi_D14_H896_E4_A2_W288": [
    42,
    43
  ],
  "xhihi_D14_H896_E8_A6_W128": [
    42,
    43
  ]
}
```
