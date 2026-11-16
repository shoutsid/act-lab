# Section 5.70 — the declared-shape real-text block (registered before any seed)

## Why this block exists

The declared Gate-4 block finished on 2026-10-31 with
`PASS_COST_ONLY_NO_DEMONSTRATED_EDGE` (exit 2): the cost criterion passed and the harm
guard cleared, but adaptive won **6/12** and the loss-blind control **7/12** against their
own churn arms, so no quality edge was demonstrated and nothing downstream was authorized.
That block trained on **synthetic tokens**, and its losses sat on the uniform-vocabulary
floor where the arm difference is `~1e-4` — §10.2 says so explicitly.

The only real-text evidence is at **development fidelity**: §5.40 (`null - adaptive`
`-0.1355` nats, 12/12) and §5.66 (`-0.1262`, 12/12) both favor doing nothing, on the
deployed rebuild treatment. §10.3 names the gap that leaves: *declared-scale real-text
behavior*. Nobody has measured the adaptive-versus-random edge at the declared
285M total / 134M active shape on the real TinyStories stream. That is the one question
the free GPU week can buy, and this block buys it.

## The question

At the declared shape, on real text, does the adaptive controller beat matched random
churn on final held-out loss? This is Gate 4's withheld **quality premise**, moved from
the synthetic substrate to the real one at the same shape and token budget.

## Design

| | |
|---|---|
| **Seeds** | **15036-15047** (twelve, the next block after 15024-15035), both arms in one session per seed |
| **Arms** | `adaptive` (`probe_loss` policy, the campaign's `PRIMARY_POLICY`) and `random`; paired within seed, same initialization identity, same data schedule, matched three-event budget at steps 1500/3000/4500 |
| **Shape** | declared: 285M total / 134M active parameters, batch 2 x context 2048, 6000 steps = **24,576,000 tokens per arm**, fp16 on one T4 x2 |
| **Stream** | the published real stream `sid123123234/act-lab-tinystories-tokens` (`tokens.npy` + `val-tokens.npy`); validation loss on the held-out stream |
| **Treatment** | §5.47 rebuild pair on every arm: `preserve_router_on_rebuild=True`, `new_expert_initialization="clone"` |
| **Venue** | Kaggle GPU, three waves of four seeds (`act-realtext-a/b/c`), ~6.5 h each against the platform's 12 h session limit |
| **Primary** | paired sign test, `adaptive < random` on final loss, **10 of 12** bar; exact one-sided p `79/4096 = 0.019287` |
| **Secondary** | mean `adaptive - random` (negative favors adaptive) and the paired SD, reported beside the primary |

## Declared predictions and branches

**Prediction.** The negative replicates: **adaptive wins at most 3 of 12**. It follows from
§5.40 and §5.66 (dev-fidelity real text favored null 12/12 twice) and from the synthetic
declared block's 6/12, which is the same direction at the same shape.

| branch | reading | consequence |
|---|---|---|
| **A: adaptive wins >= 10/12** | the edge survives at declared scale on real text | Gate 4's quality premise is supported at this fidelity; the next registered step is the pool term (a declared real-text null arm), not Gate 5 |
| **B: adaptive wins <= 2/12** | the dev-fidelity negative replicates at declared scale | the real-text declared arm closes; no Gate 5, no further spend on this axis |
| **C: 3-9 wins** | not demonstrated | reported as inconclusive, same withholding as the synthetic block; no downstream authorization |

Branch C is the one the synthetic block already landed in (6/12), so a second C would be
consistent rather than surprising; it would not be evidence for the controller.

## The vocabulary mismatch, recorded before the first pair (2026-11-08)

The declared config's vocabulary is **32,768**, while the published stream's ids span
**0-8,191** (the stream was built with the 8,192-token BPE the real-LM leg trained).
`WindowSampler` accepts the stream - every id is inside the vocabulary - but the upper
24,576 embedding rows never receive a gradient. That is a capacity the data cannot use,
and it is identical for both arms, so it cannot produce the paired contrast; what it
does mean is that the absolute losses here are **not** comparable to the real-LM
report's 8,192-vocab model, and the block is the declared *shape* on real tokens rather
than the real-LM model's shape. Rebuilding the stream at 32,768 is impossible with this
tokenizer, and shrinking the model's vocabulary would change the declared parameter
count and void the registration. It is run as declared and read for the sign and the
paired delta, not for its absolute loss.

## The caveat this block carries

The committed stream is **~40M tokens** against **24.576M per arm**, so twelve seeds share
it: each seed draws its own random windows, but the seeds are not twelve independent text
samples. This is the declared **shape** on real text, not a text-generalisation claim, and
the record says so. Building twelve disjoint 24.576M-token shards from the 1.8 GB corpus
would remove the caveat and is the next block's data work if branch A fires; it was not
worth leaving this week's GPU hours idle for.

## Cost

Twelve pairs at the campaign's measured **1.63 h/pair** is **19.6 h**, plus three kernel
starts and model builds (**<= 0.75 h**): **~20.3 GPU-hours**, inside the 30 h week. Zero
TPU-hours and zero local experiment compute; the local steps are pytest, staging and the
statistics over the fetched rows.

**Why not TPU.** The port path's declared-shape container still dies on
`Authentication required to call the Kaggle API` (2026-10-05, zero seeds published), and
its registered dtype is fp32, which cannot be paired with this block's fp16 arms without
making dtype a confound. The TPU week stays unused until that defect is fixed for a study
that needs it.

## Run provenance: wave c exists as two versions (2026-11-09)

Wave c was pushed at 03:37Z when a slot freed and **again at 03:48Z** when the
watcher was restarted; the restart had no memory of the accepted version. Kaggle
accepted version 2 while version 1 was `RUNNING`, so the platform may have run the
same four seeds twice. The CLI exposes only the latest version and has no cancel, so
the record takes the fetched rows from version 2 and prices the duplicate at up to
**~6.3 GPU-hours** (worst case, taking the block to ~25-27 h of the 30 h week). The
watcher now refuses to push when a c version already exists. The duplicate cannot
change the paired contrast: same seeds, same revision, same data.

## The reading (2026-11-09)

All twelve pairs fetched from one revision (`8fe7bbf`), both arms, three events on the
registered steps. Adaptive won **9 of 12**, no ties: mean `adaptive - random`
**`-0.013136`** nats, paired SD **`0.022574`**, exact one-sided p **`0.072998`** against
the 10-of-12 bar. That is branch **C - not demonstrated**: inconclusive, the same
withholding as the synthetic block, no downstream authorization.

| wave | seeds | adaptive wins | mean delta (nats) |
|---|---|---|---|
| a | 15036-15039 | 4/4 | `-0.028009` |
| b | 15040-15043 | 4/4 | `-0.020431` |
| c | 15044-15047 | 1/4 | `+0.009032` |

The registration predicted the dev-fidelity negative would replicate - adaptive at most
3 of 12 - and the reading misses that prediction in direction: 9 of 12 is the other side.
It does not clear the bar, and `0.073` is above a conventional one-sided `0.05` as well, so
the miss is not a win. The three losses are seeds 15044 (`+0.032837`), 15045
(`+0.009266`) and 15046 (`+0.014782`); all three are in wave c. That split is descriptive
and unregistered - four seeds cannot separate a session effect from noise - but with the
duplicate c version in the provenance the block should not be read as twelve exchangeable
pairs.

Cost: **19.405 h** measured (1.468-1.784 h per pair), against the ~20.3 h registration;
with the duplicate c version priced at up to ~6.3 h, worst case **~25.7 h** of the 30 h
week. The writer is `scripts/summarize_real_text_declared.py`, which refuses a partial
block and recomputes every statistic from the fetched rows.

## What this does not do

It does not measure the pool term (`random - null`) at declared scale: that needs its own
twelve null seeds, a second GPU week. It does not reopen the closed width programme. It
does not settle text beyond TinyStories. It does not authorize Gate 5.

## Evidence this block will leave

- per-seed rows: `artifacts/real-text-declared/kernel/<wave>/seed-<n>.json`
  (`final_loss`, `validation_loss`, FLOPs, mutations, architecture hash, wall time);
- the fetched summary and log in the same tree;
- the reading: `artifacts/study-summaries/real-text-declared-12.json`, written 2026-11-09
  after all twelve pairs were fetched, with the sign test and the mean computed from the rows;
- the report section 5.70 and the status entry, added with the result.

Runner/pusher: `scripts/push_real_text_declared.py`. Registration pins:
`tests/test_real_text_declared.py`.

---

## Section 5.72 - the declared-scale pool term (registered 2026-11-15, before the first row)

### Why this block exists

Section 5.70 measured `adaptive - random` at the declared shape and landed in branch **C**:
**9 of 12**, mean **`-0.013136`** nats, exact one-sided p **`0.072998`** against the 10-of-12
bar, so the controller's edge was **not demonstrated**. It did not measure the other half of
the decomposition:

    adaptive - null = (adaptive - random) + (random - null).

Without `random - null`, the 9-of-12 cannot be attributed. It is consistent with a controller
that helps, and equally with mutation-in-general helping while the controller adds nothing -
the second reading is exactly what the dev-fidelity null arm found (**0 of 12** for mutation
against doing nothing, mean `+0.037768`). This block buys the missing term at the same seeds,
same shape, same stream, same initialization identity and same data schedule.

### The question

At the declared shape, on real text, does matched random churn beat doing nothing?
`random - null`, paired within seed; **negative favors mutation**, positive favors null.

### Design

| | |
|---|---|
| **Seeds** | **15036-15047** (the twelve §5.70 seeds), one `null` arm each |
| **Null arm** | no probe, no mutation, no rebuild; `search_flops == 0`, `mutation_count == 0` |
| **Random rows** | reused from §5.70, not re-run: `artifacts/real-text-declared/kernel/*/seed-*.json` |
| **Pairing** | `V0SessionConfig` forces `arms=("null",)` to run alone, but the null arm shares the random arm's identity by construction: `arm_seed = seed * 10 + 1` for both, and the training stream is `seed ^ 0x5EED` for both, through the same `WindowSampler` and the same declared config |
| **Shape** | declared 285M total / 134M active, batch 2 x context 2048, 6000 steps = **24,576,000 tokens**, fp16 on one T4 x2 |
| **Stream** | `sid123123234/act-lab-tinystories-tokens` (`tokens.npy` + `val-tokens.npy`) |
| **Treatment** | §5.47 rebuild pair carried on every arm (`preserve_router_on_rebuild=True`, `new_expert_initialization="clone"`); inert for a null arm, recorded anyway |
| **Venue** | Kaggle GPU, three waves of four seeds (`act-realtext-null-a/b/c`), same scheduling split as §5.70 |
| **Primary** | paired sign test, `random < null` on final loss, **10 of 12** bar; exact one-sided p **`79/4096 = 0.019287`** |
| **Secondary** | mean `random - null` (negative favors mutation), paired SD, and the same contrast for `adaptive - null` as descriptive context |

### Declared prediction and outcomes

**Prediction, fixed before the first row.** The pool term does **not** clear the bar: random
wins **at most 5 of 12**. It follows from the dev null arm's 0/12 and from the width pilot's
positive pool term (`+0.037768`, mutation worse); the declared random arm's three blind events
are a small dose against the same null trajectory.

| outcome | reading | consequence |
|---|---|---|
| **1: random wins >= 10/12** | mutation itself pays at declared scale | §5.70's 9/12 cannot be attributed to the controller alone: the matched random control also beats doing nothing. Gate 4's quality premise stays withheld; nothing downstream follows. |
| **2: random wins <= 2/12** | mutation itself does not pay at declared scale | §5.70's 9/12 is the controller's edge over a control that is no better than doing nothing - a mechanism reading, not a demonstration. It is still short of its 10/12 bar; no Gate 5. |
| **3: 3-9 wins** | the pool term is indeterminate | report both terms side by side; no mechanism claim; Gate 4 stays withheld. |

This is a **decomposition, not a gate**. No outcome clears §5.70's branch C, authorizes Gate
5, or reopens the closed width programme. The 10/12 bar is the campaign's own, not a new one.

### Cost and storage

Twelve single-arm seeds at §5.70's measured **1.47-1.78 h per seed** (the paired block's wall
was per arm because both arms trained concurrently) is **~19-20 GPU-hours**, inside the fresh
30 h week. Three kernel starts and model builds add <= 0.75 h. **No checkpoints are published**
and no dataset is restored: the rows are small JSON files in the kernel output, so the block
adds nothing to the private-dataset storage wall. Zero TPU-hours and zero local experiment
compute; the local steps are pytest, staging and the statistics over the fetched rows.

### Provenance

The null rows will name the code revision the kernel mounted. The reader refuses a partial
block and refuses rows from more than one revision. The §5.70 random rows are read from the
committed tree and must all carry `8fe7bbf`; the null rows must all carry one revision of their
own. The summary is `artifacts/study-summaries/real-text-null-12.json`.

### What this does not do

It does not re-run §5.70, measure a new adaptive arm, or add a second text sample: the twelve
seeds share the same ~40.04M-token stream, and the declared vocabulary still exceeds the
stream's id range, exactly as §5.70 records. It does not settle text beyond TinyStories and it
does not authorize Gate 5.

### Evidence this block will leave

- per-seed rows: `artifacts/real-text-null/kernel/<wave>/seed-<n>.json`;
- the fetched summary and log in the same tree;
- the reading: `artifacts/study-summaries/real-text-null-12.json`, written only after all
twelve rows are fetched, with every statistic recomputed from the rows;
- the report section and the status entry, added with the reading.

Runner/pusher: `scripts/push_real_text_null.py`; reader:
`scripts/summarize_real_text_null.py`. Registration pins: `tests/test_real_text_null.py`.

## The reading (2026-11-16)

All twelve null rows trained and fetched from one revision **`825e8e9e244b`**, no failures, walls
**1.506-1.659 h** per seed, **19.179 GPU-hours** against the registered ~19-20. Every built-in check
is true: twelve seeds, one null revision, null-only arms, zero search FLOPs, zero mutations, three
events on the registered steps, and `final_loss == validation_loss`.

`random - null` won **5 of 12** (losses 7, no ties), mean **`-0.002608`** nats, paired SD
**`0.015549`**, exact one-sided p **`0.806152`**. That is registered **outcome 3 - indeterminate**:
the pool term is indistinguishable from zero in both mean and sign, so §5.70's 9/12 cannot be
attributed to the controller alone, and mutation in general is not shown to pay either. The declared
prediction ("random at most 5 of 12") was hit exactly at its boundary; the outcome bands put 5 in
the 3-9 interval, so the reading does not become a mechanism result.

| term | wins | mean (nats) | SD | exact p |
|---|---|---|---|---|
| `adaptive - random` (§5.70) | 9/12 | `-0.013136` | `0.022574` | `0.072998` |
| `random - null` (§5.72) | 5/12 | `-0.002608` | `0.015549` | `0.806152` |
| `adaptive - null` (sum) | 9/12 | `-0.015744` | `0.022182` | `0.072998` |

The reading is written to `artifacts/study-summaries/real-text-null-12.json`. It does not clear
§5.70's branch C, authorize Gate 5, or reopen the width programme.
