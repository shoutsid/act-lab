# Runbook

The single operational runbook for this repository. The long-form Kaggle
campaign runbook is `docs/T4_RUNBOOK.md`; it is the historical detail behind this
page and is not required to set up, verify or reproduce the results.

## 1. Setup

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

This pins the CUDA 12.6 PyTorch wheel (so Pascal cards such as the GTX 1070 get
`sm_61` kernels). It also installs the `nvidia-*` runtime wheels; a partial
install is the cause of the one environment failure this repo has seen:

```text
ImportError: libcusparseLt.so.0: cannot open shared object file
ImportError: libnvshmem_host.so.3: cannot open shared object file
```

If you see either, force the two runtime wheels rather than deleting `.venv`:

```bash
uv pip install --reinstall nvidia-cusparselt-cu12 nvidia-nvshmem-cu12
.venv/bin/python -c "import torch; print(torch.__version__)"
```

## 2. Verify (all fast, all CPU)

```bash
PYTHONPATH=src python scripts/verify_record.py                    # 379/379 claims
PYTHONPATH=src python scripts/check_record_freshness.py --strict-rank  # 10/10 records
PYTHONPATH=src python -m pytest -q                                # ~2,255 tests, ~2.5 min
```

`scripts/check_fresh_clone.py` runs the same checks inside a clone of `HEAD`; it
is the check to run after adding a test that reads run output, because the
working tree sees local scratch a fresh checkout does not.

## 3. Reproduce the paper's headline numbers

```bash
PYTHONPATH=src python scripts/reproduce_headline.py
```

This reads the committed ledgers and recomputes the 0.2462-nat matched spread,
the −0.1843/+0.0824 attribution and its 10× decay, and the 9/12 declared-scale
negative. It needs no GPU, no network and no training. The full paper is
`docs/PAPER.md`.

## 4. Run a training session

The dev shape is fast and CPU-capable:

```bash
PYTHONPATH=src python -m act.training.cli --steps 8
```

The topology gate:

```bash
PYTHONPATH=src python -m act.evolution.cli --seeds 1,2,3,42 --steps 48 --device cpu
```

The real-language model proof needs GitHub-hosted TinyStories and a GPU; see
`scripts/train_real_lm.py`.

## 5. Reading a result

- `artifacts/*/NOTES.md` is the pre-registration: what was asked before the data.
- `artifacts/*/decision.md` is generated from the ledgers — regenerate it, never
  edit it.
- `artifacts/study-summaries/*.json` is the machine-checked record.
- `docs/PAPER.md` is the distilled report; `docs/RESEARCH_REPORT.md` is the full
  historical record.

## 6. Artifact retention

`artifacts/` is mostly gitignored scratch (checkpoints, logs, kernel outputs).
The policy is in `docs/ARTIFACT_RETENTION.md`; in short, keep every committed
ledger and `study-summaries/*.json`, and treat everything else as regenerable
scratch. Run `PYTHONPATH=src python scripts/artifact_retention.py` for a dry-run
report of what is large and uncommitted.

## 7. License

Apache-2.0. See `LICENSE`.
