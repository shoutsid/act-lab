# Artifact retention policy

`artifacts/` is the experimental record, but only a small part of it is
*evidence*. The rest is scratch: checkpoints, kernel logs, token caches and
per-run working directories. The directory has reached ~104 GB locally while the
committed repository is ~14 MB, and nothing said which files were which.

This policy makes the distinction explicit and gives a script that reports what
is large and uncommitted.

## Durable (committed, never delete)

- `artifacts/study-summaries/*.json` — the machine-checked records every claim
  recomputes from.
- `artifacts/*/NOTES.md` — each arm's pre-registration.
- `artifacts/*/decision.md` — the generated decision, regenerable but committed.
- `artifacts/*/ranked.json`, `search_cost.json`, `matching_report.json`,
  `distance_matrix.json`, `zoo_definition.json` — the arm's analysis inputs.
- `artifacts/*/*_seed*_results.jsonl` — the per-seed ledgers.
- `artifacts/real-lm/report.json`, `artifacts/code-lm/report-match-*.json` —
  the language-model and code-model records.
- `artifacts/ARCH_SEARCH_FINDINGS.md`, `artifacts/*/FINDINGS.md`,
  `artifacts/*/analysis.md`, `artifacts/*/SCREENING_AUDIT.md` — the narrative
  records beside each arm.

These are the files `scripts/verify_record.py` and
`scripts/check_record_freshness.py` read. If one is missing, the checks fail
loudly, which is the intended behaviour.

## Scratch (gitignored, regenerable, safe to delete)

- `artifacts/**/checkpoint-*.pt`, `*.pt`, `*.safetensors` — model checkpoints.
- `artifacts/**/*.log`, `*.out`, driver and watcher logs.
- `artifacts/**/kernel/`, `**/dataset/`, `**/hf/`, `**/corpus/`,
  `**/humaneval/` — downloaded or generated corpora and kernel scratch.
- `artifacts/**/*.npy`, `*.jsonl` that are not `*_seed*_results.jsonl` — token
  caches and per-run dumps.
- `artifacts/v0-sessions/`, `artifacts/real-lm/checkpoints/`,
  `artifacts/code-lm/checkpoints/` — session trees.

## Reporting

```bash
PYTHONPATH=src python scripts/artifact_retention.py            # report only
PYTHONPATH=src python scripts/artifact_retention.py --delete   # delete scratch
```

The report lists each top-level artifact directory, its size, and how much of it
is uncommitted scratch. `--delete` removes only the scratch patterns above and
refuses to touch anything tracked by git; it is a dry run unless `--delete` is
passed explicitly.
