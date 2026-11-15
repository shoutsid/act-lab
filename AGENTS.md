# ACT research workspace

Adaptive Computational Topology: a PyTorch research repo where computational
topology is learned during pretraining rather than fixed in advance.

**This is a Python-only repository.** It was rewritten on 2026-09-19: the
TypeScript console scaffold (Vite, pglite, PWA plugins, `server/`, `public/`)
was removed as unmaintained. This file used to be that app's build contract —
`npm run dev`, `vite.config.ts`, `.grok/skills/` — none of which exists here.
If you are looking for that, it is in git history, not in the working tree.

## Read first

The record is the deliverable, so the documentation is load-bearing:

| where | what it holds |
|---|---|
| `README.md` | what the project is, the map of the other documents, and the commands that reproduce its claims |
| `docs/IMPLEMENTATION_STATUS.md` | the current state, what was fixed and why, environment notes |
| `docs/RESEARCH_REPORT.md` | the study-by-study findings |
| `docs/T4_RUNBOOK.md` | the operational runbook for Kaggle sessions |
| `docs/complete_implementation_plan.md` | the plan of record, cited as "plan section N" |
| `artifacts/ARCH_SEARCH_FINDINGS.md` | the architecture-search phase's findings and open items |
| `artifacts/<arm>/NOTES.md` | each experiment's pre-registration, cost, and how to analyse it |

An arm is a directory under `artifacts/` with its own pre-registered rule and a
`decision.md` read from its ledgers. Prefer reading the arm's `NOTES.md` over its
`decision.md`: the NOTES say what was asked before the data existed.

## Running it

```bash
uv sync --extra dev
PYTHONPATH=src python -m pytest -q                  # the suite (parallel by default)
PYTHONPATH=src python -m compileall -q src/act tests
```

Heavy things — training, sweeps, Kaggle kernels — are launched by scripts under
`scripts/`, never by importing a module and hoping. Read the script's `--help`
before running it, and read its docstring before reading its flags: several of
these scripts are research instruments whose defaults spend GPU hours.

## Verifying a change

Nothing here is "done" because it looks right. Four checks, all fast:

```bash
PYTHONPATH=src python scripts/verify_record.py                    # claims vs ledgers
PYTHONPATH=src python scripts/check_record_freshness.py --strict-rank   # records regenerate
PYTHONPATH=src python scripts/build_notebooks.py --check          # notebooks match the builder
PYTHONPATH=src python -m pytest -q
```

Those four run in the working tree, which is the one place where local scratch
under `artifacts/` is visible - so they can all be green here and red for a
reader. `scripts/check_fresh_clone.py` runs the same four inside a clone of
HEAD, which is the only way to see the difference; it is the check to run after
adding a test that reads run output:

```bash
PYTHONPATH=src python scripts/check_fresh_clone.py                # all four, in a fresh clone
PYTHONPATH=src python scripts/check_fresh_clone.py --only pytest --keep
```

`verify_record.py` recomputes every load-bearing number in the findings and the
README from the ledgers they were computed from. `check_record_freshness.py`
parses each arm's own runbook out of its `NOTES.md`, executes it against that
arm's ledgers in a scratch tree, and diffs the result against what is committed.
Both fail loudly rather than silently drifting, so run them after editing an
analysis, a findings document, or a `NOTES.md`.

## Conventions this repo actually enforces

These are not style preferences; each one exists because its violation shipped.

- **A number is a claim only if it recomputes.** State where it came from, at the
  precision the document states it, and let `verify_record.py` re-derive it.
- **A committed record must regenerate byte-for-byte from its own documented
  command.** If the runbook and the record disagree, decide which is wrong.
- **A documented command must run.** Commands presented as working are expected to
  work in this environment; one comment naming `--dry-run` when the check ran at
  every launch, and a `--list` that raised, were both treated as defects.
- **Never cite what has no artifact.** `tests/test_report_artifact_links.py`
  enforces that every study id named in the report resolves to a committed summary.
- **Pre-register before the spend.** The rule, the branch thresholds and the
  acceptance criteria are written into the arm's `NOTES.md` before the run, and
  never edited afterwards except to record what happened.
- **Do not pool measurements that differ in precision or in configuration.**
  `--also` refuses to pool rows recorded under different precisions, and a
  two-length arm is ranked per length rather than across them, because the
  headline would otherwise be the length gap.

## Workspace notes

- `artifacts/*` is gitignored except for named exceptions, and inside an
  arch-zoo arm only named files are durable: `NOTES.md`, `decision.md`,
  `ranked.json`, `search_cost.json`, `matching_report.json`,
  `distance_matrix.json`, `zoo_definition.json`, and the per-seed ledgers.
  Progress logs and checkpoint trees are scratch even when they sit in an arm's
  directory, so do not read them as evidence or commit them as records.
- A new arm should not need a `.gitignore` edit before its evidence is
  committable — the arm glob is written per family rather than per experiment for
  that reason. If your new arm's files are not showing up in `git status`, that
  is the likely cause, not something to work around.
- Local GPU is a GTX 1070 (`sm_61`, fp32 only in practice); Kaggle T4x2 is the
  fp16 path. A comparison whose effect size is near the measured fp16
  differential must stay fp32 — that rule chose a local run over a faster one.
- `scripts/*.py` is a mixture of registered instruments and exploratory scratch.
  Before relying on one, check what references it: an unreferenced script's
  behaviour is nobody's contract.

## Commit messages

No tool, vendor, or model attribution. Do not add "Generated with ...",
`Co-Authored-By` lines naming a tool or vendor, or similar trailers to any
commit message. This includes Codebuff and any other AI coding tool. A commit
message ends with its own last line.
