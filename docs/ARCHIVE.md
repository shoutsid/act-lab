# Archive: the live surface and the historical record

The repository accumulated 569 commits, ~20k lines of library code, ~43k lines of
study scripts and ~21k lines of documentation. That surface is too large to read.
This file names the small part that is **live** and marks the rest as **archive**:
kept because the record's tests and freshness checks read it, not because it is
maintained as a product.

## Live surface

| role | file |
|---|---|
| report | `docs/PAPER.md` |
| runbook | `docs/RUNBOOK.md` |
| model | `src/act/model/v0_moe.py` (`V0MoECausalLM`) |
| trainer | `src/act/training/v0_session.py` (`run_v0_session`) |
| evaluation / analysis | `src/act/search/architecture_eval.py`, `src/act/search/architecture_report.py` |
| five-minute reproduction | `scripts/reproduce_headline.py` |
| record checks | `scripts/verify_record.py`, `scripts/check_record_freshness.py` |
| retention | `docs/ARTIFACT_RETENTION.md`, `scripts/artifact_retention.py` |

Everything a reader needs is reachable from those twelve entries.

## Archive (kept for the record, not maintained as a front door)

- **Historical reports and logs.** `docs/RESEARCH_REPORT.md` (the full study
  narrative), `docs/IMPLEMENTATION_STATUS.md` (the append-only log),
  `docs/complete_implementation_plan.md` (the plan as written), `docs/SYNTHESIS.md`
  (the cross-study synthesis), `docs/T4_RUNBOOK.md` (the long-form Kaggle runbook),
  `docs/width-control-design.md`, `docs/handoff-sharding-design.md`,
  `docs/training-throughput.md`.
- **Study scripts.** `scripts/*_study.py`, `scripts/*_sweep.py`, the `push_*.py`
  and TPU/Kaggle drivers, and the per-arm runbooks under `artifacts/*/NOTES.md`.
  They produced the record; they are not the interface.
- **The evolutionary / importance / ops / width modules** in `src/act/`. They back
  the closed topology axis and the historical studies. The live path in the table
  above does not need them; the record's tests do.
- **Notebooks.** Generated, not hand-maintained; rebuild with
  `scripts/build_notebooks.py`.

## Why the archive is not deleted

The project's value is the record, and the record is machine-checked: 379 claims
recompute from ledgers, 10/10 decision records regenerate byte-for-byte, and 2,255
tests pin the results. Deleting the historical documents or modules would break
the checks that make the negative result credible. The cut here is a **front-door
cut**: one paper, one runbook, one live path, and an explicit archive, rather than
a destructive rewrite of the evidence.

If the archive is ever physically moved (e.g. under `archive/`), update
`tests/test_doc_index.py` and the tests that read `docs/RESEARCH_REPORT.md` in the
same commit; the record's cross-references are enforced.
