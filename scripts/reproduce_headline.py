#!/usr/bin/env python
"""Recompute the paper's headline numbers from the committed ledgers, in seconds.

This is the five-minute (in fact, few-second) CPU reproduction path promised by
``docs/PAPER.md`` section 6. It reads only committed JSON/JSONL under
``artifacts/``, recomputes the three load-bearing quantities through the same
library functions the records were built with, and exits non-zero if any has
drifted from the value the paper states.

It does **not** train anything and needs no GPU or network. It is deliberately
narrow: the full audit is ``scripts/verify_record.py`` (379 claims) and
``scripts/check_record_freshness.py`` (10/10 records regenerate). This script is
the one a reader runs first, to see the headline numbers move.

Usage::

    PYTHONPATH=src python scripts/reproduce_headline.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from act.search.architecture_eval import load_results  # noqa: E402
from act.search.architecture_report import effect_summary  # noqa: E402

ARTIFACTS = ROOT / "artifacts"

#: The paper's stated values, and the tolerance at which a drift is a failure.
#: Floats are compared at 1e-3 (the paper quotes 4 decimals); a real drift is
#: orders of magnitude larger.
TOL = 1e-3


def _ledgers(pattern: str) -> list:
    paths = sorted(glob.glob(str(ARTIFACTS / pattern)))
    if not paths:
        raise SystemExit(f"no ledgers matched {pattern!r} - run from the repo root")
    return load_results(paths)


def _check(name: str, computed: float, stated: float) -> bool:
    ok = abs(computed - stated) <= TOL
    mark = "ok  " if ok else "FAIL"
    print(f"  {mark} {name:<52} computed {computed:+.4f}  stated {stated:+.4f}")
    return ok


def main() -> int:
    print("Headline reproduction from committed ledgers (no training)\n")

    # 1. The matched architecture screen and its attribution.
    v2 = _ledgers("arch-zoo-100m-v2/*_seed*_results.jsonl")
    s2 = effect_summary(v2, 1200, [42, 43, 44], samples=20_000)
    v3 = _ledgers("arch-zoo-100m-v3-crossed/*_seed*_results.jsonl") + _ledgers(
        "arch-zoo-100m-v3-crossed-confirm/*_seed*_results.jsonl"
    )
    s3 = effect_summary(v3, 1200, [42, 43, 44, 45, 46, 47], samples=20_000)
    cc = s3["crossed_contrast"]["main"]

    print("1. Architecture screen (78M params, 1,200 steps, 2.4M tokens)")
    ok = [
        _check("v2 matched spread (nats)", s2["architecture_spread"], 0.2462),
        _check("v2 within-architecture seed std", s2["within_seed_std"], 0.0148),
        _check("v3 hidden-size effect (nats)", cc["hidden_size"]["nats"], -0.1843),
        _check("v3 depth effect (nats)", cc["depth"]["nats"], 0.0824),
        _check(
            "v3 depth x width interaction (nats)",
            cc["depth"]["interaction_nats"],
            0.0827,
        ),
    ]

    # 2. The 10x-horizon decay: the limit that makes this "early training".
    hz = _ledgers("arch-zoo-100m-v3-crossed-horizon10x/*12000*_results.jsonl")
    sh = effect_summary(hz, 12000, [42, 43], samples=20_000)
    cch = sh["crossed_contrast"]["main"]
    print("\n2. Same candidates at 10x the training (12,000 steps, 24.6M tokens)")
    ok += [
        _check("hidden-size effect (nats)", cch["hidden_size"]["nats"], -0.0645),
        _check("depth effect (nats)", cch["depth"]["nats"], 0.0209),
        _check("spread (nats)", sh["architecture_spread"], 0.1059),
    ]

    # 3. The declared-scale negative result.
    declared = json.loads(
        (ARTIFACTS / "study-summaries" / "real-text-declared-12.json").read_text()
    )
    null = json.loads(
        (ARTIFACTS / "study-summaries" / "real-text-null-12.json").read_text()
    )
    gate4 = json.loads(
        (ARTIFACTS / "study-summaries" / "gate4-verdict.json").read_text()
    )
    print("\n3. Declared-scale negative result (285M params, 12 seeds)")
    ok += [
        _check(
            "adaptive - random wins (of 12)",
            float(declared["primary"]["wins"]),
            9.0,
        ),
        _check(
            "adaptive - random mean delta (nats)",
            declared["primary"]["mean_delta"],
            -0.013136,
        ),
        _check("random - null wins (of 12)", float(null["primary"]["wins"]), 5.0),
        _check(
            "random - null mean delta (nats)",
            null["primary"]["mean_delta"],
            -0.002608,
        ),
        _check(
            "search FLOPs as % of training FLOPs",
            gate4["measured_cost_percent"],
            0.09514851524370752,
        ),
    ]
    verdict_ok = gate4["verdict"] == "PASS_COST_ONLY_NO_DEMONSTRATED_EDGE"
    print(
        f"  {'ok  ' if verdict_ok else 'FAIL'} {'declared verdict':<52} "
        f"{gate4['verdict']}"
    )
    ok.append(verdict_ok)

    if all(ok):
        print("\nAll headline numbers reproduce from the committed ledgers.")
        return 0
    print("\nDRIFT: at least one headline number no longer matches the record.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
