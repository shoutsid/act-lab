"""Section 5.72's recorded result: the declared-scale pool term.

Section 5.70 measured ``adaptive - random`` at the declared 285M/134M shape on
the real TinyStories stream and landed in branch C, 9 of 12. This block trained
the twelve matching null arms so the decomposition closes:

    adaptive - null = (adaptive - random) + (random - null).

The pool term read 5 of 12, mean -0.002608 nats, p 0.806152: registered outcome
3, indeterminate. These tests read the committed summary rather than transcribing
it, and recompute every statistic the report quotes from the summary's own rows.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "artifacts" / "study-summaries" / "real-text-null-12.json"
NOTES = ROOT / "artifacts" / "real-text-declared" / "NOTES.md"


def _record() -> dict:
    return json.loads(SUMMARY.read_text())


def test_the_summary_is_the_registered_block_and_revisions() -> None:
    summary = _record()
    assert summary["report_section"] == "5.72"
    assert summary["kind"] == "real-text-declared-5.72"
    assert summary["code_revision"] == "825e8e9e244bf39fbb58d2e9405892175c4efcf4"
    assert summary["edge_code_revision"] == "8fe7bbff1b3f1e10e08260e6c434e43a21085a83"
    assert summary["seeds"] == list(range(15036, 15048))
    assert [row["seed"] for row in summary["per_seed"]] == summary["seeds"]
    assert summary["declared"]["shape"] == "285M total / 134M active"
    assert summary["declared"]["tokens_per_arm"] == 24_576_000
    assert summary["declared_bar_wins"] == 10
    assert summary["alpha"] == 0.05


def test_every_null_row_books_no_search_and_no_mutation() -> None:
    rows = _record()["per_seed"]
    assert len(rows) == 12
    for row in rows:
        assert math.isfinite(row["null_loss"])
        assert math.isfinite(row["random_loss"])
        assert math.isfinite(row["adaptive_loss"])
        assert row["null_mutations"] == 0
        assert row["null_search_flops"] == 0
        assert row["random_mutations"] == 3
        assert row["null_wall_seconds"] > 0
        assert row["pool_delta"] == pytest.approx(
            row["random_loss"] - row["null_loss"], abs=1e-12
        )
        assert row["value_delta"] == pytest.approx(
            row["adaptive_loss"] - row["null_loss"], abs=1e-12
        )


def test_the_reading_is_five_of_twelve_and_outcome_three() -> None:
    summary = _record()
    rows = summary["per_seed"]
    deltas = [row["pool_delta"] for row in rows]
    wins = sum(delta < 0 for delta in deltas)
    ties = sum(delta == 0 for delta in deltas)
    assert (wins, len(deltas) - wins - ties, ties) == (5, 7, 0)
    primary = summary["primary"]
    assert primary["term"] == "random - null"
    assert primary["wins"] == wins
    assert primary["pairs"] == len(deltas)
    assert primary["ties"] == ties
    assert primary["bar"] == 10
    assert primary["passes"] is False
    assert primary["outcome"] == "3"
    assert primary["reading"] == "the pool term is indeterminate"
    # The exact one-sided tail at >= 5 wins, which is the number the report quotes.
    p_at_five = sum(math.comb(12, k) for k in range(5, 13)) / 2**12
    assert p_at_five == 0.80615234375
    assert primary["binomial_p"] == pytest.approx(p_at_five)


def test_the_quoted_mean_and_spread_recompute_from_the_rows() -> None:
    summary = _record()
    deltas = [row["pool_delta"] for row in summary["per_seed"]]
    assert statistics.mean(deltas) == pytest.approx(-0.002608, abs=1e-6)
    assert statistics.stdev(deltas) == pytest.approx(0.015549, abs=1e-6)
    assert summary["primary"]["mean_delta"] == pytest.approx(statistics.mean(deltas))
    assert summary["primary"]["sample_sd"] == pytest.approx(statistics.stdev(deltas))
    assert summary["primary"]["min_delta"] == pytest.approx(min(deltas))
    assert summary["primary"]["max_delta"] == pytest.approx(max(deltas))
    assert [row["seed"] for row in summary["per_seed"] if row["pool_delta"] < 0] == [
        15037,
        15038,
        15040,
        15043,
        15044,
    ]


def test_the_decomposition_identity_holds_on_every_row_and_in_the_means() -> None:
    summary = _record()
    rows = summary["per_seed"]
    for row in rows:
        edge = row["adaptive_loss"] - row["random_loss"]
        assert row["value_delta"] == pytest.approx(edge + row["pool_delta"], abs=1e-12)
    edge = summary["decomposition"]["edge_term"]
    pool = summary["decomposition"]["pool_term"]
    value = summary["decomposition"]["value_term"]
    assert edge["term"] == "adaptive - random"
    assert edge["wins"] == 9
    assert edge["mean_delta"] == pytest.approx(-0.013136, abs=1e-6)
    assert pool["term"] == "random - null"
    assert pool["mean_delta"] == pytest.approx(-0.002608, abs=1e-6)
    assert value["term"] == "adaptive - null"
    assert value["wins"] == 9
    assert value["mean_delta"] == pytest.approx(-0.015744, abs=1e-6)
    assert value["mean_delta"] == pytest.approx(
        edge["mean_delta"] + pool["mean_delta"], abs=1e-12
    )


def test_the_builder_checks_are_all_satisfied() -> None:
    checks = _record()["built_in_checks"]
    assert checks, "the reader recorded no built-in checks"
    assert all(checks.values()), checks
    assert checks["all_twelve_seeds_present"] is True
    assert checks["one_null_code_revision"] is True
    assert checks["one_edge_code_revision"] is True
    assert checks["null_books_no_search_flops"] is True
    assert checks["null_books_no_mutations"] is True
    assert checks["three_events_on_the_registered_steps"] is True
    assert checks["final_loss_is_the_held_out_validation_loss"] is True


def test_the_measured_cost_is_the_block_total() -> None:
    summary = _record()
    hours = summary["observed"]["null_wall_hours"]
    assert hours[0] == pytest.approx(1.506, abs=1e-3)
    assert hours[1] == pytest.approx(1.659, abs=1e-3)
    total = sum(row["null_wall_seconds"] for row in summary["per_seed"]) / 3600
    assert total == pytest.approx(19.179, abs=1e-3)
    assert hours[2] == pytest.approx(total)
    assert summary["observed"]["null_parameters"] == [285_336_576, 285_336_576]
    assert summary["observed"]["null_active_parameters"] == [134_341_632, 134_341_632]


def test_the_notes_record_the_reading_it_registered() -> None:
    notes = NOTES.read_text()
    assert "## The reading (2026-11-16)" in notes
    assert "5 of 12" in notes
    assert "0.806152" in notes
    assert "outcome 3 - indeterminate" in notes
    assert "19.179 GPU-hours" in notes
