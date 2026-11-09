"""Section 5.71's registration: a second cell inside the ratio window.

Section 5.69 placed one cell inside the interval §10.1's crossing rule left
empty and the gate opened at 4.58x (ratio 1.2575, 338/576), where the 4.01x rung
was shut by five seeds (ratio 1.0959, 310/576). That narrows the price window to
(123,006, 140,422] and the ratio window to [1.10, 1.26], but one interior point
cannot separate a threshold at 1.26 from a smooth rise. This arm places the
parameter-space midpoint - depth 3, width 59, 131,570 parameters (4.29x) - so it
halves whichever window the gate lands in and gives the ratio rule a second
interior point.

These tests pin the cell, both declared forecasts, the fresh block, the bar and
the four fixed branches, so the registration cannot drift between now and the
run.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import null_toy_study as study  # noqa: E402

from act.evolution.study import _gate_min_wins  # noqa: E402
from act.model import model_from_genome  # noqa: E402
from act.topology import create_genome  # noqa: E402

SUMMARIES = ROOT / "artifacts" / "study-summaries"


def _parameters(depth: int, width: int) -> int:
    genome = create_genome(
        0,
        hidden_size=width,
        vocab_size=study.REGISTERED["vocab_size"],
        depth=depth,
        ffn="moe",
        expert_count=study.REGISTERED["expert_count"],
        active_experts=study.REGISTERED["active_experts"],
    )
    model = model_from_genome(
        genome, context_size=study.REGISTERED["sequence_length"]
    )
    return model.parameter_count


def _mean(name: str, left: str, right: str) -> float:
    rows = json.loads((SUMMARIES / name).read_text())["per_seed"]
    return sum(row["losses"][left] - row["losses"][right] for row in rows) / len(rows)


def _ratio(name: str) -> float:
    return abs(_mean(name, "adaptive", "random")) / _mean(name, "random", "null")


def test_the_cell_changes_only_width_at_the_below_onset_depth() -> None:
    assert study.DOSE6_PROFILE == "width-d3-dose6"
    spec = study.PROFILES[study.DOSE6_PROFILE]
    assert spec["overrides"] == {"depth": 3, "hidden_size": 59}
    assert spec["report_section"] == "5.71"
    assert spec["per_cell_primary"] is True
    # Every other registered knob is the family's, unchanged: this is the second
    # placement on the same ladder, not a retune.
    assert study.REGISTERED["steps"] == 48
    assert study.REGISTERED["mutation_interval"] == 12
    assert study.REGISTERED["mutation_budget"] == 3
    assert study.REGISTERED["adaptive_policy"] == "probe_loss"


def test_the_cell_is_the_parameter_space_midpoint_of_the_price_window() -> None:
    low = _parameters(3, 57)
    high = _parameters(3, 61)
    cell = _parameters(3, 59)
    assert (low, high, cell) == (123_006, 140_422, 131_570)
    assert low < cell < high
    onset = _parameters(4, 24)
    assert onset == 30_672
    assert cell / onset == pytest.approx(4.29, abs=0.005)
    # The neighbours are named rather than inlined, so a ladder drift cannot
    # quietly move the window this cell is placed in.
    assert study.DOSE6_BELOW == "width-d3-dose4"
    assert study.DOSE6_ABOVE == "width-d3-dose5"


def test_the_ratio_forecast_is_the_neighbours_own_readings() -> None:
    """Both endpoints are recomputed from the committed rungs."""
    low_ratio = _ratio("width-d3-dose4-576.json")
    high_ratio = _ratio("width-d3-dose5-576.json")
    assert low_ratio == pytest.approx(1.0959, abs=1e-3)
    assert high_ratio == pytest.approx(1.2575, abs=1e-3)
    assert low_ratio < high_ratio

    fraction = (_parameters(3, 59) - _parameters(3, 57)) / (
        _parameters(3, 61) - _parameters(3, 57)
    )
    predicted = low_ratio + fraction * (high_ratio - low_ratio)
    assert predicted == pytest.approx(1.1754, abs=1e-3)
    low, high = study.DOSE6_RATIO_BAND
    assert (low, high) == (1.08, 1.28)
    assert low < predicted < high, "the declared band does not contain its interpolation"


def test_the_smooth_rise_forecast_is_the_rungs_own_win_counts() -> None:
    """The forecast is 324 +- 12, and both endpoints are the committed counts."""
    low = json.loads((SUMMARIES / "width-d3-dose4-576.json").read_text())
    high = json.loads((SUMMARIES / "width-d3-dose5-576.json").read_text())
    low_wins = low["comparisons"]["adaptive_vs_null"]["wins"]
    high_wins = high["comparisons"]["adaptive_vs_null"]["wins"]
    assert (low_wins, high_wins) == (310, 338)

    fraction = (_parameters(3, 59) - _parameters(3, 57)) / (
        _parameters(3, 61) - _parameters(3, 57)
    )
    forecast = low_wins + fraction * (high_wins - low_wins)
    assert round(forecast) == study.DOSE6_WIN_FORECAST == 324
    # One binomial standard error at n=576, p~0.56, rounded to a whole seed.
    assert study.DOSE6_WIN_MARGIN == 12
    assert study.DOSE6_WIN_FORECAST - study.DOSE6_WIN_MARGIN == 312
    assert study.DOSE6_WIN_FORECAST + study.DOSE6_WIN_MARGIN == 336


def test_the_block_is_fresh_against_every_other_claim() -> None:
    seeds = study.PROFILES[study.DOSE6_PROFILE]["seeds"]
    assert seeds == tuple(range(101576, 102152))
    own = Path(study.PROFILES[study.DOSE6_PROFILE]["summary"]).name
    used: set[int] = set()
    for name, spec in study.PROFILES.items():
        if name == study.DOSE6_PROFILE:
            continue
        used |= set(spec["seeds"])
    for path in SUMMARIES.glob("*.json"):
        if path.name == own:
            continue
        payload = json.loads(path.read_text())
        if isinstance(payload, dict) and isinstance(payload.get("seeds"), list):
            used |= {seed for seed in payload["seeds"] if isinstance(seed, int)}
    assert not (set(seeds) & used), sorted(set(seeds) & used)[:5]


def test_the_bar_is_the_neighbours_level() -> None:
    spec = study.PROFILES[study.DOSE6_PROFILE]
    assert spec["bonferroni_divisor"] == 3.0
    assert _gate_min_wins(576, study.ALPHA / 3) == 315
    assert _gate_min_wins(576, study.ALPHA) < 315


def test_the_four_branches_are_fixed_and_price_is_read_from_the_gate() -> None:
    source = inspect.getsource(study.dose6_verdict)
    for branch in ("(False, True)", "(True, True)", "(False, False)", "(True, False)"):
        assert branch in source
    assert "gate shut inside the window" in source
    assert "gate open inside the window" in source
    assert "still narrows the price window" in source
    assert "does not narrow" in source
    # The gate direction is deliberately not declared: both sides are live.
    assert "gate direction: not declared" in source
