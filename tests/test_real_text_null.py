"""Section 5.72's registration: the declared-scale pool term.

These tests pin the seeds, the pairing identity, the venue and the 10-of-12
bar, so the block cannot drift between the registration and the twelve null
rows landing.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import push_real_text_null as block  # noqa: E402
import summarize_real_text_null as reader  # noqa: E402

NOTES = ROOT / "artifacts" / "real-text-declared" / "NOTES.md"


def test_the_block_is_the_same_twelve_seeds_as_5_70() -> None:
    assert block.SEEDS == tuple(range(15036, 15048))
    assert [seed for wave in sorted(block.WAVES) for seed in block.WAVES[wave]] == list(
        block.SEEDS
    )
    assert sorted(block.WAVES) == ["a", "b", "c"]


def test_the_venue_is_the_declared_gpu_and_the_real_stream() -> None:
    meta = block.metadata("owner", "a")
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert f"owner/{block.TOKENS_DATASET}" in meta["dataset_sources"]
    assert meta["enable_internet"] is False


def test_the_entry_runs_the_null_arm_on_the_declared_shape() -> None:
    folder = block.stage("owner", "a", "deadbeef")
    entry = (folder / "main.py").read_text()
    assert "15036" in entry and "15039" in entry
    assert 'arms=("null",)' in entry
    assert 'DTYPE = "fp16"' in entry
    assert "STEPS = 6000" in entry
    assert 'preserve_router_on_rebuild=True' in entry
    assert 'new_expert_initialization="clone"' in entry
    assert "run_v0_session" in entry
    assert "publish" not in entry.lower()


def test_the_reader_pairs_random_against_null_with_the_campaign_bar() -> None:
    assert reader.SEEDS == block.SEEDS
    assert reader.BAR_WINS == block.BAR_WINS == 10
    p = sum(math.comb(12, wins) for wins in range(10, 13)) / 2**12
    assert p == 0.019287109375
    assert reader._gate_min_wins(12, 0.05) == 10


def test_the_registration_pins_the_pool_term_and_its_outcomes() -> None:
    text = NOTES.read_text()
    assert "Section 5.72" in text
    assert "random - null" in text
    assert "10 of 12" in text
    assert "0.019287" in text
    assert "at most 5 of 12" in text
    for phrase in ("random wins >= 10/12", "random wins <= 2/12", "3-9 wins"):
        assert phrase in text
    assert "decomposition, not a gate" in " ".join(text.split())
    assert "does not authorize Gate 5" in text


def test_the_reader_refuses_a_null_row_that_booked_search_or_mutation() -> None:
    edge = {}
    null = {}
    for seed in block.SEEDS:
        edge[seed] = {
            "seed": seed,
            "code_revision": reader.EDGE_REVISION,
            "arms": {
                "adaptive": {"final_loss": 1.0, "validation_loss": 1.0},
                "random": {
                    "final_loss": 1.1,
                    "validation_loss": 1.1,
                    "mutation_count": 3,
                    "events": [{"step": step} for step in reader.EVENT_STEPS],
                },
            },
        }
        null[seed] = {
            "seed": seed,
            "code_revision": "nullrev",
            "dtype": "fp16",
            "config": {
                "arms": "null",
                "total_steps": 6000,
                "batch_size": 2,
                "context_size": 2048,
            },
            "wall_seconds": 1.0,
            "arms": {
                "null": {
                    "final_loss": 1.2,
                    "validation_loss": 1.2,
                    "mutation_count": 0,
                    "search_flops": 0,
                    "events": [{"step": step} for step in reader.EVENT_STEPS],
                }
            },
        }
    assert reader.validate(edge, null) == []
    null[15036]["arms"]["null"]["search_flops"] = 7
    assert any("search_flops" in problem for problem in reader.validate(edge, null))
