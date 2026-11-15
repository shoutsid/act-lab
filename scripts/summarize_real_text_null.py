"""Read section 5.72's twelve null seeds and write the committed pool term.

The registration (``artifacts/real-text-declared/NOTES.md``) says the reading
is written only after all twelve null rows are fetched, and that the pool term
is paired per seed against section 5.70's committed random rows. This script is
that instrument: it refuses a partial block, rows from more than one null
revision, a missing 5.70 random arm, or a null row that booked search FLOPs or
a mutation.

    PYTHONPATH=src python scripts/summarize_real_text_null.py
    PYTHONPATH=src python scripts/summarize_real_text_null.py --preview
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from act.evolution.study import _binomial_survival, _gate_min_wins  # noqa: E402

SEEDS = tuple(range(15036, 15048))
BAR_WINS = 10
ALPHA = 0.05
EVENT_STEPS = (1500, 3000, 4500)
EDGE_REVISION = "8fe7bbff1b3f1e10e08260e6c434e43a21085a83"
EDGE_ROWS = ROOT / "artifacts" / "real-text-declared" / "kernel"
NULL_ROWS = ROOT / "artifacts" / "real-text-null" / "kernel"
OUT = ROOT / "artifacts" / "study-summaries" / "real-text-null-12.json"

OUTCOMES = {
    "1": {
        "reading": "mutation itself pays at declared scale",
        "consequence": (
            "§5.70's 9/12 cannot be attributed to the controller alone: the "
            "matched random control also beats doing nothing. Gate 4's quality "
            "premise stays withheld; nothing downstream follows."
        ),
    },
    "2": {
        "reading": "mutation itself does not pay at declared scale",
        "consequence": (
            "§5.70's 9/12 is the controller's edge over a control that is no "
            "better than doing nothing - a mechanism reading, not a "
            "demonstration. It is still short of its 10/12 bar; no Gate 5."
        ),
    },
    "3": {
        "reading": "the pool term is indeterminate",
        "consequence": (
            "report both terms side by side; no mechanism claim; Gate 4 stays "
            "withheld."
        ),
    },
}


def load_rows(directory: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for path in sorted(directory.glob("*/seed-*.json")):
        if path.name.endswith(".error.json"):
            continue
        row = json.loads(path.read_text())
        rows[int(row["seed"])] = row
    return rows


def validate(edge: dict[int, dict], null: dict[int, dict]) -> list[str]:
    problems: list[str] = []
    for label, rows in (("5.70", edge), ("5.72", null)):
        missing = [seed for seed in SEEDS if seed not in rows]
        stray = sorted(set(rows) - set(SEEDS))
        if missing:
            problems.append(f"{label} missing seeds: {missing}")
        if stray:
            problems.append(f"{label} seeds outside the registration: {stray}")

    edge_revisions = {row.get("code_revision") for row in edge.values()}
    if edge_revisions != {EDGE_REVISION}:
        problems.append(f"5.70 revisions: {sorted(edge_revisions)} != {EDGE_REVISION}")

    null_revisions = {row.get("code_revision") for row in null.values()}
    if len(null_revisions) != 1:
        problems.append(f"5.72 revisions are not one: {sorted(null_revisions)}")

    for seed in SEEDS:
        pair = edge.get(seed)
        if pair is not None:
            arms = pair.get("arms") or {}
            if set(arms) != {"adaptive", "random"}:
                problems.append(f"5.70 seed {seed}: arms {sorted(arms)}")
            else:
                random = arms["random"]
                if random.get("mutation_count") != 3:
                    problems.append(
                        f"5.70 seed {seed}: random mutations {random.get('mutation_count')}"
                    )
                steps = tuple(event.get("step") for event in random.get("events", []))
                if steps != EVENT_STEPS:
                    problems.append(f"5.70 seed {seed}: random event steps {steps}")

        row = null.get(seed)
        if row is None:
            continue
        arms = row.get("arms") or {}
        if set(arms) != {"null"}:
            problems.append(f"5.72 seed {seed}: arms {sorted(arms)}")
            continue
        arm = arms["null"]
        for key in ("final_loss", "validation_loss"):
            try:
                if not math.isfinite(arm[key]):
                    problems.append(f"5.72 seed {seed}: non-finite {key}")
            except (KeyError, TypeError):
                problems.append(f"5.72 seed {seed}: missing {key}")
        if arm.get("mutation_count") != 0:
            problems.append(f"5.72 seed {seed}: null mutations {arm.get('mutation_count')}")
        if arm.get("search_flops") != 0:
            problems.append(f"5.72 seed {seed}: null search_flops {arm.get('search_flops')}")
        steps = tuple(event.get("step") for event in arm.get("events", []))
        if steps != EVENT_STEPS:
            problems.append(f"5.72 seed {seed}: null event steps {steps}")
        if arm.get("final_loss") != arm.get("validation_loss"):
            problems.append(
                f"5.72 seed {seed}: final_loss != validation_loss "
                "(run_v0_session defines them as one held-out reading)"
            )
        config = row.get("config") or {}
        if config.get("total_steps") != 6000 or config.get("batch_size") != 2:
            problems.append(f"5.72 seed {seed}: config {config}")
        if config.get("context_size") != 2048 or config.get("arms") != "null":
            problems.append(f"5.72 seed {seed}: config {config}")
        if row.get("dtype") != "fp16":
            problems.append(f"5.72 seed {seed}: dtype {row.get('dtype')}")
    return problems


def outcome(wins: int) -> str:
    if wins >= BAR_WINS:
        return "1"
    if wins <= 2:
        return "2"
    return "3"


def contrast(rows: dict[int, dict], left: str, right: str) -> dict:
    deltas = []
    for seed in SEEDS:
        arms = rows[seed]["arms"]
        deltas.append(arms[left]["final_loss"] - arms[right]["final_loss"])
    wins = sum(delta < 0 for delta in deltas)
    ties = sum(delta == 0 for delta in deltas)
    return {
        "wins": wins,
        "ties": ties,
        "pairs": len(deltas),
        "mean_delta": statistics.fmean(deltas),
        "sample_sd": statistics.stdev(deltas),
        "binomial_p": _binomial_survival(wins, len(deltas)),
    }


def build(edge: dict[int, dict], null: dict[int, dict]) -> dict:
    per_seed = []
    pool_deltas = []
    for seed in SEEDS:
        random = edge[seed]["arms"]["random"]
        adaptive = edge[seed]["arms"]["adaptive"]
        null_arm = null[seed]["arms"]["null"]
        pool = random["final_loss"] - null_arm["final_loss"]
        pool_deltas.append(pool)
        per_seed.append(
            {
                "seed": seed,
                "adaptive_loss": adaptive["final_loss"],
                "random_loss": random["final_loss"],
                "null_loss": null_arm["final_loss"],
                "pool_delta": pool,
                "value_delta": adaptive["final_loss"] - null_arm["final_loss"],
                "random_mutations": random["mutation_count"],
                "null_mutations": null_arm["mutation_count"],
                "random_search_flops": random["search_flops"],
                "null_search_flops": null_arm["search_flops"],
                "null_wall_seconds": null[seed]["wall_seconds"],
            }
        )

    wins = sum(delta < 0 for delta in pool_deltas)
    ties = sum(delta == 0 for delta in pool_deltas)
    p = _binomial_survival(wins, len(SEEDS))
    bar = _gate_min_wins(len(SEEDS), ALPHA)
    letter = outcome(wins)
    mean = statistics.fmean(pool_deltas)
    sd = statistics.stdev(pool_deltas)

    edge_rows = {seed: edge[seed] for seed in SEEDS}
    null_rows = {seed: null[seed] for seed in SEEDS}
    edge_term = contrast(edge_rows, "adaptive", "random")
    value_term = contrast(
        {
            seed: {
                "arms": {
                    "adaptive": edge[seed]["arms"]["adaptive"],
                    "null": null[seed]["arms"]["null"],
                }
            }
            for seed in SEEDS
        },
        "adaptive",
        "null",
    )

    null_payloads = [null[seed]["arms"]["null"] for seed in SEEDS]
    walls = [null[seed]["wall_seconds"] for seed in SEEDS]
    config = dict(null[SEEDS[0]]["config"])

    return {
        "record_type": "study-summary",
        "kind": "real-text-declared-5.72",
        "report_section": "5.72",
        "protocol": (
            "declared shape on the real TinyStories stream, random churn versus "
            "doing nothing paired within seed; random rows from section 5.70, "
            "null rows trained here"
        ),
        "code_revision": sorted({row["code_revision"] for row in null.values()})[0],
        "edge_code_revision": EDGE_REVISION,
        "seeds": list(SEEDS),
        "alpha": ALPHA,
        "declared_bar_wins": BAR_WINS,
        "declared": {
            "total_steps": 6000,
            "batch_size": 2,
            "context_size": 2048,
            "tokens_per_arm": 24_576_000,
            "vocab_size": 32768,
            "shape": "285M total / 134M active",
        },
        "config": config,
        "per_seed": per_seed,
        "primary": {
            "term": "random - null",
            "wins": wins,
            "ties": ties,
            "pairs": len(SEEDS),
            "bar": BAR_WINS,
            "binomial_p": p,
            "passes": wins >= BAR_WINS,
            "mean_delta": mean,
            "sample_sd": sd,
            "min_delta": min(pool_deltas),
            "max_delta": max(pool_deltas),
            "outcome": letter,
            "reading": OUTCOMES[letter]["reading"],
            "consequence": OUTCOMES[letter]["consequence"],
        },
        "decomposition": {
            "edge_term": {"term": "adaptive - random", **edge_term},
            "pool_term": {
                "term": "random - null",
                "mean_delta": mean,
                "sample_sd": sd,
            },
            "value_term": {"term": "adaptive - null", **value_term},
            "identity": "adaptive - null = (adaptive - random) + (random - null)",
        },
        "observed": {
            "null_parameters": [min(arm["parameter_count"] for arm in null_payloads),
                                max(arm["parameter_count"] for arm in null_payloads)],
            "null_active_parameters": [
                min(arm["active_parameter_count"] for arm in null_payloads),
                max(arm["active_parameter_count"] for arm in null_payloads),
            ],
            "null_wall_hours": [min(walls) / 3600, max(walls) / 3600, sum(walls) / 3600],
        },
        "built_in_checks": {
            "all_twelve_seeds_present": set(edge) == set(SEEDS) and set(null) == set(SEEDS),
            "one_null_code_revision": len({row["code_revision"] for row in null.values()}) == 1,
            "one_edge_code_revision": {row["code_revision"] for row in edge.values()} == {EDGE_REVISION},
            "null_arm_only_in_every_row": all(set(row["arms"]) == {"null"} for row in null.values()),
            "null_books_no_search_flops": all(
                arm["search_flops"] == 0 for arm in null_payloads
            ),
            "null_books_no_mutations": all(
                arm["mutation_count"] == 0 for arm in null_payloads
            ),
            "three_events_on_the_registered_steps": all(
                tuple(event.get("step") for event in arm.get("events", [])) == EVENT_STEPS
                for arm in null_payloads
            ),
            "final_loss_is_the_held_out_validation_loss": all(
                arm["final_loss"] == arm["validation_loss"] for arm in null_payloads
            ),
            "declared_bar_matches_exact_binomial": bar == BAR_WINS,
        },
        "caveats": [
            (
                "the twelve seeds share one ~40.04M-token stream against "
                "24.576M per seed: each draws its own windows from the same "
                "sampler seed, so this is not twelve independent text samples"
            ),
            (
                "the declared vocabulary is 32768 while the stream's ids stop at "
                "8191, so 24576 embedding rows never train; identical for both "
                "terms, and absolute losses are not comparable to the real-LM "
                "model's 8192-vocab readings"
            ),
            (
                "section 5.70's wave c exists as two versions and its three "
                "losses all sit in wave c; this reader inherits that provenance "
                "fact and does not treat the twelve pairs as exchangeable"
            ),
        ],
        "summary_note": (
            "Declared-scale pool term (report section 5.72), seeds 15036-15047. "
            "The null rows were trained as a separate single-arm session; the "
            "pairing is valid because the null and random arms share "
            "arm_seed = seed * 10 + 1 and training stream seed ^ 0x5EED. Every "
            "quoted statistic recomputes from the embedded rows; the p-value is "
            "the exact one-tailed binomial sign test at the campaign's 10-of-12 bar."
        ),
    }


def print_table(payload: dict) -> None:
    primary = payload["primary"]
    print(
        f"pool term random - null: {primary['wins']}/{primary['pairs']} "
        f"(ties {primary['ties']}), mean {primary['mean_delta']:+.6f}, "
        f"p {primary['binomial_p']:.6f}, outcome {primary['outcome']}"
    )
    edge = payload["decomposition"]["edge_term"]
    value = payload["decomposition"]["value_term"]
    print(
        f"edge adaptive - random: {edge['wins']}/{edge['pairs']}, "
        f"mean {edge['mean_delta']:+.6f}"
    )
    print(
        f"value adaptive - null: {value['wins']}/{value['pairs']}, "
        f"mean {value['mean_delta']:+.6f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    edge = load_rows(EDGE_ROWS)
    null = load_rows(NULL_ROWS)
    problems = validate(edge, null)
    if problems:
        for problem in problems:
            print(f"problem: {problem}", file=sys.stderr)
        if not args.preview:
            return 1
    if not args.preview and (len(edge) != len(SEEDS) or len(null) != len(SEEDS)):
        print("refusing to write a partial block", file=sys.stderr)
        return 1

    payload = build(edge, null)
    print_table(payload)
    if args.preview:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
