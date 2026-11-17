"""Re-check the phase record's numbers against the artifacts they came from.

Every claim in ``artifacts/ARCH_SEARCH_FINDINGS.md`` and ``README.md`` was computed
from a ledger, and a ledger can be re-read. This script recomputes the load-bearing
ones and fails when the record and the artifacts disagree.

It exists because three of those numbers were wrong when checked by hand, and none of
them were catchable any other way:

* §10's cost total matched neither of the columns above it (191 against rows summing
  to 196), and two arms' cost files were pooled analyses sitting in the wrong
  directory.
* the screening threshold was pinned at 0.018 nats, a value its cited measurement does
  not produce under any definition (the set's 400-step std is 0.0286 and its
  single-mean standard error 0.0165).
* a budget ratio was quoted from one draw seed as if it were typical of draws.

The test suite cannot catch these: it tests what the code does, not whether the record
describes what the code did. So this is the record's own test - run it after any
analysis is re-run, and after editing the findings.

Usage::

    PYTHONPATH=src python scripts/verify_record.py
    PYTHONPATH=src python scripts/verify_record.py --quick   # skip the slow sampling
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from act.search.architecture_eval import load_results  # noqa: E402
from act.search.architecture_report import (  # noqa: E402
    FINALIST_ORDER_FRESH_SEEDS,
    HEAD_PAIRING_RULE,
    FINALIST_ORDER_STEPS,
    best_available_summary,
    blocked_permutation_test,
    crossed_contrast,
    finalist_order_decision,
    horizon_decision,
    paired_design_contrast,
    precision_offset,
    rank,
    rank_stability,
    replication_decision,
    search_cost,
    spread_by_length,
    verdict,
    with_structure,
)
from arch_zoo_screen import (  # noqa: E402
    SCREEN_SEED_STD_BY_STEPS,
    comparison_noise_nats,
    seed_std_for_steps,
    seed_std_measured_at_steps,
)
from set_comparison_power import candidate_population, power_at  # noqa: E402
from space_typicality import (  # noqa: E402
    budget_matching_draw,
    population_structure,
    sample_statistics,
    set_total_params,
    structure_of_set,
    typicality,
)

#: Documented values are quoted from the record to the precision it states them at, so
#: comparisons are relative rather than exact: 3.28 in a table against a computed
#: 3.2774 is agreement, not a discrepancy.
RTOL = 5e-3


@dataclass
class Claim:
    """One documented number, the recomputed value, and where each lives."""

    what: str
    documented: object
    computed: object
    source: str
    detail: str = ""
    tolerance: float = RTOL

    @property
    def ok(self) -> bool:
        expected, actual = self.documented, self.computed
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if isinstance(expected, bool) or isinstance(actual, bool):
                return bool(expected) == bool(actual)
            # An exact count must match exactly; a quoted statistic need not.
            if isinstance(expected, int) and not isinstance(actual, float):
                return expected == actual
            return abs(actual - expected) <= self.tolerance * max(abs(expected), 1e-12)
        return expected == actual


@dataclass
class Audit:
    claims: list[Claim] = field(default_factory=list)

    def check(self, *args, **kwargs) -> None:
        self.claims.append(Claim(*args, **kwargs))

    @property
    def failures(self) -> list[Claim]:
        return [claim for claim in self.claims if not claim.ok]


def arm_results(root: Path, name: str):
    """Every ledger row in an arm's directory, joined to its structural genes."""
    directory = root / name
    return with_structure(
        load_results(sorted(directory.glob("*_seed*_results.jsonl"))),
        directory / "zoo_definition.json",
    )


def own_cost(root: Path, name: str) -> dict:
    """The arm's own share of its cost file, which a pooled write puts in its total."""
    cost = json.loads((root / name / "search_cost.json").read_text())
    return cost.get("by_experiment", {}).get(name, cost)


def check_costs(root: Path, audit: Audit) -> None:
    """§10's table, row by row, against each arm's own ledgers."""
    documented = {
        "arch-zoo-100m-v1": (47, 3.598),
        "arch-zoo-100m-v2": (24, 3.201),
        "arch-zoo-100m-v2-horizon": (48, 3.254),
        "arch-zoo-100m-v3-crossed": (24, 3.277),
        "arch-zoo-100m-v3-crossed-confirm": (24, 3.256),
        "arch-zoo-100m-v4-head-paired": (24, 3.499),
        "arch-zoo-100m-v4-head-paired-confirm": (24, 3.511),
    }
    runs_total = 0
    hours_total = 0.0
    for name, (runs, hours) in documented.items():
        own = own_cost(root, name)
        runs_total += own["runs_completed"]
        hours_total += own["wall_clock_hours"]
        audit.check(
            f"{name}: runs", runs, own["runs_completed"], "§10 table"
        )
        audit.check(
            f"{name}: GPU-hours", hours, own["wall_clock_hours"], "§10 table"
        )
        # The documented figure is the arm's own, so a pooled file must say so - the
        # failure this guards is a pooled total read as the primary arm's.
        cost = json.loads((root / name / "search_cost.json").read_text())
        if "by_experiment" in cost:
            audit.check(
                f"{name}: pooled total equals its split",
                cost["runs_completed"],
                sum(row["runs_completed"] for row in cost["by_experiment"].values()),
                "search_cost.json invariant",
            )

    mixer = json.loads((root / "mixer-benchmark" / "mixer_throughput.json").read_text())
    measured = [row for row in mixer["records"] if "total_step_s" in row]
    step_hours = sum(row["total_step_s"] for row in measured) / 3600
    audit.check(
        "mixer: patterns measured", 5, len(measured), "§10 table", "9 attempted, 4 OOM"
    )
    # Quoted to the precision the table states ("~0.04"): the exact sum of step times
    # is 0.0364 h, and the record deliberately rounds it up rather than claiming a
    # figure the setup time was never recorded for.
    audit.check("mixer: GPU-hours of measured step time", 0.0364, step_hours, "§10 table")
    runs_total += len(measured)
    hours_total += step_hours

    audit.check("§10 total: runs", 220, runs_total, "§10 table")
    audit.check("§10 total: GPU-hours completed", 23.632, hours_total, "§10 table")
    # The cap is part of the record's pre-registered budget, so the total landing just
    # past it is a claim rather than a rounding detail: v4 was declared "the last arm
    # that fits" against a projection of 3.3 h and cost 3.499, which is the overrun.
    audit.check(
        "§10 total: past the declared 20 h cap",
        True,
        hours_total > 20.0,
        "§10",
        "16.622 completed + v4's measured 3.499",
    )


def check_horizon_table(root: Path, audit: Audit) -> None:
    """§4's spread-and-noise table on the one matched set that ran three lengths."""
    results = arm_results(root, "arch-zoo-100m-v2") + arm_results(
        root, "arch-zoo-100m-v2-horizon"
    )
    by_length = spread_by_length(results)
    documented = {
        400: (0.5457, 0.0286, 19.09),
        800: (0.3244, 0.0165, 19.71),
        1200: (0.2462, 0.0148, 16.59),
    }
    for steps, (spread, std, sigmas) in documented.items():
        row = by_length[str(steps)]
        audit.check(f"§4 {steps}: spread", spread, row["spread"], "§4 table")
        audit.check(f"§4 {steps}: seed std", std, row["within_seed_std"], "§4 table")
        audit.check(f"§4 {steps}: spread in noise units", sigmas, row["sigmas"], "§4 table")
    decay = by_length["decay"]
    audit.check("§4 decay: spread shrink 400->1200", 2.22, decay["spread_shrink"], "§4")
    audit.check("§4 decay: per doubling", 1.65, decay["per_doubling"], "§4")
    audit.check(
        "§4 decay: same winner at every length",
        True,
        decay["best_at_every_length"],
        "§4",
    )
    # The measured stds behind the promotion threshold, which are the same numbers.
    for steps, (_, std, _) in documented.items():
        if steps in SCREEN_SEED_STD_BY_STEPS:
            audit.check(
                f"threshold input {steps}: std",
                std,
                SCREEN_SEED_STD_BY_STEPS[steps],
                "arch_zoo_screen.SCREEN_SEED_STD_BY_STEPS",
            )
    audit.check(
        "promotion threshold at 2 seeds / 400 steps",
        0.0286,
        comparison_noise_nats(2, 400),
        "§4",
        "std * sqrt(2 / seeds)",
    )
    audit.check(
        "promotion threshold at 3 seeds / 400 steps",
        0.02335,
        comparison_noise_nats(3, 400),
        "§4",
    )


def check_v1_screening(root: Path, audit: Audit) -> None:
    """§4a's screening claims: the decay and the wrong winner, both from v1."""
    results = arm_results(root, "arch-zoo-100m-v1")
    by_length = spread_by_length(results)
    audit.check("§4a v1: spread shrink 400->1200", 3.7115, by_length["decay"]["spread_shrink"], "§4a")

    def mean_at(steps: int) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for entry in results:
            if entry.steps == steps:
                grouped.setdefault(entry.name, []).append(entry.validation_loss)
        return {name: statistics.fmean(values) for name, values in grouped.items()}

    short, long = mean_at(400), mean_at(1200)
    common = sorted(set(short) & set(long))
    if len(common) >= 2:
        short_spread = max(short[n] for n in common) - min(short[n] for n in common)
        long_spread = max(long[n] for n in common) - min(long[n] for n in common)
        audit.check("§4a v1: 400->1200 spread ratio", 3.71, short_spread / long_spread, "§4a")

    ranked_short = rank([r for r in results if r.steps == 400], 400)
    ranked_long = rank([r for r in results if r.steps == 1200], 1200)
    if ranked_short and ranked_long:
        winner = ranked_long[0][0]
        order = [name for name, _, _ in ranked_short]
        position = order.index(winner) + 1 if winner in order else None
        gap = dict((n, m) for n, m, _ in ranked_short)[winner] - ranked_short[0][1]
        audit.check(
            "§4a: the eventual winner's place at 400 steps", 2, position, "§4a"
        )
        # The record states this at one significant figure ("by 0.009 nats"), so the
        # tolerance has to absorb that rounding - 5% of 0.009 - rather than pretend the
        # documented value carries three digits.
        audit.check(
            "§4a: its gap to the 400-step winner",
            0.009,
            gap,
            "§4a",
            tolerance=0.05,
        )
        # The claim's basis: a quarter of that screen's own seed std.
        stds = [
            statistics.stdev(values)
            for values in (
                [r.validation_loss for r in results if r.steps == 400 and r.name == name]
                for name in set(short)
            )
            if len(values) >= 2
        ]
        audit.check(
            "§4a: that screen's per-architecture seed std",
            0.0390,
            statistics.fmean(stds),
            "§4",
        )


def pooled_confirmation_results(root: Path):
    """The six-seed design: the crossed arm's ledgers plus its confirmation arm's.

    Pooling is a concatenation of ledgers, not a seed list handed to one arm: passing
    the six seeds while reading one directory silently reports the three-seed result
    under a six-seed label, which is how this audit first disagreed with its own
    record and is exactly the class of mistake it exists to catch.
    """
    return arm_results(root, "arch-zoo-100m-v3-crossed") + arm_results(
        root, "arch-zoo-100m-v3-crossed-confirm"
    )


def check_attribution(root: Path, audit: Audit, *, quick: bool) -> None:
    """§2c: the factorial's effects on three seeds, six, and the fresh three."""

    def crossed_from(results, seeds=None) -> dict:
        return crossed_contrast(
            results, 1200, seeds=seeds or sorted({r.seed for r in results})
        )

    def crossed(name: str, seeds=None) -> dict:
        return crossed_from(arm_results(root, name), seeds)

    def main_effect(contrast: dict, factor: str) -> dict:
        return contrast["main"][factor]

    def interaction(contrast: dict) -> dict:
        # Reported per factor and identical for both, since a two-level interaction has
        # one size; read off the first factor so the audit does not assume which.
        return contrast["main"][contrast["factor_a"]]

    three = crossed("arch-zoo-100m-v3-crossed")
    audit.check("§2c v3: hidden_size", -0.1836, main_effect(three, "hidden_size")["nats"], "§2c")
    audit.check("§2c v3: depth", 0.0783, main_effect(three, "depth")["nats"], "§2c")
    audit.check(
        "§2c v3: exact p at the 46656-assignment floor",
        4.287e-05,
        main_effect(three, "hidden_size")["p"],
        "§2c",
        "2 / 46656",
    )
    audit.check(
        "§2c v3: main effects at the floor",
        True,
        main_effect(three, "hidden_size")["at_floor"],
        "§2c",
    )
    audit.check(
        "§2c v3: interaction at its 3-seed floor",
        0.25,
        interaction(three)["interaction_p_seed_blocked"],
        "§2c",
        "2 / 2^3, which is why three seeds could not resolve it",
    )

    fresh = crossed("arch-zoo-100m-v3-crossed-confirm")
    audit.check("§2c replication: hidden_size", -0.1851, main_effect(fresh, "hidden_size")["nats"], "§2c")
    audit.check("§2c replication: depth", 0.0865, main_effect(fresh, "depth")["nats"], "§2c")

    pooled_results = pooled_confirmation_results(root)
    pooled = crossed_from(pooled_results)
    audit.check("§2c pooled: hidden_size", -0.1843, main_effect(pooled, "hidden_size")["nats"], "§2c")
    audit.check("§2c pooled: depth", 0.0824, main_effect(pooled, "depth")["nats"], "§2c")
    pooled_interaction = interaction(pooled)
    audit.check("§2c pooled: interaction size", 0.0827, pooled_interaction["interaction_nats"], "§2c")
    audit.check(
        "§2c pooled: interaction at its 6-seed floor",
        0.03125,
        pooled_interaction["interaction_p_seed_blocked"],
        "§2c",
        "2 / 2^6",
    )
    contrasts = pooled_interaction["interaction_seed_contrasts"]
    audit.check(
        "§2c pooled: all six seed contrasts agree in sign",
        True,
        len(contrasts) == 6 and len({value > 0 for value in contrasts}) == 1,
        "§2c",
        f"{len(contrasts)} contrasts",
    )
    audit.check(
        "§2c pooled: runs (the seed count the rule was declared for)",
        48,
        search_cost(pooled_results, 8)["runs_completed"],
        "§2c",
    )

    # The ratio clause's loss dependence is checked on the fresh three-seed arm as well
    # as the pool, because the confirmation shares no seeds with the original and
    # reaching the same conclusion independently is what makes it a property of the loss
    # rather than of those six runs. The ratio narrows on both - 1.24x pooled, 1.21x
    # fresh, against the declared 1.5 - which is the mechanism, not a coincidence.
    fresh_decision = replication_decision(
        best_available_summary(
            arm_results(root, "arch-zoo-100m-v3-crossed-confirm"),
            sorted({r.seed for r in arm_results(root, "arch-zoo-100m-v3-crossed-confirm")}),
            samples=20_000,
        ),
        arm_results(root, "arch-zoo-100m-v3-crossed-confirm"),
        samples=20_000,
    )
    fresh_stability = fresh_decision["reading_stability"] or {}
    fresh_flipped = (
        (fresh_stability.get("readings") or {}).get("mean_train_loss", {}).get("flipped")
        or []
    )
    audit.check(
        "§2c replication: the same clause moves on the fresh three seeds alone",
        True,
        len(fresh_flipped) == 1 and "1.5" in fresh_flipped[0]["condition"],
        "§2c",
        (
            f"the ratio reads {fresh_flipped[0]['value']} here against 0.2255 vs 0.1814 pooled"
            if fresh_flipped
            else "nothing moved on the fresh arm"
        ),
    )


def check_structure_and_budget(root: Path, audit: Audit, *, quick: bool) -> None:
    """README's structural claims, and §11's budget-matched draw."""
    report = json.loads((root / "arch-zoo-100m-v2" / "matching_report.json").read_text())
    rows = report["candidates"]
    active = [row["active_params"] for row in rows]
    audit.check(
        "README: active-parameter range under a matched budget",
        4.51,
        max(active) / min(active),
        "README",
        "the ×4.5 range the active-parameter hypothesis fails across",
    )
    audit.check(
        "README: matched total-parameter band (v2)",
        1.08,
        report["param_matched"]["spread"]["ratio"],
        "§10/README",
    )
    ranked = rank(
        load_results(sorted((root / "arch-zoo-100m-v2").glob("*_seed*_results.jsonl"))),
        1200,
    )
    order = [name for name, _, _ in ranked]
    dense = [
        row["name"] for row in rows if row["active_params"] == row["total_params"]
    ]
    if dense:
        audit.check(
            "README: the fully dense design's rank",
            7,
            order.index(dense[0]) + 1,
            "README",
            dense[0],
        )

    # §11: a band-matched draw is not an equal-compute draw, and the matched seed is.
    curated = set_total_params(root / "arch-zoo-100m-v1" / "zoo_definition.json")
    # Equal compute is a statement about the curated set's *total*, so the set's own
    # numbers are checked before anything that depends on a draw - and they are what
    # the 1.12x of the distribution below is a ratio *to*, which until now the audit
    # took on trust as `curated`.
    definitions = json.loads(
        (root / "arch-zoo-100m-v1" / "zoo_definition.json").read_text()
    )["candidates"]
    totals = [int(candidate["total_params"]) for candidate in definitions]
    audit.check("§9a: the curated set's candidates", 13, len(totals), "§9a")
    audit.check(
        "§9a: its total parameters",
        1121409984,
        sum(totals),
        "§9a",
        "1.121e9 in the record - the quantity equal compute is about",
    )
    audit.check("§9a: its smallest candidate", 70830720, min(totals), "§9a", "70.8M")
    audit.check("§9a: its largest candidate", 123300480, max(totals), "§9a", "123.3M")
    audit.check("§9a: its candidate spread", 1.74, max(totals) / min(totals), "§9a", "1.7408x")
    audit.check(
        "§9a: its mean candidate",
        86262306,
        sum(totals) / len(totals),
        "§9a",
        "86.3M against the nominal 100M",
    )
    # §9a's pre-flight of the random arm: the driver's own plan projection, which is
    # what the launch line was checked with before any hours were spent. It is a
    # projection over the plan flags and the token arithmetic, so it needs neither the
    # draw scan below nor a GPU, and it belongs on the quick path with the rest.
    import arch_zoo_screen

    preflight = arch_zoo_screen.parse_args(
        [
            "--plan", "flat",
            "--design", "random",
            "--candidates", "13",
            "--zoo-seed", "151",
            "--random-tolerance", "0.3",
            "--finalist-seeds", "42,43,44",
            "--flat-steps", "1200",
            "--budget-hours", "1000",
        ]
    )
    projection = arch_zoo_screen.plan_cost(
        preflight, arch_zoo_screen.planned_stages(preflight, preflight.candidates)
    )
    audit.check(
        "§9a: the random arm's plan is 39 runs",
        39,
        projection["planned_runs"],
        "§9a",
        "13 candidates x 3 seeds, flat",
    )
    audit.check(
        "§9a: its projection at the driver's 4,500 tok/s",
        5.92,
        projection["planned_hours"],
        "§9a",
        f"{projection['planned_tokens'] / 1e6:.1f}M tokens",
    )
    if quick:
        match = budget_matching_draw(
            target_total=curated, size=13, seeds=range(48), target_params=100_000_000,
            tolerance=0.30,
        )
        audit.check(
            "§11: a draw seed can be budget-matched",
            True,
            abs(match["ratio"] - 1.0) < 0.05,
            "§9a",
            f"best of 48 draws: seed {match['seed']} at {match['ratio']:.4f}x",
        )
        return
    match = budget_matching_draw(
        target_total=curated, size=13, seeds=range(200), target_params=100_000_000,
        tolerance=0.30,
    )
    audit.check(
        "§9a: the budget-matched draw seed", 151, match["seed"], "§9a", f"{match['ratio']:.4f}x"
    )
    audit.check("§9a: its budget ratio", 0.9996, match["ratio"], "§9a")
    dist = match["distribution"]
    audit.check("§9a: median band-matched draw vs the curated total", 1.1208, dist["median"], "§9a")
    audit.check("§9a: p10", 1.0523, dist["p10"], "§9a")
    audit.check("§9a: p90", 1.1840, dist["p90"], "§9a")

    # The band is part of the launch line rather than a default, and the claim is
    # checkable: the *same* seed draws a different set under the driver's own 0.15, so
    # seeding without the band would silently drop the match it was chosen for.
    banded = budget_matching_draw(
        target_total=curated,
        size=13,
        seeds=[151],
        target_params=100_000_000,
        tolerance=0.15,
    )
    audit.check(
        "§9a: the same seed at the driver's default 0.15 band",
        1282387008,
        banded["total_params"],
        "§9a",
        "the band is required, not optional",
    )
    audit.check("§9a: and its ratio there", 1.1435, banded["ratio"], "§9a")

    # The matched draw is only usable as the comparison's random arm if its structure
    # is typical: a matched *budget* that also carried the designed sets' coverage
    # would be the manual arm's mechanism in disguise, and the record compares the draw
    # against the band's own population to show it does not. The draw's depth mean is
    # quoted to one decimal, so it carries half a unit in the last quoted place rather
    # than the default half a percent - 7.846 rounds to 7.8 and is not a disagreement.
    drawn = sample_statistics(match["structure"])
    audit.check(
        "§9a: the matched draw's depth mean",
        7.8,
        drawn["depth_mean"],
        "§9a",
        "quoted to one decimal",
        tolerance=0.05 / 7.8,
    )
    audit.check("§9a: its depth spread", 3.2, drawn["depth_spread"], "§9a")
    audit.check("§9a: its hidden mean", 718.8, drawn["hidden_size_mean"], "§9a")
    audit.check("§9a: its hidden spread", 137.8, drawn["hidden_size_spread"], "§9a")
    base = sample_statistics(
        population_structure(
            target_params=100_000_000,
            tolerance=0.30,
            context_size=1024,
            vocab_size=8192,
        )
    )
    audit.check("§9a: the 30% band's population: depth mean", 9.49, base["depth_mean"], "§9a")
    audit.check("§9a: its depth spread", 3.50, base["depth_spread"], "§9a")
    audit.check("§9a: its hidden mean", 716, base["hidden_size_mean"], "§9a")
    audit.check("§9a: its hidden spread", 144, base["hidden_size_spread"], "§9a")


def check_head_paired(root: Path, audit: Audit) -> None:
    """§2c's head-count confound, as the arm that ran to break it measured it.

    The crossed arm could not separate residual-stream width from head count, because
    the family fixes ``heads = hidden / 64``. This arm varies head count at a fixed
    hidden size with both cost axes bit-identical inside a pair, so the numbers below
    are the ones the phase's headline recommendation now rests on.
    """
    results = arm_results(root, "arch-zoo-100m-v4-head-paired")
    paired = paired_design_contrast(results, "attention_heads")
    crossed = crossed_contrast(results, 1200)
    hidden = crossed["main"]["hidden_size"]
    heads = crossed["main"]["attention_heads"]

    audit.check(
        "§2c v4: the paired design's factor",
        "attention_heads",
        paired["gene"],
        "§2c",
        "depth fixed, everything else held fixed",
    )
    audit.check("§2c v4: paired units", 12, paired["pairs"], "§2c", "4 pairs x 3 seeds")
    audit.check("§2c v4: head contrast", -0.0177, paired["mean_difference"], "§2c")
    audit.check("§2c v4: head contrast p", 0.1396, paired["p"], "§2c", "exact, 4096 sign vectors")
    audit.check(
        "§2c v4: paired procedure floor",
        4.88e-04,
        paired["min_achievable_p"],
        "§2c",
        "2 / 2^12",
    )
    audit.check(
        "§2c v4: within-pair signs are inconsistent",
        True,
        not paired["sign_consistent"],
        "§2c",
        f"{paired['negative']} negative, {paired['positive']} positive",
    )
    audit.check("§2c v4: negative pairs", 8, paired["negative"], "§2c")
    audit.check("§2c v4: positive pairs", 4, paired["positive"], "§2c")

    audit.check("§2c v4: width contrast", -0.1562, hidden["nats"], "§2c")
    audit.check(
        "§2c v4: width contrast at the 46656-assignment floor",
        True,
        hidden["at_floor"],
        "§2c",
        "4.287e-05",
    )
    audit.check("§2c v4: head contrast in the factorial view", -0.0177, heads["nats"], "§2c")
    audit.check(
        "§2c v4: head contrast non-significant",
        True,
        heads["p"] > 0.05,
        "§2c",
        f"p = {heads['p']:.4f}",
    )
    audit.check(
        "§2c v4: width holds at both head counts",
        True,
        all(row["nats"] < 0 for row in hidden["by_other_level"].values()),
        "§2c",
        f"8: {hidden['by_other_level']['8']['nats']:.4f}, "
        f"16: {hidden['by_other_level']['16']['nats']:.4f}",
    )

    # The lead the arm produces rather than the result it was bought for: the head
    # effect is level-dependent, and at H=896 every one of the six within-pair
    # differences is negative. Both are recorded as a lead because the level split was
    # chosen after seeing the interaction and the seed-blocked test is floored at 0.25.
    by_level = heads["by_other_level"]
    audit.check(
        "§2c v4: head effect at H=512", 0.0109, by_level["512"]["nats"], "§2c"
    )
    audit.check(
        "§2c v4: head effect at H=896", -0.0462, by_level["896"]["nats"], "§2c"
    )
    wide = [
        pair["difference"]
        for pair in paired["per_pair"]
        if pair["base"]["hidden_size"] == 896
    ]
    audit.check(
        "§2c v4: at H=896 every pair favours more heads",
        len(wide),
        sum(1 for value in wide if value < 0),
        "§2c",
        "6 units, so 2 / 2^6 = 0.031 is their exact floor",
    )
    audit.check(
        "§2c v4: at H=896 the mean head effect", -0.0462, statistics.fmean(wide), "§2c"
    )
    audit.check("§2c v4: interaction size", 0.0571, heads["interaction_nats"], "§2c")
    audit.check(
        "§2c v4: interaction at its 3-seed floor",
        0.25,
        heads["interaction_p_seed_blocked"],
        "§2c",
        "2 / 2^3 - why this arm cannot decide it",
    )
    contrasts = heads["interaction_seed_contrasts"]
    audit.check(
        "§2c v4: all three seed contrasts agree in sign",
        True,
        len(contrasts) == 3 and len({value > 0 for value in contrasts}) == 1,
        "§2c",
        f"{len(contrasts)} contrasts",
    )
    # The pre-registered branch is decided by two numbers, and the rest of its clauses
    # are judgements the findings record in prose: this asserts the numeric half.
    audit.check(
        "§2c v4: lands on the pre-registered 'width is the lever' condition",
        True,
        abs(paired["mean_difference"]) < 0.05 and heads["p"] > 0.05,
        "§2c",
        "|head| < 0.05 and non-significant, width at floor",
    )

    ranked = rank(results, 1200)
    audit.check(
        "§2c v4: best architecture",
        "hd2_D10_H896_E16_A6_W128_Hd16",
        ranked[0][0],
        "§2c",
    )
    audit.check("§2c v4: spread", 0.2126, ranked[-1][1] - ranked[0][1], "§2c")
    by_length = spread_by_length(results)["1200"]
    audit.check("§2c v4: seed std", 0.0137, by_length["within_seed_std"], "§2c")
    audit.check("§2c v4: spread in seed-noise units", 15.53, by_length["sigmas"], "§2c")


def check_head_paired_confirm(root: Path, audit: Audit) -> None:
    """The head-paired confirmation arm's structural record.

    The arm's contrast numbers land when its sweep does; the checks below are true at
    any point mid-sweep and guard the property the whole arm rests on rather than any
    loss: the candidate set is byte-identical to the parent's, so pooling the two arms
    measures seeds and nothing else. NOTES.md records this was verified by dry run
    before the hours were committed - this makes it a standing check instead of a
    note-time assertion.
    """
    parent_dir = root / "arch-zoo-100m-v4-head-paired"
    confirm_dir = root / "arch-zoo-100m-v4-head-paired-confirm"
    if not confirm_dir.is_dir():
        return

    parent_zoo = json.loads((parent_dir / "zoo_definition.json").read_text())
    confirm_zoo = json.loads((confirm_dir / "zoo_definition.json").read_text())
    audit.check(
        "§2c v4-confirm: candidate set byte-identical to the parent's",
        True,
        parent_zoo["candidates"] == confirm_zoo["candidates"],
        "NOTES.md design integrity",
        "8 candidates; the two definitions differ in experiment_id alone",
    )

    rows = arm_results(root, confirm_dir.name)
    seeds = {51, 52, 53}
    audit.check(
        "§2c v4-confirm: every ledger row is on a fresh seed",
        True,
        all(row.seed in seeds for row in rows),
        "NOTES.md",
        "42-50 were already used to design, screen or score something in this phase",
    )
    audit.check(
        "§2c v4-confirm: the plan is flat at 1200 steps",
        True,
        all(row.steps == 1200 for row in rows),
        "NOTES.md",
        f"{len(rows)} of 24 rows written so far",
    )
    audit.check(
        "§2c v4-confirm: the structural join reaches the paired genes",
        True,
        all(
            row.hidden_size in (512, 896) and row.attention_heads in (8, 16)
            for row in rows
        ),
        "NOTES.md design",
        "hidden_size x attention_heads is the crossing the pooled rule reads",
    )
    if len(rows) < 24:
        return

    # The six-seed record, as the pooled analysis wrote it into the parent's
    # decision.md, and the branch as HEAD_PAIRING_RULE decides it - recomputed here
    # from the two arms' ledgers concatenated, for the same reason as
    # pooled_confirmation_results: a seed list handed to one directory would
    # report the three-seed result under a six-seed label.
    from act.search.architecture_report import (
        best_available_summary,
        head_pairing_decision,
        paired_level_split,
    )

    pooled = arm_results(root, parent_dir.name) + rows
    outcome = best_available_summary(pooled, sorted({r.seed for r in pooled}))
    rule = head_pairing_decision(outcome)
    audit.check(
        "§2c v4 pooled: pre-registered branch",
        "HEAD EFFECT IS REAL AT WIDE WIDTH",
        rule["label"],
        "§2c",
        "HEAD_PAIRING_RULE, all five conditions",
    )
    audit.check(
        "§2c v4 pooled: every rule condition met",
        True,
        all(row["met"] for row in rule["conditions"]) and len(rule["conditions"]) == 5,
        "§2c",
    )

    paired = paired_design_contrast(pooled, "attention_heads")
    audit.check("§2c v4 pooled: paired units", 24, paired["pairs"], "§2c", "4 pairs x 6 seeds")
    audit.check("§2c v4 pooled: head contrast", -0.0234, paired["mean_difference"], "§2c")
    audit.check(
        "§2c v4 pooled: head contrast p",
        0.0115,
        paired["p"],
        "§2c",
        "Monte-Carlo, 2^24 sign vectors past the enumeration cap",
        tolerance=0.05,
    )
    audit.check(
        "§2c v4 pooled: within-pair signs still inconsistent",
        True,
        not paired["sign_consistent"],
        "§2c",
        f"{paired['negative']} negative, {paired['positive']} positive",
    )
    audit.check("§2c v4 pooled: negative pairs", 17, paired["negative"], "§2c")

    split = paired_level_split(pooled, "attention_heads", "hidden_size")["levels"]
    audit.check("§2c v4 pooled: head effect at H=512", 0.0084, split["512"]["mean_difference"], "§2c")
    audit.check(
        "§2c v4 pooled: H=512 head effect non-significant",
        True,
        split["512"]["p"] > 0.05,
        "§2c",
        f"p = {split['512']['p']:.3f}, 12 units",
    )
    audit.check("§2c v4 pooled: head effect at H=896", -0.0553, split["896"]["mean_difference"], "§2c")
    audit.check(
        "§2c v4 pooled: at H=896 every pair favours more heads",
        12,
        split["896"]["negative"],
        "§2c",
        "12 units, so the exact p is at its 2 / 2^12 floor",
    )
    audit.check(
        "§2c v4 pooled: H=896 head effect at the exact floor",
        4.88e-04,
        split["896"]["p"],
        "§2c",
    )

    crossed = crossed_contrast(pooled, 1200)
    hidden = crossed["main"]["hidden_size"]
    heads = crossed["main"]["attention_heads"]
    audit.check("§2c v4 pooled: width contrast", -0.1617, hidden["nats"], "§2c")
    audit.check(
        "§2c v4 pooled: width at the Monte-Carlo resolution",
        True,
        hidden["at_floor"],
        "§2c",
        "5e-06 at 200,000 draws",
    )
    audit.check("§2c v4 pooled: interaction size", 0.0636, heads["interaction_nats"], "§2c")
    audit.check(
        "§2c v4 pooled: interaction at its 6-seed floor",
        0.03125,
        heads["interaction_p_seed_blocked"],
        "§2c",
        "2 / 2^6 - below the declared 0.05, which three seeds could not reach",
    )
    contrasts = heads["interaction_seed_contrasts"]
    audit.check(
        "§2c v4 pooled: all six seed contrasts agree in sign",
        True,
        len(contrasts) == 6 and all(value > 0 for value in contrasts),
        "§2c",
        f"{len(contrasts)} contrasts",
    )
    audit.check("§2c v4 pooled: best architecture", "hd2_D10_H896_E16_A6_W128_Hd16", outcome["best"], "§2c")
    audit.check("§2c v4 pooled: spread", 0.2221, outcome["architecture_spread"], "§2c")
    audit.check("§2c v4 pooled: spread in seed-noise units", 13.56, outcome["sigmas"], "§2c")

    # The robustness check v2's, the crossed arm's and the horizon arm's all carry, run
    # here for the first time - and on this arm it runs the other way, because the arm's
    # recorded headline is a *negative*: "head count is free". The like-for-like pair is
    # held-out loss against final training loss, since both are loss at the end of
    # training; `mean_train_loss` averages over the whole trajectory, so it moves with
    # convergence speed and answers a different question. The rule reads signs and exact
    # re-split statistics rather than the sampled ones, so the calls below run at 20,000
    # draws - verified to return each branch unchanged from the record's 200,000, and
    # 4x cheaper than paying the record's resolution to re-derive a label.
    from act.search.architecture_report import paired_level_split

    pooled_seeds = sorted({row.seed for row in pooled})
    for field, label in (("final_train_loss", "final"), ("mean_train_loss", "mean")):
        rows = [replace(entry, validation_loss=getattr(entry, field)) for entry in pooled]
        crossed_reading = crossed_contrast(rows, 1200, samples=20_000)["main"]
        hidden_reading = crossed_reading["hidden_size"]
        level = paired_level_split(rows, "attention_heads", "hidden_size")["levels"]["896"]
        audit.check(
            f"§2c v4 pooled: width attribution holds on {label} train loss",
            True,
            hidden_reading["nats"] < 0 and hidden_reading["at_floor"],
            "§2c",
            f"{hidden_reading['nats']:+.4f} nats at floor - the lever the plan spends on",
        )
        audit.check(
            f"§2c v4 pooled: H=896 head effect holds on {label} train loss",
            12,
            level["negative"],
            "§2c",
            f"{level['mean_difference']:+.4f} nats, every one of the 12 units favouring more heads",
        )
        reading = head_pairing_decision(
            best_available_summary(rows, pooled_seeds, samples=20_000)
        )
        audit.check(
            f"§2c v4 pooled: the rule's branch on {label} train loss",
            "HEAD EFFECT IS REAL AT WIDE WIDTH"
            if field == "final_train_loss"
            else "INTERACTION ABSENT - THE THREE-SEED AGREEMENT WAS SEED LUCK",
            reading["label"],
            "§2c",
            "stable on the like-for-like pair"
            if field == "final_train_loss"
            else "one per-seed interaction contrast flips sign here, which the record names",
        )

    audit.check(
        "§2c v4 pooled: the head contrast sits inside 2x the rule's own threshold",
        True,
        HEAD_PAIRING_RULE["main_p"] < paired["p"] < 2 * HEAD_PAIRING_RULE["main_p"],
        "§2c",
        f"p = {paired['p']:.5f} against a declared {HEAD_PAIRING_RULE['main_p']}, a margin of "
        f"{paired['p'] / HEAD_PAIRING_RULE['main_p']:.2f}x - not the 0.05 a reader applies",
    )

    # The record's own reading table, recomputed from the ledgers the record was
    # written from. The claim is not "the branch is stable" - it is not - but that the
    # artifact *says* which loss produced the label and which one disagrees, so a
    # reader who tries the second one finds it named rather than a silent contradiction
    # of the line they first quoted.
    ruled = head_pairing_decision(
        best_available_summary(pooled, pooled_seeds, samples=20_000), pooled, samples=20_000
    )
    stability = ruled["reading_stability"] or {}
    audit.check(
        "§2c v4 pooled: the record names the reading that moves the branch",
        ["mean_train_loss"],
        stability.get("moved"),
        "§2c",
        "the same rule, same rows, only the loss field substituted",
    )
    audit.check(
        "§2c v4 pooled: the reading the rule was pre-registered on holds",
        "heads-free-at-wide",
        (stability.get("readings") or {}).get("final_train_loss", {}).get("branch"),
        "§2c",
        "final train loss is the like-for-like partner, not the trajectory average",
    )
    audit.check(
        "§2c v4 pooled: the disagreeing reading is recorded with its branch",
        "head-axis-closed",
        (stability.get("readings") or {}).get("mean_train_loss", {}).get("branch"),
        "§2c",
        "recorded as a sensitivity, and the record says which branch to quote",
    )


def check_finalist_order(root: Path, audit: Audit) -> None:
    """§9's open item, as the arm that closes it measures it.

    ``arch-zoo-100m-v1`` closed on "NOT ESTABLISHED - this experiment cannot yet
    tell": a 3-block exact test whose floor is 1/36, on finalists that were promoted
    *on those same seeds*, so it is mildly anti-conservative in the winner's favour.
    v1 named its own fix, and this arm is that fix and nothing else - no new
    architectures, no new length, no retuned knob. The checks below split the way the
    head-paired confirmation arm's do: the design integrity that has to hold at any
    point mid-run, then the pooled six-block record once its nine rows are there.
    """
    parent_dir = root / "arch-zoo-100m-v1"
    arm_dir = root / "arch-zoo-100m-v1-finalists-6seed"
    if not arm_dir.is_dir():
        return

    parent_zoo = json.loads((parent_dir / "zoo_definition.json").read_text())
    arm_zoo = json.loads((arm_dir / "zoo_definition.json").read_text())
    parent_by_name = {c["name"]: c for c in parent_zoo["candidates"]}
    arm_candidates = {c["name"]: c for c in arm_zoo["candidates"]}

    # The finalists are read off v1's own ledgers rather than restated here, so this
    # check cannot drift from the promotion it is claiming to extend.
    parent_rows = arm_results(root, parent_dir.name)
    finalists = sorted({row.name for row in parent_rows if row.steps == FINALIST_ORDER_STEPS})
    audit.check(
        "§9 finalists: the arm runs exactly v1's promoted finalists",
        finalists,
        sorted(arm_candidates),
        "NOTES.md design",
        f"{len(finalists)} architectures, the ones v1 promoted at {FINALIST_ORDER_STEPS} steps",
    )
    audit.check(
        "§9 finalists: candidate genomes byte-identical to the record's",
        True,
        bool(arm_candidates)
        and all(parent_by_name.get(name) == c for name, c in arm_candidates.items()),
        "NOTES.md design integrity",
        "the two zoo definitions differ in experiment_id alone, so pooling the arms "
        "measures seeds and nothing else",
    )

    rows = arm_results(root, arm_dir.name)
    fresh = set(FINALIST_ORDER_FRESH_SEEDS)
    audit.check(
        "§9 finalists: every ledger row is on a screening-free seed",
        True,
        all(row.seed in fresh for row in rows),
        "NOTES.md",
        "42-44 screened and promoted these finalists, so a fresh block is the point",
    )
    audit.check(
        "§9 finalists: the plan is flat at the rule's declared length",
        True,
        all(row.steps == FINALIST_ORDER_STEPS for row in rows),
        "NOTES.md",
        f"{len(rows)} of 9 rows written so far",
    )
    audit.check(
        "§9 finalists: the validation stream is the record's, not a re-split one",
        True,
        bool(rows) and all(row.val_source == parent_rows[0].val_source for row in rows),
        "NOTES.md",
        "val-tokens.npy is shorter than this schedule needs, so both arms hold the "
        f"same 2M tokens out of the same stream: {parent_rows[0].val_source}",
    )

    # The arm is only poolable because a row without run_config.mixed_precision is
    # fp32 by construction - the field arrived with autocast in 07fc36a and v1
    # predates it. Reading that absence as "unknown" refused the pool this arm exists
    # to make, which is how the guard came to be corrected; the check keeps the two
    # arms at one precision rather than trusting that they are.
    def _precisions(directory: Path) -> set[str]:
        values: set[str] = set()
        for ledger in sorted(directory.glob("*_seed*_results.jsonl")):
            for line in ledger.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    recorded = (row.get("run_config") or {}).get("mixed_precision")
                    values.add(str(recorded) if recorded else "off")
        return values

    audit.check(
        "§9 finalists: both arms' rows read as a single precision",
        {"off"},
        _precisions(parent_dir) | _precisions(arm_dir),
        "NOTES.md",
        "v1's rows carry no mixed_precision key at all (they predate 07fc36a) and are "
        "fp32 by construction; the rule's two readings are only comparable if the "
        "fresh blocks were trained the same way",
    )

    if len(rows) < 9:
        return

    # --- the measured record -------------------------------------------------
    # Recomputed with the same functions the decision renders from, so the branch
    # below cannot be transcribed by hand: the documented value is the one the
    # arm's decision.md carries. The six-block enumeration is exact (6^6 = 46,656
    # under the cap), so these are reproducible rather than sampled.
    pooled_rows = parent_rows + rows
    pooled_test = blocked_permutation_test(pooled_rows, FINALIST_ORDER_STEPS)
    outcome = {
        "steps": FINALIST_ORDER_STEPS,
        "lengths_present": [FINALIST_ORDER_STEPS],
        "blocked_test": pooled_test,
    }
    rule = finalist_order_decision(outcome, pooled_rows)
    audit.check(
        "§9 finalists: the pre-registered branch",
        "order-coupled",
        rule["branch"],
        "v1 decision.md",
        "the pooled test clears the threshold while the screening-free blocks "
        "neither separate the finalists nor agree on a winner, so the significance "
        "is the blocks that selected them",
    )
    audit.check("§9 finalists: pooled six-block p", 0.001286, rule["p_all"], "v1 decision.md")
    audit.check(
        "§9 finalists: pooled six-block floor", 0.0001286, rule["pooled_floor"],
        "v1 decision.md", "1/7776, against v1's 1/36",
    )
    audit.check("§9 finalists: screening-free p", 0.1111, rule["p_fresh"], "v1 decision.md")
    audit.check(
        "§9 finalists: screening-free floor", 0.02778, rule["fresh_floor"],
        "v1 decision.md", "1/36 over the three uncoupled blocks",
    )
    audit.check(
        "§9 finalists: condition results, in the declared order",
        [True, False, False],
        [row["met"] for row in rule["conditions"]],
        "v1 decision.md",
        "pooled clears, screening-free does not, and the top does not replicate",
    )
    audit.check(
        "§9 finalists: architectures finishing first somewhere in the six blocks",
        2,
        len(set(rule["block_tops"])),
        "v1 decision.md",
        f"block tops: {sorted(set(rule['block_tops']))}",
    )

    # The split check the rest of the record carries, on the rule that closed §9's open
    # item - the branch has to survive the loss it is read on, or the instruction to
    # carry the effect size but not the ranking does not. It does, on all three readings.
    # One of the three conditions the rule transcribes does not, and that is exactly the
    # clause the branch's explanation leans on: whether the screening-free blocks alone
    # clear the threshold. Both facts are checked, because recording only the first
    # would leave the reasoning behind the branch unguarded.
    for field, label, expected_p_all, expected_p_fresh in (
        ("final_train_loss", "final train loss", 82 / 7776, 2 / 36),
        ("mean_train_loss", "the trajectory average", 2 / 7776, 1 / 36),
    ):
        on_loss = [
            replace(entry, validation_loss=getattr(entry, field)) for entry in pooled_rows
        ]
        reading = finalist_order_decision(
            {
                "steps": FINALIST_ORDER_STEPS,
                "lengths_present": [FINALIST_ORDER_STEPS],
                "blocked_test": blocked_permutation_test(on_loss, FINALIST_ORDER_STEPS),
            },
            on_loss,
            # This loop derives the branch under a loss this test chose; the rule's own
            # reading field is checked once, below, rather than re-derived per branch.
            reading_check=False,
        )
        audit.check(
            f"§9 finalists: the branch holds on {label}",
            "order-coupled",
            reading["branch"],
            "v1 decision.md",
            "the third condition decides it in every reading - two winners top the six blocks",
        )
        audit.check(
            f"§9 finalists: pooled six-block p on {label}",
            expected_p_all,
            reading["p_all"],
            "v1 decision.md",
        )
        audit.check(
            f"§9 finalists: screening-free p on {label}",
            expected_p_fresh,
            reading["p_fresh"],
            "v1 decision.md",
            "above the declared 0.05 on the like-for-like pair, the three-block floor beyond it",
        )

    # The verdict must not read the rule's *presence* as its *result*. It did: the
    # pooled p - the very number the rule reads as the screening seeds - produced
    # "the finalists having already been confirmed on seeds never used in
    # screening" at the top of the artifact, directly above a section saying no
    # ranking is recommended. These three claims are what keep that from returning.
    rendered = best_available_summary(
        pooled_rows, sorted({row.seed for row in pooled_rows}), samples=2_000
    )
    rendered["finalist_order_decision"] = finalist_order_decision(
        rendered, pooled_rows, reading_check=False
    )
    headline, action = verdict(rendered)
    audit.check(
        "§9 finalists: the headline names which blocks established the effect",
        True,
        "SCREENING-FREE" in headline,
        "v1 decision.md headline",
        "the pooled label alone would repeat the over-claim the arm exists to rule out",
    )
    audit.check(
        "§9 finalists: the action does not claim a confirmed ordering",
        True,
        "already been confirmed" not in action,
        "v1 decision.md",
    )
    audit.check(
        "§9 finalists: the action carries no ranking into the next phase",
        True,
        "not a ranking" in action,
        "v1 decision.md",
    )

    # Stable branch, moving clause - the distinction the reading field's ``flipped`` list
    # exists for, and the reason a label-only check would have called this arm settled.
    ruled = finalist_order_decision(
        best_available_summary(pooled_rows, sorted({row.seed for row in pooled_rows}), samples=20_000),
        pooled_rows,
        samples=20_000,
    )
    stability = ruled["reading_stability"] or {}
    audit.check(
        "§9 finalists: the branch is the same on every loss reading",
        [],
        stability.get("moved"),
        "v1 decision.md",
    )
    flipped = (
        (stability.get("readings") or {}).get("mean_train_loss", {}).get("flipped") or []
    )
    audit.check(
        "§9 finalists: the screening-free clause is the one that moves",
        True,
        len(flipped) == 1
        and "screening-free blocks" in flipped[0]["condition"]
        and flipped[0]["met"],
        "v1 decision.md",
        (
            f"{flipped[0]['condition']}: {flipped[0]['value']}"
            if flipped
            else "nothing moved"
        ),
    )


def check_replication_rule(root: Path, audit: Audit) -> None:
    """The pre-registered rule's branch, computed from the same outcome it renders from."""
    from act.search.architecture_report import best_available_summary

    pooled = pooled_confirmation_results(root)
    outcome = best_available_summary(pooled, sorted({r.seed for r in pooled}))
    rule = replication_decision(outcome)
    audit.check(
        "§2c: pre-registered branch",
        "REPLICATES, INTERACTION RESOLVES",
        rule["label"],
        "§2c",
    )

    # The phase's central attribution, re-read on the other losses the same rows carry.
    # The branch moves on the trajectory average, and the *condition* that moves is the
    # magnitude ratio rather than any test - so the record names it, because "the
    # attribution failed" and "the attribution is unchanged, read on a loss the ratio was
    # never declared on" are the same label and very different claims.
    ruled = replication_decision(outcome, pooled, samples=20_000)
    stability = ruled["reading_stability"] or {}
    audit.check(
        "§2c: the record names the loss reading that moves the branch",
        ["mean_train_loss"],
        stability.get("moved"),
        "§2c",
        "the same rule, same rows, only the loss field substituted",
    )
    flipped = (
        (stability.get("readings") or {}).get("mean_train_loss", {}).get("flipped") or []
    )
    audit.check(
        "§2c: the condition that moves is the magnitude ratio, not a test",
        1,
        len(flipped),
        "§2c",
        (
            f"{flipped[0]['condition']} stops holding ({flipped[0]['value']})"
            if flipped
            else "nothing moved"
        ),
    )
    audit.check(
        "§2c: the ratio is the clause that moves, at 1.24x the declared 1.5",
        True,
        bool(flipped) and "1.5" in flipped[0]["condition"] and "0.2255" in flipped[0]["value"],
        "§2c",
        "both main effects stay significant with the same signs, at the design floor",
    )
    audit.check(
        "§2c: the rule's own seed-sign condition is met",
        True,
        all(row["met"] for row in rule["conditions"] if "same sign" in row["condition"]),
        "§2c",
    )
    audit.check("§2c pooled: best architecture", "xlohi_D5_H896_E16_A2_W384", outcome["best"], "§2c")
    audit.check("§2c pooled: spread", 0.3018, outcome["architecture_spread"], "§2c")
    audit.check(
        "§2c pooled: spread in seed-noise units", 15.28, outcome["sigmas"], "§2c", "README headline"
    )


def check_power_study(root: Path, audit: Audit, *, quick: bool) -> None:
    """§9a's size condition: what the affordable §11 comparison can and cannot see.

    The record's fourth precondition is a power figure, not a measured loss, so it is
    recomputed from the same population and noise the study reads out of the ledgers.
    The power *rates* are checked as orderings rather than as decimals: they are
    deterministic given the seeds, but the record quotes them to two places and a
    relative tolerance on a 0.04 rate is not a meaningful test.
    """
    population, noise = candidate_population(root, "arch-zoo-100m-v1", 400)
    audit.check(
        "§9a: the candidate spread the power is computed from",
        0.7411,
        max(population) - min(population),
        "§9a",
    )
    audit.check("§9a: the per-run seed std it is computed against", 0.0390, noise, "§9a")

    # Every power figure the check reads, computed up front and in parallel. Each
    # call is an independent Monte-Carlo run seeded inside ``power_at`` (seed=0), so
    # the numbers are identical to calling them one by one - only the wall clock
    # changes: this check was 27 s of the audit's full mode, bounded by nothing
    # but the serial loop.
    specs = [(0.0, "shift-all", "mean", 13, 2), (0.30, "shift-all", "mean", 13, 2), (0.20, "shift-all", "mean", 13, 2)]
    if not quick:
        specs += [
            (0.15, "shift-all", "mean", 26, 2),
            (0.10, "shift-all", "mean", 26, 2),
            (0.10, "shift-all", "mean", 13, 2),
            (0.10, "shift-all", "mean", 13, 3),
            (0.10, "shift-all", "mean", 13, 4),
        ]
    powers = _powers_in_parallel(population, noise, specs)

    def power(
        advantage: float,
        *,
        set_size: int = 13,
        blocks: int = 2,
        model: str = "shift-all",
        statistic: str = "mean",
    ) -> float:
        return powers[(advantage, model, statistic, set_size, blocks)]

    audit.check(
        "§9a: 13 per set rejects a true null only at the nominal rate",
        True,
        power(0.0) < 0.08,
        "§9a",
        "the power table's own null row",
    )
    audit.check(
        "§9a: 80% power is reached at 0.30 nats, and not at 0.20",
        True,
        power(0.30) >= 0.8 and power(0.20) < 0.8,
        "§9a",
    )
    if quick:
        return
    audit.check(
        "§9a: 26 per set reaches 80% power at 0.155 nats",
        True,
        power(0.15, set_size=26) > 0.7 and power(0.10, set_size=26) < 0.5,
        "§9a",
    )
    audit.check(
        "§9a: more seeds are not the lever",
        True,
        all(abs(power(0.10, blocks=blocks) - power(0.10)) < 0.08 for blocks in (3, 4)),
        "§9a",
        "2, 3 and 4 seeds agree at a 0.10-nat advantage",
    )


def _power_for(args: tuple) -> tuple[tuple, float]:
    population, noise, spec = args
    advantage, model, statistic, set_size, blocks = spec
    return spec, power_at(
        population,
        advantage=advantage,
        model=model,
        statistic=statistic,
        set_size=set_size,
        blocks=blocks,
        noise=noise,
        replicates=200,
        samples=2_000,
    )


def _powers_in_parallel(
    population: list[float], noise: float, specs: list[tuple]
) -> dict[tuple, float]:
    import concurrent.futures

    jobs = [(population, noise, spec) for spec in specs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        return dict(pool.map(_power_for, jobs))


def check_space_typicality(root: Path, audit: Audit) -> None:
    """§9a's first precondition: the curated sets carry no location advantage.

    An equal-compute comparison of manual against random is only informative if the
    manual arm is a *fair* manual selection. If the hand-curated zoos already sat in
    the region §2c later measured to be good, "manual beats random" would measure
    hindsight rather than judgement and the whole comparison would be circular - so
    this table is the condition the section rests on before any hours are spent, and
    it is the one table in §9a no check touched. Recomputed from the zoo definitions
    against the same enumerated population the tool builds at its own 4,000 draws.
    """
    population = population_structure(
        target_params=78_000_000, tolerance=0.05, context_size=1024, vocab_size=8192
    )
    base = sample_statistics(population)
    audit.check(
        "§9a population: cells within +/-5% of 78M",
        1059,
        len(population),
        "§9a",
        "the null the curated sets are read against",
    )
    audit.check("§9a population: depth mean", 8.97, base["depth_mean"], "§9a")
    audit.check("§9a population: depth spread", 3.35, base["depth_spread"], "§9a")
    audit.check("§9a population: hidden mean", 718, base["hidden_size_mean"], "§9a")
    audit.check("§9a population: hidden spread", 143, base["hidden_size_spread"], "§9a")

    # The table row by row. The percentile decides the non-circularity condition - a
    # set pinned to one extreme on a stat is a set that is distinguishable from a
    # random draw of its size - while the value beside it is what a reader compares
    # against the population row, so both are checked rather than only one.
    documented = [
        (
            "v1",
            "arch-zoo-100m-v1",
            "13 hand-authored families, depths 8-12",
            [("depth mean", "depth_mean", 9.69, 83), ("depth spread", "depth_spread", 2.82, 16),
             ("hidden mean", "hidden_size_mean", 684, 19), ("hidden spread", "hidden_size_spread", 151, 64)],
        ),
        (
            "v2",
            "arch-zoo-100m-v2",
            "8 manual matched-total designs",
            [("depth mean", "depth_mean", 9.38, 68), ("depth spread", "depth_spread", 4.39, 96),
             ("hidden mean", "hidden_size_mean", 680, 22), ("hidden spread", "hidden_size_spread", 194, 98)],
        ),
        (
            "v3",
            "arch-zoo-100m-v3-crossed",
            "8 designed factorial - the contrast row, not a manual selection",
            [("depth mean", "depth_mean", 9.50, 72), ("depth spread", "depth_spread", 5.14, 100),
             ("hidden mean", "hidden_size_mean", 704, 42), ("hidden spread", "hidden_size_spread", 219, 100)],
        ),
    ]
    for label, arm, detail, cells in documented:
        sample = structure_of_set(root / arm / "zoo_definition.json")
        result = typicality(sample, population, draws=4000, seed=0)
        for stat, key, value, percentile in cells:
            audit.check(f"§9a {label}: {stat}", value, result[key]["value"], "§9a", detail if stat.startswith("depth mean") else "")
            # Compared as the tool renders it. A percentile is a rank expressed as a
            # whole percentage - the tool prints it with ``:.0f`` and the record quotes
            # that - so a relative tolerance is the wrong test on a small rank (5e-3 of
            # 16 is 0.08, a third of a draw) and the exact integer is the right one: a
            # rank that moved by a whole point fails, one that moved within its own
            # rendering does not, which is as strong as the record can be.
            audit.check(
                f"§9a {label}: {stat} percentile",
                percentile,
                round(result[key]["percentile"]),
                "§9a",
                f"computed {result[key]['percentile']:.2f}",
            )


def check_set_comparison_coverage(root: Path, audit: Audit, *, quick: bool) -> None:
    """§9a's coverage form: why the set *mean* is the pre-registered statistic.

    §9a makes the set-mean form primary because the *coverage* form - curation finds a
    better winner rather than lifting the whole set - is invisible at every size the
    phase prices. That is a property of the shipped test against the phase's own
    measured population rather than a loss, and it is the only reason the
    pre-registered statistic is the one it is, so it is measured here rather than
    argued: a 0.60-nat better winner is four times the effect the mean form is priced
    at and larger than the whole candidate spread, and the same statistic that cannot
    see it does see a 0.30-nat set-wide shift. Rates are checked as orderings, like
    the mean rows, because a rate is a property and a two-decimal quote is not a
    measurement; the three sizes are the ones the record prices, including the 52-per-
    set form whose 4.78 GPU-hours is the largest the section quotes.
    """
    population, noise = candidate_population(root, "arch-zoo-100m-v1", 400)
    specs = [(0.60, "shift-best", "best", 13, 2), (0.30, "shift-all", "best", 13, 2)]
    if not quick:
        specs += [
            (0.60, "shift-best", "best", 26, 2),
            (0.60, "shift-best", "best", 52, 2),
            (0.30, "shift-best", "best", 13, 2),
            (0.00, "shift-all", "best", 13, 2),
            (0.00, "shift-all", "worst", 13, 2),
        ]
    powers = _powers_in_parallel(population, noise, specs)

    def power(advantage: float, model: str, statistic: str, set_size: int = 13) -> float:
        return powers[(advantage, model, statistic, set_size, 2)]

    audit.check(
        "§9a: a 0.60-nat better winner is invisible at 13 per set",
        True,
        power(0.60, "shift-best", "best") < 0.08,
        "§9a",
        f"power {power(0.60, 'shift-best', 'best'):.3f} on the best statistic",
    )
    audit.check(
        "§9a: the same statistic sees a 0.30-nat set-wide shift",
        True,
        power(0.30, "shift-all", "best") >= 0.8,
        "§9a",
        f"power {power(0.30, 'shift-all', 'best'):.3f} - the contrast that makes the row above informative",
    )
    if quick:
        return
    audit.check(
        "§9a: and 26 candidates per set do not buy the coverage form",
        True,
        power(0.60, "shift-best", "best", set_size=26) < 0.08,
        "§9a",
        f"power {power(0.60, 'shift-best', 'best', set_size=26):.3f}",
    )
    audit.check(
        "§9a: nor do the 52 per set that cost 4.78 GPU-hours",
        True,
        power(0.60, "shift-best", "best", set_size=52) < 0.08,
        "§9a",
        f"power {power(0.60, 'shift-best', 'best', set_size=52):.3f}",
    )
    audit.check(
        "§9a: doubling the better winner's advantage does not move the rate",
        True,
        abs(power(0.30, "shift-best", "best") - power(0.60, "shift-best", "best")) < 0.03,
        "§9a",
        f"{power(0.30, 'shift-best', 'best'):.3f} at 0.30 against "
        f"{power(0.60, 'shift-best', 'best'):.3f} at 0.60 - the form is unsensitive, not merely underpriced",
    )
    audit.check(
        "§9a: the best and worst null rows are at the nominal rate",
        True,
        power(0.00, "shift-all", "best") < 0.08 and power(0.00, "shift-all", "worst") < 0.08,
        "§9a",
        f"{power(0.00, 'shift-all', 'best'):.3f} / {power(0.00, 'shift-all', 'worst'):.3f}",
    )


def check_horizon_10x(root: Path, audit: Audit) -> None:
    """Does the crossed attribution survive 10x the training?

    The arm re-trains the crossed factorial's *byte-identical* candidate set at 12,000
    steps instead of 1,200 on two seeds, so this is the one place in the record where
    an effect is measured at a length a real training budget would occupy. It is read
    by ``horizon_decision``, and every number below is recomputed from its own ledgers
    rather than quoted from the decision it produced.

    The preconditions come first: the rule is declared on the 12,000-step rows while a
    1,200-step anchor sits in the same directory, so an arm that lost its horizon and
    kept its anchor would otherwise have every claim below silently re-read at the
    wrong length - which is what the arm's own first attempt did.
    """
    results = arm_results(root, "arch-zoo-100m-v3-crossed-horizon10x")
    audit.check("horizon: runs (8 candidates x 2 lengths x 2 seeds)", 32, len(results), "arm ledgers")
    audit.check("horizon: seeds", [42, 43], sorted({r.seed for r in results}), "arm ledgers")
    audit.check("horizon: lengths", [1200, 12000], sorted({r.steps for r in results}), "arm ledgers")

    by_length = spread_by_length(results)
    documented = {
        1200: (0.3085, 0.0118, 26.16),
        12000: (0.1059, 0.0056, 18.88),
    }
    for steps, (spread, std, sigmas) in documented.items():
        row = by_length[str(steps)]
        audit.check(f"§3 horizon {steps}: spread", spread, row["spread"], "decision.md")
        audit.check(f"§3 horizon {steps}: seed std", std, row["within_seed_std"], "decision.md")
        audit.check(f"§3 horizon {steps}: spread in noise units", sigmas, row["sigmas"], "decision.md")

    # §3's decay is fitted over 400->1200. This is the same quantity at 10x the
    # horizon, and the reading is that it decays *slower* than §3 extrapolates - so
    # the extrapolation is an over-estimate of how fast an effect fades, which is the
    # direction that matters for anyone sizing a budget from it.
    decay = by_length["decay"]
    audit.check("§3 horizon: spread shrink 1200->12000", 2.91, decay["spread_shrink"], "decision.md")
    audit.check("§3 horizon: spread shrink per doubling", 1.38, decay["per_doubling"], "decision.md")
    audit.check(
        "§3 horizon: decays slower than §3's 1.65 per doubling",
        True,
        decay["per_doubling"] < 1.65,
        "§3",
        "the 1200-step decay rate extrapolates to more decay than 10x training shows",
    )
    # The phase-relevant reading is not the spread in nats but its size against seed
    # noise: at 1200 steps this arm's spread is 26x its own seed std and at 12,000 it
    # is still 18.9x, so the architecture effect does not fade into noise.
    audit.check(
        "§3 horizon: still far above seed noise, so it does not wash out",
        True,
        decay["sigmas_at_last"] > 5.0,
        "decision.md",
        f"{decay['sigmas_at_first']:.2f} -> {decay['sigmas_at_last']:.2f} seed-noise units",
    )

    seeds = sorted({r.seed for r in results})
    decision = horizon_decision(best_available_summary(results, seeds))
    audit.check("§2c horizon: the rule reaches a branch", True, bool(decision.get("available")), "HORIZON_RULE")
    audit.check("§2c horizon: branch", "shallow-persists", decision.get("branch"), "HORIZON_RULE")

    # The phase's headline branch, re-read on the other two losses the same rows carry.
    # It holds on all three with no condition moving, which is the other half of the
    # reading check: a field that only ever reported movement would be reporting the
    # check rather than the result.
    ruled = horizon_decision(best_available_summary(results, seeds), results)
    stability = ruled["reading_stability"] or {}
    audit.check(
        "§2c horizon: the branch is the same on every loss reading",
        [],
        stability.get("moved"),
        "decision.md",
        "held-out loss, final training loss and the trajectory average all agree",
    )
    audit.check(
        "§2c horizon: no condition moves under any of them",
        True,
        all(not reading["flipped"] for reading in (stability.get("readings") or {}).values()),
        "decision.md",
    )

    contrast = crossed_contrast(results, 12000, seeds=seeds)
    depth = contrast["main"]["depth"]
    width = contrast["main"]["hidden_size"]
    audit.check("§2c horizon: depth main effect", 0.0209, depth["nats"], "decision.md")
    audit.check("§2c horizon: depth p (exact over 1296 assignments)", 0.003086, depth["p"], "decision.md")
    audit.check(
        "§2c horizon: depth keeps its sign (shallow still wins)",
        True,
        depth["nats"] > 0,
        "decision.md",
        "the finding the arm exists to test",
    )
    audit.check("§2c horizon: hidden_size main effect", -0.0645, width["nats"], "decision.md")
    audit.check("§2c horizon: hidden_size p (at the 1296-assignment floor)", 0.001543, width["p"], "decision.md")
    audit.check("§2c horizon: hidden_size at the design floor", True, width["at_floor"], "decision.md")
    audit.check("§2c horizon: interaction size", -0.0090, depth["interaction_nats"], "decision.md")
    audit.check(
        "§2c horizon: interaction at its 2-seed floor",
        0.5,
        depth["interaction_p_seed_blocked"],
        "decision.md",
        "2 / 2^2, so two seeds can neither confirm nor exclude it",
    )
    audit.check(
        "§2c horizon: every seed agrees on the interaction sign",
        True,
        len({value > 0 for value in depth["interaction_seed_contrasts"]}) == 1,
        "decision.md",
    )

    # The robustness story the crossed arm states has to hold at 10x the horizon too,
    # and the split check matters *more* here: a longer schedule is where a difference
    # in how much each architecture overfits would widen. Both main effects keep their
    # signs on training loss and stay significant, so the attribution is about the
    # optimisation rather than about where the validation tokens were cut.
    as_train = crossed_contrast(
        [replace(entry, validation_loss=entry.final_train_loss) for entry in results],
        12000,
    )["main"]
    for gene, held_out in (("depth", depth), ("hidden_size", width)):
        audit.check(
            f"§2c horizon: {gene} not a holdout-split artifact (training loss)",
            True,
            as_train[gene]["p"] < 0.01 and (as_train[gene]["nats"] > 0) == (held_out["nats"] > 0),
            "decision.md",
            f"on final train loss {as_train[gene]['nats']:+.4f} nats at p={as_train[gene]['p']:.4g}",
        )

    # One further check the horizon arm can carry and one it cannot, and the record
    # states both: the spread is not one candidate's doing, while the crossed
    # attribution is not checkable this way at 2 candidates per cell. The refusal is a
    # supported outcome, so it is checked as one rather than left unmentioned.
    names = sorted({entry.name for entry in results})
    leave_one_out = [
        [entry for entry in results if entry.name != dropped] for dropped in names
    ]
    worst = max(
        blocked_permutation_test(reduced, 12000, samples=20_000)["p"]
        for reduced in leave_one_out
    )
    audit.check(
        "§2c horizon: spread survives dropping any one architecture",
        True,
        worst < 0.01,
        "§8",
        f"worst leave-one-out p={worst:.4g} over 20k draws, against the 0.05 threshold",
    )
    audit.check(
        "§2c horizon: the crossed attribution refuses leave-one-out on every candidate",
        len(names),
        sum(
            1
            for reduced in leave_one_out
            if not crossed_contrast(reduced, 12000)["available"]
        ),
        "decision.md",
        "7 rows cannot fill four cells balanced on both seeds",
    )

    # Two seeds is arithmetic here rather than caution: the re-split test is
    # two-sided, so one seed's 36 assignments floor its p at 2/36 = 0.0556 - above the
    # 0.05 threshold. A single-seed record of this arm could not have stated a verdict.
    single = crossed_contrast(results, 12000, seeds=[seeds[0]])
    audit.check(
        "§2c horizon: one seed's re-split assignments",
        36,
        single["main"]["depth"]["assignments"],
        "HORIZON_RULE",
    )
    audit.check(
        "§2c horizon: one seed's p floor is above the 0.05 threshold",
        2 / 36,
        single["main"]["depth"]["min_achievable_p"],
        "HORIZON_RULE",
        "so a single seed cannot reach significance in this design at all",
    )

    ordering = rank_stability(results)[0]
    # The record states this to two places ("0.90"), so the tolerance absorbs that
    # rounding - half a unit in the last place, 0.006 against 0.9 - rather than
    # pretend the documented value carries a fourth significant figure.
    audit.check(
        "§3 horizon: Spearman 1200->12000",
        0.90,
        ordering["spearman"],
        "decision.md",
        tolerance=0.006,
    )
    audit.check(
        "§3 horizon: the winner is NOT preserved across 10x",
        False,
        bool(ordering["winner_preserved"]),
        "decision.md",
        f"{ordering['best_at_from']} -> {ordering['best_at_to']}",
    )

    # The precision offset is what licenses reading fp16 rows as evidence about
    # architecture at all, so it is checked against the size of the effect it carries
    # rather than only against its own value.
    offset = precision_offset(
        results,
        arm_results(root, "arch-zoo-100m-v3-crossed"),
        steps=1200,
        reference_label="arch-zoo-100m-v3-crossed",
    )
    audit.check("§3 horizon: fp16 vs fp32 offset, mean", -0.0030, offset["mean_delta"], "decision.md")
    audit.check(
        "§3 horizon: the offset is smaller than the effect it carries",
        True,
        abs(offset["mean_delta"]) < abs(depth["nats"]),
        "decision.md",
        "otherwise fp16 would be measuring its own arithmetic",
    )

    # The search program confirms finalists at the horizon it trains for, and this arm
    # is where that horizon's noise was measured - so the promotion threshold a 12,000-
    # step confirmation would use is checkable here. It borrows the 1,200-step std
    # (the table of measured stds ends there), which over-estimates this arm's measured
    # noise at that length by a factor the record quotes. The factor is computed from
    # the arm's own rows rather than from a printed decimal, so the claim cannot drift
    # away from the measurement it is about.
    audit.check(
        "§9 horizon: a 12,000-step threshold borrows the 1,200-step std",
        1200,
        seed_std_measured_at_steps(12000),
        "§9",
        "the measured-std table ends at 1,200 steps",
    )
    audit.check(
        "§9 horizon: that borrow over-estimates the measured noise by",
        2.64,
        seed_std_for_steps(12000) / by_length["12000"]["within_seed_std"],
        "§9",
        "safe for a promotion decision, costly in seeds",
    )

    # A phase of its own: the arm's NOTES opens a horizon phase with its own cap, on
    # Kaggle rather than the local card, so this is deliberately *not* folded into
    # §10's closed 23.632 total - the overrun it did not extend.
    cost = search_cost(results, 8)
    audit.check("horizon phase: runs", 32, cost["runs_completed"], "arm NOTES")
    audit.check("horizon phase: GPU-hours", 9.22, cost["wall_clock_hours"], "arm NOTES")
    audit.check(
        "horizon phase: inside its own 15 GPU-h cap",
        True,
        cost["wall_clock_hours"] < 15.0,
        "arm NOTES",
        "a separate cap, so it does not extend §10's overrun by drift",
    )

    # The search program's last step, priced. The loop §10 quotes confirms its
    # finalists at 1,200 steps - the length this phase measured at - while §9
    # specifies the horizon the search actually trains for, which no arm had ever run
    # and so had never been priced. Both lengths here are measured on one design, and
    # the per-run cost is linear in steps between them, which is what licenses the
    # local extrapolation rather than assuming it.
    stages = cost["by_stage"]
    per_run_1200 = stages["1200"]["elapsed_hours"] / stages["1200"]["runs"]
    per_run_12000 = stages["12000"]["elapsed_hours"] / stages["12000"]["runs"]
    audit.check("§10 horizon: a 1,200-step run costs (Kaggle fp16)", 0.0523, per_run_1200, "arm ledgers")
    audit.check("§10 horizon: a 12,000-step run costs (Kaggle fp16)", 0.524, per_run_12000, "arm ledgers")
    audit.check(
        "§10 horizon: cost is linear in steps over 1,200->12,000",
        10.016,
        per_run_12000 / per_run_1200,
        "arm ledgers",
        "10x the steps for 10.016x the time, which is what licenses the local extrapolation",
    )
    finalists = 8 * 3
    # The loop's own halves, at the rates §10 quotes and from the ledgers those rates
    # were measured on. Both are pooled means: 400 steps over the phase's runs at that
    # length, 1,200 over v2's flat ones. The record quotes them to three decimals with
    # a tilde, so they carry half a unit in the last quoted place, like a rounded
    # percentile.
    screened = [
        row
        for arm in ("arch-zoo-100m-v1", "arch-zoo-100m-v2-horizon")
        for row in arm_results(root, arm)
        if row.steps == 400 and row.elapsed_s > 0
    ]
    rate_400 = sum(row.elapsed_s for row in screened) / len(screened) / 3600
    flat = [
        row
        for row in arm_results(root, "arch-zoo-100m-v2")
        if row.steps == 1200 and row.elapsed_s > 0
    ]
    rate_1200 = sum(row.elapsed_s for row in flat) / len(flat) / 3600
    audit.check(
        "§10: a 400-step run on this card",
        0.046,
        rate_400,
        "§10",
        f"pooled over the {len(screened)} runs the phase screened at that length",
        tolerance=0.0005 / 0.046,
    )
    audit.check(
        "§10: a 1,200-step run on this card",
        0.133,
        rate_1200,
        "§10",
        f"v2's {len(flat)} flat runs at that length",
        tolerance=0.0005 / 0.133,
    )
    # The composition, in the record's own quoted rates: screening 100x3 at 400 steps,
    # then one confirmation of 8 finalists x 3 seeds. Which length that confirmation
    # runs at is a *substitution* and not an addition - the loop screens and then
    # confirms, so a 12,000-step confirmation replaces the 1,200-step one. These two
    # horizon totals are the correction of a double count: they were quoted as 29.6
    # and ~49 until re-derived, each having added the horizon confirmation to the
    # complete 1,200-step loop and so paid twice for the same 24 finalists.
    screening = 100 * 3 * 0.046
    confirm_1200 = finalists * 0.133
    local_per_run_12000 = 0.133 * 10
    audit.check(
        "§10 loop: the screening half at 400 steps",
        13.80,
        screening,
        "§10",
        "100 x 3 at the measured 400-step rate",
    )
    audit.check("§10 loop: the confirmation at 1,200 steps", 3.19, confirm_1200, "§10")
    audit.check(
        "§10 loop: the quoted 17 GPU-hours",
        17,
        screening + confirm_1200,
        "§10",
        "screening plus the 1,200-step confirmation: 13.80 + 3.19",
    )
    audit.check(
        "§10 loop: confirming 8 finalists x 3 seeds at 12,000, Kaggle fp16",
        12.57,
        finalists * per_run_12000,
        "§10",
        "the length that replaces the loop's 1,200-step confirmation",
    )
    audit.check(
        "§10 loop: the same confirmation on the local card (extrapolated)",
        31.92,
        finalists * local_per_run_12000,
        "§10",
    )
    audit.check(
        "§10 loop: the loop at a 12,000-step horizon, on Kaggle",
        26.4,
        screening + finalists * per_run_12000,
        "§10",
        "13.80 + 12.57 - the confirmation replaces the 1,200-step one rather than joining it",
    )
    audit.check(
        "§10 loop: the loop at a 12,000-step horizon, on this card",
        45.7,
        screening + finalists * local_per_run_12000,
        "§10",
        "13.80 + 31.92, the same substitution",
    )
    # The composition itself, from the driver's own planner rather than from the
    # paragraph: `--plan screen` is *one* screen stage and *one* confirmation stage, so
    # a 12,000-step confirmation replaces the 1,200-step one rather than joining it.
    # Without this the corrected totals would rest on prose alone, and a re-added
    # confirmation term is exactly as consistent with its own arithmetic as the double
    # count was - which is how it survived three stretches of checking.
    import arch_zoo_screen

    loop = arch_zoo_screen.parse_args(
        [
            "--plan", "screen",
            "--design", "random",
            "--candidates", "100",
            "--screen-seeds", "42,43,44",
            "--finalist-seeds", "42,43,44",
            "--stage1-steps", "400",
            "--stage3-steps", "12000",
            "--keep-stage3", "8",
            "--budget-hours", "1000",
        ]
    )
    planned = arch_zoo_screen.planned_stages(loop, loop.candidates)
    labels = [stage["label"] for stage in planned]
    audit.check(
        "§10 loop: the driver's plan for this loop is two stages",
        True,
        labels == ["screen", "confirmation"],
        "driver",
        f"{labels}",
    )
    audit.check(
        "§10 loop: the stage whose length varies is the confirmation",
        True,
        planned[0]["steps"] == 400 and planned[1]["steps"] == 12000,
        "driver",
        f"screen at {planned[0]['steps']}, confirmation at {planned[1]['steps']}",
    )
    audit.check(
        "§10 loop: the plan's runs (100 x 3 screened, 8 x 3 confirmed)",
        324,
        arch_zoo_screen.plan_cost(loop, planned)["planned_runs"],
        "driver",
    )
    audit.check(
        "§10 loop: the platform ratio on the step that dominates it",
        2.54,
        local_per_run_12000 / per_run_12000,
        "§10",
    )


def check_gate5_transfer(root: Path, audit: Audit) -> None:
    """§5.63's transfer rehearsal, read against the record it wrote.

    The section claims a *relationship* between two models - the fresh path keeps the
    topology and replaces every trained value, the restore path does not - and the
    rehearsal's own tests recompute that from a real checkpoint. What the audit pins here is
    that the numbers the report quotes are the numbers in the record, because the failure
    this section exists to prevent is a number being read as a fresh-architecture result
    when it came through the weights-carrying path.
    """
    record = json.loads(
        (root / "study-summaries" / "gate5-transfer-rehearsal.json").read_text()
    )
    session = record["session"]
    transferred = record["transferred"]
    paths = record["paths"]
    audit.check("§5.63: the rehearsal session's parameters", 20_768, session["parameter_count"], "§5.63")
    audit.check("§5.63: parameters transferred", 20, transferred["parameters"], "§5.63")
    audit.check(
        "§5.63: parameters differing from the published ones",
        20,
        transferred["parameters_differing"],
        "§5.63",
    )
    audit.check(
        "§5.63: seed-sensitive parameters",
        15,
        transferred["seed_sensitive_parameters"],
        "§5.63",
    )
    audit.check(
        "§5.63: normalization scales a seed cannot move",
        5,
        len(transferred["seed_insensitive_parameters"]),
        "§5.63",
    )
    audit.check(
        "§5.63: largest difference from the published weights",
        0.125166,
        transferred["max_abs_difference"],
        "§5.63",
    )
    audit.check(
        "§5.63: the restore path reproduces the published weights exactly",
        True,
        paths["restore_reproduces_published_exactly"],
        "§5.63",
    )
    audit.check(
        "§5.63: the fresh and restored paths are distinguishable",
        True,
        paths["paths_are_distinguishable"],
        "§5.63",
    )
    audit.check(
        "§5.63: every built-in rehearsal check holds",
        True,
        all(record["built_in_checks"].values()),
        "§5.63",
    )


def check_dev_clause_anchors(root: Path, audit: Audit) -> None:
    """§5.66's dev-fidelity clause anchors, read against the record they were written from.

    The section's prose quotes three kinds of number and all three are audited here: the
    replication the anchors are gated on (12/12 against a bar of 10, with section 5.40's
    means beside this block's), the anchor column itself (each clause's z and its firing
    rate, plus the level under no effect), and the verdict's own clause arithmetic read off
    the rows (the three win counts and the label). A reader checking the section against
    its artifact is doing what this function does.
    """
    payload = json.loads(
        (root / "study-summaries" / "dev-clause-anchor.json").read_text()
    )
    replication = payload["replication_check"]
    clauses = payload["clauses"]
    reading = payload["verdict_reading_at_dev_fidelity"]

    audit.check("§5.66: fresh seeds in the block", 12, len(payload["seeds"]), "§5.66")
    audit.check(
        "§5.66: seeds with the null arm lowest of the three",
        12,
        replication["seeds_with_null_lowest"],
        "§5.66",
    )
    audit.check("§5.66: the ordering bar", 10, replication["bar"], "§5.66")
    audit.check(
        "§5.66: null - adaptive on these fresh seeds",
        -0.1262,
        replication["this_block"]["null_minus_adaptive_mean"],
        "§5.66",
    )
    audit.check(
        "§5.66: null - random on these fresh seeds",
        -0.1213,
        replication["this_block"]["null_minus_random_mean"],
        "§5.66",
    )
    audit.check(
        "§5.66: section 5.40's null - adaptive, quoted beside it",
        -0.1355,
        replication["section_5_40_measurement"]["null_minus_adaptive_mean"],
        "§5.66",
    )
    audit.check(
        "§5.66: section 5.40's null - random, quoted beside it",
        -0.1457,
        replication["section_5_40_measurement"]["null_minus_random_mean"],
        "§5.66",
    )
    for label, documented_z, documented_rate in (
        ("harm_guard_spread", 0.039, 0.0249),
        ("pool_matched_control", 0.128, 0.0428),
        ("null_clause_spread", 1.489, 0.9561),
    ):
        audit.check(
            f"§5.66: the {label} anchor z",
            documented_z,
            clauses[label]["anchor_z"],
            "§5.66",
        )
        audit.check(
            f"§5.66: the {label} firing rate at its own z",
            documented_rate,
            clauses[label]["firing_rate_at_anchor_z"],
            "§5.66",
        )
        audit.check(
            f"§5.66: the {label} level under no effect",
            0.0193,
            clauses[label]["level_without_effect"],
            "§5.66",
        )
        audit.check(
            f"§5.66: the {label} comparison arm's wins",
            {
                "harm_guard_spread": 7,
                "pool_matched_control": 7,
                "null_clause_spread": 12,
            }[label],
            clauses[label]["comparison_wins"],
            "§5.66",
        )
        audit.check(
            f"§5.66: the {label} bar", 10, clauses[label]["limit"], "§5.66"
        )
    # The verdict's own arithmetic, which the section's table quotes.
    audit.check(
        "§5.66: adaptive beats churn", 5, reading["adaptive_wins_vs_churn"], "§5.66"
    )
    audit.check(
        "§5.66: the loss-blind arm beats churn",
        5,
        reading["loss_blind_wins_vs_churn"],
        "§5.66",
    )
    audit.check(
        "§5.66: adaptive beats the null arm", 0, reading["adaptive_wins_vs_null"], "§5.66"
    )
    audit.check(
        "§5.66: the harm guard clears", True, reading["harm_guard_clear"], "§5.66"
    )
    audit.check(
        "§5.66: the section 5.5 clause does not pass its gate",
        False,
        reading["control_passes_gate"],
        "§5.66",
    )
    audit.check(
        "§5.66: the no-edge premise is satisfied",
        True,
        reading["indistinguishable"],
        "§5.66",
    )
    audit.check(
        "§5.66: the label under the verdict's own precedence",
        "PASS_COST_ONLY_NO_DEMONSTRATED_EDGE",
        reading["label_if_the_declared_block_read_like_this"],
        "§5.66",
    )
    # The structural property the section records, which limits its own table.
    audit.check(
        "§5.66: the churn arm is identical across all three pair roots",
        True,
        payload["loss_blind_invariance"]["churn_identical_across_pair_roots"],
        "§5.66",
    )
    audit.check(
        "§5.66: the anchors are gated on a reproduced ordering",
        True,
        payload["built_in_checks"]["the_anchors_are_read_only_from_a_reproduced_ordering"],
        "§5.66",
    )


def check_width_pilot(root: Path, audit: Audit) -> None:
    """§5.67's development-fidelity width pilot, read against its committed reading.

    The section quotes a complete paired block rather than a single number: the pair
    count, the win count against its bar, the mean and spread of the paired differences,
    the sign test's level, and the schedule both arms actually walked. All of them are
    read from the reader's own output, so a hand-edited reading or a drifted record set
    fails here instead of printing a plausible paragraph.
    """
    payload = json.loads((root / "width-pilot" / "reading.json").read_text())
    comparison = payload["comparison"]
    schedule = payload["arm_schedule"]

    audit.check("§5.67: complete pairs", 12, len(payload["complete_pairs"]), "§5.67")
    audit.check("§5.67: the registered bar", 10, comparison["bar_wins"], "§5.67")
    audit.check("§5.67: the adaptive rule's wins", 1, comparison["wins"], "§5.67")
    audit.check("§5.67: losses", 11, comparison["losses"], "§5.67")
    audit.check("§5.67: mean delta", 0.058707, comparison["mean_delta"], "§5.67")
    audit.check("§5.67: paired SD", 0.046951, comparison["paired_sd"], "§5.67")
    audit.check("§5.67: the sign test's level", 0.019287, payload["sign_test_alpha"], "§5.67")
    audit.check("§5.67: the one winning seed", [71003], [row["seed"] for row in payload["per_seed"] if row["winner"] == "width"], "§5.67")
    audit.check("§5.67: wider arm's accepted events", 33, schedule["width"]["accepted"], "§5.67")
    audit.check("§5.67: wider arm's events", 36, schedule["width"]["events"], "§5.67")
    audit.check("§5.67: seeds ending at width 704", 9, schedule["width"]["final_widths"]["704"], "§5.67")
    audit.check("§5.67: coin arm's accepted events", 16, schedule["width_random"]["accepted"], "§5.67")
    audit.check("§5.67: coin arms ending at width 448", 6, schedule["width_random"]["final_widths"]["448"], "§5.67")
    audit.check("§5.67: protocol deviations", 0, len(payload["protocol"]["deviations"]), "§5.67")
    # §5.68's pool block: the term is reported descriptively because the null
    # arm booked a fourth, inert no-op, which the reader refuses to call
    # registered. All of it is read from the same audited payload.
    pool = payload["pool"]
    audit.check("§5.68: pool pairs", 12, pool["n"], "§5.68")
    audit.check("§5.68: the graft's pool wins", 0, pool["wins"], "§5.68")
    audit.check("§5.68: pool losses", 11, pool["losses"], "§5.68")
    audit.check("§5.68: pool ties", 1, pool["ties"], "§5.68")
    audit.check("§5.68: pool mean delta", 0.037768, pool["mean_delta"], "§5.68")
    audit.check("§5.68: pool paired SD", 0.030954, pool["paired_sd"], "§5.68")
    audit.check(
        "§5.68: null-block event steps",
        [100, 200, 300, 400],
        pool["event_steps"],
        "§5.68",
    )
    audit.check(
        "§5.68: null-block protocol deviations",
        12,
        len(pool["protocol"]["deviations"]),
        "§5.68",
    )
    audit.check(
        "§5.68: the pool reading is not registered",
        False,
        pool["registered_reading"],
        "§5.68",
    )


def check_width_dose5(root: Path, audit: Audit) -> None:
    """§5.69's ratio-window dose, read against its committed summary.

    The section quotes one cell's win count, its bar, the two decomposed terms,
    the ratio they form, and the window the branch declares. All of them are read
    from the summary the verdict wrote, so a transcript that drifts from the
    artifact fails here instead of printing a plausible paragraph.
    """
    payload = json.loads(
        (root / "study-summaries" / "width-d3-dose5-576.json").read_text()
    )
    comparisons = payload["comparisons"]
    edge = comparisons["adaptive_vs_random"]["mean_delta"]
    pool = -comparisons["null_vs_random"]["mean_delta"]
    audit.check("§5.69: seeds", 576, len(payload["seeds"]), "§5.69")
    audit.check("§5.69: run revision", "2920671", payload["code_revision"], "§5.69")
    audit.check("§5.69: wins", 338, comparisons["adaptive_vs_null"]["wins"], "§5.69")
    audit.check(
        "§5.69: bar",
        315,
        comparisons["adaptive_vs_null"]["min_wins_bonferroni"],
        "§5.69",
    )
    audit.check(
        "§5.69: mean delta",
        -0.069389,
        comparisons["adaptive_vs_null"]["mean_delta"],
        "§5.69",
    )
    audit.check("§5.69: edge mean", -0.338858, edge, "§5.69")
    audit.check("§5.69: pool mean", 0.269470, pool, "§5.69")
    audit.check("§5.69: ratio", 1.2575, abs(edge) / pool, "§5.69")


#: The code-LM leg's headline numbers, as `README.md` states them.
CODE_LM_DOCUMENTED = {
    "teacher bits/byte": 0.6380,
    "baseline bits/byte": 0.5372,
    "distilled bits/byte": 0.9496,
    "control bits/byte": 1.0338,
    "distillation gain (bits/byte)": 0.0842,
    "paired CI low (bits/byte)": 0.0827,
    "paired CI high (bits/byte)": 0.0857,
    "paired windows": 2518,
    "windows favouring distilled": 2459,
    "teacher total parameters (M)": 1346.5,
    "baseline total parameters (M)": 164.1,
    "distilled total parameters (M)": 166.4,
    "control total parameters (M)": 166.4,
    "distilled active parameters (M)": 81.5,
    "control active parameters (M)": 81.5,
    "teacher HumanEval pass@1": 0.000,
    "baseline HumanEval pass@1": 0.006,
    "distilled HumanEval pass@1": 0.000,
    "control HumanEval pass@1": 0.000,
}


def check_code_lm(root: Path, audit: Audit) -> None:
    """The README's code-model table, recomputed through the table's own reader.

    The leg's numbers lived in four benchmark reports and were assembled by
    `scripts/code_lm_table.py`; this check reads them the same way the table does,
    so the document and the artifact cannot drift apart. The paired contrast is the
    headline and is claimed as such: the four bits-per-byte values are compared, but
    the interval and the window count are what say distillation did something.
    """
    import code_lm_table

    bench = root / "code-lm" / "bench"
    reports = code_lm_table.load_reports(bench)
    resolved = code_lm_table.resolve_roles(reports, "match")
    table = code_lm_table.build_table(resolved, "match")
    rows = {row["role"]: row for row in table["rows"]}
    paired = table["paired"]

    roles = {
        "teacher": "teacher",
        "baseline": "baseline",
        "ours-distill": "distilled",
        "ours-ce": "control",
    }
    for role, label in roles.items():
        audit.check(
            f"README code-LM: {label} bits/byte",
            CODE_LM_DOCUMENTED[f"{label} bits/byte"],
            rows[role]["bits_per_byte"],
            "README (code-model distillation)",
            tolerance=2e-4,
        )
        audit.check(
            f"README code-LM: {label} total parameters",
            CODE_LM_DOCUMENTED[f"{label} total parameters (M)"],
            round(rows[role]["parameters"] / 1e6, 1),
            "README (code-model distillation)",
        )
        audit.check(
            f"README code-LM: {label} HumanEval pass@1",
            CODE_LM_DOCUMENTED[f"{label} HumanEval pass@1"],
            rows[role]["pass_at_1"],
            "README (code-model distillation)",
            tolerance=0.02,
        )

    for role, label in (("ours-distill", "distilled"), ("ours-ce", "control")):
        audit.check(
            f"README code-LM: {label} active parameters",
            CODE_LM_DOCUMENTED[f"{label} active parameters (M)"],
            round(rows[role]["active_parameters"] / 1e6, 1),
            "README (code-model distillation)",
        )

    audit.check(
        "README code-LM: distillation gain",
        CODE_LM_DOCUMENTED["distillation gain (bits/byte)"],
        table["derived"]["distillation_gain_bits_per_byte"],
        "README (code-model distillation)",
        tolerance=1e-3,
    )
    audit.check(
        "README code-LM: gain is control minus distilled",
        rows["ours-ce"]["bits_per_byte"] - rows["ours-distill"]["bits_per_byte"],
        table["derived"]["distillation_gain_bits_per_byte"],
        "README (code-model distillation)",
        tolerance=1e-3,
    )
    audit.check(
        "README code-LM: paired CI low",
        CODE_LM_DOCUMENTED["paired CI low (bits/byte)"],
        paired["ci95_bits_per_byte"][0],
        "README (code-model distillation)",
        tolerance=1e-3,
    )
    audit.check(
        "README code-LM: paired CI high",
        CODE_LM_DOCUMENTED["paired CI high (bits/byte)"],
        paired["ci95_bits_per_byte"][1],
        "README (code-model distillation)",
        tolerance=1e-3,
    )
    audit.check(
        "README code-LM: paired windows",
        CODE_LM_DOCUMENTED["paired windows"],
        paired["windows"],
        "README (code-model distillation)",
    )
    audit.check(
        "README code-LM: windows favouring distillation",
        CODE_LM_DOCUMENTED["windows favouring distilled"],
        paired["windows_favouring_treated"],
        "README (code-model distillation)",
    )


#: The audit's checks in record order. Each is a pure function of the artifacts root
#: that appends to the audit it is handed, so they can run in separate processes and
#: have their claims concatenated in this order - the output is identical to running
#: them one after another, only the wall clock changes (measured: 63 s -> ~28 s in
#: full mode, 27 s -> ~8 s in quick mode, bounded by the slowest check).
CHECKS: tuple[str, ...] = (
    "check_costs",
    "check_horizon_table",
    "check_v1_screening",
    "check_attribution",
    "check_structure_and_budget",
    "check_space_typicality",
    "check_power_study",
    "check_set_comparison_coverage",
    "check_replication_rule",
    "check_head_paired",
    "check_head_paired_confirm",
    "check_finalist_order",
    "check_horizon_10x",
    "check_gate5_transfer",
    "check_dev_clause_anchors",
    "check_width_pilot",
    "check_width_dose5",
    "check_code_lm",
    "check_real_lm",
)


def _run_check(name: str, root: str, quick: bool) -> list[Claim]:
    """One check in its own audit, for a worker process."""
    import inspect

    check = globals()[name]
    audit = Audit()
    kwargs = {"quick": quick} if "quick" in inspect.signature(check).parameters else {}
    check(Path(root), audit, **kwargs)
    return audit.claims


def run_audit(root: Path, *, quick: bool = False, parallel: bool = True) -> Audit:
    """Every check, claims in record order.

    ``parallel`` runs the checks in a process pool; it is what makes the audit
    cheap enough to sit in the test suite. Set it off to debug a single check's
    traceback in-process.
    """
    audit = Audit()
    if not parallel:
        for name in CHECKS:
            audit.claims.extend(_run_check(name, str(root), quick))
        return audit
    import concurrent.futures

    with concurrent.futures.ProcessPoolExecutor(max_workers=len(CHECKS)) as pool:
        futures = [pool.submit(_run_check, name, str(root), quick) for name in CHECKS]
        for future in futures:
            audit.claims.extend(future.result())
    return audit


#: The real-LM proof's headline numbers, as `README.md` states them.
#:
#: Transcribed from the README section rather than read out of it: the point of the
#: claim is that the document and the artifact are two places a number can live,
#: and a check that parsed one out of the other could only ever agree.
REAL_LM_DOCUMENTED = {
    "total parameters": 20_863_872,
    "active parameters": 10_247_040,
    "training tokens": 98_304_000,
    "held-out loss (nats)": 1.6228,
    "held-out perplexity": 5.07,
    "uniform floor (nats)": 9.0109,
    "unigram reference (nats)": 5.9681,
    "bigram reference (nats)": 7.2348,
    "margin over the bigram (nats)": 5.61,
    "fraction of the floor's entropy explained": 0.82,
}


def check_real_lm(root: Path, audit: Audit) -> None:
    """The README's small-LM proof, recomputed from the record it is read from.

    The real-text leg had no audit at all: `train_real_lm.py` wrote
    `artifacts/real-lm/report.json` on 2026-09-14 and nothing recomputed a number
    in it, so "a small model trained on real English works" rested on a committed
    file nobody checked against a document. Two of these claims are recomputations
    rather than comparisons - the perplexity is the loss exponentiated, and the
    entropy fraction is the margin over the floor as a fraction of the floor - and
    the rest are the README and the artifact agreeing, which is the half that
    drifts.
    """
    report = json.loads((root / "real-lm" / "report.json").read_text())
    validation = report["validation"]
    baselines = report["baselines"]
    floor = validation["uniform_floor_loss"]
    final = validation["final_val_loss"]

    audit.check(
        "README real-LM: total parameters",
        REAL_LM_DOCUMENTED["total parameters"],
        report["model"]["total_parameters"],
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: active parameters",
        REAL_LM_DOCUMENTED["active parameters"],
        report["model"]["active_parameters"],
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: training tokens",
        REAL_LM_DOCUMENTED["training tokens"],
        report["training"]["tokens_seen"],
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: held-out loss",
        REAL_LM_DOCUMENTED["held-out loss (nats)"],
        final,
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: held-out perplexity",
        REAL_LM_DOCUMENTED["held-out perplexity"],
        validation["final_perplexity"],
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: perplexity is exp(loss)",
        validation["final_perplexity"],
        math.exp(final),
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: uniform floor",
        REAL_LM_DOCUMENTED["uniform floor (nats)"],
        floor,
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: the floor is ln(vocab_size)",
        floor,
        math.log(report["model"]["vocab_size"]),
        "README (small LM on real text)",
    )
    for reference in ("unigram", "bigram"):
        audit.check(
            f"README real-LM: {reference} reference",
            REAL_LM_DOCUMENTED[f"{reference} reference (nats)"],
            baselines[reference]["loss"],
            "README (small LM on real text)",
        )
    audit.check(
        "README real-LM: the model beats every reference",
        True,
        all(final < baselines[name]["loss"] for name in ("uniform", "unigram", "bigram")),
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: margin over the bigram",
        REAL_LM_DOCUMENTED["margin over the bigram (nats)"],
        baselines["bigram"]["loss"] - final,
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: share of the floor's entropy explained",
        REAL_LM_DOCUMENTED["fraction of the floor's entropy explained"],
        (floor - final) / floor,
        "README (small LM on real text)",
    )
    audit.check(
        "README real-LM: the four generations are not degenerate",
        True,
        all(
            len(text.split()) >= 30 and len(set(text.split())) >= 20
            for text in report["samples"].values()
        ),
        "README (small LM on real text)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the phase record against artifacts")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="skip the 200-draw budget scan and the power study's sampling",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="run the checks one after another in this process (for debugging)",
    )
    args = parser.parse_args()

    audit = run_audit(Path(args.artifacts_root), quick=args.quick, parallel=not args.serial)
    for claim in audit.claims:
        mark = "ok  " if claim.ok else "FAIL"
        detail = f"  ({claim.detail})" if claim.detail else ""
        print(
            f"  {mark} {claim.what:<58} documented {claim.documented!r:<14} "
            f"computed {claim.computed!r:<14} [{claim.source}]{detail}"
        )
    failures = audit.failures
    print(
        f"\n{len(audit.claims) - len(failures)}/{len(audit.claims)} claims agree with the "
        "artifacts"
    )
    if failures:
        print("\nDisagreements (the record or the artifact is wrong, and which must be decided):")
        for claim in failures:
            print(f"  - {claim.what}: documented {claim.documented!r}, computed {claim.computed!r}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
