# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""System One read setups: read plans, combining reads, and the reads config.
Ported from SGLang's test/registered/unit/entrypoints/systemone/
test_calibration.py (its calibration, fingerprint, fitting and metrics tests
stay there: calibration is applied by clients)."""

import json
import math
import random

import msgspec
import pytest

from vllm.entrypoints.generate.structured_decisions.reads import (
    BUILTIN_MAX_CHOICE_ORDERS,
    RAW_READS,
    ReadSetup,
    choice_order_count,
    choice_orders,
    combine_reads,
    decode_config,
    identity_read,
    kendall_distance,
    label_variants,
    load_config,
    log_normalize,
    plan_reads,
    read_log_probabilities,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

LABEL_FREE = ReadSetup(
    choice_orders="williams",
    choice_max_orders=4,
    choice_name_variants=True,
    noul_orders=2,
    noul_case_variants=True,
)


# Read plans


def test_kendall_distance_counts_discordant_pairs():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 8)
        a, b = list(range(n)), list(range(n))
        rng.shuffle(a)
        rng.shuffle(b)
        brute = sum(
            (a.index(x) - a.index(y)) * (b.index(x) - b.index(y)) < 0
            for x in range(n)
            for y in range(x + 1, n)
        )
        assert kendall_distance(a, b) == brute


@pytest.mark.parametrize("scheme", ["rotations", "williams"])
@pytest.mark.parametrize("n", range(1, 9))
def test_full_designs_balance_positions_and_williams_neighbors(n, scheme):
    orders = choice_orders(scheme, n, n)
    assert orders[0] == tuple(range(n))
    assert len(set(orders)) == n
    # Every option in every position once.
    for column in zip(*orders):
        assert sorted(column) == list(range(n))
    pairs = {(o[i], o[i + 1]) for o in orders for i in range(n - 1)}
    if scheme == "williams" and n % 2 == 0:
        assert len(pairs) == n * (n - 1)
    if scheme == "rotations" and n > 2:
        # Each option always has the same neighbors.
        assert len(pairs) == n


def test_partial_sets_are_the_most_discordant_and_nested():
    # The most discordant second order: a half shift, or the full reversal.
    assert choice_orders("rotations", 8, 2)[1] == (4, 5, 6, 7, 0, 1, 2, 3)
    assert choice_orders("williams", 6, 2)[1] == (5, 4, 3, 2, 1, 0)
    for scheme in ("rotations", "williams"):
        eight = choice_orders(scheme, 77, 8)
        for k in (1, 2, 4):
            assert choice_orders(scheme, 77, k) == eight[:k]
        nearest = [
            min(kendall_distance(o, c) for c in eight[:i])
            for i, o in enumerate(eight)
            if i
        ]
        # Greedy growth: each added order is at least as far as any later one.
        assert nearest == sorted(nearest, reverse=True)


def test_order_counts_follow_the_max():
    def setup(max_orders):
        return msgspec.structs.replace(LABEL_FREE, choice_max_orders=max_orders)

    assert choice_order_count(setup("all"), 5) == 5
    assert choice_order_count(setup(20), 3) == 3
    assert choice_order_count(setup(4), 77) == 4
    reads = plan_reads("choice", ["A", "B", "C"], setup("all"))
    assert [r.order for r in reads] == list(choice_orders("williams", 3, 3))
    assert all(r.labels == ("A", "B", "C") for r in reads)


@pytest.mark.parametrize(
    "kind,labels",
    [("choice", ["A", "B", "C"]), ("yes_no", ["yes", "no"]), ("score", ["0", "1"])],
)
def test_raw_reads_are_the_single_read(kind, labels):
    assert plan_reads(kind, labels, RAW_READS) == [identity_read(labels)]
    assert label_variants(kind, labels[0], "name", RAW_READS) == []


def test_noul_orders_swap_the_labels_shown():
    reads = plan_reads("yes_no", ["yes", "no"], LABEL_FREE)
    assert reads[0] == identity_read(["yes", "no"])
    assert (reads[1].order, reads[1].labels) == ((1, 0), ("no", "yes"))


def test_score_levels_are_never_permuted():
    reads = plan_reads("score", ["0", "1", "2"], LABEL_FREE)
    assert reads == [identity_read(["0", "1", "2"])]


def test_label_variants():
    assert label_variants("yes_no", "yes", "yes", LABEL_FREE) == ["Yes", "YES"]
    assert label_variants("choice", "A", "billing", LABEL_FREE) == [
        "billing",
        "Billing",
    ]
    # A name equal to its label adds nothing.
    assert label_variants("choice", "A", "A", LABEL_FREE) == []
    assert label_variants("score", "0", "0", LABEL_FREE) == []


# Combining reads


def test_variants_add_up_within_an_option():
    log_q = read_log_probabilities([[math.log(0.1), math.log(0.3)], [math.log(0.2)]])
    assert math.exp(log_q[0]) == pytest.approx(0.4 / 0.6)
    assert math.exp(log_q[1]) == pytest.approx(0.2 / 0.6)


def test_reads_combine_by_geometric_mean():
    a = log_normalize([math.log(0.8), math.log(0.2)])
    b = log_normalize([math.log(0.2), math.log(0.8)])
    # Opposite reads cancel to uniform, as an order bias should.
    assert all(abs(math.exp(v) - 0.5) < 1e-12 for v in combine_reads([a, b]))
    c = log_normalize([math.log(0.9), math.log(0.1)])
    combined = combine_reads([a, c])
    expected = [math.sqrt(0.8 * 0.9), math.sqrt(0.2 * 0.1)]
    assert math.exp(combined[0]) == pytest.approx(expected[0] / sum(expected))


def test_one_zero_read_does_not_veto_an_option():
    zero = [0.0, -math.inf]
    other = log_normalize([math.log(0.1), math.log(0.9)])
    combined = combine_reads([zero, other])
    assert all(math.isfinite(v) for v in combined)
    assert math.exp(combined[1]) > 0.0


# Reads config


def _config(**overrides):
    reads = {**msgspec.structs.asdict(LABEL_FREE), "choice_max_orders": 4}
    body = {"default_reads": reads, "max_choice_orders": 8}
    body.update(overrides)
    return json.dumps(body).encode()


def test_config_is_explicit_and_bounded(tmp_path):
    assert decode_config(_config()).default_reads == LABEL_FREE
    builtin = load_config(None)
    assert builtin.default_reads == RAW_READS
    assert builtin.max_choice_orders == BUILTIN_MAX_CHOICE_ORDERS
    path = tmp_path / "reads.json"
    path.write_bytes(_config())
    assert load_config(str(path)).default_reads == LABEL_FREE
    body = json.loads(_config())
    del body["default_reads"]["noul_orders"]
    reads = msgspec.structs.asdict(LABEL_FREE)
    cases = {
        "missing field": json.dumps(body).encode(),
        "unknown field": _config(fitted=None),
        "orders above 2": _config(default_reads={**reads, "noul_orders": 3}),
        "unknown scheme": _config(default_reads={**reads, "choice_orders": "random"}),
    }
    for data in cases.values():
        with pytest.raises(msgspec.ValidationError):
            decode_config(data)
    # Default reads must fit the cap, so clients that cannot choose are never refused.
    for default_max in ("all", 9):
        with pytest.raises(ValueError):
            decode_config(
                _config(default_reads={**reads, "choice_max_orders": default_max})
            )
