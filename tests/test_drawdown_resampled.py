"""The drawdown law read off the record's own resamples.

The claims in :func:`holdout.resample_drawdown`'s docstring are measured here,
over the same five seeds, so a change that moves one of them fails rather than
leaving the prose behind.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from holdout import (
    FloatArray,
    InsufficientDataError,
    ResampledDrawdown,
    ValidationError,
    assess_drawdown,
    maximum_drawdown,
    resample_drawdown,
)
from holdout.drawdown import _maximum_drawdowns

SEEDS = range(5)


def matched(seed: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """A normal record, and t(3) and AR(1) records rescaled to its mean and deviation."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(0.0004, 0.01, 1000)

    def rescale(x: FloatArray) -> FloatArray:
        scaled: FloatArray = (x - x.mean()) / x.std(ddof=1) * normal.std(ddof=1) + normal.mean()
        return scaled

    tails = rescale(rng.standard_t(3, 1000))
    shocks = rng.normal(0.0, 1.0, 1000)
    ar = np.empty(1000)
    ar[0] = shocks[0]
    for i in range(1, 1000):
        ar[i] = 0.3 * ar[i - 1] + shocks[i]
    return normal, tails, rescale(ar)


# --- the reduction ------------------------------------------------------- #


def test_the_row_reduction_agrees_with_maximum_drawdown() -> None:
    rng = np.random.default_rng(3)
    paths = rng.normal(0.0, 0.01, (40, 60))
    paths[0] = -0.01  # the first return is the worst loss: needs the leading zero
    paths[1] = 0.01  # never under water
    got = _maximum_drawdowns(paths)
    want = [maximum_drawdown(row).depth for row in paths]
    assert got.tolist() == pytest.approx(want, rel=1e-12, abs=0.0)
    assert got[0] == pytest.approx(0.6, rel=1e-12)
    assert got[1] == 0.0


def test_blocks_longer_than_the_record_resample_its_rotations() -> None:
    """With no jumps, every resample is the record read from a random start, wrapped.

    So every draw is the drawdown of some rotation, and the summary statistics
    lie inside the set of rotation drawdowns.
    """
    rng = np.random.default_rng(5)
    record = rng.normal(0.0002, 0.01, 120)
    rotations = {round(maximum_drawdown(np.roll(record, -k)).depth, 12) for k in range(120)}
    got = resample_drawdown(record, block_length=1e12, n_samples=400, seed=1)
    assert min(rotations) <= got.expected <= max(rotations)
    assert round(got.median, 12) in rotations or min(rotations) <= got.median <= max(rotations)
    assert min(rotations) <= got.limit <= max(rotations)


# --- what the law can see ------------------------------------------------ #


@pytest.mark.parametrize("seed", SEEDS)
def test_clustered_returns_owe_more_to_luck_than_the_brownian_law_says(seed: int) -> None:
    _, _, ar = matched(seed)
    brownian = assess_drawdown(ar)
    got = resample_drawdown(ar, seed=1)
    assert got.estimated_block
    assert got.block_length > 4.0
    assert 1.18 <= got.expected / brownian.expected <= 1.31
    assert 1.20 <= got.limit / brownian.limit <= 1.35


@pytest.mark.parametrize("seed", SEEDS)
def test_fat_tails_move_the_law_by_under_three_per_cent(seed: int) -> None:
    normal, tails, _ = matched(seed)
    ratio = resample_drawdown(tails, seed=1).expected / resample_drawdown(normal, seed=1).expected
    assert abs(ratio - 1.0) < 0.03


@pytest.mark.parametrize("seed", SEEDS)
def test_normal_returns_resample_below_the_continuous_law(seed: int) -> None:
    """The discrete law sees the marks, the Brownian one the path between them."""
    normal, _, _ = matched(seed)
    ratio = resample_drawdown(normal, seed=1).expected / assess_drawdown(normal).expected
    assert 0.94 <= ratio < 1.0


def test_blocks_see_order_that_one_at_a_time_resampling_does_not() -> None:
    """The same returns in two orders, under the same block length and seed."""
    _, _, ar = matched(0)
    shuffled = np.random.default_rng(9).permutation(ar)
    clustered = resample_drawdown(ar, block_length=8.0, n_samples=4000, seed=2)
    scattered = resample_drawdown(shuffled, block_length=8.0, n_samples=4000, seed=2)
    gap = clustered.expected - scattered.expected
    noise = math.hypot(clustered.standard_error, scattered.standard_error)
    assert gap > 8 * noise

    single = resample_drawdown(ar, block_length=1.0, n_samples=4000, seed=2)
    single_shuffled = resample_drawdown(shuffled, block_length=1.0, n_samples=4000, seed=3)
    noise = math.hypot(single.standard_error, single_shuffled.standard_error)
    assert abs(single.expected - single_shuffled.expected) < 4 * noise


def test_a_record_with_no_autocorrelation_gets_a_block_near_one() -> None:
    normal, _, _ = matched(0)
    assert resample_drawdown(normal, seed=1).block_length == pytest.approx(1.0, abs=0.2)


# --- the reported fields ------------------------------------------------- #


def test_a_drawdown_beyond_every_resample_has_the_smallest_exceedance() -> None:
    """A thousand gains then a thousand losses: no reordering digs that deep."""
    record = np.concatenate((np.full(1000, 0.01), np.full(1000, -0.01)))
    got = resample_drawdown(record, block_length=1.0, n_samples=200, seed=1)
    assert got.observed.depth == pytest.approx(10.0)
    assert got.percentile == 1.0
    assert got.exceedance == 1 / 201
    assert got.exceedance > 0.0


def test_a_record_that_never_falls_resamples_to_nothing() -> None:
    got = resample_drawdown(np.full(30, 0.01), block_length=3.0, n_samples=50, seed=1)
    assert (got.expected, got.median, got.limit, got.standard_error) == (0.0, 0.0, 0.0, 0.0)
    assert got.percentile == 0.0
    assert got.exceedance == 1.0


def test_the_standard_error_shrinks_like_one_over_root_n() -> None:
    _, _, ar = matched(1)
    small = resample_drawdown(ar, n_samples=500, seed=4)
    large = resample_drawdown(ar, n_samples=8000, seed=4)
    assert small.standard_error / large.standard_error == pytest.approx(4.0, rel=0.15)
    assert abs(small.expected - large.expected) < 4 * small.standard_error


def test_a_seed_fixes_the_answer_and_a_generator_is_consumed() -> None:
    _, _, ar = matched(2)
    assert resample_drawdown(ar, seed=7) == resample_drawdown(ar, seed=7)
    assert resample_drawdown(ar, seed=7) != resample_drawdown(ar, seed=8)
    rng = np.random.default_rng(7)
    first = resample_drawdown(ar, seed=rng)
    assert first == resample_drawdown(ar, seed=7)
    assert resample_drawdown(ar, seed=rng) != first


def test_a_long_record_is_resampled_in_pieces_and_still_adds_up() -> None:
    """Five thousand periods is 400 rows a piece, so 1000 resamples take three."""
    rng = np.random.default_rng(11)
    record = rng.normal(0.0002, 0.01, 5000)
    got = resample_drawdown(record, block_length=2.0, n_samples=1000, seed=1)
    assert isinstance(got, ResampledDrawdown)
    assert got.n_samples == 1000
    assert got.periods == 5000
    assert 0.0 < got.median <= got.limit
    assert got.percentile + got.exceedance == pytest.approx(1.0, abs=1 / 1001 + 1e-15)


# --- refusals ------------------------------------------------------------ #


@pytest.mark.parametrize("n_samples", [19, 0, -5, 20.5, True])
def test_too_few_or_malformed_sample_counts_are_refused(n_samples: object) -> None:
    with pytest.raises(ValidationError, match="n_samples"):
        resample_drawdown(np.linspace(-0.01, 0.01, 40), n_samples=n_samples, seed=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("block", [0.5, 0.0, -1.0, math.nan, math.inf])
def test_a_block_shorter_than_one_period_is_refused(block: float) -> None:
    with pytest.raises(ValidationError, match="block_length"):
        resample_drawdown(np.linspace(-0.01, 0.01, 40), block_length=block, seed=1)


def test_a_short_record_needs_its_block_length_given() -> None:
    record = np.array([0.01, -0.02, 0.015, -0.005, 0.0, 0.01, -0.01, 0.02])
    with pytest.raises(InsufficientDataError):
        resample_drawdown(record, seed=1)
    got = resample_drawdown(record, block_length=2.0, n_samples=100, seed=1)
    assert not got.estimated_block
    assert got.block_length == 2.0


def test_non_finite_returns_are_refused() -> None:
    with pytest.raises(ValidationError):
        resample_drawdown([0.01, math.nan, 0.02], block_length=1.0)
