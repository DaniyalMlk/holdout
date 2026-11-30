"""Selection inference for candidates whose estimates are correlated.

The independent interval holds the losers fixed and treats the winner as
unrelated to them, and past a correlation of about three quarters it is worse
than ignoring the selection altogether. Given the estimates' correlation
matrix, the truncation is recomputed with what each candidate shares with the
winner held fixed, and the conditional law is exact again.

The checks here are of three kinds: the independent case recovered to the bit
from an identity matrix, the equicorrelated case against its closed form, and
coverage measured by simulation -- the one check that knows nothing about how
the truncation was derived.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from holdout import (
    ValidationError,
    conditional_interval,
    log_normal_mass,
    median_unbiased_mean,
    select_best,
    selection_inference,
    truncated_tail,
)
from holdout.series import FloatArray


def equicorrelated(size: int, rho: float) -> list[list[float]]:
    return [[1.0 if i == j else rho for j in range(size)] for i in range(size)]


# --- the two-sided mass ---------------------------------------------------- #


@pytest.mark.parametrize(
    ("lower", "upper"),
    [(-1.0, 0.5), (0.2, 1.7), (-3.0, -0.4), (5.0, 9.0), (30.0, 31.0), (-31.0, -30.0)],
)
def test_the_mass_is_symmetric(lower: float, upper: float) -> None:
    assert log_normal_mass(lower, upper) == pytest.approx(
        log_normal_mass(-upper, -lower), rel=1e-13, abs=0.0
    )


@pytest.mark.parametrize(("a", "b", "c"), [(-2.0, 0.3, 1.9), (3.0, 4.0, 6.0), (30.0, 30.5, 31.0)])
def test_the_mass_adds_over_adjacent_intervals(a: float, b: float, c: float) -> None:
    whole = math.exp(log_normal_mass(a, c))
    parts = math.exp(log_normal_mass(a, b)) + math.exp(log_normal_mass(b, c))
    assert parts == pytest.approx(whole, rel=1e-12, abs=0.0)


def test_the_mass_survives_where_the_distribution_function_does_not() -> None:
    # Phi(31) - Phi(30) is 1.0 - 1.0 in floating point. The mass is ~1e-198,
    # and its log is a finite number near -455.
    plain = 0.5 * math.erfc(-31.0 / math.sqrt(2.0)) - 0.5 * math.erfc(-30.0 / math.sqrt(2.0))
    assert plain == 0.0
    assert -460.0 < log_normal_mass(30.0, 31.0) < -450.0


def test_the_mass_takes_infinite_ends() -> None:
    assert log_normal_mass(-math.inf, math.inf) == 0.0
    assert math.exp(log_normal_mass(0.0, math.inf)) == pytest.approx(0.5, rel=1e-15)
    assert math.exp(log_normal_mass(-math.inf, 0.0)) == pytest.approx(0.5, rel=1e-15)


@pytest.mark.parametrize(("lower", "upper"), [(1.0, 1.0), (2.0, 1.0), (math.nan, 1.0)])
def test_the_mass_refuses_an_empty_or_undefined_interval(lower: float, upper: float) -> None:
    with pytest.raises(ValidationError):
        log_normal_mass(lower, upper)


# --- the doubly truncated tail --------------------------------------------- #


def test_a_ceiling_at_infinity_is_the_one_sided_tail_to_the_bit() -> None:
    for x, mean in [(1.2, 0.3), (0.5, -2.0), (4.0, 1.0)]:
        assert truncated_tail(x, mean, 0.7, 0.1) == truncated_tail(x, mean, 0.7, 0.1, math.inf)


def test_the_doubly_truncated_tail_against_its_definition() -> None:
    def phi(z: float) -> float:
        return 0.5 * math.erfc(-z / math.sqrt(2.0))

    x, mean, deviation, lower, upper = 0.6, 0.2, 0.5, -0.1, 1.4
    expected = (phi((upper - mean) / deviation) - phi((x - mean) / deviation)) / (
        phi((upper - mean) / deviation) - phi((lower - mean) / deviation)
    )
    assert truncated_tail(x, mean, deviation, lower, upper) == pytest.approx(expected, rel=1e-13)


def test_the_doubly_truncated_tail_is_certain_below_and_impossible_above() -> None:
    assert truncated_tail(-0.5, 0.0, 1.0, -0.2, 0.8) == 1.0
    assert truncated_tail(0.9, 0.0, 1.0, -0.2, 0.8) == 0.0


def test_a_ceiling_with_no_floor_is_allowed() -> None:
    tail = truncated_tail(0.3, 0.0, 1.0, -math.inf, 1.0)
    assert 0.0 < tail < 1.0


# --- the truncation ------------------------------------------------------- #


def test_an_identity_matrix_is_the_independent_answer_exactly() -> None:
    estimates = [1.0, 0.7, 0.2, 0.65]
    deviations = [0.3, 0.25, 0.4, 0.3]
    identity = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    assert selection_inference(estimates, deviations) == selection_inference(
        estimates, deviations, correlation=identity
    )


def test_an_equicorrelation_has_a_closed_form_floor() -> None:
    # Equal standard errors and a common correlation rho give c_j = rho for
    # every loser, so the floor is max_j (x_j - rho x_k) / (1 - rho).
    estimates = [0.4, 1.1, 0.95, 0.2]
    rho = 0.6
    selected = select_best(estimates, [0.3] * 4, equicorrelated(4, rho))
    assert selected.index == 1
    expected = max((x - rho * 1.1) / (1.0 - rho) for i, x in enumerate(estimates) if i != 1)
    assert selected.threshold == pytest.approx(expected, rel=1e-15)
    assert selected.ceiling == math.inf


def test_a_positive_correlation_lowers_the_floor_below_the_runner_up() -> None:
    estimates = [1.0, 0.9, 0.3]
    for rho in (0.2, 0.5, 0.8):
        selected = select_best(estimates, [0.3] * 3, equicorrelated(3, rho))
        assert selected.threshold < 0.9
        assert selected.margin > select_best(estimates, [0.3] * 3).margin


def test_a_more_volatile_correlated_rival_puts_a_ceiling_on_the_winner() -> None:
    # c = 0.9 * 0.3 / 0.1 = 2.7 > 1: had the winner drawn higher, the rival
    # would have risen 2.7 times as fast and overtaken it.
    selected = select_best([1.0, 0.8], [0.1, 0.3], [[1.0, 0.9], [0.9, 1.0]])
    assert selected.threshold == -math.inf
    share = 0.9 * 0.3 / 0.1
    assert selected.ceiling == pytest.approx((0.8 - share * 1.0) / (1.0 - share), rel=1e-15)
    assert selected.estimate < selected.ceiling


def test_a_ceiling_can_put_the_median_unbiased_estimate_above_the_raw_one() -> None:
    # A winner close to being overtaken from above was, if anything, a low draw.
    inference = selection_inference([1.0, 0.99], [0.1, 0.3], correlation=[[1.0, 0.9], [0.9, 1.0]])
    assert inference.interval.median > inference.selected.estimate
    assert inference.shrinkage < 0.0


def test_a_pair_that_moves_together_bounds_nothing() -> None:
    # Perfectly correlated with equal standard errors: c = 1 and the
    # constraint is z <= 0 whatever the winner drew.
    selected = select_best([1.0, 0.5, 0.2], [0.3, 0.3, 0.3], [[1, 1, 0], [1, 1, 0], [0, 0, 1]])
    assert selected.threshold == 0.2
    assert selected.ceiling == math.inf


def test_the_interval_inverts_the_doubly_truncated_tail() -> None:
    estimate, deviation, threshold, ceiling, level = 1.0, 0.2, 0.7, 1.3, 0.9
    interval = conditional_interval(estimate, deviation, threshold, level, ceiling=ceiling)
    for mean, target in [(interval.lower, 0.05), (interval.median, 0.5), (interval.upper, 0.95)]:
        assert truncated_tail(estimate, mean, deviation, threshold, ceiling) == pytest.approx(
            target, abs=1e-9
        )
    assert median_unbiased_mean(estimate, deviation, threshold, ceiling=ceiling) == interval.median


def test_a_winner_on_its_ceiling_is_refused() -> None:
    with pytest.raises(ValidationError, match="ceiling"):
        conditional_interval(1.0, 0.2, 0.5, ceiling=1.0)


def test_a_matrix_of_the_wrong_size_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"must be \(3, 3\)"):
        selection_inference([1.0, 0.5, 0.2], [0.3] * 3, correlation=[[1.0, 0.5], [0.5, 1.0]])


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1.0, 0.5]], "square"),
        ([[1.0, 0.5], [0.4, 1.0]], "symmetric"),
        ([[1.0, 0.5], [0.5, 0.9]], "ones on its diagonal"),
        ([[1.0, 1.2], [1.2, 1.0]], r"\[-1, 1\]"),
        ([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]], "semi-definite"),
        ([[1.0, math.nan], [math.nan, 1.0]], "non-finite"),
    ],
)
def test_a_matrix_that_describes_no_estimates_is_refused(
    matrix: list[list[float]], message: str
) -> None:
    size = len(matrix[0])
    with pytest.raises(ValidationError, match=message):
        selection_inference([1.0, 0.5, 0.2][:size], [0.3] * size, correlation=matrix)


# --- coverage ------------------------------------------------------------- #


def correlated_coverage(
    truths: FloatArray,
    deviations: FloatArray,
    correlation: FloatArray,
    paths: int,
    seed: int,
) -> tuple[float, float, int]:
    """How often each interval covers the selected candidate's truth.

    Returns the coverage of the correlated interval, of the independent one,
    and how many paths put a ceiling on the winner.
    """
    covariance = correlation * np.outer(deviations, deviations)
    draws = np.random.default_rng(seed).multivariate_normal(truths, covariance, size=paths)
    aware = independent = ceilings = 0
    matrix = correlation.tolist()
    spread = deviations.tolist()
    for row in draws:
        estimates = [float(value) for value in row]
        with_matrix = selection_inference(estimates, spread, correlation=matrix)
        without = selection_inference(estimates, spread)
        truth = float(truths[with_matrix.selected.index])
        aware += with_matrix.interval.lower <= truth <= with_matrix.interval.upper
        independent += without.interval.lower <= truth <= without.interval.upper
        ceilings += math.isfinite(with_matrix.selected.ceiling)
    return aware / paths, independent / paths, ceilings


# Four standard errors of a 95% coverage over 1500 paths is 2.25 points.
BAND = 4.0 * math.sqrt(0.95 * 0.05 / 1500)


@pytest.mark.parametrize("rho", [0.5, 0.9, 0.99])
def test_the_interval_is_exact_under_an_equicorrelation(rho: float) -> None:
    size = 10
    aware, independent, _ = correlated_coverage(
        np.zeros(size), np.ones(size), np.asarray(equicorrelated(size, rho)), 1500, seed=7
    )
    assert abs(aware - 0.95) < BAND
    if rho >= 0.9:
        # The independent interval is the one that has failed by here: it
        # covers well under 90% at 0.9 and about 55% at 0.99.
        assert independent < 0.95 - BAND


def test_the_interval_is_exact_where_the_winner_meets_a_ceiling() -> None:
    # Unequal standard errors and strong correlation, so that some paths put
    # a ceiling on the winner. Coverage holds over all of them together.
    deviations = np.asarray([0.1, 0.3, 0.2, 0.5])
    correlation = np.asarray(
        [
            [1.0, 0.85, 0.6, 0.7],
            [0.85, 1.0, 0.5, 0.8],
            [0.6, 0.5, 1.0, 0.4],
            [0.7, 0.8, 0.4, 1.0],
        ]
    )
    aware, _, ceilings = correlated_coverage(
        np.asarray([0.2, 0.1, 0.25, 0.0]), deviations, correlation, 1500, seed=8
    )
    assert ceilings > 100
    assert abs(aware - 0.95) < BAND
