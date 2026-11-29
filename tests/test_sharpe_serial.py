"""Sharpe inference under serial correlation.

The independent-returns variance of the Sharpe estimator is the special case
of a formula with two long-run factors, one for the sample mean and one for
the sample standard deviation. These tests hold the general formula to three
things: the special case, to the bit; simulation of Gaussian autoregressive
records, where the formula is exact asymptotically; and the coverage of an
interval built from autocorrelations *estimated* off each record, which is how
it will actually be used.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from holdout import (
    ValidationError,
    serial_variance_factors,
    sharpe_standard_error,
)
from holdout.moments import autocorrelation
from holdout.series import FloatArray
from holdout.sharpe import sharpe_variance_term

# --- the factors ----------------------------------------------------------- #


def test_no_autocorrelations_is_the_independent_case() -> None:
    assert serial_variance_factors(()) == (1.0, 1.0)
    assert serial_variance_factors(np.zeros(5)) == (1.0, 1.0)


def test_factors_by_hand() -> None:
    mean, dispersion = serial_variance_factors([0.5, 0.25, -0.1])
    assert mean == pytest.approx(1.0 + 2.0 * 0.65, rel=1e-15)
    assert dispersion == pytest.approx(1.0 + 2.0 * (0.25 + 0.0625 + 0.01), rel=1e-15)


def test_ar1_factors_converge_to_the_closed_form() -> None:
    rho = 0.6
    lags = rho ** np.arange(1, 200)
    mean, dispersion = serial_variance_factors(lags)
    assert mean == pytest.approx((1 + rho) / (1 - rho), rel=1e-12)
    assert dispersion == pytest.approx((1 + rho * rho) / (1 - rho * rho), rel=1e-12)


@pytest.mark.parametrize("bad", [[1.5], [float("nan")], [-0.5], [-0.3, -0.3]])
def test_impossible_autocorrelations_are_refused(bad: list[float]) -> None:
    with pytest.raises(ValidationError):
        serial_variance_factors(bad)


# --- the special case, exactly --------------------------------------------- #


@pytest.mark.parametrize(
    ("sr", "skew", "kurt"),
    [(0.1, 0.0, 3.0), (0.08, -1.2, 7.0), (0.3, 0.5, 4.0), (-0.2, 0.9, 12.0), (0.0, 0.0, 1.0)],
)
def test_zero_autocorrelation_changes_nothing(sr: float, skew: float, kurt: float) -> None:
    """Not approximately: the same float, so no figure published before moves."""
    iid = sharpe_variance_term(sr, skew, kurt)
    assert sharpe_variance_term(sr, skew, kurt, ()) == iid
    assert sharpe_variance_term(sr, skew, kurt, [0.0, 0.0]) == iid
    assert sharpe_variance_term(sr, skew, kurt) == max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 0)


# --- the formula against simulation ---------------------------------------- #


def gaussian_ar1(n: int, rho: float, reps: int, seed: int) -> FloatArray:
    """``reps`` stationary AR(1) records with unit marginal variance."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((reps, n)) * math.sqrt(1.0 - rho * rho)
    x = np.empty((reps, n))
    x[:, 0] = rng.standard_normal(reps)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + shocks[:, t]
    return x


def sample_sharpes(x: FloatArray) -> FloatArray:
    return np.asarray(x.mean(axis=1) / x.std(axis=1, ddof=1))


@pytest.mark.parametrize("rho", [0.3, -0.3, 0.6])
@pytest.mark.parametrize("sharpe", [0.1, 0.5])
def test_standard_error_matches_simulation(rho: float, sharpe: float) -> None:
    """Within 5% of 4,000 simulated estimates, where the iid figure is 22% or more out.

    The standard error of a standard deviation over 4,000 draws is about 1.1%,
    so 5% is some four and a half of them. The second assertion is what makes
    the first worth having: at these correlations a bound of 5% can tell the
    two formulas apart, and the independent one fails it.
    """
    n = 1000
    simulated = float(np.std(sample_sharpes(gaussian_ar1(n, rho, 4000, seed=11) + sharpe)))
    lags = rho ** np.arange(1, 200)
    serial = sharpe_standard_error(sharpe, n, autocorrelations=lags)
    iid = sharpe_standard_error(sharpe, n)
    assert simulated / serial == pytest.approx(1.0, abs=0.05)
    assert abs(simulated / iid - 1.0) > 0.15


def test_both_factors_are_needed() -> None:
    """Scaling the whole iid term by the mean's factor alone overstates at a large ratio.

    At a per-period ratio of 1.5 and rho of 0.6 the dispersion's share is
    large enough that using one factor for both shares is visibly wrong: it
    puts the standard error 17% above the simulated one, against 1% for the
    two-factor formula.
    """
    n, rho, sharpe = 1000, 0.6, 1.5
    simulated = float(np.std(sample_sharpes(gaussian_ar1(n, rho, 4000, seed=12) + sharpe)))
    lags = rho ** np.arange(1, 200)
    mean_factor, _ = serial_variance_factors(lags)
    both = sharpe_standard_error(sharpe, n, autocorrelations=lags)
    one = sharpe_standard_error(sharpe, n) * math.sqrt(mean_factor)
    assert simulated / both == pytest.approx(1.0, abs=0.05)
    assert simulated / one < 0.9


def test_interval_coverage_with_estimated_autocorrelations() -> None:
    """A 95% interval from each record's own estimated lags covers near 95%.

    Two thousand AR(1) records at rho = 0.5, each 2,000 periods, ten lags
    estimated from the record itself. Measured: 94.6% covered, against 74.6%
    for the iid interval, which is too narrow by a median factor of 1.72
    where the true one is the square root of three.
    """
    n, rho, sharpe, reps = 2000, 0.5, 0.05, 2000
    x = gaussian_ar1(n, rho, reps, seed=13) + sharpe
    estimates = sample_sharpes(x)
    z = stats.norm.ppf(0.975)
    serial_hits = iid_hits = 0
    for row, estimate in zip(x, estimates, strict=True):
        lags = autocorrelation(row, 10)
        serial = sharpe_standard_error(float(estimate), n, autocorrelations=lags)
        iid = sharpe_standard_error(float(estimate), n)
        serial_hits += abs(estimate - sharpe) <= z * serial
        iid_hits += abs(estimate - sharpe) <= z * iid
    assert 0.93 <= serial_hits / reps <= 0.97
    assert iid_hits / reps < 0.80
