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
    deflate_trials,
    deflated_sharpe_ratio,
    estimate_sharpe,
    expected_maximum_sharpe,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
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
    with pytest.raises(ValidationError):
        probabilistic_sharpe_ratio(0.1, 500, autocorrelations=bad)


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


# --- the tests that use it ------------------------------------------------- #


def test_psr_by_hand_with_autocorrelations() -> None:
    sr, n, bench, lags = 0.08, 750, 0.02, [0.2, 0.1]
    term = (1 + 2 * 0.3) * 1 + (1 + 2 * 0.05) * 0.5 * sr * sr
    z = (sr - bench) * math.sqrt(n - 1) / math.sqrt(term)
    got = probabilistic_sharpe_ratio(sr, n, benchmark=bench, autocorrelations=lags)
    assert got == pytest.approx(stats.norm.cdf(z), rel=1e-12)


def test_positive_autocorrelation_makes_psr_less_confident() -> None:
    iid = probabilistic_sharpe_ratio(0.06, 1000)
    smoothed = probabilistic_sharpe_ratio(0.06, 1000, autocorrelations=[0.4])
    alternating = probabilistic_sharpe_ratio(0.06, 1000, autocorrelations=[-0.3])
    assert 0.5 < smoothed < iid < alternating < 1.0


@pytest.mark.parametrize(
    ("sr", "bench", "skew", "kurt", "conf", "lags"),
    [
        (0.1, 0.0, 0.0, 3.0, 0.95, [0.3]),
        (0.08, 0.02, -1.2, 7.0, 0.99, [0.25, 0.1, 0.05]),
        (0.3, 0.1, 0.5, 4.0, 0.9, [-0.2]),
    ],
)
def test_minimum_track_record_length_still_inverts_psr(
    sr: float, bench: float, skew: float, kurt: float, conf: float, lags: list[float]
) -> None:
    n = minimum_track_record_length(
        sr, benchmark=bench, confidence=conf, skewness=skew, kurtosis=kurt, autocorrelations=lags
    )
    term = sharpe_variance_term(sr, skew, kurt, lags)
    z = (sr - bench) * math.sqrt(n - 1) / math.sqrt(term)
    assert stats.norm.cdf(z) == pytest.approx(conf, rel=1e-12)
    ceiling = probabilistic_sharpe_ratio(
        sr, math.ceil(n), benchmark=bench, skewness=skew, kurtosis=kurt, autocorrelations=lags
    )
    assert ceiling >= conf


def test_positive_autocorrelation_lengthens_the_track_record_by_the_mean_factor() -> None:
    """At a small ratio the extra length is very nearly the mean's long-run factor."""
    iid = minimum_track_record_length(0.05)
    smoothed = minimum_track_record_length(0.05, autocorrelations=[0.3])
    assert (smoothed - 1) / (iid - 1) == pytest.approx(1.6, rel=1e-3)


def test_deflated_sharpe_passes_autocorrelations_to_the_selected_estimate() -> None:
    benchmark = expected_maximum_sharpe(50, 0.0004)
    for lags in ([], [0.35, 0.1]):
        deflated = deflated_sharpe_ratio(
            0.12, 1250, n_trials=50, trials_variance=0.0004, autocorrelations=lags
        )
        direct = probabilistic_sharpe_ratio(0.12, 1250, benchmark=benchmark, autocorrelations=lags)
        assert deflated == direct
    assert deflated_sharpe_ratio(
        0.12, 1250, n_trials=50, trials_variance=0.0004, autocorrelations=[0.35, 0.1]
    ) < deflated_sharpe_ratio(0.12, 1250, n_trials=50, trials_variance=0.0004)


def test_a_skew_the_approximation_cannot_carry_is_refused() -> None:
    """Scaled separately, the two shares can cross zero at an extreme skew.

    ``mean_factor * (1 - skew * SR)`` goes negative once ``skew * SR`` passes
    one; independent returns are rescued by Pearson's bound on the kurtosis,
    and correlated ones need the dispersion factor to be large enough too.
    """
    with pytest.raises(ValidationError, match="no standard error"):
        sharpe_variance_term(1.0, 4.0, 17.0, [0.2] * 20)
    assert sharpe_variance_term(1.0, 4.0, 17.0) >= 0.0


# --- the estimate's own interval ------------------------------------------ #


def test_estimate_interval_widens_about_the_same_centre() -> None:
    record = gaussian_ar1(2520, 0.4, 1, seed=14)[0] * 0.01 + 0.0005
    estimate = estimate_sharpe(record, periods_per_year=252)
    lags = autocorrelation(record, 5)
    for method in ("normal", "mertens"):
        iid = estimate.standard_error(method)
        serial = estimate.standard_error(method, autocorrelations=lags)
        term = sharpe_variance_term(
            estimate.value,
            *((0.0, 3.0) if method == "normal" else (estimate.skewness, estimate.kurtosis)),
            lags,
        )
        assert serial == pytest.approx(math.sqrt(term / estimate.n), rel=1e-15)
        assert serial > iid
        assert estimate.annualised_standard_error(method, autocorrelations=lags) == pytest.approx(
            serial * math.sqrt(252), rel=1e-15
        )
    lo, hi = estimate.confidence_interval(annualise=True)
    wide_lo, wide_hi = estimate.confidence_interval(annualise=True, autocorrelations=lags)
    assert wide_lo < lo < hi < wide_hi
    assert (wide_lo + wide_hi) / 2 == pytest.approx((lo + hi) / 2, rel=1e-12)
    assert estimate.confidence_interval(autocorrelations=()) == estimate.confidence_interval()


# --- from a matrix of trials ------------------------------------------------ #


def smoothed_sweep(seed: int) -> FloatArray:
    """Nineteen independent noise trials and one smoothed winner, 1,500 periods."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((1500, 19)) * 0.01
    winner = gaussian_ar1(1500, 0.5, 1, seed=seed + 1)[0] * 0.01 + 0.0012
    return np.column_stack([noise, winner])


def test_deflate_trials_without_lags_is_unchanged() -> None:
    sweep = smoothed_sweep(21)
    plain = deflate_trials(sweep)
    zero = deflate_trials(sweep, lags=0)
    assert plain == zero
    assert zero.autocorrelations == ()


def test_deflate_trials_lags_widen_both_figures_and_nothing_else() -> None:
    sweep = smoothed_sweep(21)
    plain = deflate_trials(sweep)
    lagged = deflate_trials(sweep, lags=3)
    assert lagged.selected == plain.selected == 19
    assert lagged.estimate == plain.estimate
    assert lagged.expected_maximum == plain.expected_maximum
    rho = autocorrelation(sweep[:, 19], 3)
    assert lagged.autocorrelations == tuple(float(r) for r in rho)
    assert lagged.probabilistic == probabilistic_sharpe_ratio(
        plain.estimate.value,
        plain.estimate.n,
        skewness=plain.estimate.skewness,
        kurtosis=plain.estimate.kurtosis,
        autocorrelations=rho,
    )
    assert lagged.deflated == probabilistic_sharpe_ratio(
        plain.estimate.value,
        plain.estimate.n,
        benchmark=plain.expected_maximum,
        skewness=plain.estimate.skewness,
        kurtosis=plain.estimate.kurtosis,
        autocorrelations=rho,
    )
    assert lagged.probabilistic < plain.probabilistic
    assert lagged.deflated < plain.deflated


@pytest.mark.parametrize("bad", [-1, 1.5])
def test_deflate_trials_refuses_a_lag_count_that_is_not_one(bad: float) -> None:
    with pytest.raises(ValidationError, match="lags"):
        deflate_trials(smoothed_sweep(21), lags=bad)  # type: ignore[arg-type]
