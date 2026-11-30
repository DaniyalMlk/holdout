"""The correlation of Sharpe ratio estimates, against a simulation of them.

The selection interval needs how the candidates' *estimates* move together.
``sharpe_correlation`` gives the normal-theory answer, which is the returns'
correlation pulled towards zero by the ratios themselves. The check is a
simulation that computes thousands of sample Sharpe ratios and correlates
them directly, and it is run where the ratios are large enough that the
formula and the returns' correlation disagree by more than the simulation's
own error -- otherwise it could not tell them apart.
"""

from __future__ import annotations

import numpy as np
import pytest

from holdout import ValidationError, check_correlation, sharpe_correlation, trial_correlation
from holdout.series import FloatArray

MEANS = np.asarray([0.6, 0.5, -0.4])
RETURNS_CORRELATION = np.asarray([[1.0, 0.8, 0.3], [0.8, 1.0, 0.1], [0.3, 0.1, 1.0]])


def formula(ratios: FloatArray, rho: FloatArray) -> FloatArray:
    value: FloatArray = (rho + 0.5 * np.outer(ratios, ratios) * rho**2) / np.sqrt(
        np.outer(1.0 + 0.5 * ratios**2, 1.0 + 0.5 * ratios**2)
    )
    np.fill_diagonal(value, 1.0)
    return value


def simulated_estimator_correlation(periods: int, paths: int, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed)
    root = np.linalg.cholesky(RETURNS_CORRELATION)
    draws = rng.standard_normal((paths, periods, 3)) @ root.T + MEANS
    ratios = draws.mean(axis=1) / draws.std(axis=1, ddof=1)
    simulated: FloatArray = np.atleast_2d(
        np.asarray(np.corrcoef(ratios, rowvar=False), dtype=np.float64)
    )
    return simulated


def test_the_formula_matches_the_simulated_estimators() -> None:
    simulated = simulated_estimator_correlation(60, 8000, seed=3)
    population = formula(MEANS, RETURNS_CORRELATION)
    off = ~np.eye(3, dtype=bool)
    assert np.max(np.abs(simulated - population)[off]) < 0.02
    # And it is closer than the returns' correlation, on the two pairs where
    # the two differ by more than the simulation's error.
    for i, j in [(0, 1), (0, 2)]:
        assert abs(simulated[i, j] - population[i, j]) < abs(
            simulated[i, j] - RETURNS_CORRELATION[i, j]
        )


def test_the_estimate_from_returns_reaches_the_formula() -> None:
    rng = np.random.default_rng(4)
    root = np.linalg.cholesky(RETURNS_CORRELATION)
    returns = rng.standard_normal((40_000, 3)) @ root.T + MEANS
    estimated = sharpe_correlation(returns)
    assert np.max(np.abs(estimated - formula(MEANS, RETURNS_CORRELATION))) < 0.02


def test_at_zero_sharpe_it_is_the_returns_correlation() -> None:
    rng = np.random.default_rng(5)
    returns = rng.standard_normal((300, 4))
    returns -= returns.mean(axis=0)
    np.testing.assert_allclose(
        sharpe_correlation(returns), trial_correlation(returns), rtol=0.0, atol=1e-15
    )


def test_it_is_a_correlation_matrix() -> None:
    rng = np.random.default_rng(6)
    returns = rng.standard_normal((50, 6)) * 0.5 + rng.uniform(-0.8, 0.8, size=6)
    matrix = sharpe_correlation(returns)
    assert np.all(np.diag(matrix) == 1.0)
    check_correlation(matrix, tolerance=1e-14)


def test_a_constant_column_is_refused() -> None:
    returns = np.column_stack([np.linspace(0.0, 1.0, 20), np.full(20, 0.01)])
    with pytest.raises(ValidationError, match="zero variance"):
        sharpe_correlation(returns)
