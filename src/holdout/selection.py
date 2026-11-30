"""The strategy that was chosen, and what its record is worth once that is allowed for.

:mod:`holdout.deflated` asks whether the best of a set of records is
significant and returns a probability. :mod:`holdout.multiple` haircuts it.
Neither answers the question that comes next, which is the one a committee
actually asks: *what is the selected strategy's Sharpe ratio?* The number
carried forward is almost always the winning estimate itself, and that
estimate was chosen for being large.

The device here is conditioning. Write ``x_i`` for the estimated Sharpe of
each candidate and ``s_i`` for its standard error, and suppose the estimates
are independent and approximately normal about their true values. The winner
is whichever ``x_i`` is largest. Hold the losers' estimates fixed and ask what
the winner's estimate was drawn from: it was drawn from ``N(mu_k, s_k)``
*restricted to the event that it exceeded the best of the others*. So the
conditional law is a truncated normal with a known truncation point, and every
quantity below -- the interval, the point estimate -- is an exact statement
about that law rather than an approximation to it.

Nothing here needs the losers' standard errors, and nothing here is a
correction factor applied to the naive answer.

**The ordinary interval's coverage collapses in the number of candidates.**
Under a null where every candidate has the same true Sharpe and a unit
standard error, the naive 95% interval on the *selected* strategy's estimate
covers that strategy's truth 95.1% of the time out of two candidates, 88.3%
out of five, 77.8% out of ten and **30.5% out of fifty**. The conditional
interval holds 94.8% to 95.2% across all four. The naive interval is not
slightly optimistic; past a few dozen candidates it is wrong twice as often
as it is right.

**The bias it is missing is the expected maximum, and that is checkable
against something already here.** The mean gap between the winning estimate
and the winner's own truth comes out 0.557, 1.156, 1.532 and 2.240 at two,
five, ten and fifty candidates, against
:func:`holdout.deflated.expected_maximum_normal` at 0.564, 1.163, 1.539 and
2.249 -- agreement to within 1.4%, from a simulation that knows nothing about
that function.

**The price is the width, and the mean width is the wrong way to quote it.**
The conditional intervals average 25.4 to 67.2 wide against the naive 3.92,
which sounds unusable. Their *medians* are 6.0, 9.0, 10.6 and 14.7 -- between
1.5 and 3.7 times the naive width. The gap between the two summaries is a
heavy right tail made entirely of near-ties at the top of the table, and
quoting the mean would describe the typical case by the worst one.

**The interval is finite however close the race was, which is not the natural
guess.** A winner that barely cleared the runner-up feels as though it should
be consistent with any true value at all. It is not: the conditional tail runs
from zero to one as the mean runs over the line, so every level is attained
at some finite mean. What actually happens is that the bound runs a long way
out, at a rate that is a formula rather than a surprise --
``log(1 / alpha) * deviation / margin``. At a margin of three hundredths of a
standard error the lower bound is 123 standard errors below the estimate
(-35.891 against the small-margin prediction's -35.889, on an estimate of 1.0
with a standard error of 0.3). An *exact* tie is the one degenerate case, and
it raises rather than returning an infinity.

**The one assumption is independence, and where it fails the two intervals
change places.** The conditional law holds the losers' estimates fixed and
treats the winner's as independent of them, which a parameter sweep over
neighbouring settings badly violates. Imposing an equicorrelation on ten
otherwise identical candidates (``selection_coverage(..., correlation=rho)``):

====  =====  ===========  =====  ===============  =====
rho   naive  independent  width  told ``rho``     width
====  =====  ===========  =====  ===============  =====
0.00  78.5%  94.9%        10.8   94.9%            10.8
0.50  85.5%  94.7%        14.4   94.8%            8.3
0.75  89.8%  91.3%        19.5   94.9%            6.6
0.80  90.7%  90.2%        21.5   94.9%            6.2
0.90  92.4%  84.3%        29.6   94.5%            5.1
0.99  94.2%  55.3%        90.0   94.4%            3.9
====  =====  ===========  =====  ===============  =====

Naive and independent cross between ``rho = 0.75`` and ``0.8``. Correlation
shrinks the winner's curse -- the mean selection bias falls from 1.53 to 0.15
across that range -- so the naive interval recovers, while the independent one
becomes *both wider and
less valid*, which is not a trade a reader would guess. Above a correlation
of roughly three quarters the independent interval is the wrong tool and the
ordinary interval is the better one. With fifty candidates the crossing is much
further out, because the naive interval has so much further to fall: at
``rho = 0.5`` it covers 67.8% against the independent interval's 94.9%.

**Unless the correlation is supplied.** ``selection_inference(...,
correlation=matrix)`` conditions on what each candidate shares with the winner
(the polyhedral argument of Lee, Sun, Sun and Taylor, 2016), and the interval
is exact again at any correlation: the last two columns above, the same paths
given to the interval that is told ``rho``. It also *narrows* as the
correlation rises, to 3.9 at 0.99 against the naive 3.92, because candidates
that are nearly one strategy were nearly not a search.

**And the correction costs nothing when the winner is clear, so it is not a
tax on every selection.** With one candidate four standard errors ahead of
nine others, the median conditional width is 4.10 against the naive 3.92 -- a
5% premium -- and the naive coverage has itself recovered to 94.3%. The
median-unbiased estimate behaves the same way: at a margin of four standard
errors over the runner-up it is the raw estimate to four decimal places, at
two standard errors it is 0.031 below, at one 0.314 below, and at a tenth of
a standard error it is 6.84 below. Everything in this module is a statement
about how close the race was, and nothing in it is a statement about how many
candidates there were.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .exceptions import InsufficientDataError, ValidationError
from .series import FloatArray

__all__ = [
    "LOG_TAIL_ASYMPTOTIC_FROM",
    "ConditionalInterval",
    "Selected",
    "SelectionInference",
    "conditional_interval",
    "log_normal_mass",
    "log_upper_tail",
    "median_unbiased_mean",
    "naive_interval",
    "select_best",
    "selection_coverage",
    "selection_inference",
    "truncated_tail",
]

# Above this many standard deviations the upper tail is taken from its
# asymptotic series rather than from ``erfc``. Chosen by a sweep over both the
# crossover and the number of terms: see :func:`log_upper_tail`.
LOG_TAIL_ASYMPTOTIC_FROM = 20.0

# ``(-1)**n (2n-1)!!``: the Mills-ratio asymptotic series for the upper tail.
_MILLS = (1.0, -1.0, 3.0, -15.0, 105.0, -945.0, 10395.0)

_SQRT_TWO = math.sqrt(2.0)
_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


def _finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return value


def _positive(name: str, value: float) -> float:
    _finite(name, value)
    if value <= 0.0:
        raise ValidationError(f"{name} must be positive, got {value!r}")
    return value


def log_upper_tail(z: float) -> float:
    """``log P(Z >= z)`` for a standard normal, accurate at every ``z``.

    Every quantity in this module is a ratio of two upper tails, and both can
    be far below the smallest positive double. ``math.erfc`` underflows to
    exactly zero around ``z = 38``, so the direct ratio becomes ``0.0 / 0.0``
    and returns a nan -- not a small number, a missing one. Below
    :data:`LOG_TAIL_ASYMPTOTIC_FROM` this is the log of ``erfc``, which is
    accurate there; above it, the Mills-ratio asymptotic series

        ``log P(Z >= z) = -z**2/2 - log(z sqrt(2 pi))
                          + log(1 - 1/z**2 + 3/z**4 - 15/z**6 + ...)``

    with coefficients ``(-1)**n (2n-1)!!``.

    **The crossover and the term count were swept rather than chosen, and the
    answer sits in a flat region rather than on a cliff.** Worst relative
    error against an independent implementation over ``z`` from 0.1 to 400:

    =========  ========  ========  ========
    crossover   5 terms   6 terms   7 terms
    =========  ========  ========  ========
    8          2.2e-08   3.7e-09   7.3e-10
    12         1.9e-10   1.4e-11   1.3e-12
    15         1.4e-11   6.6e-13   3.8e-14
    20         4.4e-13   1.2e-14   6.5e-16
    25         3.1e-14   7.1e-16   6.5e-16
    =========  ========  ========  ========

    Twenty and seven is the first cell at machine precision, and its
    neighbours in both directions are there too, so the choice is not
    balanced on a boundary.

    The version-independent statement of the same thing compares the series to
    ``erfc`` *below* the crossover, where both are good: the relative
    disagreement is 7.3e-10 at ``z = 8``, 1.3e-12 at 12, 1.3e-14 at 16 and
    2.8e-16 at 20. So by the time the series is actually used it is already
    exact, and the residual difference from any outside reference is that
    reference's rather than this one's -- which is a claim about this code and
    not about whatever it was checked against.
    """
    _finite("z", z)
    if z < LOG_TAIL_ASYMPTOTIC_FROM:
        tail = 0.5 * math.erfc(z / _SQRT_TWO)
        if tail <= 0.0:  # pragma: no cover - unreachable below the crossover
            raise ValidationError(f"the tail underflowed below the crossover at z={z!r}")
        return math.log(tail)
    inverse = 1.0 / (z * z)
    series = 0.0
    for coefficient in reversed(_MILLS):
        series = coefficient + inverse * series
    return -0.5 * z * z - math.log(z) - _LOG_SQRT_TWO_PI + math.log(series)


def _log_tail_or_limit(z: float) -> float:
    """:func:`log_upper_tail`, extended to the two infinities it is a limit at."""
    if z == math.inf:
        return -math.inf
    if z == -math.inf:
        return 0.0
    return log_upper_tail(z)


def _log_difference(larger: float, smaller: float) -> float:
    """``log(exp(larger) - exp(smaller))`` for ``larger >= smaller``."""
    if smaller == -math.inf:
        return larger
    return larger + math.log1p(-math.exp(smaller - larger))


def log_normal_mass(lower: float, upper: float) -> float:
    """``log P(lower <= Z <= upper)`` for a standard normal, either end infinite.

    A two-sided mass is a difference of two tails, and the difference is taken
    on whichever side of zero keeps both tails small, because that is the side
    on which each is known to machine precision. ``P(30 <= Z <= 31)`` is
    ``Q(30) - Q(31)``, two numbers near ``1e-198`` that are each exact; the
    same mass written as ``Phi(31) - Phi(30)`` is the difference of two numbers
    that are both ``1.0`` in floating point, and is zero. An interval
    straddling zero has a mass of at least a third of its larger half, and
    there the plain complement is accurate.
    """
    if math.isnan(lower) or math.isnan(upper):
        raise ValidationError(f"the bounds must not be nan, got {lower!r} and {upper!r}")
    if not lower < upper:
        raise ValidationError(f"the lower bound {lower!r} must lie below the upper {upper!r}")
    if lower >= 0.0:
        return _log_difference(_log_tail_or_limit(lower), _log_tail_or_limit(upper))
    if upper <= 0.0:
        return _log_difference(_log_tail_or_limit(-upper), _log_tail_or_limit(-lower))
    outside = math.exp(_log_tail_or_limit(upper)) + math.exp(_log_tail_or_limit(-lower))
    return math.log1p(-outside)


def truncated_tail(
    x: float, mean: float, deviation: float, lower: float, upper: float = math.inf
) -> float:
    """``P(X >= x | lower <= X <= upper)`` for ``X ~ N(mean, deviation**2)``.

    The conditional survival function of the truncated normal, computed as the
    exponential of a difference of two log masses so that it survives where
    both have underflowed. Asking about a point below the truncation is
    certain by definition rather than an error, and a point above it is
    impossible: the conditioning event already settles both.

    ``upper`` is infinite unless the selection placed a ceiling on the winner,
    which only correlated candidates can do (see :func:`select_best`). With no
    ceiling the result is computed exactly as it always was, from two one-sided
    tails, so that every figure quoted for the independent case is unchanged
    to the last bit rather than merely to rounding. ``lower`` may be ``-inf``
    when there is a ceiling and no floor.
    """
    _finite("x", x)
    _finite("mean", mean)
    _positive("deviation", deviation)
    if math.isnan(lower) or lower == math.inf:
        raise ValidationError(f"lower must be finite or -inf, got {lower!r}")
    if math.isnan(upper) or upper == -math.inf:
        raise ValidationError(f"upper must be finite or inf, got {upper!r}")
    if not lower < upper:
        raise ValidationError(f"lower {lower!r} must lie below upper {upper!r}")
    if x <= lower:
        return 1.0
    if x >= upper:
        return 0.0
    if upper == math.inf:
        _finite("lower", lower)
        numerator = log_upper_tail((x - mean) / deviation)
        denominator = log_upper_tail((lower - mean) / deviation)
        return math.exp(numerator - denominator)
    top = (upper - mean) / deviation
    numerator = log_normal_mass((x - mean) / deviation, top)
    denominator = log_normal_mass((lower - mean) / deviation, top)
    return math.exp(numerator - denominator)


@dataclass(frozen=True)
class Selected:
    """Which candidate won, and by how much.

    ``threshold`` is the truncation point of the winner's conditional law.
    For independent candidates it is the best of the *other* estimates. For
    correlated ones it is the lowest value the winner could have taken, with
    what the others share with it held fixed, and still have won; see
    :func:`select_best`. ``margin`` is how far the winner cleared it, in its
    own standard errors: the single number that decides whether conditioning
    changes the answer at all.

    ``ceiling`` is the highest such value, and it is infinite unless some
    other candidate is correlated with the winner by more than the ratio of
    the two standard errors -- in which case a higher draw for the winner
    would have lifted that candidate past it.
    """

    index: int
    estimate: float
    deviation: float
    threshold: float
    candidates: int
    ceiling: float = math.inf

    @property
    def margin(self) -> float:
        """How far the winner cleared the runner-up, in its standard errors."""
        return (self.estimate - self.threshold) / self.deviation


def _correlation_matrix(correlation: Sequence[Sequence[float]], size: int) -> FloatArray:
    """A validated correlation matrix for ``size`` estimates.

    Symmetric, a unit diagonal, entries in ``[-1, 1]`` and no negative
    eigenvalue beyond rounding. Each is checked because each failure produces
    a wrong interval rather than an error further down: an asymmetric matrix
    makes the truncation depend on which triangle was read, and an indefinite
    one describes estimates that cannot exist.
    """
    matrix: FloatArray = np.asarray(correlation, dtype=np.float64)
    if matrix.shape != (size, size):
        raise ValidationError(
            f"the correlation matrix is {matrix.shape} for {size} estimates; "
            f"it must be ({size}, {size})"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValidationError("the correlation matrix must be finite")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise ValidationError("the correlation matrix must be symmetric")
    if not np.allclose(np.diag(matrix), 1.0, rtol=0.0, atol=1e-12):
        raise ValidationError("the correlation matrix must have a unit diagonal")
    if np.any(np.abs(matrix) > 1.0 + 1e-12):
        raise ValidationError("every correlation must lie in [-1, 1]")
    smallest = float(np.linalg.eigvalsh(matrix)[0])
    if smallest < -1e-10:
        raise ValidationError(
            f"the correlation matrix is not positive semidefinite (an eigenvalue of {smallest:.3g})"
        )
    return matrix


def _truncation(
    estimates: Sequence[float],
    deviations: Sequence[float],
    correlation: FloatArray,
    best: int,
) -> tuple[float, float]:
    """The interval the winner's estimate could have moved in and still won.

    The polyhedral argument of Lee, Sun, Sun and Taylor (2016). Write each
    other estimate as the part it shares with the winner plus the rest,
    ``x_j = z_j + c_j x_k`` with ``c_j = cov(x_j, x_k) / var(x_k)``, so that
    ``z_j`` is independent of ``x_k``. Conditional on every ``z_j``, the event
    "``k`` won" is ``x_k (1 - c_j) >= z_j`` for every ``j``: a floor where
    ``c_j < 1`` and a ceiling where ``c_j > 1``. The winner's conditional law
    is then a normal truncated to the tightest of each, and that is exact.

    With no correlation ``c_j`` is zero, ``z_j`` is ``x_j`` and the floor is
    the runner-up's estimate, which is the independent case to the bit. Where
    ``c_j`` is exactly one the pair moves together and the constraint is
    ``z_j <= 0``, which the observation already satisfies whatever ``x_k``
    was, so it bounds nothing.
    """
    winner = estimates[best]
    floor = -math.inf
    ceiling = math.inf
    for index, estimate in enumerate(estimates):
        if index == best:
            continue
        share = float(correlation[index, best]) * deviations[index] / deviations[best]
        rest = estimate - share * winner
        slope = 1.0 - share
        if slope > 0.0:
            floor = max(floor, rest / slope)
        elif slope < 0.0:
            ceiling = min(ceiling, rest / slope)
    return floor, ceiling


def select_best(
    estimates: Sequence[float],
    deviations: Sequence[float],
    correlation: Sequence[Sequence[float]] | None = None,
) -> Selected:
    """The largest estimate, and the range it could have taken and still won.

    Ties are broken towards the lower index, which makes the selection a
    function of the data rather than of the iteration order. A tie leaves a
    margin of exactly zero, and every conditional quantity below is then
    degenerate in the way it should be: the data say nothing about which of
    two indistinguishable candidates is better.

    ``correlation`` is the correlation matrix of the *estimates* -- not of the
    returns, although for Sharpe ratios of the same length they are close.
    Without it the candidates are taken to be
    independent and ``threshold`` is the runner-up's estimate. With it the
    threshold is what the runner-up's estimate *would have needed the winner
    to beat* once what the two share is held fixed, which is always the lower
    of the two for a positive correlation, and is the reason correlated
    candidates owe less to luck: a common shock that lifted the winner lifted
    the others too, and cannot have been what separated them.
    """
    if len(estimates) != len(deviations):
        raise ValidationError(
            f"{len(estimates)} estimates against {len(deviations)} standard errors"
        )
    if len(estimates) < 2:
        raise InsufficientDataError(
            "selection inference needs at least two candidates; with one there was no selection"
        )
    for index, (estimate, deviation) in enumerate(zip(estimates, deviations, strict=True)):
        _finite(f"estimates[{index}]", estimate)
        _positive(f"deviations[{index}]", deviation)
    best = 0
    for index in range(1, len(estimates)):
        if estimates[index] > estimates[best]:
            best = index
    if correlation is None:
        threshold = max(estimate for index, estimate in enumerate(estimates) if index != best)
        return Selected(
            index=best,
            estimate=estimates[best],
            deviation=deviations[best],
            threshold=threshold,
            candidates=len(estimates),
        )
    matrix = _correlation_matrix(correlation, len(estimates))
    floor, ceiling = _truncation(estimates, deviations, matrix, best)
    return Selected(
        index=best,
        estimate=estimates[best],
        deviation=deviations[best],
        threshold=floor,
        candidates=len(estimates),
        ceiling=ceiling,
    )


@dataclass(frozen=True)
class ConditionalInterval:
    """An interval for the selected strategy's true Sharpe, and its price.

    ``lower`` is ``-inf`` when the data place no lower bound at all, which is
    not a failure: a winner that barely cleared the runner-up is consistent
    with any true value, because a low enough one is still occasionally the
    largest draw. The naive interval never admits that and is wrong to.
    """

    lower: float
    upper: float
    median: float
    level: float
    naive_lower: float
    naive_upper: float

    @property
    def width(self) -> float:
        """``upper - lower``, infinite when the lower bound is."""
        return self.upper - self.lower

    @property
    def naive_width(self) -> float:
        return self.naive_upper - self.naive_lower

    @property
    def inflation(self) -> float:
        """How many times wider than the naive interval. Infinite when unbounded."""
        return self.width / self.naive_width

    @property
    def bounded(self) -> bool:
        return math.isfinite(self.lower)


def _inverse_normal(probability: float) -> float:
    """The standard normal quantile, by bisection on ``erfc``.

    A bisection rather than a rational approximation because this is called
    once per interval and the accuracy is then the machine's rather than the
    approximation's.
    """
    low, high = -40.0, 40.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if 0.5 * math.erfc(-middle / _SQRT_TWO) < probability:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def naive_interval(estimate: float, deviation: float, level: float = 0.95) -> tuple[float, float]:
    """The interval that ignores the selection: ``estimate +- z * deviation``.

    Here to be reported beside the conditional one rather than to be used.
    """
    _finite("estimate", estimate)
    _positive("deviation", deviation)
    if not 0.0 < level < 1.0:
        raise ValidationError(f"level must lie in (0, 1), got {level!r}")
    half = _inverse_normal(0.5 * (1.0 + level)) * deviation
    return estimate - half, estimate + half


def _require_strict_winner(estimate: float, threshold: float, ceiling: float = math.inf) -> None:
    """An exact tie carries no information, and is an error rather than an infinity.

    If the winning estimate did not strictly exceed the runner-up's, the
    conditional law is degenerate: the conditioning event is "the estimate was
    at least the threshold", which the observation satisfies with certainty
    under every true value, so the confidence set is the whole line. Returning
    an interval of infinite width would be arithmetically right and useless;
    saying so is more use to a caller who can go and look at why two records
    tied.
    """
    if estimate <= threshold:
        raise ValidationError(
            f"the selected estimate {estimate!r} does not exceed the runner-up "
            f"{threshold!r}, so conditioning on the selection says nothing: every "
            "true value is consistent with it"
        )
    if estimate >= ceiling:
        raise ValidationError(
            f"the selected estimate {estimate!r} does not lie below its ceiling "
            f"{ceiling!r}, so a correlated candidate tied it and conditioning on the "
            "selection says nothing: every true value is consistent with it"
        )


def _bounds(threshold: float, ceiling: float) -> None:
    if math.isnan(threshold) or threshold == math.inf:
        raise ValidationError(f"threshold must be finite or -inf, got {threshold!r}")
    if math.isnan(ceiling) or ceiling == -math.inf:
        raise ValidationError(f"ceiling must be finite or inf, got {ceiling!r}")


def _invert(
    estimate: float, deviation: float, threshold: float, target: float, ceiling: float = math.inf
) -> float:
    """The mean under which the observed estimate sits at conditional tail ``target``.

    ``truncated_tail(estimate, mean, deviation, threshold)`` is strictly
    *increasing* in ``mean`` -- raise the mean and the observed value stops
    looking like a large draw -- running from zero as the mean falls without
    bound to one as it rises. Every target in ``(0, 1)`` therefore has exactly
    one solution, and the interval is finite however close the race was. That
    is worth stating because the opposite is the natural guess: a winner that
    barely cleared the runner-up feels as though it should admit any true
    value at all, and what actually happens is that the bound runs to a
    hundred standard errors rather than to minus infinity.

    The bracket is grown outwards rather than guessed, because the distance to
    the solution is not a few standard errors: it goes like
    ``log(1 / target) * deviation / margin``, so a margin of a thirtieth of a
    standard error puts the lower bound a hundred and ten standard errors
    below the estimate.

    A ceiling changes none of that. Raising the mean pushes the conditional
    law against the ceiling, which still lies above the observation, so the
    tail still runs to one; it is the same monotone family truncated twice.
    """
    low = min(threshold, estimate) - deviation if math.isfinite(threshold) else estimate - deviation
    scale = deviation
    for _ in range(400):
        if truncated_tail(estimate, low, deviation, threshold, ceiling) < target:
            break
        low -= scale
        scale *= 1.5
    else:  # pragma: no cover - 400 growing steps overshoot any float
        return -math.inf
    high = estimate + deviation
    scale = deviation
    for _ in range(400):
        if truncated_tail(estimate, high, deviation, threshold, ceiling) > target:
            break
        high += scale
        scale *= 1.5
    else:  # pragma: no cover - as above
        return math.inf
    for _ in range(200):
        middle = 0.5 * (low + high)
        if truncated_tail(estimate, middle, deviation, threshold, ceiling) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def median_unbiased_mean(
    estimate: float, deviation: float, threshold: float, *, ceiling: float = math.inf
) -> float:
    """The true Sharpe under which the winning estimate was the conditional median.

    The point estimate with no selection bias in it, in the sense that it is
    as likely to sit above the truth as below once the selection is
    conditioned on. It is always below the raw estimate, and :func:`Selected`
    says by how much it should be: the shortfall is a function of the margin
    over the runner-up.

    With a ``ceiling`` -- which only correlated candidates produce -- the
    estimate can sit *above* the raw one: a winner that was close to being
    overtaken by a correlated rival from above was, if anything, a low draw.
    """
    _finite("estimate", estimate)
    _positive("deviation", deviation)
    _bounds(threshold, ceiling)
    _require_strict_winner(estimate, threshold, ceiling)
    return _invert(estimate, deviation, threshold, 0.5, ceiling)


def conditional_interval(
    estimate: float,
    deviation: float,
    threshold: float,
    level: float = 0.95,
    *,
    ceiling: float = math.inf,
) -> ConditionalInterval:
    """A confidence interval for the selected strategy's true Sharpe ratio.

    Exact under the model, not asymptotic: the winning estimate's conditional
    law is a normal truncated below at ``threshold``, and the bounds are the
    means at which the observed estimate sits at the conditional quantiles
    ``alpha / 2`` and ``1 - alpha / 2``. Inverting a tail probability in the
    parameter is the standard construction and it inherits the conditional
    law's exactness.

    ``threshold`` and ``ceiling`` are the two ends of the truncation, as
    :func:`select_best` reports them. The ceiling is infinite, and the
    threshold the runner-up's estimate, unless the candidates were correlated.
    """
    _finite("estimate", estimate)
    _positive("deviation", deviation)
    _bounds(threshold, ceiling)
    if not 0.0 < level < 1.0:
        raise ValidationError(f"level must lie in (0, 1), got {level!r}")
    _require_strict_winner(estimate, threshold, ceiling)
    alpha = 1.0 - level
    naive_low, naive_high = naive_interval(estimate, deviation, level)
    return ConditionalInterval(
        lower=_invert(estimate, deviation, threshold, alpha / 2.0, ceiling),
        upper=_invert(estimate, deviation, threshold, 1.0 - alpha / 2.0, ceiling),
        median=_invert(estimate, deviation, threshold, 0.5, ceiling),
        level=level,
        naive_lower=naive_low,
        naive_upper=naive_high,
    )


@dataclass(frozen=True)
class SelectionInference:
    """Everything the selection says about the winner, in one object."""

    selected: Selected
    interval: ConditionalInterval

    @property
    def shrinkage(self) -> float:
        """How much the median-unbiased estimate falls short of the raw one.

        Positive whenever the truncation is a floor alone. Correlated
        candidates can also put a ceiling on the winner, and a winner close
        under its ceiling shrinks *upwards*: the shrinkage is then negative.
        """
        return self.selected.estimate - self.interval.median


def selection_inference(
    estimates: Sequence[float],
    deviations: Sequence[float],
    level: float = 0.95,
    *,
    correlation: Sequence[Sequence[float]] | None = None,
) -> SelectionInference:
    """Select the best record and say what its Sharpe ratio is worth.

    The whole of the module's answer: which candidate won, how far it cleared
    the runner-up in its own standard errors, the median-unbiased estimate of
    its true Sharpe, the conditional interval, and the naive interval beside
    it for comparison.

    ``correlation`` is the correlation matrix of the estimates. Give it for a
    sweep over neighbouring parameters, where the independent answer is the
    wrong one and, past a correlation of about three quarters, worse than the
    naive interval; with it the conditioning is exact again.
    """
    selected = select_best(estimates, deviations, correlation)
    return SelectionInference(
        selected=selected,
        interval=conditional_interval(
            selected.estimate,
            selected.deviation,
            selected.threshold,
            level,
            ceiling=selected.ceiling,
        ),
    )


def selection_coverage(
    truths: Sequence[float],
    deviations: Sequence[float],
    *,
    level: float = 0.95,
    paths: int = 4_000,
    seed: int = 0,
    correlation: float = 0.0,
) -> dict[str, float]:
    """Simulate how often each interval covers the *selected* strategy's truth.

    Draws each candidate's estimate as ``N(truth, deviation**2)``, selects the
    largest, and asks whether each interval contains the true Sharpe *of the
    one that was selected* -- which changes from path to path, and is the
    whole difficulty. Returns the two coverages, the mean selection bias, the
    widths and the fraction of paths on which the conditional bound ran off.

    ``correlation`` is an equicorrelation between the candidates' estimates,
    imposed through a single common factor. It exists to test this module's
    one real assumption rather than to restate it: the conditional law holds
    the losers' estimates fixed and treats the winner's as independent of
    them, which a parameter sweep over neighbouring settings badly violates.
    Whether that makes the interval conservative or anti-conservative is a
    question with an answer, and it is not the same answer at both ends.

    Under a correlation the same paths are also given to the interval that is
    *told* the correlation, ``selection_inference(..., correlation=matrix)``,
    and its coverage and median width are reported beside the independent
    one's as ``correlated_coverage`` and ``median_correlated_width``. With no
    correlation the two intervals are the same object, and so are the figures.

    Here so the numbers in this module's docstring can be reproduced from the
    installed package rather than taken on trust.
    """
    if len(truths) != len(deviations):
        raise ValidationError(f"{len(truths)} truths against {len(deviations)} standard errors")
    if len(truths) < 2:
        raise InsufficientDataError("coverage under selection needs at least two candidates")
    if paths < 1:
        raise ValidationError(f"the path count must be positive, got {paths}")
    if not 0.0 < level < 1.0:
        raise ValidationError(f"level must lie in (0, 1), got {level!r}")
    for index, (truth, deviation) in enumerate(zip(truths, deviations, strict=True)):
        _finite(f"truths[{index}]", truth)
        _positive(f"deviations[{index}]", deviation)

    if not 0.0 <= correlation < 1.0:
        raise ValidationError(f"correlation must lie in [0, 1), got {correlation!r}")

    generator = np.random.default_rng(seed)
    centres: FloatArray = np.asarray(truths, dtype=np.float64)
    scales: FloatArray = np.asarray(deviations, dtype=np.float64)
    shocks: FloatArray = generator.standard_normal(size=(paths, len(truths)))
    if correlation > 0.0:
        common: FloatArray = generator.standard_normal(size=(paths, 1))
        shocks = math.sqrt(correlation) * common + math.sqrt(1.0 - correlation) * shocks
    draws: FloatArray = centres + scales * shocks
    matrix = (
        [[1.0 if i == j else correlation for j in range(len(truths))] for i in range(len(truths))]
        if correlation > 0.0
        else None
    )

    naive_hits = 0
    conditional_hits = 0
    bias = 0.0
    unbounded = 0
    conditional_width = 0.0
    naive_width = 0.0
    widths: list[float] = []
    correlated_hits = 0
    correlated_widths: list[float] = []
    for path in range(paths):
        row = [float(value) for value in draws[path]]
        inference = selection_inference(row, deviations, level)
        truth = float(centres[inference.selected.index])
        if matrix is not None:
            told = selection_inference(row, deviations, level, correlation=matrix).interval
            if told.lower <= truth <= told.upper:
                correlated_hits += 1
            if told.bounded:
                correlated_widths.append(told.width)
        bias += inference.selected.estimate - truth
        if inference.interval.naive_lower <= truth <= inference.interval.naive_upper:
            naive_hits += 1
        if inference.interval.lower <= truth <= inference.interval.upper:
            conditional_hits += 1
        naive_width += inference.interval.naive_width
        if inference.interval.bounded:
            conditional_width += inference.interval.width
            widths.append(inference.interval.width)
        else:
            unbounded += 1
    bounded = paths - unbounded
    if matrix is None:
        correlated_hits = conditional_hits
        correlated_widths = widths
    return {
        "naive_coverage": naive_hits / paths,
        "conditional_coverage": conditional_hits / paths,
        "mean_selection_bias": bias / paths,
        "unbounded_fraction": unbounded / paths,
        "mean_naive_width": naive_width / paths,
        "mean_bounded_conditional_width": (conditional_width / bounded if bounded else math.inf),
        # The widths have a heavy right tail -- a near-tie at the top puts a
        # bound a hundred standard errors out -- so the mean overstates what a
        # typical conditional interval looks like by a factor of several. Both
        # are reported because neither alone is the honest summary.
        "median_bounded_conditional_width": (
            sorted(widths)[len(widths) // 2] if widths else math.inf
        ),
        "correlated_coverage": correlated_hits / paths,
        "median_correlated_width": (
            sorted(correlated_widths)[len(correlated_widths) // 2]
            if correlated_widths
            else math.inf
        ),
    }
