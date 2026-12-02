# Roadmap

A library for deciding whether a backtest is evidence of anything. Every
strategy search produces a best result; the question is how much of that result
survives once the search itself is accounted for. The phases build from the
inference on a single Sharpe ratio outwards to the whole search: many trials,
many splits of the data, and many strategies tested against one benchmark.

## Phase 1 — Return series and Sharpe ratio inference

- [x] Return series validation with errors that name the offending observation
- [x] Sample skewness and kurtosis with the bias convention stated, checked against SciPy
- [x] Sharpe ratio with annualisation, and its standard error under normal (Lo) and non-normal (Mertens) returns
- [x] Serial-correlation-adjusted annualisation (Lo)
- [x] Packaging, type checking, linting and continuous integration

## Phase 2 — Probabilistic and deflated Sharpe ratio

- [x] Probabilistic Sharpe ratio against an arbitrary benchmark
- [x] Minimum track record length
- [x] Expected maximum Sharpe ratio across independent trials, checked against simulation
- [x] Deflated Sharpe ratio reproducing the published worked example
- [x] Effective number of independent trials from a correlation matrix of trial returns

## Phase 3 — Multiple testing

- [x] Bonferroni, Šidák, Holm, Benjamini–Hochberg and Benjamini–Yekutieli adjusted p-values, checked against their definitions
- [x] Harvey–Liu haircut Sharpe ratio under each adjustment
- [x] Minimum t-statistic for a given number of trials and error rate
- [x] Family-wise error and false discovery rates checked by simulation

## Phase 4 — Probability of backtest overfitting

- [x] Combinatorially symmetric cross-validation over a performance matrix
- [x] Probability of backtest overfitting and the logit distribution behind it
- [x] Performance degradation and probability of loss out of sample
- [x] Validation: pure noise sits near one half, a genuine edge near zero

## Phase 5 — Cross-validation for overlapping labels

- [x] Walk-forward splits, expanding and rolling
- [x] Purged k-fold with an embargo on label intervals
- [x] Combinatorial purged cross-validation with backtest path assembly
- [x] Leakage audit that fails if any training label overlaps a test label

## Phase 6 — Bootstrap tests of superior predictive ability

- [x] Stationary bootstrap with automatic block length selection
- [x] White's Reality Check
- [x] Hansen's test for superior predictive ability
- [x] Romano–Wolf stepdown to name which strategies beat the benchmark
- [x] Size and power checked by simulation

## Phase 7 — Command line and examples

- [x] CSV loading for single series and strategy matrices
- [x] `holdout` command with `sharpe`, `deflate`, `pbo`, `spa` and `sample-data`
- [x] Worked examples runnable end to end
- [x] Clean-wheel installation checked in continuous integration

## Phase 8 — Installable from a package index

- [x] Distribution name distinct from the taken one, import name unchanged
- [x] SPDX licence expression, with the licence file inside both artefacts
- [x] `--version` checked against the packaged metadata, not just printed
- [x] Metadata tests: version agreement, typing marker, entry points, licence
- [x] Tag-driven release with a version guard and no stored credential
- [x] First release on the index: 0.1.0, wheel and sdist, from the tag-driven
      workflow

## Phase 9 — A confidence set, with no benchmark to nominate

Every test in phase 6 needs a benchmark, so none of them answers the question a
parameter sweep actually raises: of thirty candidates with no incumbent among
them, which can be told apart from the best? Nominating the sample-best as the
benchmark is not a repair — it is chosen by the data the test runs on, so under
the null it is the luckiest series present.

- [x] The equivalence test, the elimination rule, and the sequence repeated
      until it stops rejecting
- [x] Both statistics from Hansen, Lunde and Nason (2011), since neither
      dominates the other
- [x] A p-value per model, monotone in the elimination order, so every level is
      readable from one bootstrap
- [x] The stationary bootstrap already here, resampling every model on the same
      rows
- [x] Coverage of the true best model checked by simulation
- [x] Degenerate columns refused against a relative threshold, not an absolute one
- [x] An `mcs` command, and a worked example over both sweeps

Measured. On the driftless sweep all thirty rules survive under both statistics.
On the sweep with a genuine drift — deflated Sharpe ratio 0.971, so the best rule
clears the search that produced it — 29 of 30 rules are still in the 10% set, and
the surviving set spans 9.3% of annualised mean return.

Coverage: over 120 replications with five models 0.04 apart in true mean, the
true best model was in the 10% set 120 times out of 120 under both statistics.
Over-coverage is expected and is not a defect — the bound is asymptotic and
one-sided, and the sequence stops at the first failure to reject rather than
testing every subset.

The two statistics retained 8.13 and 7.07 models on average over fifteen
borderline samples, the range one smaller on fourteen of fifteen and larger on
one. So the ordering is a tendency. The default is the max statistic, because a
larger set is the weaker claim.

The degeneracy check is the part that would have been wrong the obvious way. Two
identical columns have means differing in the last bits of the mantissa rather
than not at all, so their bootstrap deviations are around 1e-17 and `scale > 0`
passes them — after which the studentised difference is of order 1e16 and the
model is eliminated on a p-value of zero, which reads as overwhelming evidence
rather than none. The threshold is relative to the largest standard error in the
same set.

## Phase 10 — Comparing exactly two strategies

The library could test one candidate against a benchmark by bootstrap, many against
one with a stepwise correction, and find the set indistinguishable from the best.
It could not do the comparison people actually make most often. Pointing the family
machinery at two strategies applies a multiple-testing correction to a single test,
and differencing two `estimate_sharpe` standard errors ignores both the correlation
between the series and the fact that a Sharpe ratio is a ratio of two estimated
moments.

- [x] Jobson-Korkie with Memmel's correction, the closed form under independent
      normal returns
- [x] Ledoit-Wolf: the delta method over the four sample moments with a
      Newey-West covariance, robust to non-normality and serial dependence
- [x] Both returned from one call, because their disagreement is the finding
- [x] The Bartlett-kernel HAC covariance and the conventional bandwidth rule,
      exposed rather than applied silently
- [x] A `compare` command printing both variances, both statistics and the
      bandwidth used
- [x] The size of both tests measured in a worked example that runs in the suite

The measurement, a thousand replications per regime on series correlated at 0.7
with the same true Sharpe ratio and 500 paired periods, against a nominal 5%:

| serial dependence | closed form | robust | error ratio |
|---|---|---|---|
| none | 4.2% | 4.7% | 0.99 |
| AR(1), rho = 0.3 | 14.4% | 6.4% | 1.27 |
| AR(1), rho = 0.6 | 34.7% | 10.0% | 1.65 |

With independent returns both hold their size and the two standard errors agree to
within one per cent, so the robust version costs nothing where it is not needed.
Under dependence the closed form rejects a true null more than six times too often
at a persistence of 0.6, and the robust version gets that to one in ten — better,
and not right, because a Bartlett kernel truncated at a rule-of-thumb bandwidth
recovers only part of the long-run variance. Both halves are in the README rather
than only the favourable one.

One defect found while writing the guards. numpy's standard deviation of a constant
array is not exactly zero: subtracting the mean leaves rounding of order
`eps * level`, 4.3e-19 on 0.001 repeated 500 times. A guard at zero therefore does
not fire, the Sharpe ratio comes back as 2.3e15, and everything downstream is
arithmetic on rounding error. The threshold is now relative to the series' own
magnitude, which also makes it mean the same thing whether returns are quoted as
fractions or in basis points.

Comparing a series with itself is refused rather than answered with a p-value of
one. The difference and its variance are both exactly zero, so the statistic is
0/0, and "these are the same strategy" is a different statement from "the
difference is not significant".

## Phase 11 — Was the edge there throughout?

- [x] The standardised Sharpe-ratio difference at every candidate break date,
      using this library's own standard error under non-normal returns rather than
      the normal one
- [x] Its supremum, and where it falls
- [x] A stationary-bootstrap null distribution for that supremum, so the maximum
      and any serial correlation are handled together
- [x] The naive p-value beside it, and the size distortion between them measured
- [x] The power measured too, because it is the finding
- [x] Vectorised over candidate dates and resamples, since 1.4 million subsample
      Sharpe ratios with their skew and kurtosis cannot be a Python loop
- [x] A command-line entry point that says what a large p-value is worth

The measurement. Over 500 replications of 1,000 iid normal returns with no break at
all, reading the supremum against a two-sided normal 5% critical value rejects
41.4% of the time and the bootstrap rejects 3.2%, against a nominal 5% and a Monte
Carlo standard error of about one point. At a 2% trim rather than the default 15%
those become 58.8% and 7.0%, so the bootstrap absorbs most of the extra and not all
of it, and the trim is an argument worth fixing before seeing the answer.

The more useful measurement is the power, and it is poor. At 500 observations
either side, a strategy whose per-period Sharpe ratio falls from 0.10 to 0.05 is
detected 10% of the time, from 0.10 to 0.00 — a complete loss of edge — 25%, and
from 0.12 to −0.04 52%. So a large p-value here is close to no evidence, which the
module docstring and the command's own output both say. The test earns its place
because when it does reject it rejects against the right distribution, not because
it finds much.

Two guards, and neither was right first time.

The zero-variance check had to become relative. A constant stretch's second moment
from power sums is not zero but the rounding left from subtracting two nearly equal
sums, of order 1e-22 on daily returns; divided into a mean of 0.001 that is a
Sharpe ratio of 1e8 and a break statistic of −2e9 — large enough to dominate every
supremum and finite enough to pass every check for a NaN.

And the refusal for a sample with no candidate break was nearly deleted as
unreachable, on an argument that only covers even sample lengths. For an odd length
the trim's ceiling can take the last candidate away; a sweep of every length from
60 to 400 against every trim to 0.499 reaches it 389 times, all odd, all above a
trim of 0.492.

Three defects in the tests. A test asserting that 70 observations at a trim of 0.45
are refused was asserting that two lower bounds on the same edge combine to be
stricter than either, which they do not — it leaves seven candidates. The
vectorised variance term was compared against the scalar one on skew and kurtosis
drawn independently, which produces impossible pairs about a third of the time and
failed inside the validator rather than on the comparison. And the constant-stretch
test asserted a statistic of zero while the code was producing −2e9, which is how
the relative guard was found.

## Phase 12 — The other half of the overlapping-label problem

- [x] Concurrency per bar, from a difference array rather than by marking windows
- [x] Average uniqueness per observation, and the effective sample size it implies
- [x] The exact identity `sum(uniqueness * length) == covered bars`, asserted on
      randomised overlap structures
- [x] Sample weights from uniqueness, and a time-decay schedule over *cumulative
      uniqueness* rather than over time
- [x] A sequential bootstrap, drawing on uniqueness given what is already drawn
- [x] The cap that arithmetic places on any sampling scheme, and each scheme
      measured against it
- [x] A command-line entry point reporting all of it, including the identity

Phase 5 fixes the overlapping-label problem in the *splitter*. Purging drops
every training observation whose label window touches a test window, and the
leakage audit proves it worked. That is the right fix and it is half the
problem.

The other half is a counting error. Twenty observations whose five-day windows
cover the same week carry about one week of information between them, and every
estimator that averages over observations — a Sharpe ratio, a bootstrap, a
fitted model — treats them as twenty. Purging does not touch it, because nothing
has leaked; the observations are simply redundant. The symptom is a t statistic
too large for the data behind it, and the fix is a different number to divide
by. `effective_sample_size` is that number: `n` when nothing overlaps, one when
everything does, and in between it is what it is. On a purged training set of
120 observations with ten-bar rolling windows it comes out under a quarter of
the length, which the splitter has no way to report.

**One exact identity holds whatever the structure**, and it is the check that
the arithmetic is right rather than merely self-consistent:

    sum over i of (uniqueness_i * length_i) == number of covered bars

because both sides count `sum over covered bars of c / c`. It survives gaps,
nesting, duplicated windows and single-bar labels, and it is asserted on twelve
randomised structures rather than on an example.

**The sequential bootstrap is the part that did not survive measurement.** It
draws with a probability proportional to each candidate's uniqueness given what
is already drawn, which sounds like it should fix the redundancy at its source.
Total concurrency over a draw is `size * length` however it is drawn, so the
achievable average uniqueness is capped at `span / (size * length)` — and the
cap is attained by flattening the concurrency, which is all any scheme can try
to do. As a fraction of that cap, over sixty seeds on two hundred observations
with twenty-bar windows:

| draws | cap | sequential | uniform | gain |
| --- | --- | --- | --- | --- |
| 200 | 0.0548 | 0.998 | 0.995 | +0.44% ± 0.09% |
| 100 | 0.1095 | 0.995 | 0.984 | +1.03% ± 0.19% |
| 40 | 0.2737 | 0.978 | 0.946 | +3.47% ± 0.55% |
| 20 | 0.5475 | 0.897 | 0.830 | +8.78% ± 1.37% |
| 10 | 1.0 | 0.729 | 0.673 | +10.43% ± 2.31% |
| 5 | 1.0 | 0.865 | 0.809 | +9.37% ± 2.80% |

So the gain is real where the draw is small against the span, rising to about
ten per cent and then plateauing, and it is nothing at full size — under half a
per cent, where the uniform bootstrap already reaches 99.5% of a cap no scheme
can beat. **That is the reverse of how the method is usually described.** The
heavy-overlap, full-size resample is the case it is motivated by and the case
in which it cannot help: two hundred twenty-bar windows laid over a
219-bar span force a mean concurrency near eighteen whichever windows are
chosen, so the binding constraint is arithmetic rather than algorithmic. Its
*largest* gain of all is on non-overlapping point labels, where the overlap
problem does not exist and the only redundancy left is duplicate draws — which
is the clearest sign it is not solving the problem it is sold for.

The remedy for heavy overlap is to draw fewer observations, and the effective
sample size says how many. Drawing all `n` of them cleverly does not recover
information that is not there.

**The decay schedule runs on information, not on the calendar.** Weights are
linear in cumulative uniqueness, so a stretch in which fifty overlapping
observations say the same thing ages like the one week of information it is.
Measured against the index-linear alternative: ten redundant observations
carrying one observation's worth out of eleven — nine per cent of the
information — get 7.8% of the weight on the information scale and 26.2% on the
index scale.

Two of this phase's own test claims were wrong and were corrected rather than
loosened. The decay comparison first asserted that the newer half keeps more
*total* weight under an information scale, which is false, since the schedule
is normalised to end at one; the right measurement is the redundant pile's
share. And the bootstrap gain was asserted to be monotone down to five draws on
eight replications, where sixty show five and ten within each other's standard
errors — the plateau is now a floor rather than an ordering.

Two deliberate departures from `splits`. The labels have to be whole bar indices
here: purging asks whether two intervals intersect, which is an ordering
question that floats answer, and concurrency asks how much of a window is
shared, which is a measure question — and on a continuum a point label, the
common case where an observation is one bar, is a set of measure zero with no
uniqueness at all. And the sortedness requirement is dropped, because nothing
here is positional and insisting would mean sorting a bootstrap draw before it
could be scored.

## Phase 13 — The drawdown a track record owes to luck

- [x] The observed statistics: running drawdown, depth, peak, trough, recovery,
      and the longest stretch under water, with censoring marked
- [x] The exact law of the maximum drawdown of a drifted Brownian motion, from
      the first-passage eigenproblem of the reflected process, every root
      bracketed in advance
- [x] The lowest eigenfunction changes family at `drift * level == variance
      rate`, and the degenerate case at the threshold itself
- [x] The expected maximum drawdown by tail integration, against its closed form
      at zero drift
- [x] Calibrated drawdown limits by inversion, and the exact mean time to a
      given depth
- [x] The exact law of the drawdown at the end of the horizon, as a rigorous
      lower bound and as the only thing that resolves in the deep tail
- [x] Validation against a reflection series, a closed-form Laplace transform at
      every drift, and the coefficients by quadrature
- [x] The domain where the expansion is well conditioned, measured and enforced
- [x] The gap between a drawdown read off daily marks and the path's own,
      measured, and the size distortion it causes
- [x] A `drawdown` command that says what an estimated null is and is not worth

### What the law says that a round-number drawdown limit does not

A strategy with no edge at all, at 15% annual volatility, expects a 17.1% worst
drawdown in its first year and 44.8% over ten, and exceeds 65.5% one decade in
twenty. So "is this drawdown too deep" has no answer that does not mention the
volatility and the length of the record.

With an edge the growth changes character rather than merely slowing: the
expected depth rises like the square root of the horizon at zero drift and
logarithmically once there is a drift, approaching `sigma^2 / (2 mu)` per
doubling. A limit scaled to the length of a track record is therefore scaled to
the wrong thing. Seen from the other side the same fact is starker: at a 1.0
Sharpe ratio a 20% fall arrives after 7.8 years on average and a 40% fall after
450.

### Two numerical points that decided the shape of the code

The rate of the lowest mode is a difference of squares whose halves agree to the
last bit when the drift is strong. Solving for the *gap* instead, through the
closed form the root condition supplies, keeps it exact: at a drift of 0.5
against a level of 2 the direct subtraction gives exactly zero where the rate is
2.5e-21.

And the first mode's root approaches zero as the drift approaches the family
threshold, where the coefficient's denominator `theta - sin(theta) cos(theta)`
is a difference of two numbers that agree to the last bit while the true value
is `2/3 theta**3`. Subtracted directly, one parameter set on a grid of drifts
returned a survival probability above one. The series is the fix, and it also
explains why the root being poorly determined there does no harm: both halves of
the coefficient are proportional to `theta**3`, so the ratio does not care.

### The asymptote that was wrong, and how it announced itself

The deep tail was first written as an exponential first passage with the exact
mean this module also computes, which is the natural reading of "a drawdown this
deep arrives once every `E[tau]` years". Against the exact law it reads 3.0
times the truth at a 30% level, 10.6 at 40%, 59.9 at 50% and 521.7 at 60%. An
error that *grows* as the level deepens is a wrong exponent, not a loose
constant, and the diagnosis is that the two tails of this law are different
things: exponential at rate `2 mu / sigma^2` in the horizon, Gaussian in the
level. What is exposed in its place is exact.

### The honest limits

The exceedance below about 1e-13 is the complement of a survival probability of
one and has no digits in it. The expansion is a cancellation for a losing
strategy, with the largest coefficient growing like `0.76 exp(beta) / beta`, so
the domain is enforced rather than hoped for. And the exceedance an estimated
null reports is not a p-value: a nominal 5% test rejects 3.4% of the time from
discrete monitoring alone and 0.27% once the drift and volatility are estimated
from the same path.

## Phase 14 — A record that is watched, not sampled once

- [x] The normal-mixture martingale, exposed so the validity can be integrated
- [x] The boundary as its level set, asserted in both directions
- [x] The mixing variance from the fixed point it is the solution of
- [x] A confidence sequence over a return series, with the first crossing
- [x] The sequential counterpart of the minimum track record length
- [x] A simulation of what monitoring a fixed-sample interval costs
- [x] The estimated-volatility case measured rather than caveated
- [x] A `watch` subcommand that prints the cost beside the band

### The test nobody was running

Everything else here is a fixed-sample test. `probabilistic_sharpe_ratio` asks
whether a record is significant at `n` observations with `n` settled before the
data arrives, and `minimum_track_record_length` inverts it. Nobody uses a track
record that way. A record accumulates, somebody looks again each month, and the
decision to call it established is taken at whichever look first makes it look
established.

Simulate that. Independent normals with a mean of exactly zero, the ordinary
two-sided 95% interval computed at every observation, stop at the first crossing:

| observations | rejection rate |
|---|---|
| 60 | 33.7% |
| 250 | 44.1% |
| 1,000 | 52.5% |
| 5,000 | 61.9% |

The rate *grows with the horizon*, which is the fact that matters. It is not a
multiplicity to be divided out, because there is no `n` to divide by: the
partial sum's fluctuations grow like `sqrt(2 n log log n)` and the interval only
like `sqrt(n)`, so a long enough look finds something with probability one. A
rule with no size cannot be corrected, only replaced.

### What replaces it, and why its validity is checkable

A confidence sequence: an interval at every `n` such that the chance any of them
ever misses the truth is at most `alpha`. The construction is the normal
mixture, and the whole of its validity is one claim — that

    M(n) = sqrt(rho / (V + rho)) exp(S**2 / (2 (V + rho)))

is a martingale. So that claim is integrated rather than cited. One step of it
against the normal density, by a Simpson rule the test file writes out itself so
that nothing is checked against its own arithmetic, reproduces its current value
to 2e-15 at five different partial sums and variance levels. Ville's inequality
then bounds the probability it ever reaches `1 / alpha`, and the boundary is
exactly that level set — asserted in both directions, because a boundary that
has drifted from its martingale has no theorem behind it.

### The tuning is a fixed point, not a guess

`rho` decides where the boundary is tightest. Differentiating the boundary in
`rho` at a target variance `V*` gives `r - log(1 + r) = 2 log(1 / alpha)` with
`r = V* / rho` — one dimension, nothing in it but the confidence level, and
`r = 8.211968` at 95%. Verified against the equation it came from and separately
by sweeping, which also shows the optimum is flat: ten per cent either way costs
three parts in ten thousand. A flat region, not a cliff, which is the useful
thing to know about a tuning choice.

### The price, stated twice

In width: 1.548560 times the fixed-sample interval at the tuning point, 1.950657
a tenth of the way there, 4.563248 a hundredth. Those are functions of
`n / target` alone — identical to six decimals at tuning points from a hundred
observations to a hundred thousand — so the horizon is the only thing a caller
has to choose.

In data: the sequential track record length is **3.40 times** the fixed-sample
one, and the multiple is a property of the mixture rather than of the strategy —
3.4047 at an annual Sharpe ratio of 0.3, 3.4040 at 0.5, 3.4047 at 1.0, 3.3977 at
2.0. Being allowed to stop whenever the record looks good costs a factor of
three and a half in observations. Self-tuning the mixture at the answer rather
than at the fixed-sample length is worth 5% of that, and is why the figure is a
property of the method and not of an arbitrary choice.

### Where the bound looks slack, and is not

Measured against the null, a sequence tuned at sixty observations crosses 1.35%
of the time by that point, against a nominal 5%. That reads as a bound three
times too conservative, and tuning it away would be a mistake: the guarantee
covers *all* `n`, and most of the budget is spent in the far future. The same
paths run longer cross 2.46% of the time by four times the tuning point, 3.48%
by twenty times and 3.64% by a hundred. The 5% is being spent; the simulation
was looking at the wrong part of the horizon.

A test that measured only the first number would have concluded the construction
was loose. The lesson is the one about unreachable guards from the other
direction: a bound whose budget is spent outside the window you measured in
looks tighter than it is, not looser.

### The estimated volatility, measured

The derivation assumes a known variance and a caller has a sample one.
Substituting it raises the crossing rate from 1.47% to 1.98% at 250
observations: a 35% increase in false alarms, still inside the nominal 5%
because the mixture has slack there. That is the whole justification for
allowing the substitution, and it is a number rather than the phrase
"approximately valid". The command line names the columns it applied to.

## Phase 15 — The record that was chosen, conditional on its having been chosen

- [x] A numerically stable log upper tail for the normal, with the crossover
      and the term count swept rather than chosen
- [x] The conditional law of the winning estimate: a normal truncated below at
      the best of the others
- [x] A confidence interval for the selected strategy's true Sharpe by
      inverting that law, and the median-unbiased point estimate from it
- [x] The naive interval reported beside it rather than replaced by it
- [x] A simulation of both coverages, so the claim is a number in the package
- [x] An equicorrelation in that simulation, to test the one assumption
- [x] A `selected` subcommand and a worked example

### The question nobody was answering

`deflated` asks whether the best of a set of records is significant and returns
a probability; `multiple` haircuts it. Neither says what the selected
strategy's Sharpe ratio *is*, and the number carried forward into the
allocation is the winning estimate itself — chosen for being large.

Condition on the selection. Hold the losers' estimates fixed and the winner's
was drawn from its own sampling distribution restricted to the event that it
exceeded the best of them: a normal truncated below at a known point. Inverting
that law in the mean gives an interval, and the inversion is exact rather than
asymptotic.

### The ordinary interval's coverage collapses in the number of candidates

Under a null where every candidate has the same true Sharpe and a unit standard
error, the naive 95% interval on the *selected* strategy's estimate covers that
strategy's own truth 95.1% of the time out of two candidates, 88.3% out of
five, 77.8% out of ten and **30.5% out of fifty**. The conditional interval
holds 94.8% to 95.2% across all four. Past a few dozen candidates the naive
interval is wrong twice as often as it is right.

The bias it is missing is the expected maximum, and that is checkable against
something already here: the simulated gap between the winning estimate and the
winner's own truth comes out 0.557, 1.156, 1.532 and 2.240 against
`expected_maximum_normal` at 0.564, 1.163, 1.539 and 2.249. Within 1.4%, from a
simulation that never calls it.

### The monotonicity was the thing to get right, and the first attempt had it backwards

The conditional tail is *increasing* in the mean — raise the mean and the
observed value stops looking like a large draw. The first implementation
assumed the opposite and returned an upper bound of 3e40, which is the kind of
wrong answer that is obvious. The useful consequence is less obvious: since the
tail runs from zero to one over the whole line, every level is attained at a
finite mean, so **the interval is finite however close the race was**. A photo
finish feels as though it should admit any true value at all. What happens
instead is that the bound runs out at `log(1 / alpha) * deviation / margin` —
123 standard errors at a margin of three hundredths of one, 111 at a thirtieth.
An exact tie is the one degenerate case and raises rather than returning an
infinity.

### The price is the width, and the mean width is the wrong way to quote it

The conditional intervals average 25.4 to 67.2 wide against the naive 3.92,
which sounds unusable. Their medians are 6.0, 9.0, 10.6 and 14.7 — between 1.5
and 3.7 times the naive width. The difference is a heavy right tail made
entirely of near-ties, so quoting the mean would describe the typical case by
the worst one. Both are reported.

And the correction costs nothing when the winner is clear. With one candidate
four standard errors ahead of nine others the median conditional width is 4.10
against 3.92, a 5% premium, and the naive coverage has itself recovered to
94.3%. The median-unbiased estimate behaves the same way: at four standard
errors of margin it is the raw estimate to four decimal places, at two it is
0.031 below, at one 0.314 below, at a tenth 6.84 below. Everything here is a
statement about how close the race was and nothing about how many candidates
there were.

### Where the one assumption fails, the two intervals change places

The conditional law treats the winner's estimate as independent of the losers'.
A sweep over neighbouring parameters is not. Imposing an equicorrelation on ten
otherwise identical candidates:

| rho | naive coverage | conditional coverage | median width |
|---|---|---|---|
| 0.00 | 78.5% | 94.9% | 10.8 |
| 0.50 | 86.1% | 94.6% | 14.1 |
| 0.75 | 90.5% | 91.4% | 19.0 |
| 0.80 | 91.4% | 90.0% | 21.0 |
| 0.90 | 93.2% | 84.1% | 28.9 |
| 0.99 | 94.3% | 55.3% | 90.0 |

They cross at about `rho = 0.78`. Correlation shrinks the winner's curse — the
mean selection bias falls from 1.53 to 0.15 — so the naive interval recovers,
while the conditional one becomes *both wider and less valid*, which is not a
trade a reader would guess. Above three quarters this phase is the wrong tool.
With fifty candidates the crossing is much further out, because the naive
interval has so much further to fall: at `rho = 0.5` it covers 68.2% against
94.6%. The synthetic sweep this library ships is exactly the bad case — thirty
moving averages over one series, with the winner clearing the runner-up by a
hundredth of a standard error — and the `selected` command prints that margin
first for that reason.

### The log tail carries the module

Every quantity here is a ratio of two normal upper tails and both can underflow.
`erfc` reaches exactly zero near 38 standard deviations, so the direct ratio is
`0.0 / 0.0` rather than something small — a missing number, not a tiny one. The
crossover to the Mills asymptotic series and the number of terms were swept
rather than chosen: at crossover 20 with 7 terms the worst relative error
against an independent implementation over `z` from 0.1 to 400 is 6.5e-16, and
the neighbouring cells in both directions are at machine precision too, so the
choice sits in a flat region rather than on a cliff.

The version-independent statement of the same thing compares the series to
`erfc` *below* the crossover, where both are accurate: 7.3e-10 at `z = 8`,
1.3e-12 at 12, 1.3e-14 at 16 and 2.8e-16 at 20. By the time the series is
used it is already exact, so anything left over against an outside reference
is that reference's error. An earlier test asserted instead that the worst
disagreement sat out in the tail, which held against one version of the
reference and failed against an older one — a fact about the reference's error
profile rather than about this code, and the one CI failure of the phase.

## Phase 16 — The command line explains itself

- [x] Help text on every option, the seeds especially — every resampling
      command here is stochastic, so a seed nobody can read is a figure nobody
      records beside the result
- [x] The replication counts described by what they buy: the bootstrap count
      is the floor on a p-value's resolution, the block count enters the split
      count as a central binomial coefficient, and more sequential
      replications narrow a standard error rather than move the answer
- [x] A parametrised sweep that renders `--help` for the root parser and every
      subcommand, since a help string is expanded only when it is displayed
- [x] Commands enumerated by walking the parser, recursively, rather than
      listed by hand
- [x] A completeness check that every argument carries help at all
- [x] The sweep verified against the regression it exists for
- [x] The same sweep in CI against the built wheel

## Phase 17 — The evidence goes above the install line

- [x] One script recomputing every cross-check the front page quotes, so the
      figures in the document and the figures in the code cannot drift apart
- [x] Six of the seven against a reference sharing no derivation with the
      library: the published worked example, quadrature of the defining
      integral, `scipy.stats`, the AR(1) closed form, a combinatorial
      identity, and `scipy.stats.norm.logsf` out past where the tail itself
      underflows
- [x] The seventh the result the library exists for — the best of fifty
      strategies with no skill at all, scored by both ratios
- [x] The published figure computed in one place: the paper row runs the
      worked example rather than restating its arithmetic, after a draft that
      restated it de-annualised the trial variance and reported a benchmark
      ten times too small
- [x] Figures quoted as bounds, never as digits, since where two
      implementations stop agreeing is a fact about the SciPy and NumPy builds
      underneath
- [x] A quadrature bound over the whole range rather than at one convenient
      `n`, because at `n = 10**6` the reference is the less accurate of the pair
- [x] The tail checked relatively: at `z = 400` the log tail is about -80000,
      so an absolute bound would describe the sweep's endpoint instead
- [x] The two directions of the pin — a figure that moves and a row that is
      deleted — each confirmed to fail before being relied on

## Phase 18 — The record is not in excess of anything

Every statistic here is stated for returns in excess of a financing rate, and
every entry point defaulted to zero. The parameter that would have changed
that was reachable from three functions out of the library's hundred and from
no command at all, and there was no conversion from a rate as it is quoted to
a rate as the formulas need it.

- [x] A per-period rate from an annualised one, simply or compounded, with the
      inverse beside it, since a conversion that cannot be undone is a
      conversion nobody can check
- [x] Computed as `expm1(log1p(a) / n)` and not as the direct root, which
      costs a small rate eleven of its digits to the cancellation in
      `1 + tiny - 1` and fails its own round trip by 4e-12
- [x] Excess returns under both conventions, against a constant rate or a rate
      series, for a single record or for a matrix of strategies sharing one
      cash rate
- [x] The conventions' difference measured rather than assumed to matter: for
      a constant rate the geometric excess is the arithmetic one times a
      positive constant, so no Sharpe ratio can tell them apart, and only a
      rate that moves separates them
- [x] The levered position, where a Sharpe ratio is untouched by leverage at
      no spread and falls by `(1 - 1/turns) * spread / sigma` otherwise, both
      asserted as identities
- [x] The borrowed fraction floored at zero below one turn, where the position
      lends and pays nobody a spread
- [x] The haircut reported with the closed form and the residual beside it, so
      that the gap between them says whether the closed form is exact here
- [x] `--risk-free` on every command that reads a return series, converted
      where the file is read rather than in each command, and announced in the
      output because an excess ratio and a total-return ratio look alike
- [x] A `financing` command putting the two haircuts in the same units on the
      same page, which is the comparison the phase exists to make
- [x] Both new rows on the front page, with the result row quoted as bands
      rather than digits — the effective trial count comes off an
      eigendecomposition whose eigenvalues sit exactly on the integer where
      the estimator steps
- [x] Seven ways of breaking the module confirmed to fail the suite before any
      of its guards were relied on

What it came to on the shipped sweep: a deflated Sharpe ratio of 0.971 on the
returns as reported and 0.644 in excess of a 5% cash rate, with the benchmark
the search earns unmoved. The financing haircut is 0.47 and the search's is
0.46, so the adjustment nobody reports is the larger of the two, and 0.971
reads as survival where 0.644 does not.

Two bugs in the new command came out of driving it over the wire rather than
calling into it. It reported the spread's cost as a rate on an annual scale
where a ratio belonged — what makes a given-up return into a Sharpe ratio is
dividing by a volatility, and the volatility is per strategy, so no single
number in a header could have carried it. And the comparison against the
search's own haircut was gated on the number of rows printed, so asking for one
strategy by name silently dropped the row the command exists for.

## Phase 19 — One cash rate is not one shift

Phase 18 measured what the conversion takes off the level and left a claim
standing under a condition nobody had stated: that the benchmark the search
earns does not move. It does, because the shift is `rate / sigma_i` and a
family sharing one cash rate therefore does not move by one amount.

- [x] The per-column shift as a quantity of its own, since the whole effect is
      made of the spread of those numbers rather than of their average
- [x] Computed as a difference of ratios rather than as a quotient, which is
      what keeps it right for a rate series, where the conversion moves each
      column's volatility as well as its mean
- [x] The invariance stated where it holds and asserted on data constructed to
      satisfy it exactly — equal *sample* standard deviations, not equal
      population ones, which is the most a family can be designed for
- [x] A constructed counterexample in exact arithmetic, and the boundary
      either side of it: shifts differing by 0.09 reverse a gross gap of 0.08
      and do not reverse 0.10
- [x] The displacement rate measured against the volatility spread that drives
      it, monotone over four spreads, asserted on shared draws so the ordering
      is not a coincidence of seeds
- [x] The dispersion effect measured in both directions, because the sign is a
      fact about the data rather than about the conversion
- [x] The benchmark read off the library's own expected maximum rather than
      recomputed, so there is not a second place to be wrong
- [x] Reported from `holdout financing` for the whole file even when `--column`
      narrowed the rows, since the comparison needs every column to have been
      a candidate
- [x] Six ways of breaking it confirmed to fail first

The measurement that mattered: a family drawn at a *single* target volatility
still has its winner displaced in about 2% of 200 draws, because the sample
standard deviations differ by order `1 / sqrt(2n)` even when the population
ones do not. Widening the span to sixteenfold takes that to about three fifths.
The algebra alone would have said the first case never happens.

What this phase corrects in the last one: the crossover sweep's benchmark goes
from 0.651 to 0.650 under the conversion, which is why phase 18 could say it
did not move. Thirty variants of one rule have nearly the same volatility.
Said as a general claim it was wrong, and the command now prints the figure
rather than leaving it to be assumed.

A latent bug came out of the same work and went in ahead of it: every entry
point that compared a standard deviation against machine epsilon did so with no
margin, so a series that does not move returned a Sharpe ratio around 1e15
instead of raising — in five of the six places that made the test. The sixth
had the diagnosis in a comment. See the commit history for the sweep that now
covers all of them.

## Phase 20 — Two places the docstrings were ahead of the code

Both of these are visible from `drawdown.py`'s own prose, which is what makes
them worth doing together rather than separately: a module that documents a
rule and then does something else is wrong twice, once in the answer and once
in the reason a reader has for trusting it.

- [x] `_reachable_ceiling`, so the tail-cut ladder loosens for the inversion as
      it already did for the integral — the step it was handed was closed form
      and could not raise, so the ladder returned the tightest cut every time
- [x] The conditioning failure measured to be monotone in the level, which is
      what makes one evaluation at the ceiling enough for the bracket under it,
      rather than assumed and relied on
- [x] The quantile's domain and the expectation's asserted to coincide point by
      point over a sweep of the drift, and the boundary asserted monotone,
      which the old one was not: it fired at a total Sharpe ratio of -3.11 and
      not at -3.29, depending on which midpoints the bisection happened to visit
- [x] A winning record's quantiles pinned bit for bit against what the module
      returned before, so the change reads as adding a domain rather than
      moving anything inside one
- [x] The peak the last high-water mark at or before the trough, which is what
      the docstring says and what `argmax` does not do
- [x] The bracket asserted as a property rather than as an index — the peak is
      the prefix's maximum and nothing between it and the trough is at its
      level — over 300 records sprinkled with zeros, with a count asserting the
      two readings really do differ on more than thirty of them
- [x] The repository swept for the same first-or-last mistake, and the sweep's
      result recorded
- [x] Four ways of breaking the ladder and two of breaking the peak confirmed to
      fail first

What the measuring turned up. The quantile's refusal was not a domain edge at
all. A domain edge is monotone in the drift; this one depended on where the
bisection's midpoints fell relative to a ceiling that never moved, so it refused
at -3.11, -3.13, -3.14 and -3.20 and answered at -3.29, -3.30 and -3.50. That
non-monotonicity is the tell, and it is a better reason to look than the refusal
itself was.

The peak sweep came back nearly empty, which is the useful outcome. Ten other
`argmax` and `nonzero` sites pick a best or worst column where ties are
arbitrary and nothing documents a rule, and the trough and the recovery in the
same function both want the first index and say so. One site, one contradiction.
"I swept and this was the only one" is a stronger claim than "I fixed the one I
found", and it is only available if the sweep is actually run.

## Phase 21 — A tolerance of the wrong shape

`check_shape` compared kurtosis against Pearson's bound `1 + skewness**2` with
a fixed absolute slack of `1e-12`. The bound is one at a symmetric record and
twenty thousand at a skewness of 141, and the round-off in `moments`' power sums
scales with it, so the slack was generous at one end of that range and
meaningless at the other.

- [x] The slack a share of the bound rather than an amount, as
      `stability.VARIANCE_FLOOR` already was
- [x] Its size measured rather than chosen: over 4,149 two-valued series, 1,696
      came out below the bound, the worst by 4.00e-11 absolute at a bound of
      2.0e+04 and by 9.99e-14 relative
- [x] The identity behind that asserted directly — a two-point distribution
      satisfies Pearson with equality, so a two-valued record is *on* the
      boundary and lands either side by round-off
- [x] The other half kept: an excess kurtosis passed where raw was meant is
      still refused, with the margin asserted beside it, since the two differ by
      3 and `3 / (1 + skew**2)` stays four orders above the slack at any
      skewness a record can produce
- [x] The scaling asserted directly at bounds of 1, 366 and 20,000, because it
      is the only test that can distinguish a relative slack from an absolute
      one of the same size
- [x] The message no longer blaming the caller for passing an excess kurtosis
      when the caller passed nothing, and quoting the bound it compared against
- [x] The repository swept for other absolute tolerances held against quantities
      that are not of order one, and the sweep's result recorded
- [x] Four ways of breaking it confirmed to fail first

What the measuring turned up. The grid of two-point records shows that `1e-12`
was too *small*; it cannot show that an amount is the wrong *kind* of thing,
because the worst absolute round-off any record in it produces is 4e-11, still
inside an absolute `1e-9`. Those are different claims and they need different
tests, which is why the scaling is asserted at three bounds directly rather than
inferred from the sweep.

The sweep's result. `stability.VARIANCE_FLOOR` is already relative and its
comment says why in as many words: "'is the variance zero' has no absolute
answer". `mcs` compares against the largest column. `trials` scales its
semi-definiteness tolerance by the matrix order, and a correlation matrix's
eigenvalues are of order one by construction. So the lesson existed in
`stability.py` and had not reached `sharpe.py` — the same shape as phase 19's
epsilon margin, which was in one module for nine phases before the other five
got it.

## Phase 22 — A tolerance that could only ever loosen

`check_correlation` takes a `tolerance` and names four properties it validates.
Two of them — symmetry and the unit diagonal — were `np.allclose` calls, and
`np.allclose` keeps `rtol=1e-5` unless told otherwise. Its comparison is
`|a - b| <= atol + rtol * |b|`, so with only `atol` wired to the tolerance the
relative term set the bound for every entry of a correlation matrix: the knob
added about a thousandth to a bound of roughly `1e-5` and could not tighten it
at all. The same shape as phase 21 from the other side — there a tolerance was
absolute where the quantity was not of order one, here a tolerance was relative
where the caller was promised an absolute one.

- [x] Both comparisons passing `rtol=0.0`, so the tolerance is the whole of the
      bound and the documented default of `1e-8` is the bound actually applied
- [x] The bound measured by halving rather than derived from the comparison, and
      pinned two ways: that it equals the tolerance given, and that it is the
      same for entries of 0.1 and 0.9 — a relative bound fails the second by a
      factor of nine, which is the half that distinguishes the two mistakes
- [x] The diagonal half kept separate, and tested *below* one: a diagonal entry
      above one is caught by the range check further down the function, which
      hid the unit-diagonal check having no teeth
- [x] The averaging the function performs on an accepted matrix documented
      rather than removed — within the tolerance the pair is one number measured
      twice — and the case that was wrong pinned: a caller asking for a tight
      tolerance was handed the tidy average instead of the error
- [x] `deflated_sharpe_ratio(trials_mean=)` exercised, the other option nothing
      had ever supplied: an exact benchmark shift at five trial counts and both
      methods, and a deflated ratio falling from 0.9822 to 0.0001 across a trial
      mean of zero to 0.4
- [x] The probe that found both of them made a gate, with no exemption
      mechanism, counting positional arguments as choices
- [x] A tenth evidence row for the accepted bound, and the section's prose count
      of discussed rows read off the document after it had gone stale at four
- [x] Seven ways of breaking it confirmed to fail first, plus the gate itself
      broken by emptying the two test files that supply the options

## Phase 23 — A grid judged by its data rather than by itself

- [x] `crossover_sweep` settles which pairs it will backtest from the two
      window tuples, before anything is simulated, rather than discovering an
      empty grid in `np.column_stack` after a full GARCH run of
      `n_days + max(slow)` days
- [x] The three degenerate grids named rather than leaked: an empty `fast`,
      which was not checked at all; an empty `slow`, which raised out of
      `max()` inside the `n_days` guard before that guard could say anything;
      and a grid where no pair has the fast window strictly shorter than the
      slow one, which is the documented filter removing everything
- [x] All three are a `ValidationError` and so catchable as a `HoldoutError`,
      where previously two were a bare numpy or builtin `ValueError` — the
      distinction the exception hierarchy exists to make
- [x] Byte-identical for every grid that was already valid: parameters, names,
      values and market all hash the same across four configurations including
      a trend and a non-default seed, because the pair list is built in the
      same nesting order as the loop it replaces
- [x] Pairs kept asserted against pairs offered rather than assumed — 30 of 30
      for the default grid, 2 of 4 where a fast window outruns both slow ones,
      6 of 9 for interleaved tuples — with the column order pinned, since a
      sweep's winner is chosen by index
- [x] Precedence pinned for an input that is wrong twice over: an empty grid is
      reported ahead of a short `n_days`, because no sample length makes an
      empty grid backtestable. Added after a mutation that reordered the two
      adjacent guards got past the first draft of the suite
- [x] Seven ways of putting it back, seven caught, including the grid check
      moved back after the simulation and the pair filter relaxed to `<=`

## Phase 24 — The way into the library is at the root

- [x] `io` re-exported from the package root, which it never was: `ReturnTable`,
      `read_returns_csv` and `write_returns_csv` are how a caller gets their own
      returns in, and `holdout.read_returns_csv` raised `AttributeError` after a
      README whose opening line is `import holdout`
- [x] `synthetic` the same way — `Sweep`, `crossover_sweep`, `garch_returns` —
      a second module with no import line in `__init__.py` at all
- [x] Fourteen more names missing one at a time from modules otherwise wired in:
      `series` declared eight and the root carried two, `sharpe` declared nine
      and carried six, plus `uniqueness.IndexArray`, `deflated.EULER_MASCHERONI`,
      `multiple.sharpe_pvalue`, `trials.check_correlation` and
      `bootstrap.as_generator`
- [x] `FloatArray` and `IndexArray` among them, the array aliases this package's
      own signatures are written in, so a caller could call the functions and
      not annotate against them
- [x] The surface recomputed from the modules rather than compared against a
      second hand-kept list, with a module's own `__all__` as the authority so
      the judgement about what is public stays beside the code it is about
- [x] A module absent from the root entirely reported as the module, not as its
      names one at a time
- [x] The entry point and the two aliases given named assertions of their own,
      because containment reports them as three of twenty and does not say what
      broke
- [x] An `__all__` entry that is not an attribute refused, a repeated entry
      refused, and the set of modules carrying no `__all__` pinned — empty here,
      so a module arriving without one fails rather than being exempt

### Why neither place that could have caught it did

`tests/test_io.py` opens with `from holdout.io import ReturnTable,
read_returns_csv, write_returns_csv`. A submodule import is the right style for
a test and exactly the style that cannot see a missing re-export: the module is
exercised in full and the surface it is absent from is never touched. 1,127
tests, none of which read `holdout.__all__`.

The README could not catch it either, because it never shows the CSV reader. Its
thirteen other examples all write `from holdout import ...`, so the house style
is the root and the one entry point a new user needs was in neither the style
nor the documentation.

That is the general shape worth remembering: a gap between two things, each of
which is tested on its own. Neither test is wrong and neither can see it.

### What is still not asserted

*Closed by the phase below.* Two names reach the root without appearing in any
module's `__all__`, so the containment above is not an equality. Thirteen
modules also define a public name they have not declared — `bootstrap.Seed`, `deflated.MaximumMethod`,
`drawdown.check_parameters`, `multiple.Adjustment` and `SingleStep`,
`pairwise.MINIMUM_OBSERVATIONS`, `pbo.Metric`, `selection.FloatArray`,
`sequential.NORMAL_95`, `sharpe.Method`, `splits.IndexArray`,
`stability.MINIMUM_SIDE` and `VARIANCE_FLOOR`, `trials.EffectiveMethod`.
Completing those in the modules is what turns the containment into an equality;
deciding it here would put the judgement back in the gate.

## Phase 25 — The aliases that say what a parameter accepts

- [x] Thirteen names a module defines and its own `__all__` omitted, now
      declared and — for the eleven not already there — re-exported
- [x] Nine of the thirteen are type aliases stating the legal values of a
      documented parameter: `multiple.Adjustment` and `SingleStep`,
      `sharpe.Method`, `deflated.MaximumMethod`, `trials.EffectiveMethod`,
      `pbo.Metric`, `bootstrap.Seed`, and the `FloatArray` and `IndexArray`
      duplicates in `selection` and `splits`
- [x] `holdout.Adjustment` reads
      `Literal["bonferroni", "sidak", "holm", "bh", "by"]`, which the README has
      been carrying in a comment beside `adjust_pvalues` because the alias the
      type system already states could not be imported
- [x] The four constants and one function that went with them:
      `pairwise.MINIMUM_OBSERVATIONS`, `sequential.NORMAL_95`,
      `stability.MINIMUM_SIDE`, `stability.VARIANCE_FLOOR` and
      `drawdown.check_parameters`
- [x] The root asserted to be exactly the union of the modules' declarations
      plus `__version__`, so a name the root offers and no module claims fails
      as well as the other way round
- [x] A module's `__all__` required to contain every public name the module
      defines, which catches the next omission at the module instead of letting
      it travel to the root
- [x] The probe reading source with `ast` rather than attributes, and tested
      against source written for it rather than only against the package

### Why none of this needed a judgement

The previous phase stopped at containment on purpose: asserting the equality
meant deciding, in the gate, which names were public. Reading them answered it
instead. Nine were aliases whose whole content is a list of accepted values, and
one of those lists is duplicated in the README's prose — so declaring them
recorded what the code already said. `selection.FloatArray` and
`splits.IndexArray` duplicate definitions in `series` and `uniqueness`; both
pairs were confirmed equal, so they add nothing new to the root.

### Why the probe reads source and not attributes

The obvious implementation asks the imported module which attributes it defines
rather than imports, and the usual test for that is `obj.__module__`. A bare
`int`, `float` or `Literal` alias does not have one. Nine of these thirteen are
exactly that, so an attribute sweep is blind to the cases this phase was written
for.

Three of the probe's branches are the only ones `src/holdout` exercises: plain
functions, classes and plain assignments. Nothing here declares an `async def`
or an annotated assignment at the top level, and none assigns two names in one
statement, so those paths were carried by reading until now. They are run
against a source string written for the purpose, with the exclusions asserted as
well as the inclusions — a probe that counted imports would report every module
as failing to declare `math`.

## Phase 26 — What is simply not here

- [x] A known-gaps section on the front page, separating plain absences from
      the deliberate refusals documented elsewhere on it
- [x] Four lines, each found on the public surface and confirmed by calling it:
      the model confidence set's missing semi-quadratic statistic, a selection
      interval that cannot be given the correlation `selection_coverage`
      measures, Sharpe tests with no serial-correlation argument, and a drawdown
      law that reads a record only through its drift and volatility
- [x] One predicate per line in `tests/test_known_gaps.py`, each calling an
      entry point or pinning a signature's exact parameters, so the feature
      arriving under any name fails its line; page and predicates must agree in
      content and order
- [x] The suite-size guard anchored to the sentence that states the suite size,
      because the page also says `10 tests`, `100 tests` and `1000 tests` where
      they count hypotheses

### What was left off, and why

A single Sharpe ratio admits only the single-step haircuts. That looks like a
gap and is a refusal: Holm and the false-discovery procedures depend on the rest
of the family, and `haircut_sharpe_ratios` takes the family. All three bootstrap
tests use the stationary bootstrap and offer no other scheme; that is the
resampling the papers they implement use, documented as the design, and a list
that counted it would be counting choices.

### A break that tested nothing

The drawdown predicate was first broken by making the law's expected drawdown
depend on a variable that does not exist in `assess_drawdown`. The test failed,
with a `NameError`, which proves the code crashed and says nothing about whether
the predicate can see a dependence on the tails. Redone against the real local,
a relative change of 3e-8 in the expected drawdown is caught.

## Phase 27 — Every count the evidence section states

- [x] The comment on the command that regenerates the evidence table said
      "all nine" over a script rendering ten, two paragraphs below a sentence
      saying "All ten"
- [x] Every count the section states read off the page and compared with the
      rows the script renders: "these ten", "All ten" and the command comment
      directly, and the partition into six checks against references, two
      against the library itself and two results by their sum
- [x] Each of those counts broken by one in turn, and each break failing

### Why one count was checked and four were not

"Three rows are worth a second look" went stale once, above four paragraphs, and
the test written then recomputed that sentence. A test written for the count
that broke protects that count. The other four sat in the same section and were
written by the same hand, and one of them was already wrong.

## Phase 28 — The front page knew there had been a release

The install section opened with "Not on the package index yet" weeks after
0.1.0 was on the index, and phase 8 still had its release item open. Both
documents were wrong together, which is consistent, so nothing that compares
them could have seen it.

- [x] The install section saying the package is on the index, with installing
      from `main` kept for work merged since the last release
- [x] Phase 8's release item checked
- [x] The release pinned as recorded, since a published version is permanent,
      and the install section held to agreeing with it
- [x] The roadmap's numbering held to no duplicate, no gap and no descent, with
      every cross-reference naming an earlier phase that exists
- [x] Every rule tested against text built for it, including the install
      section being read alone so a quotation further down the page is not a
      claim
- [x] Six ways of breaking it confirmed to fail first, `main`'s own documents
      before this change among them

## Phase 29 — One alias, one definition

`FloatArray` was defined in `series` and again in `selection`, and
`IndexArray` in `splits` and again in `uniqueness`, each copy declared public
by its module: four objects for two types. The root bound `uniqueness`'s
`IndexArray`, while `Split` and `CombinatorialPurgedCV` declared their index
fields with the one in `splits`.

- [x] Both aliases defined once, in `series`, and imported wherever they are
      used
- [x] A surface check that two modules declaring one name bind the same
      object, since the root's `__all__` is a set of strings and two
      declarations of one name collapse into a single entry
- [x] `tests/test_signatures.py`: every package class and alias a reachable
      signature or root-class field is written in is bound at the root,
      compared by identity, with each spelled name resolved in the module
      that wrote it
- [x] Four ways of breaking it confirmed to fail first, the state before this
      change among them

### Equal is not the same

The copies were equal types, so mypy accepted every mixture of them and no
call ever failed. What was wrong is that the package said one thing four ways,
and the root could carry only one of each. The collision check compares
identity for that reason: equal objects under one name still collide.

## Phase 30 — The third confidence-set statistic

Closes the first line of phase 26's list.

- [x] `Statistic.SEMI_QUADRATIC`, the sum of squared studentised pairwise
      differences, eliminating by the range statistic's rule as the paper does
- [x] Checked against `RANGE` where the two must agree: with two models the
      statistic is the range statistic squared and the p-values are the same
      numbers, and with six the elimination order is identical while the step
      statistics differ
- [x] The equal-models, coverage and degeneracy tests run under all three
      statistics, with the figures their docstrings quote measured again
- [x] `holdout mcs --statistic semi_quadratic`, with the choices read off the
      enum and a test that the command offers every statistic the library takes
- [x] The front page's confidence-set table gains the third column, and every
      row of it is pinned whole to the example that produces it
- [x] The known-gaps line and its predicate removed together

### A count that nothing recomputed

The coverage test's docstring said the true best model was in the set 120
times out of 120 under both statistics. On the same seeds it is 119 under
each, missed on a different replication by each. The assertion is a bound of
90% and passed either way, so the sentence above it was the only place the
figure lived and nothing read it.

### Same order, different stopping point

Sharing the elimination rule means the range and semi-quadratic sets can only
differ in where the sequence stops. On fifteen borderline samples the sum
stopped later every time it differed, giving the smaller set on eight and the
same set on seven, because a sum over 45 squared pairs accumulates gaps that no
single pair is large enough to show.

## Phase 31 — Sharpe inference under serial correlation

Closes the second line of phase 26's list.

- [x] `serial_variance_factors`, the long-run factors for the sample mean and
      the sample standard deviation, refusing a set of autocorrelations no
      process could have
- [x] `sharpe_variance_term` and `sharpe_standard_error` take
      `autocorrelations` and scale each share of the variance by its own
      factor; with none given the result is the same float as before
- [x] Checked against 4,000 simulated Gaussian AR(1) records at correlations of
      0.3, -0.3 and 0.6, and by the coverage of intervals built from each
      record's own estimated lags
- [x] `probabilistic_sharpe_ratio`, `minimum_track_record_length` and
      `deflated_sharpe_ratio` take the same argument, and MinTRL stays the
      exact inverse of PSR with it
- [x] `SharpeRatio`'s standard error and interval take it too, so one row of
      `holdout sharpe --lags N` agrees with itself
- [x] The known-gaps line and its predicate removed together
- [x] A row of the front page's evidence table, failing if the formula leaves
      its 5% band or the independent one enters it

### Two factors, not one

The shortcut is to divide `n` by the mean's long-run factor and leave the rest
of the formula alone. At the per-period ratios real records have the mean's
share dominates and the shortcut is close. At a per-period ratio of 1.5 and a
correlation of 0.6 it puts the standard error 17% above the simulated one,
because the standard deviation's share is inflated by the squared
autocorrelations and not the autocorrelations themselves.

### Where the approximation stops

Scaled separately, the two shares can cross zero for a skewed record with many
small positive correlations, which no variance can. The term refuses that
rather than clamp it to zero, since a zero variance would be reported as
certainty.

## Phase 32 — The winner of a search is a record too

Follows phase 31, which gave the probabilities an `autocorrelations` argument
and left `deflate_trials`, the entry point that starts from a returns matrix,
without one.

- [x] `deflate_trials(..., lags=N)` estimates the selected column's
      autocorrelations and passes them to both figures, and `DeflatedSharpe`
      records them
- [x] Selection, ratio and benchmark unchanged by them, asserted field by
      field; `lags=0` equal to the previous result as a whole
- [x] `holdout deflate --lags N`, printing the autocorrelations it used

### What the lags do not touch

The benchmark is the expected maximum of the trials' ratios, and it is a fact
about the search: how many attempts and how spread out they were. Serial
correlation in the record that happened to win changes how precisely that one
ratio is known, and so the probability that it clears the benchmark, but not
the benchmark itself.


## Phase 33 — Correlated candidates, conditioned on

Closes the first line of phase 26's known-gaps list: `selection_coverage`
measured what correlation does to the selection interval and nothing could be
given it.

- [x] `selection_inference(..., correlation=matrix)` and
      `select_best(..., correlation)`: each loser's estimate split into the
      part it shares with the winner and the rest, the selection conditioned on
      the rest, and the winner's law truncated to the floor and ceiling that
      leaves
- [x] `truncated_tail` and `conditional_interval` take a ceiling;
      `log_normal_mass` gives a two-sided normal mass in logs, on whichever
      side of zero keeps both tails small
- [x] An identity matrix equal to the independent answer as a whole object;
      an equicorrelation against its closed-form floor; coverage measured by
      simulation at three correlations and on a matrix whose winners meet
      ceilings
- [x] The known-gaps line and its predicate removed, after the predicate was
      seen to fail against the new signature

### The ceiling

The independent case has only a floor, and the natural guess is that
correlation only moves it. It also creates a ceiling, whenever a rival is
correlated with the winner by more than the ratio of the winner's standard
error to its own: had the winner drawn higher, that rival would have risen
faster and overtaken it. A winner just under its ceiling was, if anything, a
low draw, and its median-unbiased estimate sits *above* the raw one, so
`SelectionInference.shrinkage` can now be negative.

### With no ceiling, nothing moved

`truncated_tail` with an infinite ceiling takes the one-sided path it always
took rather than the two-sided mass, which agrees to rounding but not to the
bit. Every figure already quoted for the independent case is therefore
unchanged exactly, and the identity-matrix test asserts equality rather than
closeness.

## Phase 34 — The correlation table, told the correlation

Follows phase 33, which gave the selection interval a correlation matrix and
left the coverage simulation measuring only the interval that ignores it.

- [x] `selection_coverage(..., correlation=rho)` also gives each path to the
      interval told `rho`, and reports its coverage and median width; with no
      correlation the two intervals are the same object and so are the figures
- [x] The README's and the module docstring's correlation tables republished
      from `examples/selected_strategy.py`, with the two new columns
- [x] `tests/test_examples.py` renders both tables from the example's result
      and requires the page and the docstring to match them row for row

### The table was not the example's output

The rows on the page had been written down from a run that the example does
not make. At its own seed and path count the example gives 85.5% naive
coverage at a correlation of 0.5 where the page said 86.1%, 89.8% at 0.75
where it said 90.5%, and 67.8% for fifty candidates where it said 68.2%. None
of it changes a conclusion, and each was a figure nothing recomputed. Both
breaks of the new check -- the old 86.1% restored to the page, and the old
90.5% to the docstring -- fail it.

### Narrower, not only valid

The told interval holds 94.4% to 94.9% at every correlation, which was the
point. It also narrows as the correlation rises, from 10.8 to 3.9, against
the naive 3.92: candidates that are nearly one strategy were nearly not a
search, and there is almost nothing left to condition on.

## Phase 35 — The command, told the correlation

Follows phase 33. The library could be given a correlation matrix; the
command that reads a file of strategies could not, and a file of strategies is
exactly where the correlation is known.

- [x] `sharpe_correlation(returns)`: the correlation of the columns' Sharpe
      estimates under normal returns, checked against 8,000 simulated estimator
      pairs, and equal to the returns' correlation when every ratio is zero
- [x] `holdout selected FILE --correlated`, printing the average and range of
      the correlation, the floor, any ceiling and the margin over the floor
- [x] The selection's matrix validated by `check_correlation`, the library's
      one reading of a correlation matrix, rather than by a second copy of it
- [x] The runner-up printed at its own estimate rather than at the threshold

### The runner-up line

The command printed the runner-up at `selected.threshold`, which was the
runner-up's estimate for as long as the threshold could be nothing else. Under
a correlation it is the floor, 0.84 annualised on the shipped sample against
the runner-up's 1.03, and the line would have named one strategy beside
another's number. The test asserts the line is the same with and without the
flag.

### What it changes on the shipped sample

The thirty moving averages in `sample/trending.csv` average a correlation of
0.70 between their estimates. Independent, `ma10_120` clears the runner-up by
0.06 standard errors and its median-unbiased Sharpe is -2.50 annualised; told
the correlation, the margin over the floor is 0.66, the estimate is 0.83 and
the search costs a factor of 1.94 on the width rather than 15.79.

## Phase 36 — A drawdown law that sees the order of the returns

Closes the one line left on the known-gaps list, which said there was one
drawdown law and that it was Brownian. `assess_drawdown` reads a record through
its drift and volatility, so a record whose losses cluster is judged against the
same law as the same returns scattered.

- [x] `resample_drawdown(returns)`: stationary-bootstrap records of the same
      length, the block length estimated by `optimal_block_length` unless
      given, each one's maximum drawdown a draw
- [x] The observed drawdown beside the resampled expected, median and 1-in-20
      levels, with a Monte Carlo standard error on the expected figure
- [x] An exceedance of `(1 + k) / (1 + n_samples)`, which cannot be zero
- [x] Resamples drawn and reduced a block of rows at a time, so a long record
      costs no more memory than a short one
- [x] `examples/clustered_drawdown.py`, with the front page's table pinned to it
      row by row
- [x] The known-gaps line removed, by hand

### What it measures

Over five seeds of thousand-period records rescaled to one mean and one
volatility, AR(1) returns with coefficient 0.3 resample 18% to 31% above the
Brownian expected drawdown and 20% to 35% above its 1-in-20 level; Student t
returns with three degrees of freedom move the expected drawdown by under 3%.
Normal returns resample a few per cent below the Brownian law, because the
resamples are observed at the marks and the continuous law is not.

### Why the gap's predicate did not notice

The predicate called `assess_drawdown` on three records and asserted the law
did not move. It still passed with `resample_drawdown` in place, because the
second law arrived under a new name rather than as a parameter of the first.
The line came out by hand, and the test file says so.

## Phase 37 — The command, told the order of the returns

Follows phase 36. The library had a drawdown law that sees the order of the
returns; the command that reads a file of strategies did not, and a strategy's
own returns are exactly what the resampled law needs.

- [x] `holdout drawdown FILE --resample [N]`, adding the resampled expected and
      1-in-20 drawdowns, the block length and a resampled exceedance beside the
      Brownian columns, with 2,000 resamples when no count is given
- [x] `--block-length` and `--seed`, the seed defaulting to zero so that the
      output reproduces
- [x] `--block-length` without `--resample`, and fewer than twenty resamples,
      refused with exit status 2 and a message naming the flag
- [x] The command's columns checked against `resample_drawdown` directly, and
      the front page's transcript checked whole against the command

### What it changes on the shipped sample

`ma5_40` holds its position for weeks, so its returns cluster: the estimated
block length is 16.82, and the expected drawdown read off its own resamples is
29.10% of the peak against the Brownian law's 26.49%.
