"""Three records with one mean and one volatility, judged by two drawdown laws.

The records share their first two moments and nothing else: normal returns,
Student t returns with three degrees of freedom, and returns that follow an
AR(1) with coefficient 0.3. The Brownian law of ``assess_drawdown`` reads each
one through those two moments and so gives all three the same answer. The law
``resample_drawdown`` reads off the returns themselves does not.

Run it with ``python examples/clustered_drawdown.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from holdout import FloatArray, assess_drawdown, resample_drawdown

PERIODS = 1000
SEED = 0
RESAMPLE_SEED = 1


def records(seed: int = SEED) -> dict[str, FloatArray]:
    """The three records, the t and AR(1) rescaled to the normal one's mean and deviation."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(0.0004, 0.01, PERIODS)

    def rescale(x: FloatArray) -> FloatArray:
        scaled: FloatArray = (x - x.mean()) / x.std(ddof=1) * normal.std(ddof=1) + normal.mean()
        return scaled

    tails = rescale(rng.standard_t(3, PERIODS))
    shocks = rng.normal(0.0, 1.0, PERIODS)
    ar = np.empty(PERIODS)
    ar[0] = shocks[0]
    for i in range(1, PERIODS):
        ar[i] = 0.3 * ar[i - 1] + shocks[i]
    return {"normal": normal, "Student t(3)": tails, "AR(1), 0.3": rescale(ar)}


def main() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for name, record in records().items():
        brownian = assess_drawdown(record)
        resampled = resample_drawdown(record, seed=RESAMPLE_SEED)
        rows[name] = {
            "observed": brownian.observed.depth,
            "brownian_expected": brownian.expected,
            "brownian_limit": brownian.limit,
            "resampled_expected": resampled.expected,
            "resampled_limit": resampled.limit,
            "block_length": resampled.block_length,
        }
    header = (
        "record",
        "observed",
        "Brownian E",
        "resampled E",
        "Brownian 1/20",
        "resampled 1/20",
        "block",
    )
    print("  ".join(f"{h:>14}" for h in header))
    for name, row in rows.items():
        cells = (
            name,
            f"{row['observed']:.3f}",
            f"{row['brownian_expected']:.3f}",
            f"{row['resampled_expected']:.3f}",
            f"{row['brownian_limit']:.3f}",
            f"{row['resampled_limit']:.3f}",
            f"{row['block_length']:.2f}",
        )
        print("  ".join(f"{c:>14}" for c in cells))
    return rows


if __name__ == "__main__":
    main()
