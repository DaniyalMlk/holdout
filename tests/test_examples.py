from __future__ import annotations

import re
import runpy
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
README = EXAMPLES.parent / "README.md"


def readme_section(heading: str) -> str:
    """The README from the heading starting ``heading`` to the next one."""
    text = README.read_text(encoding="utf-8")
    start = text.index("\n" + heading) + 1
    end = text.find("\n## ", start + len(heading))
    return text[start:] if end < 0 else text[start:end]


def correlation_rows(correlated: dict[float, dict[str, float]]) -> tuple[list[str], list[str]]:
    """The correlation table as the README and the module docstring render it.

    Every figure comes from the example's own result, so a row that stops
    being what the example prints fails, and so does a row in the wrong order
    or a row added that the example does not produce.
    """
    rows = []
    docstring = []
    for rho, row in correlated.items():
        cells = (
            f"{rho:.2f}",
            f"{row['naive_coverage']:.1%}",
            f"{row['conditional_coverage']:.1%}",
            f"{row['median_bounded_conditional_width']:.1f}",
            f"{row['correlated_coverage']:.1%}",
            f"{row['median_correlated_width']:.1f}",
        )
        rows.append("| " + " | ".join(cells) + " |")
        widths = (4, 5, 11, 5, 15, 5)
        docstring.append("  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)).rstrip())
    return rows, docstring


def run_example(name: str) -> Any:
    namespace = runpy.run_path(str(EXAMPLES / name))
    return namespace["main"]()


def test_deflated_worked_example_reproduces_the_paper(capsys: pytest.CaptureFixture[str]) -> None:
    result = run_example("deflated_worked_example.py")
    assert round(result["benchmark"], 4) == 0.1132
    assert round(result["dsr"], 4) == 0.9004
    assert result["needed_days"] > 1250
    assert "0.9004" in capsys.readouterr().out


def test_parameter_sweep_separates_noise_from_a_real_drift() -> None:
    result = run_example("parameter_sweep.py")
    noise, trend = result["noise"], result["trend"]
    assert noise["deflated"] < 0.95 < trend["deflated"]
    assert noise["spa"] > 0.1 > 0.05 > trend["spa"]
    assert noise["pbo"] > 0.9
    assert noise["haircut"] == 1.0
    # With a real drift most rules profit, so the winner's rank among them is
    # close to a coin flip (PBO near one half) while it rarely loses money.
    assert 0.3 < trend["pbo"] < 0.6
    assert trend["loss"] < 0.05


def test_purged_cv_example_shows_the_leak() -> None:
    result = run_example("purged_cv.py")
    assert result["leaked"] == 1.0
    assert result["shuffled"] > 0.15
    assert abs(result["purged"]) < 0.1


def test_the_model_confidence_set_example_keeps_nearly_everything(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both sweeps, and the gap between "made money" and "is the one that did".

    On the driftless sweep every rule survives under all three statistics, which is the
    right answer to a set of thirty rules over a market with nothing in it. On the
    sweep with a genuine drift the deflated Sharpe ratio is 0.971 — the best rule
    clears the search that produced it — and 29 of the 30 rules are still in the
    10% set. The surviving set spans 9.3% of annualised mean return, which is the
    range the data declines to rule out.
    """
    result = run_example("model_confidence_set.py")
    noise, trend = result["noise"], result["trend"]
    assert noise["max"] == noise["models"] == 30
    assert noise["range"] == noise["semi_quadratic"] == 30
    assert noise["deflated"] < 0.95 < trend["deflated"]
    assert trend["max"] >= 25
    assert trend["best"] != noise["best"]
    output = capsys.readouterr().out
    assert "29 of 30 rules are still in the confidence set" in output
    # The front page's table is this run, row by row, so no figure in it can move
    # without this failing. Each row is pinned whole, so a figure cannot pass by
    # appearing in some other row or further down the page.
    section = readme_section("## The model confidence set")
    for label, sweep, emphasised in (
        ("no drift in the market", noise, False),
        ("a genuine slow drift", trend, True),
    ):
        models = sweep["models"]
        default = f"{sweep['max']} of {models}"
        cells = [
            label,
            f"{sweep['deflated']:.3f}",
            f"**{default}**" if emphasised else default,
            f"{sweep['range']} of {models}",
            f"{sweep['semi_quadratic']} of {models}",
        ]
        assert "| " + " | ".join(cells) + " |" in section.splitlines()


def test_the_sharpe_difference_example_measures_both_tests_size(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The size measurement, which is the whole case for two variances.

    With independent returns both tests hold their size — 4.2% and 4.7% against a
    nominal 5% — and the two standard errors agree to within one per cent, so the
    robust version costs nothing where it is not needed. Serial dependence is where
    they part: at a persistence of 0.6 the closed form rejects a true null 34.7% of
    the time and the robust version 10.0%. Both halves of that are asserted,
    including that the robust one is still wrong.
    """
    result = run_example("sharpe_difference.py")
    clean = result["none"]
    strong = result["AR(1), rho = 0.6"]
    assert clean["closed"] == pytest.approx(0.042, abs=0.01)
    assert clean["robust"] == pytest.approx(0.047, abs=0.01)
    assert clean["ratio"] == pytest.approx(0.99, abs=0.02)
    assert strong["closed"] == pytest.approx(0.347, abs=0.03)
    assert strong["robust"] == pytest.approx(0.100, abs=0.02)
    assert strong["robust"] > 0.05
    assert strong["ratio"] == pytest.approx(1.65, abs=0.05)
    assert "All figures reproduced" in capsys.readouterr().out


def test_the_selected_strategy_example_shows_both_sides_of_the_correction(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The collapse, the price, and the assumption that undoes it.

    The naive interval's coverage of the selected strategy's own truth falls
    from 95% out of two candidates to 31% out of fifty while the conditional
    one holds throughout, and the simulated selection bias agrees with the
    closed-form expected maximum the simulation never calls. The correction
    costs nothing four standard errors clear of the runner-up. And under an
    equicorrelation of 0.99 the conditional interval covers 55% while being
    ninety wide: it is the wrong tool for a parameter sweep, which is asserted
    here rather than hedged in prose.
    """
    result = run_example("selected_strategy.py")
    coverage = result["coverage"]
    assert coverage[2]["naive_coverage"] > 0.94
    assert coverage[50]["naive_coverage"] < 0.35
    for candidates in (2, 5, 10, 50):
        assert 0.93 < coverage[candidates]["conditional_coverage"] < 0.97
    assert result["shrinkage_at_four_errors"] == pytest.approx(0.0, abs=1e-4)

    correlated = result["correlated"]
    assert correlated[0.0]["conditional_coverage"] > correlated[0.0]["naive_coverage"]
    assert correlated[0.99]["conditional_coverage"] < correlated[0.99]["naive_coverage"]
    assert correlated[0.99]["conditional_coverage"] < 0.6
    # Wider and less valid at the same time.
    assert (
        correlated[0.99]["median_bounded_conditional_width"]
        > 5.0 * correlated[0.0]["median_bounded_conditional_width"]
    )

    # Told the correlation, the interval holds at every row and narrows as
    # the candidates converge, where the independent one widens.
    for rho, row in correlated.items():
        assert 0.935 < row["correlated_coverage"] < 0.965, rho
    assert correlated[0.0]["correlated_coverage"] == correlated[0.0]["conditional_coverage"]
    told = [correlated[rho]["median_correlated_width"] for rho in sorted(correlated)]
    assert told == sorted(told, reverse=True)
    assert correlated[0.99]["median_correlated_width"] < 4.0

    rows, docstring = correlation_rows(correlated)
    page = readme_section("### Where the one assumption fails")
    assert re.findall(r"^\| \d\.\d\d \|.*$", page, re.MULTILINE) == rows
    module = (EXAMPLES.parent / "src" / "holdout" / "selection.py").read_text(encoding="utf-8")
    assert re.findall(r"^\d\.\d\d  \d.*$", module, re.MULTILINE) == docstring
    fifty = result["fifty_at_half"]
    quoted = f"{fifty['naive_coverage']:.1%} against {fifty['conditional_coverage']:.1%}"
    assert f"it covers {quoted}." in " ".join(page.split())

    committee = result["committee"]
    assert committee["selected"] == 0
    assert committee["shrinkage"] > 1.0
    assert committee["inflation"] > 5.0
    assert "wider and less valid" in capsys.readouterr().out


def test_the_clustered_drawdown_table_is_the_example_row_by_row(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every row of the front page's table is this run, whole and in order.

    A row is pinned as one string, so a figure cannot pass by appearing in some
    other row, and the table holds exactly these rows, so one added by hand
    fails too.
    """
    result = run_example("clustered_drawdown.py")
    assert list(result) == ["normal", "Student t(3)", "AR(1), 0.3"]
    clustered = result["AR(1), 0.3"]
    assert clustered["resampled_expected"] > 1.15 * clustered["brownian_expected"]
    assert clustered["resampled_limit"] > 1.15 * clustered["brownian_limit"]
    assert len({round(row["brownian_expected"], 12) for row in result.values()}) == 1
    want = []
    for name, row in result.items():
        cells = (
            name,
            f"{row['observed']:.3f}",
            f"{row['brownian_expected']:.3f}",
            f"{row['resampled_expected']:.3f}",
            f"{row['brownian_limit']:.3f}",
            f"{row['resampled_limit']:.3f}",
            f"{row['block_length']:.2f}",
        )
        want.append("| " + " | ".join(cells) + " |")
    text = README.read_text(encoding="utf-8")
    start = text.index("### When the order of the returns matters")
    end = min(i for i in (text.find("\n## ", start), text.find("\n### ", start + 4)) if i > 0)
    section = text[start:end]
    body = [line for line in section.splitlines() if line.startswith("| ") and "---" not in line]
    assert body[1:] == want
    assert "18% to 31%" in section
    assert "clustered_drawdown.py" in section
    assert "0.501" in capsys.readouterr().out
