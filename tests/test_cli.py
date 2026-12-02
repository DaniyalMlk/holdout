from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from holdout import Statistic, assess_drawdown, read_returns_csv, resample_drawdown
from holdout.cli import build_parser, main


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sample")
    assert main(["sample-data", "--out", str(out)]) == 0
    return out


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert main(list(argv)) == 0
    return capsys.readouterr().out


def test_sample_data_writes_both_sweeps(sample: Path) -> None:
    assert (sample / "sweep.csv").exists()
    assert (sample / "trending.csv").exists()
    header = (sample / "sweep.csv").read_text().splitlines()[0]
    assert header.startswith("day,ma5_40,")


def test_sharpe(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run(capsys, "sharpe", str(sample / "sweep.csv"), "--column", "ma10_120")
    assert "2520 periods at 252 per year" in out
    assert "ma10_120" in out
    assert "psr(0)" in out
    # Summary, blank line, header, rule and one row.
    assert len(out.strip().splitlines()) == 5


def test_deflate_contrasts_the_two_sweeps(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    noise = run(capsys, "deflate", str(sample / "sweep.csv"))
    trend = run(capsys, "deflate", str(sample / "trending.csv"))

    def deflated(text: str) -> float:
        line = next(x for x in text.splitlines() if x.startswith("deflated:"))
        return float(line.split()[1])

    assert "effective trials:" in noise
    assert deflated(noise) < 0.95 < deflated(trend)
    everything = run(capsys, "deflate", str(sample / "sweep.csv"), "--effective", "none")
    assert "using all 30" in everything
    assert deflated(everything) < deflated(noise)


def test_pbo(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run(capsys, "pbo", str(sample / "sweep.csv"), "--blocks", "8")
    assert "30 strategies, 8 blocks, 70 splits" in out
    assert "probability of backtest overfitting" in out
    assert "most often selected" in out


def test_spa_against_zero_and_a_column(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run(capsys, "spa", str(sample / "trending.csv"), "--bootstrap", "300")
    assert "30 strategies against zero" in out
    assert "(Romano-Wolf)" in out
    out = run(
        capsys, "spa", str(sample / "sweep.csv"), "--benchmark", "ma5_40", "--bootstrap", "300"
    )
    assert "29 strategies against ma5_40" in out


def test_mcs_on_pure_noise_keeps_every_model(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Thirty crossover rules over ten years of a driftless series.

    Nothing distinguishes them because nothing about them is different, and the
    output says so in the one sentence a reader needs rather than leaving them to
    infer it from thirty p-values near one.
    """
    out = run(capsys, "mcs", str(sample / "sweep.csv"), "--bootstrap", "300")
    assert "30 models, 2520 periods" in out
    assert "max statistic" in out
    assert "All 30 models are in the set" in out
    assert "claim the data does not support" in out
    assert out.count(" in") >= 30


def test_mcs_on_a_trending_series_still_keeps_nearly_everything(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The measurement worth having, because it is the uncomfortable one.

    The trending sweep has a genuine signal in it — `deflate` finds the best rule
    significant — and ten years of daily data still cannot separate 29 of the 30
    parameter choices at the 10% level. The best annualised mean is 10.8% and the
    worst survivor's is 1.5%, which is the range the data declines to rule out.
    """
    out = run(capsys, "mcs", str(sample / "trending.csv"), "--bootstrap", "300")
    assert "30 models, 2520 periods" in out
    lines = [line for line in out.splitlines() if line.endswith((" in", " out"))]
    assert len(lines) == 30
    inside = sum(line.endswith(" in") for line in lines)
    assert inside >= 25
    assert "survive at 0.1" in out or "All 30" in out


def test_mcs_reports_the_rows_in_order_of_mean_performance(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "mcs", str(sample / "trending.csv"), "--bootstrap", "300")
    means = [
        float(line.split()[1].rstrip("%"))
        for line in out.splitlines()
        if line.endswith((" in", " out"))
    ]
    assert means == sorted(means, reverse=True)


def test_mcs_at_a_larger_level_gives_a_smaller_set(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Which is backwards from a hypothesis test and is the thing to remember."""
    sizes = []
    for alpha in ("0.05", "0.5"):
        out = run(
            capsys,
            "mcs",
            str(sample / "trending.csv"),
            "--bootstrap",
            "300",
            "--alpha",
            alpha,
        )
        sizes.append(sum(line.endswith(" in") for line in out.splitlines()))
    assert sizes[0] > sizes[1]


def test_mcs_takes_the_range_statistic_too(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys,
        "mcs",
        str(sample / "trending.csv"),
        "--statistic",
        "range",
        "--bootstrap",
        "300",
    )
    assert "range statistic" in out


def test_mcs_takes_the_semi_quadratic_statistic(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys,
        "mcs",
        str(sample / "trending.csv"),
        "--statistic",
        "semi_quadratic",
        "--bootstrap",
        "300",
    )
    assert "semi-quadratic statistic" in out
    lines = [line for line in out.splitlines() if line.endswith((" in", " out"))]
    assert len(lines) == 30


def test_mcs_offers_every_statistic_the_library_takes() -> None:
    """The choices are read off the enum, so a fourth statistic cannot be missed."""
    parser = build_parser()
    commands = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    mcs = commands.choices["mcs"]
    statistic = next(action for action in mcs._actions if action.dest == "statistic")
    assert statistic.choices == [member.value for member in Statistic]


def test_errors_are_reported_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("d,a\n1,0.1\n2,x\n")
    assert main(["sharpe", str(bad)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("holdout: ")
    assert "not a number" in err


def test_module_entry_point(sample: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "holdout", "pbo", str(sample / "sweep.csv"), "--blocks", "4"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "probability of backtest overfitting" in done.stdout
    version = subprocess.run(
        [sys.executable, "-m", "holdout", "--version"], capture_output=True, text=True, check=True
    )
    assert version.stdout.startswith("holdout ")


def test_a_closed_pipe_is_not_a_traceback(
    sample: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate "holdout sharpe ... | head -1": the reader has gone away.
    sink = (tmp_path / "sink").open("w")

    class ClosedPipe:
        def write(self, _: str) -> int:
            raise BrokenPipeError

        def flush(self) -> None:
            pass

        def fileno(self) -> int:
            return sink.fileno()

    monkeypatch.setattr(sys, "stdout", ClosedPipe())
    assert main(["sharpe", str(sample / "sweep.csv")]) == 1
    sink.close()


def test_compare_reports_both_variances_side_by_side(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The point of the report is the comparison, so both rows have to be there.

    A single standard error would let the reader believe the question of which
    variance to use had been settled for them, and on serially dependent data the
    two disagree by enough to change the conclusion.
    """
    text = run(capsys, "compare", str(sample / "trending.csv"), "ma5_40", "ma5_120")
    assert "Jobson-Korkie / Memmel" in text
    assert "Ledoit-Wolf" in text
    assert "correlation" in text
    assert "difference (annualised)" in text
    assert "reject at 5%" in text
    # Two data rows in the variance table, one per estimator.
    assert text.count("0.0") >= 2


def test_compare_takes_an_explicit_bandwidth(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zero is the White case: no autocovariances, so no serial-dependence allowance.

    The report names the bandwidth it used, because the robust standard error means
    something different at each one and a figure without it cannot be reproduced.
    """
    default = run(capsys, "compare", str(sample / "trending.csv"), "ma5_40", "ma5_120")
    assert "bandwidth 8" in default
    zero = run(
        capsys,
        "compare",
        str(sample / "trending.csv"),
        "ma5_40",
        "ma5_120",
        "--bandwidth",
        "0",
    )
    assert "bandwidth 0" in zero


def test_compare_names_the_columns_it_has(sample: Path) -> None:
    assert main(["compare", str(sample / "trending.csv"), "ma5_40", "absent"]) == 2


def test_compare_refuses_a_column_against_itself(sample: Path) -> None:
    """0/0 is not a p-value of one, and the report would read as if it were."""
    assert main(["compare", str(sample / "trending.csv"), "ma5_40", "ma5_40"]) == 2


def test_stability_prints_both_p_values_and_says_which_to_read(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys,
        "stability",
        str(sample / "sweep.csv"),
        "--bootstrap",
        "99",
        "--column",
        "ma5_40",
    )
    assert "p (bootstrap)" in out
    assert "p (naive)" in out
    assert "The bootstrap p-value is the one to read" in out
    # And it says what a large p-value is worth, because that is the reading
    # this command makes easiest to get wrong.
    assert "weak evidence" in out
    assert "candidate break dates" in out


def test_stability_reports_the_sharpe_ratio_either_side_of_the_break(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys, "stability", str(sample / "sweep.csv"), "--bootstrap", "99", "--column", "ma5_40"
    )
    line = next(one for one in out.splitlines() if one.startswith("ma5_40"))
    fields = line.split()
    assert len(fields) == 7
    split = int(fields[1])
    assert 0 < split < 2520
    # Both Sharpe ratios are annualised, so they are of order one rather than of
    # order a hundredth.
    assert abs(float(fields[2])) < 10.0
    assert abs(float(fields[3])) < 10.0
    # The naive p-value is the smaller of the two on this series, which is the
    # whole reason both are printed.
    assert float(fields[6]) < float(fields[5])


def test_stability_takes_a_trim_and_it_changes_the_search(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wide = run(
        capsys,
        "stability",
        str(sample / "sweep.csv"),
        "--bootstrap",
        "49",
        "--column",
        "ma5_40",
        "--trim",
        "0.02",
    )
    narrow = run(
        capsys,
        "stability",
        str(sample / "sweep.csv"),
        "--bootstrap",
        "49",
        "--column",
        "ma5_40",
        "--trim",
        "0.4",
    )

    def candidates(text: str) -> int:
        return int(text.split("per year, ")[1].split(" candidate")[0])

    assert candidates(wide) > candidates(narrow)
    assert "trim 0.02" in wide
    assert "trim 0.4" in narrow


def test_stability_refuses_a_trim_of_a_half(sample: Path) -> None:
    assert (
        main(
            [
                "stability",
                str(sample / "sweep.csv"),
                "--bootstrap",
                "9",
                "--column",
                "ma5_40",
                "--trim",
                "0.5",
            ]
        )
        == 2
    )


def test_uniqueness_reports_the_identity_and_the_cap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(capsys, "uniqueness", "--count", "200", "--window", "20", "--replications", "3")
    # Two hundred twenty-bar rolling windows span 219 bars and are worth about
    # eleven independent observations, which is the number the command exists
    # to print.
    assert "effective sample size: 10.95 of 200" in out
    assert "peak concurrency:      20" in out
    assert "identity check:        sum(uniqueness * length) = 219.000000" in out
    assert "against 219 covered bars" in out
    # The full-size draw sits on a cap it cannot beat; the small one does not.
    rows = {
        line.split()[0]: line.split()
        for line in out.splitlines()
        if line[:1].isdigit() and len(line.split()) == 5
    }
    assert float(rows["200"][2]) > 0.99
    assert float(rows["200"][3]) > 0.99
    assert float(rows["10"][2]) < 0.9


def test_uniqueness_reads_a_label_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "labels.csv"
    path.write_text("0,4\n5,9\n10,14\n", encoding="utf-8")
    out = run(capsys, "uniqueness", "--labels", str(path), "--replications", "2")
    assert "3 labels over bars 0..14" in out
    assert "average uniqueness:    1.0000" in out
    assert "effective sample size: 3.00 of 3" in out


def test_uniqueness_needs_either_a_file_or_a_shape(tmp_path: Path) -> None:
    assert main(["uniqueness"]) == 2


def test_uniqueness_rejects_a_label_file_of_the_wrong_shape(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    path.write_text("0,4,9\n5,9,14\n", encoding="utf-8")
    assert main(["uniqueness", "--labels", str(path)]) == 2


def test_drawdown_reports_the_observed_depth_and_the_null(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "drawdown", str(sample / "trending.csv"), "--column", "ma5_40")
    assert "peak-trough" in out and "1-in-20" in out and "percentile" in out
    # The caveat has to be there when the null was fitted to the same returns.
    assert "not a p-value" in out
    assert "%" in out


def test_drawdown_with_a_given_null_drops_the_caveat(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys,
        "drawdown",
        str(sample / "sweep.csv"),
        "--column",
        "ma10_120",
        "--drift",
        "0.0",
        "--volatility",
        "0.01",
    )
    assert "not a p-value" not in out


def test_drawdown_marks_a_record_still_under_water(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "drawdown", str(sample / "sweep.csv"))
    # Thirty rules on a market with nothing to find: at least one of them has to
    # end its record below its own high-water mark.
    assert "+" in out


def test_drawdown_covers_every_column_by_default(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "drawdown", str(sample / "trending.csv"))
    assert out.count("ma") >= 10


def test_drawdown_resample_adds_the_law_read_off_the_returns(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "drawdown", str(sample / "trending.csv"), "--column", "ma5_40", "--resample")
    assert "resampled 1-in-20" in out and "resampled p" in out
    assert "2000 stationary-bootstrap records" in out
    assert "a calibration,\nnot a p-value." in out


def test_drawdown_resample_reproduces_under_one_seed_and_moves_under_another(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ("drawdown", str(sample / "trending.csv"), "--column", "ma5_40", "--resample", "200")
    first = run(capsys, *args)
    assert run(capsys, *args) == first
    assert run(capsys, *args, "--seed", "1") != first


def test_drawdown_without_resample_prints_no_resampled_columns(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "drawdown", str(sample / "trending.csv"), "--column", "ma5_40")
    assert "resampled" not in out


def test_drawdown_resample_agrees_with_the_library(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command's columns are resample_drawdown's figures, as fractions of the peak."""
    column = read_returns_csv(sample / "trending.csv").column("ma5_40")
    want = resample_drawdown(column, block_length=4.0, n_samples=300, seed=5)
    out = run(
        capsys,
        "drawdown",
        str(sample / "trending.csv"),
        "--column",
        "ma5_40",
        "--resample",
        "300",
        "--block-length",
        "4",
        "--seed",
        "5",
    )
    row = next(line for line in out.splitlines() if line.startswith("ma5_40"))
    cells = row.split()
    assert cells[-4:] == [
        f"{-math.expm1(-want.expected):.2%}",
        f"{-math.expm1(-want.limit):.2%}",
        "4.00",
        f"{want.exceedance:.4f}",
    ]


def test_the_readme_prints_what_drawdown_resample_prints(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The transcript on the page is this command's output on the shipped sample."""
    command = "holdout drawdown sample/trending.csv --column ma5_40 --resample"
    shown = readme_transcripts(command)
    assert len(shown) == 1, f"expected one transcript under {command!r}, found {len(shown)}"
    out = run(capsys, "drawdown", str(sample / "trending.csv"), "--column", "ma5_40", "--resample")
    assert out == shown[0]


def test_the_roadmap_quotes_the_shipped_sample_as_the_library_computes_it(
    sample: Path,
) -> None:
    """Phase 37's figures, rebuilt from the library and pinned as one sentence each."""
    column = read_returns_csv(sample / "trending.csv").column("ma5_40")
    resampled = resample_drawdown(column, n_samples=2000, seed=0)
    brownian = assess_drawdown(column)
    text = (Path(__file__).resolve().parent.parent / "ROADMAP.md").read_text(encoding="utf-8")
    start = text.index("## Phase 37")
    end = text.find("\n## ", start + 1)
    phase = " ".join(text[start : None if end < 0 else end].split())
    assert f"the estimated block length is {resampled.block_length:.2f}" in phase
    assert (
        f"{-math.expm1(-resampled.expected):.2%} of the peak against the Brownian law's "
        f"{-math.expm1(-brownian.expected):.2%}"
    ) in phase


def test_drawdown_block_length_needs_resample(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["drawdown", str(sample / "trending.csv"), "--block-length", "3"])
    assert code == 2
    assert "needs --resample" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags, message",
    [
        (("--resample", "5"), "at least 20 resamples"),
        (("--resample", "100", "--block-length", "0.5"), "block_length must be at least 1"),
    ],
)
def test_drawdown_resample_refuses_bad_settings_without_a_traceback(
    sample: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...], message: str
) -> None:
    code = main(["drawdown", str(sample / "trending.csv"), "--column", "ma5_40", *flags])
    assert code == 2
    err = capsys.readouterr().err
    assert message in err
    assert "Traceback" not in err


def test_watch_reports_a_band_and_what_it_cost(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "watch", str(sample / "trending.csv"), "--column", "ma5_40")
    assert "crossed at" in out and "width/fixed" in out and "SR floor" in out
    # The cost of validity at every n, which is the point of the command.
    assert "1.549" in out
    assert "3.40 times the fixed-sample one" in out


def test_watch_warns_when_the_volatility_came_from_the_same_returns(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "watch", str(sample / "trending.csv"), "--column", "ma5_40")
    assert "estimated from the same returns" in out
    assert "1.47% to 1.98%" in out


def test_watch_with_a_given_volatility_drops_the_caveat(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys,
        "watch",
        str(sample / "sweep.csv"),
        "--column",
        "ma10_120",
        "--volatility",
        "0.01",
    )
    assert "estimated from the same returns" not in out


def test_watch_covers_every_column_by_default(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    header = (sample / "sweep.csv").read_text().splitlines()[0].split(",")[1:]
    out = run(capsys, "watch", str(sample / "sweep.csv"))
    for name in header:
        assert name in out


def test_watch_tuned_further_out_reports_a_wider_band(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The band narrowest at ten thousand observations is wider over the data
    than the one narrowest at the record's own length, and the ratio column is
    what says so."""
    near = run(
        capsys,
        "watch",
        str(sample / "sweep.csv"),
        "--column",
        "ma10_120",
        "--volatility",
        "0.01",
    )
    far = run(
        capsys,
        "watch",
        str(sample / "sweep.csv"),
        "--column",
        "ma10_120",
        "--volatility",
        "0.01",
        "--target",
        "10000",
    )

    def ratio(text: str) -> float:
        for line in text.splitlines():
            if line.startswith("ma10_120"):
                return float(line.split()[5])
        raise AssertionError(f"no row for ma10_120 in {text!r}")

    assert ratio(near) == pytest.approx(1.549, abs=1e-3)
    assert ratio(far) > ratio(near)


def _first_number(text: str, prefix: str) -> float:
    """The first number on the line starting with ``prefix``."""
    line = next(x for x in text.splitlines() if x.startswith(prefix))
    found = re.search(r"-?\d+\.\d+", line)
    assert found is not None, line
    return float(found.group())


def test_selected_reports_the_margin_and_both_intervals(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "selected", str(sample / "trending.csv"))
    assert "30 strategies over 2520 periods" in out
    assert "margin:" in out
    assert "median-unbiased:" in out
    assert "conditional 95%:" in out
    assert "ignoring the search:" in out
    # On a sweep over neighbouring moving averages the winner barely clears the
    # runner-up, so the honest interval is much wider than the naive one. That
    # is the command's point, not a defect in it.
    assert 0.0 < _first_number(out, "margin:") < 1.0
    assert _first_number(out, "the search costs") > 2.0


def test_selected_shrinks_the_winning_estimate(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(capsys, "selected", str(sample / "trending.csv"))

    assert _first_number(out, "median-unbiased:") < _first_number(out, "raw sharpe:")


def test_selected_honours_the_level(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ninety = run(capsys, "selected", str(sample / "trending.csv"), "--level", "0.90")
    ninety_nine = run(capsys, "selected", str(sample / "trending.csv"), "--level", "0.99")
    assert "conditional 90%:" in ninety
    assert "conditional 99%:" in ninety_nine

    def width(text: str) -> float:
        line = next(x for x in text.splitlines() if x.startswith("conditional"))
        return float(line.split("(")[1].split()[0])

    assert width(ninety_nine) > width(ninety)


def test_selected_refuses_a_single_strategy(sample: Path, tmp_path: Path) -> None:
    rows = (sample / "sweep.csv").read_text().splitlines()
    one = tmp_path / "one.csv"
    one.write_text("\n".join(",".join(row.split(",")[:2]) for row in rows) + "\n")
    assert main(["selected", str(one)]) == 2


def test_selected_correlated_conditions_on_what_the_sweep_shares(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Thirty moving averages are close to one strategy, and told so, the race widens.

    Independent, the winner clears the runner-up by six hundredths of a
    standard error and its median-unbiased Sharpe is negative. With the
    estimates' correlation held fixed most of what separated them was shared,
    the margin over the floor is ten times larger, and the interval is a small
    multiple of the naive one rather than fifteen.
    """
    plain = run(capsys, "selected", str(sample / "trending.csv"))
    told = run(capsys, "selected", str(sample / "trending.csv"), "--correlated")
    assert "correlation:" in told and "floor:" in told
    assert "correlation:" not in plain
    # The runner-up is named by its own estimate in both modes, not by the
    # threshold, which only coincides with it when nothing is correlated.
    runner = [line for line in plain.splitlines() if line.startswith("runner-up:")]
    assert runner == [line for line in told.splitlines() if line.startswith("runner-up:")]
    assert _first_number(told, "margin:") > 5.0 * _first_number(plain, "margin:")
    assert _first_number(plain, "median-unbiased:") < 0.0 < _first_number(told, "median-unbiased:")
    assert _first_number(told, "median-unbiased:") < _first_number(told, "raw sharpe:")
    assert (
        1.0
        < _first_number(told, "the search costs")
        < 0.25 * _first_number(plain, "the search costs")
    )


def test_selected_correlated_refuses_a_constant_strategy(
    sample: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = (sample / "sweep.csv").read_text().splitlines()
    flat = tmp_path / "flat.csv"
    lines = [",".join(rows[0].split(",")[:3]) + ",flat"]
    lines += [",".join(row.split(",")[:3]) + ",0.0001" for row in rows[1:]]
    flat.write_text("\n".join(lines) + "\n")
    assert main(["selected", str(flat), "--correlated"]) == 2
    assert "zero variance" in capsys.readouterr().err


def readme_transcripts(command: str) -> list[str]:
    """Every output block the README prints directly under ``command``."""
    text = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    pattern = re.compile(
        r"```bash\n(?:holdout sample-data --out sample\n)?"
        + re.escape(command)
        + r"\n```\n\n```\n(.*?)```",
        re.DOTALL,
    )
    return pattern.findall(text)


@pytest.mark.parametrize("flags", [(), ("--correlated",)])
def test_the_readme_prints_what_selected_prints(
    sample: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...]
) -> None:
    """Both transcripts on the page are this command's output on the shipped sample."""
    command = " ".join(("holdout selected sample/trending.csv", *flags))
    shown = readme_transcripts(command)
    assert len(shown) == 1, f"expected one transcript under {command!r}, found {len(shown)}"
    assert run(capsys, "selected", str(sample / "trending.csv"), *flags) == shown[0]


def test_financing_reports_the_haircut_and_the_closed_form(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(
        capsys,
        "financing",
        str(sample / "trending.csv"),
        "--risk-free",
        "0.05",
        "--column",
        "ma10_120",
    )
    assert "5.00% annualised financing, compound" in out
    assert "arithmetic excess" in out
    row = next(line for line in out.splitlines() if line.startswith("ma10_120"))
    _, gross, excess, haircut, closed_form, residual = row.split()
    assert float(gross) > float(excess)
    assert float(haircut) == pytest.approx(float(closed_form), abs=5e-4)
    assert abs(float(residual)) < 1e-12
    assert "the haircut the search itself earns over 30 trials" in out


def test_financing_needs_a_rate_to_report_on(sample: Path) -> None:
    """The default of zero would make the command print a page of zeros."""
    assert main(["financing", str(sample / "sweep.csv")]) == 2


def test_financing_prices_a_spread_only_above_one_turn(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["financing", str(sample / "trending.csv"), "--risk-free", "0.05", "--spread", "0.01"]
    lent = run(capsys, *args, "--leverage", "0.5")
    borrowed = run(capsys, *args, "--leverage", "3")
    assert "giving up 0.00% of return a year" in lent
    assert "giving up 0.67% of return a year" in borrowed
    assert "0.5 turns of leverage" in lent

    # The ratio effect is per column, so it is in the excess figures, not the
    # header: three turns at a spread must come out below half a turn at one.
    def excess_of(text: str) -> float:
        row = next(line for line in text.splitlines() if line.startswith("ma10_120"))
        return float(row.split()[2])

    assert excess_of(borrowed) < excess_of(lent)


def test_financing_moves_the_residual_off_zero_under_the_geometric_convention(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A constant rate is the case where the convention provably does not matter.

    So the two reports differ only in the word they print and in a residual at
    the last bit, and this pins that rather than the other way round.
    """
    base = ["financing", str(sample / "sweep.csv"), "--risk-free", "0.05", "--column", "ma5_40"]
    arithmetic = run(capsys, *base)
    geometric = run(capsys, *base, "--convention", "geometric")
    assert "geometric excess" in geometric

    def field(text: str, which: int) -> float:
        row = next(line for line in text.splitlines() if line.startswith("ma5_40"))
        return float(row.split()[which])

    assert field(geometric, 1) == pytest.approx(field(arithmetic, 1), abs=1e-3)
    assert field(geometric, 3) == pytest.approx(field(arithmetic, 3), abs=1e-3)


def test_the_risk_free_rate_reaches_every_command_that_reads_a_file(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The point of converting in _load: no command is left on a total-return basis.

    A Sharpe ratio must fall, and the deflated Sharpe ratio must fall with it,
    because the benchmark the search earns does not move when a constant is
    subtracted from every column.
    """
    path = str(sample / "trending.csv")

    def deflated(text: str) -> float:
        line = next(x for x in text.splitlines() if x.startswith("deflated:"))
        return float(line.split()[1])

    def expected_maximum(text: str) -> float:
        line = next(x for x in text.splitlines() if x.startswith("expected maximum:"))
        return float(line.split()[2])

    gross = run(capsys, "deflate", path)
    excess = run(capsys, "deflate", path, "--risk-free", "0.05")
    assert "in excess of 5.00% annualised financing" in excess
    assert deflated(excess) < deflated(gross)
    assert expected_maximum(excess) == pytest.approx(expected_maximum(gross), abs=0.005)
    # The conclusion the library draws about this sweep changes.
    assert deflated(gross) > 0.95 > deflated(excess)

    sharpe = run(capsys, "sharpe", path, "--column", "ma10_120", "--risk-free", "0.05")
    assert "in excess of" in sharpe
    plain = run(capsys, "sharpe", path, "--column", "ma10_120")
    assert "in excess of" not in plain


def test_the_two_compoundings_both_reach_the_report(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(sample / "trending.csv")
    compound = run(capsys, "sharpe", path, "--column", "ma10_120", "--risk-free", "0.05")
    simple = run(
        capsys,
        "sharpe",
        path,
        "--column",
        "ma10_120",
        "--risk-free",
        "0.05",
        "--financing-compounding",
        "simple",
    )
    assert "compound (0.000193631 per period)" in compound
    assert "simple (0.000198413 per period)" in simple


def _dispersed(
    path: Path, *, factor: float = 4.0, columns: int = 12, rows: int = 2000, seed: int = 1002
) -> Path:
    """A returns CSV whose columns share a mean return and span a range of volatilities.

    The crossover sweeps `sample-data` writes have thirty rules of nearly the
    same volatility, which is the case where financing shifts every column
    alike and nothing interesting happens to the ranking. This is the other
    case, written out so the command can be driven through it.

    The seed is chosen, and the choice is the point: at this volatility spread
    the winner is displaced in a little over half of draws, so a seed picked
    without looking would have made the test pass or fail on which one it was.
    It is also chosen *after* the ten-decimal round trip through the file,
    since that is what the command reads.
    """
    import numpy as np

    deviations = np.linspace(0.01 / factor, 0.01 * factor, columns)
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((rows, columns)) * deviations + 0.0003
    header = "day," + ",".join(f"v{j}" for j in range(columns))
    lines = [header]
    for i, row in enumerate(values):
        lines.append(str(i) + "," + ",".join(f"{v:.10f}" for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_financing_says_when_the_winner_does_not_move(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The crossover sweep is the uniform-volatility case, so it should say so."""
    out = run(capsys, "financing", str(sample / "trending.csv"), "--risk-free", "0.05")
    assert "The winner does not move" in out
    assert "The field it won against is not the same field" in out


def test_financing_says_when_the_winner_moves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """And on a family whose volatilities differ, it moves and the displacement is priced."""
    path = _dispersed(tmp_path / "dispersed.csv")
    out = run(capsys, "financing", str(path), "--risk-free", "0.05")
    assert "The winner moves:" in out
    assert "of annualised Sharpe ratio on the table" in out
    line = next(x for x in out.splitlines() if x.startswith("The winner moves:"))
    named = re.findall(r"\bv\d+\b", line)
    assert len(named) == 2
    assert named[0] != named[1]


def test_financing_reports_the_benchmark_moving_in_both_directions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A common mean compresses the field; a common ratio stretches it.

    Both printed from the same command, because the sign is a fact about the
    data rather than about the conversion and a report that only ever said
    "down" would be describing one data set.
    """
    import numpy as np

    compressing = run(
        capsys, "financing", str(_dispersed(tmp_path / "a.csv")), "--risk-free", "0.05"
    )
    assert "the benchmark goes down" in compressing

    deviations = np.linspace(0.004, 0.03, 12)
    rng = np.random.default_rng(9)
    values = rng.standard_normal((2000, 12)) * deviations + 0.05 * deviations
    path = tmp_path / "b.csv"
    path.write_text(
        "\n".join(
            ["day," + ",".join(f"v{j}" for j in range(12))]
            + [str(i) + "," + ",".join(f"{v:.10f}" for v in row) for i, row in enumerate(values)]
        )
        + "\n",
        encoding="utf-8",
    )
    stretching = run(capsys, "financing", str(path), "--risk-free", "0.05")
    assert "the benchmark goes up" in stretching


def test_financing_leaves_the_selection_out_of_a_single_column_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One strategy is not a search, so there is no field and nothing to compare."""
    path = _dispersed(tmp_path / "one.csv", columns=1)
    out = run(capsys, "financing", str(path), "--risk-free", "0.05")
    assert "The winner" not in out
    assert "the haircut the search itself earns" not in out


def _psr_and_track(out: str) -> tuple[float, float]:
    row = out.strip().splitlines()[-1].split()
    return float(row[-2]), float(row[-1].rstrip("y"))


def test_sharpe_lags_widen_a_smoothed_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record smoothed into an AR(1) at 0.6 needs nearly four times the track record.

    Same returns, same Sharpe ratio, same skew and kurtosis: only the two
    columns the lags are for move, and they move the way serial correlation
    says. On this seed the minimum record goes from 1.0 to 3.8 years, the
    interval from [1.06, 2.31] to [0.44, 2.93], and the probability from 1.000
    to 0.996, which at a Sharpe ratio this large is still near certainty.
    """
    import numpy as np

    rng = np.random.default_rng(3)
    shocks = rng.standard_normal(2520) * 0.8
    x = np.empty(2520)
    x[0] = rng.standard_normal()
    for t in range(1, 2520):
        x[t] = 0.6 * x[t - 1] + shocks[t]
    returns = 0.01 * x + 0.0006
    path = tmp_path / "smoothed.csv"
    path.write_text(
        "day,smoothed\n" + "".join(f"{i},{float(r)!r}\n" for i, r in enumerate(returns)),
        encoding="utf-8",
    )
    plain = run(capsys, "sharpe", str(path))
    lagged = run(capsys, "sharpe", str(path), "--lags", "5")
    assert "the interval, psr(0) and min track allow for 5 lags of autocorrelation" in lagged
    assert "autocorrelation" not in plain
    plain_row = plain.strip().splitlines()[-1].split()
    lagged_row = lagged.strip().splitlines()[-1].split()
    # Name, ratio, the Lo-adjusted ratio, skew and kurtosis do not move ...
    for column in (0, 1, 4, 5, 6):
        assert plain_row[column] == lagged_row[column]
    # ... and the interval keeps its centre and widens.
    lo, hi = float(plain_row[2].strip("[,")), float(plain_row[3].strip("]"))
    lagged_lo, lagged_hi = float(lagged_row[2].strip("[,")), float(lagged_row[3].strip("]"))
    assert lagged_lo < lo < hi < lagged_hi
    assert (lagged_lo + lagged_hi) / 2 == pytest.approx((lo + hi) / 2, abs=0.006)
    psr, track = _psr_and_track(plain)
    lagged_psr, lagged_track = _psr_and_track(lagged)
    assert lagged_psr < psr
    assert lagged_track > 3.0 * track


def test_sharpe_lags_default_is_the_independent_table(
    sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    default = run(capsys, "sharpe", str(sample / "sweep.csv"), "--column", "ma10_120")
    zero = run(capsys, "sharpe", str(sample / "sweep.csv"), "--column", "ma10_120", "--lags", "0")
    assert default == zero


def test_sharpe_refuses_negative_lags(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sharpe", str(sample / "sweep.csv"), "--lags", "-1"]) == 2
    assert "max_lag must be non-negative" in capsys.readouterr().err


def _figure(out: str, label: str) -> float:
    line = next(line for line in out.splitlines() if line.startswith(label))
    return float(line.split()[1])


def test_deflate_lags_lower_both_figures_for_a_smoothed_winner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nineteen noise trials and one winner smoothed to an AR(1) at 0.5.

    Selection, ratio and benchmark print identically with and without lags;
    the deflated probability falls, from 0.997 to 0.955 on this seed, and the
    autocorrelations used are printed. The probabilistic figure is 1.000 to
    the three places printed either way, so it is only held not to rise.
    """
    import numpy as np

    rng = np.random.default_rng(21)
    noise = rng.standard_normal((1500, 19)) * 0.01
    shocks = rng.standard_normal(1500) * np.sqrt(0.75)
    winner = np.empty(1500)
    winner[0] = rng.standard_normal()
    for t in range(1, 1500):
        winner[t] = 0.5 * winner[t - 1] + shocks[t]
    matrix = np.column_stack([noise, winner * 0.01 + 0.0012])
    path = tmp_path / "sweep.csv"
    header = "day," + ",".join(f"r{j}" for j in range(20)) + "\n"
    rows = "".join(
        f"{i}," + ",".join(repr(float(v)) for v in row) + "\n" for i, row in enumerate(matrix)
    )
    path.write_text(header + rows, encoding="utf-8")
    plain = run(capsys, "deflate", str(path))
    lagged = run(capsys, "deflate", str(path), "--lags", "3")
    assert plain.splitlines()[:5] == lagged.splitlines()[:5]
    assert "autocorrelation" not in plain
    assert "allowed for in both" in lagged
    assert _figure(lagged, "probabilistic:") <= _figure(plain, "probabilistic:")
    assert _figure(lagged, "deflated:") < _figure(plain, "deflated:")


def test_deflate_refuses_negative_lags(sample: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["deflate", str(sample / "sweep.csv"), "--lags", "-1"]) == 2
    assert "lags must be a non-negative integer" in capsys.readouterr().err
