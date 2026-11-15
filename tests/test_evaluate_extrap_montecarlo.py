"""Tests for scripts/evaluate_extrap_montecarlo.py."""

import numpy as np
import pytest
from click.testing import CliRunner

from functions.backtesting.output_writers import (
    format_csv_row,
    get_csv_header,
)
from scripts.evaluate_extrap_montecarlo import (
    add_composite,
    fit_target_summary,
    load_results,
    main,
    trial_artifact_paths,
)


@pytest.fixture
def mc_csv(tmp_path):
    """Synthetic MC CSV where long fits with 'prices' score best."""
    rng = np.random.default_rng(0)
    path = tmp_path / "naz100_extrap_backtest_montecarlo_2026-11-14_t.csv"
    lines = [get_csv_header()]
    for trial in range(80):
        nd = int(rng.integers(10, 150))
        off = int(rng.integers(0, 20))
        target = "prices" if trial % 2 else "channel_mid"
        score = nd / 150 + (0.5 if target == "prices" else 0.0)
        metrics = {
            "PortfolioSharpe": score,
            "Sharpe15Yr": score, "Sharpe5Yr": score,
            "CAGR15Yr": score / 10, "CAGR5Yr": score / 10,
            "Drawdown15Yr": -0.3 + score / 10,
            "beatBuyHoldTest": score,
        }
        params = {"numdaysinfit": nd, "offset": off,
                  "linearFitTarget": target, "paramNumberToVary": -999}
        lines.append(format_csv_row("t", trial, params, metrics))
    path.write_text("".join(lines))
    return path


def test_ranking_and_fit_target_summary(mc_csv):
    """Composite ranking follows the metrics; fit targets are grouped."""
    df = add_composite(load_results(str(mc_csv)))
    assert len(df) == 80
    top = df.sort_values("composite", ascending=False).head(5)
    assert (top["linearFitTarget"] == "prices").all()
    assert top["numdaysinfit"].min() > 100
    summary = fit_target_summary(df)
    assert set(summary.index) == {"channel_mid", "prices"}
    assert summary.loc["prices", "composite_median"] > summary.loc[
        "channel_mid", "composite_median"
    ]


def test_trial_artifact_paths():
    """Per-trial artifact names use a zero-padded trial suffix."""
    json_path, png_path = trial_artifact_paths("/a/b_run.csv", 7)
    assert json_path == "/a/b_run_007.json"
    assert png_path == "/a/b_run_007.png"


def test_cli_writes_heatmap(mc_csv):
    """The CLI runs end to end and writes the heat map PNG."""
    result = CliRunner().invoke(
        main, ["--csv", str(mc_csv), "--top", "5",
               "--min-trials-per-bin", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "Recommended trial" in result.output
    assert (mc_csv.parent / (mc_csv.stem + "_heatmap.png")).exists()
