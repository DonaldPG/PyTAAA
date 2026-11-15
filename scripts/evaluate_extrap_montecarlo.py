#!/usr/bin/env python3
"""Evaluate a linear_extrapolate Monte Carlo backtest CSV.

Ranks trials on a composite score, compares the two linear-fit
targets, and maps the ``numdaysinfit`` x ``offset`` response as a
heat map so robust parameter regions can be told apart from lucky
single trials.

Usage
-----
::

    uv run python scripts/evaluate_extrap_montecarlo.py \\
        --csv <model>_backtest_montecarlo_<date>_<tag>.csv --top 20

Outputs
-------
- Printed tables: top-N trials, fit-target comparison, binned median
  composite score, and the recommended trial.
- ``<csv stem>_heatmap.png`` next to the CSV.

See ``docs/LINEAR_EXTRAPOLATE_MONTE_CARLO_PLAN.md`` (Section 6).
"""

import os

import click
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#############################################################################
# Composite-score metrics.  Every metric is ranked so that higher is
# better; Avg Drawdown values are negative, so "less negative" ranks
# higher automatically.
#############################################################################

COMPOSITE_METRICS: tuple = (
    "Sharpe 15 Yr",
    "Sharpe 5 Yr",
    "CAGR 15 Yr",
    "CAGR 5 Yr",
    "Avg Drawdown 15 Yr",
    "beatBuyHoldTest",
)

NUMDAYS_BINS: tuple = (5, 20, 30, 40, 60, 80, 110, 151)
OFFSET_BINS: tuple = (0, 2, 4, 6, 9, 13, 21)

DISPLAY_COLUMNS: tuple = (
    "trial",
    "numdaysinfit",
    "offset",
    "linearFitTarget",
    "stockWeightMethod",
    "param varied",
    "composite",
    "Sharpe 15 Yr",
    "Sharpe 5 Yr",
    "Sharpe 3 Yr",
    "CAGR 15 Yr",
    "CAGR 5 Yr",
    "Avg Drawdown 15 Yr",
    "beatBuyHoldTest",
)


def load_results(csv_path: str) -> pd.DataFrame:
    """Load a Monte Carlo CSV and drop rows without a Sharpe value.

    Args:
        csv_path: Path to the Monte Carlo results CSV.

    Returns:
        DataFrame with numeric metric columns.
    """
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    for col in COMPOSITE_METRICS + ("Portfolio Sharpe", "numdaysinfit",
                                    "offset", "Sharpe 3 Yr"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["Portfolio Sharpe"]).reset_index(drop=True)


def add_composite(df: pd.DataFrame, metric: str = "composite") -> pd.DataFrame:
    """Add a ``composite`` score column.

    Args:
        df: Results DataFrame.
        metric: ``"composite"`` for the mean percentile rank of
            ``COMPOSITE_METRICS``, or any single column name to rank by
            that column only.

    Returns:
        The same DataFrame with a ``composite`` column in [0, 1].
    """
    if metric == "composite":
        cols = [c for c in COMPOSITE_METRICS if c in df.columns]
    else:
        cols = [metric]
    ranks = df[cols].rank(pct=True, na_option="bottom")
    df["composite"] = ranks.mean(axis=1)
    return df


def trial_artifact_paths(csv_path: str, trial: int) -> tuple[str, str]:
    """Return the per-trial JSON and PNG paths for a CSV row.

    Args:
        csv_path: Path to the Monte Carlo CSV.
        trial: Trial number from the CSV ``trial`` column.

    Returns:
        Tuple of (json_path, png_path).
    """
    stem = os.path.splitext(csv_path)[0]
    return f"{stem}_{int(trial):03d}.json", f"{stem}_{int(trial):03d}.png"


def fit_target_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise composite and Sharpe 15 Yr by ``linearFitTarget``.

    Args:
        df: Results DataFrame with a ``composite`` column.

    Returns:
        DataFrame indexed by fit target with count, median and IQR.
    """
    grouped = df.groupby("linearFitTarget")

    def _iqr(series: pd.Series) -> float:
        return float(series.quantile(0.75) - series.quantile(0.25))

    return grouped.agg(
        count=("composite", "size"),
        composite_median=("composite", "median"),
        composite_iqr=("composite", _iqr),
        sharpe15_median=("Sharpe 15 Yr", "median"),
        sharpe15_iqr=("Sharpe 15 Yr", _iqr),
    )


def binned_response(
    df: pd.DataFrame, min_trials: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median composite score per ``numdaysinfit`` x ``offset`` bin.

    Args:
        df: Results DataFrame with a ``composite`` column.
        min_trials: Cells with fewer trials are masked as NaN.

    Returns:
        Tuple of (median table, count table).
    """
    nd_bin = pd.cut(df["numdaysinfit"], NUMDAYS_BINS, right=False)
    off_bin = pd.cut(df["offset"], OFFSET_BINS, right=False)
    median = df.groupby([nd_bin, off_bin], observed=False)[
        "composite"
    ].median().unstack()
    count = df.groupby([nd_bin, off_bin], observed=False)[
        "composite"
    ].size().unstack()
    return median.where(count >= min_trials), count


def recommend_trial(
    df: pd.DataFrame, median: pd.DataFrame
) -> pd.Series | None:
    """Pick the best-composite trial inside the best robust bin.

    Args:
        df: Results DataFrame with a ``composite`` column.
        median: Masked median table from ``binned_response``.

    Returns:
        The recommended row, or None when no bin has enough trials.
    """
    stacked = median.stack().dropna()
    if stacked.empty:
        return None
    nd_iv, off_iv = stacked.idxmax()
    in_cell = df[
        (df["numdaysinfit"] >= nd_iv.left)
        & (df["numdaysinfit"] < nd_iv.right)
        & (df["offset"] >= off_iv.left)
        & (df["offset"] < off_iv.right)
    ]
    return in_cell.loc[in_cell["composite"].idxmax()]


def save_heatmap(
    median: pd.DataFrame, count: pd.DataFrame, png_path: str
) -> None:
    """Save the binned median composite score as an annotated heat map.

    Args:
        median: Masked median table.
        count: Trial count table.
        png_path: Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(
        median.to_numpy(dtype=float), origin="lower", cmap="viridis",
        aspect="auto",
    )
    ax.set_xticks(range(len(median.columns)))
    ax.set_xticklabels([str(c) for c in median.columns], rotation=30)
    ax.set_yticks(range(len(median.index)))
    ax.set_yticklabels([str(i) for i in median.index])
    ax.set_xlabel("offset (excluded recent days)")
    ax.set_ylabel("numdaysinfit (fit window days)")
    ax.set_title("Median composite score (n = trials per cell)")
    for (row, col), n in np.ndenumerate(count.to_numpy()):
        val = median.iat[row, col]
        label = f"{val:.2f}\nn={n}" if np.isfinite(val) else f"n={n}"
        ax.text(col, row, label, ha="center", va="center",
                color="white", fontsize=8)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


@click.command()
@click.option("--csv", "csv_path", required=True,
              type=click.Path(exists=True, dir_okay=False),
              help="Monte Carlo results CSV.")
@click.option("--top", default=20, show_default=True,
              help="Number of top trials to list.")
@click.option("--min-trials-per-bin", "min_trials", default=5,
              show_default=True,
              help="Minimum trials for a heat-map cell to count.")
@click.option("--metric", default="composite", show_default=True,
              help="'composite' or a single CSV column to rank by.")
def main(csv_path: str, top: int, min_trials: int, metric: str) -> None:
    """Rank linear_extrapolate Monte Carlo trials and map the response."""
    df = add_composite(load_results(csv_path), metric)
    print(f"Loaded {len(df)} trials from {csv_path}")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    #############################################################
    # Top-N trials with their per-trial JSON and PNG artifacts.
    #############################################################
    cols = [c for c in DISPLAY_COLUMNS if c in df.columns]
    ranked = df.sort_values("composite", ascending=False)
    print(f"\n=== Top {top} trials by {metric} ===")
    print(ranked[cols].head(top).to_string(index=False,
                                           float_format="%.3f"))
    print("\nArtifacts for the top 5:")
    for trial in ranked["trial"].head(5):
        json_path, png_path = trial_artifact_paths(csv_path, trial)
        print(f"  trial {int(trial):3d}: {json_path}")
        print(f"             {png_path}")

    #############################################################
    # JSON-exact baseline.  Exploration rows also have param varied
    # == -999, but the JSON-exact trial is the last of them because
    # it runs after all exploration and most JSON+one trials.
    #############################################################
    baseline = df[df["param varied"] == -999].tail(1)
    if not baseline.empty:
        print("\n=== JSON-exact baseline (last param varied == -999) ===")
        print(baseline[cols].to_string(index=False, float_format="%.3f"))

    if "linearFitTarget" not in df.columns or df["numdaysinfit"].isna().all():
        print("\nNo linear-fit columns found; skipping fit analysis.")
        return

    print("\n=== By linearFitTarget ===")
    print(fit_target_summary(df).to_string(float_format="%.3f"))

    median, count = binned_response(df, min_trials)
    print("\n=== Median composite: numdaysinfit (rows) x offset (cols) ===")
    print(median.to_string(float_format="%.3f"))
    print("\n=== Trial counts ===")
    print(count.to_string())

    png_path = os.path.splitext(csv_path)[0] + "_heatmap.png"
    save_heatmap(median, count, png_path)
    print(f"\nHeat map saved: {png_path}")

    best = recommend_trial(df, median)
    if best is None:
        print("\nNo bin has enough trials; run more trials or lower "
              "--min-trials-per-bin.")
        return
    json_path, png_path = trial_artifact_paths(csv_path, best["trial"])
    print("\n=== Recommended trial (best robust region) ===")
    print(best[cols].to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"JSON: {json_path}")
    print(f"PNG:  {png_path}")


if __name__ == "__main__":
    main()
