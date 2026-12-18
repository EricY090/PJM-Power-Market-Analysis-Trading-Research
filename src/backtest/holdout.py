"""Step 6.5: evaluate the frozen strategy once on the final holdout (2026-01-01 -> 2026-10-31).

    python -m src.backtest.holdout

Nothing is re-chosen here:
* **models** - refit on train + validation (2023-01 -> 2025-06) with the Phase 4 hyperparameters, exactly as at
  freeze time and in Phase 6 (the fit is deterministic). They are *not* refit on 2025 H2 or any later data;
* **rules, thresholds, cut-offs, cost** - read from ``config/strategy.yaml`` (unchanged since commit 770ac35);
* **features** - the same ``build_features`` code, run over the research hours plus the holdout so that trailing
  windows in early January 2026 can use late-2025 history (data that was public before each decision time).
  Load-regime cut points stay fitted on the 2023-24 training period. A check confirms that the research rows
  come out identical to the saved ``features.parquet``, so the holdout features are built the same way.

Outputs (git-ignored, derived from PJM data): ``data/processed/features_holdout.parquet`` and
``reports/phase6_holdout_summary.csv``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from src.analysis.regimes import fit_load_thresholds
from src.backtest import strategy as st
from src.backtest.run import BacktestResult, evaluate
from src.config import load_config
from src.data.features import build_features

HOLDOUT = "holdout"


def holdout_features(processed: Path) -> pd.DataFrame:
    """Features for the holdout hours, built with the research-period pipeline and training-fitted cut points."""
    hourly = pd.read_parquet(processed / "hourly.parquet")
    hold = pd.read_parquet(processed / "hourly_holdout.parquet")
    if (hourly["period"] == HOLDOUT).any() or not (hold["period"] == HOLDOUT).all():
        raise ValueError("unexpected period labels in hourly / hourly_holdout")
    train = hourly["period"] == "train"
    thresholds = fit_load_thresholds(hourly.loc[train, "forecast_load"])
    actual_thresholds = fit_load_thresholds(hourly.loc[train, "actual_load"])
    combined = pd.concat([hourly, hold[hourly.columns]], ignore_index=True)
    F_all = build_features(combined, thresholds, actual_thresholds)

    # consistency: the research rows must equal the saved features (same code, same inputs)
    saved = pd.read_parquet(processed / "features.parquet")
    research = F_all[F_all["period"] != HOLDOUT].reset_index(drop=True)
    pd.testing.assert_frame_equal(research[saved.columns], saved, check_dtype=False, check_categorical=False)
    return F_all[F_all["period"] == HOLDOUT].reset_index(drop=True)


def run_holdout(strategy_path: Path = st.STRATEGY_PATH, processed: Path | None = None) -> BacktestResult:
    processed = Path(processed or load_config()["paths"]["processed"])
    strategy = st.load_strategy(strategy_path)
    F = pd.read_parquet(processed / "features.parquet")
    if (F["period"] == HOLDOUT).any():
        raise ValueError("features.parquet must not contain holdout rows")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        models, _, fit_rows = st.fit_final_models(F)          # train + validation only, as frozen
    assert set(fit_rows["period"]) <= set(st.FIT_PERIODS)
    rows = holdout_features(processed)
    return evaluate(HOLDOUT, rows, strategy, strategy_path, models)


if __name__ == "__main__":
    from src.config import PROJECT_ROOT

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cfg = load_config()
    r = run_holdout()
    r.rows.to_parquet(Path(cfg["paths"]["processed"]) / "features_holdout.parquet", index=False)
    tbl = r.summary_table()
    tbl.to_csv(PROJECT_ROOT / "reports" / "phase6_holdout_summary.csv")
    print(f"period={r.period} rows={len(r.rows)} {r.rows['market_date'].min().date()} -> "
          f"{r.rows['market_date'].max().date()} | hours with a position possible: "
          f"{int((r.positions['S2_always_short'] != 0).sum())}")
    print(tbl.round(3).to_string())
