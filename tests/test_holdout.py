"""Tests for the one-time holdout run (step 6.5), on synthetic data laid out like the real files (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.regimes import fit_load_thresholds
from src.backtest import holdout as ho
from src.backtest import run as run_mod
from src.data.features import build_features
from tests.test_features import synthetic_hourly
from tests.test_strategy_run import strategy_file


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    """hourly.parquet (research), hourly_holdout.parquet and features.parquet, as the pipeline writes them."""
    hourly = synthetic_hourly(start="2024-08-01", end="2024-12-31", seed=11)
    md = hourly["market_date"]
    hourly["period"] = np.select(
        [md < "2024-09-01", md < "2024-11-01", md < "2024-12-01", md < "2024-12-16"],
        ["lookback", "train", "validation", "test"], "holdout")
    d = tmp_path_factory.mktemp("processed")
    research, hold = hourly[hourly["period"] != "holdout"], hourly[hourly["period"] == "holdout"]
    research.to_parquet(d / "hourly.parquet", index=False)
    hold.to_parquet(d / "hourly_holdout.parquet", index=False)
    train = research["period"] == "train"
    F = build_features(research, fit_load_thresholds(research.loc[train, "forecast_load"]),
                       fit_load_thresholds(research.loc[train, "actual_load"]))
    F.to_parquet(d / "features.parquet", index=False)
    return d, research, hold


@pytest.fixture(scope="module")
def result(processed, tmp_path_factory):
    d, _, _ = processed
    return ho.run_holdout(strategy_file(tmp_path_factory.mktemp("s") / "s.yaml"), processed=d)


def test_only_holdout_hours_are_evaluated(result, processed):
    _, _, hold = processed
    assert (result.rows["period"] == "holdout").all()
    assert len(result.rows) == len(hold)
    assert result.rows["timestamp_utc"].is_monotonic_increasing
    assert set(result.positions) == set(run_mod.SIGNALS)


def test_early_holdout_features_use_prior_history(result, processed):
    """Day 1 of the holdout has D-2 / trailing features from the end of the research data, not NaN."""
    _, research, _ = processed
    first = result.rows[result.rows["market_date"] == result.rows["market_date"].min()]
    assert first[["spread_d2_same_hour", "rt_vol_7d", "spread_30d_mean", "da_lmp_d1_same_hour"]].notna().all().all()
    d2 = research[research["market_date"] == first["market_date"].iloc[0] - pd.Timedelta(days=2)]
    he1 = first[first["hour_ending"] == 1]["spread_d2_same_hour"].iloc[0]
    assert he1 == pytest.approx(d2[d2["hour_ending"] == 1]["da_rt_spread"].iloc[0])


def test_models_are_the_frozen_train_validation_fit(result, processed, monkeypatch, tmp_path):
    """Same models as the Phase 6 runner: holdout data never enters the fit."""
    d, _, _ = processed
    monkeypatch.setattr(run_mod, "load_config", lambda: {"paths": {"processed": d}})
    r6 = run_mod.run(strategy_path=strategy_file(tmp_path / "t.yaml"))
    for k in ("direction", "magnitude", "risk"):
        a, b = result.models[k][-1], r6.models[k][-1]
        np.testing.assert_allclose(a.coef_, b.coef_)


def test_cost_and_thresholds_come_from_the_strategy_file(processed, tmp_path):
    d, _, _ = processed
    cheap = ho.run_holdout(strategy_file(tmp_path / "a.yaml", cost=0.0), processed=d)
    none = ho.run_holdout(strategy_file(tmp_path / "b.yaml", s4=(1.0, 0.0)), processed=d)
    mwh = cheap.positions["S2_always_short"].abs().sum()
    dear = ho.run_holdout(strategy_file(tmp_path / "c.yaml", cost=2.0), processed=d)
    assert cheap.pnl["S2_always_short"].sum() - dear.pnl["S2_always_short"].sum() == pytest.approx(2.0 * mwh)
    assert (none.positions["S4_prob_threshold"] == 0).all()


def test_research_features_must_match_saved_file(processed, tmp_path):
    """If features.parquet was built differently, the holdout features would not be comparable -> refuse."""
    d, research, hold = processed
    bad = tmp_path / "bad"; bad.mkdir()
    research.to_parquet(bad / "hourly.parquet", index=False)
    hold.to_parquet(bad / "hourly_holdout.parquet", index=False)
    F = pd.read_parquet(d / "features.parquet")
    F.loc[F.index[500], "rt_vol_7d"] += 1.0
    F.to_parquet(bad / "features.parquet", index=False)
    with pytest.raises(AssertionError):
        ho.holdout_features(bad)


def test_refuses_holdout_rows_in_training_features(processed, tmp_path):
    d, research, hold = processed
    bad = tmp_path / "bad2"; bad.mkdir()
    for f in ("hourly.parquet", "hourly_holdout.parquet"):
        pd.read_parquet(d / f).to_parquet(bad / f, index=False)
    F = pd.read_parquet(d / "features.parquet")
    F.loc[F.index[-5:], "period"] = "holdout"
    F.to_parquet(bad / "features.parquet", index=False)
    with pytest.raises(ValueError, match="holdout"):
        ho.run_holdout(strategy_file(tmp_path / "s.yaml"), processed=bad)
