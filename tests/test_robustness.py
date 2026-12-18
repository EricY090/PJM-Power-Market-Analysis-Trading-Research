"""Tests for the Phase 7 robustness checks, on synthetic data (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.regimes import fit_load_thresholds
from src.backtest import robustness as rb
from src.backtest import run as run_mod
from src.backtest import signals as sg
from src.backtest import strategy as st
from src.data.features import build_features
from src.models.common import feature_spec
from tests.test_features import synthetic_hourly
from tests.test_strategy_run import strategy_file


@pytest.fixture(scope="module")
def F():
    """Synthetic features: lookback Aug, train Sep-Oct, validation Nov, test Dec 2024."""
    hourly = synthetic_hourly(start="2024-08-01", end="2024-12-31", seed=5)
    md = hourly["market_date"]
    hourly["period"] = np.select(
        [md < "2024-09-01", md < "2024-11-01", md < "2024-12-01"], ["lookback", "train", "validation"], "test")
    thr = fit_load_thresholds(hourly.loc[hourly["period"] == "train", "forecast_load"])
    return build_features(hourly, thr)


@pytest.fixture(scope="module")
def blocks(F):
    return rb.oos_blocks(F)


@pytest.fixture(scope="module")
def strategy(F):
    """A frozen-style strategy whose S5/S6 numbers are the stated percentiles of the final models."""
    _, in_sample_risk, _ = st.fit_final_models(F)
    return {
        "cost_per_mwh": 0.5,
        "primary_signal": "S4_prob_threshold",
        "primary_params": {"upper": 0.55, "lower": 0.45},
        "signals": {
            "S0_flat": {}, "S1_always_long": {}, "S2_always_short": {},
            "S3_rule_based": {"flat_load_regimes": ["High", "Extreme"], "flat_hours": [17, 18, 19, 20, 21]},
            "S4_prob_threshold": {"upper": 0.55, "lower": 0.45},
            "S5_risk_filtered_short": {"percentile": 40.0,
                                       "cutoff_log1p_abs_spread": sg.risk_cutoff(in_sample_risk, 40)},
            "S6_risk_sized_short": {"reference_percentile": 10.0,
                                    "reference_abs_spread": float(np.nanquantile(np.expm1(in_sample_risk), 0.10))},
        },
    }


def test_blocks_cover_selection_then_test(blocks):
    segs = [set(np.where(b.rows["period"] == "test", rb.TEST, rb.SELECTION)) for b in blocks]
    assert segs[-1] == {rb.TEST} and all(s == {rb.SELECTION} for s in segs[:-1])
    ends = [b.rows["market_date"].max() for b in blocks]
    starts = [b.rows["market_date"].min() for b in blocks]
    assert all(e < s for e, s in zip(ends[:-1], starts[1:]))       # chronological, non-overlapping


def test_holdout_is_refused(F):
    G = F.copy()
    G.loc[G.index[-24:], "period"] = "holdout"
    with pytest.raises(ValueError, match="holdout"):
        rb.oos_blocks(G)
    with pytest.raises(ValueError, match="holdout"):
        rb.ablation(G, {"signals": {}})


def test_frozen_settings_reproduce_the_phase6_runner(F, blocks, strategy, tmp_path, monkeypatch):
    """On the test segment, robustness positions equal those of src.backtest.run for every frozen signal."""
    d = tmp_path / "processed"; d.mkdir()
    F.to_parquet(d / "features.parquet", index=False)
    monkeypatch.setattr(run_mod, "load_config", lambda: {"paths": {"processed": d}})
    s = strategy["signals"]
    path = strategy_file(tmp_path / "s.yaml", s4=(0.55, 0.45), s5_cutoff=s["S5_risk_filtered_short"]["cutoff_log1p_abs_spread"],
                         s6_ref=s["S6_risk_sized_short"]["reference_abs_spread"])
    r = run_mod.run(strategy_path=path)
    for _, (signal, params) in rb.frozen_signals(strategy).items():
        h = rb.hourly_frame(blocks, signal, params)
        test = h[h["segment"] == rb.TEST]
        np.testing.assert_allclose(test["pos"].to_numpy(), r.positions[signal].to_numpy())
        assert test["pnl"].sum() == pytest.approx(r.pnl[signal].sum())


def test_cost_sensitivity_is_exactly_linear(blocks, strategy):
    t = rb.cost_sensitivity(blocks, rb.frozen_signals(strategy), costs=(0.0, 0.5, 2.0))
    for (_, _), g in t.groupby(["signal", "segment"]):
        g = g.set_index("cost")
        np.testing.assert_allclose(g["net_pnl"], g["gross_pnl"] - g.index.to_numpy() * g["mwh_traded"])
        assert g["break_even_cost"].nunique() == 1                     # gross P&L per MWh does not depend on cost
        if g["mwh_traded"].iloc[0] > 0:
            # at a cost equal to the break-even, net P&L is zero
            be = g["break_even_cost"].iloc[0]
            assert g["gross_pnl"].iloc[0] - be * g["mwh_traded"].iloc[0] == pytest.approx(0, abs=1e-6)


def test_threshold_sweep_flags_frozen_values_and_is_monotone_in_coverage(blocks, strategy):
    t = rb.threshold_sweep(blocks, strategy)
    frozen = t[t["frozen"]]
    assert set(frozen["family"]) == {"S4_prob_threshold", "S5_risk_filtered_short", "S6_risk_sized_short"}
    assert (frozen.groupby("family").size() == len(rb.SEGMENTS)).all()
    s5 = t[(t["family"] == "S5_risk_filtered_short") & (t["segment"] == rb.SELECTION)].sort_values("value")
    assert s5["coverage"].is_monotonic_increasing                     # higher percentile -> more hours shorted
    # the frozen S4 row equals a direct evaluation
    sig, params = rb.frozen_signals(strategy)["Primary (S4)"]
    direct = rb.by_segment(rb.hourly_frame(blocks, sig, params))
    row = frozen[frozen["family"] == "S4_prob_threshold"].set_index("segment")
    np.testing.assert_allclose(row.loc[list(rb.SEGMENTS), "net_pnl"], direct["net_pnl"])


def test_probability_bins_use_selection_edges_only(blocks):
    p = rb.predictions_frame(blocks)
    a = rb.spread_by_probability(p)
    q = p.copy()
    q.loc[q["segment"] == rb.TEST, "p_rt_above_da"] = 0.999             # test predictions must not move the edges
    b = rb.spread_by_probability(q)
    sel_a, sel_b = (x[x["segment"] == rb.SELECTION].reset_index(drop=True) for x in (a, b))
    pd.testing.assert_frame_equal(sel_a, sel_b)
    assert b.loc[b["segment"] == rb.TEST, "bin"].astype(str).eq("Q5").all()


def test_subperiods_sum_to_segment_totals(blocks, strategy):
    sig = rb.frozen_signals(strategy)
    t = rb.subperiod_table(blocks, {"Primary (S4)": sig["Primary (S4)"]})
    h = rb.hourly_frame(blocks, *sig["Primary (S4)"])
    assert t["net_pnl"].sum() == pytest.approx(h["pnl"].sum())
    assert t["hours"].sum() == len(h)


def test_regime_labels_are_ex_ante_and_train_fitted(F):
    rows = F[F["period"] == "test"]
    a = rb.regime_labels(F, rows)
    G = F.copy()
    G.loc[G["period"] != "train", "rt_vol_7d"] *= 50                     # non-train values can't move the threshold
    b = rb.regime_labels(G, rows)
    med = F.loc[F["period"] == "train", "rt_vol_7d"].median()
    assert (a["volatility"].dropna() == np.where(rows["rt_vol_7d"] > med, "High volatility", "Low volatility")[rows["rt_vol_7d"].notna()]).all()
    assert set(a["load"].dropna()) <= {"Low/Normal load", "High/Extreme load"}
    pd.testing.assert_frame_equal(a, b)                                # threshold unchanged -> same labels


def test_regime_table_partitions_each_dimension(blocks, F, strategy):
    sig = {"Always short (S2)": rb.frozen_signals(strategy)["Always short (S2)"]}
    t = rb.regime_table(blocks, F, sig, n_boot=200)
    h = rb.hourly_frame(blocks, *sig["Always short (S2)"])
    for dim in ("load", "season"):
        g = t[t["dimension"] == dim]
        # every hour with a label lands in exactly one regime
        labelled = rb.regime_labels(F, pd.concat([b.rows for b in blocks])).loc[h.index, dim].notna()
        assert g["hours"].sum() == labelled.sum()
    ok = t.dropna(subset=["pnl_per_mwh_ci_low"])
    assert (ok["pnl_per_mwh_ci_low"] <= ok["pnl_per_mwh"] + 1e-9).all()
    assert (ok["pnl_per_mwh"] <= ok["pnl_per_mwh_ci_high"] + 1e-9).all()


def test_selectivity_on_toy_data():
    h = pd.DataFrame({"pos": [-1, -1, 0, 0], "spread": [-4.0, -2.0, 1.0, 3.0]})
    s = rb.selectivity(h, pd.Series(["a"] * 4))
    assert s.loc["a", "traded_mean_spread"] == -3 and s.loc["a", "skipped_mean_spread"] == 2
    assert s.loc["a", "traded_minus_skipped"] == -5


def test_ablation_uses_reduced_specs_on_identical_hours(F, strategy):
    t = rb.ablation(F, strategy, variants={"all features": (), "without market": ("market",)})
    assert "spread_7d_mean" not in feature_spec(exclude_groups=("market",)).columns
    hours = t.groupby(["signal", "segment"])["hours"].nunique()
    assert (hours == 1).all()                                          # same evaluation hours for every variant
    base = t[t["variant"] == "all features"].set_index(["signal", "segment"])
    blocks = rb.oos_blocks(F)
    direct = rb.by_segment(rb.hourly_frame(blocks, *rb.frozen_signals(strategy)["Primary (S4)"]))
    np.testing.assert_allclose(base.loc["Primary (S4)"].loc[list(rb.SEGMENTS), "net_pnl"], direct["net_pnl"])
