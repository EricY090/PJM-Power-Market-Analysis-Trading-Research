"""Phase 7 robustness checks of the frozen strategy. Diagnostic only: nothing here changes it.

Evaluation hours = every out-of-sample hour available before the 2026 holdout (24 months):

* **selection** - 2024 Q1-Q4 walk-forward folds + 2025 H1 validation. These are the hours the
  thresholds were *chosen on*, so the frozen settings look good here partly by construction.
* **test** - 2025 H2, predicted by the final models (fit on 2023-01 -> 2025-06). The honest segment.

The two segments are always reported separately. Positions come from the same code paths as
Phases 5-6 (``selection.positions`` with each block's own training-prediction percentiles), so
the frozen settings reproduce the Phase 6 test numbers exactly. The holdout is never loaded.

Checks (CHECKLIST 7.1-7.5):
    cost_sensitivity      - net results at $0-2/MWh, and the break-even cost (= gross P&L per MWh)
    threshold_sweep       - every signal family over a wider grid than the one used for selection
    subperiod_table       - calendar quarters: P&L, the market's mean spread, the model's selectivity
    regime_table          - load / volatility / season regimes, all defined ex-ante (train-fitted)
    ablation              - refit the models without each feature group, re-apply the frozen rules
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.backtest import selection as sel
from src.backtest import strategy as st
from src.backtest.engine import BASE_COST_PER_MWH, daily_pnl, hourly_pnl, max_drawdown, sharpe_like
from src.models.common import FeatureSpec, feature_spec
from src.models.selected import predict_selected
from src.models.split import usable

SELECTION, TEST = "selection", "test"
SEGMENTS = (SELECTION, TEST)
COSTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
S4_LOWERS = tuple(float(x) for x in np.round(np.arange(0.15, 0.501, 0.025), 3))
S5_PERCENTILES = (10, 20, 30, 40, 50, 60, 70, 80, 90)
S6_REFERENCES = (5, 10, 25, 50, 75)
ABLATIONS = {
    "all features": (),
    "without calendar": ("calendar",),
    "without fundamental": ("fundamental",),
    "without forecast_bias": ("forecast_bias",),
    "without market": ("market",),
}


# --------------------------------------------------------------------------- #
# Evaluation set
# --------------------------------------------------------------------------- #
def _check_no_holdout(F: pd.DataFrame) -> None:
    if (F["period"] == "holdout").any():
        raise ValueError("the 2026 holdout must not be loaded during robustness checks (step 6.5 comes after)")


def test_block(F: pd.DataFrame, spec: FeatureSpec | None = None) -> sel.Block:
    """The test period as a selection-style block: final models fit on train + validation."""
    spec = spec or feature_spec()
    models, in_sample_risk, _ = st.fit_final_models(F, spec)
    rows = F[F["period"] == "test"]
    use = rows[usable(rows, spec.columns)]
    return sel.Block("2025-H2 (test)", rows, predict_selected(models, use, spec), in_sample_risk)


def oos_blocks(F: pd.DataFrame, spec: FeatureSpec | None = None) -> list[sel.Block]:
    """Selection-set blocks (2024 Q1-Q4, 2025 H1) followed by the test block (2025 H2)."""
    _check_no_holdout(F)
    return sel.build_selection_set(F, spec) + [test_block(F, spec)]


def frozen_signals(strategy: dict) -> dict[str, tuple[str, dict]]:
    """Display name -> (signal, selection-style params) for every signal frozen in strategy.yaml."""
    s = strategy["signals"]
    return {
        "Always long (S1)": ("S1_always_long", {}),
        "Always short (S2)": ("S2_always_short", {}),
        "Rule-based (S3)": ("S3_rule_based", {}),
        "Primary (S4)": ("S4_prob_threshold", {k: float(v) for k, v in s["S4_prob_threshold"].items()}),
        "Risk-filtered (S5)": ("S5_risk_filtered_short", {"percentile": float(s["S5_risk_filtered_short"]["percentile"])}),
        "Risk-sized (S6)": ("S6_risk_sized_short", {"reference_percentile": float(s["S6_risk_sized_short"]["reference_percentile"])}),
    }


def hourly_frame(blocks: list[sel.Block], signal: str, params: dict | None = None,
                 cost: float = BASE_COST_PER_MWH, allowed: pd.Index | None = None) -> pd.DataFrame:
    """One row per out-of-sample hour: segment, block, date, hour, spread, position, net P&L.

    ``allowed`` (optional) restricts trading to these row labels (positions elsewhere set to 0),
    so variants with different missing-feature patterns are compared on the same hours.
    """
    parts = []
    for b in blocks:
        r = b.rows
        pos = sel.positions(b, signal, params)
        if allowed is not None:
            pos = pos.where(r.index.isin(allowed), 0.0)
        parts.append(pd.DataFrame({
            "segment": np.where(r["period"] == "test", TEST, SELECTION),
            "block": b.name, "market_date": r["market_date"], "hour_ending": r["hour_ending"],
            "spread": r["da_rt_spread"], "pos": pos, "pnl": hourly_pnl(pos, r["da_rt_spread"], cost),
        }, index=r.index))
    return pd.concat(parts)


def predictions_frame(blocks: list[sel.Block]) -> pd.DataFrame:
    """Out-of-sample predictions with segment, quarter and the realized spread."""
    parts = []
    for b in blocks:
        r = b.rows.loc[b.preds.index]
        parts.append(b.preds.assign(segment=np.where(r["period"] == "test", TEST, SELECTION), block=b.name,
                                    market_date=r["market_date"], spread=r["da_rt_spread"],
                                    rt_above_da=r["target_rt_above_da"]))
    return pd.concat(parts)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def stats(h: pd.DataFrame, with_daily: bool = True) -> pd.Series:
    """Headline numbers for a slice of ``hourly_frame``.

    Daily statistics (Sharpe-like, drawdown) need a contiguous date range; set ``with_daily=False``
    for non-contiguous slices such as "all summer hours".
    """
    traded = h["pos"] != 0
    mwh = h["pos"].abs().sum()
    gross = (h["pos"] * h["spread"]).sum()
    out = {
        "net_pnl": h["pnl"].sum(), "gross_pnl": gross, "mwh_traded": mwh,
        "hours": len(h), "coverage": traded.mean() if len(h) else np.nan,
        "pnl_per_mwh": h["pnl"].sum() / mwh if mwh > 0 else np.nan,
        "break_even_cost": gross / mwh if mwh > 0 else np.nan,   # gross P&L per MWh
        "hit_rate": (h.loc[traded, "pnl"] > 0).mean() if traded.any() else np.nan,
        "mean_spread": h["spread"].mean(),
    }
    if with_daily:
        daily = daily_pnl(h["pnl"], h["market_date"])
        out.update(sharpe_like=sharpe_like(daily), max_drawdown=max_drawdown(daily))
    return pd.Series(out)


def per_mwh_ci(h: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of net P&L per MWh, resampling whole operating days (hours within a day stay together)."""
    d = h.assign(mwh=h["pos"].abs()).groupby("market_date")[["pnl", "mwh"]].sum()
    d = d[d["mwh"] > 0]
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ratio = d["pnl"].to_numpy()[idx].sum(1) / d["mwh"].to_numpy()[idx].sum(1)
    return float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))


def by_segment(h: pd.DataFrame, with_daily: bool = True) -> pd.DataFrame:
    return pd.DataFrame({seg: stats(g, with_daily) for seg, g in h.groupby("segment")}).T.reindex(list(SEGMENTS))


# --------------------------------------------------------------------------- #
# 7.1 Costs
# --------------------------------------------------------------------------- #
def cost_sensitivity(blocks: list[sel.Block], signals: dict[str, tuple[str, dict]],
                     costs=COSTS) -> pd.DataFrame:
    """Net results per signal, segment and cost level ($/MWh traded)."""
    rows = []
    for name, (signal, params) in signals.items():
        for c in costs:
            t = by_segment(hourly_frame(blocks, signal, params, c))
            for seg, r in t.iterrows():
                rows.append({"signal": name, "segment": seg, "cost": c, **r.to_dict()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 7.2 Thresholds
# --------------------------------------------------------------------------- #
def sweep_grid() -> list[tuple[str, str, float, dict]]:
    """(family, parameter name, parameter value, params) - wider than the Phase 5 selection grid."""
    g = [("S4_prob_threshold", "lower", lo, {"upper": round(1 - lo, 3), "lower": lo}) for lo in S4_LOWERS]
    g += [("S5_risk_filtered_short", "percentile", float(p), {"percentile": p}) for p in S5_PERCENTILES]
    g += [("S6_risk_sized_short", "reference_percentile", float(p), {"reference_percentile": p}) for p in S6_REFERENCES]
    return g


def threshold_sweep(blocks: list[sel.Block], strategy: dict, cost: float = BASE_COST_PER_MWH) -> pd.DataFrame:
    frozen = {sig: params for sig, params in frozen_signals(strategy).values()}
    rows = []
    for family, pname, value, params in sweep_grid():
        t = by_segment(hourly_frame(blocks, family, params, cost))
        is_frozen = float(frozen[family][pname]) == value
        for seg, r in t.iterrows():
            rows.append({"family": family, "parameter": pname, "value": value, "frozen": is_frozen,
                         "segment": seg, **r.to_dict()})
    return pd.DataFrame(rows)


def spread_by_probability(preds: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Mean spread per bin of P(RT > DA). Bin edges = quantiles of the *selection* segment's
    predictions, applied unchanged to the test segment (does the ranking carry over?)."""
    p_sel = preds.loc[preds["segment"] == SELECTION, "p_rt_above_da"]
    edges = np.quantile(p_sel, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    labels = [f"Q{i + 1}" for i in range(n_bins)]
    b = pd.cut(preds["p_rt_above_da"], edges, labels=labels)
    g = preds.assign(bin=b).groupby(["segment", "bin"], observed=True)
    out = g.agg(hours=("spread", "size"), mean_spread=("spread", "mean"), share_rt_above_da=("rt_above_da", "mean"),
                p_low=("p_rt_above_da", "min"), p_high=("p_rt_above_da", "max"))
    return out.reset_index()


# --------------------------------------------------------------------------- #
# 7.3 Sub-periods
# --------------------------------------------------------------------------- #
def quarter_label(market_date: pd.Series) -> pd.Series:
    return market_date.dt.to_period("Q").astype(str)


def subperiod_table(blocks: list[sel.Block], signals: dict[str, tuple[str, dict]],
                    cost: float = BASE_COST_PER_MWH) -> pd.DataFrame:
    """Per calendar quarter and signal: P&L stats (contiguous quarters, so daily stats are valid)."""
    rows = []
    for name, (signal, params) in signals.items():
        h = hourly_frame(blocks, signal, params, cost)
        for q, g in h.groupby(quarter_label(h["market_date"])):
            rows.append({"quarter": q, "segment": g["segment"].iloc[0], "signal": name, **stats(g).to_dict()})
    return pd.DataFrame(rows)


def selectivity(h: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """For a short-side signal: mean spread of traded vs skipped hours per group.
    Negative ``traded_minus_skipped`` = the signal picked hours that were better to short."""
    valid = h["spread"].notna()
    d = h[valid].assign(key=by[valid].to_numpy(), traded=h.loc[valid, "pos"] != 0)
    out = d.groupby(["key", "traded"])["spread"].mean().unstack()
    out = out.rename(columns={True: "traded_mean_spread", False: "skipped_mean_spread"})
    out["traded_minus_skipped"] = out["traded_mean_spread"] - out["skipped_mean_spread"]
    return out


def model_quality(preds: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """Direction ROC-AUC and risk Spearman (predicted log-risk vs realized |spread|) per group."""
    rows = {}
    for k, g in preds.groupby(by.to_numpy()):
        auc = roc_auc_score(g["rt_above_da"], g["p_rt_above_da"]) if g["rt_above_da"].nunique() == 2 else np.nan
        rows[k] = {"hours": len(g), "direction_auc": auc,
                   "risk_spearman": spearmanr(g["pred_risk"], g["spread"].abs()).statistic}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# 7.4 Regimes (all labels known at decision time; thresholds fitted on train only)
# --------------------------------------------------------------------------- #
def regime_labels(F: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Ex-ante regime labels for ``rows``:

    * load: forecast-load regime (train percentiles), Low/Normal vs High/Extreme;
    * volatility: trailing 7-day RT volatility (window ends D-2) above/below its train median;
    * season: meteorological season of D.
    """
    vol_median = float(F.loc[F["period"] == "train", "rt_vol_7d"].median())
    load = rows["fc_load_regime"].astype(str).map({"Low": "Low/Normal load", "Normal": "Low/Normal load",
                                                   "High": "High/Extreme load", "Extreme": "High/Extreme load"})
    vol = pd.Series(np.where(rows["rt_vol_7d"] > vol_median, "High volatility", "Low volatility"), index=rows.index)
    vol = vol.where(rows["rt_vol_7d"].notna())
    return pd.DataFrame({"load": load, "volatility": vol, "season": rows["season"].astype(str)}, index=rows.index)


REGIME_ORDER = {
    "load": ["Low/Normal load", "High/Extreme load"],
    "volatility": ["Low volatility", "High volatility"],
    "season": ["Winter", "Spring", "Summer", "Fall"],
}


def regime_table(blocks: list[sel.Block], F: pd.DataFrame, signals: dict[str, tuple[str, dict]],
                 cost: float = BASE_COST_PER_MWH, n_boot: int = 2000) -> pd.DataFrame:
    labels = regime_labels(F, pd.concat([b.rows for b in blocks]))
    rows = []
    for name, (signal, params) in signals.items():
        h = hourly_frame(blocks, signal, params, cost)
        lab = labels.loc[h.index]
        for dim, levels in REGIME_ORDER.items():
            for seg in SEGMENTS:
                for lvl in levels:
                    g = h[(h["segment"] == seg) & (lab[dim] == lvl).to_numpy()]
                    if g.empty:
                        continue
                    lo, hi = per_mwh_ci(g, n_boot=n_boot)
                    rows.append({"dimension": dim, "regime": lvl, "segment": seg, "signal": name,
                                 **stats(g, with_daily=False).to_dict(), "pnl_per_mwh_ci_low": lo,
                                 "pnl_per_mwh_ci_high": hi})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 7.5 Feature-group ablation
# --------------------------------------------------------------------------- #
def ablation(F: pd.DataFrame, strategy: dict, cost: float = BASE_COST_PER_MWH,
             variants: dict[str, tuple[str, ...]] = ABLATIONS) -> pd.DataFrame:
    """Refit every model without one feature group (same hyperparameters), re-apply the frozen rules.

    All variants trade - and are scored on - the same hours: those usable with *all* features.
    (Models without a group may train on a few more rows, where only that group was missing.)
    """
    _check_no_holdout(F)
    allowed = F.index[usable(F, feature_spec().columns)]
    sig = frozen_signals(strategy)
    rows = []
    for name, excl in variants.items():
        blocks = oos_blocks(F, feature_spec(exclude_groups=excl))
        preds = predictions_frame(blocks)
        preds = preds[preds.index.isin(allowed)]
        quality = model_quality(preds, preds["segment"])
        for label in ("Primary (S4)", "Risk-filtered (S5)", "Risk-sized (S6)"):
            signal, params = sig[label]
            t = by_segment(hourly_frame(blocks, signal, params, cost, allowed=allowed))
            for seg, r in t.iterrows():
                rows.append({"variant": name, "signal": label, "segment": seg,
                             "direction_auc": quality.loc[seg, "direction_auc"],
                             "risk_spearman": quality.loc[seg, "risk_spearman"], **r.to_dict()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import warnings

    from src.config import PROJECT_ROOT, load_config

    warnings.filterwarnings("ignore", category=UserWarning)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    F = pd.read_parquet(load_config()["paths"]["processed"] / "features.parquet")
    strategy = st.load_strategy()
    blocks = oos_blocks(F)
    signals = frozen_signals(strategy)
    out = PROJECT_ROOT / "reports"
    # derived from PJM data -> git-ignored reports/*.csv
    tables = {
        "phase7_costs": cost_sensitivity(blocks, signals),
        "phase7_thresholds": threshold_sweep(blocks, strategy),
        "phase7_subperiods": subperiod_table(blocks, signals),
        "phase7_regimes": regime_table(blocks, F, signals),
        "phase7_ablation": ablation(F, strategy),
    }
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"saved reports/{name}.csv ({len(t)} rows)")
