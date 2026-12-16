"""Run the whole study and write results to reports/.

    python -m synapse            # uses data/raw/prices.csv
    python -m synapse --refresh  # re-download prices first
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from synapse import data, evaluate  # noqa: E402
from synapse.features import build_features, build_target, realized_vol  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
REPORTS = Path(__file__).resolve().parent.parent / "reports"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})


def leaky_target(prices: pd.DataFrame, horizon: int = 5, pct: float = 0.8) -> pd.Series:
    """The original project's target, kept only to show how much it inflated the score."""
    rets = prices["spy"].pct_change()
    fwd = rets.shift(-1).rolling(horizon).std() * np.sqrt(252)
    hist = rets.rolling(horizon).std() * np.sqrt(252)
    return (fwd > hist.quantile(pct)).astype(float).where(fwd.notna()).rename("target")


def main(refresh: bool = False) -> None:
    prices = data.load(refresh)
    feats = build_features(prices)
    target = build_target(prices)
    print(f"{prices.index[0].date()} to {prices.index[-1].date()}, {len(prices)} days, "
          f"{feats.shape[1]} features, spike rate {target.mean():.1%}")

    overall, per_year, preds, y = evaluate.run(feats, target)
    leaky_overall, *_ = evaluate.run(feats, leaky_target(prices))
    imp = evaluate.importance(feats, target, test_from="2020-01-01")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    fmt = overall.round(3)
    print("\nWalk-forward results, correct target:\n", fmt.to_string())
    print("\nSame models, original (leaky) target:\n", leaky_overall[["auc", "avg_precision"]].round(3).to_string())
    print("\nAUC by test year:\n", per_year.round(3).to_string(index=False))
    print("\nTop permutation importances (2020+):\n", imp.head(10).round(4).to_string())

    (REPORTS / "results.json").write_text(json.dumps({
        "period": [str(prices.index[0].date()), str(prices.index[-1].date())],
        "test_days": int(len(y)),
        "spike_rate": round(float(y.mean()), 4),
        "overall": fmt.astype(object).where(fmt.notna(), None).to_dict(orient="index"),
        "leaky_target_auc": leaky_overall["auc"].round(3).to_dict(),
        "per_year_auc": per_year.round(3).to_dict(orient="records"),
        "importance_top10": imp.head(10).round(4).to_dict(),
    }, indent=2))

    # 1. risk score vs what happened, last three years
    best = overall["auc"].drop("baseline: vol percentile").idxmax()
    recent = preds.index >= preds.index[-1] - pd.DateOffset(years=3)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(prices["spy"][preds.index[recent]], color="#33415c", lw=1)
    spikes = y[recent][y[recent] == 1].index
    a1.scatter(spikes, prices["spy"][spikes], s=6, color="#b4433a", label="next 5 days were a vol spike", zorder=3)
    a1.set_ylabel("SPY")
    a1.legend(loc="upper left", frameon=False)
    a2.plot(preds[best][recent], color="#1f7a4d", lw=1, label=best)
    a2.plot(preds["baseline: vol percentile"][recent], color="#999", lw=0.8, label="baseline")
    a2.set_ylabel("risk score")
    a2.legend(loc="upper left", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "risk_vs_spikes.png")

    # 2. AUC per year, model vs baseline
    fig, ax = plt.subplots(figsize=(10, 3))
    for name, color in ((best, "#1f7a4d"), ("baseline: vol percentile", "#999")):
        ax.plot(per_year["year"], per_year[name], marker="o", ms=3, color=color, label=name)
    ax.axhline(0.5, color="#ccc", lw=0.8)
    ax.set_ylabel("AUC")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "auc_by_year.png")

    # 3. importance
    fig, ax = plt.subplots(figsize=(6, 3.6))
    imp.head(12)[::-1].plot.barh(ax=ax, color="#33415c")
    ax.set_xlabel("drop in AUC when shuffled")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "importance.png")

    # 4. why the old target was wrong: overlap with the current 5-day vol
    rets = np.log(prices["spy"]).diff()
    cur = realized_vol(rets, 5)
    true_fwd = cur.shift(-5)
    leaky_fwd = rets.shift(-1).rolling(5).std() * np.sqrt(252)
    c_true, c_leaky = cur.corr(true_fwd), cur.corr(leaky_fwd)
    print(f"\ncorr(current 5d vol, forward vol): correct target {c_true:.2f}, original target {c_leaky:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args().refresh)
