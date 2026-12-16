"""Walk-forward evaluation.

Each fold trains on everything before a cut-off and tests on the next year.
A gap of `horizon` days is dropped between train and test, because the last
training labels look `horizon` days ahead into the test period.

Every model is compared with a no-ML baseline: "today's 21-day vol percentile"
used directly as the risk score. Volatility clusters, so this baseline is
strong; a model is only useful if it beats it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VOL_ONLY = ["spy_vol_5d", "spy_vol_21d", "spy_vol_63d", "vol_ratio_5_63", "spy_range_vol_10d"]


def models() -> dict:
    return {
        "logistic (vol only)": (VOL_ONLY, make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))),
        "logistic (all)": (None, make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))),
        "gradient boosting (all)": (None, HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
            min_samples_leaf=40, random_state=0)),
    }


@dataclass
class Fold:
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_folds(index: pd.DatetimeIndex, first_test_year: int, horizon: int) -> list[Fold]:
    folds = []
    for year in range(first_test_year, index[-1].year + 1):
        test = index[(index.year == year)]
        if len(test) < 60:
            continue
        cut = index.get_loc(test[0])
        if cut - horizon <= 0:
            continue
        folds.append(Fold(train_end=index[cut - horizon - 1], test_start=test[0], test_end=test[-1]))
    return folds


def metrics(y: np.ndarray, score: np.ndarray, alert_rate: float = 0.2) -> dict:
    """AUC and average precision, plus a practical number: if we raise an alert
    on the top 20% riskiest days, what fraction of real spikes do we catch, and
    how often is an alert right?"""
    cutoff = np.quantile(score, 1 - alert_rate)
    alerts = score >= cutoff
    return {
        "auc": roc_auc_score(y, score),
        "avg_precision": average_precision_score(y, score),
        "base_rate": y.mean(),
        "recall@20%": (alerts & (y == 1)).sum() / max((y == 1).sum(), 1),
        "precision@20%": (alerts & (y == 1)).sum() / max(alerts.sum(), 1),
    }


def run(features: pd.DataFrame, target: pd.Series, horizon: int = 5, first_test_year: int = 2012):
    data = features.join(target).dropna()
    X, y = data.drop(columns="target"), data["target"].astype(int)
    folds = walk_forward_folds(X.index, first_test_year, horizon)

    preds = {name: pd.Series(np.nan, index=X.index) for name in ["baseline: vol percentile", *models()]}
    per_fold = []
    for fold in folds:
        tr = X.index <= fold.train_end
        te = (X.index >= fold.test_start) & (X.index <= fold.test_end)
        if y[te].nunique() < 2:
            continue
        preds["baseline: vol percentile"][te] = X.loc[te, "spy_vol_21d_pctile"]
        row = {"year": fold.test_start.year, "positives": int(y[te].sum())}
        for name, (cols, model) in models().items():
            cols = cols or list(X.columns)
            model.fit(X.loc[tr, cols], y[tr])
            p = model.predict_proba(X.loc[te, cols])[:, 1]
            preds[name][te] = p
            row[name] = roc_auc_score(y[te], p)
        row["baseline: vol percentile"] = roc_auc_score(y[te], X.loc[te, "spy_vol_21d_pctile"])
        per_fold.append(row)

    tested = preds["baseline: vol percentile"].notna()
    overall = {}
    for name, p in preds.items():
        m = metrics(y[tested].values, p[tested].values)
        m["brier"] = brier_score_loss(y[tested], p[tested]) if name != "baseline: vol percentile" else np.nan
        overall[name] = m
    return pd.DataFrame(overall).T, pd.DataFrame(per_fold), pd.DataFrame(preds)[tested], y[tested]


def importance(features: pd.DataFrame, target: pd.Series, test_from: str) -> pd.Series:
    """Permutation importance of the boosted model on the last stretch of data,
    trained only on what came before it."""
    data = features.join(target).dropna()
    X, y = data.drop(columns="target"), data["target"].astype(int)
    tr, te = X.index < pd.Timestamp(test_from), X.index >= pd.Timestamp(test_from)
    model = models()["gradient boosting (all)"][1].fit(X[tr], y[tr])
    r = permutation_importance(model, X[te], y[te], scoring="roc_auc", n_repeats=10, random_state=0)
    return pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
