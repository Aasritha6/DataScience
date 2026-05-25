"""
model.py
Machine learning pipeline with ensemble models and regime-specific performance.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import warnings
warnings.filterwarnings('ignore')


class RegimeAwareEnsemble:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.feature_names = None

    def _detect_regime(self, X):
        regimes = np.zeros(len(X))
        if 'vix_close' in X.columns:
            vix = X['vix_close'].values
            regimes = np.where(vix > 25, 2, regimes)
            regimes = np.where((vix >= 15) & (vix <= 25), 1, regimes)
        return regimes.astype(int)

    def fit(self, X, y, regime_aware=True):
        self.feature_names = X.columns.tolist()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

        if regime_aware:
            regimes = self._detect_regime(X)
            for regime_id in [0, 1, 2]:
                mask = regimes == regime_id
                if mask.sum() < 50:
                    continue

                X_reg = X_scaled[mask]
                y_reg = y[mask]

                self.models[regime_id] = {
                    'rf': RandomForestClassifier(
                        n_estimators=200, max_depth=10, min_samples_leaf=5,
                        class_weight='balanced_subsample', random_state=self.random_state
                    ),
                    'gb': GradientBoostingClassifier(
                        n_estimators=200, max_depth=5, learning_rate=0.05,
                        subsample=0.8, random_state=self.random_state
                    ),
                    'lr': LogisticRegression(
                        class_weight='balanced', max_iter=1000,
                        random_state=self.random_state
                    )
                }

                for name, model in self.models[regime_id].items():
                    model.fit(X_reg, y_reg)
                    print(f"  Fitted {name} for regime {regime_id} ({mask.sum()} samples)")

                self.scalers[regime_id] = scaler
        else:
            self.models['global'] = {
                'rf': RandomForestClassifier(
                    n_estimators=300, max_depth=12, min_samples_leaf=3,
                    class_weight='balanced_subsample', random_state=self.random_state
                ),
                'gb': GradientBoostingClassifier(
                    n_estimators=300, max_depth=6, learning_rate=0.05,
                    subsample=0.8, random_state=self.random_state
                ),
                'lr': LogisticRegression(
                    class_weight='balanced', max_iter=1000,
                    random_state=self.random_state
                )
            }
            for name, model in self.models['global'].items():
                model.fit(X_scaled, y)
                print(f"  Fitted global {name}")
            self.scalers['global'] = scaler

        return self

    def predict_proba(self, X, regime_aware=True):
        if regime_aware:
            regimes = self._detect_regime(X)
            probs = np.zeros(len(X))

            for regime_id in [0, 1, 2]:
                mask = regimes == regime_id
                if mask.sum() == 0:
                    continue

                if regime_id not in self.models:
                    regime_id = list(self.models.keys())[0]

                X_reg = X[mask]
                scaler = self.scalers.get(regime_id, self.scalers[list(self.scalers.keys())[0]])
                X_reg_scaled = scaler.transform(X_reg)

                regime_probs = []
                for name, model in self.models[regime_id].items():
                    regime_probs.append(model.predict_proba(X_reg_scaled)[:, 1])

                probs[mask] = np.mean(regime_probs, axis=0)
        else:
            scaler = self.scalers['global']
            X_scaled = scaler.transform(X)
            probs = []
            for name, model in self.models['global'].items():
                probs.append(model.predict_proba(X_scaled)[:, 1])
            probs = np.mean(probs, axis=0)

        return probs

    def get_feature_importance(self, regime_id='global'):
        if regime_id not in self.models:
            regime_id = list(self.models.keys())[0]

        importances = []
        for name, model in self.models[regime_id].items():
            if hasattr(model, 'feature_importances_'):
                importances.append(model.feature_importances_)

        if not importances:
            return pd.DataFrame()

        avg_imp = np.mean(importances, axis=0)

        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': avg_imp
        }).sort_values('importance', ascending=False)


class BacktestEngine:
    def __init__(self, n_splits=5):
        self.n_splits = n_splits
        self.results = []

    def run(self, df, feature_cols, target_col, model):
        print(f"\nRunning backtest ({self.n_splits}-fold time series split)...")

        X = df[feature_cols].copy()
        y = df[target_col].copy()
        dates = df['date'].copy()

        tscv = TimeSeriesSplit(n_splits=self.n_splits)

        fold_results = []
        all_predictions = []

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            print(f"\n  Fold {fold + 1}/{self.n_splits}")
            print(f"  Train: {dates.iloc[train_idx].min()} to {dates.iloc[train_idx].max()}")
            print(f"  Test:  {dates.iloc[test_idx].min()} to {dates.iloc[test_idx].max()}")

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model_fold = RegimeAwareEnsemble()
            model_fold.fit(X_train, y_train, regime_aware=True)

            y_proba = model_fold.predict_proba(X_test, regime_aware=True)
            y_pred = (y_proba > 0.5).astype(int)

            auc = roc_auc_score(y_test, y_proba)
            ap = average_precision_score(y_test, y_proba)
            f1 = f1_score(y_test, y_pred)

            test_regimes = model_fold._detect_regime(X_test)
            regime_perf = {}
            for rid in [0, 1, 2]:
                mask = test_regimes == rid
                if mask.sum() > 5:
                    regime_perf[f'regime_{rid}_auc'] = roc_auc_score(y_test[mask], y_proba[mask])
                    regime_perf[f'regime_{rid}_precision'] = (
                        y_test[mask] & (y_pred[mask] == 1)
                    ).sum() / (y_pred[mask] == 1).sum() if (y_pred[mask] == 1).sum() > 0 else 0

            fold_result = {
                'fold': fold + 1,
                'auc': auc,
                'avg_precision': ap,
                'f1': f1,
                'n_train': len(train_idx),
                'n_test': len(test_idx),
                'pos_rate': y_test.mean(),
                **regime_perf
            }
            fold_results.append(fold_result)

            pred_df = pd.DataFrame({
                'date': dates.iloc[test_idx].values,
                'actual': y_test.values,
                'predicted_proba': y_proba,
                'predicted': y_pred,
                'fold': fold + 1
            })
            all_predictions.append(pred_df)

            print(f"  AUC: {auc:.3f} | AP: {ap:.3f} | F1: {f1:.3f}")

        self.results = fold_results
        predictions_df = pd.concat(all_predictions, ignore_index=True)

        summary = {
            'mean_auc': np.mean([r['auc'] for r in fold_results]),
            'std_auc': np.std([r['auc'] for r in fold_results]),
            'mean_ap': np.mean([r['avg_precision'] for r in fold_results]),
            'mean_f1': np.mean([r['f1'] for r in fold_results]),
            'fold_results': fold_results,
            'predictions': predictions_df
        }

        print(f"\n{'='*50}")
        print("BACKTEST SUMMARY")
        print(f"{'='*50}")
        print(f"Mean AUC:        {summary['mean_auc']:.4f} (+-{summary['std_auc']:.4f})")
        print(f"Mean Avg Prec:   {summary['mean_ap']:.4f}")
        print(f"Mean F1:         {summary['mean_f1']:.4f}")

        return summary


def train_final_model(df, target_col='target_vol_spike'):
    print("\n" + "="*60)
    print("TRAINING FINAL MODEL")
    print("="*60)

    exclude = ['date', 'target_vol_spike', 'target_regime_shift', 
               'target_drawdown', 'max_driver']
    feature_cols = [c for c in df.columns if c not in exclude 
                    and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]

    print(f"Features: {len(feature_cols)}")
    print(f"Target: {target_col}")
    print(f"Samples: {len(df)}")

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    X = X.fillna(X.median())

    model = RegimeAwareEnsemble()
    backtest = BacktestEngine(n_splits=5)
    results = backtest.run(df, feature_cols, target_col, model)

    final_model = RegimeAwareEnsemble()
    final_model.fit(X, y, regime_aware=True)

    importance = final_model.get_feature_importance()
    print(f"\nTop 10 Features:")
    for _, row in importance.head(10).iterrows():
        print(f"   {row['feature']:40s} {row['importance']:.4f}")

    return {
        'model': final_model,
        'feature_cols': feature_cols,
        'target_col': target_col,
        'backtest_results': results,
        'feature_importance': importance,
        'n_features': len(feature_cols),
        'n_samples': len(df)
    }
