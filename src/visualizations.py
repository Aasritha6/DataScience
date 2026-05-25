"""
visualizations.py
Publication-quality visualizations for Project SYNAPSE.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 9
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 9


class SynapseVisualizer:
    def __init__(self, output_dir="reports/figures"):
        from pathlib import Path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_market_overview(self, df):
        fig = plt.figure(figsize=(14, 10))
        gs = GridSpec(4, 1, height_ratios=[2, 1, 1, 1], hspace=0.08)

        dates = pd.to_datetime(df['date'])

        ax1 = fig.add_subplot(gs[0])
        ax1.plot(dates, df['spy_close'], color='#1f77b4', linewidth=0.8, label='SPY')
        ax1.fill_between(dates, df['spy_close'].min()*0.98, df['spy_close'].max()*1.02,
                         where=df['vix_close'] > 25, alpha=0.15, color='red', label='High Vol Regime')
        ax1.set_ylabel('SPY Price ($)')
        ax1.set_title('Project SYNAPSE: Market Overview & Regime Detection', fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.set_xlim(dates.min(), dates.max())

        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax2.plot(dates, df['vix_close'], color='#ff7f0e', linewidth=0.8)
        ax2.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='VIX=20')
        ax2.axhline(y=15, color='green', linestyle='--', alpha=0.5, label='VIX=15')
        ax2.fill_between(dates, 0, 50, where=df['vix_close'] > 20, alpha=0.1, color='red')
        ax2.set_ylabel('VIX')
        ax2.legend(loc='upper left')

        ax3 = fig.add_subplot(gs[2], sharex=ax1)
        ax3.plot(dates, df['gold_copper_ratio_z'], color='#2ca02c', linewidth=0.8, label='Gold/Copper Z-score')
        ax3.plot(dates, df['spy_tlt_ratio_z'], color='#d62728', linewidth=0.8, label='SPY/TLT Z-score')
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax3.axhline(y=2, color='red', linestyle='--', alpha=0.3)
        ax3.axhline(y=-2, color='green', linestyle='--', alpha=0.3)
        ax3.set_ylabel('Z-Score')
        ax3.legend(loc='upper left')

        ax4 = fig.add_subplot(gs[3], sharex=ax1)
        ax4.fill_between(dates, 0, 1, where=df['target_vol_spike'] == 1, 
                         alpha=0.3, color='red', label='Vol Spike Target')
        ax4.fill_between(dates, 0, 0.7, where=df['target_regime_shift'] == 1,
                         alpha=0.3, color='orange', label='Regime Shift Target')
        ax4.fill_between(dates, 0, 0.4, where=df['target_drawdown'] == 1,
                         alpha=0.3, color='purple', label='Drawdown Target')
        ax4.set_ylabel('Target Events')
        ax4.set_xlabel('Date')
        ax4.legend(loc='upper left')
        ax4.set_ylim(0, 1.2)

        plt.setp(ax1.get_xticklabels(), visible=False)
        plt.setp(ax2.get_xticklabels(), visible=False)
        plt.setp(ax3.get_xticklabels(), visible=False)

        path = self.output_dir / "01_market_overview.png"
        plt.savefig(path, bbox_inches='tight', facecolor='white')
        plt.close()
        return str(path)

    def plot_manifold_projection(self, df):
        fig = plt.figure(figsize=(14, 6))

        ax1 = fig.add_subplot(121)
        scatter = ax1.scatter(df['manifold_x'], df['manifold_y'],
                             c=df['vix_close'], cmap='RdYlGn_r',
                             s=10, alpha=0.6, edgecolors='none')
        plt.colorbar(scatter, ax=ax1, label='VIX Level')
        ax1.set_xlabel('Manifold Dimension 1')
        ax1.set_ylabel('Manifold Dimension 2')
        ax1.set_title('Market State Manifold (colored by VIX)')

        ax2 = fig.add_subplot(122)
        normal = df[df['target_vol_spike'] == 0]
        crisis = df[df['target_vol_spike'] == 1]

        ax2.scatter(normal['manifold_x'], normal['manifold_z'],
                   c='lightblue', s=8, alpha=0.4, label='Normal', edgecolors='none')
        ax2.scatter(crisis['manifold_x'], crisis['manifold_z'],
                   c='red', s=20, alpha=0.8, label='Crisis (Target=1)', edgecolors='none')
        ax2.set_xlabel('Manifold Dimension 1')
        ax2.set_ylabel('Manifold Dimension 3')
        ax2.set_title('Crisis States in Manifold Space')
        ax2.legend()

        path = self.output_dir / "02_manifold_projection.png"
        plt.savefig(path, bbox_inches='tight', facecolor='white')
        plt.close()
        return str(path)

    def plot_network_topology(self, df):
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        dates = pd.to_datetime(df['date'])

        axes[0].plot(dates, df['network_density'], color='#1f77b4', linewidth=0.8)
        axes[0].fill_between(dates, 0, 1, where=df['target_vol_spike'] == 1,
                            alpha=0.2, color='red')
        axes[0].set_ylabel('Network Density')
        axes[0].set_title('Cross-Asset Network Topology Over Time')
        axes[0].set_ylim(0, 1)

        axes[1].plot(dates, df['avg_clustering'], color='#ff7f0e', linewidth=0.8)
        axes[1].fill_between(dates, 0, 1, where=df['target_vol_spike'] == 1,
                            alpha=0.2, color='red')
        axes[1].set_ylabel('Avg Clustering')
        axes[1].set_ylim(0, 1)

        axes[2].plot(dates, df['eigenvalue_dispersion'], color='#d62728', linewidth=0.8)
        axes[2].fill_between(dates, df['eigenvalue_dispersion'].min(), 
                            df['eigenvalue_dispersion'].max(),
                            where=df['target_vol_spike'] == 1,
                            alpha=0.2, color='red')
        axes[2].set_ylabel('Eigenvalue Dispersion')
        axes[2].set_xlabel('Date')

        path = self.output_dir / "03_network_topology.png"
        plt.savefig(path, bbox_inches='tight', facecolor='white')
        plt.close()
        return str(path)

    def plot_semantic_drift(self, df):
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        dates = pd.to_datetime(df['date'])

        axes[0].plot(dates, df['semantic_drift_score'], color='#9467bd', linewidth=0.8)
        axes[0].fill_between(dates, 0, df['semantic_drift_score'].max(),
                            where=df['target_vol_spike'] == 1,
                            alpha=0.2, color='red')
        axes[0].set_ylabel('Semantic Drift Score')
        axes[0].set_title('Financial Narrative Semantic Drift Detection')

        axes[1].plot(dates, df['uncertainty_density'], color='#e377c2', 
                    linewidth=0.8, label='Uncertainty')
        axes[1].plot(dates, df['fear_density'], color='#d62728',
                    linewidth=0.8, label='Fear')
        axes[1].fill_between(dates, 0, df[['uncertainty_density', 'fear_density']].max().max(),
                            where=df['target_vol_spike'] == 1,
                            alpha=0.2, color='red')
        axes[1].set_ylabel('Word Density')
        axes[1].legend()

        axes[2].plot(dates, df['narrative_coherence'], color='#2ca02c', linewidth=0.8)
        axes[2].fill_between(dates, 0, 1,
                            where=df['target_vol_spike'] == 1,
                            alpha=0.2, color='red')
        axes[2].set_ylabel('Narrative Coherence')
        axes[2].set_xlabel('Date')
        axes[2].set_ylim(0, 1)

        path = self.output_dir / "04_semantic_drift.png"
        plt.savefig(path, bbox_inches='tight', facecolor='white')
        plt.close()
        return str(path)

    def plot_model_performance(self, predictions_df, feature_importance):
        fig = plt.figure(figsize=(14, 10))
        gs = GridSpec(2, 2, height_ratios=[1, 1], hspace=0.3, wspace=0.3)

        dates = pd.to_datetime(predictions_df['date'])

        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(dates, predictions_df['actual'], 'o', color='red', 
                markersize=2, alpha=0.5, label='Actual Crisis')
        ax1.plot(dates, predictions_df['predicted_proba'], color='#1f77b4',
                linewidth=0.8, label='Predicted Probability')
        ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.5)
        ax1.fill_between(dates, 0, 1, where=predictions_df['actual'] == 1,
                        alpha=0.1, color='red')
        ax1.set_ylabel('Probability')
        ax1.set_title('Model Predictions vs Actual Crisis Events')
        ax1.legend()
        ax1.set_ylim(0, 1)

        ax2 = fig.add_subplot(gs[1, 0])
        bins = np.linspace(0, 1, 11)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_rates = []
        for i in range(len(bins) - 1):
            mask = (predictions_df['predicted_proba'] >= bins[i]) & \
                   (predictions_df['predicted_proba'] < bins[i+1])
            if mask.sum() > 0:
                bin_rates.append(predictions_df.loc[mask, 'actual'].mean())
            else:
                bin_rates.append(0)

        ax2.bar(bin_centers, bin_rates, width=0.08, color='#1f77b4', alpha=0.7, edgecolor='black')
        ax2.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax2.set_xlabel('Predicted Probability Bin')
        ax2.set_ylabel('Actual Positive Rate')
        ax2.set_title('Calibration Plot')
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)

        ax3 = fig.add_subplot(gs[1, 1])
        top_feats = feature_importance.head(15)
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top_feats)))[::-1]
        ax3.barh(range(len(top_feats)), top_feats['importance'].values, color=colors)
        ax3.set_yticks(range(len(top_feats)))
        ax3.set_yticklabels(top_feats['feature'].values, fontsize=7)
        ax3.set_xlabel('Importance')
        ax3.set_title('Top 15 Feature Importances')
        ax3.invert_yaxis()

        path = self.output_dir / "05_model_performance.png"
        plt.savefig(path, bbox_inches='tight', facecolor='white')
        plt.close()
        return str(path)

    def plot_early_warning_dashboard(self, df, predictions_df):
        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(5, 1, height_ratios=[2, 1, 1, 1, 1], hspace=0.08)

        dates = pd.to_datetime(df['date'])

        # Use predictions already merged in df if available
        if 'predicted_proba' in df.columns:
            pred_proba = df['predicted_proba'].fillna(0)
            pred_actual = df['actual'].fillna(0)
        else:
            pred_aligned = pd.merge(
                df[['date']], predictions_df[['date', 'predicted_proba', 'actual']],
                on='date', how='left'
            )
            pred_proba = pred_aligned['predicted_proba'].fillna(0)
            pred_actual = pred_aligned['actual'].fillna(0)

        ax1 = fig.add_subplot(gs[0])
        ax1_twin = ax1.twinx()

        ax1.plot(dates, df['spy_close'], color='#1f77b4', linewidth=0.8, label='SPY')
        ax1_twin.fill_between(dates, 0, 1, 
                             where=pred_proba > 0.5,
                             alpha=0.15, color='orange', label='High Risk Alert')
        ax1_twin.plot(dates, pred_proba,
                     color='#ff7f0e', linewidth=0.8, alpha=0.7, label='Crisis Probability')
        ax1_twin.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)

        ax1.set_ylabel('SPY Price ($)', color='#1f77b4')
        ax1_twin.set_ylabel('Crisis Probability', color='#ff7f0e')
        ax1.set_title('Project SYNAPSE: Real-Time Early Warning Dashboard', 
                     fontweight='bold', fontsize=13)
        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')

        ax2 = fig.add_subplot(gs[1], sharex=ax1)

        def norm(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-8)

        ax2.plot(dates, norm(df['boundary_score']), color='#9467bd', 
                linewidth=0.8, label='Manifold Boundary', alpha=0.8)
        ax2.plot(dates, norm(df['semantic_drift_score']), color='#2ca02c',
                linewidth=0.8, label='Semantic Drift', alpha=0.8)
        ax2.plot(dates, norm(df['eigenvalue_dispersion']), color='#d62728',
                linewidth=0.8, label='Network Instability', alpha=0.8)
        ax2.plot(dates, norm(df['corr_regime_shift']), color='#ff7f0e',
                linewidth=0.8, label='Correlation Regime Shift', alpha=0.8)

        ax2.set_ylabel('Normalized Signal')
        ax2.set_title('Composite Early Warning Signals')
        ax2.legend(loc='upper left', ncol=2, fontsize=8)
        ax2.set_ylim(0, 1.1)

        ax3 = fig.add_subplot(gs[2], sharex=ax1)
        ax3.plot(dates, df['birth_death_ratio'].fillna(method='ffill'), 
                color='#8c564b', linewidth=0.8)
        ax3.fill_between(dates, 0, 5, where=df['target_vol_spike'] == 1,
                        alpha=0.2, color='red')
        ax3.set_ylabel('Persistence Ratio')
        ax3.set_title('Topological Persistence (Market Structure Stability)')

        ax4 = fig.add_subplot(gs[3], sharex=ax1)
        ax4.plot(dates, df['driver_concentration'].fillna(method='ffill'),
                color='#e377c2', linewidth=0.8)
        ax4.fill_between(dates, 0, 1, where=df['target_vol_spike'] == 1,
                        alpha=0.2, color='red')
        ax4.set_ylabel('Concentration')
        ax4.set_title('Information Flow Concentration (Single Asset Dominance)')

        ax5 = fig.add_subplot(gs[4], sharex=ax1)
        risk_signals = pd.DataFrame({
            'Manifold': norm(df['boundary_score']),
            'Semantic': norm(df['semantic_drift_score']),
            'Network': norm(df['eigenvalue_dispersion']),
            'Correlation': norm(df['corr_regime_shift']),
            'Persistence': norm(df['birth_death_ratio'].fillna(0)),
        })

        im = ax5.imshow(risk_signals.T.values, aspect='auto', cmap='RdYlGn_r',
                       vmin=0, vmax=1, extent=[mdates.date2num(dates.min()),
                                                mdates.date2num(dates.max()),
                                                0, 5])
        ax5.set_yticks(range(5))
        ax5.set_yticklabels(risk_signals.columns, fontsize=8)
        ax5.set_ylabel('Signal Layer')
        ax5.set_xlabel('Date')
        ax5.set_title('Multi-Layer Risk Heatmap')
        plt.colorbar(im, ax=ax5, label='Risk Level', pad=0.01)

        plt.setp(ax1.get_xticklabels(), visible=False)
        plt.setp(ax2.get_xticklabels(), visible=False)
        plt.setp(ax3.get_xticklabels(), visible=False)
        plt.setp(ax4.get_xticklabels(), visible=False)

        path = self.output_dir / "06_early_warning_dashboard.png"
        plt.savefig(path, bbox_inches='tight', facecolor='white')
        plt.close()
        return str(path)

    def generate_all(self, df, predictions_df=None, feature_importance=None):
        paths = []

        print("\nGenerating visualizations...")
        paths.append(self.plot_market_overview(df))
        print("  Market Overview")

        paths.append(self.plot_manifold_projection(df))
        print("  Manifold Projection")

        paths.append(self.plot_network_topology(df))
        print("  Network Topology")

        paths.append(self.plot_semantic_drift(df))
        print("  Semantic Drift")

        if predictions_df is not None and feature_importance is not None:
            paths.append(self.plot_model_performance(predictions_df, feature_importance))
            print("  Model Performance")

            paths.append(self.plot_early_warning_dashboard(df, predictions_df))
            print("  Early Warning Dashboard")

        print(f"\nAll figures saved to: {self.output_dir}")
        return paths
