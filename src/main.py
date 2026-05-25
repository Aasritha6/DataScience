"""
main.py
End-to-end pipeline runner for Project SYNAPSE.
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from data_pipeline import build_master_dataset
from topological_analysis import extract_topological_features
from semantic_drift import add_semantic_features
from model import train_final_model
from visualizations import SynapseVisualizer


def run_pipeline(raw_dir="data/raw",
                 output_dir="data/processed",
                 model_target="target_vol_spike"):
    """
    Run the complete SYNAPSE pipeline:
    1. Load & feature engineer market data
    2. Extract topological features
    3. Extract semantic drift features
    4. Train models
    5. Generate visualizations
    """
    print("=" * 70)
    print("PROJECT SYNAPSE: Semantic Drift Crisis Detection System")
    print("=" * 70)

    # Step 1: Data Pipeline
    print("\n" + "-" * 70)
    print("STEP 1: Data Ingestion & Feature Engineering")
    print("-" * 70)
    master_path = Path(output_dir) / "master_features.csv"
    df = build_master_dataset(raw_dir=raw_dir, output_path=str(master_path))

    # Step 2: Topological Analysis
    print("\n" + "-" * 70)
    print("STEP 2: Topological & Network Analysis")
    print("-" * 70)
    df = extract_topological_features(df)
    topo_path = Path(output_dir) / "master_with_topology.csv"
    df.to_csv(topo_path, index=False)
    print(f"Saved: {topo_path}")

    # Step 3: Semantic Drift
    print("\n" + "-" * 70)
    print("STEP 3: Semantic Drift Detection")
    print("-" * 70)
    df = add_semantic_features(df)
    complete_path = Path(output_dir) / "master_complete.csv"
    df.to_csv(complete_path, index=False)
    print(f"Saved: {complete_path}")

    # Step 4: Model Training
    print("\n" + "-" * 70)
    print("STEP 4: Model Training & Backtesting")
    print("-" * 70)
    artifacts = train_final_model(df, target_col=model_target)

    # Save artifacts
    artifacts['backtest_results']['predictions'].to_csv(
        Path(output_dir) / "backtest_predictions.csv", index=False
    )
    artifacts['feature_importance'].to_csv(
        Path(output_dir) / "feature_importance.csv", index=False
    )

    # Step 5: Visualizations
    print("\n" + "-" * 70)
    print("STEP 5: Visualization Generation")
    print("-" * 70)
    viz = SynapseVisualizer()
    pred_df = artifacts['backtest_results']['predictions']
    feat_imp = artifacts['feature_importance']
    viz.generate_all(df, pred_df, feat_imp)

    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"   Features:       {complete_path}")
    print(f"   Predictions:    {output_dir}/backtest_predictions.csv")
    print(f"   Importance:     {output_dir}/feature_importance.csv")
    print(f"   Figures:        reports/figures/")
    print(f"\nPerformance:")
    print(f"   Mean AUC:       {artifacts['backtest_results']['mean_auc']:.4f}")
    print(f"   Mean Avg Prec:  {artifacts['backtest_results']['mean_ap']:.4f}")
    print(f"   Mean F1:        {artifacts['backtest_results']['mean_f1']:.4f}")
    print(f"\nTop 3 Features:")
    for _, row in artifacts['feature_importance'].head(3).iterrows():
        print(f"   {row['feature']:35s} {row['importance']:.4f}")

    return artifacts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project SYNAPSE Pipeline")
    parser.add_argument("--target", default="target_vol_spike",
                       choices=["target_vol_spike", "target_regime_shift", "target_drawdown"],
                       help="Prediction target")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw data directory")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory")

    args = parser.parse_args()
    run_pipeline(args.raw_dir, args.output_dir, args.target)
