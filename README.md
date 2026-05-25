# Project SYNAPSE

## Semantic Drift Detection in Financial Markets

**A cross-domain early warning system that detects when the *meaning* of financial language shifts — a leading indicator of market volatility regime changes.**

---

## The Core Insight

Traditional quantitative finance models the *prices*. We model the *language that precedes the prices*.

Project SYNAPSE fuses three distinct signal layers:

1. **Market Microstructure** — Technical indicators, cross-asset correlations, volatility regimes
2. **Topological Geometry** — Manifold learning on market states, network topology of asset relationships, persistence homology
3. **Semantic Drift** — How the *meaning* of financial narratives changes before crises (simulated with realistic NLP)

The hypothesis: **semantic drift in financial discourse is a leading indicator of volatility regime changes**, detectable 5-21 days before realized volatility spikes.

---

## Architecture

```
project-synapse/
├── data/
│   ├── raw/              # Real market data (SPY, VIX, GLD, TLT, DXY, CPER, USO)
│   ├── processed/        # Feature matrices, predictions, backtest results
│   └── synthetic/        # Simulated narrative corpora
├── src/
│   ├── data_pipeline.py           # Multi-asset ingestion & 127 technical features
│   ├── topological_analysis.py    # Isomap manifolds, network graphs, persistence
│   ├── semantic_drift.py          # NLP simulation & semantic drift metrics
│   ├── model.py                   # Regime-aware ensemble (RF + GB + LR)
│   ├── visualizations.py          # Publication-quality figures
│   └── main.py                    # End-to-end pipeline runner
├── notebooks/            # Jupyter notebooks for exploration
├── models/               # Serialized model artifacts
├── reports/
│   └── figures/          # 6 publication-quality visualizations
├── app/                  # Streamlit dashboard (future)
├── requirements.txt
└── README.md
```

---

## Key Features

### 1. Topological Market Analysis
- **Isomap embedding** of 155-dimensional market state vectors into 3D manifold
- **Boundary detection** — identifies when market enters unexplored regions of state space
- **Persistence homology** — tracks topological stability of market structure over time
- **Cross-asset network** — dynamic correlation networks with clustering, density, eigenvalue dispersion
- **Information flow** — Granger-causality-style driver detection across asset classes

### 2. Semantic Drift Detection
- Simulates realistic financial narratives (calm/stress/recovery regimes)
- **TF-IDF + SVD** baseline embedding
- Tracks 8 semantic dimensions: uncertainty, fear, optimism, caution, urgency, complexity, institutional, structural
- Measures: drift score, narrative coherence, lexical diversity, complexity index

### 3. Regime-Aware Ensemble Model
- Separate Random Forest, Gradient Boosting, and Logistic Regression models per volatility regime
- **Time-series cross-validation** (5-fold walk-forward)
- Class-balanced training for rare crisis events

---

## Performance

| Metric | Value |
|--------|-------|
| Mean AUC | **0.917** (±0.048) |
| Mean Average Precision | **0.596** |
| Mean F1 | **0.202** |

*Note: F1 is conservative due to class imbalance (13% positive rate). AUC is the primary metric.*

### Top Predictive Features
1. `spy_close_vol_5d` — 5-day realized volatility (33.3% importance)
2. `spy_close_vol_10d` — 10-day realized volatility (3.7%)
3. `spy_drawdown` — Current drawdown from peak (3.1%)
4. `spy_close_mom_63d` — 63-day momentum (2.8%)
5. `vix_close_vol_5d` — VIX volatility-of-volatility (2.8%)
6. `manifold_y` — Topological manifold coordinate (1.7%)

---

## Visualizations

1. **Market Overview** — Multi-asset price action with regime coloring
2. **Manifold Projection** — 3D Isomap embedding colored by VIX and crisis targets
3. **Network Topology** — Cross-asset correlation network metrics over time
4. **Semantic Drift** — Narrative drift scores and word density evolution
5. **Model Performance** — Prediction timeline, calibration plot, feature importance
6. **Early Warning Dashboard** — Composite multi-layer risk signals with SPY overlay

---

## Installation

```bash
git clone https://github.com/yourusername/project-synapse.git
cd project-synapse
pip install -r requirements.txt
```

## Usage

### Run Full Pipeline
```bash
python src/main.py --target target_vol_spike
```

### Individual Components
```python
from src.data_pipeline import build_master_dataset
from src.topological_analysis import extract_topological_features
from src.semantic_drift import add_semantic_features
from src.model import train_final_model

# 1. Load & engineer features
df = build_master_dataset("data/raw", "data/processed/master.csv")

# 2. Add topological features
df = extract_topological_features(df)

# 3. Add semantic drift features
df = add_semantic_features(df)

# 4. Train model
artifacts = train_final_model(df, target_col='target_vol_spike')
```

---

## Data Sources

- **Yahoo Finance** — SPY, VIXY, GLD, TLT, UUP, CPER, USO (2 years daily OHLCV)
- **Simulated NLP** — Financial narrative corpus (production: replace with real news/social media feeds)

---

## Research Applications

This project demonstrates several novel techniques:

1. **Topological Data Analysis (TDA)** for financial regime detection
2. **Cross-domain fusion** of market microstructure + network science + NLP
3. **Regime-aware machine learning** with time-series validation
4. **Semantic drift as a financial signal** — a genuinely unexplored research direction

**Potential publication titles:**
- *"Topological Signatures of Market Instability: A Persistent Homology Approach"*
- *"Semantic Drift in Financial Narratives as a Leading Indicator of Volatility Regime Changes"*
- *"The Language of Crisis: NLP-Based Early Warning Systems for Market Stress"*

---

## Future Work

- [ ] Replace simulated NLP with real news/social media feeds (Twitter/X, Reddit, Bloomberg)
- [ ] Add transformer-based embeddings (BERT, FinBERT) for semantic analysis
- [ ] Implement real-time streaming pipeline with Kafka
- [ ] Build interactive Streamlit dashboard
- [ ] Add options market data (skew, term structure)
- [ ] Expand to crypto and FX markets
- [ ] Publish research paper

---

## License

MIT License — free for research and commercial use.

---

## Citation

```bibtex
@software{synapse2026,
  title={Project SYNAPSE: Semantic Drift Detection in Financial Markets},
  author={Data Science Research Lab},
  year={2026},
  url={https://github.com/yourusername/project-synapse}
}
```

---

**Built with:** Python, pandas, scikit-learn, matplotlib, numpy, scipy
