# SYNAPSE: early warning for S&P 500 volatility spikes

Can market data available today tell us that the next week will be unusually volatile?
This project predicts whether SPY's realized volatility over the next 5 trading days will
be above the 80th percentile of everything seen so far, using 29 features from SPY, VIX,
treasuries, gold, the dollar and oil (2008 to today, about 4,700 trading days).

The honest answer: yes, somewhat, but most of the signal is "volatility clusters", and a
model has to be compared against that to mean anything.

## Results

Walk-forward evaluation, one test year at a time from 2012 to 2026 (2012, 2013 and 2017
had no spikes under this definition, so they're skipped), about 3,000 test days, 14.8% of
them spikes. Each model is trained only on data before its test year.

| model | AUC | avg. precision | catches (top 20% alerts) | alert precision |
|-------|----:|---------------:|-------------------------:|----------------:|
| baseline: today's 21-day vol percentile, no ML | 0.783 | 0.467 | 58.7% | 43.4% |
| logistic regression, volatility features only | 0.795 | 0.474 | 58.9% | 43.6% |
| logistic regression, all features | **0.813** | 0.438 | 53.3% | 39.4% |
| gradient boosting, all features | 0.778 | 0.384 | 49.9% | 36.9% |

- The baseline is strong. "Volatile now, volatile soon" gets an AUC of 0.78 with no model.
- Adding VIX, trend, drawdown and cross-asset features lifts ranking (AUC +0.03) but not
  precision; the regularised linear model does better than gradient boosting here, which
  overfits a problem with only a few hundred positive days per decade.
- Year to year it varies a lot (`reports/figures/auc_by_year.png`): the best model scores
  0.85-0.87 in 2015, 2018 and 2025, but 0.53 in 2020, when the COVID crash came out of a
  calm market, and 0.67 in 2024.
- The most useful single input is where VIX sits relative to its own history
  (permutation importance, 2020 onward).

![risk score against actual spikes](reports/figures/risk_vs_spikes.png)

## The bug this version fixes

An earlier version of this project reported **AUC 0.917**. That number came from a
mistake in the target:

```python
future_vol = returns.shift(-1).rolling(5).std()   # what it did
```

`shift(-1)` moves returns back by one day, and `rolling(5)` then looks at the *previous*
five values, so the "future" window is four past returns plus one future return. The
target was mostly today's 5-day volatility relabelled, which is why `spy_vol_5d` was the
top feature at 33% importance. The correct forward window is:

```python
future_vol = realized_vol(returns, 5).shift(-5)    # returns t+1 .. t+5
```

The correlation between current 5-day vol and the "future" vol drops from 0.92 to 0.66
with the fix. Running the same models on the old target still gives AUC ≈ 0.96, so the
headline number measured the bug, not the model. The spike threshold also used the
full-sample 80th percentile, which leaks the future; it now uses an expanding window.

The earlier version also had a "semantic drift" layer built from simulated headlines that
were generated from the same day's VIX, so it could only repeat information already in
the market data. It's been removed rather than presented as a finding.

## Guarding against leakage

`tests/test_no_leakage.py` checks the things that went wrong before:

- truncating the price history doesn't change any feature value already computed
  (features only use the past);
- changing prices more than 5 days after *t* doesn't change the label at *t*, and changing
  one inside the window does (the target really is the next 5 days, nothing else);
- the spike threshold at *t* doesn't depend on later data;
- there's a 5-day gap between each training set and its test year, because the last
  training labels look 5 days ahead.

## Features (`synapse/features.py`)

- **SPY volatility:** realized vol over 5/10/21/63 days, short/long ratio, Parkinson
  (high-low) vol, where 21-day vol ranks historically.
- **SPY trend:** 5/21/63-day returns, drawdown from the 1-year high, RSI, distance from
  the 50-day average.
- **VIX:** level, historical percentile, 5-day change, VIX minus realized vol (the
  premium options traders are charging).
- **Cross-asset:** 21-day return and vol of TLT, GLD, UUP, USO; rolling SPY-TLT and
  SPY-gold correlation; the *absorption ratio* (share of variance in the first principal
  component of the five assets' returns, Kritzman et al. 2011), which rises when
  everything starts moving together.

## Run

```bash
pip install -r requirements.txt
python -m synapse            # uses data/raw/prices.csv, writes reports/
python -m synapse --refresh  # re-download prices from Yahoo Finance first
pytest -q
```

Prices are saved in `data/raw/prices.csv` so results are reproducible without a download.
`reports/results.json` has every number above, including per-year AUCs.

## Layout

```
synapse/
  data.py       download + cache prices
  features.py   features and the forward target
  evaluate.py   walk-forward folds, models, baseline, metrics, importance
  __main__.py   runs everything, writes reports/
tests/          leakage tests
reports/        results.json and figures
```
