# CSI500 Stock Selection Competition — Spring 2026

## Final Model

Adaptive ensemble of two XGBoost submodels (momentum/volatility/technical + mean-reversion), combined by cross-sectional rank averaging with weights proportional to each submodel's realized `best_iteration`. Portfolio holds top-50 stocks with rank-based weighting and 8% per-name cap.

See `report (3).pdf` for full methodology, results, and analysis.

---

## File Layout

```
final submission/
├── data/
│   ├── constituents.csv            # CSI500 constituents (from download_data.py)
│   ├── prices.parquet              # daily OHLCV per stock (qfq-adjusted)
│   ├── index.parquet               # CSI500 index daily bars
│   ├── earnings.parquet            # earnings data (auxiliary, not used by final model)
│   ├── earnings_q1_2026.parquet    # Q1 2026 earnings snapshot (auxiliary)
│   ├── cointegrated_pairs.parquet  # Phase 1 cointegration output (abandoned)
│   └── pair_candidates.parquet     # Phase 1 pair candidates (abandoned)
├── report (3).pdf                  # Final report (11 pages)
├── baseline_xgboost.py             # Official baseline (from competition repo)
├── features.py                     # Official baseline features (from competition repo)
├── ensemble_model.py               # EnsembleModel class (final model logic)
├── test_adaptive.py                # 41-window walk-forward self-test
└── investigate_drawdown.py         # Forensic decomposition of 2025-09-30 window
```

---

## File Purpose

| File | Purpose |
|------|---------|
| `report (3).pdf` | Final 11-page report covering Factors, Models, Results, Analysis |
| `ensemble_model.py` | Reusable `EnsembleModel` class with adaptive weighting, configurable top-K and weighting scheme. Used to produce the submitted portfolio. |
| `test_adaptive.py` | Self-test script — 41 non-overlapping 5-day sub-windows, walk-forward, point-in-time retraining. Produces the primary results reported in Section 3 of the report. |
| `investigate_drawdown.py` | Forensic decomposition of the 2025-09-30 drawdown window (per-stock attribution, composition diff vs baseline, sector exposure). Generates analysis used in Section 4 of the report. |
| `baseline_xgboost.py` | Official baseline from competition repo. Used unmodified for apples-to-apples comparison in self-test. |
| `features.py` | Feature module from competition repo. Used by `baseline_xgboost.py` only. |
| `data/` | Daily prices, index, and constituents downloaded via `download_data.py` |

---

## How to Reproduce

### 1. Install dependencies (Python 3.10+)

```bash
pip install numpy pandas xgboost scipy scikit-learn matplotlib tqdm pyarrow akshare
```

### 2. Refresh data (if needed)

```bash
python download_data.py --update --end 20260510
```

The submission was produced with data through `--end 20260510`.

### 3. Generate the submission portfolio

The final model uses `ensemble_model.py` with the following configuration:

```python
from ensemble_model import EnsembleModel, load_data_and_panel

data = load_data_and_panel()
model = EnsembleModel(
    weighting="adaptive",
    top_k=50,
    use_rank_weighting=True,
    name_cap=0.08,
)
model.train(data["panel"], train_end=<latest_available_date>, trading_dates=data["trading_dates"])
scores = model.predict(data["panel"], predict_date=<latest_available_date>)
portfolio = model.build_portfolio(scores)
```

The output CSV has columns `stock_code, weight` with 50 stocks, all positive weights summing to 1.0.

### 4. Reproduce the self-test results

```bash
python test_adaptive.py
```

Produces:
- `test_extended_results.txt` — full text summary with per-window metrics, regime breakdown, statistical tests
- `test_extended_metrics.csv` — per-window raw data
- `test_extended_comparison.png`, `test_extended_cumulative.png`, `test_extended_weights.png`, `test_extended_regimes.png`

Runtime: ~30–60 minutes.

### 5. Reproduce the drawdown forensic analysis

```bash
python investigate_drawdown.py
```

Produces `drawdown_investigation.txt`, `drawdown_attribution.png`, `drawdown_compare.png`. Runtime ~3–5 minutes.

---

## Random Seed and Versions

- Random seed: 42 (XGBoost, NumPy)
- XGBoost version: tested on `xgboost==2.1.0`
- Determinism: with `n_jobs=-1` (default), there may be ~1e-6 numerical drift across runs; rank ordering of portfolio picks is stable.
