"""
================================================================================
ensemble_model.py — Reusable Ensemble Model for CSI500 Stock Selection
================================================================================
Encapsulates the final ensemble model and its variants for testing.

USAGE
─────────────────────────────────────────────────────────────────────────
    from ensemble_model import EnsembleModel, load_data_and_panel

    # Load data once
    data = load_data_and_panel()

    # Create model with desired config
    model = EnsembleModel(
        weighting="adaptive",      # or "fixed_50_50"
        top_k=30,                  # or 50
        score_power=1.5,           # weight scheme
        name_cap=0.08,
    )

    # Train + predict for a sub-window
    result = model.train_and_predict(
        panel=data["panel"],
        train_end=pd.Timestamp("2026-01-05"),
        predict_date=pd.Timestamp("2026-01-05"),
        trading_dates=data["trading_dates"],
    )
    portfolio = model.build_portfolio(result["scores"])

CONFIG OPTIONS
─────────────────────────────────────────────────────────────────────────
weighting:
  - "fixed_50_50":  Original — 50% baseline + 50% MR (rank-averaged)
  - "adaptive":     Solution 1 — weights ∝ each submodel's best_iteration
                    If a submodel has best_iter=0, it gets 0 weight
                    (model auto-detected zero signal on val tail)

top_k: 30 (default) or any int (50 matches official baseline)
score_power: 1.5 (concentrated) or 1.0 (less concentrated)
name_cap: 0.08 (default), 0.10 = competition max

EXCLUDED_FROM_TRAINING: IPOs with <90% history — excluded only from training,
                       still scoreable at prediction time.
================================================================================
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore")

# ============================================================
# CONSTANTS
# ============================================================
DATA_DIR = Path("../data")
PRICES_FILE = DATA_DIR / "prices.parquet"
INDEX_FILE = DATA_DIR / "index.parquet"
CONSTITUENTS_FILE = DATA_DIR / "constituents.csv"

TARGET_HORIZON = 5
EMBARGO_TRADING_DAYS = 6

# Internal val for ensemble early stopping (matches official baseline's setup)
INTERNAL_VAL_DAYS = 10
INTERNAL_EMBARGO_DAYS = 5

EXCLUDED_FROM_TRAINING = {"001221", "603049", "601198"}

XGB_PARAMS = dict(
    max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=20, reg_lambda=2.0, tree_method="hist",
    n_jobs=-1, verbosity=0, random_state=42,
)

BASELINE_FEATURES = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "vol_20d", "volume_z_20d", "turnover_ma_20d",
    "close_over_ma20", "close_over_ma60", "rsi_14",
    "ret_5d_rank", "ret_20d_rank", "vol_20d_rank",
]

MR_FEATURES = [
    "mr_5d", "mr_10d", "mr_20d",
    "mr_5d_vol_normed", "mr_20d_vol_normed",
    "dist_from_ma20", "dist_from_ma60",
    "zscore_ret_5d_60",
    "mr_5d_rank", "mr_20d_rank",
]


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """Load raw data files."""
    prices = pd.read_parquet(PRICES_FILE)
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["stock_code", "date"]).reset_index(drop=True)
    prices = prices.drop_duplicates(subset=["date", "stock_code"], keep="first")

    index_data = pd.read_parquet(INDEX_FILE)
    index_data["date"] = pd.to_datetime(index_data["date"])
    index_data = index_data.sort_values("date").reset_index(drop=True)

    constituents = pd.read_csv(CONSTITUENTS_FILE, dtype={"stock_code": str})
    constituents["stock_code"] = constituents["stock_code"].str.zfill(6)
    return prices, index_data, constituents


def build_wide_matrices(prices, verbose=True):
    """Build wide DataFrame matrices [dates × stocks] for close/volume/turnover/returns."""
    all_dates = sorted(prices["date"].unique())
    all_stocks = sorted(prices["stock_code"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    stock_to_idx = {s: i for i, s in enumerate(all_stocks)}
    n_dates, n_stocks = len(all_dates), len(all_stocks)

    close_mat = np.full((n_dates, n_stocks), np.nan)
    volume_mat = np.full((n_dates, n_stocks), np.nan)
    turnover_mat = np.full((n_dates, n_stocks), np.nan)

    if verbose:
        from tqdm import tqdm
        iterator = tqdm(prices.iterrows(), total=len(prices),
                        desc=f"Building wide matrices ({n_dates}×{n_stocks})")
    else:
        iterator = prices.iterrows()

    for _, row in iterator:
        di = date_to_idx[row["date"]]
        si = stock_to_idx[row["stock_code"]]
        close_mat[di, si] = row["close"]
        volume_mat[di, si] = row["volume"]
        turnover_mat[di, si] = row["turnover"]

    close_df = pd.DataFrame(close_mat, index=all_dates, columns=all_stocks)
    volume_df = pd.DataFrame(volume_mat, index=all_dates, columns=all_stocks)
    turnover_df = pd.DataFrame(turnover_mat, index=all_dates, columns=all_stocks)

    returns_df = close_df.pct_change()
    extreme_mask = (returns_df.abs() > 0.21) & returns_df.notna()
    returns_df = returns_df.mask(extreme_mask)
    return close_df, volume_df, turnover_df, returns_df


def build_features(close_df, volume_df, turnover_df, returns_df):
    """Build all features (baseline + MR)."""
    feats = {}
    feats["ret_1d"] = returns_df
    feats["ret_5d"] = (1 + returns_df).rolling(5).apply(np.prod, raw=True) - 1
    feats["ret_10d"] = (1 + returns_df).rolling(10).apply(np.prod, raw=True) - 1
    feats["ret_20d"] = (1 + returns_df).rolling(20).apply(np.prod, raw=True) - 1
    feats["ret_60d"] = (1 + returns_df).rolling(60).apply(np.prod, raw=True) - 1
    feats["vol_20d"] = returns_df.rolling(20).std()

    vmean = volume_df.rolling(20).mean()
    vstd = volume_df.rolling(20).std()
    feats["volume_z_20d"] = (volume_df - vmean) / vstd
    feats["turnover_ma_20d"] = turnover_df.rolling(20).mean()

    ma20 = close_df.rolling(20).mean()
    ma60 = close_df.rolling(60).mean()
    feats["close_over_ma20"] = close_df / ma20
    feats["close_over_ma60"] = close_df / ma60

    def rsi14(rm):
        g = rm.where(rm > 0, 0)
        l = -rm.where(rm < 0, 0)
        return 100 - (100 / (1 + g.rolling(14).mean() / l.rolling(14).mean().replace(0, np.nan)))

    feats["rsi_14"] = rsi14(returns_df)
    feats["ret_5d_rank"] = feats["ret_5d"].rank(axis=1, pct=True)
    feats["ret_20d_rank"] = feats["ret_20d"].rank(axis=1, pct=True)
    feats["vol_20d_rank"] = feats["vol_20d"].rank(axis=1, pct=True)

    feats["mr_5d"] = -feats["ret_5d"]
    feats["mr_10d"] = -feats["ret_10d"]
    feats["mr_20d"] = -feats["ret_20d"]
    feats["mr_5d_vol_normed"] = -feats["ret_5d"] / feats["vol_20d"].clip(lower=0.005)
    feats["mr_20d_vol_normed"] = -feats["ret_20d"] / feats["vol_20d"].clip(lower=0.005)
    feats["dist_from_ma20"] = -(close_df / ma20 - 1)
    feats["dist_from_ma60"] = -(close_df / ma60 - 1)
    r5m = feats["ret_5d"].rolling(60).mean()
    r5s = feats["ret_5d"].rolling(60).std()
    feats["zscore_ret_5d_60"] = -(feats["ret_5d"] - r5m) / r5s.clip(lower=0.001)
    feats["mr_5d_rank"] = feats["mr_5d"].rank(axis=1, pct=True)
    feats["mr_20d_rank"] = feats["mr_20d"].rank(axis=1, pct=True)

    return feats


def build_panel(feats, close_df, all_features=None):
    """Build long-format panel with target and all features."""
    if all_features is None:
        all_features = BASELINE_FEATURES + MR_FEATURES

    forward_5d = (close_df.shift(-5) / close_df) - 1
    target = forward_5d.clip(-0.5, 0.5)
    panel = target.stack(dropna=False).rename("target_5d").reset_index()
    panel.columns = ["date", "stock_code", "target_5d"]
    for name in all_features:
        flong = feats[name].stack(dropna=False).rename(name).reset_index()
        flong.columns = ["date", "stock_code", name]
        panel = panel.merge(flong, on=["date", "stock_code"], how="left")
    return panel


def load_data_and_panel(verbose=True):
    """
    One-call entrypoint: loads everything and returns a dict with:
      - prices, index_data, constituents
      - close_df, volume_df, turnover_df, returns_df
      - panel (long-format with features + target)
      - trading_dates
    """
    if verbose:
        print("Loading data...")
    prices, index_data, constituents = load_data()
    close_df, volume_df, turnover_df, returns_df = build_wide_matrices(prices, verbose=verbose)
    feats = build_features(close_df, volume_df, turnover_df, returns_df)
    panel = build_panel(feats, close_df)
    trading_dates = sorted(panel["date"].unique())
    return {
        "prices": prices,
        "index_data": index_data,
        "constituents": constituents,
        "close_df": close_df,
        "volume_df": volume_df,
        "turnover_df": turnover_df,
        "returns_df": returns_df,
        "panel": panel,
        "trading_dates": trading_dates,
    }


# ============================================================
# ENSEMBLE MODEL CLASS
# ============================================================

class EnsembleModel:
    """
    Encapsulates the two-submodel ensemble (baseline features + MR features).

    Configurable parameters:
      weighting:    "fixed_50_50" or "adaptive" (Solution 1)
      top_k:        portfolio size (30 = original, 50 = matches official baseline)
      score_power:  weight concentration (1.5 = original, 1.0 = less concentrated)
      name_cap:     max per-stock weight (0.08 default, 0.10 = competition max)
      use_rank_weighting: if True, ignores score_power and uses rank-based weights
                          (matches official baseline's portfolio construction)
    """

    def __init__(self,
                 weighting="adaptive",
                 top_k=50,
                 score_power=1.5,
                 name_cap=0.08,
                 use_rank_weighting=False,
                 exclude_from_training=None):
        assert weighting in ("fixed_50_50", "adaptive"), \
            f"weighting must be 'fixed_50_50' or 'adaptive', got {weighting}"
        self.weighting = weighting
        self.top_k = top_k
        self.score_power = score_power
        self.name_cap = name_cap
        self.use_rank_weighting = use_rank_weighting
        self.exclude_from_training = exclude_from_training or EXCLUDED_FROM_TRAINING

        # Trained submodels (set by train_and_predict)
        self.model_b = None
        self.model_m = None
        self.best_iter_b = None
        self.best_iter_m = None
        self.last_weights = None  # (w_b, w_m) for the most recent prediction

    def __repr__(self):
        return (f"EnsembleModel(weighting={self.weighting}, top_k={self.top_k}, "
                f"score_power={self.score_power}, name_cap={self.name_cap}, "
                f"rank_weighting={self.use_rank_weighting})")

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    def _train_submodel(self, panel, features, train_end, trading_dates):
        """Train one submodel with early stopping on internal val tail."""
        td = sorted(trading_dates)
        try:
            train_end_idx = td.index(train_end)
        except ValueError:
            return None, 0

        # val_tail: last INTERNAL_VAL_DAYS before train_end
        val_tail_start_idx = train_end_idx - INTERNAL_VAL_DAYS + 1
        if val_tail_start_idx <= 60:
            return None, 0
        val_tail_start = td[val_tail_start_idx]
        val_tail_end = train_end

        # train_main: ≤ (val_tail_start - INTERNAL_EMBARGO_DAYS - 1)
        train_main_end_idx = val_tail_start_idx - INTERNAL_EMBARGO_DAYS - 1
        if train_main_end_idx < 60:
            return None, 0
        train_main_end = td[train_main_end_idx]

        train = panel[(panel["date"] <= train_main_end) & (panel["target_5d"].notna())]
        train = train[~train["stock_code"].isin(self.exclude_from_training)]
        val = panel[
            (panel["date"] >= val_tail_start) &
            (panel["date"] <= val_tail_end) &
            (panel["target_5d"].notna())
        ]

        t = train.dropna(subset=features + ["target_5d"])
        v = val.dropna(subset=features + ["target_5d"])
        if len(t) < 1000 or len(v) < 100:
            return None, 0

        model = xgb.XGBRegressor(n_estimators=500, early_stopping_rounds=30, **XGB_PARAMS)
        model.fit(t[features], t["target_5d"],
                  eval_set=[(v[features], v["target_5d"])], verbose=False)
        return model, int(model.best_iteration)

    def train(self, panel, train_end, trading_dates):
        """Train both submodels for the given train_end."""
        self.model_b, self.best_iter_b = self._train_submodel(
            panel, BASELINE_FEATURES, train_end, trading_dates
        )
        self.model_m, self.best_iter_m = self._train_submodel(
            panel, MR_FEATURES, train_end, trading_dates
        )
        return self.model_b is not None and self.model_m is not None

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    def _compute_weights(self):
        """Compute the actual w_b, w_m used for ensembling, based on self.weighting."""
        if self.weighting == "fixed_50_50":
            return 0.5, 0.5
        # adaptive
        total = (self.best_iter_b or 0) + (self.best_iter_m or 0)
        if total == 0:
            # Both submodels have zero signal — fall back to fixed 50/50
            return 0.5, 0.5
        w_b = (self.best_iter_b or 0) / total
        w_m = (self.best_iter_m or 0) / total
        return w_b, w_m

    def predict(self, panel, predict_date):
        """Predict scores for all stocks on a given date."""
        assert self.model_b is not None and self.model_m is not None, \
            "Call .train() first"

        pred = panel[panel["date"] == predict_date].copy()
        pb = pred.dropna(subset=BASELINE_FEATURES).copy()
        pb["score_b"] = self.model_b.predict(pb[BASELINE_FEATURES])
        pm = pred.dropna(subset=MR_FEATURES).copy()
        pm["score_m"] = self.model_m.predict(pm[MR_FEATURES])

        merged = pb[["stock_code", "score_b", "target_5d"]].merge(
            pm[["stock_code", "score_m"]], on="stock_code", how="inner"
        )
        merged["rank_b"] = merged["score_b"].rank(pct=True)
        merged["rank_m"] = merged["score_m"].rank(pct=True)

        w_b, w_m = self._compute_weights()
        self.last_weights = (w_b, w_m)
        merged["score"] = w_b * merged["rank_b"] + w_m * merged["rank_m"]
        return merged

    def train_and_predict(self, panel, train_end, predict_date, trading_dates):
        """Convenience: train + predict + return scores with metadata."""
        ok = self.train(panel, train_end, trading_dates)
        if not ok:
            return None
        scores = self.predict(panel, predict_date)
        w_b, w_m = self.last_weights
        return {
            "scores": scores,
            "best_iter_b": self.best_iter_b,
            "best_iter_m": self.best_iter_m,
            "weight_b": w_b,
            "weight_m": w_m,
        }

    # --------------------------------------------------------
    # PORTFOLIO CONSTRUCTION
    # --------------------------------------------------------

    @staticmethod
    def _apply_name_cap(df, cap, max_iter=50):
        for _ in range(max_iter):
            over = df["weight"] > cap
            if not over.any():
                break
            excess = (df.loc[over, "weight"] - cap).sum()
            df.loc[over, "weight"] = cap
            free = ~over
            if not free.any():
                break
            df.loc[free, "weight"] += excess * df.loc[free, "weight"] / df.loc[free, "weight"].sum()
        return df

    def build_portfolio(self, scores_df):
        """Construct top-K portfolio with chosen weighting scheme + cap."""
        pf = scores_df.nlargest(self.top_k, "score").copy()

        if self.use_rank_weighting:
            # Rank-based weighting (like official baseline)
            ranks = np.arange(len(pf), 0, -1, dtype=float)
            pf["weight"] = ranks / ranks.sum()
        else:
            # Score-power weighting (our original)
            smin = pf["score"].min()
            pf["raw_w"] = (pf["score"] - smin + 0.001) ** self.score_power
            pf["weight"] = pf["raw_w"] / pf["raw_w"].sum()

        pf = self._apply_name_cap(pf, self.name_cap)
        pf["weight"] = pf["weight"] / pf["weight"].sum()
        return pf[["stock_code", "weight"]]


# ============================================================
# UTILITY: PORTFOLIO RETURNS
# ============================================================

def compute_portfolio_return(portfolio, close_df, t_start, t_end):
    """Per competition §5: entry = close at (t_start - 1), exit = close at t_end."""
    td = close_df.index.tolist()
    if t_start not in td or t_end not in td:
        return None
    t_start_idx = td.index(t_start)
    if t_start_idx == 0:
        return None
    entry_date = td[t_start_idx - 1]
    total = 0.0
    for _, row in portfolio.iterrows():
        sc, w = row["stock_code"], row["weight"]
        if sc not in close_df.columns:
            continue
        entry = close_df.loc[entry_date, sc]
        window = close_df.loc[t_start:t_end, sc].dropna()
        if len(window) == 0 or pd.isna(entry):
            continue
        total += w * (window.iloc[-1] / entry - 1)
    return total


def compute_index_return(index_data, t_start, t_end):
    idx = index_data.set_index("date")["close"]
    td = idx.index.tolist()
    if t_start not in td or t_end not in td:
        return None
    i = td.index(t_start)
    if i == 0:
        return None
    return idx.loc[t_end] / idx.iloc[i - 1] - 1


# ============================================================
# UTILITY: SUB-WINDOW GENERATION
# ============================================================

def generate_test_subwindows(trading_dates, test_start, subwindow_days=5):
    """Non-overlapping sub-windows starting from test_start."""
    td = sorted(trading_dates)
    test_dates = [d for d in td if d >= pd.Timestamp(test_start)]
    subwindows = []
    i = 0
    while i + subwindow_days <= len(test_dates):
        t_start = test_dates[i]
        t_end = test_dates[i + subwindow_days - 1]
        subwindows.append({"t_start": t_start, "t_end": t_end})
        i += subwindow_days
    return subwindows


# ============================================================
# UTILITY: OFFICIAL BASELINE WRAPPER
# (only if features.py + baseline_xgboost.py available)
# ============================================================

def get_official_baseline_callable():
    """Returns (panel, predict_fn, retrain_fn) or None if not available."""
    try:
        import sys
        sys.path.insert(0, str(Path.cwd()))
        from features import (
            build_features as official_build_features,
            training_frame as official_training_frame,
            prediction_frame as official_prediction_frame,
            FEATURE_COLUMNS as OFFICIAL_FEATURES,
        )
        from baseline_xgboost import (
            train_model as official_train_model,
            build_portfolio as official_build_portfolio,
            VAL_DAYS as OFFICIAL_VAL_DAYS,
            EMBARGO_DAYS as OFFICIAL_EMBARGO_DAYS,
            DEFAULT_TOP_K as OFFICIAL_TOP_K,
        )
    except ImportError as e:
        print(f"Cannot import official baseline modules: {e}")
        return None

    return {
        "build_features": official_build_features,
        "training_frame": official_training_frame,
        "prediction_frame": official_prediction_frame,
        "FEATURE_COLUMNS": OFFICIAL_FEATURES,
        "train_model": official_train_model,
        "build_portfolio": official_build_portfolio,
        "VAL_DAYS": OFFICIAL_VAL_DAYS,
        "EMBARGO_DAYS": OFFICIAL_EMBARGO_DAYS,
        "DEFAULT_TOP_K": OFFICIAL_TOP_K,
    }


def train_predict_official_baseline(off_api, official_panel, train_end, predict_date):
    """Run official baseline_xgboost.py pipeline for one sub-window."""
    train_pool = off_api["training_frame"](official_panel, max_date=train_end)
    all_dates_pool = np.sort(train_pool["date"].unique())
    val_days = off_api["VAL_DAYS"]
    emb_days = off_api["EMBARGO_DAYS"]
    if len(all_dates_pool) < val_days + emb_days + 20:
        return None

    val_start = pd.Timestamp(all_dates_pool[-val_days])
    train_end_inner = pd.Timestamp(all_dates_pool[-(val_days + emb_days + 1)])
    train_df = train_pool[train_pool["date"] <= train_end_inner]
    val_df = train_pool[train_pool["date"] >= val_start]

    model = off_api["train_model"](train_df, val_df)

    pred_df = off_api["prediction_frame"](official_panel, as_of=predict_date)
    if pred_df.empty:
        return None
    pred_df = pred_df.assign(score=model.predict(pred_df[off_api["FEATURE_COLUMNS"]]))
    scores = pred_df.set_index("stock_code")["score"]
    weights = off_api["build_portfolio"](scores, top_k=off_api["DEFAULT_TOP_K"])
    portfolio = pd.DataFrame({"stock_code": weights.index, "weight": weights.values})
    return {"portfolio": portfolio, "model": model}
