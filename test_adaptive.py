"""
================================================================================
test_adaptive_extended.py — Solution 1 on EXTENDED test set
================================================================================
Same comparison as test_adaptive.py (Fixed 50/50 vs Adaptive vs Official Baseline)
but on a LARGER test set for statistical power:

  Train min:  2025-01 → 2025-06-30  (≥6 months training history per sub-window)
  Test range: 2025-07-01 → 2026-04-29
  Sub-windows: ~40 × 5 trading days, non-overlapping

This provides ~3× more data points than the v3/v4 setup (14 windows) for
robust statistical claims about model differences.

Each sub-window includes:
  - Walk-forward retrain per model (point-in-time, no leakage)
  - 6-trading-day embargo between train_end and t_start
  - Internal val tail with early stopping (matches v4 symmetric methodology)

OUTPUTS
─────────────────────────────────────────────────────────────────────────
  test_extended_results.txt      — full text report
  test_extended_metrics.csv      — per-sub-window data
  test_extended_comparison.png   — bar chart
  test_extended_weights.png      — adaptive weights timeline
  test_extended_cumulative.png   — cumulative excess returns
  test_extended_regimes.png      — regime analysis (excess vs CSI500 return)

USAGE
─────────────────────────────────────────────────────────────────────────
    python test_adaptive_extended.py

Requires:
  - ensemble_model.py (in the same folder)
  - features.py + baseline_xgboost.py (from competition repo)
  - data/prices.parquet, data/constituents.csv, data/index.parquet
================================================================================
"""

import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from tqdm import tqdm
import matplotlib.pyplot as plt

from ensemble_model import (
    EnsembleModel,
    load_data_and_panel,
    compute_portfolio_return,
    compute_index_return,
    generate_test_subwindows,
    get_official_baseline_callable,
    train_predict_official_baseline,
    EMBARGO_TRADING_DAYS,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
TEST_START = pd.Timestamp("2025-07-01")  # extended back from 2026-01-13
TEST_SUBWINDOW_DAYS = 5

OUT_TXT = "test_extended_results.txt"
OUT_CSV = "test_extended_metrics.csv"
OUT_PLOT_RET = "test_extended_comparison.png"
OUT_PLOT_W = "test_extended_weights.png"
OUT_PLOT_CUM = "test_extended_cumulative.png"
OUT_PLOT_REG = "test_extended_regimes.png"


def daily_ic(scores_df, target_col="target_5d"):
    sub = scores_df.dropna(subset=["score", target_col])
    if len(sub) < 10:
        return np.nan
    ic, _ = spearmanr(sub["score"], sub[target_col])
    return ic if np.isfinite(ic) else np.nan


def ic_over_subwindow(model_apply_fn, panel, t_start, t_end, trading_dates):
    td = sorted(trading_dates)
    days = [d for d in td if t_start <= d <= t_end]
    ics = []
    for d in days:
        try:
            scores = model_apply_fn(d)
        except Exception:
            continue
        if scores is None or scores.empty:
            continue
        ic = daily_ic(scores)
        if np.isfinite(ic):
            ics.append(ic)
    return np.mean(ics) if ics else np.nan


def max_drawdown(returns_series):
    if len(returns_series) == 0:
        return np.nan
    cum = (1 + returns_series).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return dd.min()


def main():
    data = load_data_and_panel()
    panel = data["panel"]
    close_df = data["close_df"]
    index_data = data["index_data"]
    trading_dates = data["trading_dates"]

    off_api = get_official_baseline_callable()
    assert off_api is not None, "Cannot find features.py/baseline_xgboost.py"
    official_panel = off_api["build_features"](data["prices"])

    subwindows = generate_test_subwindows(trading_dates, TEST_START, TEST_SUBWINDOW_DAYS)
    print(f"\nEvaluating {len(subwindows)} sub-windows:")
    print(f"  Range: {subwindows[0]['t_start'].date()} → {subwindows[-1]['t_end'].date()}")

    print("\nRunning walk-forward...")
    rows = []
    skipped = 0

    for sw in tqdm(subwindows):
        td_idx = trading_dates.index(sw["t_start"])
        train_end_idx = td_idx - EMBARGO_TRADING_DAYS
        if train_end_idx < 60:
            skipped += 1
            continue
        train_end = trading_dates[train_end_idx]

        # V1: Fixed 50/50
        m_fixed = EnsembleModel(weighting="fixed_50_50", top_k=50,
                                 score_power=1.5, name_cap=0.08)
        ok = m_fixed.train(panel, train_end, trading_dates)
        if not ok:
            skipped += 1
            continue
        scores_fixed = m_fixed.predict(panel, train_end)
        pf_fixed = m_fixed.build_portfolio(scores_fixed)
        ret_fixed = compute_portfolio_return(pf_fixed, close_df, sw["t_start"], sw["t_end"])
        ic_fixed = ic_over_subwindow(
            lambda d: m_fixed.predict(panel, d),
            panel, sw["t_start"], sw["t_end"], trading_dates
        )

        # V2: Adaptive (reuse submodels)
        m_adapt = EnsembleModel(weighting="adaptive", top_k=50,
                                 score_power=1.5, name_cap=0.08)
        m_adapt.model_b = m_fixed.model_b
        m_adapt.model_m = m_fixed.model_m
        m_adapt.best_iter_b = m_fixed.best_iter_b
        m_adapt.best_iter_m = m_fixed.best_iter_m
        scores_adapt = m_adapt.predict(panel, train_end)
        w_b, w_m = m_adapt.last_weights
        pf_adapt = m_adapt.build_portfolio(scores_adapt)
        ret_adapt = compute_portfolio_return(pf_adapt, close_df, sw["t_start"], sw["t_end"])
        ic_adapt = ic_over_subwindow(
            lambda d: m_adapt.predict(panel, d),
            panel, sw["t_start"], sw["t_end"], trading_dates
        )

        # V3: Official baseline
        off_result = train_predict_official_baseline(
            off_api, official_panel, train_end, train_end
        )
        if off_result is None:
            skipped += 1
            continue
        pf_off = off_result["portfolio"]
        ret_off = compute_portfolio_return(pf_off, close_df, sw["t_start"], sw["t_end"])

        bench_ret = compute_index_return(index_data, sw["t_start"], sw["t_end"])
        if bench_ret is None:
            skipped += 1
            continue

        rows.append({
            "train_end": train_end.date(),
            "t_start": sw["t_start"].date(),
            "t_end": sw["t_end"].date(),
            "csi500_pct": bench_ret * 100,
            "fixed_ret_pct": ret_fixed * 100 if ret_fixed is not None else np.nan,
            "fixed_excess_pct": (ret_fixed - bench_ret) * 100 if ret_fixed is not None else np.nan,
            "fixed_ic": ic_fixed,
            "adapt_ret_pct": ret_adapt * 100 if ret_adapt is not None else np.nan,
            "adapt_excess_pct": (ret_adapt - bench_ret) * 100 if ret_adapt is not None else np.nan,
            "adapt_ic": ic_adapt,
            "adapt_w_b": w_b,
            "adapt_w_m": w_m,
            "off_ret_pct": ret_off * 100 if ret_off is not None else np.nan,
            "off_excess_pct": (ret_off - bench_ret) * 100 if ret_off is not None else np.nan,
            "best_iter_b": m_fixed.best_iter_b,
            "best_iter_m": m_fixed.best_iter_m,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nCompleted {len(df)} windows (skipped {skipped})")

    # =================== SUMMARY METRICS ===================
    def summary(col_excess, col_ic=None):
        ex = df[col_excess].dropna()
        d = {
            "n": len(ex),
            "excess_mean_pct": ex.mean(),
            "excess_median_pct": ex.median(),
            "excess_std_pct": ex.std(),
            "excess_sharpe": ex.mean() / ex.std() if ex.std() else np.nan,
            "win_rate_pct": (ex > 0).mean() * 100,
            "max_drawdown_pct": max_drawdown(ex / 100) * 100,
        }
        if col_ic and col_ic in df.columns:
            ic = df[col_ic].dropna()
            d["ic_mean"] = ic.mean()
            d["ic_pct_positive"] = (ic > 0).mean() * 100
        return d

    summary_df = pd.DataFrame({
        "Fixed 50/50":      summary("fixed_excess_pct", "fixed_ic"),
        "Adaptive":         summary("adapt_excess_pct", "adapt_ic"),
        "Official Baseline": summary("off_excess_pct"),
    }).T

    # =================== STATISTICAL TESTS ===================
    # Paired tests on excess returns (Adaptive vs Baseline, Adaptive vs Fixed)
    paired = df.dropna(subset=["adapt_excess_pct", "off_excess_pct", "fixed_excess_pct"])

    def paired_test(a, b):
        if len(a) < 5:
            return {"t_stat": np.nan, "t_pvalue": np.nan,
                    "wilcoxon_stat": np.nan, "wilcoxon_pvalue": np.nan}
        t_stat, t_p = ttest_rel(a, b)
        try:
            w_stat, w_p = wilcoxon(a, b)
        except Exception:
            w_stat, w_p = np.nan, np.nan
        return {"t_stat": t_stat, "t_pvalue": t_p,
                "wilcoxon_stat": w_stat, "wilcoxon_pvalue": w_p}

    test_adapt_vs_off = paired_test(paired["adapt_excess_pct"], paired["off_excess_pct"])
    test_adapt_vs_fix = paired_test(paired["adapt_excess_pct"], paired["fixed_excess_pct"])

    # =================== REGIME ANALYSIS ===================
    # Classify each window by CSI500 movement strength
    df["regime"] = pd.cut(df["csi500_pct"],
                          bins=[-100, -2, -0.5, 0.5, 2, 100],
                          labels=["Bear strong", "Bear mild", "Flat", "Bull mild", "Bull strong"])
    regime_summary = df.groupby("regime", observed=True).agg(
        n=("csi500_pct", "size"),
        csi500_mean=("csi500_pct", "mean"),
        fixed_excess=("fixed_excess_pct", "mean"),
        adapt_excess=("adapt_excess_pct", "mean"),
        off_excess=("off_excess_pct", "mean"),
    ).round(3)

    # =================== WRITE REPORT ===================
    with open(OUT_TXT, "w") as fh:
        fh.write("=" * 78 + "\n")
        fh.write("EXTENDED TEST — Adaptive vs Fixed 50/50 vs Official Baseline\n")
        fh.write(f"Generated: {datetime.now().isoformat()}\n")
        fh.write("=" * 78 + "\n\n")

        fh.write("§1 METHODOLOGY\n")
        fh.write("-" * 78 + "\n")
        fh.write(f"Test range:    {df['t_start'].iloc[0]} → {df['t_end'].iloc[-1]}\n")
        fh.write(f"Sub-windows:   {len(df)} × {TEST_SUBWINDOW_DAYS} trading days (non-overlapping)\n")
        fh.write(f"Methodology:   Walk-forward, point-in-time, 6-day embargo, "
                 f"per-window early stopping\n")
        fh.write(f"\nThis is ~{len(df)/14:.1f}× the sample of v4 (14 windows), "
                 f"giving better statistical power.\n\n")

        fh.write("§2 SUMMARY METRICS\n")
        fh.write("-" * 78 + "\n")
        fh.write(summary_df.to_string(float_format=lambda x: f"{x:+.4f}") + "\n\n")

        fix = summary_df.loc["Fixed 50/50"]
        adp = summary_df.loc["Adaptive"]
        off = summary_df.loc["Official Baseline"]

        fh.write("§3 STATISTICAL SIGNIFICANCE TESTS (paired)\n")
        fh.write("-" * 78 + "\n")
        fh.write("H0: Adaptive and Baseline have equal mean excess return.\n")
        fh.write(f"  Adaptive vs Official Baseline:\n")
        fh.write(f"    Mean diff:        {adp['excess_mean_pct'] - off['excess_mean_pct']:+.4f}pp\n")
        fh.write(f"    Paired t-test:    t={test_adapt_vs_off['t_stat']:+.3f}, "
                 f"p={test_adapt_vs_off['t_pvalue']:.4f}\n")
        fh.write(f"    Wilcoxon signed:  W={test_adapt_vs_off['wilcoxon_stat']:.1f}, "
                 f"p={test_adapt_vs_off['wilcoxon_pvalue']:.4f}\n")
        if test_adapt_vs_off['t_pvalue'] < 0.05:
            fh.write(f"    → Statistically significant at p<0.05.\n")
        else:
            fh.write(f"    → NOT statistically significant at p<0.05.\n")
        fh.write(f"\n")
        fh.write(f"  Adaptive vs Fixed 50/50:\n")
        fh.write(f"    Mean diff:        {adp['excess_mean_pct'] - fix['excess_mean_pct']:+.4f}pp\n")
        fh.write(f"    Paired t-test:    t={test_adapt_vs_fix['t_stat']:+.3f}, "
                 f"p={test_adapt_vs_fix['t_pvalue']:.4f}\n")
        fh.write(f"    Wilcoxon signed:  W={test_adapt_vs_fix['wilcoxon_stat']:.1f}, "
                 f"p={test_adapt_vs_fix['wilcoxon_pvalue']:.4f}\n")
        if test_adapt_vs_fix['t_pvalue'] < 0.05:
            fh.write(f"    → Statistically significant at p<0.05.\n")
        else:
            fh.write(f"    → NOT statistically significant at p<0.05.\n")

        fh.write(f"\n§4 KEY COMPARISONS\n")
        fh.write("-" * 78 + "\n")
        fh.write(f"  Adaptive vs Fixed 50/50:\n")
        fh.write(f"    Excess mean:  {adp['excess_mean_pct']:+.4f}% vs "
                 f"{fix['excess_mean_pct']:+.4f}%\n")
        fh.write(f"    Win rate:     {adp['win_rate_pct']:.1f}% vs "
                 f"{fix['win_rate_pct']:.1f}%\n")
        fh.write(f"    Sharpe:       {adp['excess_sharpe']:+.4f} vs "
                 f"{fix['excess_sharpe']:+.4f}\n")
        fh.write(f"    Max DD:       {adp['max_drawdown_pct']:+.2f}% vs "
                 f"{fix['max_drawdown_pct']:+.2f}%\n\n")
        fh.write(f"  Adaptive vs Official Baseline:\n")
        fh.write(f"    Excess mean:  {adp['excess_mean_pct']:+.4f}% vs "
                 f"{off['excess_mean_pct']:+.4f}%\n")
        fh.write(f"    Win rate:     {adp['win_rate_pct']:.1f}% vs "
                 f"{off['win_rate_pct']:.1f}%\n")
        fh.write(f"    Sharpe:       {adp['excess_sharpe']:+.4f} vs "
                 f"{off['excess_sharpe']:+.4f}\n")
        fh.write(f"    Max DD:       {adp['max_drawdown_pct']:+.2f}% vs "
                 f"{off['max_drawdown_pct']:+.2f}%\n\n")

        fh.write("§5 REGIME ANALYSIS\n")
        fh.write("-" * 78 + "\n")
        fh.write(regime_summary.to_string() + "\n\n")

        fh.write("§6 ADAPTIVE WEIGHTING STATISTICS\n")
        fh.write("-" * 78 + "\n")
        fh.write(f"  Windows where MR submodel was dropped (w_m < 0.1): "
                 f"{(df['adapt_w_m'] < 0.1).sum()} / {len(df)} "
                 f"({(df['adapt_w_m'] < 0.1).mean()*100:.1f}%)\n")
        fh.write(f"  Windows where MR dominated (w_m > 0.7): "
                 f"{(df['adapt_w_m'] > 0.7).sum()} / {len(df)} "
                 f"({(df['adapt_w_m'] > 0.7).mean()*100:.1f}%)\n")
        fh.write(f"  Windows where weights ≈ 50/50 fallback (both iter=0): "
                 f"{((df['best_iter_b']==0) & (df['best_iter_m']==0)).sum()} / {len(df)}\n")
        fh.write(f"  Mean w_b: {df['adapt_w_b'].mean():.3f}, "
                 f"Mean w_m: {df['adapt_w_m'].mean():.3f}\n\n")

        fh.write("§7 PER-SUB-WINDOW DETAIL\n")
        fh.write("-" * 78 + "\n")
        cols = ["t_start", "csi500_pct", "fixed_excess_pct", "adapt_excess_pct",
                "off_excess_pct", "adapt_w_b", "adapt_w_m", "best_iter_b", "best_iter_m"]
        fh.write(df[cols].to_string(index=False, float_format=lambda x: f"{x:+.3f}") + "\n")

    # =================== PLOTS ===================
    # Per-window excess returns
    fig, ax = plt.subplots(figsize=(18, 5))
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df["fixed_excess_pct"], w, label="Fixed 50/50", color="C0", alpha=0.85)
    ax.bar(x, df["adapt_excess_pct"], w, label="Adaptive", color="C2", alpha=0.85)
    ax.bar(x + w, df["off_excess_pct"], w, label="Official Baseline", color="C1", alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(x[::3])  # show every 3rd label for readability
    ax.set_xticklabels([str(d) for d in df["t_start"].iloc[::3]],
                       rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Excess return vs CSI500 (%)")
    ax.set_title(f"Extended test — {len(df)} sub-windows × 5 trading days")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PLOT_RET, dpi=120, bbox_inches="tight")
    plt.close()

    # Adaptive weights over time
    fig, ax = plt.subplots(figsize=(18, 4))
    x = np.arange(len(df))
    ax.bar(x, df["adapt_w_b"], color="C0", label="Baseline submodel weight", alpha=0.85)
    ax.bar(x, df["adapt_w_m"], bottom=df["adapt_w_b"], color="C3",
           label="MR submodel weight", alpha=0.85)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=0.7, alpha=0.6,
               label="Fixed 50/50 reference")
    ax.set_xticks(x[::3])
    ax.set_xticklabels([str(d) for d in df["t_start"].iloc[::3]],
                       rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Ensemble weight share")
    ax.set_title("Adaptive ensemble weights over time (∝ best_iter per submodel)")
    ax.legend(loc="upper right")
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(OUT_PLOT_W, dpi=120, bbox_inches="tight")
    plt.close()

    # Cumulative excess
    fig, ax = plt.subplots(figsize=(14, 5))
    for label, col, color in [("Fixed 50/50", "fixed_excess_pct", "C0"),
                                ("Adaptive", "adapt_excess_pct", "C2"),
                                ("Official Baseline", "off_excess_pct", "C1")]:
        cum = (1 + df[col].fillna(0) / 100).cumprod()
        ax.plot(range(len(df)), (cum - 1) * 100, marker="o",
                markersize=3, label=label, color=color, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Sub-window (chronological)")
    ax.set_ylabel("Cumulative excess return (%)")
    ax.set_title(f"Cumulative excess return vs CSI500 across {len(df)} sub-windows")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PLOT_CUM, dpi=120, bbox_inches="tight")
    plt.close()

    # Regime analysis: each model's excess return as a function of CSI500 return
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, col, color in [("Fixed 50/50", "fixed_excess_pct", "C0"),
                                ("Adaptive", "adapt_excess_pct", "C2"),
                                ("Official Baseline", "off_excess_pct", "C1")]:
        ax.scatter(df["csi500_pct"], df[col], alpha=0.6, label=label, color=color, s=40)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("CSI500 return for the sub-window (%)")
    ax.set_ylabel("Strategy excess return vs CSI500 (%)")
    ax.set_title("Regime dependence: excess return vs market direction")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PLOT_REG, dpi=120, bbox_inches="tight")
    plt.close()

    # Console output
    print("\n" + "=" * 78)
    print("✅ EXTENDED TEST COMPLETE")
    print("=" * 78)
    print(f"\nN sub-windows: {len(df)}")
    print("\nSUMMARY:")
    print(summary_df.to_string(float_format=lambda x: f"{x:+.4f}"))
    print(f"\nStatistical tests:")
    print(f"  Adaptive vs Official Baseline: t-test p={test_adapt_vs_off['t_pvalue']:.4f}")
    print(f"  Adaptive vs Fixed 50/50:       t-test p={test_adapt_vs_fix['t_pvalue']:.4f}")
    print(f"\nWritten:")
    for f in [OUT_TXT, OUT_CSV, OUT_PLOT_RET, OUT_PLOT_W, OUT_PLOT_CUM, OUT_PLOT_REG]:
        print(f"  {f}")


if __name__ == "__main__":
    main()