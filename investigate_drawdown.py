"""
================================================================================
investigate_drawdown.py — Forensic Analysis of Major Drawdown Window
================================================================================
Investigates the specific window where the ensemble dramatically underperformed
the baseline. Decomposes the drawdown by:

  1. Per-stock attribution: which holdings contributed most to the loss?
  2. Portfolio composition diff: what's in ensemble's top-30 but NOT in
     baseline's top-50?
  3. Sector concentration: is the loss concentrated in specific sectors?
  4. Individual stock returns: did 1-2 catastrophic stocks ruin the portfolio?
  5. Quality of predictions: were model predictions wrong on average, or were
     specific high-weight names disasters?

OUTPUTS
─────────────────────────────────────────────────────────────────────────
  drawdown_investigation.txt  — full text breakdown
  drawdown_attribution.png    — per-stock contribution to loss
  drawdown_compare.png        — ensemble vs baseline holdings comparison

USAGE
─────────────────────────────────────────────────────────────────────────
    python investigate_drawdown.py

By default investigates the window 2025-09-30 → 2025-10-09 (the -9.15% drawdown).
================================================================================
"""

import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ensemble_model import (
    EnsembleModel,
    load_data_and_panel,
    compute_portfolio_return,
    compute_index_return,
    get_official_baseline_callable,
    train_predict_official_baseline,
    EMBARGO_TRADING_DAYS,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG: which drawdown window to investigate
# ============================================================
# From test_extended_results.txt, the window with -9.15% excess for adaptive
DRAWDOWN_T_START = pd.Timestamp("2025-09-30")

OUT_TXT = "drawdown_investigation.txt"
OUT_PLOT_ATTR = "drawdown_attribution.png"
OUT_PLOT_CMP = "drawdown_compare.png"


# ============================================================
# UTILITIES
# ============================================================

def per_stock_returns(close_df, t_start, t_end):
    """Compute per-stock return from (t_start - 1) close to t_end close."""
    td = close_df.index.tolist()
    if t_start not in td:
        return None
    t_start_idx = td.index(t_start)
    if t_start_idx == 0:
        return None
    entry_date = td[t_start_idx - 1]

    rets = {}
    for sc in close_df.columns:
        entry = close_df.loc[entry_date, sc]
        window = close_df.loc[t_start:t_end, sc].dropna()
        if len(window) == 0 or pd.isna(entry):
            continue
        rets[sc] = window.iloc[-1] / entry - 1
    return pd.Series(rets)


def get_stock_sector(stock_code):
    """Crude sector mapping from stock code prefix (Chinese A-share convention)."""
    if stock_code.startswith("688"):
        return "STAR (sci-tech)"
    elif stock_code.startswith("300") or stock_code.startswith("301"):
        return "ChiNext (growth)"
    elif stock_code.startswith("60"):
        return "Shanghai Main"
    elif stock_code.startswith("00"):
        return "Shenzhen Main"
    else:
        return "Other"


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Investigating drawdown window starting {DRAWDOWN_T_START.date()}...")
    data = load_data_and_panel()
    panel = data["panel"]
    close_df = data["close_df"]
    index_data = data["index_data"]
    trading_dates = data["trading_dates"]
    constituents = data["constituents"]

    # Find the actual t_end (5 trading days from t_start)
    td = sorted(trading_dates)
    try:
        ts_idx = td.index(DRAWDOWN_T_START)
    except ValueError:
        # If exact date isn't a trading day, find next available
        ts_idx = next(i for i, d in enumerate(td) if d >= DRAWDOWN_T_START)
    t_start = td[ts_idx]
    t_end = td[ts_idx + 4]  # 5-day window
    train_end_idx = ts_idx - EMBARGO_TRADING_DAYS
    train_end = td[train_end_idx]

    print(f"  Window: {t_start.date()} → {t_end.date()}")
    print(f"  Train end (with 6-day embargo): {train_end.date()}")

    # ============================================================
    # Re-train ensemble for this window
    # ============================================================
    print("\nRetraining ensemble (Fixed 50/50)...")
    m_fixed = EnsembleModel(weighting="fixed_50_50", top_k=30,
                             score_power=1.5, name_cap=0.08)
    ok = m_fixed.train(panel, train_end, trading_dates)
    assert ok, "Training failed"
    scores_ens = m_fixed.predict(panel, train_end)
    pf_ens = m_fixed.build_portfolio(scores_ens)
    print(f"  Ensemble portfolio built: {len(pf_ens)} stocks")
    print(f"  best_iter_b = {m_fixed.best_iter_b}, best_iter_m = {m_fixed.best_iter_m}")

    # ============================================================
    # Re-train official baseline for the same window
    # ============================================================
    print("\nRetraining official baseline...")
    off_api = get_official_baseline_callable()
    official_panel = off_api["build_features"](data["prices"])
    off_result = train_predict_official_baseline(off_api, official_panel,
                                                   train_end, train_end)
    pf_off = off_result["portfolio"]
    print(f"  Baseline portfolio built: {len(pf_off)} stocks")

    # ============================================================
    # Compute returns
    # ============================================================
    bench_ret = compute_index_return(index_data, t_start, t_end)
    ens_ret = compute_portfolio_return(pf_ens, close_df, t_start, t_end)
    off_ret = compute_portfolio_return(pf_off, close_df, t_start, t_end)

    print(f"\n  CSI500 return:  {bench_ret*100:+.3f}%")
    print(f"  Ensemble:       {ens_ret*100:+.3f}%   excess: {(ens_ret-bench_ret)*100:+.3f}%")
    print(f"  Baseline:       {off_ret*100:+.3f}%   excess: {(off_ret-bench_ret)*100:+.3f}%")

    # ============================================================
    # Per-stock returns in the universe
    # ============================================================
    print("\nComputing per-stock returns in the window...")
    stock_rets = per_stock_returns(close_df, t_start, t_end)
    print(f"  {len(stock_rets)} stocks with valid returns")

    # ============================================================
    # ATTRIBUTION: per-stock contribution to ensemble portfolio return
    # ============================================================
    pf_ens_with = pf_ens.copy()
    pf_ens_with["stock_return_pct"] = pf_ens_with["stock_code"].map(stock_rets) * 100
    pf_ens_with["contribution_pp"] = pf_ens_with["weight"] * pf_ens_with["stock_return_pct"]
    pf_ens_with = pf_ens_with.merge(
        constituents[["stock_code", "stock_name"]], on="stock_code", how="left"
    )
    pf_ens_with["sector"] = pf_ens_with["stock_code"].apply(get_stock_sector)
    pf_ens_with = pf_ens_with.sort_values("contribution_pp")

    pf_off_with = pf_off.copy()
    pf_off_with["stock_return_pct"] = pf_off_with["stock_code"].map(stock_rets) * 100
    pf_off_with["contribution_pp"] = pf_off_with["weight"] * pf_off_with["stock_return_pct"]
    pf_off_with = pf_off_with.merge(
        constituents[["stock_code", "stock_name"]], on="stock_code", how="left"
    )
    pf_off_with["sector"] = pf_off_with["stock_code"].apply(get_stock_sector)

    # ============================================================
    # COMPOSITION DIFF
    # ============================================================
    ens_stocks = set(pf_ens["stock_code"])
    off_stocks = set(pf_off["stock_code"])
    only_in_ens = ens_stocks - off_stocks
    only_in_off = off_stocks - ens_stocks
    in_both = ens_stocks & off_stocks

    only_ens_returns = stock_rets[stock_rets.index.isin(only_in_ens)].mean() * 100
    only_off_returns = stock_rets[stock_rets.index.isin(only_in_off)].mean() * 100
    both_returns = stock_rets[stock_rets.index.isin(in_both)].mean() * 100

    # ============================================================
    # SECTOR ATTRIBUTION
    # ============================================================
    sector_attr_ens = pf_ens_with.groupby("sector").agg(
        n_stocks=("stock_code", "count"),
        total_weight=("weight", "sum"),
        avg_return_pct=("stock_return_pct", "mean"),
        contribution_pp=("contribution_pp", "sum"),
    ).sort_values("contribution_pp")

    sector_attr_off = pf_off_with.groupby("sector").agg(
        n_stocks=("stock_code", "count"),
        total_weight=("weight", "sum"),
        avg_return_pct=("stock_return_pct", "mean"),
        contribution_pp=("contribution_pp", "sum"),
    ).sort_values("contribution_pp")

    # ============================================================
    # WRITE REPORT
    # ============================================================
    with open(OUT_TXT, "w") as fh:
        fh.write("=" * 78 + "\n")
        fh.write("DRAWDOWN INVESTIGATION — Window Forensic Analysis\n")
        fh.write(f"Generated: {datetime.now().isoformat()}\n")
        fh.write("=" * 78 + "\n\n")

        fh.write("§1 WINDOW DETAILS\n")
        fh.write("-" * 78 + "\n")
        fh.write(f"  t_start:   {t_start.date()}\n")
        fh.write(f"  t_end:     {t_end.date()}\n")
        fh.write(f"  train_end: {train_end.date()} (embargo 6 trading days)\n\n")
        fh.write(f"  CSI500 return:  {bench_ret*100:+.3f}%\n")
        fh.write(f"  Ensemble:       {ens_ret*100:+.3f}%  "
                 f"excess {((ens_ret-bench_ret)*100):+.3f}%\n")
        fh.write(f"  Baseline:       {off_ret*100:+.3f}%  "
                 f"excess {((off_ret-bench_ret)*100):+.3f}%\n")
        fh.write(f"  Gap (ens - off): {((ens_ret-off_ret)*100):+.3f}pp\n\n")
        fh.write(f"  Ensemble model state:\n")
        fh.write(f"    best_iter_b = {m_fixed.best_iter_b}\n")
        fh.write(f"    best_iter_m = {m_fixed.best_iter_m}\n\n")

        fh.write("§2 ENSEMBLE PORTFOLIO ATTRIBUTION (top contributors to loss)\n")
        fh.write("-" * 78 + "\n")
        fh.write("Worst 10 names (by contribution_pp = weight × stock_return%):\n\n")
        worst = pf_ens_with.head(10)
        fh.write(worst[["stock_code", "stock_name", "sector", "weight",
                          "stock_return_pct", "contribution_pp"]].to_string(
            index=False, float_format=lambda x: f"{x:+.3f}") + "\n\n")

        fh.write("Best 5 names (positive contribution):\n\n")
        best = pf_ens_with.tail(5)
        fh.write(best[["stock_code", "stock_name", "sector", "weight",
                         "stock_return_pct", "contribution_pp"]].to_string(
            index=False, float_format=lambda x: f"{x:+.3f}") + "\n\n")

        total_loss_top10 = pf_ens_with.head(10)["contribution_pp"].sum()
        total_loss_all = pf_ens_with["contribution_pp"].sum()
        fh.write(f"  Top 10 worst names contributed: {total_loss_top10:+.3f}pp\n")
        fh.write(f"  Total portfolio return:         {total_loss_all:+.3f}pp\n")
        fh.write(f"  (Top 10 represent "
                 f"{100*total_loss_top10/total_loss_all if total_loss_all else 0:.1f}% of total return)\n\n")

        fh.write("§3 COMPOSITION DIFF\n")
        fh.write("-" * 78 + "\n")
        fh.write(f"  Stocks only in Ensemble (not in Baseline):  {len(only_in_ens)}\n")
        fh.write(f"  Stocks only in Baseline (not in Ensemble):  {len(only_in_off)}\n")
        fh.write(f"  Stocks in BOTH portfolios:                  {len(in_both)}\n\n")
        fh.write(f"  Mean return of 'only in Ensemble' stocks:   {only_ens_returns:+.3f}%\n")
        fh.write(f"  Mean return of 'only in Baseline' stocks:   {only_off_returns:+.3f}%\n")
        fh.write(f"  Mean return of stocks in BOTH:              {both_returns:+.3f}%\n\n")
        if only_ens_returns < only_off_returns:
            diff = only_off_returns - only_ens_returns
            fh.write(f"  >>> Ensemble's unique picks UNDERPERFORMED baseline's "
                     f"unique picks by {diff:+.3f}pp on average\n")
            fh.write(f"      This is direct evidence that the ensemble's stock "
                     f"selection was the primary failure mode.\n\n")

        # Top 10 names that are in Ensemble but NOT in Baseline, ranked by their loss
        only_ens_df = pf_ens_with[pf_ens_with["stock_code"].isin(only_in_ens)].sort_values(
            "contribution_pp"
        ).head(10)
        if len(only_ens_df) > 0:
            fh.write("Worst 10 ENSEMBLE-ONLY picks (in our top-30 but not in baseline's top-50):\n\n")
            fh.write(only_ens_df[["stock_code", "stock_name", "sector", "weight",
                                    "stock_return_pct", "contribution_pp"]].to_string(
                index=False, float_format=lambda x: f"{x:+.3f}") + "\n\n")

        fh.write("§4 SECTOR ATTRIBUTION — ENSEMBLE\n")
        fh.write("-" * 78 + "\n")
        fh.write(sector_attr_ens.to_string(float_format=lambda x: f"{x:+.3f}") + "\n\n")

        fh.write("§5 SECTOR ATTRIBUTION — BASELINE\n")
        fh.write("-" * 78 + "\n")
        fh.write(sector_attr_off.to_string(float_format=lambda x: f"{x:+.3f}") + "\n\n")

        fh.write("§6 SECTOR EXPOSURE DIFF\n")
        fh.write("-" * 78 + "\n")
        sector_compare = pd.DataFrame({
            "ens_weight": sector_attr_ens["total_weight"],
            "off_weight": sector_attr_off["total_weight"],
        }).fillna(0)
        sector_compare["diff_pp"] = (sector_compare["ens_weight"] - sector_compare["off_weight"]) * 100
        fh.write(sector_compare.to_string(float_format=lambda x: f"{x:+.3f}") + "\n\n")

        fh.write("§7 DIAGNOSIS\n")
        fh.write("-" * 78 + "\n")

        # Compute key statistics for diagnosis
        max_single_loss = pf_ens_with["contribution_pp"].iloc[0]
        n_losers = (pf_ens_with["contribution_pp"] < 0).sum()

        fh.write(f"  Single worst contribution: {max_single_loss:+.3f}pp\n")
        fh.write(f"  Number of losing positions: {n_losers}/30\n")
        fh.write(f"  Mean stock return in our top-30: "
                 f"{pf_ens_with['stock_return_pct'].mean():+.3f}%\n")
        fh.write(f"  Mean stock return in baseline top-50: "
                 f"{pf_off_with['stock_return_pct'].mean():+.3f}%\n\n")

        # Why did we lose?
        fh.write("Root cause analysis:\n\n")
        if abs(max_single_loss) > 1.0:
            fh.write(f"  - SINGLE BAD PICK: One stock alone cost {max_single_loss:+.3f}pp,\n"
                     f"    suggesting a catastrophic individual name (possibly a halt,\n"
                     f"    earnings shock, or limit-down event).\n\n")
        if only_ens_returns < -2.0:
            fh.write(f"  - ENSEMBLE STOCK SELECTION: stocks picked by ensemble but NOT by\n"
                     f"    baseline averaged {only_ens_returns:+.3f}% — a clear failure of\n"
                     f"    the differential prediction. The MR/Baseline ensemble was\n"
                     f"    systematically wrong on its unique picks for this window.\n\n")

        max_sector_diff = sector_compare["diff_pp"].abs().max()
        if max_sector_diff > 10:
            most_exposed = sector_compare["diff_pp"].abs().idxmax()
            fh.write(f"  - SECTOR CONCENTRATION: {most_exposed} sector exposure differs by\n"
                     f"    {sector_compare.loc[most_exposed, 'diff_pp']:+.1f}pp between ensemble\n"
                     f"    and baseline. This concentration may have amplified the loss.\n\n")

    # ============================================================
    # PLOTS
    # ============================================================
    # Attribution waterfall
    fig, ax = plt.subplots(figsize=(13, 6))
    sorted_pf = pf_ens_with.sort_values("contribution_pp")
    colors = ["#d62728" if c < 0 else "#2ca02c" for c in sorted_pf["contribution_pp"]]
    bars = ax.barh(range(len(sorted_pf)),
                    sorted_pf["contribution_pp"],
                    color=colors, alpha=0.85)
    labels = [f"{r['stock_code']} ({r['stock_return_pct']:+.1f}%)"
              for _, r in sorted_pf.iterrows()]
    ax.set_yticks(range(len(sorted_pf)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Contribution to portfolio return (pp)")
    ax.set_title(f"Ensemble per-stock attribution — window {t_start.date()} → {t_end.date()}\n"
                 f"Total: {pf_ens_with['contribution_pp'].sum():+.2f}pp")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PLOT_ATTR, dpi=120, bbox_inches="tight")
    plt.close()

    # Composition comparison: scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: ensemble holdings, stock_return vs weight
    ax = axes[0]
    for _, r in pf_ens_with.iterrows():
        in_baseline = r["stock_code"] in off_stocks
        color = "C0" if in_baseline else "C3"
        ax.scatter(r["weight"] * 100, r["stock_return_pct"], color=color,
                   alpha=0.7, s=60)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Position weight (%)")
    ax.set_ylabel("Stock return in window (%)")
    ax.set_title(f"Ensemble holdings ({len(pf_ens)} stocks)\n"
                 f"Blue = also in baseline | Red = only in ensemble")
    ax.grid(alpha=0.3)

    # Right: baseline holdings
    ax = axes[1]
    for _, r in pf_off_with.iterrows():
        in_ensemble = r["stock_code"] in ens_stocks
        color = "C0" if in_ensemble else "C2"
        ax.scatter(r["weight"] * 100, r["stock_return_pct"], color=color,
                   alpha=0.7, s=60)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Position weight (%)")
    ax.set_ylabel("Stock return in window (%)")
    ax.set_title(f"Baseline holdings ({len(pf_off)} stocks)\n"
                 f"Blue = also in ensemble | Green = only in baseline")
    ax.grid(alpha=0.3)

    plt.suptitle(f"Holdings comparison — {t_start.date()} → {t_end.date()}", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT_PLOT_CMP, dpi=120, bbox_inches="tight")
    plt.close()

    # Console summary
    print("\n" + "=" * 78)
    print("✅ INVESTIGATION COMPLETE")
    print("=" * 78)
    print(f"\nKey findings:")
    print(f"  Ensemble lost {(ens_ret-bench_ret)*100:+.2f}pp vs CSI500")
    print(f"  Baseline lost {(off_ret-bench_ret)*100:+.2f}pp vs CSI500")
    print(f"  Gap: {((ens_ret-off_ret)*100):+.2f}pp")
    print(f"\n  Ensemble unique picks avg return: {only_ens_returns:+.2f}%")
    print(f"  Baseline unique picks avg return: {only_off_returns:+.2f}%")
    print(f"\n  Worst single contribution: {pf_ens_with['contribution_pp'].iloc[0]:+.2f}pp")
    print(f"  {(pf_ens_with['contribution_pp'] < 0).sum()}/30 positions were losers")
    print(f"\nWritten:")
    print(f"  {OUT_TXT}")
    print(f"  {OUT_PLOT_ATTR}")
    print(f"  {OUT_PLOT_CMP}")


if __name__ == "__main__":
    main()