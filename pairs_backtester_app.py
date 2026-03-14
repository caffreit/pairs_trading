import glob
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from pairs_explorer_app import (
    load_latest_price_matrix,
    build_pairs_metrics_table,
    compute_kalman_alpha_beta,
    backtest_kalman_zscore,
    compute_rolling_ols,
)


def get_raw_pivot(latest_file: str) -> pd.DataFrame:
    df = pd.read_csv(latest_file)
    df["datetime"] = pd.to_datetime(df["datetime"])
    piv = df.pivot(index="datetime", columns="symbol", values="close")
    stable_set = {
        "USDT",
        "USDC",
        "BUSD",
        "FDUSD",
        "TUSD",
        "USDP",
        "DAI",
        "SUSD",
        "USTC",
        "PYUSD",
    }
    drop_cols = []
    for c in piv.columns:
        sym = str(c)
        base = sym.split("/")[0].upper() if "/" in sym else sym.upper()
        if base in stable_set:
            drop_cols.append(c)
    if drop_cols:
        piv = piv.drop(columns=drop_cols)
    return piv


def main():
    st.set_page_config(page_title="Crypto Pairs Backtester", layout="wide")
    st.title("Crypto Pairs Backtester")
    st.caption("Filter pairs, run Kalman z-score reversion, and review metrics")

    latest_file, price_matrix = load_latest_price_matrix()
    if price_matrix is None:
        st.error("No data files found. Please run the data collector first.")
        return
    st.sidebar.success(f"Using: {latest_file}")

    # Controls
    st.sidebar.header("Pair Selection")
    disable_ffill = st.sidebar.checkbox(
        "Disable forward-fill (use overlap only)", value=False
    )
    train_frac = st.sidebar.slider(
        "Training fraction (for metrics/selection)",
        min_value=0.1,
        max_value=0.9,
        value=0.33,
        step=0.01,
    )
    min_corr = st.sidebar.number_input("Min abs corr", 0.0, 1.0, 0.6, 0.05)
    eg_alpha = st.sidebar.number_input("Max EG p-value", 0.0, 0.2, 0.05, 0.01)
    min_half = st.sidebar.number_input("Min half-life (bars)", 1, 2000, 5, 1)
    max_half = st.sidebar.number_input("Max half-life (bars)", 1, 2000, 200, 5)
    adf_alpha = st.sidebar.number_input("Max ADF p-value", 0.0, 0.2, 0.05, 0.01)
    pp_alpha = st.sidebar.number_input("Max PP p-value", 0.0, 0.2, 0.05, 0.01)
    kpss_alpha = st.sidebar.number_input("Min KPSS p-value", 0.0, 0.2, 0.05, 0.01)
    max_pairs = st.sidebar.slider("Max pairs to backtest", 1, 200, 20, 1)

    st.sidebar.header("Signal")
    z_entry = st.sidebar.number_input("Z entry", 0.5, 10.0, 2.0, 0.1)
    z_exit = st.sidebar.number_input("Z exit", 0.0, 5.0, 0.5, 0.1)
    z_stop = st.sidebar.number_input("Z stop", 1.0, 10.0, 3.0, 0.1)
    sizing_mode = st.sidebar.radio(
        "Sizing mode",
        ["€10 notional in Y", "1 unit of Y"],
        index=0,
    )
    exit_z_src = st.sidebar.radio(
        "Exit z-score source",
        [
            "Dynamic (current Kalman α, β)",
            "Fixed at entry (use entry α, β)",
        ],
        index=1,
        help="Use current Kalman parameters or freeze them at entry for exit checks.",
    )
    vol_adaptive_stop = st.sidebar.checkbox(
        "Vol-adaptive stop (scale z_stop by residual vol)", value=False
    )
    vol_window = st.sidebar.slider(
        "Residual vol window", min_value=10, max_value=200, value=20, step=5
    )

    st.sidebar.header("Cache")
    recompute = st.sidebar.button("Recompute metrics (clear cache)")

    # Load/compute all pairs metrics
    cache_path = Path(
        f"all_pairs_metrics_{Path(latest_file).stem}_train{int(train_frac*100)}.csv"
    )
    if recompute:
        try:
            cache_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            st.cache_data.clear()
        except Exception:
            pass

    if cache_path.exists():
        table_df = pd.read_csv(cache_path)
        if {"pair1", "pair2", "direction"}.issubset(table_df.columns):
            fd_mask = (
                table_df["pair1"].astype(str).str.upper().str.contains("FDUSD")
                | table_df["pair2"].astype(str).str.upper().str.contains("FDUSD")
                | table_df["direction"].astype(str).str.upper().str.contains("FDUSD")
            )
            table_df = table_df[~fd_mask]
        required_cols = {
            "ADF p-value",
            "KPSS p-value",
            "PP p-value",
            "AR1_phi",
            "half_life",
            "EG_flag",
            "ADF_flag",
            "KPSS_flag",
            "PP_flag",
        }
        if not required_cols.issubset(set(table_df.columns)):
            with st.spinner("Updating cached metrics with new columns..."):
                table_df = build_pairs_metrics_table(
                    price_matrix,
                    use_no_ffill=disable_ffill,
                    latest_file_path=latest_file,
                    train_frac=train_frac,
                )
            table_df.to_csv(cache_path, index=False)
    else:
        with st.spinner("Computing metrics for all pairs..."):
            table_df = build_pairs_metrics_table(
                price_matrix,
                use_no_ffill=disable_ffill,
                latest_file_path=latest_file,
                train_frac=train_frac,
            )
        table_df.to_csv(cache_path, index=False)

    # Filter candidates
    filt = (
        (table_df["abs_correlation"] >= min_corr)
        & (table_df["Coint. p-value"] <= eg_alpha)
        & (table_df["half_life"].between(min_half, max_half))
    )
    if "ADF p-value" in table_df.columns:
        filt &= table_df["ADF p-value"] <= adf_alpha
    if "PP p-value" in table_df.columns:
        filt &= table_df["PP p-value"] <= pp_alpha
    if "KPSS p-value" in table_df.columns:
        filt &= table_df["KPSS p-value"] >= kpss_alpha

    candidates = table_df[filt].head(max_pairs).copy()
    st.subheader("Selected pairs")
    st.dataframe(candidates, use_container_width=True)

    # Base data frame choice and split into train/test
    full_df = get_raw_pivot(latest_file) if disable_ffill else price_matrix
    split_idx = int(len(full_df) * train_frac)
    split_idx = max(split_idx, 10)
    base_df = full_df.iloc[split_idx:]  # test subset for backtests

    # Run backtests per pair
    all_equity = []  # store per-pair monetary equity series
    per_pair_metrics = []
    all_trades_records = []  # store rich trade records across pairs

    for _, r in candidates.iterrows():
        y = base_df[r["pair1"]].dropna()
        x = base_df[r["pair2"]].dropna()
        idx = y.index.intersection(x.index)
        y = y.loc[idx]
        x = x.loc[idx]
        if len(y) < 50:
            continue

        bt = backtest_kalman_zscore(
            y,
            x,
            z_entry=z_entry,
            z_exit=z_exit,
            z_stop=z_stop,
            sizing_mode="unit_y" if sizing_mode == "1 unit of Y" else "notional_y",
            exit_z_source=(
                "fixed_entry_beta" if exit_z_src.startswith("Fixed") else "dynamic"
            ),
            vol_adaptive_stop=vol_adaptive_stop,
            vol_window=vol_window,
        )
        per_pair_metrics.append({"direction": r["direction"], **bt["metrics"]})
        # Accumulate trades with pair identifiers for overall metrics
        if bt.get("trades"):
            tr = pd.DataFrame(bt["trades"]).copy()
            tr["direction"] = r["direction"]
            tr["pair1"] = r["pair1"]
            tr["pair2"] = r["pair2"]
            all_trades_records.append(tr)

        # Plots per pair inside an expander
        with st.expander(f"{r['direction']} — Trades: {bt['metrics']['Trades']}"):
            # Normalized prices with hedge ratio overlays (like explorer)
            # Kalman with variance for beta uncertainty
            try:
                from pairs_explorer_app import compute_kalman_alpha_beta_with_var

                alpha_kf, beta_kf, beta_var_kf = compute_kalman_alpha_beta_with_var(
                    y, x
                )
            except Exception:
                alpha_kf, beta_kf = compute_kalman_alpha_beta(y, x)
                beta_var_kf = pd.Series(index=y.index, dtype=float)
            try:
                _alpha_r20, beta_r20 = compute_rolling_ols(y, x, window=20)
                beta_r20_ma20 = beta_r20.rolling(20, min_periods=1).mean()
            except Exception:
                beta_r20_ma20 = pd.Series(index=y.index, dtype=float)

            fig_norm, ax_norm = plt.subplots(figsize=(9, 2.8))
            y_norm = y / y.iloc[0]
            x_norm = x / x.iloc[0]
            ax_norm.plot(x_norm.index, x_norm, label=f"{r['pair2']} (norm)")
            ax_norm.plot(y_norm.index, y_norm, label=f"{r['pair1']} (norm)")
            ax_norm2 = ax_norm.twinx()
            ax_norm2.plot(
                beta_kf.index,
                beta_kf,
                color="tab:purple",
                alpha=0.6,
                label="β (Kalman)",
            )
            if not beta_r20_ma20.isna().all():
                ax_norm2.plot(
                    beta_r20_ma20.index,
                    beta_r20_ma20,
                    color="tab:red",
                    alpha=0.8,
                    label="β (Rolling OLS 20, 20MA)",
                )
            ax_norm.set_title("Normalized Prices with Hedge Ratio Overlays")
            ax_norm.legend(loc="upper left")
            ax_norm.grid(True, alpha=0.3)
            h1, l1 = ax_norm.get_legend_handles_labels()
            h2, l2 = ax_norm2.get_legend_handles_labels()
            ax_norm2.legend(h1 + h2, l1 + l2, loc="upper right")
            st.pyplot(fig_norm)

            # Z-score plot with markers
            fig_z, ax_z = plt.subplots(figsize=(9, 2.8))
            ax_z.plot(bt["z"].index, bt["z"].values, color="tab:blue", linewidth=1)
            ax_z.axhline(z_entry, linestyle="--", color="orange", linewidth=1)
            ax_z.axhline(-z_entry, linestyle="--", color="orange", linewidth=1)
            ax_z.axhline(z_exit, linestyle=":", color="green", linewidth=1)
            ax_z.axhline(-z_exit, linestyle=":", color="green", linewidth=1)
            for ts, val, zv, side in bt["entries"]:
                ax_z.scatter(ts, zv, color="green" if side > 0 else "red", s=18)
            for ts, val, zv, side in bt["exits"]:
                ax_z.scatter(ts, zv, color="blue", s=18, marker="x")
            ax_z.set_title("Z-Score with Entry/Exit Markers")
            ax_z.grid(True, alpha=0.3)
            st.pyplot(fig_z)

            # Equity
            fig_eq, ax_eq = plt.subplots(figsize=(9, 2.8))
            ax_eq.plot(
                bt["equity"].index, bt["equity"].values, color="tab:purple", linewidth=1
            )
            ax_eq.set_title("Equity (residual PnL proxy)")
            ax_eq.grid(True, alpha=0.3)
            st.pyplot(fig_eq)

            # Y vs X scatter colored by time
            fig_sc, ax_sc = plt.subplots(figsize=(9, 3))
            t_idx = np.arange(len(y))
            sc = ax_sc.scatter(
                x.loc[y.index], y, c=t_idx, cmap="viridis", s=8, alpha=0.2
            )
            ax_sc.set_xlabel(f"{r['pair2']} Price")
            ax_sc.set_ylabel(f"{r['pair1']} Price")
            ax_sc.set_title("Y vs X Scatter (colored by time)")
            plt.colorbar(sc, ax=ax_sc, label="Time Index")
            ax_sc.grid(True, alpha=0.3)
            st.pyplot(fig_sc)

            # Trades table: pair entries and exits
            if bt["entries"] and bt["exits"]:
                n_trades = min(len(bt["entries"]), len(bt["exits"]))
                rows = []
                # Ensure beta series exist for lookup
                beta_kf_lookup = beta_kf
                alpha_kf_lookup = alpha_kf
                beta_r20_ma20_lookup = beta_r20_ma20
                # match the sizing used in backtest (default notional=10.0)
                notional_y_default = 10.0
                use_unit = sizing_mode == "1 unit of Y"
                # Precompute simple rolling vols and volumes
                vol_window = 20
                y_vol = y.pct_change().rolling(vol_window).std() * (vol_window**0.5)
                x_vol = x.pct_change().rolling(vol_window).std() * (vol_window**0.5)
                # If we have raw data available, we don't have volume series; set NaN
                y_volume = pd.Series(index=y.index, dtype=float)
                x_volume = pd.Series(index=x.index, dtype=float)

                for i in range(n_trades):
                    tin, _, z_in, side = bt["entries"][i]
                    tout, _, z_out, _ = bt["exits"][i]
                    try:
                        y_in = float(y.loc[tin])
                        x_in = float(x.loc[tin])
                        y_out = float(y.loc[tout])
                        x_out = float(x.loc[tout])
                    except Exception:
                        continue
                    beta_kf_in = (
                        float(beta_kf_lookup.loc[tin])
                        if tin in beta_kf_lookup.index
                        else np.nan
                    )
                    beta_kf_out = (
                        float(beta_kf_lookup.loc[tout])
                        if tout in beta_kf_lookup.index
                        else np.nan
                    )
                    alpha_kf_in = (
                        float(alpha_kf_lookup.loc[tin])
                        if tin in alpha_kf_lookup.index
                        else np.nan
                    )
                    alpha_kf_out = (
                        float(alpha_kf_lookup.loc[tout])
                        if tout in alpha_kf_lookup.index
                        else np.nan
                    )
                    beta_ma_in = (
                        float(beta_r20_ma20_lookup.loc[tin])
                        if tin in beta_r20_ma20_lookup.index
                        else np.nan
                    )
                    beta_ma_out = (
                        float(beta_r20_ma20_lookup.loc[tout])
                        if tout in beta_r20_ma20_lookup.index
                        else np.nan
                    )
                    # reconstruct quantities per backtest sizing
                    if use_unit:
                        qty_y = 1.0 if side > 0 else -1.0
                    else:
                        qty_y = (notional_y_default / max(1e-12, y_in)) * (
                            1.0 if side > 0 else -1.0
                        )
                    qty_x = -beta_kf_in * qty_y if np.isfinite(beta_kf_in) else np.nan
                    # per-asset PnL (fees assumed 0.0 in current UI)
                    pnl_y = qty_y * (y_out - y_in) if np.isfinite(qty_y) else np.nan
                    pnl_x = qty_x * (x_out - x_in) if np.isfinite(qty_x) else np.nan
                    total_pnl = (
                        (pnl_y + pnl_x)
                        if (np.isfinite(pnl_y) and np.isfinite(pnl_x))
                        else np.nan
                    )
                    # deltas (entry - exit) as requested
                    d_beta_kf = (
                        (beta_kf_in - beta_kf_out)
                        if (np.isfinite(beta_kf_in) and np.isfinite(beta_kf_out))
                        else np.nan
                    )
                    d_beta_ma = (
                        (beta_ma_in - beta_ma_out)
                        if (np.isfinite(beta_ma_in) and np.isfinite(beta_ma_out))
                        else np.nan
                    )
                    d_z = (
                        (z_out - z_in)
                        if (np.isfinite(z_in) and np.isfinite(z_out))
                        else np.nan
                    )
                    rows.append(
                        {
                            "entry_time": tin,
                            "exit_time": tout,
                            "side": int(side),
                            f"{r['pair1']} entry": y_in,
                            f"{r['pair2']} entry": x_in,
                            f"{r['pair1']} exit": y_out,
                            f"{r['pair2']} exit": x_out,
                            "β Kalman (entry)": beta_kf_in,
                            "β Kalman (exit)": beta_kf_out,
                            "Δβ Kalman (entry−exit)": d_beta_kf,
                            "β ROLL20 MA20 (entry)": beta_ma_in,
                            "β ROLL20 MA20 (exit)": beta_ma_out,
                            "Δβ ROLL20 MA20 (entry−exit)": d_beta_ma,
                            # requested diagnostics with asset-specific names
                            f"{r['pair1']} PnL": pnl_y,
                            f"{r['pair2']} PnL": pnl_x,
                            "Total PnL": total_pnl,
                            "zscore entry": z_in,
                            "zscore exit": z_out,
                            "Δzscore (exit−entry)": d_z,
                            "α Kalman (entry)": alpha_kf_in,
                            "α Kalman (exit)": alpha_kf_out,
                            f"{r['pair1']}/{r['pair2']} price entry": (
                                (y_in / x_in) if x_in != 0 else np.nan
                            ),
                            f"{r['pair1']}/{r['pair2']} price exit": (
                                (y_out / x_out) if x_out != 0 else np.nan
                            ),
                            # new columns: vols, volumes, beta uncertainty
                            f"{r['pair1']} vol": (
                                float(y_vol.loc[tin]) if tin in y_vol.index else np.nan
                            ),
                            f"{r['pair2']} vol": (
                                float(x_vol.loc[tin]) if tin in x_vol.index else np.nan
                            ),
                            f"β Kalman var (entry)": (
                                float(beta_var_kf.loc[tin])
                                if tin in beta_var_kf.index
                                else np.nan
                            ),
                            # diagnostics placeholders (merged from rich later if available)
                            "z_exit_fixed": np.nan,
                            "z_exit_dynamic": np.nan,
                            "resid_fixed_entry": np.nan,
                            "resid_fixed_exit": np.nan,
                            "resid_dynamic_exit": np.nan,
                        }
                    )
                if rows:
                    trades_df = pd.DataFrame(rows)
                    # If rich trades exist, merge them (augment, do not replace) to preserve asset-specific columns and styling
                    if bt.get("trades"):
                        rich = pd.DataFrame(bt["trades"]).copy()
                        # ensure time as datetime
                        for c in ["entry_time", "exit_time"]:
                            if c in rich.columns:
                                rich[c] = pd.to_datetime(rich[c])
                        # choose merge keys available in both frames
                        merge_keys = [
                            k
                            for k in ["entry_time", "exit_time", "side"]
                            if k in trades_df.columns and k in rich.columns
                        ]
                        if merge_keys:
                            trades_df = trades_df.merge(
                                rich, on=merge_keys, how="left", suffixes=("", "_r")
                            )
                        else:
                            # fallback: align by order
                            try:
                                m = min(len(trades_df), len(rich))
                                trades_df = pd.concat(
                                    [
                                        trades_df.iloc[:m].reset_index(drop=True),
                                        rich.iloc[:m].reset_index(drop=True),
                                    ],
                                    axis=1,
                                )
                            except Exception:
                                pass

                    # Compute requested per-pair metrics
                    try:
                        total = len(trades_df)
                        winners = trades_df[trades_df["pnl_total"] > 0]
                        losers = trades_df[trades_df["pnl_total"] <= 0]
                        hit_rate = (len(winners) / total) if total else float("nan")
                        # by side
                        long_mask = trades_df["side"] > 0
                        short_mask = trades_df["side"] < 0
                        hr_long = (
                            (trades_df[long_mask]["pnl_total"] > 0).mean()
                            if long_mask.any()
                            else float("nan")
                        )
                        hr_short = (
                            (trades_df[short_mask]["pnl_total"] > 0).mean()
                            if short_mask.any()
                            else float("nan")
                        )
                        # z-entry buckets
                        z = (
                            trades_df.get("abs_z_entry")
                            if "abs_z_entry" in trades_df.columns
                            else trades_df.get("zscore entry")
                        )
                        bucket_stats = {}
                        if z is not None:
                            bins = [2.0, 3.0, 4.0, float("inf")]
                            labels = ["[2,3)", "[3,4)", "[4,+)"]
                            try:
                                cats = pd.cut(z, bins=bins, labels=labels, right=False)
                                for lab in labels:
                                    mask = cats == lab
                                    if mask.any():
                                        bucket_stats[lab] = float(
                                            (
                                                trades_df.loc[mask, "pnl_total"] > 0
                                            ).mean()
                                        )
                                    else:
                                        bucket_stats[lab] = float("nan")
                            except Exception:
                                pass
                        # avg/median returns (money and pct if available)
                        avg_ret = (
                            float(trades_df["pnl_total"].mean())
                            if "pnl_total" in trades_df
                            else float("nan")
                        )
                        med_ret = (
                            float(trades_df["pnl_total"].median())
                            if "pnl_total" in trades_df
                            else float("nan")
                        )
                        avg_ret_pct = (
                            float(trades_df["ret_pct"].mean())
                            if "ret_pct" in trades_df
                            else float("nan")
                        )
                        med_ret_pct = (
                            float(trades_df["ret_pct"].median())
                            if "ret_pct" in trades_df
                            else float("nan")
                        )
                        # non-ergodic expectancy (log space): exp(mean log-return) - 1
                        exp_log = (
                            float(np.expm1(np.nanmean(trades_df.get("log_ret"))))
                            if "log_ret" in trades_df
                            else float("nan")
                        )
                        # holding time
                        avg_hold = (
                            float(trades_df["holding_bars"].mean())
                            if "holding_bars" in trades_df
                            else float("nan")
                        )
                        med_hold = (
                            float(trades_df["holding_bars"].median())
                            if "holding_bars" in trades_df
                            else float("nan")
                        )
                        # stops
                        n_stops = (
                            int(trades_df["stopped"].sum())
                            if "stopped" in trades_df
                            else 0
                        )
                        stop_rate = (n_stops / total) if total else float("nan")
                        avg_stop_loss = (
                            float(
                                trades_df.loc[
                                    trades_df.get("stopped", False) == True, "pnl_total"
                                ].mean()
                            )
                            if "stopped" in trades_df
                            else float("nan")
                        )
                        # beta/alpha drift by outcome
                        d_beta_win = (
                            float(winners["delta_beta"].mean())
                            if "delta_beta" in winners
                            else float("nan")
                        )
                        d_beta_loss = (
                            float(losers["delta_beta"].mean())
                            if "delta_beta" in losers
                            else float("nan")
                        )
                        d_alpha_win = (
                            float(winners["delta_alpha"].mean())
                            if "delta_alpha" in winners
                            else float("nan")
                        )
                        d_alpha_loss = (
                            float(losers["delta_alpha"].mean())
                            if "delta_alpha" in losers
                            else float("nan")
                        )

                        # Display compact summary
                        st.markdown("**Trade Metrics Summary**")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Trades", f"{total}")
                        c2.metric(
                            "Hit rate",
                            f"{hit_rate:.2%}" if np.isfinite(hit_rate) else "-",
                        )
                        c3.metric(
                            "Long HR", f"{hr_long:.2%}" if np.isfinite(hr_long) else "-"
                        )
                        c4.metric(
                            "Short HR",
                            f"{hr_short:.2%}" if np.isfinite(hr_short) else "-",
                        )
                        c5, c6, c7, c8 = st.columns(4)
                        c5.metric("Avg €", f"{avg_ret:.4f}")
                        c6.metric("Med €", f"{med_ret:.4f}")
                        c7.metric(
                            "Avg %",
                            f"{avg_ret_pct:.4%}" if np.isfinite(avg_ret_pct) else "-",
                        )
                        c8.metric(
                            "Non-erg. Exp.",
                            f"{exp_log:.4%}" if np.isfinite(exp_log) else "-",
                        )
                        c9, c10, c11 = st.columns(3)
                        c9.metric(
                            "Avg hold",
                            f"{avg_hold:.1f} bars" if np.isfinite(avg_hold) else "-",
                        )
                        c10.metric(
                            "Stops",
                            (
                                f"{n_stops} ({stop_rate:.1%})"
                                if np.isfinite(stop_rate)
                                else f"{n_stops}"
                            ),
                        )
                        c11.metric(
                            "Avg stop €",
                            (
                                f"{avg_stop_loss:.4f}"
                                if np.isfinite(avg_stop_loss)
                                else "-"
                            ),
                        )
                        # z-bucket summary line
                        if bucket_stats:
                            st.caption(
                                "Hit rate by |z_entry| bucket: "
                                + ", ".join(
                                    f"{k}: {v:.0%}" if np.isfinite(v) else f"{k}: -"
                                    for k, v in bucket_stats.items()
                                )
                            )
                        # beta/alpha drift by outcome
                        st.caption(
                            f"Δβ win/lose: {(d_beta_win if np.isfinite(d_beta_win) else float('nan')):.6f} / {(d_beta_loss if np.isfinite(d_beta_loss) else float('nan')):.6f}; "
                            f"Δα win/lose: {(d_alpha_win if np.isfinite(d_alpha_win) else float('nan')):.6f} / {(d_alpha_loss if np.isfinite(d_alpha_loss) else float('nan')):.6f}"
                        )
                    except Exception:
                        pass

                    # Reorder columns per requested grouping
                    y_name = r["pair1"]
                    x_name = r["pair2"]
                    # Backfill asset-specific price columns from generic rich fields if present
                    if (
                        "y_entry" in trades_df.columns
                        and f"{y_name} entry" in trades_df.columns
                    ):
                        trades_df[f"{y_name} entry"] = trades_df[f"{y_name} entry"].fillna(trades_df["y_entry"])  # type: ignore
                    if (
                        "x_entry" in trades_df.columns
                        and f"{x_name} entry" in trades_df.columns
                    ):
                        trades_df[f"{x_name} entry"] = trades_df[f"{x_name} entry"].fillna(trades_df["x_entry"])  # type: ignore
                    if (
                        "y_exit" in trades_df.columns
                        and f"{y_name} exit" in trades_df.columns
                    ):
                        trades_df[f"{y_name} exit"] = trades_df[f"{y_name} exit"].fillna(trades_df["y_exit"])  # type: ignore
                    if (
                        "x_exit" in trades_df.columns
                        and f"{x_name} exit" in trades_df.columns
                    ):
                        trades_df[f"{x_name} exit"] = trades_df[f"{x_name} exit"].fillna(trades_df["x_exit"])  # type: ignore
                    # Backfill zscore columns from rich data names if needed
                    if (
                        "zscore entry" not in trades_df.columns
                        and "z_entry" in trades_df.columns
                    ):
                        trades_df["zscore entry"] = trades_df["z_entry"]
                    if (
                        "zscore exit" not in trades_df.columns
                        and "z_exit" in trades_df.columns
                    ):
                        trades_df["zscore exit"] = trades_df["z_exit"]
                    ratio_entry_col = f"{y_name}/{x_name} price entry"
                    ratio_exit_col = f"{y_name}/{x_name} price exit"
                    # Ensure ratio columns exist
                    if ratio_entry_col not in trades_df.columns:
                        try:
                            trades_df[ratio_entry_col] = (
                                trades_df[f"{y_name} entry"]
                                / trades_df[f"{x_name} entry"]
                            )
                        except Exception:
                            pass
                    if ratio_exit_col not in trades_df.columns:
                        try:
                            trades_df[ratio_exit_col] = (
                                trades_df[f"{y_name} exit"]
                                / trades_df[f"{x_name} exit"]
                            )
                        except Exception:
                            pass
                    ordered_cols = [
                        "exit_time",
                        "entry_time",
                        "side",
                        "Total PnL",
                        "β Kalman (entry)",
                        "β Kalman (exit)",
                        "Δβ Kalman (entry−exit)",
                        "β ROLL20 MA20 (entry)",
                        "β ROLL20 MA20 (exit)",
                        "Δβ ROLL20 MA20 (entry−exit)",
                        "zscore entry",
                        "zscore exit",
                        "Δzscore (exit−entry)",
                        "α Kalman (entry)",
                        "α Kalman (exit)",
                        ratio_entry_col,
                        ratio_exit_col,
                        f"{y_name} entry",
                        f"{y_name} exit",
                        f"{y_name} PnL",
                        f"{x_name} entry",
                        f"{x_name} exit",
                        f"{x_name} PnL",
                        # additional rich columns requested
                        "exit_cause",
                        "stopped",
                        "holding_bars",
                        "delta_beta",
                        "delta_alpha",
                        "capital_entry",
                        "ret_pct",
                        "log_ret",
                        f"{y_name} vol",
                        f"{x_name} vol",
                        "β Kalman var (entry)",
                        # diagnostics
                        "z_exit_fixed",
                        "z_exit_dynamic",
                        "resid_fixed_entry",
                        "resid_fixed_exit",
                        "resid_dynamic_exit",
                    ]
                    # Restrict to ordered columns only
                    ordered_cols = [c for c in ordered_cols if c in trades_df.columns]
                    trades_df = trades_df[ordered_cols]

                    # Styling: color by sign for PnL and deltas
                    def _color_sign(val):
                        try:
                            v = float(val)
                        except Exception:
                            return ""
                        if np.isfinite(v):
                            if v > 0:
                                return "background-color: rgba(0, 128, 0, 0.15)"
                            if v < 0:
                                return "background-color: rgba(220, 20, 60, 0.18)"
                        return ""

                    sign_cols = [
                        "Total PnL",
                        f"{y_name} PnL",
                        f"{x_name} PnL",
                        "Δβ Kalman (entry−exit)",
                        "Δβ ROLL20 MA20 (entry−exit)",
                        "Δzscore (exit−entry)",
                    ]
                    sign_cols = [c for c in sign_cols if c in trades_df.columns]
                    styler = trades_df.style.applymap(
                        _color_sign, subset=sign_cols
                    ).format(precision=6)

                    st.markdown("**Trades**")
                    st.dataframe(styler, use_container_width=True)

        # Collect monetary equity for aggregation (no risk scaling)
        all_equity.append(bt["equity"])

    # Overall equity and metrics (monetary PnL sum across pairs)
    if all_equity:
        eq_df = pd.concat(all_equity, axis=1)
        # align and forward-fill within each series; leading NaNs -> 0 baseline
        eq_df = eq_df.ffill().fillna(0.0)
        combined_equity = eq_df.sum(axis=1)
        combined_ret = combined_equity.diff().fillna(0.0)
        # Metrics
        bars_per_year = (
            365.0 * 24.0
        )  # rough hourly default; index-specific estimate optional
        vol = (
            float(combined_ret.std() * (bars_per_year**0.5))
            if combined_ret.std() > 0
            else float("nan")
        )
        sharpe = (
            float(
                (combined_ret.mean() * bars_per_year)
                / (combined_ret.std() * (bars_per_year**0.5))
            )
            if combined_ret.std() > 0
            else float("nan")
        )
        peak = combined_equity.cummax()
        max_dd = float((combined_equity - peak).min())

        st.subheader("Overall Monetary PnL")
        fig_all, ax_all = plt.subplots(figsize=(10, 3))
        ax_all.plot(
            combined_equity.index, combined_equity.values, color="black", linewidth=1
        )
        ax_all.grid(True, alpha=0.3)
        st.pyplot(fig_all)

        m1, m2, m3 = st.columns(3)
        m1.metric("Sharpe", f"{sharpe:.2f}")
        m2.metric("Vol (ann)", f"{vol:.4f}")
        m3.metric("Max DD", f"{max_dd:.4f}")

        st.subheader("Per-pair Backtest Metrics")
        st.dataframe(pd.DataFrame(per_pair_metrics), use_container_width=True)

        # Overall trade metrics summary (aggregated across pairs)
        if all_trades_records:
            try:
                agg = pd.concat(all_trades_records, ignore_index=True)
                total_tr = len(agg)
                winners = agg[agg["pnl_total"] > 0]
                losers = agg[agg["pnl_total"] <= 0]
                hit_rate = (len(winners) / total_tr) if total_tr else float("nan")
                # by side
                long_mask = agg["side"] > 0
                short_mask = agg["side"] < 0
                hr_long = (
                    (agg[long_mask]["pnl_total"] > 0).mean()
                    if long_mask.any()
                    else float("nan")
                )
                hr_short = (
                    (agg[short_mask]["pnl_total"] > 0).mean()
                    if short_mask.any()
                    else float("nan")
                )
                # z-entry buckets
                z = (
                    agg.get("abs_z_entry")
                    if "abs_z_entry" in agg.columns
                    else agg.get("z_entry")
                )
                bucket_stats = {}
                if z is not None:
                    bins = [2.0, 3.0, 4.0, float("inf")]
                    labels = ["[2,3)", "[3,4)", "[4,+)"]
                    try:
                        cats = pd.cut(z, bins=bins, labels=labels, right=False)
                        for lab in labels:
                            mask = cats == lab
                            if mask.any():
                                bucket_stats[lab] = float(
                                    (agg.loc[mask, "pnl_total"] > 0).mean()
                                )
                            else:
                                bucket_stats[lab] = float("nan")
                    except Exception:
                        pass
                # returns
                avg_ret = (
                    float(agg["pnl_total"].mean())
                    if "pnl_total" in agg
                    else float("nan")
                )
                med_ret = (
                    float(agg["pnl_total"].median())
                    if "pnl_total" in agg
                    else float("nan")
                )
                avg_ret_pct = (
                    float(agg["ret_pct"].mean()) if "ret_pct" in agg else float("nan")
                )
                # non-ergodic expectancy
                exp_log = (
                    float(np.expm1(np.nanmean(agg.get("log_ret"))))
                    if "log_ret" in agg
                    else float("nan")
                )
                # holding & stops
                avg_hold = (
                    float(agg["holding_bars"].mean())
                    if "holding_bars" in agg
                    else float("nan")
                )
                n_stops = int(agg["stopped"].sum()) if "stopped" in agg else 0
                stop_rate = (n_stops / total_tr) if total_tr else float("nan")
                avg_stop_loss = (
                    float(
                        agg.loc[agg.get("stopped", False) == True, "pnl_total"].mean()
                    )
                    if "stopped" in agg
                    else float("nan")
                )
                # beta/alpha drift
                d_beta_win = (
                    float(winners["delta_beta"].mean())
                    if "delta_beta" in winners
                    else float("nan")
                )
                d_beta_loss = (
                    float(losers["delta_beta"].mean())
                    if "delta_beta" in losers
                    else float("nan")
                )
                d_alpha_win = (
                    float(winners["delta_alpha"].mean())
                    if "delta_alpha" in winners
                    else float("nan")
                )
                d_alpha_loss = (
                    float(losers["delta_alpha"].mean())
                    if "delta_alpha" in losers
                    else float("nan")
                )

                st.subheader("Overall Trade Metrics Summary")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Trades", f"{total_tr}")
                c2.metric(
                    "Hit rate", f"{hit_rate:.2%}" if np.isfinite(hit_rate) else "-"
                )
                c3.metric("Long HR", f"{hr_long:.2%}" if np.isfinite(hr_long) else "-")
                c4.metric(
                    "Short HR", f"{hr_short:.2%}" if np.isfinite(hr_short) else "-"
                )
                c5, c6, c7, c8 = st.columns(4)
                c5.metric("Avg €", f"{avg_ret:.4f}")
                c6.metric("Med €", f"{med_ret:.4f}")
                c7.metric(
                    "Avg %", f"{avg_ret_pct:.4%}" if np.isfinite(avg_ret_pct) else "-"
                )
                c8.metric(
                    "Non-erg. Exp.", f"{exp_log:.4%}" if np.isfinite(exp_log) else "-"
                )
                c9, c10, c11 = st.columns(3)
                c9.metric(
                    "Avg hold", f"{avg_hold:.1f} bars" if np.isfinite(avg_hold) else "-"
                )
                c10.metric(
                    "Stops",
                    (
                        f"{n_stops} ({stop_rate:.1%})"
                        if np.isfinite(stop_rate)
                        else f"{n_stops}"
                    ),
                )
                c11.metric(
                    "Avg stop €",
                    f"{avg_stop_loss:.4f}" if np.isfinite(avg_stop_loss) else "-",
                )
                if bucket_stats:
                    st.caption(
                        "Hit rate by |z_entry| bucket: "
                        + ", ".join(
                            f"{k}: {v:.0%}" if np.isfinite(v) else f"{k}: -"
                            for k, v in bucket_stats.items()
                        )
                    )
                st.caption(
                    f"Δβ win/lose: {(d_beta_win if np.isfinite(d_beta_win) else float('nan')):.6f} / {(d_beta_loss if np.isfinite(d_beta_loss) else float('nan')):.6f}; "
                    f"Δα win/lose: {(d_alpha_win if np.isfinite(d_alpha_win) else float('nan')):.6f} / {(d_alpha_loss if np.isfinite(d_alpha_loss) else float('nan')):.6f}"
                )
            except Exception:
                pass
    else:
        st.info("No pairs selected by the current filters.")


if __name__ == "__main__":
    main()
