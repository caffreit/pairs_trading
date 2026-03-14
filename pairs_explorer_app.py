import glob
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib as mpl
import seaborn as sns
from statsmodels.tsa.stattools import coint, adfuller, kpss, acf
from statsmodels.graphics.tsaplots import plot_acf

try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:
    ARIMA = None
try:
    from statsmodels.tsa.ar_model import AutoReg
except Exception:
    AutoReg = None

try:
    from statsmodels.tsa.stattools import phillips_perron  # statsmodels >= 0.14

    HAS_PP = True
    HAS_ARCH_PP = False
except Exception:
    HAS_PP = False
    try:
        from arch.unitroot import PhillipsPerron  # fallback

        HAS_ARCH_PP = True
    except Exception:
        HAS_ARCH_PP = False
from statsmodels.stats.diagnostic import acorr_ljungbox
from matplotlib.collections import LineCollection
import statsmodels.api as sm


def _estimate_bars_per_year(idx: pd.DatetimeIndex) -> float:
    try:
        diffs = idx.to_series().diff().dropna().dt.total_seconds()
        med = float(diffs.median())
        if med <= 0:
            return 1.0
        return 365.0 * 24.0 * 3600.0 / med
    except Exception:
        return 1.0


def backtest_kalman_zscore(
    y: pd.Series,
    x: pd.Series,
    z_entry: float = 2.0,
    z_exit: float = 0.5,
    z_stop: float = 3.0,
    time_stop_mult: float = 2.0,
    notional_y: float = 10.0,
    fee_bps: float = 0.0,
    sizing_mode: str = "notional_y",  # "notional_y" or "unit_y"
    exit_z_source: str = "fixed_entry_beta",  # "dynamic" or "fixed_entry_beta"
    vol_adaptive_stop: bool = False,
    vol_window: int = 20,
    z_norm_window: int = 100,
):
    # Compute Kalman residual and z-score
    alpha_kf, beta_kf = compute_kalman_alpha_beta(y, x)
    resid = (y - beta_kf * x - alpha_kf).dropna()
    # Causal z-standardization (rolling mean/std with 1-bar lookback)
    mu_dyn = resid.rolling(z_norm_window).mean().shift(1)
    std_dyn = resid.rolling(z_norm_window).std().shift(1)
    z = (resid - mu_dyn) / std_dyn.replace(0, np.nan)

    # Backtest loop (realized PnL on entry/exit only)
    idx = resid.index
    position = 0  # +1 long spread, -1 short spread
    bars_in_trade = 0
    equity_vals = [0.0]
    entries = []
    exits = []
    trades = []  # rich per-trade records appended at exit
    pos_series = []
    qty_y = 0.0
    qty_x = 0.0
    y_entry_px = None
    x_entry_px = None
    z_entry_val = None
    resid_fixed_entry_val = None
    # Re-entry guard after stop-loss exit: block new entries until |z| < z_entry
    block_reentry_after_stop = False

    # helpers to cache per-trade fixed z normalization
    fixed_mu_at_entry = None
    fixed_std_at_entry = None
    # rolling std of dynamic residual (for vol-adaptive stop), causal
    resid_dyn = resid
    roll_std = resid_dyn.rolling(vol_window).std().shift(1).fillna(resid_dyn.std())

    for t in range(1, len(idx)):
        z_val = z.iloc[t]
        if not np.isfinite(z_val):
            equity_vals.append(equity_vals[-1])
            pos_series.append(position)
            continue
        z_t = float(z_val)
        d_y = float(y.iloc[t] - y.iloc[t - 1])
        d_x = float(x.iloc[t] - x.iloc[t - 1])

        # No per-bar accrual; equity changes only on entry (fees) and exit (realized PnL + fees)
        equity_vals.append(equity_vals[-1])

        # Manage exits
        exit_now = False
        stop_triggered = False
        if position != 0:
            bars_in_trade += 1
            # exit check uses fixed-entry z if available, else dynamic
            if (
                exit_z_source == "fixed_entry_beta"
                and y_entry_px is not None
                and x_entry_px is not None
            ):
                resid_fixed_t = (
                    float(y.iloc[t])
                    - (beta_entry_val * float(x.iloc[t]))
                    - alpha_entry_val
                )
                if fixed_std_at_entry is None or fixed_std_at_entry == 0:
                    z_eval_exit = 0.0
                else:
                    z_eval_exit = (
                        resid_fixed_t - (fixed_mu_at_entry or 0.0)
                    ) / fixed_std_at_entry
                z_exit_fixed_val = float(z_eval_exit)
            else:
                z_eval_exit = z_t
                # compute fixed z for diagnostics if possible
                if (
                    y_entry_px is not None
                    and x_entry_px is not None
                    and fixed_std_at_entry not in (None, 0)
                ):
                    resid_fixed_t = (
                        float(y.iloc[t])
                        - (beta_entry_val * float(x.iloc[t]))
                        - alpha_entry_val
                    )
                    z_exit_fixed_val = float(
                        (resid_fixed_t - (fixed_mu_at_entry or 0.0))
                        / fixed_std_at_entry
                    )
                else:
                    z_exit_fixed_val = float("nan")
            if abs(z_eval_exit) <= z_exit:
                exit_now = True
            # stop check uses dynamic z, optionally vol-adaptive threshold
            effective_stop = z_stop
            if vol_adaptive_stop and fixed_std_at_entry not in (None, 0):
                cur_std = float(roll_std.iloc[t])
                base_std = float(fixed_std_at_entry)
                ratio = cur_std / max(1e-12, base_std)
                if ratio > 1.0:
                    effective_stop = z_stop * ratio
            if abs(z_t) >= effective_stop:
                exit_now = True
                stop_triggered = True
            if bars_in_trade >= int(max(1, time_stop_mult * len(idx) * 0.0)):
                pass
        if position != 0 and exit_now:
            # Realized PnL at exit
            y_exit_px = float(y.iloc[t])
            x_exit_px = float(x.iloc[t])
            realized = qty_y * (y_exit_px - y_entry_px) + qty_x * (
                x_exit_px - x_entry_px
            )
            fee = (fee_bps / 10000.0) * (
                abs(qty_y) * y_exit_px + abs(qty_x) * x_exit_px
            )
            equity_vals[-1] += realized - fee
            exits.append((idx[t], resid.iloc[t], z_t, position))
            # Build rich trade record
            entry_ts = idx[t - bars_in_trade] if bars_in_trade > 0 else idx[t]
            exit_ts = idx[t]
            entry_side = position
            capital_entry = (
                abs(qty_y) * float(y_entry_px) + abs(qty_x) * float(x_entry_px)
                if y_entry_px is not None and x_entry_px is not None
                else float("nan")
            )
            ret_pct = (
                (realized - fee) / capital_entry
                if capital_entry and capital_entry > 0
                else float("nan")
            )
            # log-return for non-ergodic expectancy
            log_ret = float("nan")
            try:
                if np.isfinite(ret_pct) and ret_pct > -0.999999:
                    log_ret = float(np.log1p(ret_pct))
            except Exception:
                pass
            # entry/exit kalman params
            beta_exit_val = float(beta_kf.iloc[t]) if t < len(beta_kf) else float("nan")
            alpha_exit_val = (
                float(alpha_kf.iloc[t]) if t < len(alpha_kf) else float("nan")
            )
            d_beta = (
                (beta_entry_val - beta_exit_val)
                if ("beta_entry_val" in locals() and np.isfinite(beta_exit_val))
                else float("nan")
            )
            d_alpha = (
                (alpha_entry_val - alpha_exit_val)
                if ("alpha_entry_val" in locals() and np.isfinite(alpha_exit_val))
                else float("nan")
            )
            # residual diagnostics
            resid_dynamic_exit = (
                float(resid.iloc[t]) if np.isfinite(resid.iloc[t]) else float("nan")
            )
            resid_fixed_exit = (
                float(resid_fixed_t) if "resid_fixed_t" in locals() else float("nan")
            )
            z_exit_dynamic_val = float(z_t)
            trades.append(
                {
                    "entry_time": entry_ts,
                    "exit_time": exit_ts,
                    "side": int(entry_side),
                    "pnl_total": float(realized - fee),
                    "pnl_y": float(qty_y * (y_exit_px - y_entry_px)),
                    "pnl_x": float(qty_x * (x_exit_px - x_entry_px)),
                    "y_entry": float(y_entry_px),
                    "x_entry": float(x_entry_px),
                    "y_exit": float(y_exit_px),
                    "x_exit": float(x_exit_px),
                    "z_entry": (
                        float(z_entry_val) if z_entry_val is not None else float("nan")
                    ),
                    "z_exit": float(z_t),
                    "z_exit_dynamic": z_exit_dynamic_val,
                    "z_exit_fixed": (
                        float(z_exit_fixed_val)
                        if "z_exit_fixed_val" in locals()
                        else float("nan")
                    ),
                    "abs_z_entry": (
                        abs(float(z_entry_val))
                        if z_entry_val is not None
                        else float("nan")
                    ),
                    "exit_cause": "stop" if stop_triggered else "z_exit",
                    "stopped": bool(stop_triggered),
                    "holding_bars": int(bars_in_trade),
                    "beta_entry": (
                        float(beta_entry_val)
                        if "beta_entry_val" in locals()
                        else float("nan")
                    ),
                    "beta_exit": beta_exit_val,
                    "alpha_entry": (
                        float(alpha_entry_val)
                        if "alpha_entry_val" in locals()
                        else float("nan")
                    ),
                    "alpha_exit": alpha_exit_val,
                    "delta_beta": d_beta,
                    "delta_alpha": d_alpha,
                    "resid_fixed_entry": (
                        float(resid_fixed_entry_val)
                        if resid_fixed_entry_val is not None
                        else float("nan")
                    ),
                    "resid_fixed_exit": resid_fixed_exit,
                    "resid_dynamic_exit": resid_dynamic_exit,
                    "capital_entry": float(capital_entry),
                    "ret_pct": float(ret_pct) if np.isfinite(ret_pct) else float("nan"),
                    "log_ret": float(log_ret) if np.isfinite(log_ret) else float("nan"),
                }
            )
            position = 0
            qty_y = 0.0
            qty_x = 0.0
            y_entry_px = None
            x_entry_px = None
            z_entry_val = None
            resid_fixed_entry_val = None
            bars_in_trade = 0
            # If this exit was triggered by stop, enable re-entry block
            if stop_triggered:
                block_reentry_after_stop = True

        # Entries
        if position == 0:
            # Apply re-entry guard: require |z| < z_entry at least once after a stop exit
            if block_reentry_after_stop:
                if abs(z_t) < z_entry:
                    # Clear the block, but do not enter on this bar; wait for a fresh signal
                    block_reentry_after_stop = False
                # Skip entry checks this bar while blocked or just cleared
                pos_series.append(position)
                continue
            if z_t <= -z_entry:
                position = 1
                bars_in_trade = 0
                if sizing_mode == "unit_y":
                    qty_y = 1.0
                else:
                    qty_y = notional_y / max(1e-12, float(y.iloc[t]))
                qty_x = -float(beta_kf.iloc[t]) * qty_y
                fee = (fee_bps / 10000.0) * (
                    abs(qty_y) * float(y.iloc[t]) + abs(qty_x) * float(x.iloc[t])
                )
                equity_vals[-1] -= fee
                y_entry_px = float(y.iloc[t])
                x_entry_px = float(x.iloc[t])
                # capture entry-time kalman parameters to support fixed-entry exit
                alpha_entry_val = float(alpha_kf.iloc[t])
                beta_entry_val = float(beta_kf.iloc[t])
                z_entry_val = float(z_t)
                if exit_z_source == "fixed_entry_beta":
                    resid_fixed_series = (
                        y - (beta_entry_val * x) - alpha_entry_val
                    ).dropna()
                    # pre-entry only, tail window
                    hist = resid_fixed_series.loc[: idx[t]].iloc[:-1]
                    hist_tail = hist.tail(z_norm_window)
                    fixed_mu_at_entry = (
                        float(hist_tail.mean()) if len(hist_tail) else 0.0
                    )
                    std_val = float(hist_tail.std()) if len(hist_tail) else 0.0
                    fixed_std_at_entry = std_val if std_val != 0 else 1.0
                    # residual at entry (fixed params)
                    resid_fixed_entry_val = float(
                        float(y.iloc[t])
                        - beta_entry_val * float(x.iloc[t])
                        - alpha_entry_val
                    )
                entries.append((idx[t], resid.iloc[t], z_t, 1))
            elif z_t >= z_entry:
                position = -1
                bars_in_trade = 0
                if sizing_mode == "unit_y":
                    qty_y = -1.0
                else:
                    qty_y = -notional_y / max(1e-12, float(y.iloc[t]))
                qty_x = -float(beta_kf.iloc[t]) * qty_y
                fee = (fee_bps / 10000.0) * (
                    abs(qty_y) * float(y.iloc[t]) + abs(qty_x) * float(x.iloc[t])
                )
                equity_vals[-1] -= fee
                y_entry_px = float(y.iloc[t])
                x_entry_px = float(x.iloc[t])
                alpha_entry_val = float(alpha_kf.iloc[t])
                beta_entry_val = float(beta_kf.iloc[t])
                z_entry_val = float(z_t)
                if exit_z_source == "fixed_entry_beta":
                    resid_fixed_series = (
                        y - (beta_entry_val * x) - alpha_entry_val
                    ).dropna()
                    hist = resid_fixed_series.loc[: idx[t]].iloc[:-1]
                    hist_tail = hist.tail(z_norm_window)
                    fixed_mu_at_entry = (
                        float(hist_tail.mean()) if len(hist_tail) else 0.0
                    )
                    std_val = float(hist_tail.std()) if len(hist_tail) else 0.0
                    fixed_std_at_entry = std_val if std_val != 0 else 1.0
                    resid_fixed_entry_val = float(
                        float(y.iloc[t])
                        - beta_entry_val * float(x.iloc[t])
                        - alpha_entry_val
                    )
                entries.append((idx[t], resid.iloc[t], z_t, -1))

        pos_series.append(position)

    pnl_series = pd.Series(equity_vals[1:], index=idx[1:], name="equity")
    pos_out = pd.Series(pos_series, index=idx[1:], name="position")

    # Metrics (simple annualization)
    ret = pnl_series.diff().fillna(0.0)
    bars_per_year = _estimate_bars_per_year(idx)
    vol = float(ret.std() * (bars_per_year**0.5)) if ret.std() > 0 else float("nan")
    sharpe = (
        float((ret.mean() * bars_per_year) / (ret.std() * (bars_per_year**0.5)))
        if ret.std() > 0
        else float("nan")
    )
    peak = pnl_series.cummax()
    drawdown = pnl_series - peak
    max_dd = float(drawdown.min())
    ann_return = float(ret.mean() * bars_per_year)

    metrics = {
        "Ann. return": ann_return,
        "Sharpe": sharpe,
        "Max DD": max_dd,
        "Trades": len(exits),
    }

    return {
        "resid": resid,
        "z": z,
        "entries": entries,
        "exits": exits,
        "trades": trades,
        "equity": pnl_series,
        "position": pos_out,
        "metrics": metrics,
    }


@st.cache_data(show_spinner=False)
def load_latest_price_matrix():
    data_files = glob.glob("binance_90day_top30_*.csv") + glob.glob(
        "binance_365day_top100_*.csv"
    )
    if not data_files:
        return None, None
    # Pick newest by modification time (not by filename)
    try:
        latest_file = max(data_files, key=lambda p: Path(p).stat().st_mtime)
    except Exception:
        latest_file = max(data_files)
    df = pd.read_csv(latest_file)
    df["datetime"] = pd.to_datetime(df["datetime"])
    price_matrix = df.pivot(index="datetime", columns="symbol", values="close")
    # Drop stablecoin bases entirely (keep USDT-quoted non-stable bases)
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
    for c in price_matrix.columns:
        sym = str(c)
        base = sym.split("/")[0].upper() if "/" in sym else sym.upper()
        if base in stable_set:
            drop_cols.append(c)
    if drop_cols:
        price_matrix = price_matrix.drop(columns=drop_cols)
    # keep columns with >=80% data
    min_points = int(len(price_matrix) * 0.8)
    keep = [
        c for c in price_matrix.columns if price_matrix[c].notna().sum() >= min_points
    ]
    price_matrix = price_matrix[keep].ffill().dropna()
    return latest_file, price_matrix


def calc_pair_metrics(y: pd.Series, x: pd.Series) -> dict:
    idx = y.index.intersection(x.index)
    y = y.loc[idx].dropna()
    x = x.loc[idx].dropna()
    idx = y.index.intersection(x.index)
    y = y.loc[idx]
    x = x.loc[idx]
    if len(y) < 50:
        return {"n": len(y)}
    # correlation on log returns
    log_ret = np.log(
        pd.concat([y, x], axis=1) / pd.concat([y, x], axis=1).shift(1)
    ).dropna()
    corr = float(log_ret.iloc[:, 0].corr(log_ret.iloc[:, 1]))
    # cointegration
    try:
        cstat, pval, crits = coint(y, x)
    except Exception:
        cstat, pval, crits = np.nan, np.nan, (np.nan, np.nan, np.nan)
    # hedge ratio via OLS
    X = sm.add_constant(x.values)
    model = sm.OLS(y.values, X).fit()
    intercept = float(model.params[0])
    beta = float(model.params[1])
    r2 = float(model.rsquared)
    error = y - beta * x - intercept
    z = (error - error.mean()) / (error.std() if error.std() != 0 else 1.0)
    return {
        "n": len(y),
        "corr": corr,
        "pval": pval,
        "coint_stat": cstat,
        "coint_crits": {"1%": crits[0], "5%": crits[1], "10%": crits[2]},
        "beta": beta,
        "alpha": intercept,
        "r2": r2,
        "error": error,
        "z": z,
        "y": y,
        "x": x,
    }


@st.cache_data(show_spinner=True)
def build_pairs_metrics_table(
    price_matrix: pd.DataFrame,
    use_no_ffill: bool = False,
    latest_file_path: str | None = None,
    train_frac: float = 1.0,
) -> pd.DataFrame:
    """Compute high-level metrics for all pairs (cached).

    Returns a DataFrame with columns:
    direction, pair1, pair2, correlation, abs_correlation, Coint. p-value,
    Coint. p-value (reverse), beta, r_squared, n, ADF p-value, KPSS p-value,
    PP p-value, AR1_phi, half_life, EG_flag, ADF_flag, KPSS_flag, PP_flag
    """
    # Choose base dataframe for pair computations
    base_df = price_matrix
    if use_no_ffill and latest_file_path:
        try:
            raw = pd.read_csv(latest_file_path)
            raw["datetime"] = pd.to_datetime(raw["datetime"])
            piv = raw.pivot(index="datetime", columns="symbol", values="close")
            drop_cols_nf = [c for c in piv.columns if "FDUSD" in str(c).upper()]
            if drop_cols_nf:
                piv = piv.drop(columns=drop_cols_nf)
            base_df = piv
        except Exception:
            base_df = price_matrix

    # Restrict to training subset (first train_frac of rows)
    if 0.0 < train_frac < 1.0 and len(base_df) > 0:
        split_idx = int(len(base_df) * train_frac)
        split_idx = max(split_idx, 10)
        base_df = base_df.iloc[:split_idx]

    # Correlation on log returns from chosen base_df
    log_returns = np.log(base_df / base_df.shift(1)).dropna()
    corr_matrix = log_returns.corr()

    # Collect pairs
    pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            s1 = cols[i]
            s2 = cols[j]
            c = float(corr_matrix.iloc[i, j])
            pairs.append(
                {
                    "pair1": s1,
                    "pair2": s2,
                    "correlation": c,
                    "abs_correlation": abs(c),
                }
            )

    pairs_df = pd.DataFrame(pairs).sort_values("abs_correlation", ascending=False)

    rows = []
    for _, row in pairs_df.iterrows():
        s1 = row["pair1"]
        s2 = row["pair2"]
        y = base_df[s1].dropna()
        x = base_df[s2].dropna()
        idx = y.index.intersection(x.index)
        y = y.loc[idx]
        x = x.loc[idx]
        n = int(len(y))

        pval = np.nan
        pval_rev = np.nan
        beta = np.nan
        r2 = np.nan
        # Engle–Granger
        try:
            _cstat, pval, _cv = coint(y, x)
        except Exception:
            pass
        # OLS fit for beta/r2 (reported), but use Kalman residuals for tests
        try:
            X = sm.add_constant(x.values)
            model = sm.OLS(y.values, X).fit()
            beta = float(model.params[1])
            r2 = float(model.rsquared)
        except Exception:
            pass
        # Kalman residuals
        try:
            a_kf, b_kf = compute_kalman_alpha_beta(y, x)
            resid = (y - (b_kf * x) - a_kf).dropna()
        except Exception:
            resid = pd.Series(dtype=float)
        try:
            _cstat_r, pval_rev, _cv_r = coint(x, y)
        except Exception:
            pass
        # ADF (autolag=AIC)
        adf_p = np.nan
        try:
            if len(resid) > 20:
                adf_p = float(adfuller(resid.dropna(), autolag="AIC")[1])
        except Exception:
            pass
        # KPSS (level)
        kpss_p = np.nan
        try:
            if len(resid) > 20:
                kpss_p = float(kpss(resid.dropna(), regression="c")[1])
        except Exception:
            pass
        # Phillips–Perron
        pp_p = np.nan
        try:
            from statsmodels.tsa.stattools import phillips_perron as _pp

            if len(resid) > 20:
                _, pp_p, *_ = _pp(resid.dropna())
        except Exception:
            try:
                if len(resid) > 20:
                    from arch.unitroot import PhillipsPerron

                    _ppres = PhillipsPerron(resid.dropna())
                    pp_p = float(_ppres.pvalue)
            except Exception:
                pass
        # AR(1) phi and half-life on residual
        ar1_phi = np.nan
        half_life = np.nan
        try:
            series_centered = resid - resid.mean()
            if len(series_centered) > 20:
                if ARIMA is not None:
                    ar1_res = ARIMA(series_centered, order=(1, 0, 0), trend="n").fit()
                    ar1_phi = float(
                        getattr(ar1_res, "arparams", [ar1_res.params[0]])[0]
                    )
                elif AutoReg is not None:
                    ar1_res = AutoReg(series_centered, lags=1, old_names=False).fit()
                    ar1_phi = float(ar1_res.params[1])
                if 0 < abs(ar1_phi) < 1:
                    half_life = float(np.log(2) / (-np.log(abs(ar1_phi))))
        except Exception:
            pass

        rows.append(
            {
                "direction": f"{s1} ~ {s2}",
                "pair1": s1,
                "pair2": s2,
                "correlation": float(row["correlation"]),
                "abs_correlation": float(row["abs_correlation"]),
                "Coint. p-value": pval,
                "Coint. p-value (reverse)": pval_rev,
                "beta": beta,
                "r_squared": r2,
                "n": n,
                "ADF p-value": adf_p,
                "KPSS p-value": kpss_p,
                "PP p-value": pp_p,
                "AR1_phi": ar1_phi,
                "half_life": half_life,
                "EG_flag": bool(pval < 0.05) if pd.notna(pval) else False,
                "ADF_flag": bool(adf_p < 0.05) if pd.notna(adf_p) else False,
                "KPSS_flag": bool(kpss_p > 0.05) if pd.notna(kpss_p) else False,
                "PP_flag": bool(pp_p < 0.05) if pd.notna(pp_p) else False,
            }
        )

    return pd.DataFrame(rows)


def compute_rolling_ols(y: pd.Series, x: pd.Series, window: int = 100):
    index = y.index
    alpha_vals = np.full(len(index), np.nan)
    beta_vals = np.full(len(index), np.nan)

    yv = y.values
    xv = x.values
    for t in range(window - 1, len(index)):
        y_win = yv[t - window + 1 : t + 1]
        x_win = xv[t - window + 1 : t + 1]
        X = np.column_stack([np.ones(window), x_win])
        try:
            params = np.linalg.lstsq(X, y_win, rcond=None)[0]
            alpha_vals[t] = params[0]
            beta_vals[t] = params[1]
        except Exception:
            pass

    return (
        pd.Series(alpha_vals, index=index, name="alpha_roll"),
        pd.Series(beta_vals, index=index, name="beta_roll"),
    )


def compute_kalman_alpha_beta(
    y: pd.Series,
    x: pd.Series,
    q_alpha: float = 1e-7,
    q_beta: float = 1e-7,
    r_obs: float = 1e-3,
):
    idx = y.index
    yv = y.values.astype(float)
    xv = x.values.astype(float)

    theta = np.array([0.0, 1.0])
    P = np.eye(2)
    Q = np.diag([q_alpha, q_beta])
    R = r_obs

    alpha_list = []
    beta_list = []

    for yt, xt in zip(yv, xv):
        theta_pred = theta
        P_pred = P + Q

        H = np.array([[1.0, xt]])
        S = H @ P_pred @ H.T + R
        K = (P_pred @ H.T) / S
        y_pred = H @ theta_pred
        innov = yt - y_pred[0]

        theta = theta_pred + (K.flatten() * innov)
        P = (np.eye(2) - K @ H) @ P_pred

        alpha_list.append(theta[0])
        beta_list.append(theta[1])

    return (
        pd.Series(alpha_list, index=idx, name="alpha_kf"),
        pd.Series(beta_list, index=idx, name="beta_kf"),
    )


def compute_kalman_alpha_beta_with_var(
    y: pd.Series,
    x: pd.Series,
    q_alpha: float = 1e-7,
    q_beta: float = 1e-7,
    r_obs: float = 1e-3,
):
    """
    Kalman filter with per-step parameter covariance tracking.
    Returns alpha_t, beta_t, and Var(beta_t).
    """
    idx = y.index
    yv = y.values.astype(float)
    xv = x.values.astype(float)

    theta = np.array([0.0, 1.0])
    P = np.eye(2)
    Q = np.diag([q_alpha, q_beta])
    R = r_obs

    alpha_list: list[float] = []
    beta_list: list[float] = []
    beta_var_list: list[float] = []

    for yt, xt in zip(yv, xv):
        theta_pred = theta
        P_pred = P + Q

        H = np.array([[1.0, xt]])
        S = H @ P_pred @ H.T + R
        K = (P_pred @ H.T) / S
        y_pred = H @ theta_pred
        innov = yt - y_pred[0]

        theta = theta_pred + (K.flatten() * innov)
        P = (np.eye(2) - K @ H) @ P_pred

        alpha_list.append(theta[0])
        beta_list.append(theta[1])
        beta_var_list.append(float(P[1, 1]))

    return (
        pd.Series(alpha_list, index=idx, name="alpha_kf"),
        pd.Series(beta_list, index=idx, name="beta_kf"),
        pd.Series(beta_var_list, index=idx, name="beta_var_kf"),
    )


def main():
    st.set_page_config(page_title="Crypto Pairs Explorer", layout="wide")
    st.title("Crypto Pairs Explorer")
    st.caption("Interactively explore correlation, cointegration, spread and z-score")

    latest_file, price_matrix = load_latest_price_matrix()
    if price_matrix is None:
        st.error("No data files found. Please run the data collector first.")
        return

    st.sidebar.success(f"Using: {latest_file}")

    # Diagnostics controls
    st.sidebar.header("Tests & Diagnostics")
    disable_ffill = st.sidebar.checkbox(
        "Disable forward-fill for selected pair",
        value=False,
        help="Rebuild the selected pair from raw data without forward-filling gaps.",
    )
    adf_mode = st.sidebar.radio(
        "ADF lags",
        ["Auto (AIC)", "Auto (BIC)", "Manual"],
        index=0,
        help="Controls lag selection for the ADF test on the error (spread).",
    )
    adf_manual_lag = None
    adf_autolag = "AIC"
    if adf_mode == "Auto (BIC)":
        adf_autolag = "BIC"
    elif adf_mode == "Manual":
        adf_autolag = None
        adf_manual_lag = st.sidebar.slider(
            "Manual ADF max lag", min_value=0, max_value=40, value=10, step=1
        )

    with st.sidebar.expander("What is Kalman β?", expanded=False):
        st.markdown(
            "Kalman hedge ratio models a time-varying relation yₜ = αₜ + βₜ xₜ + εₜ,\n"
            "with a random walk for parameters: [αₜ, βₜ]ᵀ = [αₜ₋₁, βₜ₋₁]ᵀ + wₜ.\n"
            "A Kalman filter updates the parameter vector each step using the new observation, \n"
            "tuned by process noise q (for α, β) and observation noise r."
        )
    use_kalman_diag = st.sidebar.checkbox(
        "Use Kalman residuals for diagnostics",
        value=False,
        help="Run ADF/KPSS/PP, ACF, and Ljung–Box on residuals from y − αₜ − βₜxₜ.",
    )
    z_source = st.sidebar.radio(
        "Z-score source",
        ["Raw residual", "AR(1) innovations"],
        index=0,
        help="Plot z-score from chosen residual source.",
    )

    symbols = sorted(price_matrix.columns.tolist())

    # Pair selection (no search bar)
    left, right = st.columns(2)
    with left:
        x_symbol = st.selectbox("X symbol", symbols, index=0)
    with right:
        y_symbol = st.selectbox("Y symbol", symbols, index=1 if len(symbols) > 1 else 0)

    if disable_ffill:
        df_raw = pd.read_csv(latest_file)
        df_raw["datetime"] = pd.to_datetime(df_raw["datetime"])
        piv = df_raw.pivot(index="datetime", columns="symbol", values="close")
        # Drop FDUSD-related symbols entirely
        drop_cols2 = [c for c in piv.columns if "FDUSD" in str(c).upper()]
        if drop_cols2:
            piv = piv.drop(columns=drop_cols2)
        y = piv[y_symbol]
        x = piv[x_symbol]
        idx_sel = y.dropna().index.intersection(x.dropna().index)
        y = y.loc[idx_sel]
        x = x.loc[idx_sel]
    else:
        y = price_matrix[y_symbol]
        x = price_matrix[x_symbol]

    metrics = calc_pair_metrics(y, x)
    if metrics.get("n", 0) < 50:
        st.warning("Insufficient overlapping data for this pair.")
        return

    # Precompute Kalman parameters for optional diagnostics and overlays
    alpha_kf, beta_kf = compute_kalman_alpha_beta(y=metrics["y"], x=metrics["x"])
    resid_kf = metrics["y"] - (beta_kf * metrics["x"]) - alpha_kf

    # Choose residuals to test/diagnose
    error_base = resid_kf if use_kalman_diag else metrics["error"]
    error_series = error_base.dropna()

    # Metrics table
    st.subheader("Key Metrics")
    # Additional tests on residual (error) and VECM beta
    # ADF on residual (with user-selected lag control)
    try:
        if adf_autolag is not None:
            _adf = adfuller(error_series, autolag=adf_autolag)
        else:
            _adf = adfuller(error_series, maxlag=adf_manual_lag, autolag=None)
        adf_stat, adf_pval, adf_usedlag, adf_nobs, adf_crits, adf_icbest = _adf
    except Exception:
        adf_stat, adf_pval, adf_usedlag = float("nan"), float("nan"), None
    # KPSS on residual (level)
    try:
        kpss_stat, kpss_pval, _, _ = kpss(error_series, regression="c")
    except Exception:
        kpss_stat, kpss_pval = float("nan"), float("nan")
    # PP on residual
    pp_stat, pp_pval = float("nan"), float("nan")
    try:
        from statsmodels.tsa.stattools import phillips_perron as _pp

        pp_stat, pp_pval, *_ = _pp(error_series)
    except Exception:
        try:
            from arch.unitroot import PhillipsPerron

            _ppres = PhillipsPerron(error_series)
            pp_stat, pp_pval = float(_ppres.stat), float(_ppres.pvalue)
        except Exception:
            pass
    # VECM beta (static reference)
    vecm_beta_val = float("nan")
    try:
        from statsmodels.tsa.vector_ar.vecm import coint_johansen

        vec_df = pd.concat([metrics["y"], metrics["x"]], axis=1).dropna()
        joh = coint_johansen(vec_df.values, det_order=0, k_ar_diff=1)
        vec_beta = joh.evec[:, 0]
        if abs(vec_beta[0]) > 1e-12:
            vecm_beta_val = float(-vec_beta[1] / vec_beta[0])
    except Exception:
        pass

    # Row 1
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observations", f"{metrics['n']}")
    m2.metric("Corr (log ret)", f"{metrics['corr']:.4f}")
    m3.metric("Engle–Granger p-value", f"{metrics['pval']:.6f}")
    m4.metric("β (OLS)", f"{metrics['beta']:.4f}")
    # Row 2
    m5, m6, m7, m8 = st.columns(4)
    m5.metric("β (VECM)", f"{vecm_beta_val:.4f}")
    m6.metric("ADF p-value", f"{adf_pval:.4f}")
    m7.metric("KPSS p-value", f"{kpss_pval:.4f}")
    m8.metric("PP p-value", f"{pp_pval:.4f}")

    # Brief caption on ADF lag choice
    if adf_autolag is not None:
        st.caption(f"ADF lag selection: {adf_mode} (used lag auto-chosen)")
    else:
        st.caption(
            f"ADF lag selection: Manual (maxlag = {adf_manual_lag}, usedlag = {adf_usedlag})"
        )

    # Fit AR(1) to chosen residuals and compute innovations/half-life
    phi_ar1 = float("nan")
    half_life = float("nan")
    innov_series = None
    try:
        series_centered = error_series - error_series.mean()
        if ARIMA is not None:
            ar1_res = ARIMA(series_centered, order=(1, 0, 0), trend="n").fit()
            phi_ar1 = float(getattr(ar1_res, "arparams", [ar1_res.params[0]])[0])
            innov_series = pd.Series(ar1_res.resid, index=series_centered.index)
        elif AutoReg is not None:
            ar1_res = AutoReg(series_centered, lags=1, old_names=False).fit()
            phi_ar1 = float(ar1_res.params[1])
            innov_series = pd.Series(ar1_res.resid, index=series_centered.index)
        if 0 < abs(phi_ar1) < 1:
            half_life = float(np.log(2) / (-np.log(abs(phi_ar1))))
    except Exception:
        pass

    # Display AR(1) phi and half-life
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("AR(1) φ", f"{phi_ar1:.4f}" if np.isfinite(phi_ar1) else "nan")
    a2.metric(
        "Half-life (periods)", f"{half_life:.2f}" if np.isfinite(half_life) else "nan"
    )

    # Choose z-score source
    if z_source == "AR(1) innovations" and innov_series is not None:
        z_to_plot = (innov_series - innov_series.mean()) / (
            innov_series.std() if innov_series.std() != 0 else 1.0
        )
    else:
        z_to_plot = (error_base - error_base.mean()) / (
            error_base.std() if error_base.std() != 0 else 1.0
        )

    # Interpretation badges for p-values (alpha = 0.05)
    alpha_sig = 0.05
    eg_cointegrated = metrics["pval"] < alpha_sig
    adf_stationary = adf_pval < alpha_sig
    pp_stationary = pp_pval < alpha_sig
    kpss_stationary = kpss_pval > alpha_sig  # KPSS null is stationarity

    b1, b2, b3, b4 = st.columns(4)
    b1.markdown(
        f"**Engle–Granger**: {'✅ Cointegrated' if eg_cointegrated else '❌ Not cointegrated'}"
    )
    b2.markdown(
        f"**ADF**: {'✅ Stationary' if adf_stationary else '❌ Non-stationary'}"
    )
    b3.markdown(
        f"**KPSS**: {'✅ Stationary' if kpss_stationary else '❌ Non-stationary'}"
    )
    b4.markdown(f"**PP**: {'✅ Stationary' if pp_stationary else '❌ Non-stationary'}")
    st.caption(
        "Rule of thumb (α = 0.05): Low p ⇒ Stationary for Engle–Granger/ADF/PP; High p ⇒ Stationary for KPSS."
    )

    # Plots (simultaneous): 1) Normalized, 2) Spread & Z-Score, 3) % Change
    # 1) Normalized prices (+ hedge ratio overlays)
    fig_norm, ax_norm = plt.subplots(figsize=(10, 4))
    y_norm = metrics["y"] / metrics["y"].iloc[0]
    x_norm = metrics["x"] / metrics["x"].iloc[0]
    ax_norm.plot(x_norm.index, x_norm, label=f"{x_symbol} (norm)")
    ax_norm.plot(y_norm.index, y_norm, label=f"{y_symbol} (norm)")
    # Hedge ratio overlays (precomputed above)
    ax_norm2 = ax_norm.twinx()
    ax_norm2.plot(
        beta_kf.index, beta_kf, color="tab:purple", alpha=0.6, label="β (Kalman)"
    )
    # Rolling OLS hedge ratio (with intercept) and 20-period MA of that series
    try:
        _alpha_r20, beta_r20 = compute_rolling_ols(
            metrics["y"], metrics["x"], window=20
        )
        beta_r20_ma20 = beta_r20.rolling(20, min_periods=1).mean()
        ax_norm2.plot(
            beta_r20_ma20.index,
            beta_r20_ma20,
            color="tab:red",
            alpha=0.8,
            label="β (Rolling OLS 20, 20MA)",
        )
    except Exception:
        pass
    # Optional: VECM static beta line if available
    try:
        from statsmodels.tsa.vector_ar.vecm import coint_johansen

        vec_df = pd.concat([metrics["y"], metrics["x"]], axis=1).dropna()
        joh = coint_johansen(vec_df.values, det_order=0, k_ar_diff=1)
        vec_beta = joh.evec[:, 0]
        if abs(vec_beta[0]) > 1e-12:
            beta_vecm = -vec_beta[1] / vec_beta[0]
            ax_norm2.hlines(
                beta_vecm,
                xmin=vec_df.index.min(),
                xmax=vec_df.index.max(),
                colors="tab:green",
                linestyles="--",
                label="β (VECM)",
            )
    except Exception:
        pass
    ax_norm.set_title("Normalized Prices with Hedge Ratio Overlays")
    ax_norm.legend(loc="upper left")
    ax_norm.grid(True, alpha=0.3)
    h1, l1 = ax_norm.get_legend_handles_labels()
    h2, l2 = ax_norm2.get_legend_handles_labels()
    ax_norm2.legend(h1 + h2, l1 + l2, loc="upper right")
    st.pyplot(fig_norm)

    # 2) Error and Z-Score (error colored by time index)
    fig_sz, ax_spread = plt.subplots(figsize=(10, 4))
    error = error_base
    z = z_to_plot
    t_idx = np.arange(len(error))
    # Build colored line segments for error series
    x_vals = mdates.date2num(error.index.to_pydatetime())
    points = np.array([x_vals, error.values]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap="viridis")
    lc.set_array(t_idx[:-1])
    lc.set_linewidth(1.0)
    ax_spread.add_collection(lc)
    ax_spread.set_xlim(x_vals.min(), x_vals.max())
    ax_spread.set_ylim(error.min(), error.max())
    # Mean and bands
    ax_spread.axhline(
        error.mean(), color="black", linestyle="--", linewidth=1, label="Mean"
    )
    ax_spread.axhline(
        error.mean() + 2 * error.std(),
        color="orange",
        linestyle="--",
        linewidth=1,
        label="+2σ",
    )
    ax_spread.axhline(
        error.mean() - 2 * error.std(),
        color="orange",
        linestyle="--",
        linewidth=1,
        label="-2σ",
    )
    # Secondary y-axis for z-score
    ax_z = ax_spread.twinx()
    ax_z.plot(z.index, z, color="tab:blue", alpha=0.6, label="Z-Score")
    ax_spread.set_title("Error and Z-Score (error colored by time)")
    ax_spread.set_ylabel("Error")
    ax_z.set_ylabel("Z-Score")
    # Colorbar to map time index
    cbar = plt.colorbar(lc, ax=ax_spread)
    cbar.set_label("Time Index")
    # Legends
    l1, lab1 = ax_spread.get_legend_handles_labels()
    l2, lab2 = ax_z.get_legend_handles_labels()
    ax_spread.legend(l1 + l2, lab1 + lab2, loc="upper right")
    ax_spread.grid(True, alpha=0.3)
    st.pyplot(fig_sz)

    # 3) Scatter plot colored by time index (prices)
    fig_sc, ax_sc = plt.subplots(figsize=(10, 5))
    idx_vals = np.arange(len(metrics["y"]))
    sc = ax_sc.scatter(
        metrics["x"], metrics["y"], c=idx_vals, cmap="viridis", s=8, alpha=0.2
    )
    ax_sc.set_xlabel(f"{x_symbol} Price")
    ax_sc.set_ylabel(f"{y_symbol} Price")
    ax_sc.set_title("Y vs X Scatter (colored by time)")
    plt.colorbar(sc, ax=ax_sc, label="Time Index")
    ax_sc.grid(True, alpha=0.3)
    st.pyplot(fig_sc)

    # 4) Percent Change (Returns)
    fig_pct, ax_pct = plt.subplots(figsize=(10, 4))
    y_pct = metrics["y"].pct_change().fillna(0)
    x_pct = metrics["x"].pct_change().fillna(0)
    ax_pct.plot(y_pct.index, y_pct, label=f"{y_symbol} %Δ", linewidth=1)
    ax_pct.plot(x_pct.index, x_pct, label=f"{x_symbol} %Δ", linewidth=1)
    ax_pct.set_title("Percent Change (Returns)")
    ax_pct.legend()
    ax_pct.grid(True, alpha=0.3)
    st.pyplot(fig_pct)

    # 5) Log Returns
    fig_lr, ax_lr = plt.subplots(figsize=(10, 4))
    y_log = np.log(metrics["y"]).diff().fillna(0)
    x_log = np.log(metrics["x"]).diff().fillna(0)
    ax_lr.plot(y_log.index, y_log, label=f"{y_symbol} log Δ", linewidth=1)
    ax_lr.plot(x_log.index, x_log, label=f"{x_symbol} log Δ", linewidth=1)
    ax_lr.set_title("Log Returns")
    ax_lr.legend()
    ax_lr.grid(True, alpha=0.3)
    st.pyplot(fig_lr)

    # 6) Percent Returns Scatter colored by time index
    fig_pr_sc, ax_pr_sc = plt.subplots(figsize=(10, 4))
    idx_vals2 = np.arange(len(y_pct))
    sc2 = ax_pr_sc.scatter(x_pct, y_pct, c=idx_vals2, cmap="viridis", s=8, alpha=0.2)
    ax_pr_sc.set_xlabel(f"{x_symbol} %Δ")
    ax_pr_sc.set_ylabel(f"{y_symbol} %Δ")
    ax_pr_sc.set_title("Y vs X Percent Returns (colored by time)")
    plt.colorbar(sc2, ax=ax_pr_sc, label="Time Index")
    ax_pr_sc.grid(True, alpha=0.3)
    st.pyplot(fig_pr_sc)

    # Residual diagnostics: ACF and Ljung-Box p-values
    st.subheader("Residual Diagnostics")
    resid = error.dropna()
    # ACF plot
    fig_acf, ax_acf = plt.subplots(figsize=(10, 3))
    try:
        plot_acf(resid, lags=40, ax=ax_acf)
        ax_acf.set_title("ACF of Residuals (Error)")
        st.pyplot(fig_acf)
    except Exception:
        plt.close(fig_acf)
    # Ljung-Box
    try:
        lb_df = acorr_ljungbox(resid, lags=[10, 20, 40], return_df=True)
        st.caption("Ljung–Box p-values (H0: no autocorrelation up to lag N)")
        st.dataframe(lb_df)
    except Exception:
        pass

    # Drop single-pair data table per request
    st.caption(
        "Z-score is a standardized error: z = (error − mean) / std, hence it looks like a scaled version of the error."
    )

    # All pairs metrics table (sortable)
    st.subheader("All Pairs: High-Level Metrics")
    ctrl1, ctrl2, ctrl3 = st.columns([3, 1, 1])
    with ctrl1:
        q_pairs = st.text_input("Search pairs (symbol filter)", "")
    with ctrl2:
        rows_to_show = st.slider(
            "Rows to show", min_value=10, max_value=2000, value=200, step=10
        )
    with ctrl3:
        recompute = st.button("Recompute metrics\n(clear cache)")

    # Train/test split control
    train_frac = st.slider(
        "Training fraction (metrics/selection)",
        min_value=0.1,
        max_value=0.9,
        value=0.33,
        step=0.01,
    )

    # Precompute/load all-pairs metrics (cached on disk between runs)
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
        # Ensure FDUSD rows are removed even if read from an older cache
        if {"pair1", "pair2", "direction"}.issubset(table_df.columns):
            fd_mask = (
                table_df["pair1"].astype(str).str.upper().str.contains("FDUSD")
                | table_df["pair2"].astype(str).str.upper().str.contains("FDUSD")
                | table_df["direction"].astype(str).str.upper().str.contains("FDUSD")
            )
            table_df = table_df[~fd_mask]
        # If required columns are missing, recompute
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

    if q_pairs:
        mask = (
            table_df["direction"].str.contains(q_pairs, case=False)
            | table_df["pair1"].str.contains(q_pairs, case=False)
            | table_df["pair2"].str.contains(q_pairs, case=False)
        )
        table_df = table_df[mask]

    # Rename columns for clarity
    rename_map = {
        "p_value": "Coint. p-value",
    }
    if "p_value" in table_df.columns:
        table_df = table_df.rename(columns=rename_map)

    # Add reverse cointegration p-value
    if "Coint. p-value (reverse)" not in table_df.columns:
        # Compute reverse p-values only for displayed subset for responsiveness
        subset = table_df.head(rows_to_show).copy()
        reverse_vals = []
        for _, r in subset.iterrows():
            try:
                y = price_matrix[r["pair2"]].dropna()
                x = price_matrix[r["pair1"]].dropna()
                idx = y.index.intersection(x.index)
                y = y.loc[idx]
                x = x.loc[idx]
                _cs, p_rev, _cv = coint(y, x)
            except Exception:
                p_rev = np.nan
            reverse_vals.append(p_rev)
        subset["Coint. p-value (reverse)"] = reverse_vals
        # Merge back for those rows
        table_df = pd.concat([subset, table_df.iloc[len(subset) :]], ignore_index=True)

    st.dataframe(table_df.head(rows_to_show), use_container_width=True)

    csv_all = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download All-Pairs Metrics CSV",
        data=csv_all,
        file_name=f"all_pairs_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )

    # Backtest section
    st.subheader("Backtest: Kalman Z-Score Reversion")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        min_corr = st.number_input("Min abs corr", 0.0, 1.0, 0.6, 0.05)
    with f2:
        eg_alpha = st.number_input("Max EG p-value", 0.0, 0.2, 0.05, 0.01)
    with f3:
        max_half = st.number_input("Max half-life (bars)", 1, 2000, 200, 5)
    with f4:
        min_half = st.number_input("Min half-life (bars)", 1, 2000, 5, 1)

    s1, s2, s3 = st.columns(3)
    with s1:
        z_entry = st.number_input("Z entry", 0.5, 10.0, 2.0, 0.1)
    with s2:
        z_exit = st.number_input("Z exit", 0.0, 5.0, 0.5, 0.1)
    with s3:
        z_stop = st.number_input("Z stop", 1.0, 10.0, 3.0, 0.1)

    # Filter table_df to candidate pairs based on metrics already computed
    candidates = table_df.copy()
    candidates = candidates[
        (candidates["abs_correlation"] >= min_corr)
        & (candidates["Coint. p-value"] <= eg_alpha)
    ]
    if "half_life" in candidates.columns:
        candidates = candidates[candidates["half_life"].between(min_half, max_half)]

    st.caption("Filtered candidate pairs based on selection criteria")
    st.dataframe(candidates.head(100), use_container_width=True)

    # Backtest current X~Y selection for quick iteration (use test subset only)
    st.markdown("**Backtest current selection (Y ~ X)**")
    # Build test subset aligned to training split
    full_pair = pd.concat([metrics["y"], metrics["x"]], axis=1).dropna()
    if len(full_pair) > 10:
        split_idx = int(len(full_pair) * train_frac)
        split_idx = max(split_idx, 10)
        test_pair = full_pair.iloc[split_idx:]
    else:
        test_pair = full_pair
    bt = backtest_kalman_zscore(
        test_pair.iloc[:, 0],
        test_pair.iloc[:, 1],
        z_entry=z_entry,
        z_exit=z_exit,
        z_stop=z_stop,
    )

    # Plot error and z-score with entry/exit markers
    fig_bt1, ax_bt1 = plt.subplots(figsize=(10, 3))
    ax_bt1.plot(
        bt["resid"].index, bt["resid"].values, color="gray", linewidth=1, label="Error"
    )
    ax_bt1.axhline(bt["resid"].mean(), linestyle="--", color="black", linewidth=1)
    for ts, val, zv, side in bt["entries"]:
        ax_bt1.scatter(ts, val, color="green" if side > 0 else "red", s=18, zorder=3)
    for ts, val, zv, side in bt["exits"]:
        ax_bt1.scatter(ts, val, color="blue", s=18, marker="x", zorder=3)
    ax_bt1.set_title("Error with Entry/Exit Markers")
    ax_bt1.grid(True, alpha=0.3)
    st.pyplot(fig_bt1)

    fig_bt2, ax_bt2 = plt.subplots(figsize=(10, 3))
    ax_bt2.plot(bt["z"].index, bt["z"].values, color="tab:blue", linewidth=1, label="Z")
    ax_bt2.axhline(z_entry, linestyle="--", color="orange", linewidth=1)
    ax_bt2.axhline(-z_entry, linestyle="--", color="orange", linewidth=1)
    ax_bt2.axhline(z_exit, linestyle=":", color="green", linewidth=1)
    ax_bt2.axhline(-z_exit, linestyle=":", color="green", linewidth=1)
    for ts, val, zv, side in bt["entries"]:
        ax_bt2.scatter(ts, zv, color="green" if side > 0 else "red", s=18, zorder=3)
    for ts, val, zv, side in bt["exits"]:
        ax_bt2.scatter(ts, zv, color="blue", s=18, marker="x", zorder=3)
    ax_bt2.set_title("Z-Score with Entry/Exit Markers")
    ax_bt2.grid(True, alpha=0.3)
    st.pyplot(fig_bt2)

    # Equity curve and metrics
    fig_eq, ax_eq = plt.subplots(figsize=(10, 3))
    ax_eq.plot(bt["equity"].index, bt["equity"].values, color="tab:purple", linewidth=1)
    ax_eq.set_title("Equity (residual PnL proxy)")
    ax_eq.grid(True, alpha=0.3)
    st.pyplot(fig_eq)

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("Ann. return", f"{bt['metrics']['Ann. return']:.4f}")
    mcol2.metric("Sharpe", f"{bt['metrics']['Sharpe']:.2f}")
    mcol3.metric("Max DD", f"{bt['metrics']['Max DD']:.4f}")
    mcol4.metric("Trades", f"{bt['metrics']['Trades']}")


if __name__ == "__main__":
    main()
