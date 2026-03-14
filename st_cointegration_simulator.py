import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass

try:
    import altair as alt
except Exception:  # altair is optional; we will fallback to built-ins
    alt = None


@dataclass
class SimulationParams:
    seed: int = 42
    n_steps: int = 2000
    dt: float = 1.0
    beta_true: float = 1.2
    alpha_true: float = 0.0
    x_mu: float = 0.0
    x_sigma: float = 0.01
    kappa: float = 0.1
    ou_sigma: float = 0.01
    x0: float = 100.0
    window: int = 100
    costs_bps: float = 1.0


def simulate_cointegrated_series(params: SimulationParams) -> pd.DataFrame:
    rng = np.random.default_rng(params.seed)

    n = params.n_steps
    dt = params.dt

    x_log = np.zeros(n, dtype=float)
    y_log = np.zeros(n, dtype=float)
    s = np.zeros(n, dtype=float)

    x_log[0] = np.log(params.x0)
    s[0] = 0.0
    y_log[0] = params.alpha_true + params.beta_true * x_log[0] + s[0]

    for t in range(1, n):
        dx = params.x_mu * dt + params.x_sigma * np.sqrt(dt) * rng.standard_normal()
        x_log[t] = x_log[t - 1] + dx

        ds = (
            -params.kappa * s[t - 1] * dt
            + params.ou_sigma * np.sqrt(dt) * rng.standard_normal()
        )
        s[t] = s[t - 1] + ds

        y_log[t] = params.alpha_true + params.beta_true * x_log[t] + s[t]

    df = pd.DataFrame(
        {
            "time": np.arange(n, dtype=int),
            "x_log": x_log,
            "y_log": y_log,
            "spread_log": s,
            "x": np.exp(x_log),
            "y": np.exp(y_log),
        }
    ).set_index("time")
    return df


def fit_empirical_beta(x_log: pd.Series, y_log: pd.Series) -> dict:
    x = x_log.values
    y = y_log.values
    X = np.column_stack([np.ones_like(x), x])
    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    alpha_hat = beta_hat[0]
    slope_hat = beta_hat[1]
    y_hat = alpha_hat + slope_hat * x
    resid = y - y_hat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "alpha": float(alpha_hat),
        "beta": float(slope_hat),
        "residuals": pd.Series(resid, index=y_log.index, name="resid"),
        "r2": float(r2),
    }


def compute_zscores(residuals: pd.Series, window: int) -> pd.DataFrame:
    resid = residuals.copy()
    static_mean = float(resid.mean())
    static_std = float(resid.std(ddof=1))
    z_static = (resid - static_mean) / static_std if static_std > 0 else resid * 0.0

    roll_mean = resid.rolling(window=window, min_periods=max(10, window // 5)).mean()
    roll_std = resid.rolling(window=window, min_periods=max(10, window // 5)).std(
        ddof=1
    )
    z_roll = (resid - roll_mean) / roll_std

    out = pd.DataFrame(
        {
            "residual": resid,
            "z_static": z_static,
            "z_roll": z_roll,
        }
    )
    return out


def backtest_threshold_strategy(
    x_log: pd.Series,
    y_log: pd.Series,
    beta_hat: float,
    z: pd.Series,
    entry: float,
    exit_: float,
    costs_bps: float,
    use_abs_entry: bool = False,
    exit_on_zero_cross: bool = False,
) -> pd.DataFrame:
    # Positions: +1 long spread (long y, short beta*x), -1 short spread, 0 flat
    z = z.copy()
    x_ret = x_log.diff().fillna(0.0)
    y_ret = y_log.diff().fillna(0.0)

    pos = np.zeros(len(z), dtype=float)
    pos_prev = 0.0

    for i in range(1, len(z)):
        zi = z.iloc[i - 1]  # use prior z to decide today's position
        if pos_prev == 0.0:
            if use_abs_entry:
                if abs(zi) >= entry:
                    pos[i] = -1.0 if zi > 0 else 1.0
                else:
                    pos[i] = 0.0
            else:
                if zi >= entry:
                    pos[i] = -1.0
                elif zi <= -entry:
                    pos[i] = 1.0
                else:
                    pos[i] = 0.0
        else:
            # in a position, check for exit
            zero_cross_exit = False
            if exit_on_zero_cross:
                if pos_prev < 0 and zi <= 0:
                    zero_cross_exit = True
                if pos_prev > 0 and zi >= 0:
                    zero_cross_exit = True
            if zero_cross_exit or abs(zi) <= exit_:
                pos[i] = 0.0
            else:
                pos[i] = pos_prev
        pos_prev = pos[i]

    pos_series = pd.Series(pos, index=z.index, name="position")

    spread_ret = y_ret - beta_hat * x_ret
    gross_pnl = pos_series.shift(1).fillna(0.0) * spread_ret

    # Costs: charged on position changes; approximate cost in return space
    # cost per trade (both legs): bps to decimal * (|1| + |beta|)
    trade_cost = (costs_bps / 10000.0) * (1.0 + abs(beta_hat))
    turns = pos_series.diff().abs().fillna(0.0)
    # Any non-zero change counts as a trade event
    trade_events = (turns > 0).astype(float)
    costs = trade_events * trade_cost

    net_pnl = gross_pnl - costs
    cum_pnl = net_pnl.cumsum()

    df = pd.DataFrame(
        {
            "x_ret": x_ret,
            "y_ret": y_ret,
            "spread_ret": spread_ret,
            "position": pos_series,
            "gross_pnl": gross_pnl,
            "costs": costs,
            "net_pnl": net_pnl,
            "cum_pnl": cum_pnl,
        }
    )
    return df


def performance_summary(pnl: pd.Series) -> dict:
    ret = pnl.fillna(0.0)
    total = float(ret.sum())
    avg = float(ret.mean())
    vol = float(ret.std(ddof=1))
    sharpe = avg / vol * np.sqrt(252) if vol > 0 else 0.0
    cum = ret.cumsum()
    peak = np.maximum.accumulate(cum.values)
    dd = cum.values - peak
    max_dd = float(dd.min()) if len(dd) else 0.0
    trades = int((ret != 0).sum())
    return {
        "total_return": total,
        "avg_return": avg,
        "vol": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "num_steps": len(ret),
        "nonzero_steps": trades,
    }


def show_fig(fig):
    """Render and close a matplotlib figure to free memory."""
    try:
        st.pyplot(fig)
    finally:
        plt.close(fig)


def extract_trades(
    z: pd.Series, position: pd.Series, net_pnl: pd.Series
) -> pd.DataFrame:
    """Extract closed trades with entry/exit indices, z-scores, duration, and net PnL."""
    pos = position.fillna(0.0)
    changes = pos.diff().fillna(0.0)
    idx = list(pos.index)

    trades = []
    open_i = None
    direction = 0.0
    for i in range(len(pos)):
        if changes.iloc[i] != 0:
            # Entry: new non-zero position
            if pos.iloc[i] != 0 and open_i is None:
                open_i = i
                direction = pos.iloc[i]
            # Exit: back to zero and we had an open trade
            elif pos.iloc[i] == 0 and open_i is not None:
                close_i = i
                # Sum net PnL from entry step through close step inclusive
                pnl_sum = float(net_pnl.iloc[open_i : close_i + 1].sum())
                entry_z = float(z.iloc[open_i - 1]) if open_i - 1 >= 0 else float("nan")
                exit_z = (
                    float(z.iloc[close_i - 1]) if close_i - 1 >= 0 else float("nan")
                )
                duration = close_i - open_i
                trades.append(
                    {
                        "entry_idx": idx[open_i],
                        "exit_idx": idx[close_i],
                        "direction": float(direction),
                        "entry_z": entry_z,
                        "exit_z": exit_z,
                        "pnl": pnl_sum,
                        "duration": int(duration),
                    }
                )
                open_i = None
                direction = 0.0
    return pd.DataFrame(trades)


def main():
    st.set_page_config(
        page_title="Cointegration Simulator & Strategy Tester", layout="wide"
    )
    st.title("Cointegrated Pairs Simulator and Strategy Backtester")

    with st.sidebar:
        st.header("Simulation Parameters")
        seed = st.number_input("Random Seed", min_value=0, value=42, step=1)
        n_steps = st.number_input("Steps", min_value=200, value=2000, step=100)
        dt = st.number_input("dt", min_value=0.001, value=1.0, step=0.1, format="%f")
        beta_true = st.number_input("True Beta", min_value=0.1, value=1.2, step=0.1)
        alpha_true = st.number_input("True Alpha", value=0.0, step=0.1)
        x_mu = st.number_input("X drift (log)", value=0.0, step=0.001, format="%f")
        x_sigma = st.number_input(
            "X vol (log)", min_value=0.0001, value=0.01, step=0.001, format="%f"
        )
        kappa = st.number_input(
            "OU mean reversion (kappa)",
            min_value=0.001,
            value=0.1,
            step=0.01,
            format="%f",
        )
        ou_sigma = st.number_input(
            "OU sigma", min_value=0.0001, value=0.01, step=0.001, format="%f"
        )
        x0 = st.number_input("Initial X Price", min_value=0.01, value=100.0, step=1.0)
        window = st.number_input("Rolling Window (z)", min_value=10, value=100, step=10)
        costs_bps = st.number_input(
            "Transaction Costs (bps per round turn)", min_value=0.0, value=1.0, step=0.5
        )

        st.header("Strategy Thresholds")
        default_entries = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
        default_exits = [0.0, 0.1, 0.25, 0.5, 1.0]
        entries_text = st.text_input(
            "Entry thresholds (comma-separated)", ", ".join(map(str, default_entries))
        )
        exits_text = st.text_input(
            "Exit thresholds (comma-separated)", ", ".join(map(str, default_exits))
        )
        z_source = st.selectbox(
            "Z-score source for signals",
            options=["Static (full sample)", "Rolling"],
            index=0,
        )
        use_abs_entry = st.checkbox(
            "Use absolute entry threshold (|z| >= entry)", value=False
        )
        exit_on_zero_cross = st.checkbox(
            "Exit on zero-crossing (in addition to |z| <= exit)", value=False
        )

        run = st.button("Run Simulation & Backtest", type="primary")

    params = SimulationParams(
        seed=int(seed),
        n_steps=int(n_steps),
        dt=float(dt),
        beta_true=float(beta_true),
        alpha_true=float(alpha_true),
        x_mu=float(x_mu),
        x_sigma=float(x_sigma),
        kappa=float(kappa),
        ou_sigma=float(ou_sigma),
        x0=float(x0),
        window=int(window),
        costs_bps=float(costs_bps),
    )

    if run:
        df = simulate_cointegrated_series(params)

        fit = fit_empirical_beta(df["x_log"], df["y_log"])
        z_df = compute_zscores(fit["residuals"], params.window)
        half_life = np.log(2.0) / params.kappa if params.kappa > 0 else np.nan

        # Backtests across thresholds
        try:
            entry_vals = [
                float(x.strip()) for x in entries_text.split(",") if x.strip()
            ]
            exit_vals = [float(x.strip()) for x in exits_text.split(",") if x.strip()]
        except Exception:
            st.error("Invalid thresholds. Please enter comma-separated numbers.")
            return

        # Ensure exits <= entries for sensible rules
        pairs = [
            (e, x) for e in sorted(entry_vals) for x in sorted(exit_vals) if x <= e
        ]
        if not pairs:
            st.warning("No valid entry/exit combinations (require exit <= entry).")
            return

        results = []
        trades_store = {}
        pnl_curves = {}
        for entry, exit_ in pairs:
            z_signal = (
                z_df["z_static"].fillna(0.0)
                if z_source.startswith("Static")
                else z_df["z_roll"].fillna(0.0)
            )
            bt = backtest_threshold_strategy(
                x_log=df["x_log"],
                y_log=df["y_log"],
                beta_hat=fit["beta"],
                z=z_signal,
                entry=entry,
                exit_=exit_,
                costs_bps=params.costs_bps,
                use_abs_entry=use_abs_entry,
                exit_on_zero_cross=exit_on_zero_cross,
            )
            stats = performance_summary(bt["net_pnl"])
            # Extract trades for metrics and later distributions
            trades = extract_trades(
                z=z_signal,
                position=bt["position"],
                net_pnl=bt["net_pnl"],
            )
            trades_store[(entry, exit_)] = trades
            trade_count = int(len(trades))
            avg_duration = float(trades["duration"].mean()) if trade_count > 0 else 0.0
            stats.update(
                {
                    "entry": entry,
                    "exit": exit_,
                    "trade_count": trade_count,
                    "avg_duration": avg_duration,
                }
            )
            results.append(stats)

        # Prepare results DataFrame and cache everything to avoid recompute on widget changes
        res_df = pd.DataFrame(results)
        if not res_df.empty:
            res_df = res_df[
                [
                    "entry",
                    "exit",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "trade_count",
                    "avg_duration",
                ]
            ].sort_values(["total_return", "sharpe"], ascending=[False, False])

        st.session_state["sim"] = {
            "df": df,
            "z_df": z_df,
            "fit": fit,
            "half_life": half_life,
            "pnl_curves": pnl_curves,
            "results": results,
            "res_df": res_df,
            "trades_store": trades_store,
        }

        # Rerun to render from cached data so dropdowns do not clear outputs
        try:
            st.rerun()
        except Exception:
            pass
        return

        # Drop cumulative PnL multi-series chart to avoid render instability

        if results:
            st.subheader("Strategy Performance")
            res_df = pd.DataFrame(results)
            res_df = res_df[
                [
                    "entry",
                    "exit",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "trade_count",
                    "avg_duration",
                ]
            ].sort_values(["total_return", "sharpe"], ascending=[False, False])
            # New Streamlit width API
            try:
                st.dataframe(res_df, width="stretch")
            except Exception:
                st.dataframe(res_df)

            # Additional visualizations (static, non-interactive)
            # Heatmap: Final PnL
            st.subheader("Final PnL Heatmap (Exit vs Entry)")
            if not res_df.empty:
                heat_df = (
                    res_df.pivot_table(
                        index="exit",
                        columns="entry",
                        values="total_return",
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    sns.heatmap(heat_df, annot=False, cmap="coolwarm", center=0, ax=ax)
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Exit z-score")
                finally:
                    show_fig(fig)
            else:
                st.info("No results to plot.")

            # Heatmap: Trade count
            st.subheader("Trade Count Heatmap")
            if not res_df.empty:
                count_df = (
                    res_df.pivot_table(
                        index="exit",
                        columns="entry",
                        values="trade_count",
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    sns.heatmap(count_df, annot=True, fmt="g", cmap="Blues", ax=ax)
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Exit z-score")
                finally:
                    show_fig(fig)

            # Heatmap: Average trade duration
            st.subheader("Average Trade Duration Heatmap (bars)")
            if not res_df.empty:
                dur_df = (
                    res_df.pivot_table(
                        index="exit",
                        columns="entry",
                        values="avg_duration",
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    sns.heatmap(dur_df, annot=True, fmt=".1f", cmap="Greens", ax=ax)
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Exit z-score")
                finally:
                    show_fig(fig)

            # Line: PnL vs Entry, colored by Exit (render static as multiple lines)
            st.subheader("Final PnL vs Entry (lines by Exit)")
            if not res_df.empty:
                entry_view = res_df[["entry", "exit", "total_return"]].copy()
                entry_view = entry_view.sort_values(["exit", "entry"])
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    for exit_val, grp in entry_view.groupby("exit"):
                        ax.plot(
                            grp["entry"],
                            grp["total_return"],
                            marker="o",
                            label=f"Exit={exit_val}",
                        )
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Final PnL")
                    ax.legend()
                finally:
                    show_fig(fig)

            # Line: PnL vs Exit, colored by Entry
            st.subheader("Final PnL vs Exit (lines by Entry)")
            if not res_df.empty:
                exit_view = res_df[["entry", "exit", "total_return"]].copy()
                exit_view = exit_view.sort_values(["entry", "exit"])
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    for entry_val, grp in exit_view.groupby("entry"):
                        ax.plot(
                            grp["exit"],
                            grp["total_return"],
                            marker="o",
                            label=f"Entry={entry_val}",
                        )
                    ax.set_xlabel("Exit z-score")
                    ax.set_ylabel("Final PnL")
                    ax.legend()
                finally:
                    show_fig(fig)

            # Per-Trade PnL distributions grid for all (entry, exit) pairs
            st.subheader("Per-Trade PnL Distributions (all entry/exit pairs)")
            if not trades_store:
                st.info("No trades available to plot distributions.")
            else:
                entries_unique = sorted({e for e, _ in trades_store.keys()})
                exits_unique = sorted({x for _, x in trades_store.keys()})
                # Build global bins for comparability
                all_pnls = []
                for tr in trades_store.values():
                    if isinstance(tr, pd.DataFrame) and not tr.empty and "pnl" in tr:
                        all_pnls.extend(tr["pnl"].dropna().tolist())
                if not all_pnls:
                    st.info("No closed trades across any thresholds.")
                else:
                    bins = np.histogram_bin_edges(np.asarray(all_pnls), bins=30)
                    nrows, ncols = len(exits_unique), len(entries_unique)
                    figsize = (max(8, 2 * ncols), max(6, 1.6 * nrows))
                    fig, axes = plt.subplots(
                        nrows=nrows,
                        ncols=ncols,
                        figsize=figsize,
                        sharex=True,
                        sharey=True,
                    )
                    if nrows == 1 and ncols == 1:
                        axes = np.array([[axes]])
                    elif nrows == 1:
                        axes = np.array([axes])
                    elif ncols == 1:
                        axes = np.array([[ax] for ax in axes])
                    for i, exit_val in enumerate(exits_unique):
                        for j, entry_val in enumerate(entries_unique):
                            ax = axes[i][j]
                            tr = trades_store.get((entry_val, exit_val), pd.DataFrame())
                            if tr is None or tr.empty or "pnl" not in tr:
                                ax.text(
                                    0.5,
                                    0.5,
                                    "No trades",
                                    ha="center",
                                    va="center",
                                    fontsize=8,
                                )
                                ax.set_xticks([])
                                ax.set_yticks([])
                                ax.axvline(0, color="black", linewidth=0.8, alpha=0.5)
                            else:
                                data = tr["pnl"].dropna().values
                                if data.size == 0:
                                    ax.text(
                                        0.5,
                                        0.5,
                                        "No trades",
                                        ha="center",
                                        va="center",
                                        fontsize=8,
                                    )
                                    ax.set_xticks([])
                                    ax.set_yticks([])
                                    ax.axvline(
                                        0, color="black", linewidth=0.8, alpha=0.5
                                    )
                                else:
                                    ax.hist(data, bins=bins, color="#1f77b4", alpha=0.8)
                                    ax.axvline(
                                        0, color="black", linewidth=0.8, alpha=0.5
                                    )
                            if i == 0:
                                ax.set_title(f"Entry {entry_val}", fontsize=9)
                            if j == 0:
                                ax.set_ylabel(f"Exit {exit_val}", fontsize=9)
                    plt.tight_layout()
                    show_fig(fig)

    # Render cached outputs after a successful run
    sim = st.session_state.get("sim")
    if sim:
        df = sim.get("df")
        z_df = sim.get("z_df")
        fit = sim.get("fit", {})
        half_life = sim.get("half_life", float("nan"))
        results = sim.get("results", [])
        res_df = sim.get("res_df", pd.DataFrame())
        trades_store = sim.get("trades_store", {})

        # Header metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        try:
            c1.metric("True β", f"{float(st.session_state.get('beta_true', 0.0)):.3f}")
        except Exception:
            c1.metric("True β", "-")
        c2.metric(
            "Empirical β",
            f"{fit.get('beta', float('nan')):.3f}" if "beta" in fit else "-",
        )
        c3.metric("R²", f"{fit.get('r2', float('nan')):.3f}" if "r2" in fit else "-")
        c4.metric("OU κ", f"{float(st.session_state.get('kappa', 0.0)):.3f}")
        c5.metric(
            "Half-life (steps)", f"{half_life:.1f}" if half_life == half_life else "-"
        )

        # Prices
        if isinstance(df, pd.DataFrame) and not df.empty:
            st.subheader("Prices")
            fig, ax = plt.subplots(figsize=(6, 3))
            try:
                ax.plot(df.index, df["x"], label="x")
                ax.plot(df.index, df["y"], label="y")
                ax.set_xlabel("Time")
                ax.set_ylabel("Price")
                ax.legend()
            finally:
                show_fig(fig)

        # Z-scores
        if isinstance(z_df, pd.DataFrame) and not z_df.empty:
            st.subheader("Z-score (static mean/std)")
            fig, ax = plt.subplots(figsize=(6, 3))
            try:
                ax.plot(z_df.index, z_df["z_static"], color="#1f77b4")
                ax.axhline(0, color="black", linewidth=1, alpha=0.6)
                ax.set_ylabel("z_static")
            finally:
                show_fig(fig)

            st.subheader("Rolling Z-score")
            fig, ax = plt.subplots(figsize=(6, 3))
            try:
                ax.plot(z_df.index, z_df["z_roll"], color="#ff7f0e")
                ax.axhline(0, color="black", linewidth=1, alpha=0.6)
                ax.set_ylabel("z_roll")
            finally:
                show_fig(fig)

        if results:
            st.subheader("Strategy Performance")
            try:
                st.dataframe(res_df, width="stretch")
            except Exception:
                st.dataframe(res_df)

            # Heatmap: Final PnL
            st.subheader("Final PnL Heatmap (Exit vs Entry)")
            if not res_df.empty:
                heat_df = (
                    res_df.pivot_table(
                        index="exit",
                        columns="entry",
                        values="total_return",
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    sns.heatmap(heat_df, annot=False, cmap="coolwarm", center=0, ax=ax)
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Exit z-score")
                finally:
                    show_fig(fig)
            else:
                st.info("No results to plot.")

            # Heatmap: Trade count
            st.subheader("Trade Count Heatmap")
            if not res_df.empty:
                count_df = (
                    res_df.pivot_table(
                        index="exit",
                        columns="entry",
                        values="trade_count",
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    sns.heatmap(count_df, annot=True, fmt="g", cmap="Blues", ax=ax)
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Exit z-score")
                finally:
                    show_fig(fig)

            # Heatmap: Average trade duration
            st.subheader("Average Trade Duration Heatmap (bars)")
            if not res_df.empty:
                dur_df = (
                    res_df.pivot_table(
                        index="exit",
                        columns="entry",
                        values="avg_duration",
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    sns.heatmap(dur_df, annot=True, fmt=".1f", cmap="Greens", ax=ax)
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Exit z-score")
                finally:
                    show_fig(fig)

            # Line: PnL vs Entry, colored by Exit
            st.subheader("Final PnL vs Entry (lines by Exit)")
            if not res_df.empty:
                entry_view = res_df[["entry", "exit", "total_return"]].copy()
                entry_view = entry_view.sort_values(["exit", "entry"])
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    for exit_val, grp in entry_view.groupby("exit"):
                        ax.plot(
                            grp["entry"],
                            grp["total_return"],
                            marker="o",
                            label=f"Exit={exit_val}",
                        )
                    ax.set_xlabel("Entry z-score")
                    ax.set_ylabel("Final PnL")
                    ax.legend()
                finally:
                    show_fig(fig)

            # Line: PnL vs Exit, colored by Entry
            st.subheader("Final PnL vs Exit (lines by Entry)")
            if not res_df.empty:
                exit_view = res_df[["entry", "exit", "total_return"]].copy()
                exit_view = exit_view.sort_values(["entry", "exit"])
                fig, ax = plt.subplots(figsize=(6, 4))
                try:
                    for entry_val, grp in exit_view.groupby("entry"):
                        ax.plot(
                            grp["exit"],
                            grp["total_return"],
                            marker="o",
                            label=f"Entry={entry_val}",
                        )
                    ax.set_xlabel("Exit z-score")
                    ax.set_ylabel("Final PnL")
                    ax.legend()
                finally:
                    show_fig(fig)

            # Grid of per-trade PnL distributions
            st.subheader("Per-Trade PnL Distributions (all entry/exit pairs)")
            if not trades_store:
                st.info("No trades available to plot distributions.")
            else:
                entries_unique = sorted({e for e, _ in trades_store.keys()})
                exits_unique = sorted({x for _, x in trades_store.keys()})
                all_pnls = []
                for tr in trades_store.values():
                    if isinstance(tr, pd.DataFrame) and not tr.empty and "pnl" in tr:
                        all_pnls.extend(tr["pnl"].dropna().tolist())
                if not all_pnls:
                    st.info("No closed trades across any thresholds.")
                else:
                    bins = np.histogram_bin_edges(np.asarray(all_pnls), bins=30)
                    nrows, ncols = len(exits_unique), len(entries_unique)
                    figsize = (max(8, 2 * ncols), max(6, 1.6 * nrows))
                    fig, axes = plt.subplots(
                        nrows=nrows,
                        ncols=ncols,
                        figsize=figsize,
                        sharex=True,
                        sharey=True,
                    )
                    if nrows == 1 and ncols == 1:
                        axes = np.array([[axes]])
                    elif nrows == 1:
                        axes = np.array([axes])
                    elif ncols == 1:
                        axes = np.array([[ax] for ax in axes])
                    for i, exit_val in enumerate(exits_unique):
                        for j, entry_val in enumerate(entries_unique):
                            ax = axes[i][j]
                            tr = trades_store.get((entry_val, exit_val), pd.DataFrame())
                            if tr is None or tr.empty or "pnl" not in tr:
                                ax.text(
                                    0.5,
                                    0.5,
                                    "No trades",
                                    ha="center",
                                    va="center",
                                    fontsize=8,
                                )
                                ax.set_xticks([])
                                ax.set_yticks([])
                                ax.axvline(0, color="black", linewidth=0.8, alpha=0.5)
                            else:
                                data = tr["pnl"].dropna().values
                                if data.size == 0:
                                    ax.text(
                                        0.5,
                                        0.5,
                                        "No trades",
                                        ha="center",
                                        va="center",
                                        fontsize=8,
                                    )
                                    ax.set_xticks([])
                                    ax.set_yticks([])
                                    ax.axvline(
                                        0, color="black", linewidth=0.8, alpha=0.5
                                    )
                                else:
                                    ax.hist(data, bins=bins, color="#1f77b4", alpha=0.8)
                                    ax.axvline(
                                        0, color="black", linewidth=0.8, alpha=0.5
                                    )
                            if i == 0:
                                ax.set_title(f"Entry {entry_val}", fontsize=9)
                            if j == 0:
                                ax.set_ylabel(f"Exit {exit_val}", fontsize=9)
                    plt.tight_layout()
                    show_fig(fig)


if __name__ == "__main__":
    main()
