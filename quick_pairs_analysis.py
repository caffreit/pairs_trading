"""
Quick focused pairs trading analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import coint
import warnings
import glob

warnings.filterwarnings("ignore")


def main():
    # Load data
    data_files = glob.glob("binance_90day_top30_*.csv")
    latest_file = max(data_files)
    print(f"📂 Using: {latest_file}")

    df = pd.read_csv(latest_file)
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Create price matrix
    price_matrix = df.pivot(index="datetime", columns="symbol", values="close")

    # Remove pairs with insufficient data
    min_data_points = len(price_matrix) * 0.8
    valid_symbols = []
    for symbol in price_matrix.columns:
        if price_matrix[symbol].notna().sum() >= min_data_points:
            valid_symbols.append(symbol)

    price_matrix = price_matrix[valid_symbols].fillna(method="ffill").dropna()

    print(
        f"✅ Analyzing {len(valid_symbols)} pairs with {len(price_matrix)} time periods"
    )

    # Calculate correlations on log returns
    log_returns = np.log(price_matrix / price_matrix.shift(1)).dropna()
    correlation_matrix = log_returns.corr()

    # Find top correlations
    correlation_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):
            symbol1 = correlation_matrix.columns[i]
            symbol2 = correlation_matrix.columns[j]
            corr_value = correlation_matrix.iloc[i, j]
            correlation_pairs.append(
                {"pair1": symbol1, "pair2": symbol2, "correlation": corr_value}
            )

    # Sort by correlation
    correlation_df = pd.DataFrame(correlation_pairs)
    correlation_df = correlation_df.sort_values("correlation", ascending=False)

    print("\n🏆 TOP 10 HIGHEST CORRELATIONS:")
    for i, row in correlation_df.head(10).iterrows():
        print(f"{i+1:2d}. {row['pair1']} ↔ {row['pair2']}: {row['correlation']:.4f}")

    # Test cointegration for top 3 pairs
    print("\n🧪 COINTEGRATION TESTS (Engle-Granger):")

    top_3_pairs = []

    for i, row in correlation_df.head(3).iterrows():
        pair1, pair2 = row["pair1"], row["pair2"]

        # Get aligned data
        y = price_matrix[pair1].dropna()
        x = price_matrix[pair2].dropna()
        common_idx = y.index.intersection(x.index)
        y_clean = y.loc[common_idx]
        x_clean = x.loc[common_idx]

        # Cointegration test
        try:
            coint_stat, p_value, critical_values = coint(y_clean, x_clean)
            cointegrated = p_value < 0.05

            print(f"\n{i+1}. {pair1} vs {pair2}")
            print(f"   Correlation: {row['correlation']:.4f}")
            print(f"   Cointegration p-value: {p_value:.6f}")
            print(f"   Cointegrated: {'✅ YES' if cointegrated else '❌ NO'}")

            top_3_pairs.append(
                {
                    "pair1": pair1,
                    "pair2": pair2,
                    "correlation": row["correlation"],
                    "p_value": p_value,
                    "cointegrated": cointegrated,
                    "y_data": y_clean,
                    "x_data": x_clean,
                }
            )

        except Exception as e:
            print(f"   Error testing {pair1} vs {pair2}: {e}")

    # Plot the top 3 pairs
    print(f"\n📊 PLOTTING TOP 3 PAIRS...")

    fig, axes = plt.subplots(3, 3, figsize=(20, 14))
    fig.suptitle(
        "Top 3 Highest Correlated Cryptocurrency Pairs\nPrice, Normalized, and Spread/Z-Score",
        fontsize=16,
    )

    for i, pair_info in enumerate(top_3_pairs):
        if i >= 3:
            break

        pair1 = pair_info["pair1"]
        pair2 = pair_info["pair2"]
        y_data = pair_info["y_data"]
        x_data = pair_info["x_data"]

        # Normalize prices for comparison
        y_norm = y_data / y_data.iloc[0]
        x_norm = x_data / x_data.iloc[0]

        # Hedge ratio via simple OLS (for visualization; independent from full analyzer)
        try:
            import statsmodels.api as sm

            x_const = sm.add_constant(x_data.values)
            model = sm.OLS(y_data.values, x_const).fit()
            intercept = float(model.params[0])
            hedge_ratio = float(model.params[1])
        except Exception:
            intercept = 0.0
            hedge_ratio = 1.0

        # Spread and Z-score
        spread = y_data - hedge_ratio * x_data - intercept
        spread_mean = spread.mean()
        spread_std = spread.std()
        z_score = (spread - spread_mean) / (spread_std if spread_std != 0 else 1.0)

        # Plot 1: Percent change (returns)
        y_pct = y_data.pct_change().fillna(0)
        x_pct = x_data.pct_change().fillna(0)
        axes[i, 0].plot(y_pct.index, y_pct, label=f"{pair1} %Δ", alpha=0.8, linewidth=1)
        axes[i, 0].plot(x_pct.index, x_pct, label=f"{pair2} %Δ", alpha=0.8, linewidth=1)
        axes[i, 0].set_title(
            f'Percent Change: {pair1} vs {pair2}\nCorr: {pair_info["correlation"]:.4f}, p={pair_info.get("p_value", float("nan")):.4f}'
        )
        axes[i, 0].set_ylabel("Percent Change")
        axes[i, 0].legend()
        axes[i, 0].grid(True, alpha=0.3)

        # Plot 2: Normalized prices
        axes[i, 1].plot(
            y_norm.index, y_norm, label=f"{pair1} (norm)", alpha=0.8, linewidth=1.5
        )
        axes[i, 1].plot(
            x_norm.index, x_norm, label=f"{pair2} (norm)", alpha=0.8, linewidth=1.5
        )

        cointegration_status = (
            "Cointegrated ✅" if pair_info["cointegrated"] else "Not Cointegrated ❌"
        )
        axes[i, 1].set_title(
            f'Normalized Prices\n{cointegration_status} (p={pair_info["p_value"]:.4f}), β={hedge_ratio:.4f}'
        )
        axes[i, 1].set_ylabel("Normalized Price")
        axes[i, 1].legend()
        axes[i, 1].grid(True, alpha=0.3)

        # Plot 3: Spread and Z-score
        ax3 = axes[i, 2]
        ax3.plot(spread.index, spread, color="tab:red", label="Spread", linewidth=1)
        ax3.axhline(
            spread_mean, color="black", linestyle="--", linewidth=1, label="Mean"
        )
        ax3.axhline(
            spread_mean + 2 * spread_std,
            color="orange",
            linestyle="--",
            linewidth=1,
            label="+2σ",
        )
        ax3.axhline(
            spread_mean - 2 * spread_std,
            color="orange",
            linestyle="--",
            linewidth=1,
            label="-2σ",
        )
        ax3.set_ylabel("Spread")
        ax3_t = ax3.twinx()
        ax3_t.plot(z_score.index, z_score, color="tab:blue", alpha=0.6, label="Z-Score")
        ax3_t.set_ylabel("Z-Score")
        ax3.set_title("Spread and Z-Score")
        # Build combined legend
        lines, labels = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3_t.get_legend_handles_labels()
        ax3.legend(lines + lines2, labels + labels2, loc="upper right")

    plt.tight_layout()

    # Save plot
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"top_3_crypto_pairs_{timestamp}.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"📊 Plot saved as: {filename}")

    plt.show()

    # Save results
    results = {
        "timestamp": timestamp,
        "total_pairs_analyzed": len(valid_symbols),
        "top_correlations": correlation_df.head(10).to_dict("records"),
        "top_3_detailed": [
            {
                "pair1": p["pair1"],
                "pair2": p["pair2"],
                "correlation": p["correlation"],
                "cointegration_p_value": p["p_value"],
                "cointegrated": p["cointegrated"],
            }
            for p in top_3_pairs
        ],
    }

    import json

    with open(f"pairs_analysis_results_{timestamp}.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n✨ Analysis completed!")
    print(f"💾 Results saved to: pairs_analysis_results_{timestamp}.json")


if __name__ == "__main__":
    main()
