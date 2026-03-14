"""
Pairs Trading Analyzer for Cryptocurrency Data
Performs correlation analysis, cointegration testing, and Engle-Granger tests
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
import warnings
import itertools
from typing import Dict, List, Tuple, Any
import json
from datetime import datetime

warnings.filterwarnings("ignore")


class PairsTradingAnalyzer:
    """Comprehensive pairs trading analysis for cryptocurrency data"""

    def __init__(self, data_file: str):
        """
        Initialize with the Binance data file

        Args:
            data_file: Path to the CSV file containing price data
        """
        self.data_file = data_file
        self.df = None
        self.price_matrix = None
        self.correlation_matrix = None
        self.cointegration_results = []
        self.top_pairs = []

        self.load_and_prepare_data()

    def load_and_prepare_data(self):
        """Load and prepare the price data for analysis"""
        print("📊 Loading and preparing data for pairs trading analysis...")

        # Load the data
        self.df = pd.read_csv(self.data_file)
        self.df["datetime"] = pd.to_datetime(self.df["datetime"])

        print(f"✅ Loaded {len(self.df):,} data points")
        print(
            f"📅 Date range: {self.df['datetime'].min()} to {self.df['datetime'].max()}"
        )

        # Get unique symbols
        symbols = self.df["symbol"].unique()
        print(f"💰 Found {len(symbols)} unique trading pairs")

        # Create price matrix (pivot table)
        self.price_matrix = self.df.pivot(
            index="datetime", columns="symbol", values="close"
        )

        # Remove columns with too many missing values (less than 80% data)
        min_data_points = len(self.price_matrix) * 0.8
        valid_symbols = []

        for symbol in self.price_matrix.columns:
            non_null_count = self.price_matrix[symbol].notna().sum()
            if non_null_count >= min_data_points:
                valid_symbols.append(symbol)
            else:
                print(
                    f"⚠️  Excluding {symbol}: only {non_null_count} data points ({non_null_count/len(self.price_matrix)*100:.1f}%)"
                )

        # Keep only valid symbols
        self.price_matrix = self.price_matrix[valid_symbols]

        # Forward fill missing values (common in crypto data)
        self.price_matrix = self.price_matrix.fillna(method="ffill")

        # Drop any remaining rows with NaN values
        self.price_matrix = self.price_matrix.dropna()

        print(
            f"✅ Price matrix prepared: {self.price_matrix.shape[0]} time periods × {self.price_matrix.shape[1]} pairs"
        )
        print(f"📈 Valid pairs: {', '.join(sorted(valid_symbols))}")

    def calculate_correlations(self) -> pd.DataFrame:
        """
        Calculate correlation matrix for all pairs

        Returns:
            Correlation matrix DataFrame
        """
        print("\n🔗 Calculating price correlations...")

        # Calculate log returns for better correlation analysis
        log_returns = np.log(self.price_matrix / self.price_matrix.shift(1)).dropna()
        print(
            f"   Processing {log_returns.shape[0]} time steps across {log_returns.shape[1]} pairs..."
        )

        # Calculate correlation matrix
        self.correlation_matrix = log_returns.corr()

        print(
            f"✅ Correlation matrix calculated for {len(self.correlation_matrix)} pairs"
        )

        # Find top correlations (excluding self-correlation)
        correlation_pairs = []

        for i in range(len(self.correlation_matrix.columns)):
            if i % 10 == 0:
                print(
                    f"   Building correlation pair list... row {i+1}/{len(self.correlation_matrix.columns)}"
                )
            for j in range(i + 1, len(self.correlation_matrix.columns)):
                symbol1 = self.correlation_matrix.columns[i]
                symbol2 = self.correlation_matrix.columns[j]
                corr_value = self.correlation_matrix.iloc[i, j]

                correlation_pairs.append(
                    {
                        "pair1": symbol1,
                        "pair2": symbol2,
                        "correlation": corr_value,
                        "abs_correlation": abs(corr_value),
                    }
                )

        # Sort by absolute correlation
        correlation_pairs_df = pd.DataFrame(correlation_pairs)
        correlation_pairs_df = correlation_pairs_df.sort_values(
            "abs_correlation", ascending=False
        )

        print("\n🏆 TOP 10 HIGHEST CORRELATIONS:")
        print(f"{'Rank':<4} {'Pair 1':<12} {'Pair 2':<12} {'Correlation':<12}")
        print("-" * 50)

        for i, row in correlation_pairs_df.head(10).iterrows():
            print(
                f"{i+1:<4} {row['pair1']:<12} {row['pair2']:<12} {row['correlation']:<11.4f}"
            )

        return correlation_pairs_df

    def adf_test(self, series: pd.Series, name: str = "") -> Dict[str, Any]:
        """
        Perform Augmented Dickey-Fuller test for stationarity

        Args:
            series: Time series to test
            name: Name of the series for reporting

        Returns:
            Dictionary with test results
        """
        result = adfuller(series.dropna())

        return {
            "name": name,
            "adf_statistic": result[0],
            "p_value": result[1],
            "critical_values": result[4],
            "is_stationary": result[1] < 0.05,
        }

    def engle_granger_test(
        self, y: pd.Series, x: pd.Series, pair_name: str
    ) -> Dict[str, Any]:
        """
        Perform Engle-Granger cointegration test

        Args:
            y: Dependent variable (price series)
            x: Independent variable (price series)
            pair_name: Name of the pair for reporting

        Returns:
            Dictionary with test results
        """
        # Ensure both series have the same index
        common_index = y.index.intersection(x.index)
        y_aligned = y.loc[common_index]
        x_aligned = x.loc[common_index]

        # Remove any NaN values
        mask = ~(y_aligned.isna() | x_aligned.isna())
        y_clean = y_aligned[mask]
        x_clean = x_aligned[mask]

        if len(y_clean) < 50:  # Need sufficient data
            return {
                "pair": pair_name,
                "error": "Insufficient data points",
                "cointegrated": False,
            }

        try:
            # Step 1: Run cointegration test using statsmodels
            coint_stat, p_value, critical_values = coint(y_clean, x_clean)

            # Step 2: Manual Engle-Granger procedure
            # Regress y on x
            x_with_const = np.column_stack([np.ones(len(x_clean)), x_clean])
            ols_result = OLS(y_clean, x_with_const).fit()

            # Get residuals
            residuals = ols_result.resid

            # Test residuals for stationarity
            adf_result = self.adf_test(pd.Series(residuals), f"{pair_name}_residuals")

            # Calculate hedge ratio (beta coefficient)
            hedge_ratio = ols_result.params[1]
            intercept = ols_result.params[0]

            # Calculate spread
            spread = y_clean - hedge_ratio * x_clean - intercept
            spread_std = spread.std()

            return {
                "pair": pair_name,
                "y_symbol": y.name,
                "x_symbol": x.name,
                "coint_statistic": coint_stat,
                "coint_p_value": p_value,
                "coint_critical_values": critical_values,
                "cointegrated": p_value < 0.05,
                "hedge_ratio": hedge_ratio,
                "intercept": intercept,
                "r_squared": ols_result.rsquared,
                "residuals_adf": adf_result,
                "spread_std": spread_std,
                "spread_mean": spread.mean(),
                "n_observations": len(y_clean),
            }

        except Exception as e:
            return {"pair": pair_name, "error": str(e), "cointegrated": False}

    def test_cointegration_all_pairs(self, max_pairs: int = 50) -> List[Dict[str, Any]]:
        """
        Test cointegration for all pairs (or top correlated pairs)

        Args:
            max_pairs: Maximum number of pairs to test

        Returns:
            List of cointegration test results
        """
        print(f"\n🧪 Testing cointegration for top {max_pairs} correlated pairs...")

        # Get correlation pairs
        correlation_pairs_df = self.calculate_correlations()

        # Test top correlated pairs
        results = []

        total_to_test = min(max_pairs, len(correlation_pairs_df))
        print(f"🧮 Preparing to test {total_to_test} pairs for cointegration...")

        for idx, item in enumerate(
            correlation_pairs_df.head(max_pairs).iterrows(), start=1
        ):
            i, row = item
            pair1 = row["pair1"]
            pair2 = row["pair2"]
            pair_name = f"{pair1}_vs_{pair2}"

            if idx == 1 or idx % 5 == 0 or idx == total_to_test:
                print(
                    f"   [{idx}/{total_to_test}] Testing {pair1} vs {pair2} (corr: {row['correlation']:.4f})"
                )

            # Test both directions (y vs x and x vs y)
            y_series = self.price_matrix[pair1]
            x_series = self.price_matrix[pair2]

            # Test pair1 vs pair2
            result1 = self.engle_granger_test(y_series, x_series, f"{pair1}_vs_{pair2}")
            if "error" not in result1:
                result1["correlation"] = row["correlation"]
                result1["direction"] = f"{pair1} ~ {pair2}"
                results.append(result1)

            # Test pair2 vs pair1 (reverse)
            result2 = self.engle_granger_test(x_series, y_series, f"{pair2}_vs_{pair1}")
            if "error" not in result2:
                result2["correlation"] = row["correlation"]
                result2["direction"] = f"{pair2} ~ {pair1}"
                results.append(result2)

        # Sort by p-value (most significant first)
        results = sorted(results, key=lambda x: x.get("coint_p_value", 1.0))

        self.cointegration_results = results

        # Display results
        print(f"\n🎯 COINTEGRATION TEST RESULTS:")
        print(
            f"{'Rank':<4} {'Pair':<25} {'P-Value':<10} {'Hedge Ratio':<12} {'R²':<8} {'Cointegrated':<12}"
        )
        print("-" * 80)

        cointegrated_count = 0
        for i, result in enumerate(results[:20], 1):  # Show top 20
            if "error" not in result:
                cointegrated = "✅ Yes" if result["cointegrated"] else "❌ No"
                if result["cointegrated"]:
                    cointegrated_count += 1

                print(
                    f"{i:<4} {result['direction']:<25} {result['coint_p_value']:<9.4f} {result['hedge_ratio']:<11.4f} {result['r_squared']:<7.3f} {cointegrated:<12}"
                )

        print(
            f"\n📊 Summary: {cointegrated_count} cointegrated pairs found out of {len(results)} tested"
        )

        return results

    def get_top_cointegrated_pairs(self, n: int = 3) -> List[Dict[str, Any]]:
        """
        Get top N cointegrated pairs for further analysis

        Args:
            n: Number of top pairs to return

        Returns:
            List of top cointegrated pairs
        """
        if not self.cointegration_results:
            print(
                "⚠️  No cointegration results available. Run test_cointegration_all_pairs() first."
            )
            return []

        # Filter only cointegrated pairs and sort by significance
        cointegrated_pairs = [
            r for r in self.cointegration_results if r.get("cointegrated", False)
        ]

        if not cointegrated_pairs:
            print("❌ No cointegrated pairs found!")
            return []

        # Sort by p-value (most significant first) and R-squared (highest first)
        top_pairs = sorted(
            cointegrated_pairs, key=lambda x: (x["coint_p_value"], -x["r_squared"])
        )[:n]

        self.top_pairs = top_pairs

        print(f"\n🏆 TOP {n} COINTEGRATED PAIRS FOR TRADING:")
        for i, pair in enumerate(top_pairs, 1):
            print(f"{i}. {pair['direction']}")
            print(f"   P-value: {pair['coint_p_value']:.6f}")
            print(f"   Hedge Ratio: {pair['hedge_ratio']:.4f}")
            print(f"   R²: {pair['r_squared']:.4f}")
            print(f"   Correlation: {pair['correlation']:.4f}")
            print()

        return top_pairs

    def plot_correlation_heatmap(self, figsize: Tuple[int, int] = (12, 10)):
        """
        Plot correlation heatmap

        Args:
            figsize: Figure size tuple
        """
        if self.correlation_matrix is None:
            self.calculate_correlations()

        plt.figure(figsize=figsize)

        # Full-square heatmap (no triangle masking)
        sns.heatmap(
            self.correlation_matrix,
            annot=True,
            cmap="RdYlBu_r",
            center=0,
            square=True,
            fmt=".3f",
            cbar_kws={"shrink": 0.8},
        )

        plt.title(
            "Cryptocurrency Pairs Correlation Matrix\n(Log Returns)",
            fontsize=16,
            pad=20,
        )
        plt.tight_layout()

        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"correlation_heatmap_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"📊 Correlation heatmap saved as: {filename}")

        plt.show()

    def plot_correlation_clustermap(
        self,
        figsize: Tuple[int, int] = (12, 12),
        method: str = "average",
        metric: str = "euclidean",
    ):
        """
        Plot clustered correlation heatmap with dendrograms

        Args:
            figsize: Figure size tuple
            method: Linkage method for clustering (e.g., 'average', 'ward')
            metric: Distance metric (e.g., 'euclidean', 'correlation')
        """
        if self.correlation_matrix is None:
            self.calculate_correlations()

        print("\n🧭 Creating clustered correlation heatmap (with dendrograms)...")

        g = sns.clustermap(
            self.correlation_matrix,
            method=method,
            metric=metric,
            cmap="RdYlBu_r",
            center=0,
            figsize=figsize,
            annot=False,
            cbar_kws={"shrink": 0.8},
        )

        g.fig.suptitle(
            "Clustered Correlation Matrix with Dendrograms\n(Log Returns)",
            fontsize=16,
            y=1.02,
        )

        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"correlation_heatmap_clustered_{timestamp}.png"
        g.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"📊 Clustered correlation heatmap saved as: {filename}")

    def plot_top_pairs_analysis(self, save_plots: bool = True):
        """
        Plot detailed analysis of top cointegrated pairs

        Args:
            save_plots: Whether to save plots to files
        """
        if not self.top_pairs:
            print("⚠️  No top pairs available. Run get_top_cointegrated_pairs() first.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for i, pair_info in enumerate(self.top_pairs, 1):
            y_symbol = pair_info["y_symbol"]
            x_symbol = pair_info["x_symbol"]
            hedge_ratio = pair_info["hedge_ratio"]
            intercept = pair_info["intercept"]

            # Get the price data
            y_data = self.price_matrix[y_symbol].dropna()
            x_data = self.price_matrix[x_symbol].dropna()

            # Align data
            common_index = y_data.index.intersection(x_data.index)
            y_aligned = y_data.loc[common_index]
            x_aligned = x_data.loc[common_index]

            # Calculate spread
            spread = y_aligned - hedge_ratio * x_aligned - intercept

            # Create subplot figure
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(
                f"Pairs Trading Analysis: {y_symbol} vs {x_symbol}\n"
                f"β={hedge_ratio:.4f}, R²={pair_info['r_squared']:.4f}, p={pair_info['coint_p_value']:.6f}",
                fontsize=16,
                y=0.98,
            )

            # Plot 1: Percent change (returns)
            y_pct = y_aligned.pct_change().fillna(0)
            x_pct = x_aligned.pct_change().fillna(0)
            axes[0, 0].plot(
                common_index, y_pct, label=f"{y_symbol} %Δ", alpha=0.8, linewidth=1
            )
            axes[0, 0].plot(
                common_index, x_pct, label=f"{x_symbol} %Δ", alpha=0.8, linewidth=1
            )
            axes[0, 0].set_title("Percent Change (Returns)")
            axes[0, 0].set_ylabel("Percent Change")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            # Plot 2: Normalized prices (for better comparison)
            y_norm = y_aligned / y_aligned.iloc[0]
            x_norm = x_aligned / x_aligned.iloc[0]
            axes[0, 1].plot(
                common_index,
                y_norm,
                label=f"{y_symbol} (normalized)",
                alpha=0.8,
                linewidth=1.5,
            )
            axes[0, 1].plot(
                common_index,
                x_norm,
                label=f"{x_symbol} (normalized)",
                alpha=0.8,
                linewidth=1.5,
            )
            axes[0, 1].set_title("Normalized Price Series")
            axes[0, 1].set_ylabel("Normalized Price")
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

            # Plot 3: Spread
            axes[1, 0].plot(common_index, spread, color="red", alpha=0.7, linewidth=1)
            axes[1, 0].axhline(
                y=spread.mean(), color="black", linestyle="--", alpha=0.7, label="Mean"
            )
            axes[1, 0].axhline(
                y=spread.mean() + 2 * spread.std(),
                color="orange",
                linestyle="--",
                alpha=0.7,
                label="+2σ",
            )
            axes[1, 0].axhline(
                y=spread.mean() - 2 * spread.std(),
                color="orange",
                linestyle="--",
                alpha=0.7,
                label="-2σ",
            )
            axes[1, 0].set_title("Spread (Y - β*X - α)")
            axes[1, 0].set_ylabel("Spread")
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

            # Plot 4: Scatter plot with regression line
            axes[1, 1].scatter(x_aligned, y_aligned, alpha=0.5, s=1)
            # Regression line
            x_range = np.linspace(x_aligned.min(), x_aligned.max(), 100)
            y_pred = hedge_ratio * x_range + intercept
            axes[1, 1].plot(
                x_range,
                y_pred,
                "r-",
                linewidth=2,
                label=f"y = {hedge_ratio:.4f}x + {intercept:.4f}",
            )
            axes[1, 1].set_xlabel(f"{x_symbol} Price")
            axes[1, 1].set_ylabel(f"{y_symbol} Price")
            axes[1, 1].set_title("Price Relationship & Regression")
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()

            if save_plots:
                filename = f"pairs_analysis_{i}_{y_symbol.replace('/', '_')}_vs_{x_symbol.replace('/', '_')}_{timestamp}.png"
                plt.savefig(filename, dpi=300, bbox_inches="tight")
                print(f"📊 Pair {i} analysis saved as: {filename}")

            plt.show()

    def generate_trading_signals(
        self, pair_info: Dict[str, Any], z_threshold: float = 2.0
    ) -> pd.DataFrame:
        """
        Generate trading signals based on spread mean reversion

        Args:
            pair_info: Cointegration test results for a pair
            z_threshold: Z-score threshold for signals

        Returns:
            DataFrame with trading signals
        """
        y_symbol = pair_info["y_symbol"]
        x_symbol = pair_info["x_symbol"]
        hedge_ratio = pair_info["hedge_ratio"]
        intercept = pair_info["intercept"]

        # Get aligned data
        y_data = self.price_matrix[y_symbol].dropna()
        x_data = self.price_matrix[x_symbol].dropna()
        common_index = y_data.index.intersection(x_data.index)
        y_aligned = y_data.loc[common_index]
        x_aligned = x_data.loc[common_index]

        # Calculate spread and z-score
        spread = y_aligned - hedge_ratio * x_aligned - intercept
        spread_mean = spread.mean()
        spread_std = spread.std()
        z_score = (spread - spread_mean) / spread_std

        # Generate signals
        signals = pd.DataFrame(index=common_index)
        signals["y_price"] = y_aligned
        signals["x_price"] = x_aligned
        signals["spread"] = spread
        signals["z_score"] = z_score

        # Signal logic:
        # When z_score > threshold: spread is high, short Y and long X
        # When z_score < -threshold: spread is low, long Y and short X
        # When |z_score| < 0.5: close positions

        signals["signal"] = 0
        signals.loc[z_score > z_threshold, "signal"] = -1  # Short Y, Long X
        signals.loc[z_score < -z_threshold, "signal"] = 1  # Long Y, Short X
        signals.loc[abs(z_score) < 0.5, "signal"] = 0  # Close positions

        # Calculate position changes
        signals["position_change"] = signals["signal"].diff()
        signals["trade"] = (signals["position_change"] != 0) & (
            signals["position_change"].notna()
        )

        return signals

    def save_analysis_results(self):
        """Save all analysis results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save correlation matrix
        if self.correlation_matrix is not None:
            corr_filename = f"correlation_matrix_{timestamp}.csv"
            self.correlation_matrix.to_csv(corr_filename)
            print(f"💾 Correlation matrix saved to: {corr_filename}")

        # Save cointegration results
        if self.cointegration_results:
            results_df = pd.DataFrame(self.cointegration_results)
            results_filename = f"cointegration_results_{timestamp}.csv"
            results_df.to_csv(results_filename, index=False)
            print(f"💾 Cointegration results saved to: {results_filename}")

            # Save as JSON for better structure
            json_filename = f"cointegration_results_{timestamp}.json"
            with open(json_filename, "w") as f:
                json.dump(self.cointegration_results, f, indent=2, default=str)
            print(f"💾 Cointegration results (JSON) saved to: {json_filename}")

        # Save top pairs analysis
        if self.top_pairs:
            top_pairs_filename = f"top_cointegrated_pairs_{timestamp}.json"
            with open(top_pairs_filename, "w") as f:
                json.dump(self.top_pairs, f, indent=2, default=str)
            print(f"💾 Top pairs analysis saved to: {top_pairs_filename}")


def main():
    """Main function to run pairs trading analysis"""
    # Use the most recent Binance data file
    import glob

    data_files = glob.glob("binance_90day_top30_*.csv")
    if not data_files:
        print(
            "❌ No Binance data files found! Please run binance_deep_collector.py first."
        )
        return

    latest_file = max(data_files)
    print(f"📂 Using data file: {latest_file}")

    # Initialize analyzer
    analyzer = PairsTradingAnalyzer(latest_file)

    # Run correlation analysis
    print("\n" + "=" * 80)
    print("🔗 STEP 1: CORRELATION ANALYSIS")
    print("=" * 80)
    correlation_df = analyzer.calculate_correlations()

    # Plot correlation heatmap
    analyzer.plot_correlation_heatmap()
    # Also plot clustered heatmap with dendrograms
    analyzer.plot_correlation_clustermap()

    # Run cointegration tests
    print("\n" + "=" * 80)
    print("🧪 STEP 2: COINTEGRATION TESTING")
    print("=" * 80)
    cointegration_results = analyzer.test_cointegration_all_pairs(max_pairs=30)

    # Get top cointegrated pairs
    print("\n" + "=" * 80)
    print("🏆 STEP 3: TOP COINTEGRATED PAIRS")
    print("=" * 80)
    top_pairs = analyzer.get_top_cointegrated_pairs(n=3)

    if top_pairs:
        # Plot detailed analysis
        print("\n" + "=" * 80)
        print("📊 STEP 4: DETAILED PAIR ANALYSIS & PLOTS")
        print("=" * 80)
        analyzer.plot_top_pairs_analysis()

        # Generate trading signals for the best pair
        print("\n" + "=" * 80)
        print("📈 STEP 5: TRADING SIGNALS")
        print("=" * 80)
        best_pair = top_pairs[0]
        signals = analyzer.generate_trading_signals(best_pair)

        # Show signal statistics
        signal_counts = signals["signal"].value_counts()
        trade_count = signals["trade"].sum()

        print(f"📊 Trading Signals for {best_pair['direction']}:")
        print(f"   Long positions: {signal_counts.get(1, 0)}")
        print(f"   Short positions: {signal_counts.get(-1, 0)}")
        print(f"   Neutral positions: {signal_counts.get(0, 0)}")
        print(f"   Total trades: {trade_count}")

        # Save signals
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        signals_filename = f"trading_signals_{best_pair['y_symbol'].replace('/', '_')}_vs_{best_pair['x_symbol'].replace('/', '_')}_{timestamp}.csv"
        signals.to_csv(signals_filename)
        print(f"💾 Trading signals saved to: {signals_filename}")

    # Save all results
    print("\n" + "=" * 80)
    print("💾 STEP 6: SAVING RESULTS")
    print("=" * 80)
    analyzer.save_analysis_results()

    print("\n✨ Pairs trading analysis completed!")
    print("📊 Check the generated plots and CSV files for detailed results.")


if __name__ == "__main__":
    main()
