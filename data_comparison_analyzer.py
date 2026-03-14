"""
Advanced Data Analysis and Comparison Tool
Analyzes collected data from Binance, OKX, and Uniswap V3
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple
import warnings

warnings.filterwarnings("ignore")


class CrossExchangeAnalyzer:
    """Analyzer for comparing data across different exchanges"""

    def __init__(self):
        self.cex_data = None
        self.uniswap_data = None
        self.analysis_results = {}

    def load_data_from_files(
        self, cex_file: str = None, uniswap_file: str = None, json_file: str = None
    ):
        """
        Load data from saved CSV files or JSON

        Args:
            cex_file: Path to CEX CSV file
            uniswap_file: Path to Uniswap CSV file
            json_file: Path to complete JSON file
        """
        if json_file:
            print(f"📂 Loading data from JSON: {json_file}")
            with open(json_file, "r") as f:
                data = json.load(f)

            # Convert back to DataFrames
            if data["cex_data"]:
                cex_dfs = [pd.DataFrame(df_data) for df_data in data["cex_data"]]
                self.cex_data = pd.concat(cex_dfs, ignore_index=True)
                self.cex_data["datetime"] = pd.to_datetime(self.cex_data["datetime"])

            if data["uniswap_data"]:
                uni_dfs = [pd.DataFrame(df_data) for df_data in data["uniswap_data"]]
                self.uniswap_data = pd.concat(uni_dfs, ignore_index=True)
                self.uniswap_data["datetime"] = pd.to_datetime(
                    self.uniswap_data["datetime"]
                )

        else:
            if cex_file:
                print(f"📂 Loading CEX data from: {cex_file}")
                self.cex_data = pd.read_csv(cex_file)
                self.cex_data["datetime"] = pd.to_datetime(self.cex_data["datetime"])

            if uniswap_file:
                print(f"📂 Loading Uniswap data from: {uniswap_file}")
                self.uniswap_data = pd.read_csv(uniswap_file)
                self.uniswap_data["datetime"] = pd.to_datetime(
                    self.uniswap_data["datetime"]
                )

    def analyze_price_differences(self) -> Dict[str, Any]:
        """
        Analyze price differences between exchanges for common pairs

        Returns:
            Dictionary with price difference analysis
        """
        print("\n💰 PRICE DIFFERENCE ANALYSIS")
        print("=" * 50)

        if self.cex_data is None:
            print("❌ No CEX data available for price analysis")
            return {}

        results = {
            "cross_exchange_comparison": [],
            "arbitrage_opportunities": [],
            "price_correlations": {},
        }

        # Find common symbols between exchanges
        binance_symbols = set(
            self.cex_data[self.cex_data["exchange"] == "binance"]["symbol"].unique()
        )
        okx_symbols = set(
            self.cex_data[self.cex_data["exchange"] == "okx"]["symbol"].unique()
        )
        common_symbols = binance_symbols.intersection(okx_symbols)

        print(f"Found {len(common_symbols)} common trading pairs:")

        for symbol in common_symbols:
            binance_data = self.cex_data[
                (self.cex_data["exchange"] == "binance")
                & (self.cex_data["symbol"] == symbol)
            ].copy()

            okx_data = self.cex_data[
                (self.cex_data["exchange"] == "okx")
                & (self.cex_data["symbol"] == symbol)
            ].copy()

            if len(binance_data) > 0 and len(okx_data) > 0:
                # Calculate average prices
                binance_avg = binance_data["close"].mean()
                okx_avg = okx_data["close"].mean()

                # Calculate price difference
                price_diff = abs(binance_avg - okx_avg)
                price_diff_pct = (price_diff / min(binance_avg, okx_avg)) * 100

                comparison = {
                    "symbol": symbol,
                    "binance_avg_price": binance_avg,
                    "okx_avg_price": okx_avg,
                    "price_difference": price_diff,
                    "price_diff_percentage": price_diff_pct,
                    "higher_exchange": "binance" if binance_avg > okx_avg else "okx",
                }

                results["cross_exchange_comparison"].append(comparison)

                # Identify potential arbitrage (>0.5% difference)
                if price_diff_pct > 0.5:
                    results["arbitrage_opportunities"].append(comparison)

                print(
                    f"   {symbol}: Binance ${binance_avg:.4f} | OKX ${okx_avg:.4f} | Diff: {price_diff_pct:.2f}%"
                )

        # Find top arbitrage opportunities
        if results["arbitrage_opportunities"]:
            print(f"\n🎯 Top arbitrage opportunities (>{0.5}% difference):")
            sorted_arb = sorted(
                results["arbitrage_opportunities"],
                key=lambda x: x["price_diff_percentage"],
                reverse=True,
            )

            for i, opp in enumerate(sorted_arb[:5], 1):
                higher_ex = opp["higher_exchange"]
                lower_ex = "binance" if higher_ex == "okx" else "okx"
                print(
                    f"   {i}. {opp['symbol']}: Buy on {lower_ex}, sell on {higher_ex} ({opp['price_diff_percentage']:.2f}% profit)"
                )

        self.analysis_results["price_analysis"] = results
        return results

    def analyze_volume_patterns(self) -> Dict[str, Any]:
        """
        Analyze volume patterns across exchanges

        Returns:
            Volume pattern analysis results
        """
        print("\n📊 VOLUME PATTERN ANALYSIS")
        print("=" * 50)

        results = {
            "cex_volume_comparison": {},
            "uniswap_volume_analysis": {},
            "trading_intensity": {},
        }

        # CEX Volume Analysis
        if self.cex_data is not None:
            # Volume by exchange
            exchange_volumes = (
                self.cex_data.groupby(["exchange", "symbol"])["volume"]
                .sum()
                .reset_index()
            )

            print("CEX Volume Leaders:")
            for exchange in ["binance", "okx"]:
                exchange_data = exchange_volumes[
                    exchange_volumes["exchange"] == exchange
                ]
                if not exchange_data.empty:
                    top_volume = exchange_data.nlargest(3, "volume")
                    print(f"\n   {exchange.upper()}:")
                    for _, row in top_volume.iterrows():
                        print(f"      {row['symbol']}: {row['volume']:,.0f}")

                    results["cex_volume_comparison"][exchange] = top_volume.to_dict(
                        "records"
                    )

        # Uniswap Volume Analysis
        if self.uniswap_data is not None:
            # Volume by pair
            pair_volumes = (
                self.uniswap_data.groupby("pair")["amountUSD"]
                .sum()
                .sort_values(ascending=False)
            )

            print(f"\n   UNISWAP V3:")
            for pair, volume in pair_volumes.head(5).items():
                swap_count = len(self.uniswap_data[self.uniswap_data["pair"] == pair])
                avg_swap_size = volume / swap_count
                print(
                    f"      {pair}: ${volume:,.0f} ({swap_count} swaps, avg: ${avg_swap_size:,.0f})"
                )

            results["uniswap_volume_analysis"] = {
                "top_pairs": pair_volumes.head(5).to_dict(),
                "total_volume": pair_volumes.sum(),
                "total_swaps": len(self.uniswap_data),
            }

        self.analysis_results["volume_analysis"] = results
        return results

    def analyze_trading_patterns(self) -> Dict[str, Any]:
        """
        Analyze trading patterns and market behavior

        Returns:
            Trading pattern analysis results
        """
        print("\n📈 TRADING PATTERN ANALYSIS")
        print("=" * 50)

        results = {
            "hourly_patterns": {},
            "volatility_analysis": {},
            "market_efficiency": {},
        }

        # CEX Trading Patterns
        if self.cex_data is not None:
            # Add hour column
            self.cex_data["hour"] = self.cex_data["datetime"].dt.hour

            # Hourly volume patterns
            hourly_volume = (
                self.cex_data.groupby(["exchange", "hour"])["volume"]
                .mean()
                .reset_index()
            )

            # Volatility analysis (high-low range as % of close)
            self.cex_data["volatility"] = (
                (self.cex_data["high"] - self.cex_data["low"]) / self.cex_data["close"]
            ) * 100

            volatility_by_pair = (
                self.cex_data.groupby(["exchange", "symbol"])["volatility"]
                .mean()
                .reset_index()
            )

            print("Average Volatility by Pair (High-Low range %):")
            for exchange in ["binance", "okx"]:
                exchange_vol = volatility_by_pair[
                    volatility_by_pair["exchange"] == exchange
                ]
                if not exchange_vol.empty:
                    print(f"\n   {exchange.upper()}:")
                    top_volatile = exchange_vol.nlargest(3, "volatility")
                    for _, row in top_volatile.iterrows():
                        print(f"      {row['symbol']}: {row['volatility']:.2f}%")

            results["volatility_analysis"] = volatility_by_pair.to_dict("records")

        # Uniswap Trading Patterns
        if self.uniswap_data is not None:
            # Add hour column
            self.uniswap_data["hour"] = self.uniswap_data["datetime"].dt.hour

            # Swap size distribution
            swap_sizes = self.uniswap_data["amountUSD"].describe()

            # Large transaction analysis (>$10k)
            large_swaps = self.uniswap_data[self.uniswap_data["amountUSD"] > 10000]

            print(f"\nUniswap V3 Trading Patterns:")
            print(f"   Total swaps: {len(self.uniswap_data):,}")
            print(
                f"   Large swaps (>$10k): {len(large_swaps):,} ({len(large_swaps)/len(self.uniswap_data)*100:.1f}%)"
            )
            print(
                f"   Average swap size: ${self.uniswap_data['amountUSD'].mean():,.0f}"
            )
            print(
                f"   Median swap size: ${self.uniswap_data['amountUSD'].median():,.0f}"
            )

            # Most active trading hours
            hourly_swaps = self.uniswap_data.groupby("hour").size()
            peak_hours = hourly_swaps.nlargest(3)

            print(f"   Peak trading hours (UTC):")
            for hour, count in peak_hours.items():
                print(f"      {hour:02d}:00 - {count:,} swaps")

            results["uniswap_patterns"] = {
                "swap_size_stats": swap_sizes.to_dict(),
                "large_swaps_count": len(large_swaps),
                "peak_hours": peak_hours.to_dict(),
            }

        self.analysis_results["trading_patterns"] = results
        return results

    def identify_market_opportunities(self) -> Dict[str, Any]:
        """
        Identify potential trading opportunities based on the analysis

        Returns:
            Market opportunities analysis
        """
        print("\n🎯 MARKET OPPORTUNITIES ANALYSIS")
        print("=" * 50)

        opportunities = {
            "arbitrage": [],
            "volume_anomalies": [],
            "volatility_plays": [],
            "recommendations": [],
        }

        # Arbitrage opportunities from price analysis
        if "price_analysis" in self.analysis_results:
            price_analysis = self.analysis_results["price_analysis"]
            if price_analysis.get("arbitrage_opportunities"):
                opportunities["arbitrage"] = price_analysis["arbitrage_opportunities"]

                print("🔄 Arbitrage Opportunities:")
                for opp in opportunities["arbitrage"][:3]:
                    print(
                        f"   • {opp['symbol']}: {opp['price_diff_percentage']:.2f}% spread"
                    )

        # Volume anomalies
        if self.cex_data is not None:
            # Find pairs with unusual volume spikes
            volume_stats = (
                self.cex_data.groupby(["exchange", "symbol"])["volume"]
                .agg(["mean", "std"])
                .reset_index()
            )

            for _, row in volume_stats.iterrows():
                if row["std"] > row["mean"] * 0.5:  # High volume volatility
                    opportunities["volume_anomalies"].append(
                        {
                            "exchange": row["exchange"],
                            "symbol": row["symbol"],
                            "avg_volume": row["mean"],
                            "volume_volatility": row["std"] / row["mean"],
                        }
                    )

        # Generate recommendations
        recommendations = []

        if opportunities["arbitrage"]:
            recommendations.append(
                {
                    "type": "arbitrage",
                    "description": f"Monitor {len(opportunities['arbitrage'])} pairs with >0.5% price differences",
                    "priority": "high",
                }
            )

        if self.uniswap_data is not None:
            large_swap_ratio = len(
                self.uniswap_data[self.uniswap_data["amountUSD"] > 10000]
            ) / len(self.uniswap_data)
            if large_swap_ratio > 0.1:  # More than 10% large swaps
                recommendations.append(
                    {
                        "type": "whale_watching",
                        "description": f"High whale activity on Uniswap ({large_swap_ratio*100:.1f}% large swaps)",
                        "priority": "medium",
                    }
                )

        opportunities["recommendations"] = recommendations

        print("\n💡 Recommendations:")
        for rec in recommendations:
            priority_emoji = (
                "🔥"
                if rec["priority"] == "high"
                else "⚠️" if rec["priority"] == "medium" else "💡"
            )
            print(f"   {priority_emoji} {rec['description']}")

        self.analysis_results["opportunities"] = opportunities
        return opportunities

    def generate_comprehensive_report(self) -> str:
        """
        Generate a comprehensive analysis report

        Returns:
            Formatted report string
        """
        report = []
        report.append("📊 COMPREHENSIVE CRYPTO DATA ANALYSIS REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        # Data Summary
        report.append("📋 DATA SUMMARY")
        report.append("-" * 40)
        if self.cex_data is not None:
            cex_pairs = len(self.cex_data.groupby(["exchange", "symbol"]))
            cex_points = len(self.cex_data)
            report.append(f"CEX Data: {cex_pairs} pairs, {cex_points:,} data points")

        if self.uniswap_data is not None:
            uni_pairs = len(self.uniswap_data["pair"].unique())
            uni_swaps = len(self.uniswap_data)
            total_volume = self.uniswap_data["amountUSD"].sum()
            report.append(
                f"Uniswap Data: {uni_pairs} pairs, {uni_swaps:,} swaps, ${total_volume:,.0f} volume"
            )

        report.append("")

        # Key Findings
        if "price_analysis" in self.analysis_results:
            price_analysis = self.analysis_results["price_analysis"]
            arb_count = len(price_analysis.get("arbitrage_opportunities", []))
            if arb_count > 0:
                report.append("🎯 KEY FINDINGS")
                report.append("-" * 40)
                report.append(f"• {arb_count} arbitrage opportunities identified")

                top_arb = max(
                    price_analysis["arbitrage_opportunities"],
                    key=lambda x: x["price_diff_percentage"],
                )
                report.append(
                    f"• Largest spread: {top_arb['symbol']} ({top_arb['price_diff_percentage']:.2f}%)"
                )
                report.append("")

        # Opportunities
        if "opportunities" in self.analysis_results:
            opportunities = self.analysis_results["opportunities"]
            if opportunities["recommendations"]:
                report.append("💡 RECOMMENDATIONS")
                report.append("-" * 40)
                for rec in opportunities["recommendations"]:
                    report.append(f"• {rec['description']}")
                report.append("")

        return "\n".join(report)

    def save_analysis_report(self, filename: str = None):
        """
        Save the comprehensive analysis report

        Args:
            filename: Optional filename, auto-generated if not provided
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"crypto_analysis_report_{timestamp}.txt"

        report = self.generate_comprehensive_report()

        with open(filename, "w", encoding="utf-8") as f:
            f.write(report)

        print(f"\n📄 Analysis report saved to: {filename}")

        # Also save detailed results as JSON
        json_filename = filename.replace(".txt", "_detailed.json")
        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump(self.analysis_results, f, indent=2, default=str)

        print(f"📄 Detailed results saved to: {json_filename}")


def run_comprehensive_analysis(json_file: str = None):
    """
    Run comprehensive analysis on collected data

    Args:
        json_file: Path to the JSON file with collected data
    """
    analyzer = CrossExchangeAnalyzer()

    # Load data
    if json_file:
        analyzer.load_data_from_files(json_file=json_file)
    else:
        print("❌ Please provide a JSON file path with collected data")
        return

    # Run all analyses
    print("🔍 Starting comprehensive analysis...")
    print("=" * 80)

    analyzer.analyze_price_differences()
    analyzer.analyze_volume_patterns()
    analyzer.analyze_trading_patterns()
    analyzer.identify_market_opportunities()

    # Generate and save report
    analyzer.save_analysis_report()

    # Print summary
    report = analyzer.generate_comprehensive_report()
    print("\n" + report)

    print("\n✨ Analysis completed!")


if __name__ == "__main__":
    # Example usage - replace with actual file path
    import glob

    # Find the most recent JSON file
    json_files = glob.glob("historical_data_complete_*.json")
    if json_files:
        latest_file = max(json_files)
        print(f"Using latest data file: {latest_file}")
        run_comprehensive_analysis(latest_file)
    else:
        print(
            "❌ No historical data files found. Please run historical_data_collector.py first."
        )
