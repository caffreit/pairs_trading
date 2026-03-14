"""
Binance Deep Data Collector
Collects 90 days of hourly data for top 30 USDT pairs by volume
"""

import ccxt
import pandas as pd
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any
import asyncio
import numpy as np
import sys

# Ensure console can handle Unicode on Windows; replace characters if needed
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


class BinanceDeepCollector:
    """Deep data collector focused on Binance exchange"""

    def __init__(self):
        # Initialize Binance client
        self.exchange = ccxt.binance(
            {
                "rateLimit": 1200,
                "enableRateLimit": True,
                "options": {"defaultType": "spot"},
            }
        )

        # Date range (last 365 days)
        self.end_date = datetime.now()
        self.start_date = self.end_date - timedelta(days=365)

        print(
            f"📅 Data collection period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}"
        )
        print(f"⏱️  Total timeframe: 365 days = ~8,760 hourly candles per pair")

    def get_top_usdt_pairs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get top USDT trading pairs by 24h volume

        Args:
            limit: Number of top pairs to return

        Returns:
            List of pair information with volume data
        """
        try:
            print(
                f"\n🔍 Finding top {limit} non-stablecoin USDT pairs by 24h volume..."
            )
            tickers = self.exchange.fetch_tickers()

            # Filter for USDT pairs and sort by volume
            usdt_pairs = {}
            for symbol, ticker in tickers.items():
                if "/USDT" in symbol and ticker["quoteVolume"]:
                    # Skip some problematic pairs
                    if any(
                        skip in symbol for skip in ["UP/", "DOWN/", "BULL/", "BEAR/"]
                    ):
                        continue
                    # Exclude symbols where the base is a stablecoin
                    base = symbol.split("/")[0].upper()
                    stable_bases = {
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
                    if base in stable_bases:
                        continue
                    usdt_pairs[symbol] = ticker

            # Sort by quote volume (USDT volume)
            sorted_pairs = sorted(
                usdt_pairs.items(), key=lambda x: x[1]["quoteVolume"], reverse=True
            )

            top_pairs = []
            print(f"\n📊 Top {limit} non-stablecoin USDT pairs by 24h volume:")
            print(
                f"{'Rank':<4} {'Pair':<15} {'Price':<12} {'24h Volume (USDT)':<20} {'Change %':<10}"
            )
            print("-" * 70)

            for i, (symbol, ticker) in enumerate(sorted_pairs[:limit], 1):
                volume = ticker["quoteVolume"]
                price = ticker["last"]
                change = ticker["percentage"] or 0

                pair_info = {
                    "rank": i,
                    "symbol": symbol,
                    "price": price,
                    "volume_usdt": volume,
                    "change_24h": change,
                    "ticker_data": ticker,
                }
                top_pairs.append(pair_info)

                print(
                    f"{i:<4} {symbol:<15} ${price:<11.4f} ${volume:<19,.0f} {change:<9.2f}%"
                )

            return top_pairs

        except Exception as e:
            print(f"❌ Error getting top pairs: {str(e)}")
            return []

    def get_historical_data_batch(
        self, symbols: List[str], batch_size: int = 5
    ) -> Dict[str, pd.DataFrame]:
        """
        Get historical data for multiple symbols in batches to respect rate limits

        Args:
            symbols: List of trading pair symbols
            batch_size: Number of symbols to process at once

        Returns:
            Dictionary of DataFrames keyed by symbol
        """
        all_data = {}
        total_symbols = len(symbols)

        print(f"\n📈 Collecting 365-day hourly data for {total_symbols} pairs...")
        print(f"🔄 Processing in batches of {batch_size} to respect rate limits")

        for i in range(0, total_symbols, batch_size):
            batch = symbols[i : i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (total_symbols + batch_size - 1) // batch_size

            print(f"\n📦 Batch {batch_num}/{total_batches}: {', '.join(batch)}")

            for symbol in batch:
                try:
                    df = self.get_historical_ohlcv(symbol)
                    if not df.empty:
                        all_data[symbol] = df
                        print(f"   ✅ {symbol}: {len(df)} candles collected")
                    else:
                        print(f"   ⚠️  {symbol}: No data collected")

                    # Rate limiting between requests
                    time.sleep(0.1)

                except Exception as e:
                    print(f"   ❌ {symbol}: Error - {str(e)}")
                    continue

            # Longer pause between batches
            if i + batch_size < total_symbols:
                print(f"   ⏱️  Pausing 2 seconds between batches...")
                time.sleep(2)

        return all_data

    def get_historical_ohlcv(self, symbol: str, timeframe: str = "1h") -> pd.DataFrame:
        """
        Get historical OHLCV data for a single symbol

        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe (1h for hourly)

        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Convert datetime to milliseconds
            since = int(self.start_date.timestamp() * 1000)

            # Binance has a limit of 1000 candles per request
            # For 365 days of hourly data (~8760 candles), we need multiple requests
            all_ohlcv = []
            current_since = since
            end_timestamp = int(self.end_date.timestamp() * 1000)

            while current_since < end_timestamp:
                # Fetch up to 1000 candles
                ohlcv = self.exchange.fetch_ohlcv(
                    symbol, timeframe, current_since, limit=1000
                )

                if not ohlcv:
                    break

                all_ohlcv.extend(ohlcv)

                # Update since to the last timestamp + 1 hour
                current_since = ohlcv[-1][0] + (
                    60 * 60 * 1000
                )  # Add 1 hour in milliseconds

                # Small delay between requests
                time.sleep(0.05)

            if not all_ohlcv:
                return pd.DataFrame()

            # Convert to DataFrame
            df = pd.DataFrame(
                all_ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
            df["symbol"] = symbol

            # Calculate additional metrics
            df["price_change"] = df["close"] - df["open"]
            df["price_change_pct"] = (df["price_change"] / df["open"]) * 100
            df["volatility"] = ((df["high"] - df["low"]) / df["close"]) * 100
            df["volume_usdt"] = df["volume"] * df["close"]  # Approximate USDT volume

            # Remove duplicates and sort by timestamp
            df = (
                df.drop_duplicates(subset=["timestamp"])
                .sort_values("timestamp")
                .reset_index(drop=True)
            )

            return df

        except Exception as e:
            print(f"   Error fetching {symbol}: {str(e)}")
            return pd.DataFrame()

    def analyze_collected_data(self, data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Analyze the collected data and provide comprehensive statistics

        Args:
            data: Dictionary of DataFrames keyed by symbol

        Returns:
            Analysis results
        """
        print(f"\n📊 ANALYZING COLLECTED DATA")
        print("=" * 60)

        if not data:
            print("❌ No data to analyze")
            return {}

        analysis = {
            "summary": {},
            "top_performers": {},
            "volatility_analysis": {},
            "volume_analysis": {},
            "correlation_analysis": {},
        }

        # Combine all data for analysis
        all_stats = []

        for symbol, df in data.items():
            if df.empty:
                continue

            # Calculate statistics for this symbol
            stats = {
                "symbol": symbol,
                "total_candles": len(df),
                "start_price": df.iloc[0]["close"],
                "end_price": df.iloc[-1]["close"],
                "total_return_pct": (
                    (df.iloc[-1]["close"] - df.iloc[0]["close"]) / df.iloc[0]["close"]
                )
                * 100,
                "max_price": df["high"].max(),
                "min_price": df["low"].min(),
                "avg_volume": df["volume"].mean(),
                "total_volume_usdt": df["volume_usdt"].sum(),
                "avg_volatility": df["volatility"].mean(),
                "max_volatility": df["volatility"].max(),
                "positive_days": len(df[df["price_change_pct"] > 0]),
                "negative_days": len(df[df["price_change_pct"] < 0]),
                "biggest_gain": df["price_change_pct"].max(),
                "biggest_loss": df["price_change_pct"].min(),
                "price_range_pct": (
                    (df["high"].max() - df["low"].min()) / df.iloc[0]["close"]
                )
                * 100,
            }

            all_stats.append(stats)

        # Convert to DataFrame for easier analysis
        stats_df = pd.DataFrame(all_stats)

        if stats_df.empty:
            return analysis

        # Summary statistics
        analysis["summary"] = {
            "total_pairs": len(data),
            "avg_candles_per_pair": stats_df["total_candles"].mean(),
            "total_data_points": stats_df["total_candles"].sum(),
            "date_range_days": 365,
        }

        # Top performers by total return
        top_performers = stats_df.nlargest(10, "total_return_pct")
        analysis["top_performers"] = {
            "best_performers": top_performers[
                ["symbol", "total_return_pct", "start_price", "end_price"]
            ].to_dict("records"),
            "worst_performers": stats_df.nsmallest(5, "total_return_pct")[
                ["symbol", "total_return_pct", "start_price", "end_price"]
            ].to_dict("records"),
        }

        # Volatility analysis
        volatility_leaders = stats_df.nlargest(10, "avg_volatility")
        analysis["volatility_analysis"] = {
            "most_volatile": volatility_leaders[
                ["symbol", "avg_volatility", "max_volatility"]
            ].to_dict("records"),
            "least_volatile": stats_df.nsmallest(5, "avg_volatility")[
                ["symbol", "avg_volatility", "max_volatility"]
            ].to_dict("records"),
        }

        # Volume analysis
        volume_leaders = stats_df.nlargest(10, "total_volume_usdt")
        analysis["volume_analysis"] = {
            "highest_volume": volume_leaders[
                ["symbol", "total_volume_usdt", "avg_volume"]
            ].to_dict("records"),
            "total_market_volume": stats_df["total_volume_usdt"].sum(),
        }

        # Print key findings
        print(f"📋 SUMMARY:")
        print(f"   • Collected data for {len(data)} pairs")
        print(f"   • Total data points: {stats_df['total_candles'].sum():,}")
        print(f"   • Average candles per pair: {stats_df['total_candles'].mean():.0f}")

        print(f"\n🏆 TOP PERFORMERS (90-day return):")
        for i, perf in enumerate(top_performers.head(5).iterrows(), 1):
            row = perf[1]
            print(
                f"   {i}. {row['symbol']}: {row['total_return_pct']:+.1f}% (${row['start_price']:.4f} → ${row['end_price']:.4f})"
            )

        print(f"\n📉 WORST PERFORMERS:")
        for i, perf in enumerate(
            stats_df.nsmallest(3, "total_return_pct").iterrows(), 1
        ):
            row = perf[1]
            print(
                f"   {i}. {row['symbol']}: {row['total_return_pct']:+.1f}% (${row['start_price']:.4f} → ${row['end_price']:.4f})"
            )

        print(f"\n🎢 MOST VOLATILE:")
        for i, vol in enumerate(volatility_leaders.head(5).iterrows(), 1):
            row = vol[1]
            print(
                f"   {i}. {row['symbol']}: {row['avg_volatility']:.2f}% avg volatility (max: {row['max_volatility']:.2f}%)"
            )

        print(f"\n💰 HIGHEST VOLUME:")
        for i, vol in enumerate(volume_leaders.head(5).iterrows(), 1):
            row = vol[1]
            print(
                f"   {i}. {row['symbol']}: ${row['total_volume_usdt']:,.0f} total USDT volume"
            )

        return analysis

    def save_data(
        self,
        data: Dict[str, pd.DataFrame],
        analysis: Dict[str, Any],
        top_pairs: List[Dict[str, Any]],
    ):
        """
        Save all collected data and analysis to files

        Args:
            data: Dictionary of DataFrames
            analysis: Analysis results
            top_pairs: Top pairs information
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print(f"\n💾 Saving data to files...")

        # Save individual CSV files for each pair
        csv_dir = f"binance_data_{timestamp}"
        import os

        os.makedirs(csv_dir, exist_ok=True)

        # Save combined data as one large CSV
        if data:
            all_dfs = []
            for symbol, df in data.items():
                if not df.empty:
                    all_dfs.append(df)

            if all_dfs:
                combined_df = pd.concat(all_dfs, ignore_index=True)
                combined_filename = f"binance_365day_top100_{timestamp}.csv"
                combined_df.to_csv(combined_filename, index=False)
                print(f"   📊 Combined data saved to: {combined_filename}")
                print(f"   📈 Total rows: {len(combined_df):,}")

                # Save individual files
                for symbol, df in data.items():
                    if not df.empty:
                        safe_symbol = symbol.replace("/", "_")
                        individual_file = f"{csv_dir}/{safe_symbol}_{timestamp}.csv"
                        df.to_csv(individual_file, index=False)

                print(
                    f"   📁 Individual files saved to: {csv_dir}/ ({len(data)} files)"
                )

        # Save complete data as JSON
        json_data = {
            "collection_info": {
                "start_date": self.start_date.isoformat(),
                "end_date": self.end_date.isoformat(),
                "timestamp": datetime.now().isoformat(),
                "exchange": "binance",
                "timeframe": "1h",
                "days": 365,
            },
            "top_pairs": top_pairs,
            "analysis": analysis,
            "data_summary": {
                "total_pairs": len(data),
                "total_candles": sum(len(df) for df in data.values() if not df.empty),
            },
        }

        json_filename = f"binance_analysis_{timestamp}.json"
        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, default=str)
        print(f"   📄 Analysis saved to: {json_filename}")

        # Save analysis report
        report = self.generate_report(analysis, top_pairs)
        report_filename = f"binance_report_{timestamp}.txt"
        with open(report_filename, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"   📋 Report saved to: {report_filename}")

    def generate_report(
        self, analysis: Dict[str, Any], top_pairs: List[Dict[str, Any]]
    ) -> str:
        """Generate a comprehensive text report"""
        report = []
        report.append("📊 BINANCE 365-DAY DEEP ANALYSIS REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(
            f"Period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}"
        )
        report.append("")

        # Summary
        if "summary" in analysis:
            summary = analysis["summary"]
            report.append("📋 DATA SUMMARY")
            report.append("-" * 40)
            report.append(f"• Total pairs analyzed: {summary.get('total_pairs', 0)}")
            report.append(
                f"• Total data points: {summary.get('total_data_points', 0):,}"
            )
            report.append(
                f"• Average candles per pair: {summary.get('avg_candles_per_pair', 0):.0f}"
            )
            report.append(f"• Time period: {summary.get('date_range_days', 0)} days")
            report.append("")

        # Top performers
        if "top_performers" in analysis:
            performers = analysis["top_performers"]
            if performers.get("best_performers"):
                report.append("🏆 TOP 10 PERFORMERS (90-day returns)")
                report.append("-" * 40)
                for i, perf in enumerate(performers["best_performers"], 1):
                    report.append(
                        f"{i:2d}. {perf['symbol']}: {perf['total_return_pct']:+7.1f}%"
                    )
                report.append("")

            if performers.get("worst_performers"):
                report.append("📉 WORST PERFORMERS")
                report.append("-" * 40)
                for i, perf in enumerate(performers["worst_performers"], 1):
                    report.append(
                        f"{i}. {perf['symbol']}: {perf['total_return_pct']:+.1f}%"
                    )
                report.append("")

        # Volume leaders
        if "volume_analysis" in analysis:
            volume = analysis["volume_analysis"]
            if volume.get("highest_volume"):
                report.append("💰 VOLUME LEADERS")
                report.append("-" * 40)
                for i, vol in enumerate(volume["highest_volume"][:10], 1):
                    report.append(
                        f"{i:2d}. {vol['symbol']}: ${vol['total_volume_usdt']:,.0f}"
                    )
                report.append("")

        return "\n".join(report)


async def main():
    """Main function to run the Binance deep data collection"""
    collector = BinanceDeepCollector()

    try:
        # Get top 100 USDT pairs (excluding stablecoin bases)
        top_pairs = collector.get_top_usdt_pairs(limit=100)

        if not top_pairs:
            print("❌ Failed to get top pairs")
            return

        # Extract symbols
        symbols = [pair["symbol"] for pair in top_pairs]

        # Collect historical data
        data = collector.get_historical_data_batch(symbols, batch_size=5)

        if not data:
            print("❌ No data collected")
            return

        # Analyze the data
        analysis = collector.analyze_collected_data(data)

        # Save everything
        collector.save_data(data, analysis, top_pairs)

        print("\n" + "=" * 80)
        print("✨ Binance deep data collection completed!")
        print(f"📊 Successfully collected data for {len(data)} pairs")
        print(f"📈 Total data points: {sum(len(df) for df in data.values()):,}")
        print(f"⏱️  Time period: 365 days of hourly data")

        print(f"\n💡 Next steps:")
        print(f"   - Analyze price correlations between pairs")
        print(f"   - Identify trading patterns and trends")
        print(f"   - Build predictive models")
        print(f"   - Create trading strategies")

    except Exception as e:
        print(f"❌ Error during collection: {str(e)}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
