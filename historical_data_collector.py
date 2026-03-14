"""
Historical Data Collector for Binance, OKX, and Uniswap V3
Collects 5 days of historical data for top volume pairs
"""

import ccxt
import asyncio
import aiohttp
import pandas as pd
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import time


class HistoricalDataCollector:
    """Collector for historical trading data from multiple exchanges"""

    def __init__(self):
        # Initialize CEX clients
        self.exchanges = {
            "binance": ccxt.binance(
                {
                    "rateLimit": 1200,
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                }
            ),
            "okx": ccxt.okx(
                {
                    "rateLimit": 100,
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                }
            ),
        }

        # Uniswap V3 subgraph URL
        self.uniswap_subgraph = (
            "https://api.thegraph.com/subgraphs/name/uniswap/uniswap-v3"
        )
        self.session = None

        # Date range (last 5 days)
        self.end_date = datetime.now()
        self.start_date = self.end_date - timedelta(days=5)

        print(
            f"📅 Data collection period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}"
        )

    async def get_session(self):
        """Get or create aiohttp session"""
        if self.session is None:
            self.session = aiohttp.ClientSession()
        return self.session

    def get_top_pairs_by_volume(self, exchange_name: str, limit: int = 5) -> List[str]:
        """
        Get top trading pairs by 24h volume for CEX exchanges

        Args:
            exchange_name: Name of the exchange
            limit: Number of top pairs to return

        Returns:
            List of trading pair symbols
        """
        try:
            exchange = self.exchanges[exchange_name]
            tickers = exchange.fetch_tickers()

            # Filter for USDT pairs and sort by volume
            usdt_pairs = {
                symbol: ticker
                for symbol, ticker in tickers.items()
                if "/USDT" in symbol and ticker["quoteVolume"]
            }

            # Sort by quote volume (USDT volume)
            sorted_pairs = sorted(
                usdt_pairs.items(), key=lambda x: x[1]["quoteVolume"], reverse=True
            )

            top_pairs = [pair[0] for pair in sorted_pairs[:limit]]
            print(f"\n📊 Top {limit} pairs by volume on {exchange_name.upper()}:")
            for i, (symbol, ticker) in enumerate(sorted_pairs[:limit], 1):
                volume = ticker["quoteVolume"]
                price = ticker["last"]
                print(f"   {i}. {symbol}: ${price:.4f} (Vol: ${volume:,.0f})")

            return top_pairs

        except Exception as e:
            print(f"❌ Error getting top pairs for {exchange_name}: {str(e)}")
            # Fallback to common pairs
            return ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT"][:limit]

    def get_historical_ohlcv(
        self, exchange_name: str, symbol: str, timeframe: str = "1h"
    ) -> pd.DataFrame:
        """
        Get historical OHLCV data for a symbol

        Args:
            exchange_name: Name of the exchange
            symbol: Trading pair symbol
            timeframe: Timeframe (1h, 4h, 1d)

        Returns:
            DataFrame with OHLCV data
        """
        try:
            exchange = self.exchanges[exchange_name]

            # Convert datetime to milliseconds
            since = int(self.start_date.timestamp() * 1000)

            # Fetch OHLCV data
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since)

            # Convert to DataFrame
            df = pd.DataFrame(
                ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
            df["exchange"] = exchange_name
            df["symbol"] = symbol
            df["timeframe"] = timeframe

            print(f"   ✅ {exchange_name} - {symbol}: {len(df)} candles")
            return df

        except Exception as e:
            print(f"   ❌ Error fetching {symbol} from {exchange_name}: {str(e)}")
            return pd.DataFrame()

    async def get_uniswap_top_pools(self, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Get top Uniswap V3 pools by volume

        Args:
            limit: Number of top pools to return

        Returns:
            List of pool information
        """
        query = f"""
        {{
          pools(first: {limit}, orderBy: volumeUSD, orderDirection: desc) {{
            id
            token0 {{
              symbol
              name
              id
            }}
            token1 {{
              symbol
              name
              id
            }}
            volumeUSD
            tvlUSD
            feeTier
          }}
        }}
        """

        try:
            session = await self.get_session()
            async with session.post(
                self.uniswap_subgraph, json={"query": query}
            ) as response:
                data = await response.json()
                pools = data.get("data", {}).get("pools", [])

                print(f"\n📊 Top {limit} pools by volume on UNISWAP V3:")
                for i, pool in enumerate(pools, 1):
                    pair = f"{pool['token0']['symbol']}/{pool['token1']['symbol']}"
                    volume = float(pool["volumeUSD"])
                    tvl = float(pool["tvlUSD"])
                    print(f"   {i}. {pair}: Volume ${volume:,.0f}, TVL ${tvl:,.0f}")

                return pools

        except Exception as e:
            print(f"❌ Error getting Uniswap pools: {str(e)}")
            return []

    async def get_uniswap_historical_data(
        self, pool_id: str, pool_info: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Get historical swap data for a Uniswap pool

        Args:
            pool_id: Pool contract address
            pool_info: Pool information from subgraph

        Returns:
            DataFrame with historical swap data
        """
        # Convert to timestamps
        start_timestamp = int(self.start_date.timestamp())
        end_timestamp = int(self.end_date.timestamp())

        query = f"""
        {{
          swaps(
            first: 1000,
            orderBy: timestamp,
            orderDirection: desc,
            where: {{
              pool: "{pool_id}",
              timestamp_gte: {start_timestamp},
              timestamp_lte: {end_timestamp}
            }}
          ) {{
            id
            timestamp
            amount0
            amount1
            amountUSD
            sqrtPriceX96
            tick
          }}
        }}
        """

        try:
            session = await self.get_session()
            async with session.post(
                self.uniswap_subgraph, json={"query": query}
            ) as response:
                data = await response.json()
                swaps = data.get("data", {}).get("swaps", [])

                if not swaps:
                    print(
                        f"   ⚠️  No swap data found for {pool_info['token0']['symbol']}/{pool_info['token1']['symbol']}"
                    )
                    return pd.DataFrame()

                # Convert to DataFrame
                df = pd.DataFrame(swaps)
                df["timestamp"] = pd.to_numeric(df["timestamp"])
                df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
                df["amountUSD"] = pd.to_numeric(df["amountUSD"])
                df["amount0"] = pd.to_numeric(df["amount0"])
                df["amount1"] = pd.to_numeric(df["amount1"])

                # Add pool info
                df["pool_id"] = pool_id
                df["token0_symbol"] = pool_info["token0"]["symbol"]
                df["token1_symbol"] = pool_info["token1"]["symbol"]
                df["pair"] = (
                    f"{pool_info['token0']['symbol']}/{pool_info['token1']['symbol']}"
                )
                df["exchange"] = "uniswap_v3"

                print(f"   ✅ Uniswap V3 - {df['pair'].iloc[0]}: {len(df)} swaps")
                return df

        except Exception as e:
            print(f"   ❌ Error fetching Uniswap data for pool {pool_id}: {str(e)}")
            return pd.DataFrame()

    async def collect_all_data(self) -> Dict[str, Any]:
        """
        Collect historical data from all exchanges

        Returns:
            Dictionary containing all collected data
        """
        print("🚀 Starting historical data collection...")
        print("=" * 80)

        all_data = {
            "collection_info": {
                "start_date": self.start_date.isoformat(),
                "end_date": self.end_date.isoformat(),
                "timestamp": datetime.now().isoformat(),
            },
            "cex_ohlcv": [],
            "uniswap_swaps": [],
        }

        # Collect CEX data
        for exchange_name in ["binance", "okx"]:
            print(f"\n📈 Collecting data from {exchange_name.upper()}...")

            # Get top pairs
            top_pairs = self.get_top_pairs_by_volume(exchange_name, limit=5)

            # Collect OHLCV data for each pair
            for symbol in top_pairs:
                df = self.get_historical_ohlcv(exchange_name, symbol, "1h")
                if not df.empty:
                    all_data["cex_ohlcv"].append(df)

                # Rate limiting
                time.sleep(0.2)

        # Collect Uniswap data
        print(f"\n🔄 Collecting data from UNISWAP V3...")
        top_pools = await self.get_uniswap_top_pools(limit=5)

        for pool in top_pools:
            df = await self.get_uniswap_historical_data(pool["id"], pool)
            if not df.empty:
                all_data["uniswap_swaps"].append(df)

        return all_data

    def analyze_collected_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze the collected data and provide summary statistics

        Args:
            data: Collected data dictionary

        Returns:
            Analysis results
        """
        analysis = {"summary": {}, "top_performers": {}, "volume_analysis": {}}

        # Analyze CEX data
        if data["cex_ohlcv"]:
            print("\n📊 CENTRALIZED EXCHANGE ANALYSIS")
            print("=" * 50)

            all_cex_data = pd.concat(data["cex_ohlcv"], ignore_index=True)

            # Group by exchange and symbol
            exchange_summary = (
                all_cex_data.groupby(["exchange", "symbol"])
                .agg(
                    {
                        "volume": ["sum", "mean"],
                        "close": ["first", "last"],
                        "high": "max",
                        "low": "min",
                    }
                )
                .round(4)
            )

            # Calculate price changes
            price_changes = []
            for (exchange, symbol), group in all_cex_data.groupby(
                ["exchange", "symbol"]
            ):
                if len(group) > 1:
                    first_price = group.iloc[0]["close"]
                    last_price = group.iloc[-1]["close"]
                    change_pct = ((last_price - first_price) / first_price) * 100

                    price_changes.append(
                        {
                            "exchange": exchange,
                            "symbol": symbol,
                            "start_price": first_price,
                            "end_price": last_price,
                            "change_pct": change_pct,
                            "total_volume": group["volume"].sum(),
                        }
                    )

            price_changes_df = pd.DataFrame(price_changes)

            print("Top 5 performers by price change:")
            top_gainers = price_changes_df.nlargest(5, "change_pct")
            for _, row in top_gainers.iterrows():
                print(
                    f"   📈 {row['exchange']} - {row['symbol']}: +{row['change_pct']:.2f}%"
                )

            print("\nTop 5 by volume:")
            top_volume = price_changes_df.nlargest(5, "total_volume")
            for _, row in top_volume.iterrows():
                print(
                    f"   💰 {row['exchange']} - {row['symbol']}: {row['total_volume']:,.0f}"
                )

            analysis["summary"]["cex_pairs"] = len(price_changes_df)
            analysis["summary"]["cex_data_points"] = len(all_cex_data)
            analysis["top_performers"]["cex"] = top_gainers.to_dict("records")

        # Analyze Uniswap data
        if data["uniswap_swaps"]:
            print("\n🔄 UNISWAP V3 ANALYSIS")
            print("=" * 50)

            all_uni_data = pd.concat(data["uniswap_swaps"], ignore_index=True)

            # Group by pair
            uni_summary = (
                all_uni_data.groupby("pair")
                .agg(
                    {
                        "amountUSD": ["sum", "mean", "count"],
                        "amount0": "sum",
                        "amount1": "sum",
                    }
                )
                .round(4)
            )

            print("Top 5 pairs by total volume:")
            volume_by_pair = (
                all_uni_data.groupby("pair")["amountUSD"]
                .sum()
                .sort_values(ascending=False)
            )
            for pair, volume in volume_by_pair.head().items():
                swap_count = all_uni_data[all_uni_data["pair"] == pair].shape[0]
                print(f"   🔄 {pair}: ${volume:,.0f} ({swap_count} swaps)")

            analysis["summary"]["uniswap_pairs"] = len(volume_by_pair)
            analysis["summary"]["uniswap_swaps"] = len(all_uni_data)
            analysis["volume_analysis"]["uniswap"] = volume_by_pair.head().to_dict()

        return analysis

    def save_data(self, data: Dict[str, Any], analysis: Dict[str, Any]):
        """
        Save collected data and analysis to files

        Args:
            data: Collected data
            analysis: Analysis results
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save raw data
        print("\n💾 Saving data to files...")

        # Save CEX OHLCV data
        if data["cex_ohlcv"]:
            all_cex_df = pd.concat(data["cex_ohlcv"], ignore_index=True)
            cex_filename = f"historical_cex_data_{timestamp}.csv"
            all_cex_df.to_csv(cex_filename, index=False)
            print(f"   📊 CEX data saved to: {cex_filename}")

        # Save Uniswap data
        if data["uniswap_swaps"]:
            all_uni_df = pd.concat(data["uniswap_swaps"], ignore_index=True)
            uni_filename = f"historical_uniswap_data_{timestamp}.csv"
            all_uni_df.to_csv(uni_filename, index=False)
            print(f"   🔄 Uniswap data saved to: {uni_filename}")

        # Save complete data as JSON
        json_filename = f"historical_data_complete_{timestamp}.json"
        # Convert DataFrames to dict for JSON serialization
        json_data = {
            "collection_info": data["collection_info"],
            "cex_data": [df.to_dict("records") for df in data["cex_ohlcv"]],
            "uniswap_data": [df.to_dict("records") for df in data["uniswap_swaps"]],
            "analysis": analysis,
        }

        with open(json_filename, "w") as f:
            json.dump(json_data, f, indent=2, default=str)
        print(f"   📄 Complete data saved to: {json_filename}")

        # Save analysis summary
        analysis_filename = f"data_analysis_{timestamp}.json"
        with open(analysis_filename, "w") as f:
            json.dump(analysis, f, indent=2, default=str)
        print(f"   📈 Analysis saved to: {analysis_filename}")

    async def close(self):
        """Close the aiohttp session"""
        if self.session:
            await self.session.close()
            self.session = None


async def main():
    """Main function to run the historical data collection"""
    collector = HistoricalDataCollector()

    try:
        # Collect all data
        data = await collector.collect_all_data()

        # Analyze the data
        analysis = collector.analyze_collected_data(data)

        # Save everything
        collector.save_data(data, analysis)

        print("\n" + "=" * 80)
        print("✨ Historical data collection completed!")
        print("\n📋 SUMMARY:")
        if "summary" in analysis:
            summary = analysis["summary"]
            if "cex_pairs" in summary:
                print(f"   📈 CEX pairs collected: {summary['cex_pairs']}")
                print(f"   📊 CEX data points: {summary['cex_data_points']}")
            if "uniswap_pairs" in summary:
                print(f"   🔄 Uniswap pairs collected: {summary['uniswap_pairs']}")
                print(f"   💫 Uniswap swaps: {summary['uniswap_swaps']}")

        print(f"\n💡 Next steps:")
        print(f"   - Analyze price correlations across exchanges")
        print(f"   - Compare CEX vs DEX trading patterns")
        print(f"   - Identify arbitrage opportunities")
        print(f"   - Build trading strategies based on the data")

    finally:
        await collector.close()


if __name__ == "__main__":
    asyncio.run(main())
