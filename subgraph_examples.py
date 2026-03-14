"""
Examples of what you can do with DEX subgraph data
These examples show the power and depth of subgraph data
"""

import asyncio
from crypto_exchanges import DecentralizedExchangeClient
import json


class SubgraphAnalyzer:
    """Analyzer for DEX subgraph data with practical examples"""

    def __init__(self):
        self.dex_client = DecentralizedExchangeClient()

    async def analyze_liquidity_depth(self, dex_name="uniswap_v3"):
        """
        Analyze liquidity depth across different pools
        This shows real available liquidity, not just order book
        """
        print(f"\n🏊 LIQUIDITY DEPTH ANALYSIS - {dex_name.upper()}")
        print("=" * 60)

        pools = await self.dex_client.get_pool_data(dex_name, limit=20)

        if "error" in pools:
            print(f"Error: {pools['error']}")
            return

        # Sort pools by TVL
        sorted_pools = sorted(
            pools["pools"], key=lambda x: float(x["tvlUSD"]), reverse=True
        )

        print(f"Top 10 Pools by Total Value Locked (TVL):")
        print(
            f"{'Rank':<4} {'Pair':<15} {'TVL (USD)':<15} {'24h Volume':<15} {'Volume/TVL':<10}"
        )
        print("-" * 70)

        for i, pool in enumerate(sorted_pools[:10], 1):
            pair = f"{pool['token0']['symbol']}/{pool['token1']['symbol']}"
            tvl = float(pool["tvlUSD"])
            volume = float(pool["volumeUSD"])
            ratio = (volume / tvl * 100) if tvl > 0 else 0

            print(f"{i:<4} {pair:<15} ${tvl:>12,.0f} ${volume:>12,.0f} {ratio:>8.1f}%")

        return sorted_pools

    async def track_large_swaps(self, dex_name="uniswap_v3", min_usd=10000):
        """
        Track large swaps (whale movements)
        This is impossible with traditional CEX APIs
        """
        print(f"\n🐋 LARGE SWAPS TRACKER - {dex_name.upper()}")
        print(f"Minimum swap size: ${min_usd:,}")
        print("=" * 60)

        swaps = await self.dex_client.get_recent_swaps(dex_name, limit=100)

        if "error" in swaps:
            print(f"Error: {swaps['error']}")
            return

        large_swaps = []
        for swap in swaps["swaps"]:
            if swap["amountUSD"] and float(swap["amountUSD"]) >= min_usd:
                large_swaps.append(swap)

        print(f"Found {len(large_swaps)} large swaps:")
        print(f"{'Pair':<15} {'USD Value':<12} {'Sender':<12} {'Time'}")
        print("-" * 60)

        for swap in large_swaps[:10]:  # Show top 10
            if swap["pool"]["token0"] and swap["pool"]["token1"]:
                pair = f"{swap['pool']['token0']['symbol']}/{swap['pool']['token1']['symbol']}"
                value = float(swap["amountUSD"])
                sender = swap["sender"][:10] + "..."
                timestamp = swap["timestamp"]

                print(f"{pair:<15} ${value:>10,.0f} {sender:<12} {timestamp}")

        return large_swaps

    async def analyze_token_flows(self, dex_name="uniswap_v3"):
        """
        Analyze which tokens are being traded most
        Shows market sentiment and trends
        """
        print(f"\n💰 TOKEN FLOW ANALYSIS - {dex_name.upper()}")
        print("=" * 60)

        tokens = await self.dex_client.get_token_price_data(dex_name, limit=15)

        if "error" in tokens:
            print(f"Error: {tokens['error']}")
            return

        print(f"Top tokens by trading activity:")
        print(
            f"{'Rank':<4} {'Token':<8} {'Price (USD)':<12} {'24h Volume':<15} {'Tx Count':<10}"
        )
        print("-" * 60)

        for i, token in enumerate(tokens["tokens"], 1):
            symbol = token["symbol"][:7]  # Truncate long symbols
            price = float(token["priceUSD"]) if token["priceUSD"] else 0
            volume = float(token["volumeUSD"])
            tx_count = int(token["txCount"])

            print(
                f"{i:<4} {symbol:<8} ${price:>10.4f} ${volume:>12,.0f} {tx_count:>8,}"
            )

        return tokens["tokens"]

    async def find_arbitrage_opportunities(self):
        """
        Compare prices across different DEXes
        This shows potential arbitrage opportunities
        """
        print(f"\n⚖️ CROSS-DEX ARBITRAGE OPPORTUNITIES")
        print("=" * 60)

        # Get data from multiple DEXes
        dexes = ["uniswap_v3", "sushiswap"]
        dex_data = {}

        for dex in dexes:
            if dex in self.dex_client.subgraph_urls:
                tokens = await self.dex_client.get_token_price_data(dex, limit=10)
                if "error" not in tokens:
                    dex_data[dex] = {
                        token["symbol"]: float(token["priceUSD"])
                        for token in tokens["tokens"]
                        if token["priceUSD"]
                    }

        # Find common tokens and price differences
        if len(dex_data) >= 2:
            common_tokens = set.intersection(
                *[set(data.keys()) for data in dex_data.values()]
            )

            print(f"Comparing prices across {len(dexes)} DEXes:")
            print(
                f"{'Token':<8} {'Uniswap V3':<12} {'SushiSwap':<12} {'Difference':<12}"
            )
            print("-" * 50)

            for token in list(common_tokens)[:10]:
                prices = [dex_data[dex].get(token, 0) for dex in dexes]
                if all(p > 0 for p in prices):
                    diff_pct = abs(prices[0] - prices[1]) / min(prices) * 100
                    print(
                        f"{token:<8} ${prices[0]:>10.4f} ${prices[1]:>10.4f} {diff_pct:>10.2f}%"
                    )

    async def liquidity_provider_analysis(self, dex_name="uniswap_v3"):
        """
        Analyze liquidity provider performance
        Shows which pools are most profitable for LPs
        """
        print(f"\n💧 LIQUIDITY PROVIDER ANALYSIS - {dex_name.upper()}")
        print("=" * 60)

        pools = await self.dex_client.get_pool_data(dex_name, limit=15)

        if "error" in pools:
            print(f"Error: {pools['error']}")
            return

        print(f"LP Profitability Analysis (Volume/TVL ratio indicates fee generation):")
        print(
            f"{'Pair':<15} {'Fee Tier':<10} {'TVL (USD)':<15} {'Volume/TVL':<12} {'APR Est.':<10}"
        )
        print("-" * 70)

        for pool in pools["pools"]:
            pair = f"{pool['token0']['symbol']}/{pool['token1']['symbol']}"
            fee_tier = int(pool.get("feeTier", 0)) / 10000  # Convert to percentage
            tvl = float(pool["tvlUSD"])
            volume = float(pool["volumeUSD"])

            if tvl > 0:
                volume_ratio = volume / tvl
                # Rough APR estimate: (daily volume * fee tier * 365) / TVL
                apr_estimate = (volume_ratio * fee_tier * 365) * 100

                print(
                    f"{pair:<15} {fee_tier:<9.2f}% ${tvl:>12,.0f} {volume_ratio:>10.2f} {apr_estimate:>8.1f}%"
                )

    async def close(self):
        """Close the DEX client session"""
        await self.dex_client.close_session()


async def run_subgraph_examples():
    """Run all subgraph analysis examples"""
    analyzer = SubgraphAnalyzer()

    try:
        print("🔍 SUBGRAPH DATA ANALYSIS EXAMPLES")
        print("This shows the power of DEX subgraph data vs traditional APIs")
        print("=" * 80)

        # Run different analyses
        await analyzer.analyze_liquidity_depth()
        await analyzer.track_large_swaps(min_usd=50000)
        await analyzer.analyze_token_flows()
        await analyzer.find_arbitrage_opportunities()
        await analyzer.liquidity_provider_analysis()

        print("\n" + "=" * 80)
        print("✨ Analysis complete!")
        print("\n💡 Key insights from subgraph data:")
        print("   • Real liquidity depth (not just order book)")
        print("   • Individual transaction tracking (whale movements)")
        print("   • Cross-protocol price comparisons")
        print("   • LP profitability analysis")
        print("   • Complete on-chain transaction history")

    finally:
        await analyzer.close()


if __name__ == "__main__":
    asyncio.run(run_subgraph_examples())
