"""
Main script to demonstrate cryptocurrency data collection
from both centralized and decentralized exchanges
"""

import asyncio
import json
from crypto_exchanges import CryptoDataCollector
from datetime import datetime


async def main():
    """Main function to collect and display crypto data"""
    print("🚀 Cryptocurrency Data Collector")
    print("=" * 50)

    # Initialize the data collector
    collector = CryptoDataCollector()

    # Configuration
    cex_symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    cex_exchanges = ["binance", "coinbase"]  # Start with reliable exchanges
    dex_list = ["uniswap_v3"]

    print(f"\n📊 Collecting data from:")
    print(f"   CEX: {', '.join(cex_exchanges)}")
    print(f"   DEX: {', '.join(dex_list)}")
    print(f"   Symbols: {', '.join(cex_symbols)}")
    print("\n" + "-" * 50)

    # Collect CEX data
    print("\n💹 Collecting Centralized Exchange Data...")
    cex_data = collector.collect_cex_data(symbols=cex_symbols, exchanges=cex_exchanges)

    # Display sample CEX results
    if cex_data["tickers"]:
        print(f"\n✅ Collected {len(cex_data['tickers'])} tickers")
        for ticker in cex_data["tickers"][:3]:  # Show first 3
            print(
                f"   {ticker['exchange']} - {ticker['symbol']}: ${ticker['last_price']:.2f}"
            )

    if cex_data["order_books"]:
        print(f"\n✅ Collected {len(cex_data['order_books'])} order books")
        for ob in cex_data["order_books"][:2]:  # Show first 2
            best_bid = ob["bids"][0][0] if ob["bids"] else "N/A"
            best_ask = ob["asks"][0][0] if ob["asks"] else "N/A"
            print(
                f"   {ob['exchange']} - {ob['symbol']}: Bid ${best_bid}, Ask ${best_ask}"
            )

    # Collect DEX data
    print("\n🔄 Collecting Decentralized Exchange Data...")
    dex_data = await collector.collect_dex_data(dexes=dex_list)

    # Display sample DEX results
    if dex_data["pools"]:
        for pool_group in dex_data["pools"]:
            if "error" not in pool_group and pool_group["pools"]:
                print(
                    f"\n✅ Collected {len(pool_group['pools'])} pools from {pool_group['dex']}"
                )
                for pool in pool_group["pools"][:3]:  # Show top 3 pools
                    token_pair = (
                        f"{pool['token0']['symbol']}/{pool['token1']['symbol']}"
                    )
                    volume = float(pool["volumeUSD"])
                    tvl = float(pool["tvlUSD"])
                    print(f"   {token_pair}: Volume ${volume:,.0f}, TVL ${tvl:,.0f}")

    if dex_data["tokens"]:
        for token_group in dex_data["tokens"]:
            if "error" not in token_group and token_group["tokens"]:
                print(
                    f"\n✅ Collected {len(token_group['tokens'])} tokens from {token_group['dex']}"
                )
                for token in token_group["tokens"][:3]:  # Show top 3 tokens
                    price = float(token["priceUSD"]) if token["priceUSD"] else 0
                    volume = float(token["volumeUSD"])
                    print(f"   {token['symbol']}: ${price:.4f}, Volume ${volume:,.0f}")

    # Save data to files
    print("\n💾 Saving data to files...")

    # Save CEX data
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cex_filename = f"cex_data_{timestamp}.json"
    collector.save_data_to_json(cex_data, cex_filename)

    # Save DEX data
    dex_filename = f"dex_data_{timestamp}.json"
    collector.save_data_to_json(dex_data, dex_filename)

    # Convert to DataFrames and show info
    print("\n📈 Converting to DataFrames...")

    # Combine all data
    combined_data = {**cex_data, **dex_data}
    dataframes = collector.data_to_dataframe(combined_data)

    for df_name, df in dataframes.items():
        print(f"\n{df_name.upper()}:")
        print(f"   Shape: {df.shape}")
        print(
            f"   Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}"
        )

        # Save DataFrame to CSV
        csv_filename = f"{df_name}_{timestamp}.csv"
        df.to_csv(csv_filename, index=False)
        print(f"   Saved to: {csv_filename}")

    print("\n" + "=" * 50)
    print("✨ Data collection completed successfully!")
    print(f"📁 Files saved with timestamp: {timestamp}")
    print("\n💡 Next steps:")
    print("   - Analyze the data using pandas")
    print("   - Set up automated data collection")
    print("   - Add more exchanges or trading pairs")
    print("   - Implement real-time streaming")


def display_exchange_info():
    """Display information about supported exchanges"""
    print("\n🏢 SUPPORTED EXCHANGES")
    print("=" * 50)

    print("\n📈 CENTRALIZED EXCHANGES (CEX):")
    cex_info = {
        "binance": "Largest global exchange, comprehensive API, low latency",
        "coinbase": "Major US exchange, reliable, good for institutional data",
        "kraken": "Established exchange, strong security, good for European markets",
        "okx": "Global exchange, derivatives focus, high volume",
        "bybit": "Derivatives specialist, good API, growing spot markets",
    }

    for exchange, description in cex_info.items():
        print(f"   • {exchange.upper()}: {description}")

    print("\n🔄 DECENTRALIZED EXCHANGES (DEX):")
    dex_info = {
        "uniswap_v3": "Leading Ethereum DEX, concentrated liquidity, high volume",
        "uniswap_v2": "Original AMM model, still significant volume",
        "pancakeswap": "Leading BSC DEX, lower fees than Ethereum",
        "sushiswap": "Multi-chain DEX, additional features beyond swapping",
    }

    for dex, description in dex_info.items():
        print(f"   • {dex.upper()}: {description}")

    print("\n📊 DATA TYPES AVAILABLE:")
    data_types = [
        "Real-time prices and tickers",
        "Order book depth (bids/asks)",
        "Recent trade history",
        "Volume and liquidity metrics",
        "Pool information (DEX)",
        "Token metadata and prices",
    ]

    for data_type in data_types:
        print(f"   ✓ {data_type}")

    print("\n⚡ RATE LIMITS & CONSIDERATIONS:")
    considerations = [
        "CEX: 100-3000ms between requests (varies by exchange)",
        "DEX: GraphQL queries, generally more lenient",
        "Use API keys for higher limits (CEX)",
        "Respect rate limits to avoid IP bans",
        "Consider using async for better performance",
    ]

    for consideration in considerations:
        print(f"   ⚠️  {consideration}")


if __name__ == "__main__":
    print("Select an option:")
    print("1. Run data collection demo")
    print("2. Display exchange information")

    choice = input("\nEnter your choice (1 or 2): ").strip()

    if choice == "1":
        asyncio.run(main())
    elif choice == "2":
        display_exchange_info()
    else:
        print("Invalid choice. Running data collection demo...")
        asyncio.run(main())
