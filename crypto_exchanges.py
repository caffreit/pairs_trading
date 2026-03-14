"""
Cryptocurrency Exchange Data Collector
Supports both centralized (CEX) and decentralized (DEX) exchanges
"""

import ccxt
import asyncio
import aiohttp
import json
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime
import time


class CentralizedExchangeClient:
    """Client for accessing centralized exchange data using CCXT"""

    def __init__(self):
        # Initialize supported exchanges
        self.exchanges = {
            "binance": ccxt.binance(
                {
                    "rateLimit": 1200,
                    "enableRateLimit": True,
                }
            ),
            "coinbase": ccxt.coinbasepro(
                {
                    "rateLimit": 1000,
                    "enableRateLimit": True,
                }
            ),
            "kraken": ccxt.kraken(
                {
                    "rateLimit": 3000,
                    "enableRateLimit": True,
                }
            ),
            "okx": ccxt.okx(
                {
                    "rateLimit": 100,
                    "enableRateLimit": True,
                }
            ),
            "bybit": ccxt.bybit(
                {
                    "rateLimit": 120,
                    "enableRateLimit": True,
                }
            ),
        }

    def get_available_exchanges(self) -> List[str]:
        """Get list of available centralized exchanges"""
        return list(self.exchanges.keys())

    def get_ticker_data(self, exchange_name: str, symbol: str) -> Dict[str, Any]:
        """
        Get current ticker data (price, volume, etc.) for a symbol

        Args:
            exchange_name: Name of the exchange (e.g., 'binance')
            symbol: Trading pair symbol (e.g., 'BTC/USDT')

        Returns:
            Dictionary containing ticker data
        """
        try:
            exchange = self.exchanges[exchange_name]
            ticker = exchange.fetch_ticker(symbol)

            return {
                "exchange": exchange_name,
                "symbol": symbol,
                "timestamp": ticker["timestamp"],
                "datetime": ticker["datetime"],
                "last_price": ticker["last"],
                "bid": ticker["bid"],
                "ask": ticker["ask"],
                "volume": ticker["baseVolume"],
                "quote_volume": ticker["quoteVolume"],
                "high": ticker["high"],
                "low": ticker["low"],
                "open": ticker["open"],
                "close": ticker["close"],
                "change": ticker["change"],
                "percentage": ticker["percentage"],
            }
        except Exception as e:
            return {
                "error": f"Error fetching ticker for {symbol} on {exchange_name}: {str(e)}"
            }

    def get_order_book(
        self, exchange_name: str, symbol: str, limit: int = 20
    ) -> Dict[str, Any]:
        """
        Get order book data for a symbol

        Args:
            exchange_name: Name of the exchange
            symbol: Trading pair symbol
            limit: Number of orders to fetch (default: 20)

        Returns:
            Dictionary containing order book data
        """
        try:
            exchange = self.exchanges[exchange_name]
            order_book = exchange.fetch_order_book(symbol, limit)

            return {
                "exchange": exchange_name,
                "symbol": symbol,
                "timestamp": order_book["timestamp"],
                "datetime": order_book["datetime"],
                "bids": order_book["bids"][:limit],  # [price, amount] pairs
                "asks": order_book["asks"][:limit],  # [price, amount] pairs
                "bid_volume": sum([bid[1] for bid in order_book["bids"][:limit]]),
                "ask_volume": sum([ask[1] for ask in order_book["asks"][:limit]]),
            }
        except Exception as e:
            return {
                "error": f"Error fetching order book for {symbol} on {exchange_name}: {str(e)}"
            }

    def get_recent_trades(
        self, exchange_name: str, symbol: str, limit: int = 50
    ) -> Dict[str, Any]:
        """
        Get recent trades for a symbol

        Args:
            exchange_name: Name of the exchange
            symbol: Trading pair symbol
            limit: Number of trades to fetch (default: 50)

        Returns:
            Dictionary containing recent trades data
        """
        try:
            exchange = self.exchanges[exchange_name]
            trades = exchange.fetch_trades(symbol, limit=limit)

            processed_trades = []
            for trade in trades:
                processed_trades.append(
                    {
                        "id": trade["id"],
                        "timestamp": trade["timestamp"],
                        "datetime": trade["datetime"],
                        "price": trade["price"],
                        "amount": trade["amount"],
                        "cost": trade["cost"],
                        "side": trade["side"],  # 'buy' or 'sell'
                    }
                )

            return {
                "exchange": exchange_name,
                "symbol": symbol,
                "trades": processed_trades,
                "trade_count": len(processed_trades),
            }
        except Exception as e:
            return {
                "error": f"Error fetching trades for {symbol} on {exchange_name}: {str(e)}"
            }

    def get_markets(self, exchange_name: str) -> List[str]:
        """
        Get available trading pairs for an exchange

        Args:
            exchange_name: Name of the exchange

        Returns:
            List of available trading pairs
        """
        try:
            exchange = self.exchanges[exchange_name]
            markets = exchange.load_markets()
            return list(markets.keys())
        except Exception as e:
            print(f"Error loading markets for {exchange_name}: {str(e)}")
            return []


class DecentralizedExchangeClient:
    """Client for accessing decentralized exchange data"""

    def __init__(self):
        self.session = None
        # Uniswap V3 subgraph endpoints
        self.subgraph_urls = {
            "uniswap_v3": "https://api.thegraph.com/subgraphs/name/uniswap/uniswap-v3",
            "uniswap_v2": "https://api.thegraph.com/subgraphs/name/uniswap/uniswap-v2",
            "pancakeswap": "https://api.thegraph.com/subgraphs/name/pancakeswap/exchange",
            "sushiswap": "https://api.thegraph.com/subgraphs/name/sushiswap/exchange",
        }

    async def _get_session(self):
        """Get or create aiohttp session"""
        if self.session is None:
            self.session = aiohttp.ClientSession()
        return self.session

    async def query_subgraph(self, dex_name: str, query: str) -> Dict[str, Any]:
        """
        Query a DEX subgraph

        Args:
            dex_name: Name of the DEX (e.g., 'uniswap_v3')
            query: GraphQL query string

        Returns:
            Query result data
        """
        try:
            session = await self._get_session()
            url = self.subgraph_urls[dex_name]

            async with session.post(url, json={"query": query}) as response:
                data = await response.json()
                return data
        except Exception as e:
            return {"error": f"Error querying {dex_name}: {str(e)}"}

    async def get_pool_data(
        self, dex_name: str = "uniswap_v3", limit: int = 10
    ) -> Dict[str, Any]:
        """
        Get top pools data from a DEX

        Args:
            dex_name: Name of the DEX
            limit: Number of pools to fetch

        Returns:
            Pool data
        """
        query = f"""
        {{
          pools(first: {limit}, orderBy: volumeUSD, orderDirection: desc) {{
            id
            token0 {{
              symbol
              name
            }}
            token1 {{
              symbol
              name
            }}
            volumeUSD
            tvlUSD
            feeTier
            sqrtPrice
            tick
          }}
        }}
        """

        result = await self.query_subgraph(dex_name, query)

        if "error" in result:
            return result

        return {
            "dex": dex_name,
            "pools": result.get("data", {}).get("pools", []),
            "timestamp": datetime.now().isoformat(),
        }

    async def get_token_price_data(
        self, dex_name: str = "uniswap_v3", token_address: str = None, limit: int = 10
    ) -> Dict[str, Any]:
        """
        Get token price data from a DEX

        Args:
            dex_name: Name of the DEX
            token_address: Specific token address (optional)
            limit: Number of tokens to fetch

        Returns:
            Token price data
        """
        # Query for top tokens by volume
        query = f"""
        {{
          tokens(first: {limit}, orderBy: volumeUSD, orderDirection: desc) {{
            id
            symbol
            name
            decimals
            volumeUSD
            priceUSD
            txCount
            totalValueLocked
          }}
        }}
        """

        result = await self.query_subgraph(dex_name, query)

        if "error" in result:
            return result

        return {
            "dex": dex_name,
            "tokens": result.get("data", {}).get("tokens", []),
            "timestamp": datetime.now().isoformat(),
        }

    async def get_recent_swaps(
        self, dex_name: str = "uniswap_v3", limit: int = 50
    ) -> Dict[str, Any]:
        """
        Get recent swap transactions from a DEX

        Args:
            dex_name: Name of the DEX
            limit: Number of swaps to fetch

        Returns:
            Recent swaps data
        """
        query = f"""
        {{
          swaps(first: {limit}, orderBy: timestamp, orderDirection: desc) {{
            id
            timestamp
            pool {{
              token0 {{
                symbol
              }}
              token1 {{
                symbol
              }}
            }}
            amount0
            amount1
            amountUSD
            sender
            recipient
          }}
        }}
        """

        result = await self.query_subgraph(dex_name, query)

        if "error" in result:
            return result

        return {
            "dex": dex_name,
            "swaps": result.get("data", {}).get("swaps", []),
            "timestamp": datetime.now().isoformat(),
        }

    async def close_session(self):
        """Close the aiohttp session"""
        if self.session:
            await self.session.close()
            self.session = None


class CryptoDataCollector:
    """Main class that combines CEX and DEX data collection"""

    def __init__(self):
        self.cex_client = CentralizedExchangeClient()
        self.dex_client = DecentralizedExchangeClient()

    def collect_cex_data(
        self,
        symbols: List[str] = ["BTC/USDT", "ETH/USDT"],
        exchanges: List[str] = ["binance", "coinbase"],
    ) -> Dict[str, Any]:
        """
        Collect data from centralized exchanges

        Args:
            symbols: List of trading pairs to collect data for
            exchanges: List of exchanges to collect from

        Returns:
            Collected CEX data
        """
        results = {
            "timestamp": datetime.now().isoformat(),
            "tickers": [],
            "order_books": [],
            "trades": [],
        }

        for exchange in exchanges:
            if exchange not in self.cex_client.get_available_exchanges():
                print(f"Exchange {exchange} not available, skipping...")
                continue

            for symbol in symbols:
                print(f"Collecting data for {symbol} on {exchange}...")

                # Get ticker data
                ticker = self.cex_client.get_ticker_data(exchange, symbol)
                if "error" not in ticker:
                    results["tickers"].append(ticker)

                # Get order book
                order_book = self.cex_client.get_order_book(exchange, symbol)
                if "error" not in order_book:
                    results["order_books"].append(order_book)

                # Get recent trades
                trades = self.cex_client.get_recent_trades(exchange, symbol, limit=20)
                if "error" not in trades:
                    results["trades"].append(trades)

                # Rate limiting
                time.sleep(0.1)

        return results

    async def collect_dex_data(
        self, dexes: List[str] = ["uniswap_v3"]
    ) -> Dict[str, Any]:
        """
        Collect data from decentralized exchanges

        Args:
            dexes: List of DEXes to collect from

        Returns:
            Collected DEX data
        """
        results = {
            "timestamp": datetime.now().isoformat(),
            "pools": [],
            "tokens": [],
            "swaps": [],
        }

        for dex in dexes:
            if dex not in self.dex_client.subgraph_urls:
                print(f"DEX {dex} not supported, skipping...")
                continue

            print(f"Collecting data from {dex}...")

            # Get pool data
            pools = await self.dex_client.get_pool_data(dex, limit=10)
            if "error" not in pools:
                results["pools"].append(pools)

            # Get token data
            tokens = await self.dex_client.get_token_price_data(dex, limit=10)
            if "error" not in tokens:
                results["tokens"].append(tokens)

            # Get recent swaps
            swaps = await self.dex_client.get_recent_swaps(dex, limit=20)
            if "error" not in swaps:
                results["swaps"].append(swaps)

        await self.dex_client.close_session()
        return results

    def save_data_to_json(self, data: Dict[str, Any], filename: str):
        """Save collected data to JSON file"""
        with open(filename, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"Data saved to {filename}")

    def data_to_dataframe(self, data: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """Convert collected data to pandas DataFrames"""
        dataframes = {}

        # Convert CEX data
        if "tickers" in data and data["tickers"]:
            dataframes["cex_tickers"] = pd.DataFrame(data["tickers"])

        if "order_books" in data and data["order_books"]:
            # Flatten order book data
            order_book_data = []
            for ob in data["order_books"]:
                if "error" not in ob:
                    order_book_data.append(
                        {
                            "exchange": ob["exchange"],
                            "symbol": ob["symbol"],
                            "timestamp": ob["timestamp"],
                            "best_bid": ob["bids"][0][0] if ob["bids"] else None,
                            "best_ask": ob["asks"][0][0] if ob["asks"] else None,
                            "bid_volume": ob["bid_volume"],
                            "ask_volume": ob["ask_volume"],
                        }
                    )
            if order_book_data:
                dataframes["cex_order_books"] = pd.DataFrame(order_book_data)

        # Convert DEX data
        if "pools" in data and data["pools"]:
            pool_data = []
            for pool_group in data["pools"]:
                if "error" not in pool_group:
                    for pool in pool_group["pools"]:
                        pool_data.append(
                            {
                                "dex": pool_group["dex"],
                                "pool_id": pool["id"],
                                "token0": pool["token0"]["symbol"],
                                "token1": pool["token1"]["symbol"],
                                "volume_usd": float(pool["volumeUSD"]),
                                "tvl_usd": float(pool["tvlUSD"]),
                                "fee_tier": pool.get("feeTier", 0),
                            }
                        )
            if pool_data:
                dataframes["dex_pools"] = pd.DataFrame(pool_data)

        return dataframes


if __name__ == "__main__":
    # Example usage
    collector = CryptoDataCollector()

    print("Available CEX exchanges:", collector.cex_client.get_available_exchanges())
    print("Available DEX subgraphs:", list(collector.dex_client.subgraph_urls.keys()))
