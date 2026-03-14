# Cryptocurrency Exchange Data Collector

A comprehensive Python solution for collecting price, order book, and trade data from both centralized (CEX) and decentralized (DEX) cryptocurrency exchanges.

## 🚀 Features

- **Multi-Exchange Support**: Access data from 5+ major centralized exchanges
- **DeFi Integration**: Collect data from leading decentralized exchanges
- **Unified Interface**: Consistent API across all supported exchanges
- **Multiple Data Types**: Prices, order books, trades, liquidity pools
- **Export Options**: JSON, CSV, and pandas DataFrame formats
- **Rate Limiting**: Built-in protection against API limits
- **Async Support**: Efficient data collection with async/await

## 📊 Supported Exchanges

### Centralized Exchanges (CEX)
| Exchange | API Quality | Rate Limit | Best For |
|----------|------------|------------|----------|
| **Binance** | ⭐⭐⭐⭐⭐ | 1200ms | Global markets, high volume |
| **Coinbase** | ⭐⭐⭐⭐⭐ | 1000ms | US markets, institutional |
| **Kraken** | ⭐⭐⭐⭐ | 3000ms | European markets, security |
| **OKX** | ⭐⭐⭐⭐ | 100ms | Derivatives, Asian markets |
| **Bybit** | ⭐⭐⭐⭐ | 120ms | Derivatives, emerging markets |

### Decentralized Exchanges (DEX)
| DEX | Blockchain | Best For |
|-----|-----------|----------|
| **Uniswap V3** | Ethereum | Concentrated liquidity, high volume |
| **Uniswap V2** | Ethereum | Classic AMM, established pairs |
| **PancakeSwap** | BSC | Low fees, BNB ecosystem |
| **SushiSwap** | Multi-chain | Cross-chain trading |

## 🛠 Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📋 Requirements

- Python 3.8+
- Internet connection
- No API keys required for basic functionality (public data only)

## 🚦 Quick Start

### Basic Usage

```python
from crypto_exchanges import CryptoDataCollector
import asyncio

# Initialize collector
collector = CryptoDataCollector()

# Collect centralized exchange data
cex_data = collector.collect_cex_data(
    symbols=['BTC/USDT', 'ETH/USDT'],
    exchanges=['binance', 'coinbase']
)

# Collect decentralized exchange data
async def collect_dex():
    dex_data = await collector.collect_dex_data(['uniswap_v3'])
    return dex_data

dex_data = asyncio.run(collect_dex())
```

### Run the Demo

```bash
python main.py
```

Choose option 1 to run data collection or option 2 to see exchange information.

## 📖 API Reference

### CentralizedExchangeClient

#### Methods

**`get_ticker_data(exchange_name, symbol)`**
```python
# Get current price and market data
ticker = client.get_ticker_data('binance', 'BTC/USDT')
print(f"Price: ${ticker['last_price']}")
```

**`get_order_book(exchange_name, symbol, limit=20)`**
```python
# Get order book depth
order_book = client.get_order_book('binance', 'BTC/USDT', limit=10)
print(f"Best bid: ${order_book['bids'][0][0]}")
```

**`get_recent_trades(exchange_name, symbol, limit=50)`**
```python
# Get recent trade history
trades = client.get_recent_trades('binance', 'BTC/USDT', limit=20)
print(f"Latest trade: ${trades['trades'][0]['price']}")
```

### DecentralizedExchangeClient

#### Methods

**`get_pool_data(dex_name, limit=10)`**
```python
# Get liquidity pool information
pools = await client.get_pool_data('uniswap_v3', limit=5)
for pool in pools['pools']:
    print(f"{pool['token0']['symbol']}/{pool['token1']['symbol']}")
```

**`get_token_price_data(dex_name, limit=10)`**
```python
# Get token prices from DEX
tokens = await client.get_token_price_data('uniswap_v3')
for token in tokens['tokens']:
    print(f"{token['symbol']}: ${token['priceUSD']}")
```

## 📊 Available Data Types

### **Centralized Exchanges (Binance, OKX, etc.)**

| **Data Type** | **Description** | **Timeframe** | **Use Cases** |
|---------------|-----------------|---------------|---------------|
| **Ticker Data** | Current price, volume, 24h change | Real-time | Price monitoring, alerts |
| **Order Book** | Bid/ask depths, liquidity | Real-time | Spread analysis, liquidity assessment |
| **Recent Trades** | Individual trade transactions | Last ~50 trades | Trade flow analysis, volume patterns |
| **OHLCV Data** | Historical candlestick data | 1h intervals, 5 days | Technical analysis, backtesting |
| **Market Info** | Available trading pairs | Static | Market discovery |

### **Decentralized Exchanges (Uniswap V3)**

| **Data Type** | **Description** | **Timeframe** | **Use Cases** |
|---------------|-----------------|---------------|---------------|
| **Pool Data** | TVL, volume, fee tiers | Real-time | Liquidity analysis, yield farming |
| **Token Prices** | Current prices, volume | Real-time | Price discovery, arbitrage |
| **Swap History** | Individual swap transactions | Historical | Whale tracking, MEV analysis |
| **Liquidity Events** | LP additions/removals | Historical | LP behavior analysis |

### **Cross-Exchange Analysis**

| **Analysis Type** | **Description** | **Data Sources** |
|-------------------|-----------------|------------------|
| **Price Arbitrage** | Price differences between exchanges | CEX tickers |
| **Volume Comparison** | Trading activity comparison | CEX OHLCV + DEX swaps |
| **Liquidity Analysis** | Real vs. order book liquidity | CEX order books + DEX pools |
| **Market Efficiency** | Price discovery and convergence | All sources |

## 📊 Data Structure Examples

### Ticker Data (CEX)
```json
{
  "exchange": "binance",
  "symbol": "BTC/USDT",
  "last_price": 43250.50,
  "bid": 43249.00,
  "ask": 43251.00,
  "volume": 1234.56,
  "high": 44000.00,
  "low": 42500.00,
  "change": 750.50,
  "percentage": 1.77
}
```

### Order Book Data (CEX)
```json
{
  "exchange": "binance",
  "symbol": "BTC/USDT",
  "bids": [[43249.00, 0.5], [43248.00, 1.2]],
  "asks": [[43251.00, 0.8], [43252.00, 0.9]],
  "bid_volume": 15.6,
  "ask_volume": 12.3
}
```

### Pool Data (DEX)
```json
{
  "dex": "uniswap_v3",
  "pools": [{
    "token0": {"symbol": "WETH", "name": "Wrapped Ether"},
    "token1": {"symbol": "USDC", "name": "USD Coin"},
    "volumeUSD": "12345678.90",
    "tvlUSD": "98765432.10",
    "feeTier": "3000"
  }]
}
```

## 💡 Usage Examples

### 1. Quick Data Collection (Real-time)

```python
from crypto_exchanges import CryptoDataCollector
import asyncio

collector = CryptoDataCollector()

# Get current prices from multiple exchanges
cex_data = collector.collect_cex_data(
    symbols=['BTC/USDT', 'ETH/USDT'], 
    exchanges=['binance', 'okx']
)

# Get DEX data
dex_data = asyncio.run(collector.collect_dex_data(['uniswap_v3']))
```

### 2. Historical Data Collection (5 Days)

```python
# Simple one-command data collection
python run_data_collection.py

# Or run components separately
python historical_data_collector.py  # Collect data
python data_comparison_analyzer.py   # Analyze data
```

### 3. Price Comparison Across Exchanges

```python
def compare_prices(symbol):
    collector = CryptoDataCollector()
    exchanges = ['binance', 'okx', 'kraken']
    
    prices = {}
    for exchange in exchanges:
        ticker = collector.cex_client.get_ticker_data(exchange, symbol)
        if 'error' not in ticker:
            prices[exchange] = ticker['last_price']
    
    return prices

# Compare BTC prices
btc_prices = compare_prices('BTC/USDT')
for exchange, price in btc_prices.items():
    print(f"{exchange}: ${price:,.2f}")
```

### 4. Monitor Order Book Spread

```python
def analyze_spread(exchange, symbol):
    collector = CryptoDataCollector()
    ob = collector.cex_client.get_order_book(exchange, symbol)
    
    if 'error' not in ob and ob['bids'] and ob['asks']:
        best_bid = ob['bids'][0][0]
        best_ask = ob['asks'][0][0]
        spread = best_ask - best_bid
        spread_pct = (spread / best_bid) * 100
        
        return {
            'bid': best_bid,
            'ask': best_ask,
            'spread': spread,
            'spread_percentage': spread_pct
        }

# Analyze BTC spread on Binance
spread_data = analyze_spread('binance', 'BTC/USDT')
print(f"Spread: ${spread_data['spread']:.2f} ({spread_data['spread_percentage']:.3f}%)")
```

### 5. DEX Liquidity Analysis

```python
async def analyze_dex_liquidity():
    collector = CryptoDataCollector()
    pools = await collector.dex_client.get_pool_data('uniswap_v3', limit=20)
    
    if 'pools' in pools:
        sorted_pools = sorted(pools['pools'], 
                            key=lambda x: float(x['tvlUSD']), 
                            reverse=True)
        
        print("Top 5 Pools by TVL:")
        for i, pool in enumerate(sorted_pools[:5], 1):
            pair = f"{pool['token0']['symbol']}/{pool['token1']['symbol']}"
            tvl = float(pool['tvlUSD'])
            print(f"{i}. {pair}: ${tvl:,.0f}")

asyncio.run(analyze_dex_liquidity())
```

## ⚙️ Configuration

### Rate Limiting
The library includes built-in rate limiting for each exchange:
- Binance: 1200ms between requests
- Coinbase: 1000ms between requests
- Kraken: 3000ms between requests

### Adding API Keys (Optional)
For higher rate limits and private data access:

```python
# Example for Binance
exchange = ccxt.binance({
    'apiKey': 'your_api_key',
    'secret': 'your_secret_key',
    'rateLimit': 1200,
    'enableRateLimit': True,
})
```

## 🔧 Advanced Features

### Async Data Collection
```python
import asyncio
from crypto_exchanges import CryptoDataCollector

async def collect_all_data():
    collector = CryptoDataCollector()
    
    # Collect DEX data asynchronously
    dex_task = collector.collect_dex_data(['uniswap_v3', 'pancakeswap'])
    
    # Collect CEX data synchronously (can be made async)
    cex_data = collector.collect_cex_data(['BTC/USDT'], ['binance'])
    
    # Wait for DEX data
    dex_data = await dex_task
    
    return cex_data, dex_data

cex_data, dex_data = asyncio.run(collect_all_data())
```

### Data Export
```python
# Export to different formats
collector = CryptoDataCollector()
data = collector.collect_cex_data(['BTC/USDT'], ['binance'])

# Save as JSON
collector.save_data_to_json(data, 'crypto_data.json')

# Convert to DataFrames
dataframes = collector.data_to_dataframe(data)

# Save as CSV
for name, df in dataframes.items():
    df.to_csv(f'{name}.csv', index=False)
```

## 🚨 Error Handling

The library includes comprehensive error handling:

```python
ticker = collector.cex_client.get_ticker_data('binance', 'INVALID/PAIR')
if 'error' in ticker:
    print(f"Error: {ticker['error']}")
else:
    print(f"Price: ${ticker['last_price']}")
```

## 📈 Performance Tips

1. **Use async for DEX data**: DEX queries can be slow, use async/await
2. **Batch requests**: Collect multiple symbols in one session
3. **Respect rate limits**: Don't disable rate limiting unless necessary
4. **Cache data**: Store frequently accessed data locally
5. **Use WebSockets**: For real-time data, consider WebSocket connections

## 🛡️ Security Considerations

- **Never commit API keys**: Use environment variables or config files
- **Use read-only keys**: Only request necessary permissions
- **Validate data**: Always check for errors in API responses
- **Rate limiting**: Respect exchange rate limits to avoid bans

## 🐛 Troubleshooting

### Common Issues

**"Exchange not available"**
- Check if exchange name is correct (lowercase)
- Ensure exchange is in the supported list

**"Symbol not found"**
- Verify symbol format (e.g., 'BTC/USDT' not 'BTCUSDT')
- Check if pair exists on the exchange

**"Rate limit exceeded"**
- Increase delays between requests
- Use API keys for higher limits

**"Connection timeout"**
- Check internet connection
- Some exchanges may be blocked in certain regions

### Debug Mode
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# This will show detailed request/response information
```

## 📚 Additional Resources

- [CCXT Documentation](https://ccxt.readthedocs.io/)
- [Uniswap V3 Documentation](https://docs.uniswap.org/)
- [The Graph Protocol](https://thegraph.com/docs/)
- [Binance API Documentation](https://binance-docs.github.io/apidocs/)
- [Coinbase Pro API](https://docs.pro.coinbase.com/)

## 🤝 Contributing

Feel free to:
- Add support for new exchanges
- Improve error handling
- Add new data types
- Optimize performance
- Add tests

## 📄 License

This project is for educational and research purposes. Please comply with each exchange's terms of service and rate limits.

---

**Happy Trading! 🚀📈**
