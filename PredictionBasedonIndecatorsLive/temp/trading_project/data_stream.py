"""
Live & Historical Data Stream Fetcher.
Fetches live price data and candlestick history via yfinance, with fallback to synthetic live ticker simulation.
"""

from typing import Tuple, Dict, Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DataStream")


PRESET_ASSETS = {
    'BTC-USD': 'Bitcoin / USD',
    'ETH-USD': 'Ethereum / USD',
    'SOL-USD': 'Solana / USD',
    'AAPL': 'Apple Inc.',
    'NVDA': 'NVIDIA Corp.',
    'TSLA': 'Tesla Inc.',
    'SPY': 'S&P 500 ETF',
    'QQQ': 'Invesco QQQ (Nasdaq)',
    'EURUSD=X': 'EUR / USD Forex',
    'GC=F': 'Gold Futures'
}


def generate_synthetic_candles(symbol: str = "SIM-BTC", num_bars: int = 300, interval: str = "5m") -> pd.DataFrame:
    """Generates realistic synthetic OHLCV candle data for offline testing or demo mode."""
    end_time = datetime.now()
    if "m" in interval and "h" not in interval:
        mins = int(interval.replace("m", ""))
        times = [end_time - timedelta(minutes=mins * i) for i in range(num_bars)][::-1]
    elif "h" in interval:
        hrs = int(interval.replace("h", ""))
        times = [end_time - timedelta(hours=hrs * i) for i in range(num_bars)][::-1]
    else:
        times = [end_time - timedelta(days=i) for i in range(num_bars)][::-1]

    base_price = 50000.0 if "BTC" in symbol else (250.0 if any(x in symbol for x in ["AAPL", "NVDA", "TSLA"]) else 100.0)
    np.random.seed(42)

    returns = np.random.normal(loc=0.0002, scale=0.008, size=num_bars)
    price_path = base_price * np.exp(np.cumsum(returns))

    opens = price_path * (1 + np.random.normal(0, 0.001, num_bars))
    closes = price_path
    highs = np.maximum(opens, closes) * (1 + np.abs(np.random.normal(0, 0.003, num_bars)))
    lows = np.minimum(opens, closes) * (1 - np.abs(np.random.normal(0, 0.003, num_bars)))
    volumes = np.random.randint(1000, 50000, size=num_bars)

    df = pd.DataFrame({
        'Open': opens,
        'High': highs,
        'Low': lows,
        'Close': closes,
        'Volume': volumes
    }, index=pd.DatetimeIndex(times))

    df.index.name = 'Date'
    return df


def fetch_market_data(symbol: str = "BTC-USD", period: str = "7d", interval: str = "5m") -> pd.DataFrame:
    """
    Fetches historical & live candlestick market data for a symbol.
    Falls back to synthetic generator if download fails or returns empty data.
    """
    logger.info(f"Fetching data for {symbol} (period={period}, interval={interval})...")

    if not YFINANCE_AVAILABLE:
        logger.warning("yfinance not available. Using synthetic data.")
        return generate_synthetic_candles(symbol=symbol, num_bars=300, interval=interval)

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)

        if df is not None and len(df) >= 20:
            cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in df.columns]
            df = df[cols].dropna()
            if len(df) < 20:
                raise ValueError(f"Insufficient data after cleaning: {len(df)} bars")
            logger.info(f"Successfully fetched {len(df)} candles for {symbol}.")
            return df
        else:
            logger.warning(f"Empty or insufficient data returned for {symbol}. Using synthetic simulation.")
            return generate_synthetic_candles(symbol=symbol, num_bars=300, interval=interval)

    except Exception as e:
        logger.error(f"Error fetching data from yfinance: {e}. Falling back to synthetic candles.")
        return generate_synthetic_candles(symbol=symbol, num_bars=300, interval=interval)


def get_market_status(symbol: str = "BTC-USD") -> Dict[str, any]:
    """Returns current market status with additional metadata."""
    try:
        ticker = yf.Ticker(symbol) if YFINANCE_AVAILABLE else None
        if ticker:
            info = ticker.info if hasattr(ticker, 'info') else {}
            return {
                'symbol': symbol,
                'regularMarketPrice': info.get('regularMarketPrice', None),
                'previousClose': info.get('previousClose', None),
                'marketCap': info.get('marketCap', None),
                'volume': info.get('volume', None),
                'last_updated': datetime.now().isoformat()
            }
    except Exception:
        pass

    return {
        'symbol': symbol,
        'regularMarketPrice': None,
        'previousClose': None,
        'marketCap': None,
        'volume': None,
        'last_updated': datetime.now().isoformat(),
        'note': 'Synthetic data mode'
    }