#!/usr/bin/env python
"""Analysis script to identify bugs and issues in the trading system."""

import pandas as pd
import numpy as np
from indicators import calculate_all_indicators
from consensus import calculate_consensus_prediction, DEFAULT_WEIGHTS
from data_stream import fetch_market_data, generate_synthetic_candles
from trading_bot import PaperTradingBot

print("Testing data stream...")
df = generate_synthetic_candles('BTC-USD', 200, '5m')
print(f'Synthetic data shape: {df.shape}')

df_ind = calculate_all_indicators(df)
print(f'Indicators calculated, columns: {len(df_ind.columns)}')

consensus = calculate_consensus_prediction(df_ind)
print(f'Consensus action: {consensus["action"]}, score: {consensus["composite_score"]:.3f}')

print('\nTesting trading bot...')
bot = PaperTradingBot(symbol='BTC-USD', initial_balance=10000.0)
bot.start()
result = bot.process_tick(df_ind)
print(f'Portfolio value: {result["portfolio_value"]:.2f}')
print(f'Position: {result["open_position"]}')

# Test multiple ticks
print('\nTesting multiple bot ticks...')
for i in range(3):
    result = bot.process_tick(df_ind)
    print(f'Tick {i+1}: Cash: {bot.cash:.2f}, Position: {bot.position}')

print('\nBot test completed!')