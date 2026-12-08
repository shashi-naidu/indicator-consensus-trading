#!/usr/bin/env python
"""System test to verify all components work correctly."""

import sys
sys.path.insert(0, '.')

from indicators import calculate_all_indicators
from consensus import calculate_consensus_prediction, DEFAULT_WEIGHTS
from data_stream import fetch_market_data, generate_synthetic_candles
from trading_bot import PaperTradingBot

print("Testing complete system...")

df = generate_synthetic_candles('BTC-USD', 200, '5m')
df_ind = calculate_all_indicators(df)
print('Indicators calculated:', len(df_ind.columns), 'columns')

consensus = calculate_consensus_prediction(df_ind)
print('Consensus action:', consensus['action'], "Score:", consensus['composite_score'])
print("Bullish confidence:", consensus['bullish_percentage'], "%")

bot = PaperTradingBot(symbol='BTC-USD', initial_balance=10000.0)
bot.start()
result = bot.process_tick(df_ind)
print('Bot portfolio value:', result['portfolio_value'])
print('System test PASSED!')

# Test chat bot
from chat_bot import generate_chat_response
response = generate_chat_response("predict overall average output", df_ind, "BTC-USD")
print("Chat bot response generated:", len(response), "characters")