#!/usr/bin/env python
"""
Comprehensive Automated Test Suite.
Tests indicators calculation, consensus scoring engine, data fetcher, backtesting system, paper trading bot, and chat assistant.
"""

import unittest
import pandas as pd
import numpy as np
import sys

from indicators import calculate_all_indicators, compute_rsi, compute_macd, compute_supertrend, compute_atr
from consensus import calculate_consensus_prediction, compute_historical_consensus_series, DEFAULT_WEIGHTS
from data_stream import generate_synthetic_candles, fetch_market_data
from backtester import run_backtest
from trading_bot import PaperTradingBot
from chat_bot import generate_chat_response


class TestTradingSystem(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.df_raw = generate_synthetic_candles("BTC-USD", num_bars=200, interval="5m")
        self.df_ind = calculate_all_indicators(self.df_raw)

    def test_indicator_calculations(self):
        """Test that all technical indicators are correctly calculated with expected columns."""
        expected_cols = [
            'RSI', 'MACD', 'MACD_Signal', 'MACD_Hist', 'SMA_20', 'EMA_20', 'EMA_50', 'EMA_200',
            'BB_Upper', 'BB_Lower', 'BB_Middle', 'BB_PctB', 'BB_Bandwidth',
            'Stoch_K', 'Stoch_D', 'ATR', 'ADX', 'Plus_DI', 'Minus_DI',
            'SuperTrend', 'SuperTrend_Dir', 'VWAP', 'Williams_R', 'CCI'
        ]
        for col in expected_cols:
            self.assertIn(col, self.df_ind.columns, f"Missing indicator column {col}")

        valid_rsi = self.df_ind['RSI'].dropna()
        self.assertTrue((valid_rsi >= 0).all() and (valid_rsi <= 100).all(), "RSI values out of [0, 100] bounds")

        st_dirs = self.df_ind['SuperTrend_Dir'].dropna()
        self.assertTrue(set(st_dirs.unique()).issubset({1, -1}), "SuperTrend direction must be 1 or -1")

        valid_atr = self.df_ind['ATR'].dropna()
        self.assertTrue((valid_atr > 0).all(), "ATR values must be positive")

    def test_rsi_evaluation_logic(self):
        """Test RSI evaluation returns correct signals."""
        from consensus import evaluate_rsi

        score, desc = evaluate_rsi(25)
        self.assertGreater(score, 0, "Oversold RSI should give positive signal")

        score, desc = evaluate_rsi(75)
        self.assertLess(score, 0, "Overbought RSI should give negative signal")

        score, desc = evaluate_rsi(50)
        self.assertEqual(score, 0, "Neutral RSI (50) should give 0 signal")

    def test_consensus_prediction_engine(self):
        """Test aggregate consensus scoring engine output structure and math."""
        consensus = calculate_consensus_prediction(self.df_ind)

        self.assertIn('composite_score', consensus)
        self.assertIn('action', consensus)
        self.assertIn('bullish_percentage', consensus)

        score = consensus['composite_score']
        self.assertGreaterEqual(score, -1.0, "Composite score < -1.0")
        self.assertLessEqual(score, 1.0, "Composite score > 1.0")

        pct = consensus['bullish_percentage']
        self.assertGreaterEqual(pct, 0.0)
        self.assertLessEqual(pct, 100.0)

        action = consensus['action']
        self.assertIn(action, ["STRONG BUY", "BUY", "NEUTRAL", "SELL", "STRONG SELL"])

        self.assertEqual(len(consensus['indicators']), 10, "Should evaluate 10 indicators")

    def test_historical_consensus_series(self):
        """Test calculation of historical consensus series for backtesting."""
        series = compute_historical_consensus_series(self.df_ind)
        self.assertEqual(len(series), len(self.df_ind))
        self.assertFalse(series.isna().any(), "Consensus series contains NaNs")
        self.assertGreaterEqual(series.min(), -1.0)
        self.assertLessEqual(series.max(), 1.0)

    def test_backtester(self):
        """Test backtester execution and metrics calculation."""
        res = run_backtest(self.df_ind, strategy_type="Consensus", initial_capital=10000.0)

        self.assertEqual(res['strategy_name'], "Consensus")
        self.assertIn('total_return_pct', res)
        self.assertIn('win_rate_pct', res)
        self.assertIn('equity_curve', res)
        self.assertGreater(len(res['equity_curve']), 0)
        self.assertIn('trades_list', res)

    def test_backtester_rsi_strategy(self):
        """Test RSI-based strategy backtest."""
        res = run_backtest(self.df_ind, strategy_type="RSI", initial_capital=10000.0)
        self.assertEqual(res['strategy_name'], "RSI")
        self.assertIn('final_capital', res)

    def test_backtester_macd_strategy(self):
        """Test MACD-based strategy backtest."""
        res = run_backtest(self.df_ind, strategy_type="MACD", initial_capital=10000.0)
        self.assertEqual(res['strategy_name'], "MACD")

    def test_backtester_supertrend_strategy(self):
        """Test SuperTrend-based strategy backtest."""
        res = run_backtest(self.df_ind, strategy_type="SuperTrend", initial_capital=10000.0)
        self.assertEqual(res['strategy_name'], "SuperTrend")

    def test_paper_trading_bot(self):
        """Test paper trading bot tick processing and order execution."""
        bot = PaperTradingBot(symbol="BTC-USD", initial_balance=10000.0)
        bot.start()
        self.assertTrue(bot.is_active)

        tick_result = bot.process_tick(self.df_ind)
        self.assertIn('portfolio_value', tick_result)
        self.assertIn('consensus', tick_result)
        self.assertIn('cash', tick_result)

    def test_paper_trading_bot_multiple_ticks(self):
        """Test paper trading bot processes multiple ticks correctly."""
        bot = PaperTradingBot(symbol="BTC-USD", initial_balance=10000.0, buy_consensus_threshold=0.1, sell_consensus_threshold=-0.1)
        bot.start()

        for i in range(3):
            result = bot.process_tick(self.df_ind)
            self.assertIn('portfolio_value', result)

        self.assertIn('recent_logs', result)

    def test_chat_bot(self):
        """Test AI trading chat assistant response generation."""
        resp_rsi = generate_chat_response("What is RSI saying?", self.df_ind, "BTC-USD")
        self.assertIn("RSI", resp_rsi)

        resp_overall = generate_chat_response("predict overall average output", self.df_ind, "BTC-USD")
        self.assertIn("Consensus", resp_overall)

        resp_supertrend = generate_chat_response("SuperTrend status", self.df_ind, "BTC-USD")
        self.assertIn("SuperTrend", resp_supertrend)

    def test_chat_bot_target_query(self):
        """Test chat bot responds to target/stop loss queries."""
        resp = generate_chat_response("Give me stop loss and take profit targets", self.df_ind, "BTC-USD")
        self.assertIn("Take Profit", resp)
        self.assertIn("Stop Loss", resp)

    def test_data_stream_synthetic(self):
        """Test synthetic data generation."""
        df = generate_synthetic_candles("TEST", num_bars=100, interval="5m")
        self.assertEqual(len(df), 100)
        self.assertIn(['Open', 'High', 'Low', 'Close', 'Volume'], df.columns.tolist())

    def test_consensus_with_custom_weights(self):
        """Test consensus prediction with custom weights."""
        custom_weights = {'RSI': 2.0, 'MACD': 1.0}
        consensus = calculate_consensus_prediction(self.df_ind, custom_weights=custom_weights)
        self.assertIn('composite_score', consensus)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def test_empty_dataframe_handling(self):
        """Test handling of empty dataframe."""
        try:
            df = pd.DataFrame()
            result = generate_chat_response("test", df, "TEST")
            self.assertIsInstance(result, str)
        except Exception as e:
            self.fail(f"Chat bot should handle empty dataframe gracefully: {e}")

    def test_nan_handling_in_indicators(self):
        """Test that indicators handle NaN values properly."""
        df = generate_synthetic_candles("TEST", num_bars=50, interval="5m")
        df_ind = calculate_all_indicators(df)

        first_20_rows = df_ind.iloc[:20]
        consensus = calculate_consensus_prediction(first_20_rows)
        self.assertEqual(len(consensus['indicators']), 10)


def run_tests():
    """Run all tests and return results."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestTradingSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == '__main__':
    result = run_tests()
    sys.exit(0 if result.wasSuccessful() else 1)