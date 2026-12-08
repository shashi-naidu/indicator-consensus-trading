"""
Live Paper Trading Bot Engine.
Simulates live position management, risk management (Stop Loss & Take Profit), order execution, and performance logging.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
from datetime import datetime
from consensus import calculate_consensus_prediction


class PaperTradingBot:
    def __init__(
        self,
        symbol: str = "BTC-USD",
        initial_balance: float = 10000.0,
        trade_size_pct: float = 0.20,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04,
        buy_consensus_threshold: float = 0.25,
        sell_consensus_threshold: float = -0.25
    ):
        self.symbol = symbol
        self.initial_balance = initial_balance
        self.cash = initial_balance
        self.trade_size_pct = trade_size_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.buy_threshold = buy_consensus_threshold
        self.sell_threshold = sell_consensus_threshold

        self.is_active = False
        self.position: Optional[Dict[str, Any]] = None
        self.trades_history: List[Dict[str, Any]] = []
        self.logs: List[Dict[str, Any]] = []
        self._last_processed_idx: Optional[int] = None

    def start(self):
        self.is_active = True
        self._add_log("INFO", f"Bot started paper trading on {self.symbol} with initial balance ${self.initial_balance:,.2f}.")

    def stop(self):
        if self.is_active:
            self.is_active = False
            self._add_log("INFO", f"Bot stopped.")

    def _add_log(self, level: str, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append({
            'time': timestamp,
            'level': level,
            'message': message
        })

    def process_tick(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Processes latest candle tick and executes paper trade orders if criteria are met."""
        if df is None or len(df) == 0:
            return {'status': 'NO_DATA', 'error': 'Empty dataframe provided'}

        latest_idx = len(df) - 1
        if self._last_processed_idx is not None and latest_idx == self._last_processed_idx:
            return {'status': 'ALREADY_PROCESSED', 'portfolio_value': self._get_portfolio_value(df.iloc[-1]['Close'])}

        self._last_processed_idx = latest_idx

        latest_row = df.iloc[-1]
        latest_price = float(latest_row['Close'])
        latest_time = latest_row.name.strftime("%Y-%m-%d %H:%M:%S") if hasattr(latest_row.name, 'strftime') else str(latest_row.name)

        consensus = calculate_consensus_prediction(df)
        composite_score = consensus['composite_score']

        if self.position is not None:
            pos_type = self.position['type']
            entry = self.position['entry_price']

            if pos_type == 'LONG':
                pnl_pct = (latest_price - entry) / entry

                if pnl_pct <= -self.stop_loss_pct:
                    self._close_position(latest_price, latest_time, f"STOP LOSS (-{self.stop_loss_pct*100:.1f}%)")
                elif pnl_pct >= self.take_profit_pct:
                    self._close_position(latest_price, latest_time, f"TAKE PROFIT (+{self.take_profit_pct*100:.1f}%)")
                elif composite_score <= self.sell_threshold:
                    self._close_position(latest_price, latest_time, f"SIGNAL REVERSAL ({consensus['action']})")

            elif pos_type == 'SHORT':
                pnl_pct = (entry - latest_price) / entry

                if pnl_pct <= -self.stop_loss_pct:
                    self._close_position(latest_price, latest_time, f"STOP LOSS (-{self.stop_loss_pct*100:.1f}%)")
                elif pnl_pct >= self.take_profit_pct:
                    self._close_position(latest_price, latest_time, f"TAKE PROFIT (+{self.take_profit_pct*100:.1f}%)")
                elif composite_score >= self.buy_threshold:
                    self._close_position(latest_price, latest_time, f"SIGNAL REVERSAL ({consensus['action']})")

        if self.position is None and self.is_active:
            if composite_score >= self.buy_threshold:
                self._open_position('LONG', latest_price, latest_time, consensus)
            elif composite_score <= self.sell_threshold:
                self._open_position('SHORT', latest_price, latest_time, consensus)

        portfolio_value = self._get_portfolio_value(latest_price)

        return {
            'timestamp': latest_time,
            'price': latest_price,
            'consensus': consensus,
            'cash': self.cash,
            'portfolio_value': portfolio_value,
            'open_position': self.position,
            'recent_logs': self.logs[-5:] if self.logs else []
        }

    def _get_portfolio_value(self, current_price: float) -> float:
        if self.position is None:
            return self.cash

        entry = self.position['entry_price']
        size = self.position['size']

        if self.position['type'] == 'LONG':
            return self.cash + size * (current_price - entry)
        else:
            return self.cash + size * (entry - current_price)

    def _open_position(self, pos_type: str, price: float, timestamp: str, consensus: Dict[str, Any]):
        trade_capital = self.cash * self.trade_size_pct
        size = trade_capital / price

        if size <= 0 or trade_capital <= 0:
            self._add_log("WARNING", f"Cannot open position: insufficient capital or invalid size")
            return

        self.position = {
            'type': pos_type,
            'entry_price': price,
            'entry_time': timestamp,
            'size': size,
            'capital': trade_capital,
            'consensus_score': consensus['composite_score'],
            'action': consensus['action']
        }
        self._add_log("EXECUTION", f"BUY ORDER EXECUTED [{pos_type}]: {size:.6f} units @ ${price:,.2f} (Score: {consensus['composite_score']:.2f})")

    def _close_position(self, price: float, timestamp: str, reason: str):
        if self.position is None:
            return

        pos_type = self.position['type']
        entry = self.position['entry_price']
        size = self.position['size']

        if pos_type == 'LONG':
            pnl_dollar = size * (price - entry)
            pnl_pct = (price - entry) / entry * 100 if entry > 0 else 0.0
        else:
            pnl_dollar = size * (entry - price)
            pnl_pct = (entry - price) / entry * 100 if entry > 0 else 0.0

        self.cash += pnl_dollar

        trade_record = {
            'type': pos_type,
            'entry_price': entry,
            'exit_price': price,
            'entry_time': self.position['entry_time'],
            'exit_time': timestamp,
            'pnl_pct': pnl_pct,
            'pnl_dollar': pnl_dollar,
            'reason': reason,
            'final_cash': self.cash
        }

        self.trades_history.append(trade_record)
        self.position = None

        log_type = "PROFIT" if pnl_dollar > 0 else "LOSS"
        self._add_log("EXECUTION", f"CLOSED [{pos_type}] via {reason} @ ${price:,.2f} | PnL: ${pnl_dollar:+,.2f} ({pnl_pct:+.2f}%)")

    def reset(self):
        """Reset the bot to initial state."""
        self.is_active = False
        self.position = None
        self.cash = self.initial_balance
        self.trades_history = []
        self.logs = []
        self._last_processed_idx = None
        self._add_log("INFO", "Bot reset to initial state")