"""
Live Trading Chat Bot Assistant.
Answers user queries, provides technical indicator breakdowns, predicts trend consensus, and gives AI trading advice.
"""

from typing import Dict, Any, List
import pandas as pd
from consensus import calculate_consensus_prediction


def generate_chat_response(user_input: str, df: pd.DataFrame, symbol: str, consensus_data: Dict[str, Any] = None) -> str:
    """
    Generates intelligent responses for the trading chat based on live technical indicators and user query.
    """
    if consensus_data is None:
        consensus_data = calculate_consensus_prediction(df)

    user_msg = user_input.lower().strip() if user_input else ""
    price = consensus_data['price']
    action = consensus_data['action']
    score = consensus_data['composite_score']
    pct = consensus_data['bullish_percentage']
    color_emoji = "🟢" if score > 0.2 else ("🔴" if score < -0.2 else "🟡")

    if "rsi" in user_msg:
        rsi_item = next((item for item in consensus_data['indicators'] if item['key'] == 'RSI'), None)
        if rsi_item:
            return (
                f"📊 **RSI (14) Status for {symbol}**:\n"
                f"- **Value**: `{rsi_item['raw_value']}`\n"
                f"- **Signal**: {rsi_item['signal']}\n"
                f"- **Analysis**: {rsi_item['description']}\n\n"
                f"💡 *Rule*: RSI < 30 indicates oversold (buy opportunity), while RSI > 70 indicates overbought (sell signal)."
            )
        return f"⚠️ RSI data not available for {symbol}"

    if "macd" in user_msg:
        macd_item = next((item for item in consensus_data['indicators'] if item['key'] == 'MACD'), None)
        if macd_item:
            return (
                f"📈 **MACD Analysis for {symbol}**:\n"
                f"- **Histogram / Status**: `{macd_item['raw_value']}`\n"
                f"- **Signal**: {macd_item['signal']}\n"
                f"- **Detail**: {macd_item['description']}\n\n"
                f"💡 *Rule*: Bullish when MACD line crosses above Signal line with green histogram expansion."
            )
        return f"⚠️ MACD data not available for {symbol}"

    if "supertrend" in user_msg or "trend" in user_msg:
        st_item = next((item for item in consensus_data['indicators'] if item['key'] == 'SuperTrend'), None)
        if st_item:
            return (
                f"🛡️ **SuperTrend Indicator for {symbol}**:\n"
                f"- **Value**: `{st_item['raw_value']}`\n"
                f"- **Trend Direction**: {st_item['signal']}\n"
                f"- **Detail**: {st_item['description']}\n\n"
                f"💡 *Rule*: Bullish when price > SuperTrend (green support). Bearish when price < SuperTrend (red resistance)."
            )
        return f"⚠️ SuperTrend data not available for {symbol}"

    if any(k in user_msg for k in ["target", "stop loss", "level", "tp", "sl"]):
        return (
            f"🎯 **Calculated Risk & Target Levels for {symbol} (Price: ${price:,.2f})**:\n"
            f"- **Bullish Take Profit (3x ATR)**: `${consensus_data['take_profit_long']:,.2f}`\n"
            f"- **Bullish Stop Loss (1.5x ATR)**: `${consensus_data['stop_loss_long']:,.2f}`\n"
            f"- **Bearish Take Profit (3x ATR)**: `${consensus_data['take_profit_short']:,.2f}`\n"
            f"- **Bearish Stop Loss (1.5x ATR)**: `${consensus_data['stop_loss_short']:,.2f}`\n"
            f"- **Average True Range (ATR)**: `${consensus_data['atr']:,.2f}`\n\n"
            f"💡 *Note*: Long bias targets above current price, Short bias targets below."
        )

    if any(k in user_msg for k in ["predict", "average", "overall", "consensus", "summary", "signal", "should i"]):
        ind_summary = "\n".join([
            f"- **{ind['name']}**: `{ind['raw_value']}` → **{ind['signal']}** ({ind['description']})"
            for ind in consensus_data['indicators']
        ])
        return (
            f"{color_emoji} **Live Overall Consensus Prediction for {symbol}**\n\n"
            f"- **Current Price**: `${price:,.2f}`\n"
            f"- **Overall Action**: **{action}**\n"
            f"- **Bullish Confidence**: `{pct:.1f}%` (Score: `{score:+.2f}` / `+1.00`)\n"
            f"- **Indicators Consensus Count**: 🟢 {consensus_data['bullish_count']} Bullish | 🔴 {consensus_data['bearish_count']} Bearish | 🟡 {consensus_data['neutral_count']} Neutral\n\n"
            f"📋 **Detailed Indicator Breakdown**:\n{ind_summary}\n\n"
            f"⚡ **Trading Recommendation**: Strategy calls for **{action}** with ATR Stop Loss at `${consensus_data['stop_loss_long']:,.2f}`."
        )

    if "buy" in user_msg or "sell" in user_msg or "hold" in user_msg:
        return (
            f"🤔 **Trading Recommendation for {symbol}**:\n\n"
            f"- **Current Score**: {score:+.2f}\n"
            f"- **Confidence**: {pct:.1f}% bullish\n"
            f"- **Recommended Action**: **{action}**\n\n"
            f"Based on 10 technical indicators, the consensus suggests this is a good time for {action.lower().split()[0]} position.\n"
            f"Use stop loss at `${consensus_data['stop_loss_long']:,.2f}` for risk management."
        )

    return (
        f"🤖 **Trading Assistant Bot ({symbol})**:\n\n"
        f"Current Price: `${price:,.2f}` | Prediction: {color_emoji} **{action}** (`{pct:.1f}%` Bullish Score)\n\n"
        f"**Ask me about**:\n"
        f"• *'Predict overall average output'* or *'Summary'*\n"
        f"• *'What is RSI saying?'*\n"
        f"• *'MACD status'*\n"
        f"• *'Give me stop loss and take profit targets'*\n"
        f"• *'SuperTrend status'*\n"
        f"• *'What should I buy/sell?'*"
    )