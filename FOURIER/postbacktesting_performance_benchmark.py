import numpy as np
import pandas as pd

# ==========================================
# 1. Prepare portfolio data
# ==========================================

INITIAL_CAPITAL = 100000.0
TRADING_DAYS = 365 #252
RISK_FREE_RATE = 0.04

dates = pd.to_datetime(strat.dates)

equity = pd.Series(
    strat.portfolio_values,
    index=dates,
    name="Fourier Strategy"
)

prices = pd.Series(
    strat.market_prices,
    index=dates,
    name="Asset Price"
)

# Remove duplicate timestamps if present
equity = equity[~equity.index.duplicated(keep="last")]
prices = prices[~prices.index.duplicated(keep="last")]

# ==========================================
# 2. Buy-and-hold benchmark
# ==========================================

# Buy-and-hold pays one initial purchase commission.
benchmark_initial_value = INITIAL_CAPITAL * (1 - COMMISSION)

buy_hold = (
    benchmark_initial_value *
    prices / prices.iloc[0]
)

# ==========================================
# 3. Performance metrics
# ==========================================

def calculate_metrics(equity_curve):

    daily_returns = equity_curve.pct_change().dropna()

    years = (
        (equity_curve.index[-1] -
         equity_curve.index[0]).days / 365.25
    )

    total_return = (
        equity_curve.iloc[-1] / INITIAL_CAPITAL - 1
    )

    cagr = (
        (equity_curve.iloc[-1] / INITIAL_CAPITAL)
        ** (1 / years) - 1
        if years > 0 else np.nan
    )

    daily_rf = RISK_FREE_RATE / TRADING_DAYS

    excess_returns = daily_returns - daily_rf

    volatility = (
        daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        excess_returns.mean() /
        daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
        if len(daily_returns) > 1
        and daily_returns.std(ddof=1) > 0
        else np.nan
    )

    downside_returns = np.minimum(
        excess_returns.values, 0
    )

    downside_deviation = (
        np.sqrt(np.mean(downside_returns ** 2))
        * np.sqrt(TRADING_DAYS)
    )

    sortino = (
        excess_returns.mean() * TRADING_DAYS /
        downside_deviation
        if downside_deviation > 0 else np.nan
    )

    drawdown = (
        equity_curve / equity_curve.cummax() - 1
    )

    max_drawdown = drawdown.min()

    calmar = (
        (cagr - RISK_FREE_RATE) / abs(max_drawdown)
        if max_drawdown < 0 else np.nan
    )

    return {
        "Total Return (%)": total_return * 100,
        "CAGR (%)": cagr * 100,
        "Annual Volatility (%)": volatility * 100,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown (%)": max_drawdown * 100,
        "Calmar Ratio": calmar
    }


strategy_metrics = calculate_metrics(equity)
benchmark_metrics = calculate_metrics(buy_hold)

comparison = pd.DataFrame({
    "Fourier Strategy": strategy_metrics,
    "Buy & Hold": benchmark_metrics
})

print("\n========== PERFORMANCE COMPARISON ==========")
print(comparison.round(3).to_string())

# ==========================================
# 4. Trade statistics
# ==========================================

total_trades = strat.completed_trades
winning_trades = strat.winning_trades
losing_trades = strat.losing_trades

win_rate = (
    winning_trades / total_trades * 100
    if total_trades > 0 else 0
)

gross_profit = sum(
    pnl for pnl in strat.net_trade_pnl if pnl > 0
)

gross_loss = abs(sum(
    pnl for pnl in strat.net_trade_pnl if pnl < 0
))

profit_factor = (
    gross_profit / gross_loss
    if gross_loss > 0 else np.nan
)

average_trade_pnl = (
    np.mean(strat.net_trade_pnl)
    if strat.net_trade_pnl else np.nan
)

print("\n========== TRADE STATISTICS ==========")
print(f"Completed Trades: {total_trades}")
print(f"Winning Trades: {winning_trades}")
print(f"Losing Trades: {losing_trades}")
print(f"Win Rate: {win_rate:.2f}%")
print(f"Profit Factor: {profit_factor:.3f}")
print(f"Average Net Trade PnL: ${average_trade_pnl:.2f}"
      if np.isfinite(average_trade_pnl)
      else "Average Net Trade PnL: N/A")

# ==========================================
# 5. Transaction costs
# ==========================================

gross_pnl = sum(strat.gross_trade_pnl)
net_pnl = sum(strat.net_trade_pnl)

print("\n========== TRANSACTION COSTS ==========")
print(f"Commission Paid: ${strat.total_commission:,.2f}")
print(f"Configured Commission: {COMMISSION * 100:.3f}%")
print(f"Configured Slippage: {SLIPPAGE * 100:.3f}%")
print(f"Gross Closed Trade PnL: ${gross_pnl:,.2f}")
print(f"Net Closed Trade PnL: ${net_pnl:,.2f}")

# ==========================================
# 6. Exposure and turnover
# ==========================================

position_sizes = pd.Series(
    strat.position_sizes,
    index=dates
)

exposure = (
    position_sizes.ne(0).mean() * 100
)

buy_notional = sum(
    price * size
    for price, size in zip(
        strat.buy_prices, strat.buy_sizes
    )
)

sell_notional = sum(
    price * size
    for price, size in zip(
        strat.sell_prices, strat.sell_sizes
    )
)

gross_notional = buy_notional + sell_notional

turnover = gross_notional / INITIAL_CAPITAL

print("\n========== PORTFOLIO STATISTICS ==========")
print(f"Exposure: {exposure:.2f}%")
print(f"Buy Notional: ${buy_notional:,.2f}")
print(f"Sell Notional: ${sell_notional:,.2f}")
print(f"Gross Trading Notional: ${gross_notional:,.2f}")
print(f"Turnover: {turnover:.2f}x")

========== PERFORMANCE COMPARISON ==========
                       Fourier Strategy  Buy & Hold
Total Return (%)                117.734      50.211
CAGR (%)                         29.634      14.536
Annual Volatility (%)            38.578      64.461
Sharpe Ratio                      0.761       0.471
Sortino Ratio                     1.164       0.687
Max Drawdown (%)                -29.648     -76.635
Calmar Ratio                      0.865       0.137

========== TRADE STATISTICS ==========
Completed Trades: 40
Winning Trades: 6
Losing Trades: 34
Win Rate: 15.00%
Profit Factor: 1.382
Average Net Trade PnL: $916.25

========== TRANSACTION COSTS ==========
Commission Paid: $9,420.40
Configured Commission: 0.100%
Configured Slippage: 0.050%
Gross Closed Trade PnL: $45,940.50
Net Closed Trade PnL: $36,650.00

========== PORTFOLIO STATISTICS ==========
Exposure: 64.51%
Buy Notional: $4,752,175.84
Sell Notional: $4,668,219.70
Gross Trading Notional: $9,420,395.54
Turnover: 94.20x


