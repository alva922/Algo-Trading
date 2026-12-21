#!/usr/bin/env python
# coding: utf-8
# Fourier-Based BTC Trading in Python: Building and Backtesting a Trend-Following Strategy with Backtrader (2021-2024)

# In[1]:


import os
os.chdir(r'C:\Users\Gebruiker\OneDrive\Documents\CESIUM')    # Set working directory


# In[3]:


import backtrader as bt
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Set matplotlib style for better visualization
get_ipython().run_line_magic('matplotlib', 'inline')
plt.rcParams['figure.figsize'] = (10, 6)

# ==========================================
# Download historical Bitcoin data from EODHD
# ==========================================

API_TOKEN = "64469ca80bd5a1.03505250"
SYMBOL = "BTC-USD.CC"

START_DATE = "2021-01-01"
END_DATE = "2024-01-01"

print(f"Downloading {SYMBOL} data from {START_DATE} to {END_DATE}...")

url = f"https://eodhd.com/api/eod/{SYMBOL}"

params = {
    "from": START_DATE,
    "to": END_DATE,
    "period": "d",
    "fmt": "json",
    "api_token": API_TOKEN,
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = pd.DataFrame(response.json())

if data.empty:
    raise ValueError("No historical data returned by EODHD.")

# ==========================================
# Prepare data for Backtrader
# ==========================================

data["date"] = pd.to_datetime(data["date"])

data = (
    data
    .set_index("date")
    .sort_index()
    .rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
)

# Keep required OHLCV columns
data = data[
    ["Open", "High", "Low", "Close", "Volume"]
].copy()

# Ensure numeric values
data = data.apply(pd.to_numeric, errors="coerce")

# Remove incomplete rows
data = data.dropna()

print("Data downloaded successfully.")
print(data.head())

# ==========================================
# Create Backtrader data feed
# ==========================================

data_feed = bt.feeds.PandasData(dataname=data)


# In[8]:


import backtrader as bt
import numpy as np
import pandas as pd


class FourierStrategy(bt.Strategy):

    params = (
        ('lookback', 30),
        ('num_components', 3),
        ('trend_period', 30),
        ('stop_loss_pct', 0.02),
    )

    def __init__(self):

        # =====================================
        # FOURIER INITIALIZATION
        # =====================================

        self.price_history = []

        self.trend_ma = bt.indicators.SMA(
            self.data.close,
            period=self.params.trend_period
        )

        self.fft_signal = 0
        self.fft_trend = 0

        self.order = None
        self.stop_order = None

        # Pending discretionary exit
        self.pending_exit = False

        # =====================================
        # PORTFOLIO TRACKING
        # =====================================

        self.dates = []
        self.portfolio_values = []
        self.market_prices = []
        self.position_sizes = []

        # =====================================
        # EXECUTED TRADES
        # =====================================

        self.buy_dates = []
        self.buy_prices = []
        self.buy_sizes = []

        self.sell_dates = []
        self.sell_prices = []
        self.sell_sizes = []

        # =====================================
        # TRANSACTION COST TRACKING
        # =====================================

        self.total_commission = 0.0
        self.commissions_per_trade = []

        # =====================================
        # TRADE STATISTICS
        # =====================================

        self.completed_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0

        self.gross_trade_pnl = []
        self.net_trade_pnl = []

    # =========================================
    # DAILY PORTFOLIO TRACKING
    # =========================================

    def record_portfolio(self):

        current_datetime = self.data.datetime.datetime(0)

        self.dates.append(current_datetime)

        self.portfolio_values.append(
            self.broker.getvalue()
        )

        self.market_prices.append(
            float(self.data.close[0])
        )

        self.position_sizes.append(
            float(self.position.size)
        )

    # Record bars before indicators are ready
    def prenext(self):

        self.record_portfolio()

    # =========================================
    # FOURIER ANALYSIS
    # =========================================

    def fourier_analysis(self, prices):

        if len(prices) < self.params.lookback:
            return 0, 0

        x = np.arange(len(prices))

        coeffs = np.polyfit(x, prices, 1)
        trend_line = np.polyval(coeffs, x)

        detrended_prices = prices - trend_line

        fft_values = np.fft.fft(detrended_prices)

        magnitude = np.abs(fft_values)

        temp_magnitude = magnitude.copy()

        if self.params.num_components > 0:
            temp_magnitude[0] = -np.inf

        dominant_indices = np.argsort(
            temp_magnitude
        )[-self.params.num_components:]

        reconstructed_fft_spectrum = np.zeros_like(
            fft_values,
            dtype=complex
        )

        reconstructed_fft_spectrum[dominant_indices] = (
            fft_values[dominant_indices]
        )

        reconstructed_signal = np.real(
            np.fft.ifft(reconstructed_fft_spectrum)
        )

        current_signal = reconstructed_signal[-1]

        signal_trend = (
            reconstructed_signal[-1] -
            reconstructed_signal[-2]
            if len(reconstructed_signal) > 1
            else 0
        )

        return current_signal, signal_trend

    # =========================================
    # SUBMIT DISCRETIONARY EXIT
    # =========================================

    def submit_pending_exit(self):

        if not self.pending_exit:
            return

        if not self.position:
            self.pending_exit = False
            return

        if self.order is not None:
            return

        if self.stop_order is not None:
            return

        self.log(
            'PROTECTIVE STOP CANCELLED - '
            'SUBMITTING MARKET EXIT'
        )

        self.order = self.close()

    # =========================================
    # ORDER EXECUTION MONITORING
    # =========================================

    def notify_order(self, order):

        if order.status in [
            order.Submitted,
            order.Accepted
        ]:
            return

        terminal_statuses = [
            order.Completed,
            order.Canceled,
            order.Rejected,
            order.Margin,
            order.Expired
        ]

        if order.status == order.Completed:

            execution_datetime = bt.num2date(
                order.executed.dt
            )

            execution_price = order.executed.price
            execution_size = abs(order.executed.size)
            commission = order.executed.comm

            # Record actual commission
            self.total_commission += commission
            self.commissions_per_trade.append(commission)

            if order.isbuy():

                self.buy_dates.append(execution_datetime)
                self.buy_prices.append(execution_price)
                self.buy_sizes.append(execution_size)

                self.log(
                    f'BUY EXECUTED, '
                    f'Price: {execution_price:.2f}, '
                    f'Size: {execution_size:.6f}, '
                    f'Commission: {commission:.2f}'
                )

            elif order.issell():

                self.sell_dates.append(execution_datetime)
                self.sell_prices.append(execution_price)
                self.sell_sizes.append(execution_size)

                self.log(
                    f'SELL EXECUTED, '
                    f'Price: {execution_price:.2f}, '
                    f'Size: {execution_size:.6f}, '
                    f'Commission: {commission:.2f}'
                )

            # =================================
            # MAIN ORDER COMPLETED
            # =================================

            if order == self.order:

                # New long position
                if order.isbuy() and self.position.size > 0:

                    stop_price = (
                        execution_price *
                        (1 - self.params.stop_loss_pct)
                    )

                    self.stop_order = self.sell(
                        size=self.position.size,
                        exectype=bt.Order.Stop,
                        price=stop_price
                    )

                    self.log(
                        f'LONG STOP LOSS SET AT: '
                        f'{stop_price:.2f}'
                    )

                # New short position
                elif order.issell() and self.position.size < 0:

                    stop_price = (
                        execution_price *
                        (1 + self.params.stop_loss_pct)
                    )

                    self.stop_order = self.buy(
                        size=abs(self.position.size),
                        exectype=bt.Order.Stop,
                        price=stop_price
                    )

                    self.log(
                        f'SHORT STOP LOSS SET AT: '
                        f'{stop_price:.2f}'
                    )

                # Discretionary exit completed
                elif not self.position:

                    self.pending_exit = False

                    self.log(
                        'DISCRETIONARY EXIT COMPLETED'
                    )

            # =================================
            # PROTECTIVE STOP COMPLETED
            # =================================

            if order == self.stop_order:

                self.stop_order = None
                self.pending_exit = False

                self.log(
                    'PROTECTIVE STOP EXECUTED'
                )

        # =====================================
        # CANCELLED / REJECTED / FAILED ORDERS
        # =====================================

        elif order.status in [
            order.Canceled,
            order.Margin,
            order.Rejected,
            order.Expired
        ]:

            self.log(
                f'ORDER {order.getstatusname()}'
            )

        # =====================================
        # CLEAR TERMINAL ORDER REFERENCES
        # =====================================

        if order.status in terminal_statuses:

            if order == self.order:
                self.order = None

            if order == self.stop_order:
                self.stop_order = None

            # If stop cancellation is confirmed,
            # submit the pending discretionary exit.
            if (
                order.status == order.Canceled
                and self.pending_exit
            ):
                self.submit_pending_exit()

            # Retry a failed discretionary exit
            # on the next available bar.
            if (
                order in [self.order]
                and order.status in [
                    order.Rejected,
                    order.Margin,
                    order.Expired
                ]
            ):
                pass

    # =========================================
    # CLOSED TRADE MONITORING
    # =========================================

    def notify_trade(self, trade):

        if trade.isclosed:

            self.completed_trades += 1

            self.gross_trade_pnl.append(trade.pnl)
            self.net_trade_pnl.append(trade.pnlcomm)

            if trade.pnlcomm > 0:
                self.winning_trades += 1

            elif trade.pnlcomm < 0:
                self.losing_trades += 1

    # =========================================
    # LOGGING
    # =========================================

    def log(self, txt, dt=None):

        dt = dt or self.data.datetime.date(0)

        print(f'{dt.isoformat()}, {txt}')

    # =========================================
    # MAIN STRATEGY
    # =========================================

    def next(self):

        # Record one observation per bar
        self.record_portfolio()

        # Do not submit another order while one is pending
        if self.order is not None:
            return

        # Handle a pending discretionary exit
        if self.pending_exit:
            self.submit_pending_exit()
            return

        # =====================================
        # FOURIER PRICE HISTORY
        # =====================================

        self.price_history.append(
            self.data.close[0]
        )

        if len(self.price_history) > self.params.lookback:

            self.price_history = self.price_history[
                -self.params.lookback:
            ]

        if len(self.price_history) < self.params.lookback:
            return

        # =====================================
        # FOURIER ANALYSIS
        # =====================================

        signal, signal_trend = self.fourier_analysis(
            np.array(self.price_history)
        )

        prev_signal = self.fft_signal

        self.fft_signal = signal
        self.fft_trend = signal_trend

        # =====================================
        # LONG ENTRY / SHORT EXIT
        # =====================================

        if (
            signal_trend > 0
            and prev_signal < 0
            and self.data.close[0] > self.trend_ma[0]
        ):

            if self.position.size < 0:

                self.log(
                    f'CLOSING SHORT POSITION, '
                    f'Price: {self.data.close[0]:.2f}'
                )

                self.pending_exit = True

                if self.stop_order is not None:
                    self.cancel(self.stop_order)
                else:
                    self.submit_pending_exit()

            elif not self.position:

                self.log(
                    f'OPENING LONG POSITION, '
                    f'Price: {self.data.close[0]:.2f}'
                )

                self.order = self.buy()

        # =====================================
        # SHORT ENTRY / LONG EXIT
        # =====================================

        elif (
            signal_trend < 0
            and prev_signal > 0
            and self.data.close[0] < self.trend_ma[0]
        ):

            if self.position.size > 0:

                self.log(
                    f'CLOSING LONG POSITION, '
                    f'Price: {self.data.close[0]:.2f}'
                )

                self.pending_exit = True

                if self.stop_order is not None:
                    self.cancel(self.stop_order)
                else:
                    self.submit_pending_exit()

            elif not self.position:

                self.log(
                    f'OPENING SHORT POSITION, '
                    f'Price: {self.data.close[0]:.2f}'
                )

                self.order = self.sell()


# In[9]:


# Create a Cerebro entity
cerebro = bt.Cerebro()

# Add the strategy
cerebro.addstrategy(FourierStrategy)

# Add the data feed
cerebro.adddata(data_feed)

# Set the sizer: invest 95% of available cash on each trade
cerebro.addsizer(bt.sizers.PercentSizer, percents=50) #95

# Set starting cash
cerebro.broker.setcash(100000.0) # Start with $100,000

# Set commission (e.g., 0.1% per transaction)
cerebro.broker.setcommission(commission=0.001)

# --- Add Analyzers for comprehensive performance evaluation ---
cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='tradeanalyzer')
cerebro.addanalyzer(bt.analyzers.SQN, _name='sqn') # System Quality Number

# Print starting portfolio value
print(f'Starting Portfolio Value: ${cerebro.broker.getvalue():,.2f}')

# Run the backtest
print("Running backtest...")
results = cerebro.run()
print("Backtest finished.")

# Print final portfolio value
final_value = cerebro.broker.getvalue()
print(f'Final Portfolio Value: ${final_value:,.2f}')
print(f'Return: {((final_value / 100000) - 1) * 100:.2f}%') # Calculate and print percentage return

# --- Get and print analysis results ---
strat = results[0]

print("\n--- Strategy Performance Metrics ---")


# Helper function: safely convert analyzer output to float
def safe_float(value):
    try:
        if value is None or str(value).strip().upper() == "N/A":
            return None
        return float(value)
    except (ValueError, TypeError):
        return None


def fmt(value, decimals=2, suffix=""):
    value = safe_float(value)
    return f"{value:.{decimals}f}{suffix}" if value is not None else "N/A"


# 1. Returns Analysis
returns_analysis = strat.analyzers.returns.get_analysis()

total_return = safe_float(returns_analysis.get('rtot'))
annual_return = safe_float(returns_analysis.get('rnorm100'))

print("\n1. Returns Analysis")
print(f"Total Return: {fmt(total_return * 100 if total_return is not None else None, suffix='%')}")
print(f"Annualized Return: {fmt(annual_return, suffix='%')}")


# 2. Sharpe Ratio
sharpe_analysis = strat.analyzers.sharpe.get_analysis()
sharpe_ratio = sharpe_analysis.get('sharperatio')

print("\n2. Risk-Adjusted Return")
print(f"Sharpe Ratio: {fmt(sharpe_ratio)}")


# 3. Drawdown Analysis
drawdown_analysis = strat.analyzers.drawdown.get_analysis()

# Backtrader stores maximum drawdown under max.drawdown
max_drawdown = drawdown_analysis.get('max', {}).get('drawdown')

# Maximum drawdown duration is stored under max.len
max_drawdown_duration = drawdown_analysis.get('max', {}).get('len')

print("\n3. Drawdown Analysis")
print(f"Max Drawdown: {fmt(max_drawdown, suffix='%')}")
print(f"Longest Drawdown Duration: {fmt(max_drawdown_duration, decimals=0)} bars")


# 4. Trade Analysis
trade_analysis = strat.analyzers.tradeanalyzer.get_analysis()

total_trades = trade_analysis.get('total', {}).get('total', 0)
won_trades = trade_analysis.get('won', {}).get('total', 0)
lost_trades = trade_analysis.get('lost', {}).get('total', 0)

total_trades = int(total_trades or 0)
won_trades = int(won_trades or 0)
lost_trades = int(lost_trades or 0)

win_rate = won_trades / total_trades * 100 if total_trades else 0
loss_rate = lost_trades / total_trades * 100 if total_trades else 0

avg_win = trade_analysis.get('won', {}).get('pnl', {}).get('average')
avg_loss = trade_analysis.get('lost', {}).get('pnl', {}).get('average')

avg_win = safe_float(avg_win)
avg_loss = safe_float(avg_loss)

win_loss_ratio = (
    abs(avg_win / avg_loss)
    if avg_win is not None and avg_loss is not None and avg_loss != 0
    else None
)

print("\n4. Trade Analysis")
print(f"Total Trades: {total_trades}")
print(f"Winning Trades: {won_trades} ({win_rate:.2f}%)")
print(f"Losing Trades: {lost_trades} ({loss_rate:.2f}%)")
print(f"Average Win (PnL): {fmt(avg_win)}")
print(f"Average Loss (PnL): {fmt(avg_loss)}")
print(f"Ratio Avg Win/Avg Loss: {fmt(win_loss_ratio)}")


# 5. System Quality Number (SQN)
sqn_analysis = strat.analyzers.sqn.get_analysis()
sqn_value = sqn_analysis.get('sqn')

print("\n5. System Quality")
print(f"System Quality Number (SQN): {fmt(sqn_value)}")


# In[10]:


# ==========================================
# BACKTEST CONFIGURATION
# ==========================================

cerebro = bt.Cerebro()

cerebro.addstrategy(FourierStrategy)

cerebro.adddata(data_feed)

# Position sizing
cerebro.addsizer(
    bt.sizers.PercentSizer,
    percents=95
)

# Initial capital
INITIAL_CAPITAL = 100000.0

cerebro.broker.setcash(INITIAL_CAPITAL)

# Commission: 0.1% per executed transaction
COMMISSION = 0.001

cerebro.broker.setcommission(
    commission=COMMISSION
)

# Optional slippage: 5 basis points (0.05%)
SLIPPAGE = 0.0005

cerebro.broker.set_slippage_perc(
    perc=SLIPPAGE
)

# Analyzers
cerebro.addanalyzer(
    bt.analyzers.SharpeRatio,
    _name='sharpe',
    timeframe=bt.TimeFrame.Days,
    riskfreerate=0.04,
    annualize=True,
    factor=365,
    stddev_sample=True
)
cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='tradeanalyzer')
cerebro.addanalyzer(bt.analyzers.SQN, _name='sqn')

# Run
print("Starting Portfolio Value:", cerebro.broker.getvalue())

results = cerebro.run()

strat = results[0]

print("Final Portfolio Value:", cerebro.broker.getvalue())
print("Total Commission:", strat.total_commission)


# In[11]:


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


# In[12]:


import matplotlib.pyplot as plt

# ==========================================
# Drawdown series
# ==========================================

strategy_dd = (
    equity / equity.cummax() - 1
) * 100

benchmark_dd = (
    buy_hold / buy_hold.cummax() - 1
) * 100

# ==========================================
# Plotting
# ==========================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    3, 1,
    figsize=(16, 13),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 2, 1.3]}
)

fig.suptitle(
    "Fourier Strategy vs Buy-and-Hold",
    fontsize=17,
    fontweight="bold"
)

# ------------------------------------------
# 1. Price and executed trades
# ------------------------------------------

axes[0].plot(
    prices.index,
    prices.values,
    label="Asset Price",
    linewidth=1.3
)

axes[0].scatter(
    pd.to_datetime(strat.buy_dates),
    strat.buy_prices,
    marker="^",
    color="lime",
    s=75,
    label="Buy Executions",
    zorder=5
)

axes[0].scatter(
    pd.to_datetime(strat.sell_dates),
    strat.sell_prices,
    marker="v",
    color="red",
    s=75,
    label="Sell Executions",
    zorder=5
)

axes[0].set_title("Price and Executed Orders")
axes[0].set_ylabel("Price ($)")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.2)

# ------------------------------------------
# 2. Portfolio equity comparison
# ------------------------------------------

axes[1].plot(
    equity.index,
    equity.values,
    label="Fourier Strategy",
    linewidth=1.7
)

axes[1].plot(
    buy_hold.index,
    buy_hold.values,
    label="Buy-and-Hold",
    linestyle="--",
    linewidth=1.5
)

axes[1].axhline(
    INITIAL_CAPITAL,
    linestyle=":",
    alpha=0.6
)

axes[1].set_title("Portfolio Equity Curves")
axes[1].set_ylabel("Portfolio Value ($)")
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.2)

# ------------------------------------------
# 3. Drawdown comparison
# ------------------------------------------

axes[2].plot(
    strategy_dd.index,
    strategy_dd.values,
    label="Fourier Strategy",
    linewidth=1.3
)

axes[2].plot(
    benchmark_dd.index,
    benchmark_dd.values,
    label="Buy-and-Hold",
    linestyle="--",
    linewidth=1.3
)

axes[2].fill_between(
    strategy_dd.index,
    strategy_dd.values,
    0,
    alpha=0.15
)

axes[2].set_title("Drawdown Comparison")
axes[2].set_ylabel("Drawdown (%)")
axes[2].set_xlabel("Date")
axes[2].legend(loc="lower left")
axes[2].grid(alpha=0.2)

plt.tight_layout()
plt.show()


# In[13]:


print("Gross PnL:", sum(strat.gross_trade_pnl))
print("Net PnL:", sum(strat.net_trade_pnl))
print("Commission:", strat.total_commission)

print(
    "Gross - Net:",
    sum(strat.gross_trade_pnl)
    - sum(strat.net_trade_pnl)
)

print(
    "Difference:",
    strat.total_commission -
    (
        sum(strat.gross_trade_pnl)
        - sum(strat.net_trade_pnl)
    )
)


# In[14]:


print("Final position size:", strat.position.size)
print("Final portfolio value:", cerebro.broker.getvalue())
print("Final market price:", strat.market_prices[-1])


# In[15]:


open_position_value = (
    strat.position.size * strat.market_prices[-1]
)

print("Final position size:", strat.position.size)
print("Final market value:", open_position_value)
print("Final portfolio equity:", cerebro.broker.getvalue())

print("Closed trades net PnL:", sum(strat.net_trade_pnl))
print("Portfolio profit:",
      cerebro.broker.getvalue() - INITIAL_CAPITAL)

print("Difference:",
      (cerebro.broker.getvalue() - INITIAL_CAPITAL)
      - sum(strat.net_trade_pnl))


# In[ ]:




