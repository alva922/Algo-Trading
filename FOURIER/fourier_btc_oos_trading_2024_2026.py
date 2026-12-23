

# ============================================================
# FOURIER BTC TRADING STRATEGY
# EODHD Data | Backtrader | Out-of-Sample Evaluation
# ============================================================

# ============================================================
# 1. IMPORTS AND CONFIGURATION
# ============================================================

import backtrader as bt
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime

%matplotlib inline

plt.rcParams["figure.figsize"] = (10, 6)

# ----------------------------
# Market data configuration
# ----------------------------

API_KEY = "64469ca80bd5a1.03505250"

SYMBOL = "BTC-USD.CC"
START_DATE = "2021-01-01"
END_DATE = "2026-12-18"

# ----------------------------
# Backtest configuration
# ----------------------------

OOS_START = datetime.date(2024, 1, 1)
OOS_END = datetime.date(2026, 12, 18)

INITIAL_CAPITAL = 100000.0
POSITION_SIZE = 50

COMMISSION = 0.001
SLIPPAGE = 0.0005

RISK_FREE_RATE = 0.04
TRADING_DAYS = 365

# ----------------------------
# Fourier strategy parameters
# ----------------------------

LOOKBACK = 30
NUM_COMPONENTS = 3
TREND_PERIOD = 30
STOP_LOSS_PCT = 0.02


# ============================================================
# 2. DOWNLOAD AND VALIDATE EODHD DATA
# ============================================================

print(
    f"Downloading {SYMBOL} data from "
    f"{START_DATE} to {END_DATE}..."
)

url = f"https://eodhd.com/api/eod/{SYMBOL}"

api_params = {    "api_token": API_KEY,    "from": START_DATE,    "to": END_DATE,    "period": "d",    "order": "a",    "fmt": "json"}

response = requests.get(    url,    params=api_params,    timeout=60)

response.raise_for_status()

raw_data = response.json()

if not isinstance(raw_data, list) or not raw_data:
    raise ValueError(f"No data returned from EODHD: {raw_data}")

# Prepare OHLCV DataFrame
data = pd.DataFrame(raw_data)

required_columns = [    "date", "open", "high", "low", "close", "volume"]

missing_columns = set(required_columns) - set(data.columns)

if missing_columns:
    raise ValueError(        f"Missing EODHD columns: {missing_columns}"    )

data = data[required_columns].copy()

data["date"] = pd.to_datetime(data["date"])

data.set_index("date", inplace=True)

data.columns = [    "Open", "High", "Low", "Close", "Volume"]

data = data.apply(pd.to_numeric, errors="coerce")

data = (    data.sort_index()    .loc[START_DATE:END_DATE]    .dropna())

# Validate the price series
if data.empty:
    raise ValueError("No valid market data available.")

if not data.index.is_unique:
    raise ValueError("Duplicate market dates detected.")

if not data.index.is_monotonic_increasing:
    raise ValueError("Market data is not chronological.")

assert (data["High"] >= data["Low"]).all()
assert (data["High"] >= data["Open"]).all()
assert (data["High"] >= data["Close"]).all()
assert (data["Low"] <= data["Open"]).all()
assert (data["Low"] <= data["Close"]).all()

# Ensure the OOS end date is enforced
data = data.loc[:pd.Timestamp(OOS_END)].copy()

print("Data downloaded successfully.")
print(data.tail())

print(f"\nTotal observations: {len(data)}")
print(f"First date: {data.index[0].date()}")
print(f"Last date: {data.index[-1].date()}")

# Create Backtrader data feed once
data_feed = bt.feeds.PandasData(    dataname=data)


# ============================================================
# 3. FOURIER STRATEGY CLASS
# ============================================================

class FourierStrategy(bt.Strategy):

    params = (        ("lookback", LOOKBACK),        ("num_components", NUM_COMPONENTS),        ("trend_period", TREND_PERIOD),        ("stop_loss_pct", STOP_LOSS_PCT),        ("oos_start", OOS_START),    )

    def __init__(self):

        # ----------------------------
        # Fourier initialization
        # ----------------------------

        self.price_history = []

        self.trend_ma = bt.indicators.SMA(            self.data.close,            period=self.params.trend_period        )

        self.fft_signal = 0.0
        self.fft_trend = 0.0

        # ----------------------------
        # Order management
        # ----------------------------

        self.order = None
        self.stop_order = None
        self.pending_exit = False

        # ----------------------------
        # OOS portfolio tracking
        # ----------------------------

        self.dates = []
        self.portfolio_values = []
        self.market_prices = []
        self.position_sizes = []

        # ----------------------------
        # OOS executed orders
        # ----------------------------

        self.buy_dates = []
        self.buy_prices = []
        self.buy_sizes = []

        self.sell_dates = []
        self.sell_prices = []
        self.sell_sizes = []

        # ----------------------------
        # Transaction cost tracking
        # ----------------------------

        self.total_commission = 0.0
        self.commissions_per_trade = []

        self.buy_notional = 0.0
        self.sell_notional = 0.0

        # ----------------------------
        # Closed OOS trade statistics
        # ----------------------------

        self.completed_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0

        self.gross_trade_pnl = []
        self.net_trade_pnl = []

    # --------------------------------------------------------
    # OOS date check
    # --------------------------------------------------------

    def is_oos(self):

        return (            self.data.datetime.date(0)            >= self.params.oos_start        )

    # --------------------------------------------------------
    # Record daily portfolio data
    # --------------------------------------------------------

    def record_portfolio(self):

        if not self.is_oos():
            return

        self.dates.append(            self.data.datetime.datetime(0)        )

        self.portfolio_values.append(            self.broker.getvalue()        )

        self.market_prices.append(            float(self.data.close[0])        )

        self.position_sizes.append(            float(self.position.size)        )

    # --------------------------------------------------------
    # Update rolling Fourier signal
    # --------------------------------------------------------

    def update_fourier_state(self):

        prev_signal = self.fft_signal

        self.price_history.append(            float(self.data.close[0])        )

        self.price_history = (            self.price_history[-self.params.lookback:]        )

        if len(self.price_history) < self.params.lookback:

            return prev_signal, 0.0, 0.0

        signal, signal_trend = self.fourier_analysis(            np.array(self.price_history)        )

        self.fft_signal = signal
        self.fft_trend = signal_trend

        return prev_signal, signal, signal_trend

    # --------------------------------------------------------
    # Fourier decomposition
    # --------------------------------------------------------

    def fourier_analysis(self, prices):

        if len(prices) < self.params.lookback:
            return 0.0, 0.0

        x = np.arange(len(prices))

        # Linear detrending
        coeffs = np.polyfit(x, prices, 1)

        trend_line = np.polyval(            coeffs, x        )

        detrended_prices = (            prices - trend_line        )

        # FFT decomposition
        fft_values = np.fft.fft(            detrended_prices        )

        magnitude = np.abs(            fft_values        )

        temp_magnitude = magnitude.copy()

        # Exclude zero-frequency component
        if self.params.num_components > 0:
            temp_magnitude[0] = -np.inf

        dominant_indices = np.argsort(            temp_magnitude        )[-self.params.num_components:]

        # Reconstruct selected components
        reconstructed_spectrum = np.zeros_like(            fft_values,            dtype=complex        )

        reconstructed_spectrum[            dominant_indices        ] = fft_values[            dominant_indices        ]

        reconstructed_signal = np.real(            np.fft.ifft(                reconstructed_spectrum            )        )

        current_signal = (            reconstructed_signal[-1]        )

        signal_trend = (            reconstructed_signal[-1]            - reconstructed_signal[-2]        )

        return current_signal, signal_trend

    # --------------------------------------------------------
    # Submit discretionary exit after stop cancellation
    # --------------------------------------------------------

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

        self.log(            "PROTECTIVE STOP CANCELLED - "            "SUBMITTING MARKET EXIT"        )

        self.order = self.close()

    # --------------------------------------------------------
    # Order execution monitoring
    # --------------------------------------------------------

    def notify_order(self, order):

        if order.status in [
            order.Submitted,
            order.Accepted
        ]:
            return

        is_main_order = (            order == self.order        )

        is_stop_order = (            order == self.stop_order        )

        terminal_statuses = [            order.Completed,            order.Canceled,            order.Rejected,            order.Margin,            order.Expired        ]

        # ----------------------------
        # Completed execution
        # ----------------------------

        if order.status == order.Completed:

            execution_datetime = bt.num2date(                order.executed.dt            )

            execution_date = (                execution_datetime.date()            )

            execution_price = float(                order.executed.price            )

            execution_size = abs(                float(order.executed.size)            )

            commission = float(                order.executed.comm            )

            execution_notional = (                execution_price * execution_size            )

            # Record OOS executions only
            if execution_date >= self.params.oos_start:

                self.total_commission += commission

                self.commissions_per_trade.append(                    commission                )

                if order.isbuy():

                    self.buy_dates.append(                        execution_datetime                    )

                    self.buy_prices.append(                        execution_price                    )

                    self.buy_sizes.append(                        execution_size                    )

                    self.buy_notional += (                        execution_notional                    )

                    self.log(
                        f"BUY EXECUTED, "                        f"Price: {execution_price:.2f}, "                        f"Size: {execution_size:.6f}, "                        f"Notional: {execution_notional:.2f}, "                        f"Commission: {commission:.2f}"                    )

                elif order.issell():

                    self.sell_dates.append(                        execution_datetime                    )

                    self.sell_prices.append(                        execution_price                    )

                    self.sell_sizes.append(                        execution_size                    )

                    self.sell_notional += (                        execution_notional                    )

                    self.log(                        f"SELL EXECUTED, "                        f"Price: {execution_price:.2f}, "                        f"Size: {execution_size:.6f}, "                        f"Notional: {execution_notional:.2f}, "                        f"Commission: {commission:.2f}"                    )

            # ----------------------------
            # Main order completed
            # ----------------------------

            if is_main_order:

                # New long position
                if (
                    order.isbuy()
                    and self.position.size > 0
                ):

                    stop_price = (                        execution_price                        * (1 - self.params.stop_loss_pct)                    )

                    self.stop_order = self.sell(                        size=self.position.size,                        exectype=bt.Order.Stop,                        price=stop_price                    )

                    self.log(
                        f"LONG STOP LOSS SET AT: "
                        f"{stop_price:.2f}"                    )

                # New short position
                elif (
                    order.issell()
                    and self.position.size < 0
                ):

                    stop_price = (                        execution_price                        * (1 + self.params.stop_loss_pct)                    )

                    self.stop_order = self.buy(                        size=abs(self.position.size),                        exectype=bt.Order.Stop,                        price=stop_price                    )

                    self.log(                        f"SHORT STOP LOSS SET AT: "                        f"{stop_price:.2f}"                    )

                # Discretionary exit completed
                elif not self.position:

                    self.pending_exit = False

                    self.log(                        "DISCRETIONARY EXIT COMPLETED"                    )

            # ----------------------------
            # Protective stop completed
            # ----------------------------

            if is_stop_order:

                self.stop_order = None
                self.pending_exit = False

                self.log(                    "PROTECTIVE STOP EXECUTED"                )

        # ----------------------------
        # Failed or cancelled orders
        # ----------------------------

        elif order.status in [            order.Canceled,            order.Margin,            order.Rejected,            order.Expired        ]:

            self.log(
                f"ORDER {ordr.getstatusname()}"            )

        # ----------------------------
        # Clear terminal references
        # ----------------------------

        if order.status in terminal_statuses:

            if is_main_order:
                self.order = None

            if is_stop_order:
                self.stop_order = None

            # Retry exit after stop cancellation
            if (                is_stop_order                and order.status == order.Canceled                and self.pending_exit            ):

                self.submit_pending_exit()

            # Failed discretionary exit remains pending
            if (
                is_main_order
                and order.status in [                    order.Rejected,                    order.Margin,                    order.Expired                ]
                and self.pending_exit            ):

                self.log(                    "DISCRETIONARY EXIT FAILED - "                    "WILL RETRY"                )

    # --------------------------------------------------------
    # Closed trade monitoring
    # --------------------------------------------------------

    def notify_trade(self, trade):

        if not trade.isclosed:
            return

        closing_datetime = bt.num2date(            trade.dtclose        )

        if (            closing_datetime.date()            < self.params.oos_start        ):
            return

        gross_pnl = float(            trade.pnl        )

        net_pnl = float(            trade.pnlcomm        )

        self.completed_trades += 1

        self.gross_trade_pnl.append(            gross_pnl        )

        self.net_trade_pnl.append(            net_pnl        )

        if net_pnl > 0:
            self.winning_trades += 1

        elif net_pnl < 0:
            self.losing_trades += 1

        self.log(            f"TRADE CLOSED, "            f"Gross PnL: {gross_pnl:.2f}, "            f"Net PnL: {net_pnl:.2f}"        )

    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------

    def log(self, txt, dt=None):

        dt = dt or self.data.datetime.date(0)

        print(            f"{dt.isoformat()}, {txt}"        )

    # --------------------------------------------------------
    # Main trading logic
    # --------------------------------------------------------

    def next(self):

        # Record OOS portfolio observations
        self.record_portfolio()

        # Update Fourier history on every bar
        prev_signal, signal, signal_trend = (
            self.update_fourier_state()        )

        # Warm-up period
        if not self.is_oos():
            return

        # Wait for sufficient Fourier history
        if len(self.price_history) < self.params.lookback:
            return

        # ----------------------------
        # Order management
        # ----------------------------

        if self.order is not None:
            return

        if self.pending_exit:

            self.submit_pending_exit()
            return

        # ----------------------------
        # Bullish signal
        # ----------------------------

        if (
            signal_trend > 0
            and prev_signal < 0
            and self.data.close[0] > self.trend_ma[0]
        ):

            if self.position.size < 0:

                self.log(                    f"CLOSING SHORT POSITION, "                    f"Price: {self.data.close[0]:.2f}"                )

                self.pending_exit = True

                if self.stop_order is not None:
                    self.cancel(self.stop_order)

                else:
                    self.submit_pending_exit()

            elif not self.position:

                self.log(                    f"OPENING LONG POSITION, "                    f"Price: {self.data.close[0]:.2f}"                )

                self.order = self.buy()

        # ----------------------------
        # Bearish signal
        # ----------------------------

        elif (
            signal_trend < 0
            and prev_signal > 0
            and self.data.close[0] < self.trend_ma[0]
        ):

            if self.position.size > 0:

                self.log(                    f"CLOSING LONG POSITION, "                    f"Price: {self.data.close[0]:.2f}"                )

                self.pending_exit = True

                if self.stop_order is not None:
                    self.cancel(self.stop_order)

                else:
                    self.submit_pending_exit()

            elif not self.position:

                self.log(                    f"OPENING SHORT POSITION, "                    f"Price: {self.data.close[0]:.2f}"                )

                self.order = self.sell()


# ============================================================
# 4. CEREBRO SETUP AND BACKTEST EXECUTION
# ============================================================

cerebro = bt.Cerebro()

cerebro.addstrategy(    FourierStrategy,    oos_start=OOS_START)

cerebro.adddata(    data_feed)

# Position sizing
cerebro.addsizer(    bt.sizers.PercentSizer,    percents=POSITION_SIZE)

# Starting capital
cerebro.broker.setcash(    INITIAL_CAPITAL)

# Commission
cerebro.broker.setcommission(    commission=COMMISSION)

# Slippage
cerebro.broker.set_slippage_perc(    perc=SLIPPAGE)

# Trade analyzer
cerebro.addanalyzer(    bt.analyzers.TradeAnalyzer,    _name="tradeanalyzer")

# System Quality Number
cerebro.addanalyzer(    bt.analyzers.SQN,    _name="sqn")

print(    f"\nStarting Portfolio Value: "    f"${INITIAL_CAPITAL:,.2f}")

print("\nRunning OOS backtest...")

# Run exactly once
results = cerebro.run()

strat = results[0]

final_value = cerebro.broker.getvalue()

print("Backtest finished.")

print(    f"\nFinal Portfolio Value: "    f"${final_value:,.2f}")

print(    f"Portfolio Return: "    f"{(final_value / INITIAL_CAPITAL - 1) * 100:.2f}%")


# ============================================================
# 5. OOS DATA PREPARATION AND PERFORMANCE ANALYSIS
# ============================================================

dates = pd.to_datetime(    strat.dates)

if not (    len(dates)    == len(strat.portfolio_values)    == len(strat.market_prices)    == len(strat.position_sizes)):
    raise ValueError(        "Portfolio tracking arrays have different lengths."    )

oos_data = pd.DataFrame(
    {
        "equity": strat.portfolio_values,        "price": strat.market_prices,        "position_size": strat.position_sizes    },
    index=dates
)

# Restrict to exact OOS dates
oos_data = oos_data.loc[    (oos_data.index >= pd.Timestamp(OOS_START))
    &    (oos_data.index <= pd.Timestamp(OOS_END))]

oos_data = (
    oos_data.sort_index()
    .loc[        lambda df:        ~df.index.duplicated(keep="last")    ]    .dropna())

if oos_data.empty:
    raise ValueError(        "No observations found in the OOS period."    )

equity = oos_data["equity"].rename(    "Fourier Strategy")

prices = oos_data["price"].rename(    "Asset Price")

position_sizes = oos_data["position_size"]

print("\n========== OOS EVALUATION PERIOD ==========")

print(    f"Start Date: {equity.index[0].date()}")

print(    f"End Date: {equity.index[-1].date()}")

print(    f"Observations: {len(equity)}")

print(    f"Initial Equity: ${equity.iloc[0]:,.2f}")

print(    f"Final Equity: ${equity.iloc[-1]:,.2f}")

if not np.isclose(
    equity.iloc[0],
    INITIAL_CAPITAL,
    atol=1.0
):

    print(        "WARNING: First recorded OOS equity "
        "differs from starting capital."    )


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def safe_float(value):

    try:

        if (
            value is None
            or str(value).strip().upper() == "N/A"
        ):
            return None

        return float(value)

    except (ValueError, TypeError):

        return None


def fmt(value, decimals=2, suffix=""):

    value = safe_float(value)

    if value is None or not np.isfinite(value):
        return "N/A"

    return f"{value:.{decimals}f}{suffix}"


# ------------------------------------------------------------
# Performance metric calculation
# ------------------------------------------------------------

def calculate_metrics(equity_curve):

    equity_curve = equity_curve.dropna()

    daily_returns = (        equity_curve.pct_change().dropna()    )

    years = (        equity_curve.index[-1]        - equity_curve.index[0]    ).days / 365.25

    total_return = (        equity_curve.iloc[-1]        / INITIAL_CAPITAL - 1    )

    cagr = (        (            equity_curve.iloc[-1]            / INITIAL_CAPITAL        ) ** (1 / years) - 1
        if years > 0
        else np.nan    )

    daily_rf = (        RISK_FREE_RATE / TRADING_DAYS    )

    excess_returns = (        daily_returns - daily_rf    )

    daily_volatility = (        daily_returns.std(ddof=1)    )

    volatility = (        daily_volatility        * np.sqrt(TRADING_DAYS)        if len(daily_returns) > 1        else np.nan    )

    sharpe = (        excess_returns.mean()        / daily_volatility        * np.sqrt(TRADING_DAYS)        if len(daily_returns) > 1        and daily_volatility > 0        else np.nan    )

    downside_returns = np.minimum(        excess_returns.values,        0    )

    downside_deviation = (        np.sqrt(            np.mean(                downside_returns ** 2            )        )
        * np.sqrt(TRADING_DAYS)        if len(downside_returns) > 0        else np.nan    )

    sortino = (        excess_returns.mean()        * TRADING_DAYS        / downside_deviation        if downside_deviation > 0        else np.nan    )

    drawdown = (        equity_curve        / equity_curve.cummax() - 1    )

    max_drawdown = drawdown.min()

    calmar = (        cagr / abs(max_drawdown)        if max_drawdown < 0        else np.nan    )

    return {        "Total Return (%)": total_return * 100,        "CAGR (%)": cagr * 100,        "Annual Volatility (%)": volatility * 100,        "Sharpe Ratio": sharpe,        "Sortino Ratio": sortino,        "Max Drawdown (%)": max_drawdown * 100,        "Calmar Ratio": calmar    }


# ------------------------------------------------------------
# Buy-and-hold benchmark
# ------------------------------------------------------------

benchmark_initial_value = (    INITIAL_CAPITAL * (1 - COMMISSION))

buy_hold = (    benchmark_initial_value    * prices / prices.iloc[0]).rename(    "Buy & Hold")

# ------------------------------------------------------------
# Performance comparison
# ------------------------------------------------------------

strategy_metrics = calculate_metrics(    equity)

benchmark_metrics = calculate_metrics(    buy_hold)

comparison = pd.DataFrame(    {        "Fourier Strategy": strategy_metrics,        "Buy & Hold": benchmark_metrics    })

print(    "\n========== OOS PERFORMANCE COMPARISON ==========")

print(    comparison.round(3).to_string())


# ============================================================
# 6. TRADE STATISTICS AND TRANSACTION COSTS
# ============================================================

trade_analysis = (    strat.analyzers.tradeanalyzer.get_analysis())

total_trades = (    strat.completed_trades)

winning_trades = (    strat.winning_trades)

losing_trades = (    strat.losing_trades)

win_rate = (    winning_trades / total_trades * 100    if total_trades > 0    else 0)

loss_rate = (    losing_trades / total_trades * 100    if total_trades > 0    else 0)

gross_profit = sum(    pnl for pnl in strat.net_trade_pnl    if pnl > 0)

gross_loss = abs(    sum(        pnl for pnl in strat.net_trade_pnl        if pnl < 0    ))

profit_factor = (    gross_profit / gross_loss    if gross_loss > 0    else np.nan)

average_net_trade_pnl = (    np.mean(strat.net_trade_pnl)    if strat.net_trade_pnl    else np.nan)

gross_closed_pnl = sum(    strat.gross_trade_pnl)

net_closed_pnl = sum(    strat.net_trade_pnl)

print("\n========== OOS TRADE STATISTICS ==========")

print(
    f"Completed Trades: {total_trades}"
)

print(    f"Winning Trades: {winning_trades}")

print(    f"Losing Trades: {losing_trades}")

print(    f"Win Rate: {win_rate:.2f}%")

print(    f"Loss Rate: {loss_rate:.2f}%")

print(    f"Profit Factor: {fmt(profit_factor, decimals=3)}")

print(
    f"Average Net Trade PnL: "
    f"${fmt(average_net_trade_pnl)}"
)

print("\n========== TRANSACTION COSTS ==========")

print(    f"Total OOS Commission: "    f"${strat.total_commission:,.2f}")

print(    f"Configured Commission: "    f"{COMMISSION * 100:.3f}%")

print(    f"Configured Slippage: "    f"{SLIPPAGE * 100:.3f}%")

print(    f"Gross Closed Trade PnL: "    f"${gross_closed_pnl:,.2f}")

print(    f"Net Closed Trade PnL: "    f"${net_closed_pnl:,.2f}")

print(    f"Gross - Net PnL Difference: "    f"${gross_closed_pnl - net_closed_pnl:,.2f}")


# ------------------------------------------------------------
# Exposure and turnover
# ------------------------------------------------------------

exposure = (    position_sizes.ne(0).mean() * 100)

gross_trading_notional = (    strat.buy_notional    + strat.sell_notional)

turnover = (    gross_trading_notional    / INITIAL_CAPITAL)

print("\n========== OOS PORTFOLIO STATISTICS ==========")

print(    f"Time in Market: {exposure:.2f}%")

print(    f"Buy Notional: ${strat.buy_notional:,.2f}")

print(    f"Sell Notional: ${strat.sell_notional:,.2f}")

print(    f"Gross Trading Notional: "    f"${gross_trading_notional:,.2f}")

print(    f"Turnover / Initial Capital: "    f"{turnover:.2f}x")

print(    f"Final Position Size: "    f"{strat.position.size}")

print(    f"Final Portfolio Value: "    f"${cerebro.broker.getvalue():,.2f}")

print(    f"Final Market Price: "    f"${strat.market_prices[-1]:,.2f}")


# ============================================================
# 7. PNL RECONCILIATION
# ============================================================

portfolio_profit = (    cerebro.broker.getvalue()    - INITIAL_CAPITAL)

reconciliation_difference = (    portfolio_profit    - net_closed_pnl)

print("\n========== PNL RECONCILIATION ==========")

print(    f"Closed Trades Net PnL: "    f"${net_closed_pnl:,.2f}")

print(    f"Portfolio Profit: "    f"${portfolio_profit:,.2f}")

print(    f"Difference: "    f"${reconciliation_difference:,.2f}")

print(    "Difference may include unrealized PnL "    "and costs on the final open position.")


# ============================================================
# 8. OOS VISUALIZATION
# ============================================================

# Align price, strategy equity, and benchmark
plot_data = pd.concat(    [        prices,        equity,        buy_hold    ],    axis=1).dropna()

oos_prices = plot_data["Asset Price"]
oos_equity = plot_data["Fourier Strategy"]
oos_buy_hold = plot_data["Buy & Hold"]

# ----------------------------
# Drawdown calculation
# ----------------------------

strategy_dd = (    oos_equity    / oos_equity.cummax() - 1) * 100

benchmark_dd = (    oos_buy_hold    / oos_buy_hold.cummax() - 1) * 100

# ----------------------------
# Executed trade markers
# ----------------------------

def get_oos_trades(date_attribute, price_attribute):

    trade_dates = pd.to_datetime(        getattr(strat, date_attribute)    )

    trade_prices = getattr(        strat, price_attribute    )

    trades = pd.Series(        trade_prices,        index=trade_dates    )

    return trades.loc[        (trades.index >= pd.Timestamp(OOS_START))        &        (trades.index <= pd.Timestamp(OOS_END))    ]


buy_trades = get_oos_trades(    "buy_dates",    "buy_prices")

sell_trades = get_oos_trades(    "sell_dates",    "sell_prices")

# ----------------------------
# Plot setup
# ----------------------------

plt.style.use("dark_background")

fig, axes = plt.subplots(    3, 1,    figsize=(16, 13),    sharex=True,    gridspec_kw={        "height_ratios": [2, 2, 1.3]    })

fig.suptitle(    "Fourier Strategy vs Buy-and-Hold | OOS Evaluation",    fontsize=17,    fontweight="bold")

# ----------------------------
# Panel 1: Asset price
# ----------------------------

axes[0].plot(    oos_prices.index,    oos_prices.values,    label="Asset Price",    linewidth=1.3)

if not buy_trades.empty:

    axes[0].scatter(        buy_trades.index,        buy_trades.values,        marker="^",        color="lime",        s=65,        label="Buy Executions",        zorder=5    )

if not sell_trades.empty:

    axes[0].scatter(        sell_trades.index,        sell_trades.values,        marker="v",        color="red",        s=65,        label="Sell Executions",        zorder=5    )

axes[0].set_title(    "Asset Price and Executed Orders")

axes[0].set_ylabel(    "Price ($)")

axes[0].legend(    loc="upper left")

axes[0].grid(    alpha=0.2)

# ----------------------------
# Panel 2: Equity curves
# ----------------------------

axes[1].plot(    oos_equity.index,    oos_equity.values,    label="Fourier Strategy",    linewidth=1.7)

axes[1].plot(    oos_buy_hold.index,    oos_buy_hold.values,    label="Buy-and-Hold",    linestyle="--",    linewidth=1.5)

axes[1].axhline(    INITIAL_CAPITAL,    linestyle=":",    alpha=0.6,    label="Initial Capital")

axes[1].set_title(    "OOS Portfolio Equity Curves")

axes[1].set_ylabel(    "Portfolio Value ($)")

axes[1].legend(    loc="upper left")

axes[1].grid(    alpha=0.2)

# ----------------------------
# Panel 3: Drawdown
# ----------------------------

axes[2].plot(    strategy_dd.index,    strategy_dd.values,    label="Fourier Strategy",    linewidth=1.3)

axes[2].plot(    benchmark_dd.index,    benchmark_dd.values,    label="Buy-and-Hold",    linestyle="--",    linewidth=1.3)

axes[2].fill_between(    strategy_dd.index,    strategy_dd.values,    0,    alpha=0.15)

axes[2].set_title(    "OOS Drawdown Comparison")

axes[2].set_ylabel(    "Drawdown (%)")

axes[2].set_xlabel(    "Date")

axes[2].legend(    loc="lower left")

axes[2].grid(    alpha=0.2)

# ----------------------------
# Final formatting
# ----------------------------

for ax in axes:

    ax.margins(        x=0.01    )

plt.tight_layout()

plt.show()

###############################################################
Downloading BTC-USD.CC data from 2021-01-01 to 2026-12-18...

Data downloaded successfully.
                    Open          High           Low         Close  \
date                                                                 
2026-12-14  47585.773438  47986.390625  45074.222656  45696.640625   
2026-12-15  45696.640625  46050.722656  43646.750000  44234.394531   
2026-12-16  44234.394531  45168.179688  42477.925781  43988.539062   
2026-12-17  43988.539062  46440.792969  43819.277344  44772.535156   
2026-12-18  44772.535156  46154.246094  43817.820312  45702.828125   

                 Volume  
date                     
2026-12-14  23520812036  
2026-12-15  35786480502  
2026-12-16  30463607148  
2026-12-17  28522569278  
2026-12-18  25807616962  

Total observations: 2178
First date: 2021-01-01
Last date: 2026-12-18

Starting Portfolio Value: $100,000.00

Running OOS backtest...
2024-01-02, OPENING LONG POSITION, Price: 44957.97
2024-01-03, BUY EXECUTED, Price: 44984.08, Size: 1.112150, Notional: 50029.04, Commission: 50.03
2024-01-03, LONG STOP LOSS SET AT: 44084.40
2024-01-04, SELL EXECUTED, Price: 42834.39, Size: 1.112150, Notional: 47638.26, Commission: 47.64
2024-01-04, PROTECTIVE STOP EXECUTED
2024-01-04, TRADE CLOSED, Gross PnL: -2390.79, Net PnL: -2488.45
2024-01-12, OPENING SHORT POSITION, Price: 42853.17
2024-01-13, SELL EXECUTED, Price: 42778.05, Size: 1.137740, Notional: 48670.31, Commission: 48.67
2024-01-13, SHORT STOP LOSS SET AT: 43633.61
2024-01-29, CLOSING SHORT POSITION, Price: 43288.25
2024-01-30, ORDER Canceled
2024-01-30, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2024-01-31, BUY EXECUTED, Price: 42967.72, Size: 1.137740, Notional: 48886.11, Commission: 48.89
2024-01-31, DISCRETIONARY EXIT COMPLETED
2024-01-31, TRADE CLOSED, Gross PnL: -215.80, Net PnL: -313.36
2024-01-31, OPENING SHORT POSITION, Price: 42582.61
2024-02-01, SELL EXECUTED, Price: 42548.48, Size: 1.141290, Notional: 48560.14, Commission: 48.56
2024-02-01, SHORT STOP LOSS SET AT: 43399.45
2024-02-02, BUY EXECUTED, Price: 43421.15, Size: 1.141290, Notional: 49556.11, Commission: 49.56
2024-02-02, PROTECTIVE STOP EXECUTED
2024-02-02, TRADE CLOSED, Gross PnL: -995.97, Net PnL: -1094.08
2024-02-22, OPENING LONG POSITION, Price: 51304.97
2024-02-23, BUY EXECUTED, Price: 51309.55, Size: 0.936596, Notional: 48056.33, Commission: 48.06
2024-02-23, LONG STOP LOSS SET AT: 50283.36
2024-04-12, CLOSING LONG POSITION, Price: 67195.86
2024-04-13, ORDER Canceled
2024-04-13, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2024-04-14, SELL EXECUTED, Price: 63804.31, Size: 0.936596, Notional: 59758.89, Commission: 59.76
2024-04-14, DISCRETIONARY EXIT COMPLETED
2024-04-14, TRADE CLOSED, Gross PnL: 11702.55, Net PnL: 11594.74
2024-04-24, OPENING SHORT POSITION, Price: 64276.90
2024-04-25, SELL EXECUTED, Price: 64242.88, Size: 0.837773, Notional: 53820.92, Commission: 53.82
2024-04-25, SHORT STOP LOSS SET AT: 65527.74
2024-05-15, BUY EXECUTED, Price: 65560.51, Size: 0.837773, Notional: 54924.79, Commission: 54.92
2024-05-15, PROTECTIVE STOP EXECUTED
2024-05-15, TRADE CLOSED, Gross PnL: -1103.87, Net PnL: -1212.61
2024-05-29, OPENING LONG POSITION, Price: 67578.09
2024-05-30, BUY EXECUTED, Price: 67609.88, Size: 0.787875, Notional: 53268.15, Commission: 53.27
2024-05-30, LONG STOP LOSS SET AT: 66257.68
2024-06-03, SELL EXECUTED, Price: 66252.03, Size: 0.787875, Notional: 52198.34, Commission: 52.20
2024-06-03, PROTECTIVE STOP EXECUTED
2024-06-03, TRADE CLOSED, Gross PnL: -1069.82, Net PnL: -1175.28
2024-07-02, OPENING SHORT POSITION, Price: 62029.02
2024-07-03, SELL EXECUTED, Price: 62003.31, Size: 0.848885, Notional: 52633.65, Commission: 52.63
2024-07-03, SHORT STOP LOSS SET AT: 63243.38
2024-07-15, BUY EXECUTED, Price: 63275.00, Size: 0.848885, Notional: 53713.17, Commission: 53.71
2024-07-15, PROTECTIVE STOP EXECUTED
2024-07-15, TRADE CLOSED, Gross PnL: -1079.52, Net PnL: -1185.86
2024-08-01, OPENING LONG POSITION, Price: 65357.50
2024-08-02, BUY EXECUTED, Price: 65386.18, Size: 0.796581, Notional: 52085.38, Commission: 52.09
2024-08-02, LONG STOP LOSS SET AT: 64078.45
2024-08-03, SELL EXECUTED, Price: 61384.10, Size: 0.796581, Notional: 48897.41, Commission: 48.90
2024-08-03, PROTECTIVE STOP EXECUTED
2024-08-03, TRADE CLOSED, Gross PnL: -3187.98, Net PnL: -3288.96
2024-08-15, OPENING SHORT POSITION, Price: 57560.10
2024-08-16, SELL EXECUTED, Price: 57531.49, Size: 0.875920, Notional: 50393.01, Commission: 50.39
2024-08-16, SHORT STOP LOSS SET AT: 58682.12
2024-08-17, BUY EXECUTED, Price: 58922.98, Size: 0.875920, Notional: 51611.84, Commission: 51.61
2024-08-17, PROTECTIVE STOP EXECUTED
2024-08-17, TRADE CLOSED, Gross PnL: -1218.83, Net PnL: -1320.83
2024-08-17, OPENING SHORT POSITION, Price: 59478.97
2024-08-18, SELL EXECUTED, Price: 59438.40, Size: 0.836559, Notional: 49723.70, Commission: 49.72
2024-08-18, SHORT STOP LOSS SET AT: 60627.17
2024-08-20, BUY EXECUTED, Price: 60657.48, Size: 0.836559, Notional: 50743.54, Commission: 50.74
2024-08-20, PROTECTIVE STOP EXECUTED
2024-08-20, TRADE CLOSED, Gross PnL: -1019.83, Net PnL: -1120.30
2024-08-28, OPENING SHORT POSITION, Price: 59027.63
2024-08-29, SELL EXECUTED, Price: 58997.95, Size: 0.833466, Notional: 49172.76, Commission: 49.17
2024-08-29, SHORT STOP LOSS SET AT: 60177.91
2024-09-13, BUY EXECUTED, Price: 60208.00, Size: 0.833466, Notional: 50181.30, Commission: 50.18
2024-09-13, PROTECTIVE STOP EXECUTED
2024-09-13, TRADE CLOSED, Gross PnL: -1008.53, Net PnL: -1107.89
2024-09-13, OPENING LONG POSITION, Price: 60571.30
2024-09-14, BUY EXECUTED, Price: 60599.40, Size: 0.803079, Notional: 48666.12, Commission: 48.67
2024-09-14, LONG STOP LOSS SET AT: 59387.41
2024-09-15, SELL EXECUTED, Price: 59357.72, Size: 0.803079, Notional: 47668.95, Commission: 47.67
2024-09-15, PROTECTIVE STOP EXECUTED
2024-09-15, TRADE CLOSED, Gross PnL: -997.17, Net PnL: -1093.50
2024-09-16, OPENING SHORT POSITION, Price: 58192.51
2024-09-17, SELL EXECUTED, Price: 58163.41, Size: 0.826512, Notional: 48072.75, Commission: 48.07
2024-09-17, SHORT STOP LOSS SET AT: 59326.68
2024-09-18, BUY EXECUTED, Price: 60339.16, Size: 0.826512, Notional: 49871.03, Commission: 49.87
2024-09-18, PROTECTIVE STOP EXECUTED
2024-09-18, TRADE CLOSED, Gross PnL: -1798.28, Net PnL: -1896.22
2024-10-02, OPENING LONG POSITION, Price: 60632.79
2024-10-03, BUY EXECUTED, Price: 60662.80, Size: 0.777610, Notional: 47172.03, Commission: 47.17
2024-10-03, LONG STOP LOSS SET AT: 59449.55
2024-10-10, SELL EXECUTED, Price: 59419.82, Size: 0.777610, Notional: 46205.47, Commission: 46.21
2024-10-10, PROTECTIVE STOP EXECUTED
2024-10-10, TRADE CLOSED, Gross PnL: -966.55, Net PnL: -1059.93
2024-10-11, OPENING LONG POSITION, Price: 62445.09
2024-10-12, BUY EXECUTED, Price: 62475.84, Size: 0.746555, Notional: 46641.68, Commission: 46.64
2024-10-12, LONG STOP LOSS SET AT: 61226.32
2025-01-07, CLOSING LONG POSITION, Price: 96922.71
2025-01-08, ORDER Canceled
2025-01-08, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2025-01-09, SELL EXECUTED, Price: 94995.97, Size: 0.746555, Notional: 70919.76, Commission: 70.92
2025-01-09, DISCRETIONARY EXIT COMPLETED
2025-01-09, TRADE CLOSED, Gross PnL: 24278.08, Net PnL: 24160.52
2025-01-29, OPENING LONG POSITION, Price: 103703.21
2025-01-30, BUY EXECUTED, Price: 103761.19, Size: 0.566029, Notional: 58731.80, Commission: 58.73
2025-01-30, LONG STOP LOSS SET AT: 101685.97
2025-01-31, SELL EXECUTED, Price: 101635.13, Size: 0.566029, Notional: 57528.38, Commission: 57.53
2025-01-31, PROTECTIVE STOP EXECUTED
2025-01-31, TRADE CLOSED, Gross PnL: -1203.41, Net PnL: -1319.67
2025-01-31, OPENING LONG POSITION, Price: 102405.03
2025-02-01, BUY EXECUTED, Price: 102454.00, Size: 0.566761, Notional: 58066.90, Commission: 58.07
2025-02-01, LONG STOP LOSS SET AT: 100404.92
2025-02-02, SELL EXECUTED, Price: 100354.72, Size: 0.566761, Notional: 56877.11, Commission: 56.88
2025-02-02, PROTECTIVE STOP EXECUTED
2025-02-02, TRADE CLOSED, Gross PnL: -1189.79, Net PnL: -1304.73
2025-02-02, OPENING SHORT POSITION, Price: 97688.98
2025-02-03, SELL EXECUTED, Price: 97632.26, Size: 0.587444, Notional: 57353.46, Commission: 57.35
2025-02-03, SHORT STOP LOSS SET AT: 99584.91
2025-02-04, BUY EXECUTED, Price: 101449.42, Size: 0.587444, Notional: 59595.82, Commission: 59.60
2025-02-04, PROTECTIVE STOP EXECUTED
2025-02-04, TRADE CLOSED, Gross PnL: -2242.36, Net PnL: -2359.31
2025-02-16, OPENING SHORT POSITION, Price: 96175.03
2025-02-17, SELL EXECUTED, Price: 96130.92, Size: 0.584425, Notional: 56181.34, Commission: 56.18
2025-02-17, SHORT STOP LOSS SET AT: 98053.53
2025-02-20, BUY EXECUTED, Price: 98102.56, Size: 0.584425, Notional: 57333.62, Commission: 57.33
2025-02-20, PROTECTIVE STOP EXECUTED
2025-02-20, TRADE CLOSED, Gross PnL: -1152.28, Net PnL: -1265.79
2025-02-20, OPENING SHORT POSITION, Price: 98333.94
2025-02-21, SELL EXECUTED, Price: 98291.50, Size: 0.565158, Notional: 55550.24, Commission: 55.55
2025-02-21, SHORT STOP LOSS SET AT: 100257.33
2025-04-12, CLOSING SHORT POSITION, Price: 85287.11
2025-04-13, ORDER Canceled
2025-04-13, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2025-04-14, BUY EXECUTED, Price: 83736.37, Size: 0.565158, Notional: 47324.29, Commission: 47.32
2025-04-14, DISCRETIONARY EXIT COMPLETED
2025-04-14, TRADE CLOSED, Gross PnL: 8225.95, Net PnL: 8123.07
2025-05-05, OPENING LONG POSITION, Price: 94748.05
2025-05-06, BUY EXECUTED, Price: 94795.76, Size: 0.629414, Notional: 59665.79, Commission: 59.67
2025-05-06, LONG STOP LOSS SET AT: 92899.85
2025-06-12, CLOSING LONG POSITION, Price: 105929.05
2025-06-13, ORDER Canceled
2025-06-13, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2025-06-14, SELL EXECUTED, Price: 106055.03, Size: 0.629414, Notional: 66752.53, Commission: 66.75
2025-06-14, DISCRETIONARY EXIT COMPLETED
2025-06-14, TRADE CLOSED, Gross PnL: 7086.74, Net PnL: 6960.33
2025-07-01, OPENING SHORT POSITION, Price: 105698.28
2025-07-02, SELL EXECUTED, Price: 105650.25, Size: 0.597133, Notional: 63087.24, Commission: 63.09
2025-07-02, SHORT STOP LOSS SET AT: 107763.25
2025-07-03, BUY EXECUTED, Price: 108899.44, Size: 0.597133, Notional: 65027.44, Commission: 65.03
2025-07-03, PROTECTIVE STOP EXECUTED
2025-07-03, TRADE CLOSED, Gross PnL: -1940.20, Net PnL: -2068.31
2025-07-04, OPENING LONG POSITION, Price: 108034.34
2025-07-05, BUY EXECUTED, Price: 108069.85, Size: 0.574648, Notional: 62102.17, Commission: 62.10
2025-07-05, LONG STOP LOSS SET AT: 105908.45
2025-08-15, CLOSING LONG POSITION, Price: 117398.35
2025-08-16, ORDER Canceled
2025-08-16, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2025-08-17, SELL EXECUTED, Price: 117434.04, Size: 0.574648, Notional: 67483.29, Commission: 67.48
2025-08-17, DISCRETIONARY EXIT COMPLETED
2025-08-17, TRADE CLOSED, Gross PnL: 5381.12, Net PnL: 5251.53
2025-08-18, OPENING SHORT POSITION, Price: 116252.31
2025-08-19, SELL EXECUTED, Price: 116183.74, Size: 0.556613, Notional: 64669.36, Commission: 64.67
2025-08-19, SHORT STOP LOSS SET AT: 118507.41
2025-08-22, CLOSING SHORT POSITION, Price: 116874.09
2025-08-23, ORDER Canceled
2025-08-23, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2025-08-24, BUY EXECUTED, Price: 115445.09, Size: 0.556613, Notional: 64258.22, Commission: 64.26
2025-08-24, DISCRETIONARY EXIT COMPLETED
2025-08-24, TRADE CLOSED, Gross PnL: 411.14, Net PnL: 282.21
2025-09-05, OPENING SHORT POSITION, Price: 110650.99
2025-09-06, SELL EXECUTED, Price: 110595.25, Size: 0.586065, Notional: 64815.97, Commission: 64.82
2025-09-06, SHORT STOP LOSS SET AT: 112807.15
2025-09-08, BUY EXECUTED, Price: 112863.55, Size: 0.586065, Notional: 66145.35, Commission: 66.15
2025-09-08, PROTECTIVE STOP EXECUTED
2025-09-08, TRADE CLOSED, Gross PnL: -1329.38, Net PnL: -1460.34
2025-09-08, OPENING SHORT POSITION, Price: 112071.43
2025-09-09, SELL EXECUTED, Price: 112021.54, Size: 0.572121, Notional: 64089.93, Commission: 64.09
2025-09-09, SHORT STOP LOSS SET AT: 114261.97
2025-09-10, BUY EXECUTED, Price: 114275.25, Size: 0.572121, Notional: 65379.33, Commission: 65.38
2025-09-10, PROTECTIVE STOP EXECUTED
2025-09-10, TRADE CLOSED, Gross PnL: -1289.40, Net PnL: -1418.87
2025-09-22, OPENING SHORT POSITION, Price: 112748.51
2025-09-23, SELL EXECUTED, Price: 112701.10, Size: 0.562394, Notional: 63382.38, Commission: 63.38
2025-09-23, SHORT STOP LOSS SET AT: 114955.12
2025-09-24, CLOSING SHORT POSITION, Price: 113328.63
2025-09-25, ORDER Canceled
2025-09-25, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2025-09-26, BUY EXECUTED, Price: 109095.82, Size: 0.562394, Notional: 61354.79, Commission: 61.35
2025-09-26, DISCRETIONARY EXIT COMPLETED
2025-09-26, TRADE CLOSED, Gross PnL: 2027.59, Net PnL: 1902.85
2025-09-29, OPENING LONG POSITION, Price: 114400.39
2025-09-30, BUY EXECUTED, Price: 114453.72, Size: 0.562590, Notional: 64390.47, Commission: 64.39
2025-09-30, LONG STOP LOSS SET AT: 112164.64
2025-10-10, SELL EXECUTED, Price: 112108.56, Size: 0.562590, Notional: 63071.11, Commission: 63.07
2025-10-10, PROTECTIVE STOP EXECUTED
2025-10-10, TRADE CLOSED, Gross PnL: -1319.36, Net PnL: -1446.82
2025-10-10, OPENING SHORT POSITION, Price: 113214.37
2025-10-11, SELL EXECUTED, Price: 113179.81, Size: 0.562093, Notional: 63617.63, Commission: 63.62
2025-10-11, SHORT STOP LOSS SET AT: 115443.41
2025-10-12, BUY EXECUTED, Price: 115501.13, Size: 0.562093, Notional: 64922.43, Commission: 64.92
2025-10-12, PROTECTIVE STOP EXECUTED
2025-10-12, TRADE CLOSED, Gross PnL: -1304.80, Net PnL: -1433.34
2025-11-02, OPENING SHORT POSITION, Price: 110639.62
2025-11-03, SELL EXECUTED, Price: 110591.58, Size: 0.568697, Notional: 62893.06, Commission: 62.89
2025-11-03, SHORT STOP LOSS SET AT: 112803.41
2026-01-13, CLOSING SHORT POSITION, Price: 95321.78
2026-01-14, ORDER Canceled
2026-01-14, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2026-01-15, BUY EXECUTED, Price: 96979.75, Size: 0.568697, Notional: 55152.06, Commission: 55.15
2026-01-15, DISCRETIONARY EXIT COMPLETED
2026-01-15, TRADE CLOSED, Gross PnL: 7741.00, Net PnL: 7622.96
2026-01-15, OPENING LONG POSITION, Price: 95551.19
2026-01-16, BUY EXECUTED, Price: 95601.88, Size: 0.698389, Notional: 66767.26, Commission: 66.77
2026-01-16, LONG STOP LOSS SET AT: 93689.84
2026-01-18, SELL EXECUTED, Price: 93643.00, Size: 0.698389, Notional: 65399.20, Commission: 65.40
2026-01-18, PROTECTIVE STOP EXECUTED
2026-01-18, TRADE CLOSED, Gross PnL: -1368.06, Net PnL: -1500.23
2026-02-13, OPENING SHORT POSITION, Price: 68857.84
2026-02-14, SELL EXECUTED, Price: 68822.56, Size: 0.958231, Notional: 65947.93, Commission: 65.95
2026-02-14, SHORT STOP LOSS SET AT: 70199.01
2026-02-15, BUY EXECUTED, Price: 70234.11, Size: 0.958231, Notional: 67300.53, Commission: 67.30
2026-02-15, PROTECTIVE STOP EXECUTED
2026-02-15, TRADE CLOSED, Gross PnL: -1352.59, Net PnL: -1485.84
2026-02-15, OPENING SHORT POSITION, Price: 68788.19
2026-02-16, SELL EXECUTED, Price: 68748.01, Size: 0.948402, Notional: 65200.72, Commission: 65.20
2026-02-16, SHORT STOP LOSS SET AT: 70122.97
2026-03-04, BUY EXECUTED, Price: 70158.03, Size: 0.948402, Notional: 66537.99, Commission: 66.54
2026-03-04, PROTECTIVE STOP EXECUTED
2026-03-04, TRADE CLOSED, Gross PnL: -1337.27, Net PnL: -1469.01
2026-03-09, OPENING LONG POSITION, Price: 68402.38
2026-03-10, BUY EXECUTED, Price: 68436.92, Size: 0.943013, Notional: 64536.89, Commission: 64.54
2026-03-10, LONG STOP LOSS SET AT: 67068.18
2026-03-27, SELL EXECUTED, Price: 67034.65, Size: 0.943013, Notional: 63214.53, Commission: 63.21
2026-03-27, PROTECTIVE STOP EXECUTED
2026-03-27, TRADE CLOSED, Gross PnL: -1322.36, Net PnL: -1450.11
2026-03-27, OPENING SHORT POSITION, Price: 66338.38
2026-03-28, SELL EXECUTED, Price: 66305.33, Size: 0.961423, Notional: 63747.50, Commission: 63.75
2026-03-28, SHORT STOP LOSS SET AT: 67631.44
2026-03-30, BUY EXECUTED, Price: 67665.25, Size: 0.961423, Notional: 65054.96, Commission: 65.05
2026-03-30, PROTECTIVE STOP EXECUTED
2026-03-30, TRADE CLOSED, Gross PnL: -1307.46, Net PnL: -1436.26
2026-04-28, OPENING LONG POSITION, Price: 76350.67
2026-04-29, BUY EXECUTED, Price: 76388.86, Size: 0.825941, Notional: 63092.68, Commission: 63.09
2026-04-29, LONG STOP LOSS SET AT: 74861.09
2026-05-23, SELL EXECUTED, Price: 74823.66, Size: 0.825941, Notional: 61799.91, Commission: 61.80
2026-05-23, PROTECTIVE STOP EXECUTED
2026-05-23, TRADE CLOSED, Gross PnL: -1292.77, Net PnL: -1417.66
2026-06-14, OPENING SHORT POSITION, Price: 65710.40
2026-06-15, SELL EXECUTED, Price: 65678.25, Size: 0.948896, Notional: 62321.80, Commission: 62.32
2026-06-15, SHORT STOP LOSS SET AT: 66991.82
2026-07-03, CLOSING SHORT POSITION, Price: 62544.20
2026-07-04, ORDER Canceled
2026-07-04, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2026-07-05, BUY EXECUTED, Price: 63120.60, Size: 0.948896, Notional: 59894.86, Commission: 59.89
2026-07-05, DISCRETIONARY EXIT COMPLETED
2026-07-05, TRADE CLOSED, Gross PnL: 2426.94, Net PnL: 2304.73
2026-07-05, OPENING LONG POSITION, Price: 63547.88
2026-07-06, BUY EXECUTED, Price: 63582.79, Size: 0.999320, Notional: 63539.55, Commission: 63.54
2026-07-06, LONG STOP LOSS SET AT: 62311.14
2026-07-08, SELL EXECUTED, Price: 62279.98, Size: 0.999320, Notional: 62237.63, Commission: 62.24
2026-07-08, PROTECTIVE STOP EXECUTED
2026-07-08, TRADE CLOSED, Gross PnL: -1301.93, Net PnL: -1427.70
2026-07-30, OPENING LONG POSITION, Price: 64725.31
2026-07-31, BUY EXECUTED, Price: 64756.33, Size: 0.970112, Notional: 62820.91, Commission: 62.82
2026-07-31, LONG STOP LOSS SET AT: 63461.20
2026-08-01, SELL EXECUTED, Price: 62782.26, Size: 0.970112, Notional: 60905.84, Commission: 60.91
2026-08-01, PROTECTIVE STOP EXECUTED
2026-08-01, TRADE CLOSED, Gross PnL: -1915.07, Net PnL: -2038.80
2026-08-05, OPENING LONG POSITION, Price: 64597.50
2026-08-06, BUY EXECUTED, Price: 64627.75, Size: 0.956251, Notional: 61800.34, Commission: 61.80
2026-08-06, LONG STOP LOSS SET AT: 63335.19
2026-08-10, CLOSING LONG POSITION, Price: 63910.59
2026-08-11, ORDER Canceled
2026-08-11, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2026-08-12, SELL EXECUTED, Price: 63520.10, Size: 0.956251, Notional: 60741.15, Commission: 60.74
2026-08-12, DISCRETIONARY EXIT COMPLETED
2026-08-12, TRADE CLOSED, Gross PnL: -1059.19, Net PnL: -1181.73
2026-08-17, OPENING LONG POSITION, Price: 64506.25
2026-08-18, BUY EXECUTED, Price: 64538.78, Size: 0.948444, Notional: 61211.40, Commission: 61.21
2026-08-18, LONG STOP LOSS SET AT: 63248.00
2026-10-08, CLOSING LONG POSITION, Price: 81676.34
2026-10-09, ORDER Canceled
2026-10-09, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2026-10-10, SELL EXECUTED, Price: 82505.05, Size: 0.948444, Notional: 78251.39, Commission: 78.25
2026-10-10, DISCRETIONARY EXIT COMPLETED
2026-10-10, TRADE CLOSED, Gross PnL: 17040.00, Net PnL: 16900.53
2026-10-10, OPENING LONG POSITION, Price: 82912.23
2026-10-11, BUY EXECUTED, Price: 82953.68, Size: 0.839814, Notional: 69665.63, Commission: 69.67
2026-10-11, LONG STOP LOSS SET AT: 81294.61
2026-10-13, SELL EXECUTED, Price: 81253.96, Size: 0.839814, Notional: 68238.18, Commission: 68.24
2026-10-13, PROTECTIVE STOP EXECUTED
2026-10-13, TRADE CLOSED, Gross PnL: -1427.45, Net PnL: -1565.35
2026-10-22, OPENING SHORT POSITION, Price: 81311.89
2026-10-23, SELL EXECUTED, Price: 81271.23, Size: 0.846717, Notional: 68813.72, Commission: 68.81
2026-10-23, SHORT STOP LOSS SET AT: 82896.66
Backtest finished.

Final Portfolio Value: $167,743.84
Portfolio Return: 67.74%

========== OOS EVALUATION PERIOD ==========
Start Date: 2024-01-01
End Date: 2026-12-18
Observations: 1083
Initial Equity: $100,000.00
Final Equity: $167,743.84

========== OOS PERFORMANCE COMPARISON ==========
                       Fourier Strategy  Buy & Hold
Total Return (%)                 67.744       3.373
CAGR (%)                         19.079       1.126
Annual Volatility (%)            19.269      48.623
Sharpe Ratio                      0.794       0.184
Sortino Ratio                     1.238       0.267
Max Drawdown (%)                -19.933     -65.517
Calmar Ratio                      0.957       0.017

========== OOS TRADE STATISTICS ==========
Completed Trades: 42
Winning Trades: 10
Losing Trades: 32
Win Rate: 23.81%
Loss Rate: 76.19%
Profit Factor: 1.795
Average Net Trade PnL: $897.53

========== TRANSACTION COSTS ==========
Total OOS Commission: $4,985.59
Configured Commission: 0.100%
Configured Slippage: 0.050%
Gross Closed Trade PnL: $42,613.06
Net Closed Trade PnL: $37,696.28
Gross - Net PnL Difference: $4,916.77

========== OOS PORTFOLIO STATISTICS ==========
Time in Market: 61.22%
Buy Notional: $2,437,080.09
Sell Notional: $2,548,506.86
Gross Trading Notional: $4,985,586.95
Turnover / Initial Capital: 49.86x
Final Position Size: -0.8467167713020782
Final Portfolio Value: $167,743.84
Final Market Price: $45,702.83

========== PNL RECONCILIATION ==========
Closed Trades Net PnL: $37,696.28
Portfolio Profit: $67,743.84
Difference: $30,047.55
Difference may include unrealized PnL and costs on the final open position.
