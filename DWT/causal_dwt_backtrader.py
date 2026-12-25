
import backtrader as bt
import numpy as np
import pywt
import math
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. CAUSAL DWT INDICATOR
# =========================================================

class CausalDWT(bt.Indicator):

    lines = ('a2',)

    params = (
        ('period', 30),
        ('wavelet', 'db4'),
        ('level', 2),
        ('mode', 'symmetric'),
    )

    def __init__(self):
        self.addminperiod(self.p.period)

    def next(self):

        # Use only historical observations up to current bar
        prices = np.asarray(
            self.data.get(size=self.p.period),
            dtype=float
        )

        # Two-level DWT decomposition
        coeffs = pywt.wavedec(
            prices,
            wavelet=self.p.wavelet,
            level=self.p.level,
            mode=self.p.mode
        )

        # Retain A2, remove D2 and D1
        a2_coeffs = [coeffs[0]] + [
            np.zeros_like(c) for c in coeffs[1:]
        ]

        # Reconstruct A2 approximation
        reconstructed = pywt.waverec(
            a2_coeffs,
            wavelet=self.p.wavelet,
            mode=self.p.mode
        )

        # Align reconstructed output with input
        reconstructed = reconstructed[:len(prices)]

        # Retain only the latest endpoint
        self.lines.a2[0] = reconstructed[-1]


# =========================================================
# 2. CAUSAL DWT TREND-FOLLOWING STRATEGY
# =========================================================

import backtrader as bt
import numpy as np
import pywt


class CausalDWT(bt.Indicator):
    lines = ('a2',)

    params = (
        ('period', 30),
        ('wavelet', 'db4'),
        ('level', 2),
        ('mode', 'symmetric'),
    )

    def __init__(self):
        self.addminperiod(self.p.period)

    def next(self):
        prices = np.asarray(
            self.data.get(size=self.p.period),
            dtype=float
        )

        coeffs = pywt.wavedec(
            prices,
            wavelet=self.p.wavelet,
            level=self.p.level,
            mode=self.p.mode
        )

        a2_coeffs = [coeffs[0]] + [
            np.zeros_like(c) for c in coeffs[1:]
        ]

        reconstructed = pywt.waverec(
            a2_coeffs,
            wavelet=self.p.wavelet,
            mode=self.p.mode
        )

        reconstructed = reconstructed[:len(prices)]
        self.lines.a2[0] = reconstructed[-1]


class DWTStrategy(bt.Strategy):

    params = (
        ('lookback', 30),
        ('wavelet', 'db4'),
        ('level', 2),
        ('trend_period', 30),
        ('persistence', 3),
        ('stop_loss_pct', 0.03),
    )

    def __init__(self):

        # --------------------------------------------------
        # Indicators
        # --------------------------------------------------

        self.dwt = CausalDWT(
            self.data.close,
            period=self.p.lookback,
            wavelet=self.p.wavelet,
            level=self.p.level
        )

        self.trend_ma = bt.indicators.ExponentialMovingAverage(
            self.data.close,
            period=self.p.trend_period
        )

        # --------------------------------------------------
        # Order management
        # --------------------------------------------------

        self.pending_order = None
        self.stop_order = None
        self.stop_price = None

        # --------------------------------------------------
        # Signal tracking
        # --------------------------------------------------

        self.bullish_count = 0
        self.bearish_count = 0

        self.previous_a2 = None

        # --------------------------------------------------
        # Portfolio history
        # --------------------------------------------------

        self.dates = []
        self.portfolio_values = []
        self.market_prices = []
        self.position_sizes = []

        # --------------------------------------------------
        # Signal dates
        # --------------------------------------------------

        self.buy_dates = []
        self.sell_dates = []

        # --------------------------------------------------
        # Actual execution history
        # --------------------------------------------------

        self.buy_exec_dates = []
        self.buy_prices = []

        self.sell_exec_dates = []
        self.sell_prices = []

        # --------------------------------------------------
        # Trade statistics
        # --------------------------------------------------

        self.trade_count = 0

        self.completed_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0

        self.gross_trade_pnl = []
        self.net_trade_pnl = []

        # --------------------------------------------------
        # Transaction costs and turnover
        # --------------------------------------------------

        self.total_commission = 0.0

        self.buy_notional = 0.0
        self.sell_notional = 0.0

    # ======================================================
    # NEXT
    # ======================================================

    def next(self):

        close = self.data.close[0]
        a2 = self.dwt.a2[0]

        # --------------------------------------------------
        # Record portfolio history
        # --------------------------------------------------

        self.dates.append(self.data.datetime.datetime(0))
        self.portfolio_values.append(self.broker.getvalue())
        self.market_prices.append(close)
        self.position_sizes.append(self.position.size)

        # --------------------------------------------------
        # Do not submit another order while one is pending
        # --------------------------------------------------

        if self.pending_order:
            return

        # --------------------------------------------------
        # DWT directional movement
        # --------------------------------------------------

        if self.previous_a2 is not None:

            if a2 > self.previous_a2:
                self.bullish_count += 1
                self.bearish_count = 0

            elif a2 < self.previous_a2:
                self.bearish_count += 1
                self.bullish_count = 0

            else:
                self.bullish_count = 0
                self.bearish_count = 0

        self.previous_a2 = a2

        bullish_dwt = (
            self.bullish_count >= self.p.persistence
        )

        bearish_dwt = (
            self.bearish_count >= self.p.persistence
        )

        # --------------------------------------------------
        # EMA trend confirmation
        # --------------------------------------------------

        bullish_signal = (
            bullish_dwt and close > self.trend_ma[0]
        )

        bearish_signal = (
            bearish_dwt and close < self.trend_ma[0]
        )

        # --------------------------------------------------
        # Long entry / short entry
        # --------------------------------------------------

        if bullish_signal:

            self.bearish_count = 0

            if self.position.size <= 0:

                self.buy_dates.append(
                    self.data.datetime.datetime(0)
                )

                # Close existing short before entering long
                if self.position.size < 0:
                    self.close()

                else:
                    self.pending_order = self.buy()

        elif bearish_signal:

            self.bullish_count = 0

            if self.position.size >= 0:

                self.sell_dates.append(
                    self.data.datetime.datetime(0)
                )

                # Close existing long before entering short
                if self.position.size > 0:
                    self.close()

                else:
                    self.pending_order = self.sell()

    # ======================================================
    # ORDER NOTIFICATIONS
    # ======================================================

    def notify_order(self, order):

        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status == order.Completed:

            # --------------------------------------------------
            # Transaction cost accounting
            # --------------------------------------------------

            self.total_commission += order.executed.comm

            executed_notional = abs(
                order.executed.price * order.executed.size
            )

            if order.isbuy():
                self.buy_notional += executed_notional

                self.buy_exec_dates.append(
                    self.data.datetime.datetime(0)
                )

                self.buy_prices.append(
                    order.executed.price
                )

            else:
                self.sell_notional += executed_notional

                self.sell_exec_dates.append(
                    self.data.datetime.datetime(0)
                )

                self.sell_prices.append(
                    order.executed.price
                )

            # --------------------------------------------------
            # Original order management
            # --------------------------------------------------

            if order == self.pending_order:
                self.pending_order = None

            # --------------------------------------------------
            # Entry execution and protective stop
            # --------------------------------------------------

            if order == self.pending_order or (
                self.position.size != 0 and order == self.stop_order
            ):

                pass

            # An executed entry creates a new protective stop.
            # Closing orders and stop orders must not create one.
            if self.position.size != 0 and order.exectype != bt.Order.Stop:

                if self.stop_order:
                    self.cancel(self.stop_order)
                    self.stop_order = None

                if self.position.size > 0:

                    self.stop_price = (
                        self.position.price *
                        (1 - self.p.stop_loss_pct)
                    )

                    self.stop_order = self.sell(
                        exectype=bt.Order.Stop,
                        price=self.stop_price
                    )

                elif self.position.size < 0:

                    self.stop_price = (
                        self.position.price *
                        (1 + self.p.stop_loss_pct)
                    )

                    self.stop_order = self.buy(
                        exectype=bt.Order.Stop,
                        price=self.stop_price
                    )

            else:
                if order == self.stop_order:
                    self.stop_order = None
                    self.stop_price = None

            self.trade_count += 1

            print(
                f'{self.data.datetime.date(0)} '
                f'ORDER EXECUTED: '
                f'{order.getordername()} '
                f'Price: {order.executed.price:.2f} '
                f'Size: {order.executed.size:.6f} '
                f'Commission: {order.executed.comm:.2f}'
            )

        elif order.status in [
            order.Canceled,
            order.Margin,
            order.Rejected,
            order.Expired
        ]:

            if order == self.pending_order:
                self.pending_order = None

            if order == self.stop_order:
                self.stop_order = None
                self.stop_price = None

    # ======================================================
    # TRADE NOTIFICATIONS
    # ======================================================

    def notify_trade(self, trade):

        if trade.isclosed:

            self.completed_trades += 1

            self.gross_trade_pnl.append(trade.pnl)
            self.net_trade_pnl.append(trade.pnlcomm)

            if trade.pnlcomm > 0:
                self.winning_trades += 1

            elif trade.pnlcomm < 0:
                self.losing_trades += 1

            print(
                f'{self.data.datetime.date(0)} '
                f'TRADE CLOSED: '
                f'Gross PnL: {trade.pnl:.2f} '
                f'Net PnL: {trade.pnlcomm:.2f}'
            )

    # ======================================================
    # STOP ORDER CLEANUP
    # ======================================================

    def stop(self):

        if self.stop_order:
            self.cancel(self.stop_order)
            self.stop_order = None

# =========================================================
# 3. BACKTRADER CONFIGURATION
# =========================================================

cerebro = bt.Cerebro()

cerebro.addstrategy(DWTStrategy)

# Existing EODHD data feed
cerebro.adddata(data_feed)

# Initial capital
initial_cash = 100000.0

cerebro.broker.setcash(initial_cash)

# Commission: 0.1%
cerebro.broker.setcommission(
    commission=0.001
)

# Slippage: 0.05%
cerebro.broker.set_slippage_perc(
    perc=0.0005
)

# Position sizing: 95% of available portfolio value
cerebro.addsizer(
    bt.sizers.PercentSizer,
    percents=95
)


# =========================================================
# 4. PERFORMANCE ANALYZERS
# =========================================================

cerebro.addanalyzer(
    bt.analyzers.Returns,
    _name='returns'
)

cerebro.addanalyzer(
    bt.analyzers.SharpeRatio,
    _name='sharpe',
    timeframe=bt.TimeFrame.Days,
    riskfreerate=0.04,
    annualize=True,
    factor=365
)

cerebro.addanalyzer(
    bt.analyzers.DrawDown,
    _name='drawdown'
)

cerebro.addanalyzer(
    bt.analyzers.TradeAnalyzer,
    _name='trades'
)

cerebro.addanalyzer(
    bt.analyzers.SQN,
    _name='sqn'
)


# =========================================================
# 5. RUN BACKTEST
# =========================================================

print('=' * 55)
print('CAUSAL DWT DB4 BACKTEST')
print('=' * 55)

print(
    f'Starting Portfolio Value: '
    f'${cerebro.broker.getvalue():,.2f}'
)

results = cerebro.run()

strategy = results[0]

final_value = cerebro.broker.getvalue()


# =========================================================
# 6. PERFORMANCE RESULTS
# =========================================================

print('\n' + '=' * 55)
print('CAUSAL DWT DB4 BACKTEST RESULTS')
print('=' * 55)

print(f'Initial Portfolio Value: ${initial_cash:,.2f}')
print(f'Final Portfolio Value:   ${final_value:,.2f}')

broker_return = (
    final_value / initial_cash - 1
) * 100

print(f'Broker Total Return: {broker_return:.2f}%')


# ---------------------------------------------------------
# Returns Analyzer
# ---------------------------------------------------------

returns = strategy.analyzers.returns.get_analysis()

total_return = (
    math.exp(returns['rtot']) - 1
) * 100

annualized_return = returns['rnorm100']

print('\n--- Returns Analysis ---')
print(f'Total Return: {total_return:.2f}%')
print(f'Annualized Return: {annualized_return:.2f}%')


# ---------------------------------------------------------
# Sharpe Ratio
# ---------------------------------------------------------

sharpe = strategy.analyzers.sharpe.get_analysis()

print('\n--- Risk-Adjusted Performance ---')

if sharpe.get('sharperatio') is not None:
    print(f'Sharpe Ratio: {sharpe["sharperatio"]:.3f}')
else:
    print('Sharpe Ratio: Not available')


# ---------------------------------------------------------
# Drawdown
# ---------------------------------------------------------

dd = strategy.analyzers.drawdown.get_analysis()

print('\n--- Drawdown Analysis ---')

print(f'Max Drawdown: {dd.max.drawdown:.2f}%')
print(f'Max Drawdown Duration: {dd.max.len} bars')


# ---------------------------------------------------------
# Trade Analysis
# ---------------------------------------------------------

trades = strategy.analyzers.trades.get_analysis()

total_closed = trades.total.closed
winning_trades = trades.won.total
losing_trades = trades.lost.total

print('\n--- Trade Analysis ---')

print(f'Total Closed Trades: {total_closed}')
print(f'Winning Trades: {winning_trades}')
print(f'Losing Trades: {losing_trades}')

if total_closed > 0:

    win_rate = winning_trades / total_closed * 100

    print(f'Win Rate: {win_rate:.2f}%')

    print(
        f'Average Net PnL per Trade: '
        f'${trades.pnl.net.average:.2f}'
    )


# ---------------------------------------------------------
# System Quality Number
# ---------------------------------------------------------

sqn = strategy.analyzers.sqn.get_analysis()

print('\n--- System Quality ---')

print(f'SQN: {sqn.sqn:.3f}')
print(f'SQN Trades: {sqn.trades}')


print('\n' + '=' * 55)


# =========================================================
# 7. EQUITY CURVE AND DRAWDOWN VS BUY & HOLD
# =========================================================

# ---------------------------------------------------------
# Build synchronized time series
# ---------------------------------------------------------

dates = pd.to_datetime(strategy.dates)

equity = pd.Series(
    strategy.portfolio_values,
    index=dates,
    dtype=float
)

prices = pd.Series(
    strategy.market_prices,
    index=dates,
    dtype=float
)

# Remove invalid observations and align both series
valid = (
    equity.notna() &
    prices.notna() &
    np.isfinite(equity) &
    np.isfinite(prices)
)

equity = equity.loc[valid]
prices = prices.loc[valid]

if len(equity) < 2:
    raise ValueError(
        'Not enough recorded strategy observations to plot performance.'
    )

# ---------------------------------------------------------
# Normalize equity and Buy & Hold to initial capital
# ---------------------------------------------------------

dwt_equity = (
    equity / equity.iloc[0]
) * initial_cash

buy_hold_equity = (
    prices / prices.iloc[0]
) * initial_cash

# ---------------------------------------------------------
# Calculate drawdowns
# ---------------------------------------------------------

dwt_drawdown = (
    dwt_equity / dwt_equity.cummax() - 1
) * 100

buy_hold_drawdown = (
    buy_hold_equity / buy_hold_equity.cummax() - 1
) * 100


# =========================================================
# 8. PLOT EQUITY AND DRAWDOWN
# =========================================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    2,
    1,
    figsize=(16, 10),
    sharex=True,
    gridspec_kw={
        'height_ratios': [2, 1]
    }
)

fig.patch.set_facecolor('#111111')

for ax in axes:
    ax.set_facecolor('#181818')
    ax.grid(
        True,
        linestyle='--',
        alpha=0.2
    )

# ---------------------------------------------------------
# EQUITY CURVES
# ---------------------------------------------------------

axes[0].plot(
    dwt_equity.index,
    dwt_equity.values,
    color='#00CC96',
    linewidth=2,
    label='Causal DWT Strategy'
)

axes[0].plot(
    buy_hold_equity.index,
    buy_hold_equity.values,
    color='#636EFA',
    linewidth=1.8,
    label='Buy & Hold'
)

axes[0].axhline(
    initial_cash,
    color='white',
    linestyle=':',
    alpha=0.5,
    linewidth=1
)

axes[0].set_title(
    'CAUSAL DWT DB4 VS BUY & HOLD — EQUITY CURVE',
    fontsize=14,
    fontweight='bold',
    pad=15
)

axes[0].set_ylabel('Portfolio Value ($)')

axes[0].legend(
    loc='upper left',
    frameon=False
)

axes[0].ticklabel_format(
    style='plain',
    axis='y'
)

# ---------------------------------------------------------
# DRAWDOWN COMPARISON
# ---------------------------------------------------------

axes[1].plot(
    dwt_drawdown.index,
    dwt_drawdown.values,
    color='#00CC96',
    linewidth=1.5,
    label='Causal DWT Strategy'
)

axes[1].plot(
    buy_hold_drawdown.index,
    buy_hold_drawdown.values,
    color='#636EFA',
    linewidth=1.5,
    label='Buy & Hold'
)

axes[1].fill_between(
    dwt_drawdown.index,
    dwt_drawdown.values,
    0,
    color='#00CC96',
    alpha=0.15
)

axes[1].fill_between(
    buy_hold_drawdown.index,
    buy_hold_drawdown.values,
    0,
    color='#636EFA',
    alpha=0.12
)

axes[1].set_title(
    'DRAWDOWN COMPARISON',
    fontsize=13,
    fontweight='bold',
    pad=12
)

axes[1].set_ylabel('Drawdown (%)')
axes[1].set_xlabel('Date')

axes[1].legend(
    loc='lower left',
    frameon=False
)

axes[1].set_ylim(
    min(
        dwt_drawdown.min(),
        buy_hold_drawdown.min()
    ) * 1.1,
    2
)

plt.tight_layout()
plt.show()


# =========================================================
# 9. COMPARISON SUMMARY
# =========================================================

dwt_total_return = (
    dwt_equity.iloc[-1] / dwt_equity.iloc[0] - 1
) * 100

bh_total_return = (
    buy_hold_equity.iloc[-1] / buy_hold_equity.iloc[0] - 1
) * 100

dwt_max_dd = dwt_drawdown.min()
bh_max_dd = buy_hold_drawdown.min()

print('\n' + '=' * 65)
print('DWT STRATEGY VS BUY & HOLD — SUMMARY')
print('=' * 65)

print(
    f'DWT Strategy Total Return: {dwt_total_return:>10.2f}%'
)

print(
    f'Buy & Hold Total Return:   {bh_total_return:>10.2f}%'
)

print(
    f'DWT Strategy Max Drawdown: {dwt_max_dd:>9.2f}%'
)

print(
    f'Buy & Hold Max Drawdown:   {bh_max_dd:>9.2f}%'
)

print('=' * 65)
