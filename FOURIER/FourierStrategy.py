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
