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

# =================
