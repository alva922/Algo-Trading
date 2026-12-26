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

# Backtrader rtot is logarithmic return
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


# ---------------------------------------------------------
# Strategy Configuration
# ---------------------------------------------------------

print('\n--- Strategy Configuration ---')

print('Wavelet: db4')
print('DWT Level: 2')
print('Approximation: A2')
print('Rolling Window: 30 bars')
print('Trend Persistence: 3 consecutive changes')
print('EMA Confirmation: 30 bars')
print('Stop Loss: 2.0%')
print('Position Sizing: 95%')
print('Commission: 0.1%')
print('Slippage: 0.05%')

print('\n' + '=' * 55)

=======================================================
CAUSAL DWT DB4 BACKTEST
=======================================================
Starting Portfolio Value: $100,000.00
2021-02-03 BUY SIGNAL | Close: 37472.09 | A2: 37344.70 | EMA: 34867.61
2021-02-04 EXECUTED: Market | Price: 37493.84 | Size: 2.5352202062161027
2021-02-05 STOP EXECUTED | Price: 36725.59
2021-02-05 TRADE CLOSED | Gross PnL: -1947.68 | Net PnL: -2135.84
2021-02-18 BUY SIGNAL | Close: 51679.80 | A2: 52127.80 | EMA: 42379.26
2021-02-19 EXECUTED: Market | Price: 51701.82 | Size: 1.7989805600362254
2021-02-22 STOP EXECUTED | Price: 50642.45
2021-02-22 TRADE CLOSED | Gross PnL: -1905.79 | Net PnL: -2089.90
2021-03-08 BUY SIGNAL | Close: 52246.52 | A2: 52285.55 | EMA: 47646.83
2021-03-09 EXECUTED: Market | Price: 52299.11 | Size: 1.7414660112919023
2021-03-24 LONG EXIT | Bearish DWT persistence
2021-03-25 ORDER Canceled
2021-03-25 EXECUTED: Market | Price: 52700.38 | Size: -1.7414660112919023
2021-03-25 TRADE CLOSED | Gross PnL: 698.81 | Net PnL: 515.96
2021-03-25 SELL SIGNAL | Close: 51704.16 | A2: 51568.33 | EMA: 53494.22
2021-03-26 EXECUTED: Market | Price: 51657.17 | Size: -1.7692134827923358
2021-03-27 STOP EXECUTED | Price: 55165.14
2021-03-27 TRADE CLOSED | Gross PnL: -6206.34 | Net PnL: -6395.33
2021-03-28 BUY SIGNAL | Close: 55950.75 | A2: 56397.89 | EMA: 53895.11
2021-03-29 EXECUTED: Market | Price: 55975.87 | Size: 1.526344844973995
2021-04-18 STOP EXECUTED | Price: 54828.93
2021-04-18 TRADE CLOSED | Gross PnL: -1750.63 | Net PnL: -1919.76
2021-04-18 SELL SIGNAL | Close: 56216.19 | A2: 56330.05 | EMA: 58350.13
2021-04-19 EXECUTED: Market | Price: 56163.49 | Size: -1.4866956826019366
2021-04-30 STOP EXECUTED | Price: 57315.40
2021-04-30 TRADE CLOSED | Gross PnL: -1712.54 | Net PnL: -1881.25
2021-05-07 BUY SIGNAL | Close: 57356.40 | A2: 57286.30 | EMA: 56092.78
2021-05-08 EXECUTED: Market | Price: 57381.44 | Size: 1.4259815230261632
2021-05-10 STOP EXECUTED | Price: 56205.70
2021-05-10 TRADE CLOSED | Gross PnL: -1676.59 | Net PnL: -1838.56
2021-05-17 SELL SIGNAL | Close: 43537.51 | A2: 44082.69 | EMA: 53404.12
2021-05-18 EXECUTED: Market | Price: 43466.31 | Size: -1.8384728504752623
2021-06-15 SHORT EXIT | Bullish DWT persistence
2021-06-16 ORDER Canceled
2021-06-16 EXECUTED: Market | Price: 40188.77 | Size: 1.8384728504752623
2021-06-16 TRADE CLOSED | Gross PnL: 6025.67 | Net PnL: 5871.87
2021-06-18 SELL SIGNAL | Close: 35787.24 | A2: 35735.00 | EMA: 39231.40
2021-06-19 EXECUTED: Market | Price: 35836.60 | Size: -2.3924951202502105
2021-07-23 SHORT EXIT | Bullish DWT persistence
2021-07-24 ORDER Canceled
2021-07-24 EXECUTED: Market | Price: 33610.53 | Size: 2.3924951202502105
2021-07-24 TRADE CLOSED | Gross PnL: 5325.88 | Net PnL: 5159.72
2021-07-24 BUY SIGNAL | Close: 34292.45 | A2: 34474.89 | EMA: 33435.28
2021-07-25 EXECUTED: Market | Price: 34307.44 | Size: 2.6397226339696647
2021-09-21 LONG EXIT | Bearish DWT persistence
2021-09-22 ORDER Canceled
2021-09-22 EXECUTED: Market | Price: 40657.62 | Size: -2.6397226339696647
2021-09-22 TRADE CLOSED | Gross PnL: 16762.71 | Net PnL: 16564.83
2021-10-01 BUY SIGNAL | Close: 48116.94 | A2: 47948.60 | EMA: 44948.53
2021-10-02 EXECUTED: Market | Price: 48161.54 | Size: 2.2083517122111602
2021-10-03 STOP EXECUTED | Price: 47174.71
2021-10-03 TRADE CLOSED | Gross PnL: -2179.27 | Net PnL: -2389.80
2021-10-03 BUY SIGNAL | Close: 48199.95 | A2: 48442.54 | EMA: 45325.05
2021-10-04 EXECUTED: Market | Price: 48233.01 | Size: 2.157446488502564
2021-11-17 LONG EXIT | Bearish DWT persistence
2021-11-18 ORDER Canceled
2021-11-18 EXECUTED: Market | Price: 60329.96 | Size: -2.157446488502564
2021-11-18 TRADE CLOSED | Gross PnL: 26098.51 | Net PnL: 25864.29
2021-11-18 SELL SIGNAL | Close: 56942.14 | A2: 57119.72 | EMA: 61340.14
2021-11-19 EXECUTED: Market | Price: 56867.68 | Size: -2.2577287029890756
2021-11-20 STOP EXECUTED | Price: 58144.14
2021-11-20 TRADE CLOSED | Gross PnL: -2881.89 | Net PnL: -3141.56
2021-12-02 SELL SIGNAL | Close: 56477.82 | A2: 56508.72 | EMA: 58634.80
2021-12-03 EXECUTED: Market | Price: 56480.91 | Size: -2.223446643276429
2022-02-06 SHORT EXIT | Bullish DWT persistence
2022-02-07 ORDER Canceled
2022-02-07 EXECUTED: Market | Price: 42427.98 | Size: 2.223446643276429
2022-02-07 TRADE CLOSED | Gross PnL: 31245.93 | Net PnL: 31026.01
2022-02-07 BUY SIGNAL | Close: 43840.29 | A2: 43974.63 | EMA: 40744.17
2022-02-08 EXECUTED: Market | Price: 43876.58 | Size: 3.536704200318535
2022-02-11 STOP EXECUTED | Price: 42977.55
2022-02-11 TRADE CLOSED | Gross PnL: -3179.61 | Net PnL: -3486.78
2022-02-15 BUY SIGNAL | Close: 44575.20 | A2: 44528.32 | EMA: 41768.37
2022-02-16 EXECUTED: Market | Price: 44578.28 | Size: 3.4040827403177505
2022-02-17 STOP EXECUTED | Price: 43664.87
2022-02-17 TRADE CLOSED | Gross PnL: -3109.32 | Net PnL: -3409.71
2022-02-18 SELL SIGNAL | Close: 40030.98 | A2: 39737.92 | EMA: 41705.87
2022-02-19 EXECUTED: Market | Price: 40006.01 | Size: -3.709588813371678
2022-02-28 STOP EXECUTED | Price: 40826.53
2022-02-28 TRADE CLOSED | Gross PnL: -3043.80 | Net PnL: -3343.66
2022-03-04 SELL SIGNAL | Close: 39137.60 | A2: 39191.29 | EMA: 40847.61
2022-03-05 EXECUTED: Market | Price: 39128.88 | Size: -3.713103750545684
2022-03-09 STOP EXECUTED | Price: 39931.41
2022-03-09 TRADE CLOSED | Gross PnL: -2979.89 | Net PnL: -3273.45
2022-03-12 SELL SIGNAL | Close: 38904.01 | A2: 38763.82 | EMA: 40182.15
2022-03-13 EXECUTED: Market | Price: 38865.28 | Size: -3.6554636563361527
2022-03-14 STOP EXECUTED | Price: 39662.41
2022-03-14 TRADE CLOSED | Gross PnL: -2913.87 | Net PnL: -3200.92
2022-03-16 BUY SIGNAL | Close: 41143.93 | A2: 41056.17 | EMA: 40041.01
2022-03-17 EXECUTED: Market | Price: 41161.42 | Size: 3.3825484385957916
2022-03-18 STOP EXECUTED | Price: 40318.02
2022-03-18 TRADE CLOSED | Gross PnL: -2852.83 | Net PnL: -3128.44
2022-03-18 BUY SIGNAL | Close: 41801.15 | A2: 41798.39 | EMA: 40209.51
2022-03-19 EXECUTED: Market | Price: 41815.55 | Size: 3.2582667283926128
2022-03-21 STOP EXECUTED | Price: 40958.74
2022-03-21 TRADE CLOSED | Gross PnL: -2791.68 | Net PnL: -3061.39
2022-03-24 BUY SIGNAL | Close: 43960.93 | A2: 43971.75 | EMA: 40923.59
2022-03-25 EXECUTED: Market | Price: 43986.53 | Size: 3.032032888129999
2022-04-07 STOP EXECUTED | Price: 43085.24
2022-04-07 TRADE CLOSED | Gross PnL: -2732.72 | Net PnL: -2996.73
2022-04-07 SELL SIGNAL | Close: 43503.85 | A2: 43175.13 | EMA: 43759.16
2022-04-08 EXECUTED: Market | Price: 43483.38 | Size: -2.9984497135061448
2022-07-29 SHORT EXIT | Bullish DWT persistence
2022-07-30 ORDER Canceled
2022-07-30 EXECUTED: Market | Price: 23808.72 | Size: 2.9984497135061448
2022-07-30 TRADE CLOSED | Gross PnL: 58993.50 | Net PnL: 58791.73
2022-08-12 BUY SIGNAL | Close: 24402.82 | A2: 24347.34 | EMA: 22983.53
2022-08-13 EXECUTED: Market | Price: 24414.39 | Size: 7.634210199962934
2022-08-15 STOP EXECUTED | Price: 23914.14
2022-08-15 TRADE CLOSED | Gross PnL: -3819.02 | Net PnL: -4187.97
2022-08-18 SELL SIGNAL | Close: 23212.74 | A2: 23137.11 | EMA: 23263.90
2022-08-19 EXECUTED: Market | Price: 23201.71 | Size: -7.854207717070872
2022-09-09 SHORT EXIT | Bullish DWT persistence
2022-09-10 ORDER Canceled
2022-09-10 EXECUTED: Market | Price: 21387.60 | Size: 7.854207717070872
2022-09-10 TRADE CLOSED | Gross PnL: 14248.37 | Net PnL: 13898.15
2022-09-10 BUY SIGNAL | Close: 21680.54 | A2: 21930.44 | EMA: 20928.44
2022-09-11 EXECUTED: Market | Price: 21689.38 | Size: 9.0182683116161
2022-09-13 STOP EXECUTED | Price: 21244.97
2022-09-13 TRADE CLOSED | Gross PnL: -4007.86 | Net PnL: -4395.05
2022-09-15 SELL SIGNAL | Close: 19701.21 | A2: 19541.85 | EMA: 20889.82
2022-09-16 EXECUTED: Market | Price: 19694.15 | Size: -9.71237924977591
2022-09-17 STOP EXECUTED | Price: 20098.08
2022-09-17 TRADE CLOSED | Gross PnL: -3923.09 | Net PnL: -4309.57
2022-09-20 SELL SIGNAL | Close: 18890.79 | A2: 19026.56 | EMA: 20501.16
2022-09-21 EXECUTED: Market | Price: 18881.84 | Size: -9.912319176886554
2022-09-22 STOP EXECUTED | Price: 19269.10
2022-09-22 TRADE CLOSED | Gross PnL: -3838.71 | Net PnL: -4216.87
2022-10-02 SELL SIGNAL | Close: 19044.11 | A2: 19033.61 | EMA: 19786.28
2022-10-03 EXECUTED: Market | Price: 19034.55 | Size: -9.622162844920132
2022-10-04 STOP EXECUTED | Price: 19633.40
2022-10-04 TRADE CLOSED | Gross PnL: -5762.24 | Net PnL: -6134.31
2022-10-07 SELL SIGNAL | Close: 19546.85 | A2: 19579.96 | EMA: 19823.23
2022-10-08 EXECUTED: Market | Price: 19536.56 | Size: -9.076547452410518
2022-10-23 SHORT EXIT | Bullish DWT persistence
2022-10-24 ORDER Canceled
2022-10-24 EXECUTED: Market | Price: 19577.55 | Size: 9.076547452410518
2022-10-24 TRADE CLOSED | Gross PnL: -372.12 | Net PnL: -727.14
2022-11-08 SELL SIGNAL | Close: 18541.27 | A2: 18684.78 | EMA: 20070.69
2022-11-09 EXECUTED: Market | Price: 18534.49 | Size: -9.531553597886814
2022-12-14 SHORT EXIT | Bullish DWT persistence
2022-12-15 ORDER Canceled
2022-12-15 EXECUTED: Market | Price: 17822.55 | Size: 9.531553597886814
2022-12-15 TRADE CLOSED | Gross PnL: 6785.88 | Net PnL: 6439.34
2022-12-17 SELL SIGNAL | Close: 16795.09 | A2: 16658.83 | EMA: 17208.16
2022-12-18 EXECUTED: Market | Price: 16787.21 | Size: -10.886782331870398
2023-01-06 SHORT EXIT | Bullish DWT persistence
2023-01-07 ORDER Canceled
2023-01-07 EXECUTED: Market | Price: 16960.59 | Size: 10.886782331870398
2023-01-07 TRADE CLOSED | Gross PnL: -1887.57 | Net PnL: -2254.97
2023-01-07 BUY SIGNAL | Close: 16955.08 | A2: 16962.57 | EMA: 16874.10
2023-01-08 EXECUTED: Market | Price: 16962.62 | Size: 10.657708642295269
2023-02-10 LONG EXIT | Bearish DWT persistence
2023-02-11 ORDER Canceled
2023-02-11 EXECUTED: Market | Price: 21641.02 | Size: -10.657708642295269
2023-02-11 TRADE CLOSED | Gross PnL: 49860.95 | Net PnL: 49449.52
2023-02-14 BUY SIGNAL | Close: 22220.80 | A2: 22247.45 | EMA: 21897.76
2023-02-15 EXECUTED: Market | Price: 22231.70 | Size: 10.246223417286178
2023-03-04 LONG EXIT | Bearish DWT persistence
2023-03-05 ORDER Canceled
2023-03-05 EXECUTED: Market | Price: 22342.97 | Size: -10.246223417286178
2023-03-05 TRADE CLOSED | Gross PnL: 1140.11 | Net PnL: 683.38
2023-03-09 SELL SIGNAL | Close: 20363.02 | A2: 20480.63 | EMA: 22683.00
2023-03-10 EXECUTED: Market | Price: 20356.82 | Size: -11.212900963714874
2023-03-11 STOP EXECUTED | Price: 20774.34
2023-03-11 TRADE CLOSED | Gross PnL: -4681.59 | Net PnL: -5142.79
2023-03-13 BUY SIGNAL | Close: 24197.53 | A2: 24249.08 | EMA: 22501.79
2023-03-14 EXECUTED: Market | Price: 24213.87 | Size: 9.234118504679275
2023-04-21 LONG EXIT | Bearish DWT persistence
2023-04-22 ORDER Canceled
2023-04-22 EXECUTED: Market | Price: 27252.26 | Size: -9.234118504679275
2023-04-22 TRADE CLOSED | Gross PnL: 28056.90 | Net PnL: 27581.66
2023-04-27 BUY SIGNAL | Close: 29473.79 | A2: 29430.75 | EMA: 28312.72
2023-04-28 EXECUTED: Market | Price: 29495.75 | Size: 8.470084557321343
2023-05-01 STOP EXECUTED | Price: 28891.39
2023-05-01 TRADE CLOSED | Gross PnL: -5119.05 | Net PnL: -5613.59
2023-05-01 SELL SIGNAL | Close: 28091.57 | A2: 28122.32 | EMA: 28463.26
2023-05-02 EXECUTED: Market | Price: 28073.13 | Size: -8.697006223813343
2023-05-03 STOP EXECUTED | Price: 28694.83
2023-05-03 TRADE CLOSED | Gross PnL: -5406.96 | Net PnL: -5900.67
2023-05-08 SELL SIGNAL | Close: 27694.27 | A2: 27691.71 | EMA: 28548.13
2023-05-09 EXECUTED: Market | Price: 27681.22 | Size: -8.619360199361074
2023-05-10 STOP EXECUTED | Price: 28248.96
2023-05-10 TRADE CLOSED | Gross PnL: -4893.57 | Net PnL: -5375.65
2023-05-13 SELL SIGNAL | Close: 26784.08 | A2: 26807.82 | EMA: 28148.88
2023-05-14 EXECUTED: Market | Price: 26775.58 | Size: -8.721600855380107
2023-05-15 STOP EXECUTED | Price: 27324.75
2023-05-15 TRADE CLOSED | Gross PnL: -4789.62 | Net PnL: -5261.46
2023-05-28 BUY SIGNAL | Close: 28085.65 | A2: 28000.55 | EMA: 27414.59
2023-05-29 EXECUTED: Market | Price: 28089.63 | Size: 8.139447682464604
2023-05-31 STOP EXECUTED | Price: 27514.07
2023-05-31 TRADE CLOSED | Gross PnL: -4684.71 | Net PnL: -5137.30
2023-05-31 SELL SIGNAL | Close: 27219.66 | A2: 27261.80 | EMA: 27438.09
2023-06-01 EXECUTED: Market | Price: 27204.80 | Size: -8.219104792074651
2023-06-20 STOP EXECUTED | Price: 27762.77
2023-06-20 TRADE CLOSED | Gross PnL: -4586.02 | Net PnL: -5037.80
2023-06-21 BUY SIGNAL | Close: 30027.30 | A2: 29978.73 | EMA: 26935.38
2023-06-22 EXECUTED: Market | Price: 30010.93 | Size: 7.291209668895612
2023-07-24 STOP EXECUTED | Price: 29396.01
2023-07-24 TRADE CLOSED | Gross PnL: -4483.54 | Net PnL: -4916.69
2023-08-04 SELL SIGNAL | Close: 29074.09 | A2: 29068.35 | EMA: 29527.87
2023-08-05 EXECUTED: Market | Price: 29060.85 | Size: -7.369601160219106
2023-08-08 STOP EXECUTED | Price: 29656.89
2023-08-08 TRADE CLOSED | Gross PnL: -4392.56 | Net PnL: -4825.29
2023-08-08 BUY SIGNAL | Close: 29765.49 | A2: 29734.72 | EMA: 29469.15
2023-08-09 EXECUTED: Market | Price: 29781.58 | Size: 7.044413401146367
2023-08-11 LONG EXIT | Bearish DWT persistence
2023-08-12 ORDER Canceled
2023-08-12 EXECUTED: Market | Price: 29385.09 | Size: -7.044413401146367
2023-08-12 TRADE CLOSED | Gross PnL: -2793.05 | Net PnL: -3209.85
2023-08-12 SELL SIGNAL | Close: 29415.96 | A2: 29368.80 | EMA: 29464.05
2023-08-13 EXECUTED: Market | Price: 29401.89 | Size: -7.0244536274781755
2023-08-29 SHORT EXIT | Bullish DWT persistence
2023-08-30 ORDER Canceled
2023-08-30 EXECUTED: Market | Price: 27739.95 | Size: 7.0244536274781755
2023-08-30 TRADE CLOSED | Gross PnL: 11674.21 | Net PnL: 11272.82
2023-09-01 SELL SIGNAL | Close: 25800.72 | A2: 25668.77 | EMA: 27374.92
2023-09-02 EXECUTED: Market | Price: 25788.01 | Size: -8.42380440454835
2023-09-07 STOP EXECUTED | Price: 26316.92
2023-09-07 TRADE CLOSED | Gross PnL: -4455.45 | Net PnL: -4894.37
2023-09-10 SELL SIGNAL | Close: 25832.23 | A2: 25826.49 | EMA: 26707.98
2023-09-11 EXECUTED: Market | Price: 25818.80 | Size: -8.233537392673027
2023-09-12 STOP EXECUTED | Price: 26348.34
2023-09-12 TRADE CLOSED | Gross PnL: -4360.02 | Net PnL: -4789.54
2023-09-14 BUY SIGNAL | Close: 26539.67 | A2: 26579.25 | EMA: 26537.17
2023-09-15 EXECUTED: Market | Price: 26547.09 | Size: 7.842618455887134
2023-09-25 STOP EXECUTED | Price: 26011.47
2023-09-25 TRADE CLOSED | Gross PnL: -4200.63 | Net PnL: -4612.83
2023-09-29 BUY SIGNAL | Close: 26911.72 | A2: 27021.78 | EMA: 26595.87
2023-09-30 EXECUTED: Market | Price: 26925.15 | Size: 7.571360741330984
2023-10-11 LONG EXIT | Bearish DWT persistence
2023-10-12 ORDER Canceled
2023-10-12 EXECUTED: Market | Price: 26859.86 | Size: -7.571360741330984
2023-10-12 TRADE CLOSED | Gross PnL: -494.33 | Net PnL: -901.55
2023-10-12 SELL SIGNAL | Close: 26756.80 | A2: 26682.71 | EMA: 27101.08
2023-10-13 EXECUTED: Market | Price: 26739.50 | Size: -7.583189574889964
2023-10-15 STOP EXECUTED | Price: 27287.93
2023-10-15 TRADE CLOSED | Gross PnL: -4158.83 | Net PnL: -4568.53
2023-10-15 BUY SIGNAL | Close: 27159.65 | A2: 27180.42 | EMA: 27076.93
2023-10-16 EXECUTED: Market | Price: 27176.21 | Size: 7.31090988952273

=======================================================
CAUSAL DWT DB4 BACKTEST RESULTS
=======================================================
Initial Portfolio Value: $100,000.00
Final Portfolio Value:   $333,034.26
Broker Total Return: 233.03%

--- Returns Analysis ---
Total Return: 233.03%
Annualized Return: 31.87%

--- Risk-Adjusted Performance ---
Sharpe Ratio: 1.041

--- Drawdown Analysis ---
Max Drawdown: 28.64%
Max Drawdown Duration: 230 bars

--- Trade Analysis ---
Total Closed Trades: 51
Winning Trades: 13
Losing Trades: 38
Win Rate: 25.49%
Average Net PnL per Trade: $2137.50

--- System Quality ---
SQN: 1.125
SQN Trades: 51

--- Strategy Configuration ---
Wavelet: db4
DWT Level: 2
Approximation: A2
Rolling Window: 30 bars
Trend Persistence: 3 consecutive changes
EMA Confirmation: 30 bars
Stop Loss: 2.0%
Position Sizing: 95%
Commission: 0.1%
Slippage: 0.05%

=======================================================
