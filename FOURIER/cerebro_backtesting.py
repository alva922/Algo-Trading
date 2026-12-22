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

Starting Portfolio Value: $100,000.00
Running backtest...
2021-03-28, OPENING LONG POSITION, Price: 55950.75
2021-03-29, BUY EXECUTED, Price: 55947.90, Size: 0.893643, Commission: 50.00
2021-03-29, LONG STOP LOSS SET AT: 54828.94
2021-04-18, SELL EXECUTED, Price: 54828.94, Size: 0.893643, Commission: 49.00
2021-04-18, PROTECTIVE STOP EXECUTED
2021-04-18, OPENING SHORT POSITION, Price: 56216.19
2021-04-19, SELL EXECUTED, Price: 56191.58, Size: 0.879649, Commission: 49.43
2021-04-19, SHORT STOP LOSS SET AT: 57315.42
2021-04-30, BUY EXECUTED, Price: 57315.42, Size: 0.879649, Commission: 50.42
2021-04-30, PROTECTIVE STOP EXECUTED
2021-04-30, OPENING LONG POSITION, Price: 57750.18
2021-05-01, BUY EXECUTED, Price: 57714.66, Size: 0.846860, Commission: 48.88
2021-05-01, LONG STOP LOSS SET AT: 56560.37
2021-05-02, SELL EXECUTED, Price: 56560.37, Size: 0.846860, Commission: 47.90
2021-05-02, PROTECTIVE STOP EXECUTED
2021-05-02, OPENING SHORT POSITION, Price: 56631.08
2021-05-03, SELL EXECUTED, Price: 56620.27, Size: 0.854110, Commission: 48.36
2021-05-03, SHORT STOP LOSS SET AT: 57752.68
2021-05-05, BUY EXECUTED, Price: 57752.68, Size: 0.854110, Commission: 49.33
2021-05-05, PROTECTIVE STOP EXECUTED
2021-05-13, OPENING SHORT POSITION, Price: 49716.19
2021-05-14, SELL EXECUTED, Price: 49682.98, Size: 0.962196, Commission: 47.80
2021-05-14, SHORT STOP LOSS SET AT: 50676.64
2021-07-23, CLOSING SHORT POSITION, Price: 33581.55
2021-07-24, ORDER Canceled
2021-07-24, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2021-07-25, BUY EXECUTED, Price: 34290.29, Size: 0.962196, Commission: 32.99
2021-07-25, DISCRETIONARY EXIT COMPLETED
2021-08-20, OPENING LONG POSITION, Price: 49339.18
2021-08-21, BUY EXECUTED, Price: 49327.07, Size: 1.118821, Commission: 55.19
2021-08-21, LONG STOP LOSS SET AT: 48340.53
2021-08-22, SELL EXECUTED, Price: 48340.53, Size: 1.118821, Commission: 54.08
2021-08-22, PROTECTIVE STOP EXECUTED
2021-08-22, OPENING LONG POSITION, Price: 49321.65
2021-08-23, BUY EXECUTED, Price: 49291.68, Size: 1.106921, Commission: 54.56
2021-08-23, LONG STOP LOSS SET AT: 48305.84
2021-08-24, SELL EXECUTED, Price: 48305.84, Size: 1.106921, Commission: 53.47
2021-08-24, PROTECTIVE STOP EXECUTED
2021-08-26, OPENING LONG POSITION, Price: 46942.22
2021-08-27, BUY EXECUTED, Price: 46894.56, Size: 1.150256, Commission: 53.94
2021-08-27, LONG STOP LOSS SET AT: 45956.66
2021-09-07, SELL EXECUTED, Price: 45956.66, Size: 1.150256, Commission: 52.86
2021-09-07, PROTECTIVE STOP EXECUTED
2021-09-07, OPENING SHORT POSITION, Price: 46811.13
2021-09-08, SELL EXECUTED, Price: 46827.76, Size: 1.140813, Commission: 53.42
2021-09-08, SHORT STOP LOSS SET AT: 47764.32
2021-09-15, BUY EXECUTED, Price: 47764.32, Size: 1.140813, Commission: 54.49
2021-09-15, PROTECTIVE STOP EXECUTED
2021-09-15, OPENING LONG POSITION, Price: 48176.35
2021-09-16, BUY EXECUTED, Price: 48158.91, Size: 1.096276, Commission: 52.80
2021-09-16, LONG STOP LOSS SET AT: 47195.73
2021-09-17, SELL EXECUTED, Price: 47195.73, Size: 1.096276, Commission: 51.74
2021-09-17, PROTECTIVE STOP EXECUTED
2021-09-19, OPENING SHORT POSITION, Price: 47260.22
2021-09-20, SELL EXECUTED, Price: 47261.41, Size: 1.105250, Commission: 52.24
2021-09-20, SHORT STOP LOSS SET AT: 48206.63
2021-10-01, BUY EXECUTED, Price: 48206.63, Size: 1.105250, Commission: 53.28
2021-10-01, PROTECTIVE STOP EXECUTED
2021-10-01, OPENING LONG POSITION, Price: 48116.94
2021-10-02, BUY EXECUTED, Price: 48137.47, Size: 1.073619, Commission: 51.68
2021-10-02, LONG STOP LOSS SET AT: 47174.72
2021-10-03, SELL EXECUTED, Price: 47174.72, Size: 1.073619, Commission: 50.65
2021-10-03, PROTECTIVE STOP EXECUTED
2021-10-24, OPENING LONG POSITION, Price: 60930.84
2021-10-25, BUY EXECUTED, Price: 60893.93, Size: 0.838512, Commission: 51.06
2021-10-25, LONG STOP LOSS SET AT: 59676.05
2021-10-27, SELL EXECUTED, Price: 59676.05, Size: 0.838512, Commission: 50.04
2021-10-27, PROTECTIVE STOP EXECUTED
2021-10-31, OPENING LONG POSITION, Price: 61318.96
2021-11-01, BUY EXECUTED, Price: 61320.45, Size: 0.824054, Commission: 50.53
2021-11-01, LONG STOP LOSS SET AT: 60094.04
2021-11-16, SELL EXECUTED, Price: 60094.04, Size: 0.824054, Commission: 49.52
2021-11-16, PROTECTIVE STOP EXECUTED
2021-11-16, OPENING SHORT POSITION, Price: 60161.25
2021-11-17, SELL EXECUTED, Price: 60139.62, Size: 0.830680, Commission: 49.96
2021-11-17, SHORT STOP LOSS SET AT: 61342.41
2022-03-24, CLOSING SHORT POSITION, Price: 43960.93
2022-03-25, ORDER Canceled
2022-03-25, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2022-03-26, BUY EXECUTED, Price: 44349.86, Size: 0.830680, Commission: 36.84
2022-03-26, DISCRETIONARY EXIT COMPLETED
2022-04-05, OPENING LONG POSITION, Price: 45555.99
2022-04-06, BUY EXECUTED, Price: 45544.36, Size: 1.240001, Commission: 56.48
2022-04-06, LONG STOP LOSS SET AT: 44633.47
2022-04-07, SELL EXECUTED, Price: 43207.50, Size: 1.240001, Commission: 53.58
2022-04-07, PROTECTIVE STOP EXECUTED
2022-04-26, OPENING SHORT POSITION, Price: 38117.46
2022-04-27, SELL EXECUTED, Price: 38120.30, Size: 1.442531, Commission: 54.99
2022-04-27, SHORT STOP LOSS SET AT: 38882.71
2022-04-28, BUY EXECUTED, Price: 39241.43, Size: 1.442531, Commission: 56.61
2022-04-28, PROTECTIVE STOP EXECUTED
2022-05-05, OPENING SHORT POSITION, Price: 36575.14
2022-05-06, SELL EXECUTED, Price: 36573.18, Size: 1.479726, Commission: 54.12
2022-05-06, SHORT STOP LOSS SET AT: 37304.65
2022-07-16, CLOSING SHORT POSITION, Price: 21190.32
2022-07-17, ORDER Canceled
2022-07-17, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2022-07-18, BUY EXECUTED, Price: 20781.91, Size: 1.479726, Commission: 30.75
2022-07-18, DISCRETIONARY EXIT COMPLETED
2022-07-18, OPENING LONG POSITION, Price: 22485.69
2022-07-19, BUY EXECUTED, Price: 22467.85, Size: 2.924622, Commission: 65.71
2022-07-19, LONG STOP LOSS SET AT: 22018.49
2022-07-23, SELL EXECUTED, Price: 22018.49, Size: 2.924622, Commission: 64.40
2022-07-23, PROTECTIVE STOP EXECUTED
2022-07-26, OPENING LONG POSITION, Price: 21239.75
2022-07-27, BUY EXECUTED, Price: 21244.17, Size: 3.062181, Commission: 65.05
2022-07-27, LONG STOP LOSS SET AT: 20819.29
2022-08-26, SELL EXECUTED, Price: 20819.29, Size: 3.062181, Commission: 63.75
2022-08-26, PROTECTIVE STOP EXECUTED
2022-09-05, OPENING SHORT POSITION, Price: 19812.37
2022-09-06, SELL EXECUTED, Price: 19817.72, Size: 3.246711, Commission: 64.34
2022-09-06, SHORT STOP LOSS SET AT: 20214.08
2022-09-09, BUY EXECUTED, Price: 20214.08, Size: 3.246711, Commission: 65.63
2022-09-09, PROTECTIVE STOP EXECUTED
2022-09-16, OPENING SHORT POSITION, Price: 19772.58
2022-09-17, SELL EXECUTED, Price: 19777.03, Size: 3.217416, Commission: 63.63
2022-09-17, SHORT STOP LOSS SET AT: 20172.57
2022-09-27, BUY EXECUTED, Price: 20172.57, Size: 3.217416, Commission: 64.90
2022-09-27, PROTECTIVE STOP EXECUTED
2022-09-30, OPENING SHORT POSITION, Price: 19431.79
2022-10-01, SELL EXECUTED, Price: 19431.10, Size: 3.237790, Commission: 62.91
2022-10-01, SHORT STOP LOSS SET AT: 19819.73
2022-10-04, BUY EXECUTED, Price: 19819.73, Size: 3.237790, Commission: 64.17
2022-10-04, PROTECTIVE STOP EXECUTED
2022-10-05, OPENING LONG POSITION, Price: 20160.72
2022-10-06, BUY EXECUTED, Price: 20161.04, Size: 3.086367, Commission: 62.22
2022-10-06, LONG STOP LOSS SET AT: 19757.82
2022-10-07, SELL EXECUTED, Price: 19757.82, Size: 3.086367, Commission: 60.98
2022-10-07, PROTECTIVE STOP EXECUTED
2022-10-07, OPENING SHORT POSITION, Price: 19546.85
2022-10-08, SELL EXECUTED, Price: 19546.33, Size: 3.148309, Commission: 61.54
2022-10-08, SHORT STOP LOSS SET AT: 19937.26
2022-10-25, BUY EXECUTED, Price: 19937.26, Size: 3.148309, Commission: 62.77
2022-10-25, PROTECTIVE STOP EXECUTED
2022-10-25, OPENING LONG POSITION, Price: 20095.86
2022-10-26, BUY EXECUTED, Price: 20092.24, Size: 3.028584, Commission: 60.85
2022-10-26, LONG STOP LOSS SET AT: 19690.39
2022-11-08, SELL EXECUTED, Price: 19690.39, Size: 3.028584, Commission: 59.63
2022-11-08, PROTECTIVE STOP EXECUTED
2022-11-08, OPENING SHORT POSITION, Price: 18541.27
2022-11-09, SELL EXECUTED, Price: 18543.76, Size: 3.246446, Commission: 60.20
2022-11-09, SHORT STOP LOSS SET AT: 18914.64
2022-12-20, CLOSING SHORT POSITION, Price: 16906.31
2022-12-21, ORDER Canceled
2022-12-21, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2022-12-22, BUY EXECUTED, Price: 16818.38, Size: 3.246446, Commission: 54.60
2022-12-22, DISCRETIONARY EXIT COMPLETED
2022-12-31, OPENING SHORT POSITION, Price: 16547.50
2023-01-01, SELL EXECUTED, Price: 16547.91, Size: 3.803387, Commission: 62.94
2023-01-01, SHORT STOP LOSS SET AT: 16878.87
2023-01-04, BUY EXECUTED, Price: 16878.87, Size: 3.803387, Commission: 64.20
2023-01-04, PROTECTIVE STOP EXECUTED
2023-01-04, OPENING SHORT POSITION, Price: 16863.24
2023-01-05, SELL EXECUTED, Price: 16863.47, Size: 3.691081, Commission: 62.24
2023-01-05, SHORT STOP LOSS SET AT: 17200.74
2023-01-09, BUY EXECUTED, Price: 17200.74, Size: 3.691081, Commission: 63.49
2023-01-09, PROTECTIVE STOP EXECUTED
2023-01-31, OPENING LONG POSITION, Price: 23139.28
2023-02-01, BUY EXECUTED, Price: 23137.84, Size: 2.660336, Commission: 61.55
2023-02-01, LONG STOP LOSS SET AT: 22675.08
2023-02-09, SELL EXECUTED, Price: 22675.08, Size: 2.660336, Commission: 60.32
2023-02-09, PROTECTIVE STOP EXECUTED
2023-02-16, OPENING LONG POSITION, Price: 23623.47
2023-02-17, BUY EXECUTED, Price: 23621.28, Size: 2.577173, Commission: 60.88
2023-02-17, LONG STOP LOSS SET AT: 23148.86
2023-02-24, SELL EXECUTED, Price: 23148.86, Size: 2.577173, Commission: 59.66
2023-02-24, PROTECTIVE STOP EXECUTED
2023-02-24, OPENING SHORT POSITION, Price: 23198.13
2023-02-25, SELL EXECUTED, Price: 23200.13, Size: 2.595587, Commission: 60.22
2023-02-25, SHORT STOP LOSS SET AT: 23664.13
2023-02-27, BUY EXECUTED, Price: 23664.13, Size: 2.595587, Commission: 61.42
2023-02-27, PROTECTIVE STOP EXECUTED
2023-02-27, OPENING LONG POSITION, Price: 23522.87
2023-02-28, BUY EXECUTED, Price: 23521.84, Size: 2.531568, Commission: 59.55
2023-02-28, LONG STOP LOSS SET AT: 23051.40
2023-03-03, SELL EXECUTED, Price: 23051.40, Size: 2.531568, Commission: 58.36
2023-03-03, PROTECTIVE STOP EXECUTED
2023-03-05, OPENING SHORT POSITION, Price: 22435.51
2023-03-06, SELL EXECUTED, Price: 22436.82, Size: 2.625094, Commission: 58.90
2023-03-06, SHORT STOP LOSS SET AT: 22885.55
2023-03-13, BUY EXECUTED, Price: 22885.55, Size: 2.625094, Commission: 60.08
2023-03-13, PROTECTIVE STOP EXECUTED
2023-03-13, OPENING LONG POSITION, Price: 24197.53
2023-03-14, BUY EXECUTED, Price: 24201.77, Size: 2.407140, Commission: 58.26
2023-03-14, LONG STOP LOSS SET AT: 23717.73
2023-04-20, CLOSING LONG POSITION, Price: 28245.99
2023-04-21, ORDER Canceled
2023-04-21, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2023-04-22, SELL EXECUTED, Price: 27265.90, Size: 2.407140, Commission: 65.63
2023-04-22, DISCRETIONARY EXIT COMPLETED
2023-04-27, OPENING LONG POSITION, Price: 29473.79
2023-04-28, BUY EXECUTED, Price: 29481.01, Size: 2.099249, Commission: 61.89
2023-04-28, LONG STOP LOSS SET AT: 28891.39
2023-05-01, SELL EXECUTED, Price: 28891.39, Size: 2.099249, Commission: 60.65
2023-05-01, PROTECTIVE STOP EXECUTED
2023-05-01, OPENING SHORT POSITION, Price: 28091.57
2023-05-02, SELL EXECUTED, Price: 28087.17, Size: 2.178328, Commission: 61.18
2023-05-02, SHORT STOP LOSS SET AT: 28648.92
2023-05-03, BUY EXECUTED, Price: 28680.49, Size: 2.178328, Commission: 62.48
2023-05-03, PROTECTIVE STOP EXECUTED
2023-07-09, OPENING LONG POSITION, Price: 30171.23
2023-07-10, BUY EXECUTED, Price: 30172.42, Size: 2.004711, Commission: 60.49
2023-07-10, LONG STOP LOSS SET AT: 29568.97
2023-07-18, SELL EXECUTED, Price: 29568.97, Size: 2.004711, Commission: 59.28
2023-07-18, PROTECTIVE STOP EXECUTED
2023-07-22, OPENING SHORT POSITION, Price: 29771.80
2023-07-23, SELL EXECUTED, Price: 29790.11, Size: 2.009279, Commission: 59.86
2023-07-23, SHORT STOP LOSS SET AT: 30385.91
2023-09-18, CLOSING SHORT POSITION, Price: 26754.28
2023-09-19, ORDER Canceled
2023-09-19, PROTECTIVE STOP CANCELLED - SUBMITTING MARKET EXIT
2023-09-20, BUY EXECUTED, Price: 27210.23, Size: 2.009279, Commission: 54.67
2023-09-20, DISCRETIONARY EXIT COMPLETED
2023-09-24, OPENING SHORT POSITION, Price: 26256.83
2023-09-25, SELL EXECUTED, Price: 26253.78, Size: 2.374790, Commission: 62.35
2023-09-25, SHORT STOP LOSS SET AT: 26778.85
2023-09-27, BUY EXECUTED, Price: 26778.85, Size: 2.374790, Commission: 63.59
2023-09-27, PROTECTIVE STOP EXECUTED
2023-10-15, OPENING LONG POSITION, Price: 27159.65
2023-10-16, BUY EXECUTED, Price: 27162.63, Size: 2.270574, Commission: 61.67
2023-10-16, LONG STOP LOSS SET AT: 26619.38
Backtest finished.
Final Portfolio Value: $161,884.74
Return: 61.88%

--- Strategy Performance Metrics ---

1. Returns Analysis
Total Return: 48.17%
Annualized Return: 11.71%

2. Risk-Adjusted Return
Sharpe Ratio: 1.51

3. Drawdown Analysis
Max Drawdown: 16.64%
Longest Drawdown Duration: 437 bars

4. Trade Analysis
Total Trades: 41
Winning Trades: 6 (14.63%)
Losing Trades: 34 (82.93%)
Average Win (PnL): 11474.83
Average Loss (PnL): -1338.62
Ratio Avg Win/Avg Loss: 8.57

5. System Quality
System Quality Number (SQN): 0.71
