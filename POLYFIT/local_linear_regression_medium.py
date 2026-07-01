#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.chdir(r'YOUR PATH')    # Set working directory


# In[3]:


#EODHD APIs

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from eodhd import APIClient
import mplfinance as mpf

# --- PARAMETERS ---
symbol = "PLTR"
start_date = "2025-01-02"
end_date = "2026-02-04"


# --- DOWNLOAD PRICE DATA FROM EODHD ---

api = APIClient("YOUR API CODE")
#raw = client.get_end_of_day_historical_stock_market_data(symbol, start=start_date, end=end_date)

resp = api.get_eod_historical_stock_market_data(symbol = symbol, period='d', from_date = start_date, to_date = end_date, order='a')
dfvx = pd.DataFrame(resp)
#dfvx.tail()

data = pd.DataFrame(resp)
data['date'] = pd.to_datetime(data['date'])
data.set_index('date', inplace=True)
data = data[['open', 'high', 'low', 'close','volume']].rename(columns=str.title)  # Align with OHLC naming
data.sort_index(inplace=True)

data.tail()


# In[5]:


data.info()


# In[7]:


# Plot candlesticks
mpf.plot(
    data,
    type='candle',
    volume=True,
    title='PLTR Stock Data', figratio=(16, 9),figscale=1.5,
    style='yahoo'
)


# In[11]:


import quantstats as qs
pltr = qs.utils.download_returns('PLTR')
pltr = pltr.loc['2025-01-02':'2026-02-04']

print('\nPLTR Daily Returns Plot:\n')
qs.plots.daily_returns(pltr,benchmark='SPY')



# In[13]:


print('\nPLTR Daily Returns Histogram')
qs.plots.histogram(pltr, resample = 'D')


# In[15]:


print('\nPLTR Cumulative Returns Plot\n')
qs.plots.returns(pltr)


# In[19]:


print("PLTR's kurtosis: ", qs.stats.kurtosis(pltr).round(2))


# In[21]:


print("PLTR's skewness: ", qs.stats.skew(pltr).round(2))


# In[23]:


print("PLTR's Standard Deviation: ", pltr.std().round(3))


# In[27]:


from sklearn.linear_model import LinearRegression

# Loading data from ^GSPC
sp500 = qs.utils.download_returns('^GSPC')
sp500 = sp500.loc[start_date:end_date]

# Removing indexes
sp500_no_index = sp500.reset_index(drop = True)
pltr_no_index = pltr.reset_index(drop = True)

# Fitting linear relation among PLTR's returns and Benchmark
X = sp500_no_index.values.reshape(-1,1)
y = pltr_no_index.values.reshape(-1,1)

linreg = LinearRegression().fit(X, y)

beta = linreg.coef_[0]
alpha = linreg.intercept_
print('\n')
print('PLTR beta: ', beta.round(3))
print('\nPLTR alpha: ', alpha.round(3))


# In[29]:


datal = pd.DataFrame(resp)
datal['date'] = pd.to_datetime(datal['date'])

df=datal.copy()

datal.tail()


# In[31]:


N=1


# In[33]:


import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Time index
df["t"] = np.arange(len(df))

X = df[["t"]]
y = df["close"]

poly = PolynomialFeatures(degree=N)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

df["poly_fit"] = model.predict(X_poly)


# In[35]:


import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

# Actual prices
plt.plot(df["date"], df["close"],
         label="Actual Price",
         color="black",
         linewidth=1.5)

# Polynomial predictions
plt.plot(df["date"], df["poly_fit"],
         label="Polynomial Regression (deg=1)",
         color="blue",
         linewidth=2)

plt.title("PLTR: Actual Price vs Global First-Order Polynomial Regression Prediction")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.legend()
plt.grid(alpha=0.7)
plt.tight_layout()
plt.show()


# In[37]:


from sklearn.metrics import r2_score
y_test=df["close"]
y_preds=df["poly_fit"]
r2=r2_score(y_test, y_preds)
r2


from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_test, y_preds)
mae


from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test,
y_preds)
rmse=np.sqrt(mse)
rmse


from sklearn.metrics import mean_absolute_percentage_error
mape=mean_absolute_percentage_error(y_test, y_preds)
mape


# In[39]:


# First derivative (slope)
df["reg_slope"] = df["poly_fit"].diff()

# Entry & exit rules
df["reg_long_signal"] = (
    (df["close"] > df["poly_fit"]) &
    (df["reg_slope"] > 0)
)

df["position"] = df["reg_long_signal"].astype(int)

df["entry"] = (df["position"] == 1) & (df["position"].shift(1) == 0)
df["exit"] = (df["position"] == 0) & (df["position"].shift(1) == 1)


# In[41]:


import matplotlib.pyplot as plt

plt.figure(figsize=(13, 6))

# Price
plt.plot(df["date"], df["close"],
         label="Price",
         color="black",
         linewidth=1.5,alpha=0.6)

# Laplace filter
plt.plot(df["date"], df["poly_fit"],
         label="Poly Fit Trend Filter",
         color="blue",
         linewidth=2)

# Entry signals
plt.scatter(df.loc[df["entry"], "date"],
            df.loc[df["entry"], "close"],
            marker="^",
            color="green",
            s=90,
            label="Long Entry")

# Exit signals
plt.scatter(df.loc[df["exit"], "date"],
            df.loc[df["exit"], "close"],
            marker="v",
            color="red",
            s=90,
            label="Exit")

# Highlight time in position
plt.fill_between(
    df["date"],
    df["close"].min(),
    df["close"].max(),
    where=df["position"] == 1,
    color="green",
    alpha=0.08,
    transform=plt.gca().get_xaxis_transform(),
    #label="In Position"
)

plt.title("PLTR – Poly Fit Deg=1 Trading Signals")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# In[45]:


import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Assume df has a 'close' column
window = None  # Expanding window; use an integer for rolling window
degree = 1     # Linear regression

# Store regression predictions
df["poly_fit"] = np.nan

for i in range(3, len(df)):
    if window:
        start = max(0, i-window)
    else:
        start = 0  # expanding window

    X = np.arange(start, i).reshape(-1, 1)
    y = df["close"].iloc[start:i].values

    # Fit regression
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)

    # Predict for current point only
    X_current = poly.transform(np.array([[i]]))
    df.at[i, "poly_fit"] = model.predict(X_current)


# Calculate slope
df["reg_slope"] = df["poly_fit"].diff()

#Compute the first derivative of the regression line, which tells you whether the trend is upward or downward.

#Positive slope means uptrend, negative slope = downtrend.

# Entry & exit signals
df["reg_long_signal"] = (df["close"] > df["poly_fit"]) & (df["reg_slope"] > 0)
df["position"] = df["reg_long_signal"].astype(int)
df["entry"] = (df["position"] == 1) & (df["position"].shift(1) == 0)
df["exit"] = (df["position"] == 0) & (df["position"].shift(1) == 1)



# In[47]:


import matplotlib.pyplot as plt

plt.figure(figsize=(13, 6))

# Price
plt.plot(df["date"], df["close"],
         label="Price",
         color="black",
         linewidth=1.5,alpha=0.6)

# Laplace filter
plt.plot(df["date"], df["poly_fit"],
         label="Poly Fit Trend Filter",
         color="blue",
         linewidth=2)

# Entry signals
plt.scatter(df.loc[df["entry"], "date"],
            df.loc[df["entry"], "close"],
            marker="^",
            color="green",
            s=90,
            label="Long Entry")

# Exit signals
plt.scatter(df.loc[df["exit"], "date"],
            df.loc[df["exit"], "close"],
            marker="v",
            color="red",
            s=90,
            label="Exit")

# Highlight time in position
plt.fill_between(
    df["date"],
    df["close"].min(),
    df["close"].max(),
    where=df["position"] == 1,
    color="green",
    alpha=0.08,
    transform=plt.gca().get_xaxis_transform(),
    #label="In Position"
)

plt.title("PLTR – Bias-Free Poly Fit Deg=1 Trading Signals")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# In[49]:


# Transaction cost per trade
transaction_cost = 0.001  # 0.1% per trade

# Compute daily returns
df["daily_return"] = df["close"].pct_change().fillna(0)

# Build position from entry/exit signals
df["position_from_signals"] = 0
for i in range(1, len(df)):
    if df.at[i, "entry"]:
        df.at[i, "position_from_signals"] = 1
    elif df.at[i, "exit"]:
        df.at[i, "position_from_signals"] = 0
    else:
        df.at[i, "position_from_signals"] = df.at[i - 1, "position_from_signals"]


# In[51]:


# Strategy daily returns
df["strategy_return"] = df["daily_return"] * df["position_from_signals"]

# Detect trades for transaction costs
df["trade"] = df["entry"].astype(int) + df["exit"].astype(int)

# Apply transaction costs
df["strategy_return_tc"] = df["strategy_return"] - df["trade"] * transaction_cost

# Cumulative returns
df["cum_strategy"] = (1 + df["strategy_return"]).cumprod()
df["cum_strategy_tc"] = (1 + df["strategy_return_tc"]).cumprod()
df["cum_buy_hold"] = (1 + df["daily_return"]).cumprod()

total_return_strategy_tc = df["cum_strategy_tc"].iloc[-1] - 1
total_return_buy_hold = df["cum_buy_hold"].iloc[-1] - 1

print(f"Total Return - Poly Fit Strategy (with cost): {total_return_strategy_tc:.2%}")
print(f"Total Return - Buy & Hold: {total_return_buy_hold:.2%}")



# In[53]:


import matplotlib.pyplot as plt

plt.figure(figsize=(13, 6))

plt.plot(df["date"], df["cum_buy_hold"],
         label="Buy & Hold",
         color="orange",
         linewidth=2)

plt.plot(df["date"], df["cum_strategy"],
         label="Poly Fit Long-Only Strategy",
         color="green",
         linewidth=2)

plt.plot(df["date"], df["cum_strategy_tc"],
         label="Poly Fit Long-Only + Transaction Costs",
         color="blue",
         linewidth=2)

plt.title("PLTR Backtest: Poly Fit Strategy vs Buy & Hold")
plt.xlabel("Date")
plt.ylabel("Cumulative Returns ($)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# In[55]:


# --- Total Return ---
total_return_strategy = df["cum_strategy_tc"].iloc[-1] - 1
total_return_bh = df["cum_buy_hold"].iloc[-1] - 1

# --- CAGR / Annualized Return ---
days = len(df)
annual_factor = 252 / days
cagr_strategy = (1 + total_return_strategy) ** annual_factor - 1
cagr_bh = (1 + total_return_bh) ** annual_factor - 1

# --- Annualized Volatility ---
vol_strategy = df["strategy_return_tc"].std() * np.sqrt(252)
vol_bh = df["daily_return"].std() * np.sqrt(252)

# --- Sharpe Ratio (assume rf=0) ---
sharpe_strategy = cagr_strategy / vol_strategy
sharpe_bh = cagr_bh / vol_bh

# --- Max Drawdown ---
def max_drawdown(cum_returns):
    roll_max = cum_returns.cummax()
    drawdown = (cum_returns - roll_max) / roll_max
    return drawdown.min()

mdd_strategy = max_drawdown(df["cum_strategy_tc"])
mdd_bh = max_drawdown(df["cum_buy_hold"])

# --- Print results ---
print("=== Strategy Performance Metrics ===")
print(f"Total Return: {total_return_strategy:.2%}")
print(f"CAGR: {cagr_strategy:.2%}")
print(f"Annualized Volatility: {vol_strategy:.2%}")
print(f"Sharpe Ratio: {sharpe_strategy:.2f}")
print(f"Max Drawdown: {mdd_strategy:.2%}")

print("\n=== Buy & Hold Metrics ===")
print(f"Total Return: {total_return_bh:.2%}")
print(f"CAGR: {cagr_bh:.2%}")
print(f"Annualized Volatility: {vol_bh:.2%}")
print(f"Sharpe Ratio: {sharpe_bh:.2f}")
print(f"Max Drawdown: {mdd_bh:.2%}")



# In[57]:


# Identify trades
trades = df[df["position"].diff().abs() == 1].index

trade_returns = []

for i in range(0, len(trades), 2):
    entry = trades[i]
    exit_ = trades[i+1] if i+1 < len(trades) else len(df)-1
    trade_ret = (df["close"].iloc[exit_] / df["close"].iloc[entry]) - 1
    trade_returns.append(trade_ret)

trade_returns = np.array(trade_returns)
win_rate = np.mean(trade_returns > 0)
avg_trade_ret = np.mean(trade_returns)

print(f"Number of Trades: {len(trade_returns)}")
print(f"Win Rate: {win_rate:.2%}")
print(f"Average Trade Return: {avg_trade_ret:.2%}")


# In[59]:


import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Assume df has a 'close' column
# -------------------------
# 1. Split data into in-sample (IS) and out-of-sample (OOS)
split_ratio = 0.5
split_index = int(len(df) * split_ratio)

df_is = df.iloc[:split_index].copy()
df_oos = df.iloc[split_index:].copy().reset_index(drop=True)  # reset index to avoid alignment issues

# Combine IS + OOS for regression input
full_close = pd.concat([df_is["close"], df_oos["close"]]).reset_index(drop=True)

# -------------------------
# 2. Apply expanding-window regression to OOS
window = None  # expanding window
degree = 1     # linear regression

df_oos["poly_fit"] = np.nan

for i in range(split_index, len(full_close)):
    # Determine start of window
    if window:
        start = max(0, i - window)
    else:
        start = 0  # expanding window uses all past data

    X = np.arange(start, i).reshape(-1, 1)
    y = full_close.iloc[start:i].values

    # Fit linear regression
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)

    # Predict only for the current OOS point
    X_current = poly.transform(np.array([[i]]))
    df_oos.at[i - split_index, "poly_fit"] = model.predict(X_current)[0]  # take scalar

# -------------------------
# 3. Calculate slope and handle NaNs
df_oos["reg_slope"] = df_oos["poly_fit"].diff().fillna(0)

# -------------------------
# 4. Define long signals and positions
df_oos["reg_long_signal"] = (df_oos["close"] > df_oos["poly_fit"]) & (df_oos["reg_slope"] > 0)
df_oos["position"] = df_oos["reg_long_signal"].astype(int)

# Entry & exit points
df_oos["entry"] = (df_oos["position"] == 1) & (df_oos["position"].shift(1) == 0)
df_oos["exit"] = (df_oos["position"] == 0) & (df_oos["position"].shift(1) == 1)

# -------------------------
# Optional: check first few rows
print(df_oos[["close", "poly_fit", "reg_slope", "reg_long_signal", "position", "entry", "exit"]].head(10))



# In[61]:


transaction_cost = 0.001
df_oos["daily_return"] = df_oos["close"].pct_change().fillna(0)
df_oos["strategy_return"] = df_oos["daily_return"] * df_oos["position"]

# Detect trades
df_oos["trade"] = df_oos["position"].diff().abs()
df_oos["strategy_return"] -= df_oos["trade"] * transaction_cost

# Cumulative returns
df_oos["cum_strategy"] = (1 + df_oos["strategy_return"]).cumprod()
df_oos["cum_buy_hold"] = (1 + df_oos["daily_return"]).cumprod()

# Visualization

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(df_oos["date"], df_oos["cum_buy_hold"], label="Buy & Hold", color="orange")
plt.plot(df_oos["date"], df_oos["cum_strategy"], label="PolyReg Deg=1 OOS", color="blue")
plt.title("Out-of-Sample Test")
plt.xlabel("Date")
plt.ylabel("Cumulative Returns")
plt.legend()
plt.grid(alpha=0.6)
plt.tight_layout()
plt.show()


# In[63]:


# --- Total Return ---
total_return_strategy = df_oos["cum_strategy"].iloc[-1] - 1
total_return_bh = df_oos["cum_buy_hold"].iloc[-1] - 1

# --- CAGR / Annualized Return ---
days = len(df)
annual_factor = 252 / days
cagr_strategy = (1 + total_return_strategy) ** annual_factor - 1
cagr_bh = (1 + total_return_bh) ** annual_factor - 1

# --- Annualized Volatility ---
vol_strategy = df_oos["strategy_return"].std() * np.sqrt(252)
vol_bh = df_oos["daily_return"].std() * np.sqrt(252)

# --- Sharpe Ratio (assume rf=0) ---
sharpe_strategy = cagr_strategy / vol_strategy
sharpe_bh = cagr_bh / vol_bh

# --- Max Drawdown ---
def max_drawdown(cum_returns):
    roll_max = cum_returns.cummax()
    drawdown = (cum_returns - roll_max) / roll_max
    return drawdown.min()

mdd_strategy = max_drawdown(df_oos["cum_strategy"])
mdd_bh = max_drawdown(df_oos["cum_buy_hold"])

# --- Print results ---
print("=== Strategy Performance Metrics ===")
print(f"Total Return: {total_return_strategy:.2%}")
print(f"CAGR: {cagr_strategy:.2%}")
print(f"Annualized Volatility: {vol_strategy:.2%}")
print(f"Sharpe Ratio: {sharpe_strategy:.2f}")
print(f"Max Drawdown: {mdd_strategy:.2%}")

print("\n=== Buy & Hold Metrics ===")
print(f"Total Return: {total_return_bh:.2%}")
print(f"CAGR: {cagr_bh:.2%}")
print(f"Annualized Volatility: {vol_bh:.2%}")
print(f"Sharpe Ratio: {sharpe_bh:.2f}")
print(f"Max Drawdown: {mdd_bh:.2%}")


# In[ ]:




