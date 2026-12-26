import numpy as np
import pandas as pd
import pywt
import plotly.graph_objects as go

# ============================================================
# CONFIGURATION
# ============================================================

WAVELET = "db4"
LEVEL = 2
ROLLING_WINDOW = 30
PERSISTENCE = 3
EMA_PERIOD = 30
MODE = "symmetric"

# ============================================================
# PREPARE BTC DATA
# ============================================================

close = (
    pd.to_numeric(data["Close"], errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
    .astype("float64")
)

# ============================================================
# DWT A2 RECONSTRUCTION
# ============================================================

def reconstruct_a2(prices, wavelet, mode):

    prices = np.array(
        prices, dtype=np.float64, order="C", copy=True
    )

    a1, d1 = pywt.dwt(prices, wavelet, mode=mode)

    a1 = np.array(a1, dtype=np.float64, copy=True)
    d1 = np.array(d1, dtype=np.float64, copy=True)

    a2, d2 = pywt.dwt(a1, wavelet, mode=mode)

    a2 = np.array(a2, dtype=np.float64, copy=True)
    d2 = np.array(d2, dtype=np.float64, copy=True)

    # Reconstruct A2 without D2
    a1_rec = pywt.idwt(
        a2, np.zeros_like(d2), wavelet, mode=mode
    )

    a1_rec = np.array(
        a1_rec, dtype=np.float64, copy=True
    )[:len(a1)]

    # Reconstruct A2 without D1
    reconstructed = pywt.idwt(
        a1_rec, np.zeros_like(d1), wavelet, mode=mode
    )

    return np.array(
        reconstructed, dtype=np.float64, copy=True
    )[:len(prices)]


# ============================================================
# ROLLING DWT A2
# ============================================================

a2_values = pd.Series(
    np.nan, index=close.index, dtype="float64"
)

for i in range(ROLLING_WINDOW - 1, len(close)):

    window = close.iloc[
        i - ROLLING_WINDOW + 1:i + 1
    ].to_numpy(dtype=np.float64, copy=True)

    reconstructed = reconstruct_a2(
        window, WAVELET, MODE
    )

    a2_values.iloc[i] = reconstructed[-1]


# ============================================================
# DWT A2 PERSISTENCE
# ============================================================

a2_change = a2_values.diff()

bullish_dwt = (
    (a2_change > 0)
    .rolling(PERSISTENCE)
    .sum()
    .eq(PERSISTENCE)
)

bearish_dwt = (
    (a2_change < 0)
    .rolling(PERSISTENCE)
    .sum()
    .eq(PERSISTENCE)
)


# ============================================================
# EMA TREND FILTER
# ============================================================

ema = close.ewm(
    span=EMA_PERIOD,
    adjust=False
).mean()

bullish_trend = close > ema
bearish_trend = close < ema


# ============================================================
# EMA-CONFIRMED TRADING SIGNALS
# ============================================================

long_signal = bullish_dwt & bullish_trend
short_signal = bearish_dwt & bearish_trend

signals = pd.Series(
    0, index=close.index, dtype="int8"
)

signals.loc[long_signal] = 1
signals.loc[short_signal] = -1


# ============================================================
# RESULTS
# ============================================================

results = pd.DataFrame({
    "Close": close,
    "DWT_A2": a2_values,
    "A2_Change": a2_change,
    "EMA_30": ema,
    "Bullish_DWT": bullish_dwt,
    "Bearish_DWT": bearish_dwt,
    "Bullish_Trend": bullish_trend,
    "Bearish_Trend": bearish_trend,
    "Signal": signals
})

results = results.dropna(subset=["DWT_A2"])

results["Signal_Label"] = results["Signal"].map({
    1: "LONG",
    -1: "SHORT",
    0: "NEUTRAL"
})

print("\n========== EMA-CONFIRMED DWT SIGNALS ==========")
print(results.tail(15))

print("\n========== SIGNAL COUNTS ==========")
print(results["Signal_Label"].value_counts())


# ============================================================
# PLOT 1: BTC CLOSE AND EMA
# ============================================================

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["Close"],
    name="BTC Close",
    line=dict(color="#00D7FF", width=1.5)
))

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["EMA_30"],
    name="EMA 30",
    line=dict(color="#FFD700", width=2)
))

fig.update_layout(
    title="BTC Close vs EMA 30",
    template="plotly_dark",
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    hovermode="x unified"
)

fig.show()


# ============================================================
# PLOT 2: EMA-CONFIRMED LONG AND SHORT SIGNALS
# ============================================================

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["Close"],
    name="BTC Close",
    line=dict(color="#00D7FF", width=1.5)
))

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["Close"].where(results["Signal"] == 1),
    name="LONG",
    mode="markers",
    marker=dict(
        color="#00CC96",
        size=11,
        symbol="triangle-up"
    )
))

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["Close"].where(results["Signal"] == -1),
    name="SHORT",
    mode="markers",
    marker=dict(
        color="#FF4B4B",
        size=11,
        symbol="triangle-down"
    )
))

fig.update_layout(
    title="EMA-Confirmed DWT Long and Short Trading Signals",
    template="plotly_dark",
    xaxis_title="Date",
    yaxis_title="BTC Price (USD)",
    hovermode="x unified"
)

fig.show()
