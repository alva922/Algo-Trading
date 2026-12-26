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
MODE = "symmetric"

# ============================================================
# PREPARE BTC CLOSE DATA
# ============================================================

close = (
    pd.to_numeric(data["Close"], errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
    .astype("float64")
)

# ============================================================
# ROLLING DWT A2 RECONSTRUCTION
# ============================================================

def reconstruct_a2(prices, wavelet, mode):

    prices = np.array(
        prices, dtype=np.float64, order="C", copy=True
    )

    # Level 1 decomposition
    a1, d1 = pywt.dwt(prices, wavelet, mode=mode)

    a1 = np.array(a1, dtype=np.float64, copy=True)
    d1 = np.array(d1, dtype=np.float64, copy=True)

    # Level 2 decomposition
    a2, d2 = pywt.dwt(a1, wavelet, mode=mode)

    a2 = np.array(a2, dtype=np.float64, copy=True)
    d2 = np.array(d2, dtype=np.float64, copy=True)

    # Reconstruct A2 only, removing D2
    a1_reconstructed = pywt.idwt(
        a2,
        np.zeros_like(d2),
        wavelet,
        mode=mode
    )

    a1_reconstructed = np.array(
        a1_reconstructed, dtype=np.float64, copy=True
    )[:len(a1)]

    # Remove D1 and reconstruct the A2 approximation
    reconstructed = pywt.idwt(
        a1_reconstructed,
        np.zeros_like(d1),
        wavelet,
        mode=mode
    )

    reconstructed = np.array(
        reconstructed, dtype=np.float64, copy=True
    )[:len(prices)]

    return reconstructed


# ============================================================
# CALCULATE ROLLING A2
# ============================================================

a2_values = pd.Series(
    np.nan, index=close.index, dtype="float64"
)

for i in range(ROLLING_WINDOW - 1, len(close)):

    window = close.iloc[
        i - ROLLING_WINDOW + 1:i + 1
    ].to_numpy(dtype=np.float64, copy=True)

    a2 = reconstruct_a2(
        window,
        WAVELET,
        MODE
    )

    # Latest reconstructed A2 value
    a2_values.iloc[i] = a2[-1]


# ============================================================
# A2 DIRECTION AND PERSISTENCE
# ============================================================

a2_change = a2_values.diff()

# Three consecutive positive or negative A2 changes
bullish_persistence = (
    (a2_change > 0)
    .rolling(PERSISTENCE)
    .sum()
    .eq(PERSISTENCE)
)

bearish_persistence = (
    (a2_change < 0)
    .rolling(PERSISTENCE)
    .sum()
    .eq(PERSISTENCE)
)

# Signal: +1 bullish, -1 bearish, 0 neutral
signal = pd.Series(0, index=close.index, dtype="int8")

signal.loc[bullish_persistence] = 1
signal.loc[bearish_persistence] = -1

# ============================================================
# RESULTS
# ============================================================

results = pd.DataFrame({
    "Close": close,
    "A2": a2_values,
    "A2_Change": a2_change,
    "Signal": signal
}).dropna(subset=["A2"])

print("\n========== DWT A2 PERSISTENCE SIGNAL ==========")
print(results.tail(10))

print("\nSignal counts:")
print(results["Signal"].value_counts().sort_index())

# ============================================================
# PLOT 1: BTC CLOSE AND DWT A2
# ============================================================

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["Close"],
    name="BTC Close",
    line=dict(color="#00D7FF", width=3.5)
))

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["A2"],
    name="Rolling DWT A2",
    line=dict(color="#FFD700", width=2)
))

fig.update_layout(
    title="BTC Close vs Rolling DWT A2 Approximation",
    template="plotly_dark",
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    hovermode="x unified"
)

fig.show()

# ============================================================
# PLOT 2: A2 PERSISTENCE SIGNAL
# ============================================================

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["A2"],
    name="DWT A2",
    line=dict(color="#FFD700", width=2)
))

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["A2"].where(results["Signal"] == 1),
    name="Bullish Persistence",
    mode="markers",
    marker=dict(color="#00CC96", size=7, symbol="triangle-up")
))

fig.add_trace(go.Scatter(
    x=results.index,
    y=results["A2"].where(results["Signal"] == -1),
    name="Bearish Persistence",
    mode="markers",
    marker=dict(color="#FF4B4B", size=7, symbol="triangle-down")
))

fig.update_layout(
    title="DWT A2 Persistence Signal (3 Consecutive Changes)",
    template="plotly_dark",
    xaxis_title="Date",
    yaxis_title="A2 Value",
    hovermode="x unified"
)

fig.show()
