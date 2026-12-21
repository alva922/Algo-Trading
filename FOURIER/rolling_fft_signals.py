
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. Configuration
# ==========================================

LOOKBACK = 30
NUM_COMPONENTS = 3
TREND_PERIOD = 30

# ==========================================
# 2. Prepare data
# ==========================================

df = data[["Close"]].dropna().copy()
df.index = pd.to_datetime(df.index)

df["SMA_30"] = df["Close"].rolling(
    window=TREND_PERIOD
).mean()

# ==========================================
# 3. Strategy-faithful Fourier calculation
# ==========================================

def fourier_analysis(prices, num_components=3):

    prices = np.asarray(prices, dtype=float)

    if len(prices) < LOOKBACK:
        return np.nan, np.nan

    x = np.arange(len(prices))

    # Linear detrending
    coefficients = np.polyfit(x, prices, 1)
    linear_trend = np.polyval(coefficients, x)
    detrended = prices - linear_trend

    # FFT decomposition
    fft_values = np.fft.fft(detrended)

    magnitudes = np.abs(fft_values).copy()
    magnitudes[0] = -np.inf

    # Select the largest individual FFT bins,
    # matching the original strategy implementation
    dominant_indices = np.argsort(magnitudes)[-num_components:]

    filtered_fft = np.zeros_like(fft_values)
    filtered_fft[dominant_indices] = fft_values[dominant_indices]

    reconstruction = np.fft.ifft(filtered_fft).real

    signal = reconstruction[-1]
    signal_trend = reconstruction[-1] - reconstruction[-2]

    return signal, signal_trend


# ==========================================
# 4. Calculate rolling Fourier signals
# ==========================================

signals = np.full(len(df), np.nan)
signal_trends = np.full(len(df), np.nan)

prices = df["Close"].to_numpy()

for i in range(LOOKBACK - 1, len(df)):

    window = prices[i - LOOKBACK + 1:i + 1]

    signal, signal_trend = fourier_analysis(
        window,
        num_components=NUM_COMPONENTS
    )

    signals[i] = signal
    signal_trends[i] = signal_trend

df["Fourier_Signal"] = signals
df["Fourier_Trend"] = signal_trends

# ==========================================
# 5. Generate directional conditions
# ==========================================

df["Previous_Fourier_Signal"] = df["Fourier_Signal"].shift(1)

df["Bullish_Condition"] = (
    (df["Fourier_Trend"] > 0) &
    (df["Previous_Fourier_Signal"] < 0) &
    (df["Close"] > df["SMA_30"])
)

df["Bearish_Condition"] = (
    (df["Fourier_Trend"] < 0) &
    (df["Previous_Fourier_Signal"] > 0) &
    (df["Close"] < df["SMA_30"])
)

# ==========================================
# 6. Plot rolling Fourier signal
# ==========================================

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    row_heights=[0.50, 0.25, 0.25],
    subplot_titles=(
        "BTC-USD Closing Price and 30-Day SMA",
        "Rolling Fourier Signal",
        "Fourier Signal Trend"
    )
)

# Price
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Close"],
        mode="lines",
        name="BTC-USD Close",
        line=dict(color="#00BFFF", width=1.5)
    ),
    row=1, col=1
)

# SMA
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["SMA_30"],
        mode="lines",
        name="30-Day SMA",
        line=dict(color="#FFD700", width=2)
    ),
    row=1, col=1
)

# Bullish conditions
bullish = df[df["Bullish_Condition"]]

fig.add_trace(
    go.Scatter(
        x=bullish.index,
        y=bullish["Close"],
        mode="markers",
        name="Bullish Condition",
        marker=dict(
            color="#39FF14",
            size=10,
            symbol="triangle-up"
        )
    ),
    row=1, col=1
)

# Bearish conditions
bearish = df[df["Bearish_Condition"]]

fig.add_trace(
    go.Scatter(
        x=bearish.index,
        y=bearish["Close"],
        mode="markers",
        name="Bearish Condition",
        marker=dict(
            color="#FF3B30",
            size=10,
            symbol="triangle-down"
        )
    ),
    row=1, col=1
)

# Fourier signal
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Fourier_Signal"],
        mode="lines",
        name="Fourier Signal",
        line=dict(color="#FFFFFF", width=1.6)
    ),
    row=2, col=1
)

fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="gray",
    row=2, col=1
)

# Fourier signal trend
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Fourier_Trend"],
        mode="lines",
        name="Fourier Signal Trend",
        line=dict(color="#FF9F43", width=1.3)
    ),
    row=3, col=1
)

fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="gray",
    row=3, col=1
)

# ==========================================
# 7. Layout
# ==========================================

fig.update_layout(
    title=dict(
        text="BTC-USD.CC | Rolling Fourier Trading Signals",
        x=0.5,
        xanchor="center"
    ),
    template="plotly_dark",
    height=1050,
    hovermode="x unified",
    margin=dict(t=110, b=60),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    )
)

fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
fig.update_yaxes(title_text="Signal", row=2, col=1)
fig.update_yaxes(title_text="Signal Change", row=3, col=1)
fig.update_xaxes(title_text="Date", row=3, col=1)

fig.show()

# ==========================================
# 8. Signal statistics
# ==========================================

print("========== ROLLING FOURIER SIGNALS ==========")
print(f"Observations: {len(df)}")
print(f"Valid Fourier signals: {df['Fourier_Signal'].notna().sum()}")
print(f"Bullish conditions: {df['Bullish_Condition'].sum()}")
print(f"Bearish conditions: {df['Bearish_Condition'].sum()}")

========== ROLLING FOURIER SIGNALS ==========
Observations: 1096
Valid Fourier signals: 1067
Bullish conditions: 74
Bearish conditions: 91
