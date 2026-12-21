import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. Prepare actual BTC-USD data
# ==========================================

prices = data["Close"].dropna().astype(float)

lookback = 30
num_components = 3

window = prices.iloc[-lookback:].values
dates = prices.iloc[-lookback:].index

x = np.arange(len(window))
n = len(window)

# ==========================================
# 2. Linear trend and detrending
# ==========================================

coefficients = np.polyfit(x, window, 1)
linear_trend = np.polyval(coefficients, x)

detrended = window - linear_trend

# ==========================================
# 3. Fourier decomposition
# ==========================================

fft_values = np.fft.fft(detrended)
frequencies = np.fft.fftfreq(n, d=1)

# Identify unique positive-frequency harmonics.
# Each positive frequency represents a conjugate
# pair in the full FFT for a real-valued signal.

positive_indices = np.where(frequencies > 0)[0]

positive_magnitudes = np.abs(fft_values[positive_indices])

# Select the strongest unique positive frequencies
ranked_positions = np.argsort(positive_magnitudes)[::-1]
selected_positions = ranked_positions[:num_components]

dominant_indices = positive_indices[selected_positions]

# ==========================================
# 4. Reconstruct individual harmonics
# ==========================================

harmonics = []
filtered_fft = np.zeros_like(fft_values)

for idx in dominant_indices:

    # Include both positive and negative frequency bins
    negative_idx = (-idx) % n

    component_fft = np.zeros_like(fft_values)

    component_fft[idx] = fft_values[idx]
    component_fft[negative_idx] = fft_values[negative_idx]

    # Reconstruct real-valued harmonic
    harmonic = np.fft.ifft(component_fft).real

    harmonics.append(harmonic)

    # Add component to combined reconstruction
    filtered_fft[idx] = fft_values[idx]
    filtered_fft[negative_idx] = fft_values[negative_idx]

# Combined Fourier reconstruction
reconstruction = np.fft.ifft(filtered_fft).real

# ==========================================
# 5. Print selected harmonic information
# ==========================================

print("Selected dominant Fourier harmonics:")

for i, idx in enumerate(dominant_indices):

    freq = frequencies[idx]
    magnitude = np.abs(fft_values[idx])

    print(
        f"Harmonic {i+1}: "
        f"Frequency = {freq:.4f} cycles/day | "
        f"Period = {1/freq:.2f} days | "
        f"Magnitude = {magnitude:.2f}"
    )

# ==========================================
# 6. Create visualization
# ==========================================

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    subplot_titles=(
        "Original BTC-USD Price and Linear Trend",
        "Detrended Price vs Fourier Reconstruction",
        "Individual Dominant Fourier Harmonics"
    ),
    row_heights=[0.35, 0.30, 0.35]
)

# ------------------------------------------
# Panel 1: Original price and linear trend
# ------------------------------------------

fig.add_trace(
    go.Scatter(
        x=dates,
        y=window,
        mode="lines",
        name="BTC-USD Close",
        line=dict(color="#00BFFF", width=2)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=dates,
        y=linear_trend,
        mode="lines",
        name="Linear Trend",
        line=dict(color="#FFD700", width=2, dash="dash")
    ),
    row=1, col=1
)

# ------------------------------------------
# Panel 2: Detrended price and reconstruction
# ------------------------------------------

fig.add_trace(
    go.Scatter(
        x=dates,
        y=detrended,
        mode="lines",
        name="Detrended Price",
        line=dict(color="#00CC96", width=2)
    ),
    row=2, col=1
)

fig.add_trace(
    go.Scatter(
        x=dates,
        y=reconstruction,
        mode="lines",
        name="Fourier Reconstruction",
        line=dict(color="#FFFFFF", width=2, dash="dash")
    ),
    row=2, col=1
)

fig.add_hline(
    y=0,
    line_dash="dot",
    line_color="white",
    opacity=0.5,
    row=2, col=1
)

# ------------------------------------------
# Panel 3: Individual dominant harmonics
# ------------------------------------------

harmonic_colors = ["#FF4B4B", "#AB63FA", "#FFA15A"]

for i, harmonic in enumerate(harmonics):

    idx = dominant_indices[i]
    freq = frequencies[idx]
    period = 1 / freq

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=harmonic,
            mode="lines",
            name=(
                f"Harmonic {i+1} "
                f"({period:.1f}-day period)"
            ),
            line=dict(
                color=harmonic_colors[i],
                width=2.5
            )
        ),
        row=3, col=1
    )

fig.add_hline(
    y=0,
    line_dash="dot",
    line_color="white",
    opacity=0.5,
    row=3, col=1
)

# ==========================================
# 7. Layout
# ==========================================

fig.update_layout(
    title=dict(
        text="BTC-USD.CC | Linear Detrending and Fourier Harmonics",
        y=0.99,
        x=0.5,
        xanchor="center",
        yanchor="top"
    ),
    template="plotly_dark",
    height=1100,
    margin=dict(t=150, b=70),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.04,
        xanchor="right",
        x=1
    )
)

fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
fig.update_yaxes(title_text="Deviation (USD)", row=2, col=1)
fig.update_yaxes(title_text="Amplitude (USD)", row=3, col=1)

fig.update_xaxes(title_text="Date", row=3, col=1)

Selected dominant Fourier harmonics:
Harmonic 1: Frequency = 0.0667 cycles/day | Period = 15.00 days | Magnitude = 13232.57
Harmonic 2: Frequency = 0.2333 cycles/day | Period = 4.29 days | Magnitude = 7425.06
Harmonic 3: Frequency = 0.2667 cycles/day | Period = 3.75 days | Magnitude = 7087.26

fig.show()
