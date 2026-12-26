import numpy as np
import pywt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. Prepare actual BTC-USD data
# ==========================================

prices = data["Close"].dropna().astype(float)

lookback = 30
wavelet = "db4"
level = 2

window = prices.iloc[-lookback:].to_numpy(
    dtype=np.float64,
    copy=True
)

dates = prices.iloc[-lookback:].index

n = len(window)

# Check maximum valid decomposition level
max_level = pywt.dwt_max_level(
    data_len=n,
    filter_len=pywt.Wavelet(wavelet).dec_len
)

level = min(level, max_level)

print(f"Wavelet: {wavelet}")
print(f"Decomposition level: {level}")
print(f"Window: {dates[0].date()} to {dates[-1].date()}")
print(f"Observations: {n}")

# ==========================================
# 2. DWT decomposition
# ==========================================

coeffs = pywt.wavedec(
    window,
    wavelet=wavelet,
    mode="symmetric",
    level=level
)

# Coefficient structure:
# coeffs[0] = A2
# coeffs[1] = D2
# coeffs[2] = D1

# ==========================================
# 3. Reconstruct individual components
# ==========================================

components = {}

component_names = (
    [f"A{level}"] +
    [f"D{i}" for i in range(level, 0, -1)]
)

for i, name in enumerate(component_names):

    component_coeffs = []

    for j, coefficient in enumerate(coeffs):

        if i == j:
            component_coeffs.append(
                coefficient.copy()
            )
        else:
            component_coeffs.append(
                np.zeros_like(coefficient)
            )

    reconstructed = pywt.waverec(
        component_coeffs,
        wavelet=wavelet,
        mode="symmetric"
    )

    components[name] = reconstructed[:n]

# ==========================================
# 4. Combined reconstruction and diagnostics
# ==========================================

approximation = components[f"A{level}"]

# Sum of all detail components
details = np.sum(
    np.vstack([
        components[f"D{i}"]
        for i in range(level, 0, -1)
    ]),
    axis=0
)

# Detrended series = original price - approximation
detrended = window - approximation

# Combined reconstruction
reconstruction = approximation + details

reconstruction_error = window - reconstruction

print("\nDWT reconstruction diagnostics:")
print(
    f"RMSE: "
    f"{np.sqrt(np.mean(reconstruction_error**2)):.10f}"
)
print(
    f"Maximum absolute error: "
    f"{np.max(np.abs(reconstruction_error)):.10f}"
)

print("\nDWT component statistics:")

for name, component in components.items():

    print(
        f"{name}: "
        f"Mean = {np.mean(component):.2f} | "
        f"Std = {np.std(component):.2f} | "
        f"Min = {np.min(component):.2f} | "
        f"Max = {np.max(component):.2f}"
    )

# ==========================================
# 5. Create two-panel visualization
# ==========================================

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=(
        "Original BTC-USD Price and DWT Approximation",
        "Detrended Price and Individual DWT Detail Components"
    ),
    row_heights=[0.45, 0.55]
)

# ------------------------------------------
# Panel 1: Original price and approximation
# ------------------------------------------

fig.add_trace(
    go.Scatter(
        x=dates,
        y=window,
        mode="lines",
        name="BTC-USD Close",
        line=dict(
            color="#00BFFF",
            width=2
        )
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=dates,
        y=approximation,
        mode="lines",
        name=f"DWT Approximation A{level}",
        line=dict(
            color="#FFD700",
            width=2.5,
            dash="dash"
        )
    ),
    row=1, col=1
)

# ------------------------------------------
# Panel 2: Detrended price and detail scales
# ------------------------------------------

fig.add_trace(
    go.Scatter(
        x=dates,
        y=detrended,
        mode="lines",
        name="Detrended BTC Price",
        line=dict(
            color="#FFFFFF",
            width=2.5
        )
    ),
    row=2, col=1
)

detail_colors = [
    "#FF4B4B",  # D2
    "#AB63FA"   # D1
]

for i in range(level, 0, -1):

    name = f"D{i}"

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=components[name],
            mode="lines",
            name=f"DWT {name}",
            line=dict(
                color=detail_colors[level-i],
                width=2
            )
        ),
        row=2, col=1
    )

# Zero reference line
fig.add_hline(
    y=0,
    line_dash="dot",
    line_color="white",
    opacity=0.5,
    row=2, col=1
)

# ==========================================
# 6. Layout
# ==========================================

fig.update_layout(
    title=dict(
        text=(
            "BTC-USD.CC | "
            "30-Day Rolling DWT Decomposition"
        ),
        y=0.99,
        x=0.5,
        xanchor="center",
        yanchor="top"
    ),
    template="plotly_dark",
    height=850,
    margin=dict(
        t=140,
        b=70
    ),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.04,
        xanchor="right",
        x=1
    )
)

fig.update_yaxes(
    title_text="Price (USD)",
    row=1,
    col=1
)

fig.update_yaxes(
    title_text="Deviation (USD)",
    row=2,
    col=1
)

fig.update_xaxes(
    title_text="Date",
    row=2,
    col=1
)

fig.show()
