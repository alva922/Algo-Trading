import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. Reconstruction error
# ==========================================

reconstruction_error = detrended - reconstruction

# Absolute error
absolute_error = np.abs(reconstruction_error)

# Summary statistics
rmse = np.sqrt(np.mean(reconstruction_error**2))
mae = np.mean(absolute_error)

print(f"Reconstruction RMSE: {rmse:.2f} USD")
print(f"Reconstruction MAE:  {mae:.2f} USD")

# ==========================================
# 2. Create visualization
# ==========================================

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=(
        "Detrended BTC-USD Price vs Fourier Reconstruction",
        "Fourier Reconstruction Error"
    ),
    row_heights=[0.65, 0.35]
)

# Actual detrended signal
fig.add_trace(
    go.Scatter(
        x=dates,
        y=detrended,
        mode="lines",
        name="Detrended Price",
        line=dict(color="#00CC96", width=2)
    ),
    row=1, col=1
)

# Fourier reconstruction
fig.add_trace(
    go.Scatter(
        x=dates,
        y=reconstruction,
        mode="lines",
        name="Fourier Reconstruction",
        line=dict(color="#FFD700", width=2, dash="dash")
    ),
    row=1, col=1
)

# Reconstruction error
fig.add_trace(
    go.Scatter(
        x=dates,
        y=reconstruction_error,
        mode="lines",
        name="Reconstruction Error",
        line=dict(color="#FF4B4B", width=2),
        fill="tozeroy",
        fillcolor="rgba(255,75,75,0.15)"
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

# ==========================================
# 3. Layout
# ==========================================

fig.update_layout(
    title=dict(
        text="BTC-USD.CC | Fourier Reconstruction Accuracy",
        y=0.99,
        x=0.5,
        xanchor="center",
        yanchor="top"
    ),
    template="plotly_dark",
    height=850,
    margin=dict(t=130, b=70),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.04,
        xanchor="right",
        x=1
    )
)

fig.update_yaxes(title_text="Deviation (USD)", row=1, col=1)
fig.update_yaxes(title_text="Error (USD)", row=2, col=1)
fig.update_xaxes(title_text="Date", row=2, col=1)

fig.show()
