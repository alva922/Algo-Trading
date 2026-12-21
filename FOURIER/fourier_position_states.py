import plotly.graph_objects as go
from plotly.subplots import make_subplots

buy_signals = df[df["Trading_Signal"] == "BUY"]
sell_signals = df[df["Trading_Signal"] == "SELL"]

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    row_heights=[0.50, 0.25, 0.25],
    subplot_titles=(
        "BTC-USD Price and Trading Signals",
        "Rolling Fourier Signal",
        "Portfolio Position State"
    )
)

# ==========================================
# Panel 1: Price and moving average
# ==========================================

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

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["SMA_30"],
        mode="lines",
        name="30-Day SMA",
        line=dict(color="#FFD700", width=1.5)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=buy_signals.index,
        y=buy_signals["Close"],
        mode="markers",
        name="BUY",
        marker=dict(
            color="#39FF14",
            size=12,
            symbol="triangle-up"
        )
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=sell_signals.index,
        y=sell_signals["Close"],
        mode="markers",
        name="SELL",
        marker=dict(
            color="#FF3B30",
            size=12,
            symbol="triangle-down"
        )
    ),
    row=1, col=1
)

# ==========================================
# Panel 2: Fourier signal
# ==========================================

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Fourier_Signal"],
        mode="lines",
        name="Fourier Signal",
        line=dict(color="#FFFFFF", width=1.5)
    ),
    row=2, col=1
)

fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="gray",
    row=2, col=1
)

# ==========================================
# Panel 3: Position state
# ==========================================

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Position"],
        mode="lines",
        name="Position",
        line=dict(color="#00CC96", width=2),
        fill="tozeroy",
        fillcolor="rgba(0,204,150,0.15)"
    ),
    row=3, col=1
)

fig.update_yaxes(
    title_text="Price (USD)",
    row=1, col=1
)

fig.update_yaxes(
    title_text="Fourier Signal",
    row=2, col=1
)

fig.update_yaxes(
    title_text="Position",
    tickmode="array",
    tickvals=[0, 1],
    ticktext=["FLAT", "LONG"],
    range=[-0.1, 1.1],
    row=3, col=1
)

fig.update_xaxes(
    title_text="Date",
    row=3, col=1
)

fig.update_layout(
    title=dict(
        text="BTC-USD.CC | Fourier-Based Trading Signals and Position States",
        x=0.5,
        xanchor="center"
    ),
    template="plotly_dark",
    height=1050,
    hovermode="x unified",
    margin=dict(t=120, b=60),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.03,
        xanchor="right",
        x=1
    )
)

fig.show()
