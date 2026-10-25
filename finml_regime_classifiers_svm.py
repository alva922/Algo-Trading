import os
os.chdir(r'YOUR_PATH')    # Set working directory

#!pip install requests numpy pandas yfinance matplotlib scikit-learn seaborn scipy statsmodels

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import requests
import seaborn as sns
from scipy.stats import probplot
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss

from scipy.stats import (
    jarque_bera,
    normaltest,
    shapiro,
    skew,
    kurtosis
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

START_DATE = "1990-01-01"
END_DATE = "2026-10-20"

raw = yf.download(
    "^VIX",
    start=START_DATE,
    end=END_DATE,
    auto_adjust=False,
    progress=False
)

if raw.empty:
    raise RuntimeError("No VIX data downloaded. Check your internet connection.")

# Handle yfinance's single-ticker MultiIndex columns
if isinstance(raw.columns, pd.MultiIndex):
    if "^VIX" in raw.columns.get_level_values(-1):
        raw.columns = raw.columns.get_level_values(0)
    else:
        raw.columns = raw.columns.get_level_values(0)

if "Close" not in raw.columns:
    raise RuntimeError("The downloaded data does not contain a Close column.")

data = raw[["Close"]].rename(columns={"Close": "vix"}).copy()
data["vix"] = pd.to_numeric(data["vix"], errors="coerce")
data = data.dropna()
data = data[~data.index.duplicated(keep="last")].sort_index()

data.tail()

# Single plot
plt.figure(figsize=(14, 6))
plt.plot(data.index,data["vix"])
plt.xlabel("Date")
plt.ylabel("VIX Index")
plt.grid()
plt.show()

url = f"https://eodhd.com/api/eod/{EODHD_SYMBOL}"
API_TOKEN="YOUR API KEY"
EODHD_SYMBOL = "VIX.INDX"

params = {    "api_token": API_TOKEN,    "from": START_DATE,    "to": END_DATE,    "period": "d",    "order": "a",    "fmt": "json"}

response = requests.get(url, params=params, timeout=60)

if response.status_code != 200:
    raise RuntimeError(
        f"EODHD request failed: HTTP {response.status_code}\n"
        f"Response: {response.text[:1000]}\n"
        "Verify the symbol and your API subscription."    )

records = response.json()

if not isinstance(records, list) or not records:
    raise RuntimeError(
        "EODHD returned no daily records. Verify the symbol "
        "and API access before proceeding."    )

raw_eodhd = pd.DataFrame(records)

if not {"date", "close"}.issubset(raw_eodhd.columns):
    raise RuntimeError(
        "Unexpected EODHD response. Returned columns: "
        f"{raw_eodhd.columns.tolist()}"    )

data_eodhd = raw_eodhd[["date", "close"]].copy()
data_eodhd["date"] = pd.to_datetime(data_eodhd["date"])
data_eodhd["close"] = pd.to_numeric(
    data_eodhd["close"], errors="coerce")

data_eodhd = data_eodhd.rename(
    columns={"close": "vix_eodhd"}
).set_index("date")
data_eodhd.index.name = "date"
data_eodhd = data_eodhd.dropna()
data_eodhd = data_eodhd[
    ~data_eodhd.index.duplicated(keep="last")
].sort_index()

# ---------------------------------------------------------
# Compare historical coverage
# ---------------------------------------------------------

print("=" * 65)
print("VIX HISTORICAL DATA COVERAGE")
print("=" * 65)

coverage = pd.DataFrame({
    "Provider": ["yfinance", "EODHD"],
    "First date": [
        data_yf.index.min().date(),
        data_eodhd.index.min().date()
    ],
    "Last date": [
        data_yf.index.max().date(),     data_eodhd.index.max().date()],
    "Observations": [len(data_yf), len(data_eodhd)]})

print(coverage.to_string(index=False))

# ---------------------------------------------------------
# Align observations by trading date
# ---------------------------------------------------------

comparison = data_yf.join(data_eodhd, how="inner").dropna()

if comparison.empty:
    raise RuntimeError(
        "No overlapping dates between providers. "
        "Check the EODHD ticker and returned history."
    )

comparison["difference"] = (
    comparison["vix_eodhd"] - comparison["vix_yfinance"]
)

comparison["absolute_difference"] = comparison["difference"].abs()

comparison["absolute_pct_difference"] = (
    comparison["absolute_difference"]
    / comparison["vix_yfinance"].abs().replace(0, np.nan)
    * 100
)

# ---------------------------------------------------------
# Numerical agreement metrics
# ---------------------------------------------------------

yf_close = comparison["vix_yfinance"]
eod_close = comparison["vix_eodhd"]

mae = mean_absolute_error(yf_close, eod_close)
rmse = np.sqrt(mean_squared_error(yf_close, eod_close))
corr = yf_close.corr(eod_close)

metrics = pd.Series({
    "Matched observations": len(comparison),
    "Exact close matches": int(
        np.isclose(yf_close, eod_close, rtol=0, atol=1e-8).sum()
    ),
    "Mean absolute difference": mae,
    "Root mean squared difference": rmse,
    "Mean signed difference (EODHD - yfinance)": (
        eod_close - yf_close
    ).mean(),
    "Maximum absolute difference": comparison[
        "absolute_difference"
    ].max(),
    "Mean absolute percentage difference (%)": (
        comparison["absolute_pct_difference"].mean()
    ),
    "Pearson correlation": corr
})

print("\n" + "=" * 65)
print("EODHD VS YFINANCE: PRICE AGREEMENT")
print("=" * 65)
print(metrics.to_string())

print("\nLargest discrepancies:")
print(
    comparison.reindex(
        comparison["absolute_difference"]
        .nlargest(10).index
    )[
        [
            "vix_yfinance",
            "vix_eodhd",
            "difference",
            "absolute_pct_difference"
        ]
    ].to_string()
)

# ---------------------------------------------------------
# 7. Plot both providers and their differences
# ---------------------------------------------------------

fig, axes = plt.subplots(
    3, 1, figsize=(15, 12), dpi=150, sharex=True
)

axes[0].plot(
    comparison.index, comparison["vix_yfinance"],
    label="yfinance", linewidth=1
)
axes[0].plot(
    comparison.index, comparison["vix_eodhd"],
    label="EODHD", linewidth=1, alpha=0.8
)
axes[0].set_title("VIX Daily Close: EODHD vs yfinance")
axes[0].set_ylabel("VIX")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(
    comparison.index, comparison["difference"],
    linewidth=0.8
)
axes[1].axhline(0, linestyle="--", linewidth=1)
axes[1].set_title("Daily Close Difference (EODHD − yfinance)")
axes[1].set_ylabel("Difference")
axes[1].grid(alpha=0.25)

axes[2].plot(
    comparison.index,
    comparison["absolute_pct_difference"],
    linewidth=0.8
)
axes[2].set_title("Absolute Percentage Difference")
axes[2].set_ylabel("Difference (%)")
axes[2].set_xlabel("Date")
axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 8. Prepare data for your existing SVM workflow
# ---------------------------------------------------------

# Each provider retains its own observations and date coverage.
data_yf_model = data_yf.rename(
    columns={"vix_yfinance": "vix"}
).copy()

data_eodhd_model = data_eodhd.rename(
    columns={"vix_eodhd": "vix"}
).copy()

# Use these separately with the same feature engineering,
# target definition, chronological split and SVM grid search.
print("\nData ready for modeling:")
print(f"yfinance: {len(data_yf_model):,} observations")
print(f"EODHD:    {len(data_eodhd_model):,} observations")
print(f"Matched:  {len(comparison):,} observations")

# ---------------------------------------------------------
# Calculate distribution statistics
# ---------------------------------------------------------

vix = data["vix"].dropna()

skewness = skew(vix, bias=False)
excess_kurtosis = kurtosis(vix, fisher=True, bias=False)
pearson_kurtosis = excess_kurtosis + 3
jb_stat, jb_pvalue = jarque_bera(vix)

stats = pd.Series({
    "Observations": len(vix),
    "Mean": vix.mean(),
    "Median": vix.median(),
    "Standard deviation": vix.std(),
    "Minimum": vix.min(),
    "Maximum": vix.max(),
    "Skewness": skewness,
    "Excess kurtosis": excess_kurtosis,
    "Pearson kurtosis": pearson_kurtosis,
    "Jarque-Bera statistic": jb_stat,
    "Jarque-Bera p-value": jb_pvalue
})

print("VIX Distribution Diagnostics")
print("=" * 45)
print(stats.to_string(float_format=lambda x: f"{x:,.6f}"))

# ---------------------------------------------------------
# 2. Visualize distribution characteristics
# ---------------------------------------------------------

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Histogram and density
sns.histplot(
    vix, bins=60, kde=True, stat="density",
    ax=axes[0]
)
axes[0].axvline(
    vix.mean(), color="red", linestyle="--",
    label=f"Mean = {vix.mean():.2f}"
)
axes[0].axvline(
    vix.median(), color="green", linestyle=":",
    label=f"Median = {vix.median():.2f}"
)
axes[0].set_title("VIX Distribution")
axes[0].set_xlabel("VIX Index")
axes[0].legend()

# Boxplot to highlight extreme observations
sns.boxplot(x=vix, ax=axes[1])
axes[1].set_title("VIX Boxplot")
axes[1].set_xlabel("VIX Index")

# Normal Q-Q plot
probplot(vix, dist="norm", plot=axes[2])
axes[2].set_title("VIX Normal Q-Q Plot")
axes[2].set_xlabel("Theoretical normal quantiles")
axes[2].set_ylabel("Observed VIX quantiles")

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Statistical tests for VIX normality
# ---------------------------------------------------------

vix = data["vix"].dropna().to_numpy()
n = len(vix)

# Jarque-Bera test
jb_stat, jb_p = jarque_bera(vix)

# D'Agostino-Pearson omnibus normality test
dp_stat, dp_p = normaltest(vix)

# Shapiro-Wilk test
# For very large samples, use a reproducible random subset
rng = np.random.default_rng(42)
shapiro_sample = (
    rng.choice(vix, size=5000, replace=False)
    if n > 5000 else vix
)
sw_stat, sw_p = shapiro(shapiro_sample)

# ---------------------------------------------------------
# Results table
# ---------------------------------------------------------

results = pd.DataFrame({
    "Test": [
        "Jarque-Bera",
        "D'Agostino-Pearson",
        "Shapiro-Wilk"],
    "Statistic": [
        jb_stat,dp_stat,sw_stat],
    "p-value": [
        jb_p,
        dp_p,
        sw_p
    ],
    "Conclusion (5%)": [
        "Non-normal" if jb_p < 0.05 else "Do not reject normality",
        "Non-normal" if dp_p < 0.05 else "Do not reject normality",
        "Non-normal" if sw_p < 0.05 else "Do not reject normality" ]})

print("VIX Normality Tests")
print("=" * 75)
print(results.to_string(
    index=False,
    formatters={
        "Statistic": "{:.6f}".format, "p-value": "{:.4e}".format }))

print(f"\nTotal VIX observations: {n:,}")
if n > 5000:
    print(
        "Shapiro-Wilk was applied to a reproducible random "
        "sample of 5,000 observations.")

vix = data["vix"].dropna()
vix_change = vix.pct_change().dropna()

for name, series in [
    ("VIX levels", vix),
    ("VIX daily percentage changes", vix_change)]:
    result = adfuller(series, autolag="AIC")

    print(f"\n{name}")
    print(f"ADF statistic: {result[0]:.4f}")
    print(f"p-value:       {result[1]:.6g}")
    print(f"5% critical value: {result[4]['5%']:.4f}")

for name, series in [
    ("VIX levels", data["vix"].dropna()),
    (
        "VIX daily percentage changes", data["vix"].pct_change().dropna() * 100
    )]:
    statistic, p_value, lags, critical_values = kpss(
        series,    regression="c",  nlags="auto")

    print(f"\n{name}")
    print(f"KPSS statistic: {statistic:.4f}")
    print(f"p-value: {p_value:.4f}")
    print(f"Lags used: {lags}")
    print(f"5% critical value: {critical_values['5%']:.4f}")

    if p_value < 0.05:
        print("Conclusion: Reject stationarity at 5%.")
    else:
        print("Conclusion: Fail to reject stationarity at 5%.")

# ---------------------------------------------------------
# Calculate features
# ---------------------------------------------------------

data["vix_momentum_5d"] = data["vix"].pct_change(5) * 100
data["vix_momentum_20d"] = data["vix"].pct_change(20) * 100
data["vix_ma20"] = data["vix"].rolling(20).mean()
data["distance_ma20"] = (    data["vix"] / data["vix_ma20"] - 1) * 100

FEATURES = [
    "vix",   #Current volatility level
    "vix_momentum_5d",  # Short-term volatility direction and magnitude
    "vix_momentum_20d", # Medium-term volatility direction and magnitude
    "distance_ma20"  # Current volatility relative to its recent average
]  
#Notice that vix_ma20 is not included directly. 
#It is used internally to calculate distance_ma20, but the model receives the relative distance rather than the raw moving average.

# ---------------------------------------------------------
# Plot feature engineering results
# ---------------------------------------------------------

fig, axes = plt.subplots(    4, 1,    figsize=(15, 13),    sharex=True)

# VIX level and moving average
axes[0].plot(    data.index, data["vix"],    label="VIX Close",    linewidth=1.2)
axes[0].plot(
    data.index, data["vix_ma20"],
    label="20-Day Moving Average",
    linewidth=1.2
)
axes[0].set_title("VIX Level and 20-Day Moving Average")
axes[0].set_ylabel("VIX")
axes[0].legend(loc="upper left")
axes[0].grid(True, alpha=0.3)

# 5-day momentum
axes[1].plot(    data.index, data["vix_momentum_5d"],    linewidth=0.9)
axes[1].axhline(0, linestyle="--", linewidth=1)
axes[1].set_title("VIX 5-Day Momentum")
axes[1].set_ylabel("Change (%)")
axes[1].grid(True, alpha=0.3)

# 20-day momentum
axes[2].plot(    data.index, data["vix_momentum_20d"],    linewidth=0.9)
axes[2].axhline(0, linestyle="--", linewidth=1)
axes[2].set_title("VIX 20-Day Momentum")
axes[2].set_ylabel("Change (%)")
axes[2].grid(True, alpha=0.3)

# Distance from moving average
axes[3].plot(    data.index, data["distance_ma20"],    linewidth=0.9)
axes[3].axhline(0, linestyle="--", linewidth=1)
axes[3].set_title("VIX Distance from 20-Day Moving Average")
axes[3].set_ylabel("Distance (%)")
axes[3].set_xlabel("Date")
axes[3].grid(True, alpha=0.3)

fig.suptitle(    "VIX Feature Engineering for Volatility Regime Classification",
    fontsize=15,    y=1.01)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Feature correlation analysis
# ---------------------------------------------------------

corr_features = [
    "vix",
    "vix_momentum_5d",
    "vix_momentum_20d",
    "distance_ma20"]

corr_matrix = data[corr_features].corr()

print(corr_matrix.round(3))

Price               vix  vix_momentum_5d  vix_momentum_20d  distance_ma20
                                                                    
vix               1.000            0.214             0.387          0.312
vix_momentum_5d   0.214            1.000             0.495          0.793
vix_momentum_20d  0.387            0.495             1.000          0.790
distance_ma20     0.312            0.793             0.790          1.000

# ---------------------------------------------------------
# Feature correlation heatmap
# ---------------------------------------------------------

corr_matrix = data[corr_features].corr()

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(
    corr_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(corr_features)))
ax.set_yticks(range(len(corr_features)))

ax.set_xticklabels(corr_features, rotation=45, ha="right")
ax.set_yticklabels(corr_features)

for i in range(len(corr_features)):
    for j in range(len(corr_features)):
        ax.text(
            j,            i,            f"{corr_matrix.iloc[i, j]:.2f}",            ha="center",            va="center"        )

ax.set_title("Correlation Between VIX Features")

fig.colorbar(im, ax=ax, label="Pearson Correlation")

plt.tight_layout()
plt.show()

HORIZON = 5

# ---------------------------------------------------------
# Define the future volatility-regime target
# ---------------------------------------------------------
# Target: average VIX over the next HORIZON trading sessions.
# The current session is excluded from the future window.

future_values = pd.concat(
    [
        data["vix"].shift(-step)
        for step in range(1, HORIZON + 1)
    ],    axis=1)

data["future_mean_vix"] = future_values.mean(axis=1)

data.loc[   
    future_values.isna().any(axis=1),
    "future_mean_vix"
] = np.nan #Remove incomplete future horizons
#This ensures that the future average is only retained when all future observations required for the target are available.

data = data.dropna(
    subset=FEATURES + ["future_mean_vix"]
).copy() # Remove rows with missing features or targets

TEST_SIZE = 0.20

# ---------------------------------------------------------
# Chronological train/test split
# ---------------------------------------------------------

split_idx = int(len(data) * (1 - TEST_SIZE))

train = data.iloc[:split_idx].copy()
test = data.iloc[split_idx:].copy()

# Purge training observations whose future target windows
# overlap the beginning of the test period.
if len(train) <= HORIZON:
    raise RuntimeError("Not enough training observations.")

train = train.iloc[:-HORIZON].copy()

# Determine regime thresholds using the outer training set only.
q_low, q_high = train["future_mean_vix"].quantile(
    [1 / 3, 2 / 3]
)

def assign_regime(values):
    return np.select(
        [
            values <= q_low,
            values <= q_high        ],
        [
            "Low",
            "Normal"        ],
        default="High"    )

train["regime"] = assign_regime(train["future_mean_vix"])
test["regime"] = assign_regime(test["future_mean_vix"])

X_train = train[FEATURES]
y_train = train["regime"]

X_test = test[FEATURES]
y_test = test["regime"]

print("=" * 65)
print("VIX REGIME CLASSIFICATION")
print("=" * 65)

print(f"Training observations: {len(train):,}")
print(f"Testing observations:  {len(test):,}")

print(
    "Training period:",    train.index.min().date(),    "to",    train.index.max().date())

print(
    "Testing period: ",    test.index.min().date(),    "to",    test.index.max().date())

print(f"\nForecast horizon: {HORIZON} trading sessions")

print(
    f"Training-only thresholds: "
    f"Low <= {q_low:.2f}, "
    f"Normal <= {q_high:.2f}, "
    f"High > {q_high:.2f}"
)

print("\nTraining class distribution:")
print(
    y_train.value_counts(normalize=True)
    .reindex(CLASS_ORDER, fill_value=0)
    .round(3)
)

print("\nTest class distribution:")
print(
    y_test.value_counts(normalize=True)    .reindex(CLASS_ORDER, fill_value=0)    .round(3))

# ---------------------------------------------------------
# Build and tune the SVM using time-series CV
# ---------------------------------------------------------

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(        kernel="rbf",  class_weight="balanced",  decision_function_shape="ovr"))])

param_grid = {   "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.001, 0.01, 0.1, 1]}

# The gap helps prevent overlapping forward-target windows
# between the end of each training fold and validation fold.
cv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

search = GridSearchCV(estimator=pipeline,param_grid=param_grid,scoring="f1_macro",
    cv=cv,n_jobs=-1, refit=True, error_score="raise")

search.fit(X_train, y_train)
model = search.best_estimator_

print("\nBest parameters:", search.best_params_)
print("Best time-series CV macro F1:", round(search.best_score_, 4))

# ---------------------------------------------------------
# Evaluate on the untouched test period
# ---------------------------------------------------------

predictions = model.predict(X_test)

print("\nOut-of-sample classification report:\n")
print(classification_report(    y_test,    predictions,    labels=CLASS_ORDER,    digits=3,    zero_division=0))

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Balanced accuracy:", round(balanced_accuracy_score(y_test, predictions), 4))
print("Macro F1:", round(f1_score(
    y_test,    predictions,    label=CLASS_ORDER,    average="macro",    zero_division=0), 4))

# Store predictions with their original dates
predicted = pd.Series(predictions, index=y_test.index, name="predicted_regime")
actual = y_test.astype(str)
correct = actual.eq(predicted)

print(f"Correct classifications: {correct.sum():,} / {len(correct):,}")
print(f"Misclassified observations: {(~correct).sum():,}")

# ---------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------

cm = confusion_matrix(y_test, predictions, labels=CLASS_ORDER)

fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_ORDER)
disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)

ax.set_title(    "VIX Future-Regime Classification\nOut-of-Sample Confusion Matrix",
    fontsize=14,    fontweight="bold")
ax.set_xlabel("Predicted regime")
ax.set_ylabel("Actual regime")

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Improved two-dimensional SVM decision boundaries
# ---------------------------------------------------------
# X-axis: current VIX level
# Y-axis: distance from the 20-day moving average
#
# All four model features are supplied to predict().
# The two unplotted features are fixed at their training medians.
#
# This is a two-dimensional slice of a four-feature classifier.

FEATURE_X = "vix"
FEATURE_Y = "distance_ma20"

# Use training ranges to define the plotting domain.
# Quantiles reduce the influence of extreme observations.
x_min, x_max = X_train[FEATURE_X].quantile([0.01, 0.99])
y_min, y_max = X_train[FEATURE_Y].quantile([0.01, 0.99])

x_pad = max((x_max - x_min) * 0.08, 0.1)
y_pad = max((y_max - y_min) * 0.08, 0.1)

xx, yy = np.meshgrid(
    np.linspace(x_min - x_pad, x_max + x_pad, 400),
    np.linspace(y_min - y_pad, y_max + y_pad, 400)
)

# Hold the remaining features at representative training values.
base_values = X_train.median()
grid = pd.DataFrame(np.tile(base_values.to_numpy(), (xx.size, 1)), columns=FEATURES)

# Change only the two plotted features.
grid[FEATURE_X] = xx.ravel()
grid[FEATURE_Y] = yy.ravel()

# Critical fix: grid retains every feature used during model.fit().
grid_predictions = model.predict(grid)

class_codes = pd.Categorical(
    grid_predictions,    categories=CLASS_ORDER,
    ordered=True).codes.reshape(xx.shape)

# Distinct background colors for the predicted classes.
region_cmap = ListedColormap(["#A8C9F0", "#FFE0A3", "#F0A3A3"])

fig, ax = plt.subplots(figsize=(13, 9))

# Predicted classification regions
ax.contourf(    xx,    yy,    class_codes,    levels=[-0.5, 0.5, 1.5, 2.5],    cmap=region_cmap,    alpha=0.62)

# Boundaries between predicted classes
ax.contour(xx, yy, class_codes, levels=[0.5, 1.5], colors="#303030", linewidths=2.0)

# Correct and incorrect out-of-sample observations
for regime in CLASS_ORDER:
    mask = actual.eq(regime)
    correct_mask = mask & correct

    ax.scatter(        test.loc[correct_mask, FEATURE_X],        test.loc[correct_mask, FEATURE_Y],        c=COLORS[regime],        s=34,        alpha=0.80,        edgecolors="white",        linewidths=0.5,        zorder=3    )

# Highlight every misclassification with a black cross
ax.scatter(    test.loc[~correct, FEATURE_X],    test.loc[~correct, FEATURE_Y],    c="black",    marker="x",    s=78,    linewidths=1.7,    label="Misclassified",    zorder=5)

# Custom legend
legend_handles = [
    Line2D(        [0], [0],        marker="o",        linestyle="none",        markerfacecolor=COLORS[regime],        markeredgecolor="white",        markersize=9,        label=f"Actual {regime} (correct)"    )
    for regime in CLASS_ORDER
]

legend_handles.extend([
    Line2D([0], [0], color="#303030", linewidth=2, label="Decision boundaries"),
    Line2D(        [0], [0],        marker="x",        color="black",
        linestyle="none",        markersize=9,        markeredgewidth=1.7,        label="Misclassified"    )])

ax.legend(handles=legend_handles, title="Out-of-sample observations", loc="best", framealpha=0.95)

ax.set_title(
    "VIX Regime Classification: SVM Decision Boundaries\n"
    "Actual test labels with misclassification markers",
    fontsize=15,
    fontweight="bold",
    pad=14
)
ax.set_xlabel("Current VIX level", fontsize=12)
ax.set_ylabel("VIX distance from 20-day moving average (%)", fontsize=12)
ax.grid(alpha=0.15)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Actual vs predicted regimes through time
# ---------------------------------------------------------

regime_to_num = {"Low": 0, "Normal": 1, "High": 2}
actual_num = actual.map(regime_to_num)
pred_num = predicted.map(regime_to_num)

fig, ax = plt.subplots(figsize=(15, 6))

# Actual future regimes
ax.step(    y_test.index,    actual_num,    where="post",    color="#263238",
    linewidth=1.8,    label="Actual future regime",    zorder=3)

# Predicted future regimes
ax.step(    y_test.index,    pred_num,    where="post",    color="#E67E22",
    linewidth=1.5,    linestyle="--",    label="Predicted regime",    zorder=4)

# Highlight intervals where predictions disagree with actual labels.
# Use intervals between adjacent observations.
for i in range(len(y_test) - 1):
    if not correct.iloc[i]:
        ax.axvspan(y_test.index[i], y_test.index[i + 1], color="red", alpha=0.12, linewidth=0)

ax.set_yticks([0, 1, 2])
ax.set_yticklabels(CLASS_ORDER)
ax.set_title("Actual vs Predicted Future VIX Regimes", fontsize=14, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Volatility regime")
ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Per-class recall and precision
# ---------------------------------------------------------

report = classification_report(
    y_test,
    predictions,
    labels=CLASS_ORDER,
    output_dict=True,
    zero_division=0
)

metrics = pd.DataFrame({
    regime: {
        "Precision": report[regime]["precision"],
        "Recall": report[regime]["recall"],
        "F1-score": report[regime]["f1-score"]
    }
    for regime in CLASS_ORDER
}).T

ax = metrics.plot(kind="bar", figsize=(10, 6), ylim=(0, 1), width=0.78)
ax.set_title("Out-of-Sample Performance by VIX Regime", fontsize=14, fontweight="bold")
ax.set_xlabel("Actual regime")
ax.set_ylabel("Score")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.25)
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()

print("\nPer-class performance:")
print(metrics.round(3))

!pip install scikit-plot

import matplotlib.cm as cm

# Fix deprecated SciPy interpolation

scipy.interp = np.interp

if not hasattr(cm, "get_cmap"):
    cm.get_cmap = matplotlib.colormaps.__getitem__

# Fix Matplotlib colormap compatibility
if not hasattr(cm, "get_cmap"):
    cm.get_cmap = matplotlib.colormaps.__getitem__

# Compatibility patch for older libraries using np.in1d
if not hasattr(np, "in1d"):
    np.in1d = np.isin

# Import Scikit-plot after applying patches
import scikitplot as skplt

# ---------------------------------------------------------
# Scikit-plot: normalized confusion matrix
# ---------------------------------------------------------

skplt.metrics.plot_confusion_matrix( y_test, predictions, normalize=True, figsize=(8, 6),
    title="VIX Regime Classification - Normalized Confusion Matrix")

plt.tight_layout()
plt.show()

# Time-series cross-validation

tscv = TimeSeriesSplit( n_splits=5, gap=HORIZON)

#Define the SVM classifier

SVC(  kernel="rbf", class_weight="balanced", decision_function_shape="ovr")

#Build the preprocessing and classification pipeline

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(    kernel="rbf", class_weight="balanced",
        decision_function_shape="ovr",    probability=True, random_state=42 )) ])
#Tune the hyperparameters using GridSearchCV

grid_search = GridSearchCV( estimator=pipeline, param_grid=param_grid, cv=tscv, scoring="f1_macro",    n_jobs=-1, verbose=1)

grid_search.fit(X_train, y_train)

#Retrieve the best model

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test) 

Fitting 5 folds for each of 20 candidates, totalling 100 fits

print("Best parameters:", grid_search.best_params_)
print("Best CV Macro F1:", grid_search.best_score_)

Best parameters: {'svm__C': 10, 'svm__gamma': 0.001}
Best CV Macro F1: 0.8259405258454781

print("SVM probability setting:",
      best_model.named_steps["svm"].probability)

print("Pipeline supports predict_proba:",
      hasattr(best_model, "predict_proba"))

SVM probability setting: True
Pipeline supports predict_proba: True

#Generate OOS predictions

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)

print("Probability matrix shape:", y_proba.shape)
print("Regime classes:", best_model.classes_)

Probability matrix shape: (1849, 3)
Regime classes: ['High' 'Low' 'Normal']

skplt.metrics.plot_roc(
    y_test, y_proba, plot_micro=False, plot_macro=False, figsize=(8, 6))

plt.title("VIX Regime Classification - ROC Curves")
plt.tight_layout()
plt.grid()
plt.show()

skplt.metrics.plot_precision_recall( y_test, y_proba, figsize=(8, 6))

plt.title("VIX Regime Classification - Precision-Recall Curves")
plt.tight_layout()
plt.grid()
plt.show()    

from sklearn.model_selection import learning_curve

# ---------------------------------------------------------
# Learning Curve: VIX SVM Regime Classification
# ---------------------------------------------------------

train_sizes, train_scores, cv_scores = learning_curve(
    estimator=best_model,    X=X_train,    y=y_train,    cv=tscv,    scoring="f1_macro",
    train_sizes=np.linspace(0.2, 1.0, 5),    n_jobs=-1,   shuffle=False)

# Calculate mean and standard deviation
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)

cv_mean = np.mean(cv_scores, axis=1)
cv_std = np.std(cv_scores, axis=1)

# ---------------------------------------------------------
# Plot
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(    train_sizes,    train_mean,    marker="o",
    label="Training Macro F1")

plt.plot(    train_sizes,
    cv_mean,    marker="o",
    label="Time-Series CV Macro F1")

plt.fill_between(    train_sizes,    train_mean - train_std,
    train_mean + train_std,    alpha=0.15)

plt.fill_between(    train_sizes,
    cv_mean - cv_std,    cv_mean + cv_std,    alpha=0.15)

plt.title("Learning Curves - VIX SVM Regime Classification")
plt.xlabel("Number of Training Observations")
plt.ylabel("Macro F1 Score")
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Cumulative Gains Curves
# ---------------------------------------------------------

classes = best_model.classes_

plt.figure(figsize=(10, 6))

for i, cls in enumerate(classes):
    y_binary = (np.asarray(y_test) == cls).astype(int)
    order = np.argsort(y_proba[:, i])[::-1]

    y_sorted = y_binary[order]
    cumulative_gains = np.cumsum(y_sorted) / y_binary.sum()
    population_fraction = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

    plt.plot(        population_fraction,
        cumulative_gains,        label=f"{cls} Regime")

plt.plot([0, 1], [0, 1], "--", label="Random Selection")

plt.title("Cumulative Gains Curves - VIX SVM")
plt.xlabel("Fraction of Test Observations Selected")
plt.ylabel("Fraction of Actual Regime Captured")
plt.xlim(0, 1)
plt.ylim(0, 1.02)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Lift Curves
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

for i, cls in enumerate(classes):
    y_binary = (np.asarray(y_test) == cls).astype(int)

    if y_binary.sum() == 0:
        continue

    order = np.argsort(y_proba[:, i])[::-1]
    y_sorted = y_binary[order]

    cumulative_gains = np.cumsum(y_sorted) / y_binary.sum()
    population_fraction = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

    lift = cumulative_gains / population_fraction

    plt.plot(        population_fraction,        lift,        label=f"{cls} Regime"    )

plt.axhline(1, linestyle="--", label="Random Selection (Lift = 1)")

plt.title("Lift Curves - VIX SVM")
plt.xlabel("Fraction of Test Observations Selected")
plt.ylabel("Lift")
plt.xlim(0, 1)
plt.ylim(bottom=0)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

from sklearn.metrics import roc_curve

# ---------------------------------------------------------
# KS Statistic - VIX SVM Regime Classification
# ---------------------------------------------------------

classes = best_model.classes_
y_test_array = np.asarray(y_test)

ks_results = {}

fig, axes = plt.subplots(    1, len(classes),    figsize=(16, 5),    sharey=True)

for i, cls in enumerate(classes):
    # One regime vs all other regimes
    y_binary = (y_test_array == cls).astype(int)
    probabilities = y_proba[:, i]

    # Calculate cumulative distributions through ROC components
    fpr, tpr, thresholds = roc_curve(y_binary, probabilities)

    # KS = maximum difference between the two cumulative distributions
    ks_values = tpr - fpr
    max_idx = np.argmax(ks_values)

    ks_stat = ks_values[max_idx]
    ks_threshold = thresholds[max_idx]

    ks_results[cls] = {        "KS Statistic": ks_stat,        "Optimal Probability Threshold": ks_threshold}

    # Plot TPR and FPR
    axes[i].plot(    thresholds[1:],        tpr[1:],        label="TPR (Regime captured)")
    axes[i].plot(        thresholds[1:],
        fpr[1:],        label="FPR (Other regimes flagged)")
    axes[i].set_title(f"{cls} Regime - KS = {ks_stat:.3f}")
    axes[i].set_xlabel("Probability Threshold")
    axes[i].set_ylabel("Cumulative Rate")
    axes[i].grid(alpha=0.3)
    axes[i].legend()

plt.suptitle("KS Statistic - VIX SVM Regime Classification", y=1.03)
plt.tight_layout()
plt.show()

# Print KS statistics
print("\nKS STATISTICS BY REGIME")
print("=" * 45)

for cls, result in ks_results.items():
    print(
        f"{cls:8s} | "
        f"KS = {result['KS Statistic']:.4f} | "
        f"Threshold = "
        f"{result['Optimal Probability Threshold']:.4f}")

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

# ---------------------------------------------------------
# Calibration Curves - VIX SVM Regime Classification
# ---------------------------------------------------------

classes = best_model.classes_
y_test_array = np.asarray(y_test)

fig, axes = plt.subplots(1, len(classes), figsize=(16, 5))

for i, cls in enumerate(classes):
    # One-vs-rest actual outcomes and predicted probabilities
    y_binary = (y_test_array == cls).astype(int)
    probabilities = y_proba[:, i]

    # Calculate calibration curve
    prob_true, prob_pred = calibration_curve(
        y_binary,        probabilities, n_bins=10,       strategy="quantile")

    # Brier score for this class
    brier = brier_score_loss(y_binary, probabilities)

    # Plot
    axes[i].plot(   prob_pred,    prob_true,        marker="o",
        label=f"{cls} (Brier = {brier:.4f})")

    axes[i].plot(        [0, 1], [0, 1],
        linestyle="--",        color="gray",
        label="Perfect calibration")

    axes[i].set_title(f"{cls} Regime")
    axes[i].set_xlabel("Mean Predicted Probability")
    axes[i].set_ylabel("Observed Frequency")
    axes[i].set_xlim(0, 1)
    axes[i].set_ylim(0, 1)
    axes[i].grid(alpha=0.3)
    axes[i].legend()

plt.suptitle("Calibration Curves - VIX SVM Regime Classification")
plt.tight_layout()
plt.show()

#Basic Imports

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score
)

# ---------------------------------------------------------
# Scale features without data leakage
# ---------------------------------------------------------

scaler_cluster = StandardScaler()

X_train_scaled = scaler_cluster.fit_transform(X_train)
X_test_scaled = scaler_cluster.transform(X_test)

# ---------------------------------------------------------
# K-means Elbow Plot
# ---------------------------------------------------------

k_values = range(1, 11)
inertias = []
silhouette_scores = []

for k in k_values:
    kmeans = KMeans( n_clusters=k, random_state=42, n_init=10    )

    train_clusters = kmeans.fit_predict(X_train_scaled)
    inertias.append(kmeans.inertia_)

    # Silhouette is undefined for a single cluster
    if k >= 2:
        silhouette_scores.append(
            silhouette_score(X_train_scaled, train_clusters)        )

# Elbow plot
plt.figure(figsize=(9, 5))
plt.plot(list(k_values), inertias, marker="o")

plt.title("K-means Elbow Plot - VIX Features")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Within-Cluster Sum of Squares (Inertia)")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Silhouette score plot
plt.figure(figsize=(9, 5))
plt.plot(
    list(range(2, 11)),
    silhouette_scores,
    marker="o"
)

plt.title("Silhouette Scores - K-means")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 11))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Fit K-means with 3 clusters
# ---------------------------------------------------------

N_CLUSTERS = 3

kmeans_3 = KMeans(n_clusters=N_CLUSTERS,random_state=42,n_init=10)

train_clusters_3 = kmeans_3.fit_predict(X_train_scaled)
test_clusters_3 = kmeans_3.predict(X_test_scaled)

print("Training observations:", len(train_clusters_3))
print("Test observations:", len(test_clusters_3))
print("Cluster sizes on test data:")
print(pd.Series(test_clusters_3).value_counts().sort_index())

# ---------------------------------------------------------
# PCA: Fit on training data, transform test data
# ---------------------------------------------------------

pca = PCA(n_components=2)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(
    "\nPCA explained variance:"
)
print(f"PC1: {pca.explained_variance_ratio_[0]:.2%}")
print(f"PC2: {pca.explained_variance_ratio_[1]:.2%}")
print(
    f"Combined: {pca.explained_variance_ratio_.sum():.2%}"
)

# ---------------------------------------------------------
# PCA 2D Plot: K-means Clusters
# ---------------------------------------------------------

plt.figure(figsize=(10, 7))

for cluster_id in range(N_CLUSTERS):
    mask = test_clusters_3 == cluster_id

    plt.scatter(        X_test_pca[mask, 0], X_test_pca[mask, 1],
        alpha=0.6,     s=22,        label=f"Cluster {cluster_id}")

plt.title("PCA 2D Projection - VIX K-means Clusters")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# PCA 2D Plot: Actual VIX Regimes
# ---------------------------------------------------------

y_test_array = np.asarray(y_test)

plt.figure(figsize=(10, 7))

for regime in ["Low", "Normal", "High"]:
    mask = y_test_array == regime

    if mask.any():
        plt.scatter(X_test_pca[mask, 0],            X_test_pca[mask, 1],            alpha=0.6,            s=22,            label=f"{regime} Regime"        )

plt.title("PCA 2D Projection - Actual VIX Regimes")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Cluster Scores Against the 3 Actual Regimes
# ---------------------------------------------------------

cluster_scores = {
    "Adjusted Rand Index": adjusted_rand_score(
        y_test_array, test_clusters_3
    ),
    "Normalized Mutual Information": normalized_mutual_info_score(
        y_test_array, test_clusters_3
    ),
    "Homogeneity": homogeneity_score(
        y_test_array, test_clusters_3
    ),
    "Completeness": completeness_score(
        y_test_array, test_clusters_3
    ),
    "V-measure": v_measure_score(
        y_test_array, test_clusters_3
    ),
    "Test Silhouette Score": silhouette_score(
        X_test_scaled, test_clusters_3)}

print("\nK-MEANS CLUSTERING SCORES")
print("=" * 48)

for metric, score in cluster_scores.items():
    print(f"{metric:<34} {score:.4f}")

# ---------------------------------------------------------
# Compare Cluster Assignments with Actual Regimes
# ---------------------------------------------------------

comparison = pd.crosstab(
    pd.Series(y_test_array, name="Actual Regime"),
    pd.Series(test_clusters_3, name="K-means Cluster"))

print("\nACTUAL REGIMES vs K-MEANS CLUSTERS")
print(comparison)

from sklearn.metrics import silhouette_samples, silhouette_score

# ---------------------------------------------------------
# Silhouette Analysis - 3 K-means Clusters
# ---------------------------------------------------------

n_clusters = 3

sample_silhouette_values = silhouette_samples(
    X_test_scaled,
    test_clusters_3
)

avg_silhouette = silhouette_score(
    X_test_scaled,
    test_clusters_3
)

fig, ax = plt.subplots(figsize=(10, 7))

y_lower = 10

for cluster_id in range(n_clusters):
    cluster_values = sample_silhouette_values[
        test_clusters_3 == cluster_id
    ]

    cluster_values.sort()
    cluster_size = len(cluster_values)

    y_upper = y_lower + cluster_size

    ax.fill_betweenx(    np.arange(y_lower, y_upper),        0,        cluster_values,        alpha=0.7,        label=f"Cluster {cluster_id} (n={cluster_size})"    )

    # Label each cluster within the plot
    ax.text(        -0.05,        y_lower + cluster_size / 2,        f"C{cluster_id}",        va="center",        ha="right",        fontsize=10    )

    y_lower = y_upper + 10

# Average silhouette score
ax.axvline(    avg_silhouette,    color="red",    linestyle="--",    linewidth=2,    label=f"Average Silhouette = {avg_silhouette:.3f}")

ax.set_title("Silhouette Analysis - VIX K-means (3 Clusters)")
ax.set_xlabel("Silhouette Coefficient")
ax.set_ylabel("Test Observations (grouped by cluster)")
ax.set_yticks([])
ax.set_xlim(-0.2, 1.0)
ax.grid(axis="x", alpha=0.25)
ax.legend(loc="best")
plt.tight_layout()
plt.show()

print(f"Average Silhouette Score: {avg_silhouette:.4f}")

# Actual regime labels and K-means assignments for test observations
comparison = pd.crosstab(
    pd.Series(np.asarray(y_test), name="Original Regime"),
    pd.Series(test_clusters_3, name="K-means Cluster"))

print("COUNTS: ORIGINAL REGIMES vs K-MEANS CLUSTERS")
print(comparison)

print("\nPERCENTAGE WITHIN EACH CLUSTER")
print(
    comparison.div(comparison.sum(axis=0), axis=1)
    .mul(100)
    .round(1)
)

print("\nPERCENTAGE WITHIN EACH ORIGINAL REGIME")
print(
    comparison.div(comparison.sum(axis=1), axis=0)
    .mul(100)
    .round(1)
)

#Visualization

cluster_percentages = (
    comparison.div(comparison.sum(axis=0), axis=1) * 100
)

plt.figure(figsize=(8, 5))

sns.heatmap(  cluster_percentages, annot=True,    fmt=".1f", cmap="Blues",  cbar_kws={"label": "% within cluster"})

plt.title("K-means Clusters vs Original VIX Regimes")
plt.xlabel("K-means Cluster")
plt.ylabel("Original VIX Regime")
plt.tight_layout()
plt.show()

from scipy.stats import gaussian_kde
from matplotlib.colors import ListedColormap

FEATURE_X = "vix"
FEATURE_Y = "vix_momentum_20d"

# Build the 2D grid
x_min, x_max = X_train[FEATURE_X].quantile([0.01, 0.99])
y_min, y_max = X_train[FEATURE_Y].quantile([0.01, 0.99])

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 250),
    np.linspace(y_min, y_max, 250))

# Hold the other SVM features at their training medians
fixed_values = X_train[FEATURES].median()

grid = pd.DataFrame( np.tile(fixed_values.to_numpy(), (xx.size, 1)),
    columns=FEATURES)

grid[FEATURE_X] = xx.ravel()
grid[FEATURE_Y] = yy.ravel()

# Existing SVM predictions
predictions = model.predict(grid)

class_to_number = {
    regime: i for i, regime in enumerate(CLASS_ORDER)}

zz = np.array([
    class_to_number[label] for label in predictions
]).reshape(xx.shape)

# ---------------------------------------------------------
# Plot SVM regions and density contours
# ---------------------------------------------------------

cmap = ListedColormap([
    CLASS_COLORS[regime] for regime in CLASS_ORDER])

fig, ax = plt.subplots(figsize=(12, 8))

# SVM-predicted background regions
ax.contourf(    xx, yy, zz,    levels=np.arange(len(CLASS_ORDER) + 1) - 0.5,    cmap=cmap,    alpha=0.15)

# Plot each regime's point cloud and KDE density contours
for regime in CLASS_ORDER:
    mask = y_train == regime

    x = X_train.loc[mask, FEATURE_X].to_numpy()
    y = X_train.loc[mask, FEATURE_Y].to_numpy()

    # Scatter points
    ax.scatter(        x, y,        color=CLASS_COLORS[regime],        label=regime,        s=22,        alpha=0.55,        edgecolors="none",        zorder=3    )

    # Gaussian KDE density estimate
    values = np.vstack([x, y])
    kde = gaussian_kde(values)
    density = kde( np.vstack([xx.ravel(), yy.ravel()]) ).reshape(xx.shape)

    # Multiple nested density contours
    ax.contour(    xx, yy, density,        levels=np.max(density) * np.array([0.10, 0.25, 0.45, 0.65]),
        colors=[CLASS_COLORS[regime]],        linewidths=1.4,        alpha=0.75,        zorder=4    )

# Draw black SVM decision boundaries between predicted classes
ax.contour(    xx, yy, zz,    levels=[0.5, 1.5],    colors="black",    linewidths=2.0, zorder=5)

ax.set_xlabel("VIX Level")
ax.set_ylabel("VIX 20-Day Momentum")
ax.set_title("SVM Decision Boundaries with Density Contours")
ax.legend(title="Actual Regime")
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Prepare aligned VIX data and calculate rolling volatility
# ---------------------------------------------------------

plot_data = comparison[
    ["vix_yfinance", "vix_eodhd", "absolute_pct_difference"]].copy()

# Average of both providers as a reference VIX level
plot_data["vix"] = plot_data[    ["vix_yfinance", "vix_eodhd"]].mean(axis=1)

# Daily percentage changes in the reference VIX series
plot_data["vix_change"] = plot_data["vix"].pct_change() * 100

# 21-trading-day rolling standard deviation of daily VIX changes
plot_data["rolling_volatility"] = (   plot_data["vix_change"].rolling(21).std())

plot_data = plot_data.dropna( subset=["rolling_volatility", "absolute_pct_difference"])

# ---------------------------------------------------------
# Define VIX regimes using VIX-level terciles
# ---------------------------------------------------------

low_threshold = plot_data["vix"].quantile(1 / 3)
high_threshold = plot_data["vix"].quantile(2 / 3)

plot_data["regime"] = np.select(
    [   plot_data["vix"] < low_threshold,
        plot_data["vix"] >= high_threshold],
    ["Low", "High"],  default="Normal")

regime_colors = {    "Low": "green",  "Normal": "gold",    "High": "red"}

regime_labels = {  "Low": f"Low VIX (< {low_threshold:.2f})",
    "Normal": f"Normal VIX ({low_threshold:.2f}–{high_threshold:.2f})",
    "High": f"High VIX (≥ {high_threshold:.2f})"}

# ---------------------------------------------------------
# Combined plot: Rolling volatility vs. provider difference
# ---------------------------------------------------------

fig, ax1 = plt.subplots(figsize=(16, 7), dpi=150)

# Left axis: VIX rolling volatility
line1, = ax1.plot( plot_data.index, plot_data["rolling_volatility"],  color="royalblue",  linewidth=1.1,    label="21-Day Rolling Volatility")

ax1.set_xlabel("Date")
ax1.set_ylabel(  "Rolling Volatility (%)", color="royalblue")
ax1.tick_params(axis="y", labelcolor="royalblue")
ax1.grid(True, axis="y", alpha=0.25)

# Right axis: absolute percentage difference
ax2 = ax1.twinx()

line2, = ax2.plot(  plot_data.index,    plot_data["absolute_pct_difference"],
    color="red",   linewidth=0.9, alpha=0.85,    label="Absolute Percentage Difference")

ax2.set_ylabel(    "Absolute Percentage Difference (%)",  color="red")
ax2.tick_params(axis="y", labelcolor="red")

# Title and combined legend
ax1.set_title(    "VIX Rolling Volatility vs. EODHD–yfinance Percentage Difference",
    fontsize=13)

ax1.xaxis.set_major_locator(mdates.YearLocator(2))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

ax1.legend(  [line1, line2],  [line1.get_label(), line2.get_label()],    loc="upper left",    fontsize=9)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Compare provider differences with rolling volatility
# ---------------------------------------------------------

fig, axes = plt.subplots(    3, 1,    figsize=(16, 12),    dpi=150,    sharex=True,    gridspec_kw={"height_ratios": [2, 1.3, 1.3]})

# Panel 1: VIX level and regimes
ax1 = axes[0]

regime = plot_data["regime"]
change_points = np.flatnonzero(
    regime.ne(regime.shift()).to_numpy())
boundaries = list(change_points) + [len(plot_data)]

for i in range(len(boundaries) - 1):
    start_idx = boundaries[i]
    end_idx = boundaries[i + 1] - 1
    label = regime.iloc[start_idx]

    ax1.axvspan(
        plot_data.index[start_idx],   plot_data.index[end_idx],
        color=regime_colors[label],     alpha=0.12,     linewidth=0,
        label=regime_labels[label] if i == 0 or label not in
        regime.iloc[:start_idx].values else None)

ax1.plot(    plot_data.index,    plot_data["vix"],    color="black",    linewidth=0.9,    label="Mean VIX Close")

ax1.set_title(    "VIX Levels and Provider Agreement Across Volatility Regimes")
ax1.set_ylabel("VIX Index")
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="upper left", ncol=2, fontsize=8)

# Panel 2: Rolling volatility of VIX changes
axes[1].plot( plot_data.index,    plot_data["rolling_volatility"],    color="royalblue",    linewidth=1.0)

axes[1].set_title("21-Day Rolling Volatility of Daily VIX Changes")
axes[1].set_ylabel("Rolling Volatility (%)")
axes[1].grid(alpha=0.25)

# Panel 3: Absolute percentage difference between providers
axes[2].plot(  plot_data.index, plot_data["absolute_pct_difference"],  color="darkorange", linewidth=0.9)

axes[2].set_title(  "Absolute Percentage Difference: EODHD vs. yfinance")
axes[2].set_ylabel("Absolute Difference (%)")
axes[2].set_xlabel("Date")
axes[2].grid(alpha=0.25)

axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Quantify the relationship
# ---------------------------------------------------------

valid = plot_data[   ["rolling_volatility", "absolute_pct_difference"]].dropna()

correlation = valid["rolling_volatility"].corr( valid["absolute_pct_difference"])

print("\nVOLATILITY VS. PROVIDER DISAGREEMENT")
print("=" * 55)
print(f"Matched observations: {len(valid):,}")
print(   "Correlation between rolling volatility and "
    f"absolute percentage difference: {correlation:.4f}")

# Compare provider differences across VIX regimes
regime_summary = plot_data.groupby("regime")[
    "absolute_pct_difference"].agg(
    observations="count",    mean_difference_pct="mean",
    median_difference_pct="median",    max_difference_pct="max")

regime_summary = regime_summary.reindex(    ["Low", "Normal", "High"])

print("\nPROVIDER DISAGREEMENT BY VIX REGIME")
print(regime_summary.round(5).to_string())

# ---------------------------------------------------------
# Prepare common test-period dates
# ---------------------------------------------------------

REGIME_COLORS = {    "Low": "green",    "Normal": "gold",    "High": "red"}

# SVM test labels and VIX
svm_plot = test[["vix", "regime"]].copy().sort_index()
svm_plot = svm_plot.rename(columns={"regime": "svm_regime"})

# Provider comparison restricted to SVM test dates
comparison_test = comparison.reindex(svm_plot.index).dropna(
    subset=["vix_yfinance", "vix_eodhd"]).copy()

# Restrict both plots to matched provider dates
svm_plot = svm_plot.loc[comparison_test.index]

if svm_plot.empty:
    raise ValueError("No common dates in the test period.")

# ---------------------------------------------------------
# Calculate rolling volatility and level-based regimes
# ---------------------------------------------------------

# Use the same dates as the test-period comparison
level_plot = svm_plot[["vix"]].copy()

level_plot["vix_change"] = level_plot["vix"].pct_change() * 100
level_plot["rolling_volatility"] = (    level_plot["vix_change"].rolling(21).std())

# Get thresholds from treain data, then apply the same thresholds to the test period.
low_threshold = train["vix"].quantile(1 / 3)
high_threshold = train["vix"].quantile(2 / 3)

level_plot["level_regime"] = np.select(
    [
        level_plot["vix"] < low_threshold,
        level_plot["vix"] >= high_threshold
    ],
    ["Low", "High"],
    default="Normal")

comparison_test["difference"] = (
    comparison_test["vix_eodhd"]
    - comparison_test["vix_yfinance"])

# ---------------------------------------------------------
# Plot all comparisons using the same date range
# ---------------------------------------------------------

fig, axes = plt.subplots(    3, 1,    figsize=(16, 15),    dpi=150,
    sharex=True,    gridspec_kw={"height_ratios": [1.2, 1.5, 0.8]})

ax1, ax2, ax3 = axes

# ---------------------------------------------------------
# Panel 1: SVM future-regime classifications
# ---------------------------------------------------------

dates = svm_plot.index
regimes = svm_plot["svm_regime"]
change_points = np.flatnonzero(
    regimes.ne(regimes.shift()).to_numpy())
boundaries = list(change_points) + [len(svm_plot)]

for i in range(len(boundaries) - 1):
    start_idx = boundaries[i]
    end_idx = boundaries[i + 1] - 1
    regime = regimes.iloc[start_idx]

    ax1.axvspan(        dates[start_idx],        dates[end_idx],        color=REGIME_COLORS.get(regime, "lightgray"),        alpha=0.15,        linewidth=0    )

ax1.plot(    svm_plot.index,    svm_plot["vix"],    color="#252525",    linewidth=1,    label="VIX Close",    zorder=3)

svm_handles = [
    plt.Line2D(
        [0], [0], color="#252525",
        linewidth=1.3, label="VIX Close"    )
] + [
    mpatches.Patch(
        color=REGIME_COLORS[r],
        alpha=0.2,
        label=f"SVM {r} regime"    )
    for r in ["Low", "Normal", "High"]
]

ax1.legend(handles=svm_handles, loc="upper left", ncol=4, fontsize=9)
ax1.set_title("SVM-Based Future VIX Regime Classification", fontweight="bold")
ax1.set_ylabel("VIX Index Level")
ax1.grid(axis="y", alpha=0.25)

# ---------------------------------------------------------
# Panel 2: Level-based regimes and rolling volatility
# ---------------------------------------------------------

regimes = level_plot["level_regime"]
change_points = np.flatnonzero(
    regimes.ne(regimes.shift()).to_numpy())
boundaries = list(change_points) + [len(level_plot)]

for i in range(len(boundaries) - 1):
    start_idx = boundaries[i]
    end_idx = boundaries[i + 1] - 1
    regime = regimes.iloc[start_idx]

    ax2.axvspan(        level_plot.index[start_idx],        level_plot.index[end_idx],        color=REGIME_COLORS[regime],        alpha=0.12,        linewidth=0    )

line_vix, = ax2.plot(    level_plot.index,    level_plot["vix"],    color="black",    linewidth=0.9,    label="VIX Index")

ax2.set_ylabel("VIX Index")
ax2.set_title(  "Threshold-Based VIX Regimes and 21-Day Rolling Volatility",
    fontweight="bold")
ax2.grid(axis="y", alpha=0.25)

ax2b = ax2.twinx()
line_vol, = ax2b.plot(    level_plot.index,    level_plot["rolling_volatility"],    color="royalblue",    linewidth=1,    label="21-Day Rolling Volatility")
ax2b.set_ylabel("Rolling Std. Dev. of Daily VIX Changes (%)", color="royalblue")
ax2b.tick_params(axis="y", labelcolor="royalblue")

regime_handles = [
    mpatches.Patch(        color=REGIME_COLORS[r],        alpha=0.2,        label=f"Threshold {r}"    )
    for r in ["Low", "Normal", "High"]
]

ax2.legend(
    handles=[line_vix, line_vol] + regime_handles,
    labels=[        "VIX Index",        "21-Day Rolling Volatility",        "Threshold Low",        "Threshold Normal",
        "Threshold High"    ],
    loc="upper left",    ncol=3,    fontsize=8)

# ---------------------------------------------------------
# Panel 3: EODHD APIs minus yfinance
# ---------------------------------------------------------

ax3.plot(    comparison_test.index,    comparison_test["difference"],    color="darkorange",    linewidth=0.9,    label="EODHD − yfinance")
ax3.axhline(0, color="black", linestyle="--", linewidth=0.8)

ax3.set_title("Daily VIX Close Difference Between Providers", fontweight="bold")
ax3.set_ylabel("Difference (VIX points)")
ax3.set_xlabel("Date")
ax3.legend(loc="upper left")
ax3.grid(axis="y", alpha=0.25)

# ---------------------------------------------------------
# Shared date range and formatting
# ---------------------------------------------------------

start_date = svm_plot.index.min()
end_date = svm_plot.index.max()

for ax in axes:
    ax.set_xlim(start_date, end_date)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)

fig.suptitle(    "VIX Regime Classification, Rolling Volatility and Data Validation",
    fontsize=15,    fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()

# ---------------------------------------------------------
# Compare regime assignments
# ---------------------------------------------------------

regime_comparison = pd.crosstab(    svm_plot["svm_regime"],    level_plot["level_regime"],    rownames=["SVM regime"],    colnames=["Threshold-based regime"])

print(f"Common test period: {start_date.date()} to {end_date.date()}")
print(f"Matched observations: {len(svm_plot):,}")
print("\nSVM vs threshold-based regime counts:")
print(regime_comparison)
