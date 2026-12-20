import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Portfolio Optimization & Risk Analysis | AIM Group 4",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

TRADING_DAYS = 252

# Pre-configured synthetic stock universe (10 realistic sector profiles)
STOCK_CATALOG = [
    {"symbol": "TECH_ALPHA",  "sector": "IT & Tech",       "mu": 0.18, "sigma": 0.27, "s0": 1450.0},
    {"symbol": "FIN_PRIME",   "sector": "Banking",         "mu": 0.14, "sigma": 0.22, "s0": 1620.0},
    {"symbol": "PHARMA_CARE", "sector": "Healthcare",      "mu": 0.12, "sigma": 0.18, "s0": 1180.0},
    {"symbol": "FMCG_SHIELD", "sector": "Consumer Staples","mu": 0.10, "sigma": 0.14, "s0": 460.0},
    {"symbol": "AUTO_DRIVE",  "sector": "Automobile",      "mu": 0.16, "sigma": 0.26, "s0": 920.0},
    {"symbol": "ENERGY_CORE", "sector": "Energy & Oil",    "mu": 0.13, "sigma": 0.23, "s0": 2850.0},
    {"symbol": "GOLD_HEDGE",  "sector": "Defensive/Gold",  "mu": 0.09, "sigma": 0.13, "s0": 620.0},
    {"symbol": "INFRA_BUILD", "sector": "Infrastructure",  "mu": 0.17, "sigma": 0.30, "s0": 780.0},
    {"symbol": "RETAIL_MART", "sector": "Retail",          "mu": 0.15, "sigma": 0.24, "s0": 1340.0},
    {"symbol": "TELECOM_NET", "sector": "Telecom",         "mu": 0.11, "sigma": 0.19, "s0": 1100.0},
]

# Base 10x10 realistic correlation structure (defensive & gold stocks have low/negative corr)
BASE_CORR_10 = np.array([
    [ 1.00,  0.42,  0.18,  0.12,  0.45,  0.30, -0.15,  0.50,  0.38,  0.28],  # TECH_ALPHA
    [ 0.42,  1.00,  0.20,  0.22,  0.55,  0.48, -0.10,  0.62,  0.46,  0.35],  # FIN_PRIME
    [ 0.18,  0.20,  1.00,  0.38,  0.16,  0.15,  0.08,  0.14,  0.22,  0.24],  # PHARMA_CARE
    [ 0.12,  0.22,  0.38,  1.00,  0.18,  0.20,  0.12,  0.15,  0.34,  0.26],  # FMCG_SHIELD
    [ 0.45,  0.55,  0.16,  0.18,  1.00,  0.52, -0.12,  0.64,  0.50,  0.30],  # AUTO_DRIVE
    [ 0.30,  0.48,  0.15,  0.20,  0.52,  1.00,  0.05,  0.56,  0.35,  0.28],  # ENERGY_CORE
    [-0.15, -0.10,  0.08,  0.12, -0.12,  0.05,  1.00, -0.18, -0.08,  0.02],  # GOLD_HEDGE
    [ 0.50,  0.62,  0.14,  0.15,  0.64,  0.56, -0.18,  1.00,  0.48,  0.32],  # INFRA_BUILD
    [ 0.38,  0.46,  0.22,  0.34,  0.50,  0.35, -0.08,  0.48,  1.00,  0.30],  # RETAIL_MART
    [ 0.28,  0.35,  0.24,  0.26,  0.30,  0.28,  0.02,  0.32,  0.30,  1.00],  # TELECOM_NET
])


# ---------------------------------------------------------------------------
# Data Generation & Parsing Functions
# ---------------------------------------------------------------------------
def ensure_positive_definite(matrix: np.ndarray) -> np.ndarray:
    """Guarantees a valid positive-definite correlation matrix for Cholesky."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, 1e-6)
    reconstructed = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(reconstructed))
    corr = reconstructed / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


@st.cache_data
def generate_synthetic_prices(
    num_stocks: int,
    years: int,
    vol_multiplier: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulates correlated daily stock prices using Geometric Brownian Motion."""
    rng = np.random.default_rng(seed)
    selected = STOCK_CATALOG[:num_stocks]
    symbols = [s["symbol"] for s in selected]
    mus = np.array([s["mu"] for s in selected])
    sigmas = np.array([s["sigma"] * vol_multiplier for s in selected])
    s0 = np.array([s["s0"] for s in selected])

    corr_sub = ensure_positive_definite(BASE_CORR_10[:num_stocks, :num_stocks])
    chol = np.linalg.cholesky(corr_sub)

    n_days = years * TRADING_DAYS
    dates = pd.bdate_range(end="2026-12-18", periods=n_days)
    dt = 1.0 / TRADING_DAYS

    uncorrelated_z = rng.standard_normal((n_days, num_stocks))
    correlated_z = uncorrelated_z @ chol.T

    drift = (mus - 0.5 * sigmas**2) * dt
    diffusion = sigmas * np.sqrt(dt) * correlated_z
    log_returns = drift + diffusion
    log_returns[0, :] = 0.0

    prices = s0 * np.exp(np.cumsum(log_returns, axis=0))
    price_df = pd.DataFrame(prices, index=dates, columns=symbols)
    price_df.index.name = "Date"

    meta_df = pd.DataFrame(selected)[["symbol", "sector"]].rename(
        columns={"symbol": "Stock Symbol", "sector": "Sector"}
    )
    return price_df, meta_df


def parse_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Accepts either wide (Date, Stock1, Stock2...) or long (Date, Stock Symbol, Adj Close Price) CSV."""
    df = pd.read_csv(uploaded_file)
    cols_lower = {c.lower().strip(): c for c in df.columns}

    # Long format detection
    if (
        "date" in cols_lower
        and ("stock symbol" in cols_lower or "symbol" in cols_lower)
        and ("adj close price" in cols_lower or "adj close" in cols_lower or "close" in cols_lower)
    ):
        date_col = cols_lower["date"]
        sym_col = cols_lower.get("stock symbol", cols_lower.get("symbol"))
        price_col = cols_lower.get(
            "adj close price", cols_lower.get("adj close", cols_lower.get("close"))
        )
        df[date_col] = pd.to_datetime(df[date_col])
        price_df = df.pivot_table(index=date_col, columns=sym_col, values=price_col)
    else:
        # Wide format detection
        date_col = cols_lower.get("date", df.columns[0])
        df[date_col] = pd.to_datetime(df[date_col])
        price_df = df.set_index(date_col)
        price_df = price_df.apply(pd.to_numeric, errors="coerce")

    price_df = price_df.sort_index().dropna(how="any")
    price_df.index.name = "Date"
    return price_df


def build_complete_dataset(
    price_df: pd.DataFrame,
    daily_returns: pd.DataFrame,
    ann_returns: pd.Series,
    ann_vol: pd.Series,
    corr_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Builds the 7-field dataset specified in the project brief."""
    n = len(corr_matrix)
    avg_corr = (corr_matrix.sum(axis=1) - 1.0) / max(n - 1, 1)

    prices_long = price_df.reset_index().melt(
        id_vars="Date", var_name="Stock Symbol", value_name="Adj Close Price"
    )
    returns_long = daily_returns.reset_index().melt(
        id_vars="Date", var_name="Stock Symbol", value_name="Daily Return"
    )
    full_df = prices_long.merge(returns_long, on=["Date", "Stock Symbol"], how="left")
    full_df["Annualized Return"] = full_df["Stock Symbol"].map(ann_returns)
    full_df["Annualized Volatility"] = full_df["Stock Symbol"].map(ann_vol)
    full_df["Correlation"] = full_df["Stock Symbol"].map(avg_corr)
    full_df["Date"] = pd.to_datetime(full_df["Date"]).dt.strftime("%Y-%m-%d")
    return full_df.dropna(subset=["Daily Return"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Portfolio Optimization Engine (Modern Portfolio Theory)
# ---------------------------------------------------------------------------
def portfolio_performance(
    weights: np.ndarray,
    ann_returns: np.ndarray,
    cov_matrix: np.ndarray,
    rf_rate: float,
) -> tuple[float, float, float]:
    port_ret = float(np.dot(weights, ann_returns))
    port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
    sharpe = (port_ret - rf_rate) / max(port_vol, 1e-9)
    return port_ret, port_vol, sharpe


def optimize_min_volatility(ann_returns: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    n = len(ann_returns)
    init_w = np.ones(n) / n
    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    res = minimize(
        lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return res.x if res.success else init_w


def optimize_max_sharpe(
    ann_returns: np.ndarray, cov_matrix: np.ndarray, rf_rate: float
) -> np.ndarray:
    n = len(ann_returns)
    init_w = np.ones(n) / n
    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    def neg_sharpe(w):
        ret, vol, sharpe = portfolio_performance(w, ann_returns, cov_matrix, rf_rate)
        return -sharpe

    res = minimize(
        neg_sharpe,
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return res.x if res.success else init_w


def compute_efficient_frontier(
    ann_returns: np.ndarray,
    cov_matrix: np.ndarray,
    min_vol_ret: float,
    n_points: int = 45,
) -> tuple[list[float], list[float]]:
    n = len(ann_returns)
    max_ret = float(np.max(ann_returns)) * 0.995
    if max_ret <= min_vol_ret:
        return [min_vol_ret], [float(np.sqrt(np.min(np.diag(cov_matrix))))]

    target_returns = np.linspace(min_vol_ret, max_ret, n_points)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    frontier_vols, frontier_rets = [], []
    init_w = np.ones(n) / n

    for target in target_returns:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: np.dot(w, ann_returns) - t},
        )
        res = minimize(
            lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        if res.success:
            frontier_vols.append(float(res.fun))
            frontier_rets.append(float(target))
            init_w = res.x

    return frontier_vols, frontier_rets


@st.cache_data
def run_monte_carlo(
    ann_returns_vals: tuple,
    cov_vals: tuple,
    rf_rate: float,
    n_portfolios: int = 3000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ann_returns = np.array(ann_returns_vals)
    n = len(ann_returns)
    cov_matrix = np.array(cov_vals).reshape((n, n))

    weights = rng.dirichlet(np.ones(n), size=n_portfolios)
    rets = weights @ ann_returns
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov_matrix, weights))
    sharpes = (rets - rf_rate) / np.maximum(vols, 1e-9)

    return pd.DataFrame({"Return": rets, "Volatility": vols, "Sharpe": sharpes})


# ---------------------------------------------------------------------------
# GenAI Advisor Engine (Google Gemini + Built-in Fallback)
# ---------------------------------------------------------------------------
def get_saved_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def build_fallback_advice(
    summary_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    investment_amount: float,
    currency: str,
    rf_rate: float,
    risk_profile: str,
) -> str:
    eq_row = summary_df.loc["Equal-Weight"]
    mv_row = summary_df.loc["Minimum-Volatility"]
    ms_row = summary_df.loc["Maximum-Sharpe"]

    # Lowest & highest correlation pairs
    corr_pairs = (
        corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        .stack()
        .sort_values()
    )
    low_pair = corr_pairs.index[0]
    low_val = corr_pairs.iloc[0]
    high_pair = corr_pairs.index[-1]
    high_val = corr_pairs.iloc[-1]

    vol_reduction = (eq_row["Annualized Volatility"] - mv_row["Annualized Volatility"]) * 100
    sharpe_gain = ms_row["Sharpe Ratio"] - eq_row["Sharpe Ratio"]

    top_ms = weights_df["Maximum-Sharpe"].sort_values(ascending=False).head(3)
    top_mv = weights_df["Minimum-Volatility"].sort_values(ascending=False).head(3)

    rec_strategy = {
        "Conservative (Capital Preservation)": "Minimum-Volatility",
        "Balanced (Risk-Adjusted Growth)": "Maximum-Sharpe",
        "Aggressive (Higher Return Seeking)": "Maximum-Sharpe",
    }[risk_profile]

    return f"""
### 1. Executive Comparison of Strategies
- **Equal-Weight (1/N Benchmark):** Delivers **{eq_row['Annualized Return']*100:.2f}%** annualized return at **{eq_row['Annualized Volatility']*100:.2f}%** volatility (Sharpe Ratio: **{eq_row['Sharpe Ratio']:.2f}**). While simple, it ignores covariance structure and over-exposes the investor to high-volatility stocks.
- **Minimum-Volatility Portfolio:** Cuts portfolio risk by **{vol_reduction:.2f} percentage points** relative to Equal-Weight (down to **{mv_row['Annualized Volatility']*100:.2f}%** volatility) while generating **{mv_row['Annualized Return']*100:.2f}%** return (Sharpe: **{mv_row['Sharpe Ratio']:.2f}**).
- **Maximum-Sharpe Portfolio:** Achieves the best risk-adjusted efficiency on the Efficient Frontier with a Sharpe Ratio of **{ms_row['Sharpe Ratio']:.2f}** (+{sharpe_gain:.2f} over Equal-Weight), targeting **{ms_row['Annualized Return']*100:.2f}%** return at **{ms_row['Annualized Volatility']*100:.2f}%** volatility (at a **{rf_rate*100:.2f}%** risk-free rate).

### 2. Diversification & Correlation Implications
- **Strongest Diversification Pair:** `{low_pair[0]}` and `{low_pair[1]}` have the lowest correlation (**{low_val:.2f}**). Combining assets with low or negative correlation dampens drawdowns because losses in one security are buffered by stability or gains in the other.
- **Concentration Watchlist:** `{high_pair[0]}` and `{high_pair[1]}` move closely together (**{high_val:.2f}** correlation), offering limited diversification benefit when held simultaneously.

### 3. Managerial Allocation Recommendation ({risk_profile})
For an investment of **{currency}{investment_amount:,.0f}**, the **{rec_strategy}** portfolio aligns best with your selected profile:
- **Core Max-Sharpe Drivers:** {', '.join([f'`{k}` ({v*100:.1f}%)' for k, v in top_ms.items()])}
- **Core Min-Volatility Anchors:** {', '.join([f'`{k}` ({v*100:.1f}%)' for k, v in top_mv.items()])}
- **Actionable Takeaway:** Rebalance periodically (quarterly or semi-annually) as stock drifts change realized weights, and revisit allocations if the risk-free rate shifts meaningfully.
"""


def call_gemini_advisor(
    api_key: str,
    prompt: str,
) -> tuple[str | None, str | None, str | None]:
    """Calls Google Gemini API using fast free-tier models with a strict 15-second timeout."""
    if not GENAI_AVAILABLE:
        return None, None, "google-genai library is not installed. Run: pip install google-genai"

    import concurrent.futures
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=15000),  # 15 seconds (in ms)
    )
    candidate_models = [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    last_error = ""
    for model_name in candidate_models:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(
                client.models.generate_content,
                model=model_name,
                contents=prompt,
            )
            response = future.result(timeout=15)
            if response and response.text:
                return response.text, model_name, None
        except concurrent.futures.TimeoutError:
            last_error = f"{model_name} timed out after 15s."
        except Exception as exc:
            last_error = str(exc)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    return None, None, last_error
# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("Portfolio Controls")
st.sidebar.caption("AIM Group 4 • Finance Project")

data_mode = st.sidebar.radio(
    "Data Source",
    ["Synthetic Data (Option B)", "Upload Historical CSV"],
    index=0,
)

if data_mode == "Synthetic Data (Option B)":
    num_stocks = st.sidebar.slider("Number of Stocks", min_value=5, max_value=10, value=8)
    years = st.sidebar.slider("Simulation Horizon (Years)", min_value=1, max_value=5, value=3)
    vol_multiplier = st.sidebar.slider(
        "Market Volatility Regime",
        min_value=0.6,
        max_value=1.6,
        value=1.0,
        step=0.1,
        help="1.0 = Normal market, <1.0 = Calm market, >1.0 = Turbulent market",
    )
    seed = st.sidebar.number_input("Simulation Seed", min_value=1, max_value=9999, value=42)
    uploaded_file = None
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV (Wide or Long Format)",
        type=["csv"],
        help="Upload a CSV with Date + Stock Price columns, or Date, Stock Symbol, Adj Close Price.",
    )

st.sidebar.divider()
st.sidebar.subheader("Investor Assumptions")

currency = st.sidebar.selectbox("Currency", ["₹", "$"], index=0)
investment_amount = st.sidebar.number_input(
    f"Investment Amount ({currency})",
    min_value=10000,
    max_value=100000000,
    value=1000000,
    step=50000,
)
rf_rate_pct = st.sidebar.slider(
    "Risk-Free Rate (% per year)",
    min_value=0.0,
    max_value=12.0,
    value=6.5,
    step=0.25,
)
rf_rate = rf_rate_pct / 100.0

risk_profile = st.sidebar.selectbox(
    "Investor Risk Profile",
    [
        "Balanced (Risk-Adjusted Growth)",
        "Conservative (Capital Preservation)",
        "Aggressive (Higher Return Seeking)",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("GenAI Settings (Gemini)")
saved_key = get_saved_api_key()
if saved_key:
    st.sidebar.success("Gemini API key loaded securely.")
    user_api_key = saved_key
else:
    user_api_key = st.sidebar.text_input(
        "Enter Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Paste your free Google AI Studio key for live GenAI commentary.",
    )


# ---------------------------------------------------------------------------
# Load / Generate Data
# ---------------------------------------------------------------------------
meta_df = None
if data_mode == "Upload Historical CSV" and uploaded_file is not None:
    try:
        price_df = parse_uploaded_csv(uploaded_file)
        if price_df.shape[1] < 2 or len(price_df) < 30:
            st.error("Uploaded CSV must contain at least 2 stocks and 30 trading days.")
            st.stop()
    except Exception as e:
        st.error(f"Could not read uploaded CSV: {e}")
        st.stop()
else:
    if data_mode == "Upload Historical CSV":
        st.info("No CSV uploaded yet — displaying default synthetic dataset. Upload a CSV in the sidebar anytime.")
        num_stocks, years, vol_multiplier, seed = 8, 3, 1.0, 42
    price_df, meta_df = generate_synthetic_prices(num_stocks, years, vol_multiplier, int(seed))

symbols = list(price_df.columns)
n_assets = len(symbols)

# Core Financial Calculations
daily_returns = price_df.pct_change().dropna()
ann_returns = daily_returns.mean() * TRADING_DAYS
cov_matrix = daily_returns.cov() * TRADING_DAYS
ann_vol = np.sqrt(np.diag(cov_matrix))
ann_vol_series = pd.Series(ann_vol, index=symbols)
corr_matrix = daily_returns.corr()
stock_sharpe = (ann_returns - rf_rate) / np.maximum(ann_vol_series, 1e-9)

# Portfolio Optimizations
w_equal = np.ones(n_assets) / n_assets
w_min_vol = optimize_min_volatility(ann_returns.values, cov_matrix.values)
w_max_sharpe = optimize_max_sharpe(ann_returns.values, cov_matrix.values, rf_rate)

perf_equal = portfolio_performance(w_equal, ann_returns.values, cov_matrix.values, rf_rate)
perf_min_vol = portfolio_performance(w_min_vol, ann_returns.values, cov_matrix.values, rf_rate)
perf_max_sharpe = portfolio_performance(w_max_sharpe, ann_returns.values, cov_matrix.values, rf_rate)

# Historical Portfolio Growth
hist_equal = (1 + daily_returns.dot(w_equal)).cumprod() * investment_amount
hist_min_vol = (1 + daily_returns.dot(w_min_vol)).cumprod() * investment_amount
hist_max_sharpe = (1 + daily_returns.dot(w_max_sharpe)).cumprod() * investment_amount

# Strategy Summary Table
summary_df = pd.DataFrame(
    {
        "Annualized Return": [perf_equal[0], perf_min_vol[0], perf_max_sharpe[0]],
        "Annualized Volatility": [perf_equal[1], perf_min_vol[1], perf_max_sharpe[1]],
        "Sharpe Ratio": [perf_equal[2], perf_min_vol[2], perf_max_sharpe[2]],
        f"Ending Value ({currency})": [
            hist_equal.iloc[-1],
            hist_min_vol.iloc[-1],
            hist_max_sharpe.iloc[-1],
        ],
    },
    index=["Equal-Weight", "Minimum-Volatility", "Maximum-Sharpe"],
)

weights_df = pd.DataFrame(
    {
        "Equal-Weight": w_equal,
        "Minimum-Volatility": w_min_vol,
        "Maximum-Sharpe": w_max_sharpe,
    },
    index=symbols,
)

# Efficient Frontier & Monte Carlo
mc_df = run_monte_carlo(
    tuple(ann_returns.values.tolist()),
    tuple(cov_matrix.values.flatten().tolist()),
    rf_rate,
)
ef_vols, ef_rets = compute_efficient_frontier(
    ann_returns.values, cov_matrix.values, perf_min_vol[0]
)

# ---------------------------------------------------------------------------
# Main Dashboard Header & KPI Strip
# ---------------------------------------------------------------------------
st.title("Portfolio Optimization & Investment Risk Analysis")
st.caption(
    "Praxis Business School • PGDM 2025–27 (Term V) • Generative AI for Managers (AIM) — Group 4 Finance"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Investment Capital",
    f"{currency}{investment_amount:,.0f}",
    f"{n_assets} Stocks | Rf = {rf_rate_pct:.2f}%",
)
k2.metric(
    "Equal-Weight Sharpe",
    f"{perf_equal[2]:.2f}",
    f"Ret {perf_equal[0]*100:.1f}% | Vol {perf_equal[1]*100:.1f}%",
)
k3.metric(
    "Min-Volatility Risk",
    f"{perf_min_vol[1]*100:.2f}%",
    f"{(perf_min_vol[1] - perf_equal[1])*100:+.2f}% vs Equal-Weight",
    delta_color="inverse",
)
k4.metric(
    "Max-Sharpe Ratio",
    f"{perf_max_sharpe[2]:.2f}",
    f"{(perf_max_sharpe[2] - perf_equal[2]):+.2f} vs Equal-Weight",
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Strategy Comparison & Allocation",
        "Efficient Frontier & Risk-Return",
        "Correlation & Diversification",
        "Historical Performance",
        "GenAI Managerial Advisor",
    ]
)

# ==================== TAB 1: Strategy Comparison & Allocation ====================
with tab1:
    st.subheader("Portfolio Strategy Comparison")
    styled_summary = summary_df.copy()
    styled_summary["Annualized Return"] = styled_summary["Annualized Return"].map(lambda x: f"{x*100:.2f}%")
    styled_summary["Annualized Volatility"] = styled_summary["Annualized Volatility"].map(lambda x: f"{x*100:.2f}%")
    styled_summary["Sharpe Ratio"] = styled_summary["Sharpe Ratio"].map(lambda x: f"{x:.3f}")
    styled_summary[f"Ending Value ({currency})"] = styled_summary[f"Ending Value ({currency})"].map(
        lambda x: f"{currency}{x:,.0f}"
    )
    st.dataframe(styled_summary, use_container_width=True)

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.subheader("Optimal Portfolio Allocation Weights (%)")
        w_melt = (weights_df * 100).reset_index().melt(
            id_vars="index", var_name="Strategy", value_name="Weight (%)"
        ).rename(columns={"index": "Stock Symbol"})

        fig_alloc = px.bar(
            w_melt,
            x="Stock Symbol",
            y="Weight (%)",
            color="Strategy",
            barmode="group",
            text_auto=".1f",
            color_discrete_sequence=["#636EFA", "#00CC96", "#EF553B"],
        )
        fig_alloc.update_layout(
            height=420,
            yaxis_title="Allocation Weight (%)",
            xaxis_title="",
            legend_title="Strategy",
        )
        st.plotly_chart(fig_alloc, use_container_width=True)

    with col_right:
        st.subheader("Capital Allocation Breakdown")
        selected_strat = st.selectbox(
            "Inspect Strategy",
            ["Maximum-Sharpe", "Minimum-Volatility", "Equal-Weight"],
        )
        donut_df = pd.DataFrame(
            {
                "Stock Symbol": symbols,
                "Weight (%)": weights_df[selected_strat].values * 100,
                f"Amount ({currency})": weights_df[selected_strat].values * investment_amount,
            }
        )
        fig_donut = px.pie(
            donut_df[donut_df["Weight (%)"] > 0.1],
            names="Stock Symbol",
            values="Weight (%)",
            hole=0.45,
        )
        fig_donut.update_layout(height=360, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    st.subheader(f"Monetary Allocation Table ({currency}{investment_amount:,.0f})")
    alloc_table = pd.DataFrame(
        {
            "Equal-Weight (%)": (weights_df["Equal-Weight"] * 100).round(2),
            f"Equal-Weight ({currency})": (weights_df["Equal-Weight"] * investment_amount).round(0),
            "Min-Vol (%)": (weights_df["Minimum-Volatility"] * 100).round(2),
            f"Min-Vol ({currency})": (weights_df["Minimum-Volatility"] * investment_amount).round(0),
            "Max-Sharpe (%)": (weights_df["Maximum-Sharpe"] * 100).round(2),
            f"Max-Sharpe ({currency})": (weights_df["Maximum-Sharpe"] * investment_amount).round(0),
        }
    )
    st.dataframe(alloc_table, use_container_width=True)

# ==================== TAB 2: Efficient Frontier & Risk-Return ====================
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Efficient Frontier & Monte Carlo Simulation")
        fig_ef = go.Figure()

        # Monte Carlo cloud
        fig_ef.add_trace(
            go.Scatter(
                x=mc_df["Volatility"] * 100,
                y=mc_df["Return"] * 100,
                mode="markers",
                marker=dict(
                    size=5,
                    color=mc_df["Sharpe"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Sharpe"),
                    opacity=0.55,
                ),
                name="Simulated Portfolios (3,000)",
                hovertemplate="Vol: %{x:.2f}%<br>Ret: %{y:.2f}%<extra></extra>",
            )
        )

        # Mathematical Efficient Frontier curve
        fig_ef.add_trace(
            go.Scatter(
                x=[v * 100 for v in ef_vols],
                y=[r * 100 for r in ef_rets],
                mode="lines",
                line=dict(color="#FF4B4B", width=3),
                name="Efficient Frontier",
            )
        )

        # Highlight 3 Strategies
        strat_points = [
            ("Equal-Weight", perf_equal, "#636EFA", "diamond"),
            ("Minimum-Volatility", perf_min_vol, "#00CC96", "star"),
            ("Maximum-Sharpe", perf_max_sharpe, "#FFA15A", "star"),
        ]
        for name, (ret, vol, sh), color, sym in strat_points:
            fig_ef.add_trace(
                go.Scatter(
                    x=[vol * 100],
                    y=[ret * 100],
                    mode="markers+text",
                    marker=dict(size=15, color=color, symbol=sym, line=dict(width=1.5, color="black")),
                    text=[name],
                    textposition="top center",
                    name=f"{name} (Sharpe {sh:.2f})",
                )
            )

        fig_ef.update_layout(
            height=480,
            xaxis_title="Annualized Volatility (%)",
            yaxis_title="Annualized Return (%)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.32),
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with c2:
        st.subheader("Risk-Return Scatter Plot (Stocks vs. Portfolios)")
        stock_scatter = pd.DataFrame(
            {
                "Label": symbols + ["Equal-Weight", "Minimum-Volatility", "Maximum-Sharpe"],
                "Type": ["Individual Stock"] * n_assets + ["Optimized Strategy"] * 3,
                "Annualized Volatility (%)": list(ann_vol_series.values * 100)
                + [perf_equal[1] * 100, perf_min_vol[1] * 100, perf_max_sharpe[1] * 100],
                "Annualized Return (%)": list(ann_returns.values * 100)
                + [perf_equal[0] * 100, perf_min_vol[0] * 100, perf_max_sharpe[0] * 100],
                "Sharpe Ratio": list(stock_sharpe.values)
                + [perf_equal[2], perf_min_vol[2], perf_max_sharpe[2]],
            }
        )

        fig_rr = px.scatter(
            stock_scatter,
            x="Annualized Volatility (%)",
            y="Annualized Return (%)",
            color="Type",
            text="Label",
            hover_data={"Sharpe Ratio": ":.2f"},
            color_discrete_map={
                "Individual Stock": "#4C78A8",
                "Optimized Strategy": "#E45756",
            },
        )
        fig_rr.update_traces(textposition="top center", marker=dict(size=13))
        fig_rr.update_layout(height=480, legend=dict(orientation="h", yanchor="bottom", y=-0.25))
        st.plotly_chart(fig_rr, use_container_width=True)

    st.subheader("Individual Stock Return & Risk Metrics")
    stock_metrics = pd.DataFrame(
        {
            "Stock Symbol": symbols,
            "Annualized Return (%)": (ann_returns.values * 100).round(2),
            "Annualized Volatility (%)": (ann_vol_series.values * 100).round(2),
            "Sharpe Ratio": stock_sharpe.values.round(3),
            "Latest Adj Close": price_df.iloc[-1].values.round(2),
        }
    )
    if meta_df is not None:
        stock_metrics = stock_metrics.merge(meta_df, on="Stock Symbol", how="left")
    st.dataframe(stock_metrics, use_container_width=True, hide_index=True)

# ==================== TAB 3: Correlation & Diversification ====================
with tab3:
    st.subheader("Pairwise Return Correlation Heatmap")
    fig_corr = px.imshow(
        corr_matrix.round(2),
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(height=480)
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Dataset Explorer & CSV Download (All 7 Required Fields)")
    full_dataset = build_complete_dataset(
        price_df, daily_returns, ann_returns, ann_vol_series, corr_matrix
    )
    st.dataframe(full_dataset.head(100), use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download Complete 7-Field Dataset (CSV)",
            data=full_dataset.to_csv(index=False).encode("utf-8"),
            file_name="synthetic_portfolio_full_dataset.csv",
            mime="text/csv",
        )
    with d2:
        st.download_button(
            label="Download Wide Historical Prices (CSV)",
            data=price_df.reset_index().to_csv(index=False).encode("utf-8"),
            file_name="synthetic_historical_prices_wide.csv",
            mime="text/csv",
        )

# ==================== TAB 4: Historical Performance ====================
with tab4:
    st.subheader(f"Historical Portfolio Value Growth (Starting Capital: {currency}{investment_amount:,.0f})")
    perf_df = pd.DataFrame(
        {
            "Equal-Weight": hist_equal,
            "Minimum-Volatility": hist_min_vol,
            "Maximum-Sharpe": hist_max_sharpe,
        }
    )

    fig_hist = px.line(
        perf_df,
        labels={"value": f"Portfolio Value ({currency})", "Date": "Trading Date", "variable": "Strategy"},
        color_discrete_sequence=["#636EFA", "#00CC96", "#EF553B"],
    )
    fig_hist.update_layout(height=460, hovermode="x unified")
    st.plotly_chart(fig_hist, use_container_width=True)

    # Max Drawdown Comparison
    st.subheader("Cumulative Return & Maximum Drawdown Comparison")
    dd_rows = []
    for col in perf_df.columns:
        series = perf_df[col]
        running_max = series.cummax()
        drawdown = (series - running_max) / running_max
        total_ret = (series.iloc[-1] / investment_amount - 1.0) * 100
        dd_rows.append(
            {
                "Strategy": col,
                f"Initial Capital ({currency})": f"{currency}{investment_amount:,.0f}",
                f"Final Value ({currency})": f"{currency}{series.iloc[-1]:,.0f}",
                "Cumulative Return (%)": f"{total_ret:.2f}%",
                "Max Drawdown (%)": f"{drawdown.min()*100:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(dd_rows), use_container_width=True, hide_index=True)

# ==================== TAB 5: GenAI Managerial Advisor ====================
with tab5:
    st.subheader("GenAI Portfolio & Diversification Advisor")
    st.write(
        "Generates an executive explanation of strategy trade-offs, diversification effects, "
        "and a tailored allocation recommendation based on your live inputs."
    )

    # Prepare structured financial context for Gemini
    prompt_context = f"""
You are a senior quantitative investment advisor presenting to an MBA/PGDM finance panel.
Analyze the following live portfolio optimization results and give a crisp, practical managerial explanation.

Investor Inputs:
- Investment Capital: {currency}{investment_amount:,.0f}
- Risk-Free Rate: {rf_rate_pct:.2f}%
- Investor Risk Profile: {risk_profile}
- Number of Stocks: {n_assets}

Portfolio Strategy Comparison:
{summary_df.to_string()}

Optimal Allocation Weights (%):
{(weights_df * 100).round(2).to_string()}

Pairwise Return Correlation Matrix:
{corr_matrix.round(2).to_string()}

Provide a well-structured response with exactly 4 sections:
1. Executive Strategy Comparison (Equal-Weight vs Minimum-Volatility vs Maximum-Sharpe)
2. Diversification & Correlation Implications (reference specific stock pairs and why they reduce risk)
3. Risk-Return Trade-Off Assessment (explain Sharpe ratio efficiency and risk-free rate sensitivity)
4. Tailored Allocation Recommendation for the {risk_profile} investor with {currency}{investment_amount:,.0f}
Keep it clear, concrete, and under 400 words.
"""

    if st.button("Generate AI Managerial Analysis", type="primary"):
        if user_api_key:
            with st.spinner("Analyzing portfolio with Google Gemini..."):
                ai_text, model_used, err = call_gemini_advisor(user_api_key, prompt_context)
            if ai_text:
                st.success(f"Live GenAI analysis generated via `{model_used}`")
                st.markdown(ai_text)
            else:
                st.warning(f"Live Gemini call could not complete ({err}). Showing built-in analytical commentary instead.")
                st.markdown(
                    build_fallback_advice(
                        summary_df, weights_df, corr_matrix, investment_amount, currency, rf_rate, risk_profile
                    )
                )
        else:
            st.info("No Gemini API key detected in sidebar — showing built-in analytical commentary. Paste your Gemini API key in the sidebar for live LLM output.")
            st.markdown(
                build_fallback_advice(
                    summary_df, weights_df, corr_matrix, investment_amount, currency, rf_rate, risk_profile
                )
            )

    st.divider()
    st.subheader("Ask a Custom Follow-Up Question (For Live Demo & Q&A)")
    custom_q = st.text_input(
        "Ask anything about this portfolio:",
        placeholder="e.g., Why did GOLD_HEDGE get a high weight in Minimum-Volatility?",
    )
    if st.button("Ask Gemini") and custom_q.strip():
        if not user_api_key:
            st.warning("Please paste your Gemini API key in the left sidebar first.")
        else:
            qa_prompt = f"{prompt_context}\n\nUser Question: {custom_q}\nAnswer concisely in 4-6 sentences referencing the actual numbers above."
            with st.spinner("Generating answer..."):
                ans, model_used, err = call_gemini_advisor(user_api_key, qa_prompt)
            if ans:
                st.caption(f"Answered by `{model_used}`")
                st.markdown(ans)
            else:
                st.error(f"Gemini API error: {err}")