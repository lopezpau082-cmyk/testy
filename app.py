"""QuantEdge Analytics Streamlit app."""

import io
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import jarque_bera, kurtosis, skew
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG & DARK THEME
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="QuantEdge Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #080C14;
    color: #C8D8E8;
  }
  .stApp { background-color: #080C14; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1421 0%, #0A1018 100%);
    border-right: 1px solid #1E3A5F;
  }
  section[data-testid="stSidebar"] * { color: #A8C0D8 !important; }

  /* Metric cards */
  .metric-card {
    background: linear-gradient(135deg, #0D1928 0%, #111E30 100%);
    border: 1px solid #1E3A5F;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
    transition: border-color 0.2s ease;
  }
  .metric-card:hover { border-color: #00D4FF; }
  .metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4A7FA5;
    margin-bottom: 6px;
  }
  .metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #00D4FF;
    line-height: 1.1;
  }
  .metric-value.positive { color: #00E676; }
  .metric-value.negative { color: #FF4444; }
  .metric-value.neutral  { color: #00D4FF; }
  .metric-sub {
    font-size: 11px;
    color: #3D5C7A;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace;
  }

  /* Section headers */
  .section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #00D4FF;
    border-bottom: 1px solid #1E3A5F;
    padding-bottom: 10px;
    margin: 32px 0 20px 0;
  }

  /* Warning / info boxes */
  .info-box {
    background: #0D1928;
    border-left: 3px solid #00D4FF;
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 13px;
    color: #8AAAC8;
  }
  .warn-box {
    background: #1A1000;
    border-left: 3px solid #FF9800;
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 13px;
    color: #C8A060;
  }

  /* Hide default Streamlit header decorations */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 2rem; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #0D1421;
    border-radius: 10px;
    padding: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    letter-spacing: 1px;
    color: #4A7FA5;
    border-radius: 8px;
    padding: 8px 20px;
  }
  .stTabs [aria-selected="true"] {
    background: #1E3A5F !important;
    color: #00D4FF !important;
  }

  /* Slider & input widgets */
  .stSlider .thumb { background: #00D4FF !important; }
  .stSlider .track-fill { background: #00D4FF !important; }
  div[data-testid="stNumberInput"] input { background: #0D1928; border-color: #1E3A5F; color: #C8D8E8; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  COLUMN MAPPER
# ─────────────────────────────────────────────
COLUMN_ALIASES: Dict[str, List[str]] = {
    "timestamp": [
        "timestamp",
        "time",
        "date",
        "datetime",
        "open_time",
        "close_time",
        "trade_time",
        "entry_time",
        "exit_time",
        "fecha",
        "hora",
    ],
    "pnl": [
        "pnl",
        "profit",
        "profit/loss",
        "pl",
        "p&l",
        "net_profit",
        "net_pnl",
        "realized_pnl",
        "gain",
        "return",
        "resultado",
    ],
    "price": [
        "price",
        "close",
        "close_price",
        "entry_price",
        "exit_price",
        "fill_price",
        "avg_price",
        "precio",
    ],
    "side": [
        "side",
        "direction",
        "type",
        "trade_type",
        "order_side",
        "action",
        "buy_sell",
        "long_short",
        "tipo",
    ],
    "balance": [
        "balance",
        "equity",
        "account_balance",
        "running_balance",
        "cumulative_pnl",
        "capital",
        "saldo",
    ],
}


def auto_map_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Fuzzy-match DataFrame columns to canonical names."""
    mapping: Dict[str, Optional[str]] = {k: None for k in COLUMN_ALIASES}
    lowered = {c.lower().strip().replace(" ", "_"): c for c in df.columns}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                mapping[canonical] = lowered[alias]
                break
        if mapping[canonical] is None:
            for alias in aliases:
                for col_low, col_orig in lowered.items():
                    if alias in col_low:
                        mapping[canonical] = col_orig
                        break
                if mapping[canonical]:
                    break
    return mapping


# ─────────────────────────────────────────────
#  DATA INGESTION ENGINE
# ─────────────────────────────────────────────
class DataIngestionEngine:
    @staticmethod
    def load_csv(file) -> pd.DataFrame:
        try:
            return pd.read_csv(file, sep=None, engine="python")
        except Exception as exc:
            raise ValueError(f"CSV parse error: {exc}") from exc

    @staticmethod
    def load_excel(file) -> pd.DataFrame:
        try:
            xl = pd.ExcelFile(file)
            sheet = xl.sheet_names[0]
            return xl.parse(sheet)
        except Exception as exc:
            raise ValueError(f"Excel parse error: {exc}") from exc

    @staticmethod
    def load_pdf(file) -> pd.DataFrame:
        try:
            import pdfplumber

            tables = []
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    table = page.extract_table()
                    if table:
                        tables.extend(table)
            if not tables:
                raise ValueError("No tabular data found in PDF.")
            return pd.DataFrame(tables[1:], columns=tables[0])
        except ImportError as exc:
            raise ImportError(
                "pdfplumber is required for PDF ingestion. Add it to requirements.txt."
            ) from exc
        except Exception as exc:
            raise ValueError(f"PDF parse error: {exc}") from exc

    @classmethod
    def ingest(cls, file) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
        name = file.name.lower()
        if name.endswith(".csv"):
            df = cls.load_csv(file)
        elif name.endswith((".xlsx", ".xls")):
            df = cls.load_excel(file)
        elif name.endswith(".pdf"):
            df = cls.load_pdf(file)
        else:
            raise ValueError(f"Unsupported file type: {name}")

        df.columns = df.columns.astype(str)
        df.dropna(how="all", inplace=True)
        df.reset_index(drop=True, inplace=True)
        col_map = auto_map_columns(df)
        return df, col_map


# ─────────────────────────────────────────────
#  ANALYSIS ENGINE (OOP, vectorized)
# ─────────────────────────────────────────────
class AnalysisEngine:
    def __init__(
        self,
        pnl: np.ndarray,
        equity: np.ndarray,
        risk_free_rate: float = 0.0,
        trading_days: int = 252,
    ):
        self.pnl = pnl
        self.equity = equity
        self.rf = risk_free_rate / trading_days
        self.ann = trading_days

    def _returns(self) -> np.ndarray:
        """Percentage returns from equity curve."""
        eq = self.equity
        if len(eq) < 2:
            return np.array([])
        return np.diff(eq) / np.where(eq[:-1] == 0, np.nan, eq[:-1])

    def _downside_dev(self, returns: np.ndarray) -> float:
        neg = returns[returns < self.rf]
        if len(neg) == 0:
            return 1e-10
        return np.sqrt(np.mean((neg - self.rf) ** 2)) * np.sqrt(self.ann)

    def sharpe(self) -> float:
        r = self._returns()
        if len(r) == 0:
            return 0.0
        excess = r - self.rf
        std = np.std(excess, ddof=1)
        return float(np.mean(excess) / std * np.sqrt(self.ann)) if std > 0 else 0.0

    def sortino(self) -> float:
        r = self._returns()
        if len(r) == 0:
            return 0.0
        ann_ret = np.mean(r - self.rf) * self.ann
        dd = self._downside_dev(r)
        return float(ann_ret / dd) if dd > 0 else 0.0

    def calmar(self) -> float:
        mdd = self.max_drawdown()
        if mdd == 0:
            return 0.0
        r = self._returns()
        ann_ret = np.mean(r) * self.ann if len(r) > 0 else 0.0
        return float(ann_ret / abs(mdd))

    def omega(self, threshold: float = 0.0) -> float:
        r = self._returns()
        gains = r[r > threshold] - threshold
        losses = threshold - r[r <= threshold]
        return (
            float(np.sum(gains) / np.sum(losses))
            if np.sum(losses) > 0
            else float("inf")
        )

    def profit_factor(self) -> float:
        wins = self.pnl[self.pnl > 0]
        losses = self.pnl[self.pnl < 0]
        return (
            float(np.sum(wins) / abs(np.sum(losses)))
            if np.sum(losses) != 0
            else float("inf")
        )

    def expectancy(self) -> float:
        """Mathematical expectancy per trade."""
        wins = self.pnl[self.pnl > 0]
        losses = self.pnl[self.pnl < 0]
        if len(self.pnl) == 0:
            return 0.0
        wr = len(wins) / len(self.pnl)
        avg_w = np.mean(wins) if len(wins) > 0 else 0.0
        avg_l = np.mean(losses) if len(losses) > 0 else 0.0
        return float(wr * avg_w + (1 - wr) * avg_l)

    def recovery_factor(self) -> float:
        mdd = self.max_drawdown()
        total_profit = np.sum(self.pnl)
        return float(total_profit / abs(mdd)) if mdd != 0 else 0.0

    def profitability_index(self) -> float:
        """Win rate as percentage."""
        if len(self.pnl) == 0:
            return 0.0
        return float(np.sum(self.pnl > 0) / len(self.pnl) * 100)

    def drawdown_series(self) -> np.ndarray:
        roll_max = np.maximum.accumulate(self.equity)
        return (self.equity - roll_max) / np.where(roll_max == 0, 1, roll_max)

    def max_drawdown(self) -> float:
        dd = self.drawdown_series()
        return float(np.min(dd)) if len(dd) > 0 else 0.0

    def avg_drawdown_duration(self) -> float:
        dd = self.drawdown_series()
        in_dd = dd < 0
        durations = []
        count = 0
        for value in in_dd:
            if value:
                count += 1
            elif count > 0:
                durations.append(count)
                count = 0
        if count > 0:
            durations.append(count)
        return float(np.mean(durations)) if durations else 0.0

    def skewness(self) -> float:
        return float(skew(self.pnl)) if len(self.pnl) > 2 else 0.0

    def excess_kurtosis(self) -> float:
        return float(kurtosis(self.pnl)) if len(self.pnl) > 3 else 0.0

    def jarque_bera_test(self) -> Tuple[float, float]:
        if len(self.pnl) < 8:
            return 0.0, 1.0
        stat, pval = jarque_bera(self.pnl)
        return float(stat), float(pval)

    def rolling_volatility(self, window: int = 20) -> pd.Series:
        returns = pd.Series(self._returns())
        return returns.rolling(window).std() * np.sqrt(self.ann)

    def rolling_sharpe(self, window: int = 20) -> pd.Series:
        returns = pd.Series(self._returns())
        excess = returns - self.rf
        roll_mean = excess.rolling(window).mean()
        roll_std = excess.rolling(window).std()
        return (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(self.ann)

    def monte_carlo(
        self,
        n_iter: int = 5000,
        n_steps: Optional[int] = None,
        starting_capital: float = 10_000,
    ) -> Dict[str, np.ndarray | float]:
        if n_steps is None:
            n_steps = len(self.pnl)
        if n_steps == 0 or len(self.pnl) == 0:
            return {}

        rng = np.random.default_rng(42)
        paths = np.empty((n_iter, n_steps + 1))
        paths[:, 0] = starting_capital

        for i in range(n_iter):
            sample = rng.choice(self.pnl, size=n_steps, replace=True)
            paths[i, 1:] = starting_capital + np.cumsum(sample)

        terminal = paths[:, -1]
        prob_ruin = float(np.mean(terminal <= 0))

        return {
            "paths": paths,
            "terminal": terminal,
            "median_path": np.median(paths, axis=0),
            "ci_5": np.percentile(paths, 5, axis=0),
            "ci_95": np.percentile(paths, 95, axis=0),
            "prob_ruin": prob_ruin,
            "ci_terminal_low": float(np.percentile(terminal, 5)),
            "ci_terminal_high": float(np.percentile(terminal, 95)),
        }


PLOT_LAYOUT = dict(
    paper_bgcolor="#080C14",
    plot_bgcolor="#0D1421",
    font=dict(family="JetBrains Mono, monospace", color="#8AAAC8", size=11),
    xaxis=dict(gridcolor="#111E30", zeroline=False, linecolor="#1E3A5F"),
    yaxis=dict(gridcolor="#111E30", zeroline=False, linecolor="#1E3A5F"),
    margin=dict(l=50, r=30, t=50, b=50),
)


def metric_card(label: str, value: str, sub: str = "", color: str = "neutral"):
    st.markdown(
        f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value {color}">{value}</div>
      {'<div class="metric-sub">' + sub + '</div>' if sub else ''}
    </div>
    """,
        unsafe_allow_html=True,
    )


def fmt(v: float, decimals: int = 2, pct: bool = False, currency: bool = False) -> str:
    if np.isnan(v) or np.isinf(v):
        return "N/A"
    if currency:
        return f"${v:,.{decimals}f}"
    if pct:
        return f"{v:.{decimals}f}%"
    return f"{v:.{decimals}f}"


with st.sidebar:
    st.markdown(
        """
    <div style='text-align:center; padding: 20px 0 10px 0;'>
      <div style='font-family: JetBrains Mono; font-size: 20px; font-weight:700; color:#00D4FF; letter-spacing:3px;'>QUANTEDGE</div>
      <div style='font-family: JetBrains Mono; font-size: 10px; color:#3D5C7A; letter-spacing:2px; margin-top:4px;'>ANALYTICS PLATFORM v2.0</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("**⚙️ PARAMETERS**")

    risk_free_rate = st.slider(
        "Risk-Free Rate (annual %)",
        0.0,
        10.0,
        4.0,
        0.1,
        help="Annual risk-free rate used in Sharpe / Sortino calculations.",
    ) / 100

    starting_capital = st.number_input(
        "Starting Capital ($)",
        min_value=1_000,
        max_value=10_000_000,
        value=10_000,
        step=1_000,
    )

    mc_iterations = st.select_slider(
        "Monte Carlo Iterations",
        options=[1_000, 2_500, 5_000, 10_000, 25_000],
        value=5_000,
    )

    rolling_window = st.slider("Rolling Analytics Window (trades)", 5, 60, 20)

    st.divider()
    st.markdown(
        """
    <div style='font-family: JetBrains Mono; font-size: 10px; color:#3D5C7A; line-height:1.8;'>
    SUPPORTED PLATFORMS<br>
    • MetaTrader 4/5<br>
    • TradingView CSV<br>
    • NinjaTrader<br>
    • Custom CSV / Excel<br>
    • PDF Statement
    </div>
    """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
<div style='border-bottom: 1px solid #1E3A5F; padding-bottom: 20px; margin-bottom: 30px;'>
  <div style='font-family: JetBrains Mono; font-size: 28px; font-weight: 700; color: #C8D8E8; letter-spacing: 2px;'>
    📊 BACKTEST ANALYTICS
  </div>
  <div style='font-family: JetBrains Mono; font-size: 12px; color: #3D5C7A; letter-spacing: 2px; margin-top: 6px;'>
    INSTITUTIONAL-GRADE QUANTITATIVE ANALYSIS
  </div>
</div>
""",
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload trading data  (CSV, Excel, or PDF)",
    type=["csv", "xlsx", "xls", "pdf"],
    help="Supports MetaTrader, TradingView, NinjaTrader, or any custom export.",
)


def generate_sample_data(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    pnl = rng.normal(loc=15, scale=120, size=n)
    ts = pd.date_range("2023-01-01", periods=n, freq="B")
    bal = starting_capital + np.cumsum(pnl)
    sides = rng.choice(["BUY", "SELL"], size=n)
    return pd.DataFrame(
        {"timestamp": ts, "pnl": pnl, "balance": bal, "side": sides}
    )


use_sample = False
if not uploaded_file:
    st.markdown(
        """
    <div class="info-box">
      ℹ️ No file uploaded — <strong>sample data</strong> with 300 synthetic trades is loaded for demonstration.
      Upload your own CSV, Excel, or PDF to analyse real trading results.
    </div>
    """,
        unsafe_allow_html=True,
    )
    use_sample = True


@st.cache_data(show_spinner=False)
def process_file(file_bytes: bytes, file_name: str):
    file_like = io.BytesIO(file_bytes)
    file_like.name = file_name
    return DataIngestionEngine.ingest(file_like)


try:
    if use_sample:
        df_raw = generate_sample_data()
        col_map = auto_map_columns(df_raw)
    else:
        with st.spinner("🔄 Ingesting and mapping data …"):
            df_raw, col_map = process_file(uploaded_file.read(), uploaded_file.name)

    if df_raw.empty:
        st.error("❌ The uploaded file is empty or could not be parsed.")
        st.stop()

    unmapped = [k for k, v in col_map.items() if v is None]
    if unmapped and not use_sample:
        st.markdown(
            '<div class="warn-box">⚠️ Some columns could not be auto-mapped. Select them manually:</div>',
            unsafe_allow_html=True,
        )
        with st.expander("🗂  Column Mapping", expanded=True):
            available = ["— skip —"] + list(df_raw.columns)
            for field in unmapped:
                selection = st.selectbox(
                    f"{field.upper()}", available, key=f"map_{field}"
                )
                if selection != "— skip —":
                    col_map[field] = selection

    pnl_col = col_map.get("pnl")
    bal_col = col_map.get("balance")
    ts_col = col_map.get("timestamp")

    if pnl_col and pnl_col in df_raw.columns:
        df_raw[pnl_col] = pd.to_numeric(df_raw[pnl_col], errors="coerce")
        pnl_arr = df_raw[pnl_col].dropna().values
    else:
        st.error("❌ PnL column not found. Please map it manually above.")
        st.stop()

    if bal_col and bal_col in df_raw.columns:
        df_raw[bal_col] = pd.to_numeric(df_raw[bal_col], errors="coerce")
        equity_arr = df_raw[bal_col].ffill().dropna().values
    else:
        equity_arr = starting_capital + np.cumsum(pnl_arr)

    if ts_col and ts_col in df_raw.columns:
        df_raw[ts_col] = pd.to_datetime(df_raw[ts_col], errors="coerce")

    if len(pnl_arr) == 0:
        st.error("❌ PnL series is empty after cleaning.")
        st.stop()

    engine = AnalysisEngine(pnl_arr, equity_arr, risk_free_rate=risk_free_rate)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📈  OVERVIEW",
            "📉  DRAWDOWN",
            "🎲  MONTE CARLO",
            "🔬  STATISTICS",
            "🗓  HEATMAPS",
        ]
    )

    with tab1:
        st.markdown(
            '<div class="section-header">PERFORMANCE SNAPSHOT</div>',
            unsafe_allow_html=True,
        )

        sharpe = engine.sharpe()
        sortino = engine.sortino()
        calmar = engine.calmar()
        omega = engine.omega()
        pf = engine.profit_factor()
        expectancy = engine.expectancy()
        recovery_factor = engine.recovery_factor()
        profitability_index = engine.profitability_index()
        mdd = engine.max_drawdown()
        n_trades = len(pnl_arr)
        total_pnl = float(np.sum(pnl_arr))

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            metric_card(
                "Total PnL",
                fmt(total_pnl, currency=True),
                f"{n_trades} trades",
                "positive" if total_pnl >= 0 else "negative",
            )
        with c2:
            metric_card(
                "Sharpe Ratio",
                fmt(sharpe),
                "annualised",
                "positive" if sharpe >= 1 else "negative" if sharpe < 0 else "neutral",
            )
        with c3:
            metric_card(
                "Sortino Ratio",
                fmt(sortino),
                "downside only",
                "positive" if sortino >= 1 else "negative" if sortino < 0 else "neutral",
            )
        with c4:
            metric_card(
                "Max Drawdown",
                fmt(mdd * 100, pct=True),
                "peak-to-trough",
                "negative" if mdd < -0.2 else "neutral",
            )
        with c5:
            metric_card(
                "Profit Factor",
                fmt(pf),
                "gross win / loss",
                "positive" if pf >= 1.5 else "negative" if pf < 1 else "neutral",
            )

        c6, c7, c8, c9, c10 = st.columns(5)
        with c6:
            metric_card("Calmar Ratio", fmt(calmar), "ret / MDD", "neutral")
        with c7:
            metric_card("Omega Ratio", fmt(omega), "all moments", "neutral")
        with c8:
            metric_card(
                "Expectancy",
                fmt(expectancy, currency=True),
                "per trade",
                "positive" if expectancy > 0 else "negative",
            )
        with c9:
            metric_card(
                "Recovery Factor",
                fmt(recovery_factor),
                "profit / MDD",
                "neutral",
            )
        with c10:
            metric_card(
                "Win Rate",
                fmt(profitability_index, pct=True),
                "% profitable trades",
                "positive" if profitability_index >= 50 else "negative",
            )

        st.markdown(
            '<div class="section-header">EQUITY CURVE</div>',
            unsafe_allow_html=True,
        )

        scale_toggle = st.radio("Scale", ["Linear", "Logarithmic"], horizontal=True)

        x_axis = (
            df_raw[ts_col].values[: len(equity_arr)]
            if ts_col and ts_col in df_raw.columns
            else np.arange(len(equity_arr))
        )

        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=x_axis,
                y=equity_arr,
                mode="lines",
                name="Equity",
                line=dict(color="#00D4FF", width=2),
                fill="tozeroy",
                fillcolor="rgba(0,212,255,0.06)",
            )
        )
        fig_eq.update_layout(
            **PLOT_LAYOUT,
            title=dict(text="Equity Curve", font=dict(size=13, color="#C8D8E8")),
            yaxis_type="log" if scale_toggle == "Logarithmic" else "linear",
            height=380,
        )
        st.plotly_chart(fig_eq, use_container_width=True)

        st.markdown(
            '<div class="section-header">PNL DISTRIBUTION</div>',
            unsafe_allow_html=True,
        )

        kde_x = np.linspace(pnl_arr.min(), pnl_arr.max(), 300)
        kde_y = stats.gaussian_kde(pnl_arr)(kde_x)

        fig_dist = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dist.add_trace(
            go.Histogram(
                x=pnl_arr,
                nbinsx=50,
                name="PnL Histogram",
                marker_color="rgba(0,212,255,0.4)",
                marker_line=dict(color="#00D4FF", width=0.5),
            )
        )
        fig_dist.add_trace(
            go.Scatter(
                x=kde_x,
                y=kde_y,
                name="KDE",
                mode="lines",
                line=dict(color="#FF6B35", width=2),
            ),
            secondary_y=True,
        )
        fig_dist.update_layout(
            **PLOT_LAYOUT,
            height=360,
            title=dict(
                text="PnL Distribution + KDE", font=dict(size=13, color="#C8D8E8")
            ),
        )
        fig_dist.update_yaxes(title_text="Frequency", secondary_y=False)
        fig_dist.update_yaxes(title_text="Density", secondary_y=True)
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown(
            '<div class="section-header">ROLLING ANALYTICS</div>',
            unsafe_allow_html=True,
        )
        roll_vol = engine.rolling_volatility(rolling_window)
        roll_sharpe = engine.rolling_sharpe(rolling_window)

        fig_roll = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=(
                "Rolling Volatility (annualised)",
                f"Rolling Sharpe ({rolling_window}-period)",
            ),
        )
        fig_roll.add_trace(
            go.Scatter(
                y=roll_vol.values,
                mode="lines",
                name="Volatility",
                line=dict(color="#FFB347", width=1.5),
            ),
            row=1,
            col=1,
        )
        fig_roll.add_trace(
            go.Scatter(
                y=roll_sharpe.values,
                mode="lines",
                name="Sharpe",
                line=dict(color="#00E676", width=1.5),
            ),
            row=2,
            col=1,
        )
        fig_roll.add_hline(y=0, line=dict(color="#3D5C7A", dash="dash"), row=2, col=1)
        fig_roll.update_layout(**PLOT_LAYOUT, height=460, showlegend=True)
        st.plotly_chart(fig_roll, use_container_width=True)

    with tab2:
        st.markdown(
            '<div class="section-header">DRAWDOWN ANALYSIS</div>',
            unsafe_allow_html=True,
        )

        avg_dur = engine.avg_drawdown_duration()
        dd_arr = engine.drawdown_series()

        dc1, dc2, dc3 = st.columns(3)
        with dc1:
            metric_card("Max Drawdown", fmt(mdd * 100, pct=True), "worst peak-to-trough", "negative")
        with dc2:
            metric_card("Avg DD Duration", f"{avg_dur:.1f}", "trades in drawdown", "neutral")
        with dc3:
            metric_card("Recovery Factor", fmt(recovery_factor), "total profit / MDD", "neutral")

        fig_uw = go.Figure()
        fig_uw.add_trace(
            go.Scatter(
                x=x_axis[: len(dd_arr)],
                y=dd_arr * 100,
                fill="tozeroy",
                fillcolor="rgba(255,68,68,0.15)",
                line=dict(color="#FF4444", width=1.5),
                name="Drawdown %",
            )
        )
        fig_uw.update_layout(
            **PLOT_LAYOUT,
            title=dict(
                text="Underwater Chart — Drawdown Depth & Recovery",
                font=dict(size=13, color="#C8D8E8"),
            ),
            yaxis_title="Drawdown (%)",
            height=380,
        )
        st.plotly_chart(fig_uw, use_container_width=True)

        dd_periods = []
        count = 0
        for value in dd_arr < 0:
            if value:
                count += 1
            elif count > 0:
                dd_periods.append(count)
                count = 0
        if count > 0:
            dd_periods.append(count)

        if dd_periods:
            fig_dd_hist = go.Figure(
                go.Histogram(
                    x=dd_periods,
                    nbinsx=30,
                    marker_color="rgba(255,68,68,0.5)",
                    marker_line=dict(color="#FF4444", width=0.5),
                )
            )
            fig_dd_hist.update_layout(
                **PLOT_LAYOUT,
                title=dict(
                    text="Drawdown Duration Distribution (trades)",
                    font=dict(size=13, color="#C8D8E8"),
                ),
                height=300,
            )
            st.plotly_chart(fig_dd_hist, use_container_width=True)

    with tab3:
        st.markdown(
            '<div class="section-header">MONTE CARLO ENGINE</div>',
            unsafe_allow_html=True,
        )

        with st.spinner(f"🎲 Running {mc_iterations:,} simulations …"):
            mc = engine.monte_carlo(
                n_iter=mc_iterations, starting_capital=starting_capital
            )

        if mc:
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                metric_card(
                    "Prob. of Ruin",
                    fmt(mc["prob_ruin"] * 100, pct=True),
                    "equity → 0",
                    "negative" if mc["prob_ruin"] > 0.05 else "positive",
                )
            with mc2:
                metric_card(
                    "5th Pct Terminal",
                    fmt(mc["ci_terminal_low"], currency=True),
                    "worst-case 95% CI",
                    "negative",
                )
            with mc3:
                metric_card(
                    "95th Pct Terminal",
                    fmt(mc["ci_terminal_high"], currency=True),
                    "best-case 95% CI",
                    "positive",
                )

            sample_paths = mc["paths"][
                np.random.choice(mc_iterations, size=min(200, mc_iterations), replace=False)
            ]
            steps = np.arange(sample_paths.shape[1])

            fig_mc = go.Figure()
            for path in sample_paths:
                fig_mc.add_trace(
                    go.Scatter(
                        x=steps,
                        y=path,
                        mode="lines",
                        line=dict(color="rgba(0,212,255,0.03)", width=1),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            fig_mc.add_trace(
                go.Scatter(
                    x=steps,
                    y=mc["ci_5"],
                    mode="lines",
                    name="5th Pct",
                    line=dict(color="#FF4444", width=2, dash="dash"),
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=steps,
                    y=mc["ci_95"],
                    mode="lines",
                    name="95th Pct",
                    line=dict(color="#00E676", width=2, dash="dash"),
                    fill="tonexty",
                    fillcolor="rgba(0,230,118,0.04)",
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=steps,
                    y=mc["median_path"],
                    mode="lines",
                    name="Median Path",
                    line=dict(color="#FFB347", width=2.5),
                )
            )
            fig_mc.update_layout(
                **PLOT_LAYOUT,
                title=dict(
                    text=f"Monte Carlo ({mc_iterations:,} paths) — Bootstrap Resampling",
                    font=dict(size=13, color="#C8D8E8"),
                ),
                yaxis_title="Equity ($)",
                height=440,
            )
            st.plotly_chart(fig_mc, use_container_width=True)

            fig_term = go.Figure()
            fig_term.add_trace(
                go.Histogram(
                    x=mc["terminal"],
                    nbinsx=80,
                    marker_color="rgba(0,212,255,0.4)",
                    marker_line=dict(color="#00D4FF", width=0.3),
                    name="Terminal Equity",
                )
            )
            fig_term.add_vline(
                x=starting_capital,
                line=dict(color="#FF4444", dash="dash", width=1.5),
                annotation_text="Starting Capital",
                annotation_font_color="#FF4444",
            )
            fig_term.add_vline(
                x=mc["ci_terminal_low"],
                line=dict(color="#FF9800", dash="dot", width=1),
                annotation_text="5th pct",
                annotation_font_color="#FF9800",
            )
            fig_term.add_vline(
                x=mc["ci_terminal_high"],
                line=dict(color="#00E676", dash="dot", width=1),
                annotation_text="95th pct",
                annotation_font_color="#00E676",
            )
            fig_term.update_layout(
                **PLOT_LAYOUT,
                title=dict(
                    text="Terminal Equity Distribution",
                    font=dict(size=13, color="#C8D8E8"),
                ),
                height=340,
            )
            st.plotly_chart(fig_term, use_container_width=True)

    with tab4:
        st.markdown(
            '<div class="section-header">DISTRIBUTION ANALYSIS</div>',
            unsafe_allow_html=True,
        )

        skewness = engine.skewness()
        excess_kurtosis = engine.excess_kurtosis()
        jb_stat, jb_p = engine.jarque_bera_test()

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            metric_card(
                "Skewness",
                fmt(skewness),
                "negative = left-tail",
                "negative" if skewness < -0.5 else "neutral",
            )
        with sc2:
            metric_card(
                "Excess Kurtosis",
                fmt(excess_kurtosis),
                ">0 = fat tails",
                "negative" if excess_kurtosis > 1 else "neutral",
            )
        with sc3:
            metric_card("JB Statistic", fmt(jb_stat), "normality test", "neutral")
        with sc4:
            normal_text = "Non-normal ⚠️" if jb_p < 0.05 else "Normal ✔"
            metric_card(
                "JB p-value",
                fmt(jb_p, 4),
                normal_text,
                "negative" if jb_p < 0.05 else "positive",
            )

        if jb_p < 0.05:
            st.markdown(
                """
            <div class="warn-box">
              ⚠️ <strong>Fat Tails Detected</strong> — Jarque-Bera rejects normality (p < 0.05).
              Standard deviation-based risk metrics (Sharpe, VaR) may underestimate tail risk.
              Consider Conditional VaR (CVaR) and stress-testing.
            </div>
            """,
                unsafe_allow_html=True,
            )

        theoretical_q = np.linspace(0.01, 0.99, len(pnl_arr))
        theoretical_vals = stats.norm.ppf(
            theoretical_q,
            loc=np.mean(pnl_arr),
            scale=np.std(pnl_arr),
        )
        actual_vals = np.sort(pnl_arr)

        fig_qq = go.Figure()
        fig_qq.add_trace(
            go.Scatter(
                x=theoretical_vals,
                y=actual_vals,
                mode="markers",
                marker=dict(color="#00D4FF", size=4, opacity=0.7),
                name="Quantiles",
            )
        )
        min_v = min(theoretical_vals.min(), actual_vals.min())
        max_v = max(theoretical_vals.max(), actual_vals.max())
        fig_qq.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                line=dict(color="#FF4444", dash="dash"),
                name="Normal Reference",
            )
        )
        fig_qq.update_layout(
            **PLOT_LAYOUT,
            title=dict(
                text="Q-Q Plot — Deviation from Normality",
                font=dict(size=13, color="#C8D8E8"),
            ),
            xaxis_title="Theoretical Normal Quantiles",
            yaxis_title="Actual PnL Quantiles",
            height=380,
        )
        st.plotly_chart(fig_qq, use_container_width=True)

        cum_ret = np.cumsum(pnl_arr)
        fig_cum = go.Figure(
            go.Scatter(
                y=cum_ret,
                mode="lines",
                name="Cumulative PnL",
                line=dict(color="#00E676", width=2),
                fill="tozeroy",
                fillcolor="rgba(0,230,118,0.05)",
            )
        )
        fig_cum.update_layout(
            **PLOT_LAYOUT,
            title=dict(text="Cumulative PnL", font=dict(size=13, color="#C8D8E8")),
            height=300,
        )
        st.plotly_chart(fig_cum, use_container_width=True)

    with tab5:
        st.markdown(
            '<div class="section-header">TEMPORAL PERFORMANCE HEATMAPS</div>',
            unsafe_allow_html=True,
        )

        if ts_col and ts_col in df_raw.columns:
            df_heat = df_raw[[ts_col, pnl_col]].copy().dropna()
            df_heat.columns = ["ts", "pnl"]
            df_heat["ts"] = pd.to_datetime(df_heat["ts"], errors="coerce")
            df_heat.dropna(subset=["ts"], inplace=True)
            df_heat["dow"] = df_heat["ts"].dt.day_name()
            df_heat["hour"] = df_heat["ts"].dt.hour

            days_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            dow_pnl = (
                df_heat.groupby("dow")["pnl"]
                .agg(["sum", "count", "mean"])
                .reindex(days_order)
                .fillna(0)
            )

            fig_dow = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Total PnL by Day", "Avg PnL by Day"),
            )
            fig_dow.add_trace(
                go.Bar(
                    x=dow_pnl.index,
                    y=dow_pnl["sum"],
                    marker_color=[
                        "#00E676" if value >= 0 else "#FF4444"
                        for value in dow_pnl["sum"]
                    ],
                    name="Total PnL",
                ),
                row=1,
                col=1,
            )
            fig_dow.add_trace(
                go.Bar(
                    x=dow_pnl.index,
                    y=dow_pnl["mean"],
                    marker_color=[
                        "#00D4FF" if value >= 0 else "#FF9800"
                        for value in dow_pnl["mean"]
                    ],
                    name="Avg PnL",
                ),
                row=1,
                col=2,
            )
            fig_dow.update_layout(
                **PLOT_LAYOUT,
                height=360,
                title=dict(
                    text="Day-of-Week Analysis", font=dict(size=13, color="#C8D8E8")
                ),
            )
            st.plotly_chart(fig_dow, use_container_width=True)

            hour_pnl = (
                df_heat.groupby("hour")["pnl"].agg(["sum", "mean"]).reindex(range(24)).fillna(0)
            )

            fig_hour = go.Figure(
                go.Bar(
                    x=hour_pnl.index,
                    y=hour_pnl["sum"],
                    marker_color=[
                        "#00E676" if value >= 0 else "#FF4444"
                        for value in hour_pnl["sum"]
                    ],
                    name="Total PnL by Hour",
                )
            )
            fig_hour.update_layout(
                **PLOT_LAYOUT,
                title=dict(
                    text="Hour-of-Day Analysis", font=dict(size=13, color="#C8D8E8")
                ),
                xaxis=dict(tickmode="linear", tick0=0, dtick=1, title="Hour (UTC)"),
                yaxis_title="Total PnL ($)",
                height=340,
            )
            st.plotly_chart(fig_hour, use_container_width=True)

            pivot = (
                df_heat.pivot_table(values="pnl", index="dow", columns="hour", aggfunc="sum")
                .reindex(days_order)
                .fillna(0)
            )
            fig_2d = go.Figure(
                go.Heatmap(
                    z=pivot.values,
                    x=[f"{hour:02d}:00" for hour in pivot.columns],
                    y=pivot.index,
                    colorscale=[[0, "#FF2222"], [0.5, "#1A2A3A"], [1, "#00E676"]],
                    colorbar=dict(title="PnL ($)", tickfont=dict(size=10)),
                )
            )
            fig_2d.update_layout(
                **PLOT_LAYOUT,
                title=dict(
                    text="2D Heatmap — PnL by Hour & Day",
                    font=dict(size=13, color="#C8D8E8"),
                ),
                height=340,
            )
            st.plotly_chart(fig_2d, use_container_width=True)
        else:
            st.markdown(
                """
            <div class="warn-box">
              ⚠️ No timestamp column detected. Heatmaps require datetime data.
              Please upload a file that includes trade timestamps.
            </div>
            """,
                unsafe_allow_html=True,
            )

except Exception as exc:
    st.error(f"❌ An error occurred: {exc}")
    st.exception(exc)
