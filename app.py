from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analytics import (
    AnomalyConfig,
    compute_indicators,
    detect_anomalies,
    fetch_financial_ratios,
    fetch_price_history,
    get_symbol_universe,
    ratios_to_kpis,
)


st.set_page_config(
    page_title="VNI Stock Analytics Dashboard",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_symbol_universe(exchange: str | None) -> pd.DataFrame:
    ex = exchange if exchange in {"HOSE", "HNX"} else None
    return get_symbol_universe(exchange=ex)  # type: ignore[arg-type]


@st.cache_data(ttl=15 * 60, show_spinner=False)
def cached_price_history(symbol: str, start: str, end: str, source: str, interval: str) -> pd.DataFrame:
    return fetch_price_history(symbol=symbol, start=start, end=end, source=source, interval=interval)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_ratios(symbol: str, source: str, period: str) -> pd.DataFrame:
    return fetch_financial_ratios(symbol=symbol, source=source, period=period)  # type: ignore[arg-type]


def format_symbol_label(row: pd.Series) -> str:
    sym = str(row.get("symbol", "")).upper()
    name = str(row.get("name", "")).strip()
    ex = str(row.get("exchange", "")).strip()
    parts = [sym]
    if name and name != "nan":
        parts.append(name)
    if ex and ex != "nan":
        parts.append(ex)
    return " — ".join(parts)


def build_chart(df: pd.DataFrame, show_ma: bool, show_anom: bool) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.2, 0.25],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}], [{"secondary_y": False}]],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["time"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=df["time"],
            y=df["volume"],
            name="Volume",
            marker_color="rgba(148,163,184,0.6)",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    if show_ma:
        if "ma_fast" in df.columns:
            fig.add_trace(
                go.Scatter(x=df["time"], y=df["ma_fast"], name="MA20", mode="lines", line=dict(color="#2563eb")),
                row=1,
                col=1,
                secondary_y=False,
            )
        if "ma_slow" in df.columns:
            fig.add_trace(
                go.Scatter(x=df["time"], y=df["ma_slow"], name="MA50", mode="lines", line=dict(color="#7c3aed")),
                row=1,
                col=1,
                secondary_y=False,
            )

    if show_anom and "is_anomaly" in df.columns:
        anom = df[df["is_anomaly"] == True].copy()  # noqa: E712
        if len(anom) > 0:
            fig.add_trace(
                go.Scatter(
                    x=anom["time"],
                    y=anom["close"],
                    name="Anomaly",
                    mode="markers",
                    marker=dict(size=10, color="#f59e0b", symbol="x"),
                    hovertemplate="Time=%{x}<br>Close=%{y}<extra></extra>",
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(x=df["time"], y=df["rsi"], name="RSI(14)", mode="lines", line=dict(color="#0f172a")), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(220,38,38,0.6)", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(22,163,74,0.6)", row=2, col=1)

    if "macd" in df.columns:
        fig.add_trace(go.Scatter(x=df["time"], y=df["macd"], name="MACD", mode="lines", line=dict(color="#2563eb")), row=3, col=1)
    if "macd_signal" in df.columns:
        fig.add_trace(go.Scatter(x=df["time"], y=df["macd_signal"], name="Signal", mode="lines", line=dict(color="#f97316")), row=3, col=1)
    if "macd_hist" in df.columns:
        fig.add_trace(
            go.Bar(
                x=df["time"],
                y=df["macd_hist"],
                name="Hist",
                marker_color="rgba(148,163,184,0.8)",
            ),
            row=3,
            col=1,
        )

    fig.update_layout(
        margin=dict(l=10, r=10, t=35, b=10),
        height=820,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_rangeslider_visible=False,
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Price", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Volume", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100])
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    return fig


st.title("📈 VNI Stock Analytics Dashboard")
st.caption("Dữ liệu từ `vnstock` (vnstock3) • Chỉ mang tính tham khảo, không phải khuyến nghị đầu tư.")

with st.sidebar:
    st.header("Tuỳ chỉnh")

    exchange = st.selectbox("Sàn", options=["All", "HOSE", "HNX"], index=0)
    symbols_df = cached_symbol_universe(None if exchange == "All" else exchange)
    if symbols_df.empty:
        st.error("Không tải được danh sách mã. Hãy thử lại hoặc kiểm tra kết nối mạng.")
        st.stop()

    labels = symbols_df.apply(format_symbol_label, axis=1).tolist()
    label_to_symbol = dict(zip(labels, symbols_df["symbol"].tolist()))

    default_idx = 0 if "VCI" not in symbols_df["symbol"].values else int(symbols_df.index[symbols_df["symbol"] == "VCI"][0])
    chosen_label = st.selectbox("Mã cổ phiếu", options=labels, index=min(default_idx, len(labels) - 1))
    symbol = label_to_symbol[chosen_label]

    st.subheader("Dữ liệu giá")
    quote_source = st.selectbox("Nguồn giá (Quote)", options=["KBS", "VCI", "DNSE"], index=0)
    interval = st.selectbox("Khung thời gian", options=["1D"], index=0, help="Bản demo tập trung khung ngày (1D).")

    today = dt.date.today()
    default_start = today - dt.timedelta(days=365 * 2)
    start_date = st.date_input("Từ ngày", value=default_start)
    end_date = st.date_input("Đến ngày", value=today)

    st.subheader("Chỉ báo kỹ thuật")
    show_ma = st.checkbox("Hiển thị MA20/MA50", value=True)
    rsi_period = st.slider("RSI period", min_value=5, max_value=30, value=14, step=1)
    ma20 = st.slider("MA nhanh", min_value=5, max_value=60, value=20, step=1)
    ma50 = st.slider("MA chậm", min_value=10, max_value=200, value=50, step=1)

    st.subheader("Phát hiện bất thường (Risk)")
    enable_anom = st.checkbox("Bật Isolation Forest", value=True)
    contamination = st.slider("Tỷ lệ anomaly (contamination)", 0.005, 0.1, 0.02, 0.005)
    n_estimators = st.slider("Số cây (n_estimators)", 100, 800, 300, 50)

    st.subheader("Chỉ số cơ bản")
    fin_source = st.selectbox("Nguồn tài chính (Finance)", options=["KBS", "VCI"], index=0)
    fin_period = st.selectbox("Kỳ báo cáo", options=["quarter", "year"], index=0)


start = start_date.strftime("%Y-%m-%d")
end = end_date.strftime("%Y-%m-%d")

with st.spinner("Đang tải dữ liệu giá..."):
    price_df = cached_price_history(symbol=symbol, start=start, end=end, source=quote_source, interval=interval)

if price_df.empty:
    st.warning("Không có dữ liệu giá trong khoảng thời gian đã chọn.")
    st.stop()

price_df = compute_indicators(
    price_df,
    ma_fast=ma20,
    ma_slow=ma50,
    rsi_period=rsi_period,
)

if enable_anom:
    cfg = AnomalyConfig(contamination=contamination, n_estimators=n_estimators)
    price_df, _ = detect_anomalies(price_df, cfg=cfg)

col_a, col_b, col_c, col_d = st.columns([1.2, 1.2, 1.2, 1.2])
last = price_df.iloc[-1]

col_a.metric("Close (latest)", f"{last['close']:,.0f}")
col_b.metric("Volume (latest)", f"{last['volume']:,.0f}" if pd.notna(last.get("volume")) else "N/A")

ret_20 = (price_df["close"].pct_change(20).iloc[-1] * 100.0) if len(price_df) > 20 else float("nan")
ret_60 = (price_df["close"].pct_change(60).iloc[-1] * 100.0) if len(price_df) > 60 else float("nan")
col_c.metric("Return 1M (20D)", f"{ret_20:,.2f}%" if pd.notna(ret_20) else "N/A")
col_d.metric("Return 3M (60D)", f"{ret_60:,.2f}%" if pd.notna(ret_60) else "N/A")

fig = build_chart(price_df, show_ma=show_ma, show_anom=enable_anom)
st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("Chỉ số cơ bản & tài chính (vnstock Finance)")

with st.spinner("Đang tải chỉ số tài chính..."):
    ratios_df = cached_ratios(symbol=symbol, source=fin_source, period=fin_period)

if ratios_df.empty:
    st.info("Không lấy được dữ liệu chỉ số tài chính cho mã này (hoặc nguồn hiện tại không hỗ trợ).")
else:
    kpis = ratios_to_kpis(ratios_df)
    if kpis:
        k1, k2, k3, k4, k5 = st.columns(5)
        cols = [k1, k2, k3, k4, k5]
        for i, (k, v) in enumerate(kpis.items()):
            cols[i].metric(k, f"{v:,.2f}")
    st.dataframe(ratios_df, width="stretch", height=320)

if enable_anom and "is_anomaly" in price_df.columns:
    st.subheader("Danh sách phiên bất thường")
    anom_df = price_df.loc[price_df["is_anomaly"] == True, ["time", "open", "high", "low", "close", "volume", "anomaly_score"]].copy()  # noqa: E712
    if anom_df.empty:
        st.caption("Không phát hiện phiên bất thường với cấu hình hiện tại.")
    else:
        anom_df = anom_df.sort_values("anomaly_score", ascending=False)
        st.dataframe(anom_df, width="stretch", height=240)

