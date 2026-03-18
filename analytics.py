from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


VNStockQuoteSource = Literal["KBS", "VCI", "DNSE"]
VNStockFinanceSource = Literal["KBS", "VCI"]
VNStockPeriod = Literal["quarter", "year"]


@dataclass(frozen=True)
class AnomalyConfig:
    contamination: float = 0.02
    n_estimators: int = 300
    random_state: int = 42


def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Available: {list(df.columns)}")


def _to_datetime_series(s: pd.Series) -> pd.Series:
    if np.issubdtype(s.dtype, np.datetime64):
        return s
    return pd.to_datetime(s, errors="coerce", utc=False)


def get_symbol_universe(exchange: Optional[Literal["HOSE", "HNX"]] = None) -> pd.DataFrame:
    """
    Returns a DataFrame of symbols and names using vnstock Listing.
    Best-effort: falls back to a small curated list if Listing fails.
    """
    try:
        from vnstock import Listing  # type: ignore

        listing = Listing()
        if exchange:
            df = listing.symbols_by_exchange(exchange)
        else:
            df = listing.all_symbols()

        # Try to normalize common column names to: symbol, name, exchange
        rename_map = {}
        for c in df.columns:
            cl = str(c).lower()
            if cl in {"symbol", "ticker", "code"}:
                rename_map[c] = "symbol"
            elif cl in {"name", "companyname", "company_name"}:
                rename_map[c] = "name"
            elif cl in {"exchange", "floor"}:
                rename_map[c] = "exchange"
        df = df.rename(columns=rename_map)

        if "symbol" not in df.columns:
            # Some sources return 'ticker'
            if "ticker" in df.columns:
                df = df.rename(columns={"ticker": "symbol"})
        if "name" not in df.columns:
            for alt in ["company_name", "companyName", "fullname", "full_name"]:
                if alt in df.columns:
                    df = df.rename(columns={alt: "name"})
                    break

        df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
        if "name" in df.columns:
            df["name"] = df["name"].astype(str).str.strip()
        if "exchange" in df.columns:
            df["exchange"] = df["exchange"].astype(str).str.upper().str.strip()
        df = df.dropna(subset=["symbol"]).drop_duplicates(subset=["symbol"]).sort_values("symbol")
        return df.reset_index(drop=True)
    except Exception:
        # Fallback: popular tickers across HOSE/HNX
        return pd.DataFrame(
            {
                "symbol": ["VCB", "VIC", "VNM", "HPG", "FPT", "MWG", "SSI", "ACB", "TCB", "GMD"],
                "name": [
                    "Vietcombank",
                    "Vingroup",
                    "Vinamilk",
                    "Hoa Phat",
                    "FPT Corp",
                    "Mobile World",
                    "SSI Securities",
                    "Asia Commercial Bank",
                    "Techcombank",
                    "Gemadept",
                ],
                "exchange": [None] * 10,
            }
        )


def fetch_price_history(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    interval: str = "1D",
    source: VNStockQuoteSource = "KBS",
    length: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch OHLCV history using vnstock Quote().history().
    If `length` is provided, vnstock will use a lookback window (e.g., "6M", "1Y").
    Returns columns: time, open, high, low, close, volume (sorted asc).
    """
    from vnstock import Quote  # type: ignore

    q = Quote(symbol=symbol.upper().strip(), source=source)
    if length:
        df = q.history(length=length, interval=interval)
    else:
        df = q.history(start=start, end=end, interval=interval)

    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    # Normalize columns (vnstock already tends to use these names)
    rename_map = {}
    for c in df.columns:
        cl = str(c).lower()
        if cl in {"time", "date", "datetime"}:
            rename_map[c] = "time"
        elif cl in {"open"}:
            rename_map[c] = "open"
        elif cl in {"high"}:
            rename_map[c] = "high"
        elif cl in {"low"}:
            rename_map[c] = "low"
        elif cl in {"close", "last"}:
            rename_map[c] = "close"
        elif cl in {"volume", "vol"}:
            rename_map[c] = "volume"
    df = df.rename(columns=rename_map).copy()

    _require_columns(df, ["time", "open", "high", "low", "close", "volume"])

    df["time"] = _to_datetime_series(df["time"])
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return df


def compute_indicators(
    df: pd.DataFrame,
    ma_fast: int = 20,
    ma_slow: int = 50,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
) -> pd.DataFrame:
    """
    Adds: ma_fast, ma_slow, rsi, macd, macd_signal, macd_hist
    Assumes df has 'close' (and ideally sorted by time asc).
    """
    if df.empty:
        out = df.copy()
        for c in ["ma_fast", "ma_slow", "rsi", "macd", "macd_signal", "macd_hist"]:
            out[c] = np.nan
        return out

    out = df.copy()
    _require_columns(out, ["close"])

    out["ma_fast"] = out["close"].rolling(ma_fast, min_periods=ma_fast).mean()
    out["ma_slow"] = out["close"].rolling(ma_slow, min_periods=ma_slow).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = 100 - (100 / (1 + rs))

    ema_fast = out["close"].ewm(span=macd_fast, adjust=False, min_periods=macd_slow).mean()
    ema_slow = out["close"].ewm(span=macd_slow, adjust=False, min_periods=macd_slow).mean()
    out["macd"] = ema_fast - ema_slow
    out["macd_signal"] = out["macd"].ewm(span=macd_signal, adjust=False, min_periods=macd_signal).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    return out


def detect_anomalies(
    df: pd.DataFrame,
    cfg: AnomalyConfig = AnomalyConfig(),
) -> Tuple[pd.DataFrame, IsolationForest]:
    """
    Uses Isolation Forest on robust features:
    - log_return: ln(close/close[-1])
    - range_pct: (high-low)/close
    - vol_z: z-score of log(volume)
    Returns df with columns: anomaly_score, is_anomaly
    """
    if df.empty:
        out = df.copy()
        out["anomaly_score"] = np.nan
        out["is_anomaly"] = False
        return out, IsolationForest()

    out = df.copy()
    _require_columns(out, ["close", "high", "low", "volume"])

    close = pd.to_numeric(out["close"], errors="coerce")
    vol = pd.to_numeric(out["volume"], errors="coerce").replace(0, np.nan)

    log_return = np.log(close / close.shift(1))
    range_pct = (pd.to_numeric(out["high"], errors="coerce") - pd.to_numeric(out["low"], errors="coerce")) / close

    log_vol = np.log(vol)
    vol_mu = log_vol.rolling(30, min_periods=10).mean()
    vol_sd = log_vol.rolling(30, min_periods=10).std()
    vol_z = (log_vol - vol_mu) / vol_sd

    feats = pd.DataFrame(
        {
            "log_return": log_return,
            "range_pct": range_pct,
            "vol_z": vol_z,
        }
    )
    feats = feats.replace([np.inf, -np.inf], np.nan)

    valid_mask = feats.notna().all(axis=1)
    X = feats.loc[valid_mask].to_numpy(dtype=float)

    model = IsolationForest(
        n_estimators=cfg.n_estimators,
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    if len(X) >= 20:
        model.fit(X)
        # decision_function: higher = more normal. We invert to make higher = more anomalous.
        score = -model.decision_function(X)
        pred = model.predict(X)  # -1 anomaly, 1 normal
        out["anomaly_score"] = np.nan
        out["is_anomaly"] = False
        out.loc[valid_mask, "anomaly_score"] = score
        out.loc[valid_mask, "is_anomaly"] = pred == -1
    else:
        out["anomaly_score"] = np.nan
        out["is_anomaly"] = False

    return out, model


def fetch_financial_ratios(
    symbol: str,
    source: VNStockFinanceSource = "KBS",
    period: VNStockPeriod = "quarter",
) -> pd.DataFrame:
    """
    Fetch financial ratios using vnstock Finance().ratio().
    Returns the raw DataFrame (best for display as table).
    """
    from vnstock import Finance  # type: ignore

    sym = symbol.upper().strip()
    # Backward/forward compatibility across vnstock versions:
    # some versions don't support `standardize_columns` in Finance.__init__().
    try:
        fin = Finance(symbol=sym, source=source, standardize_columns=True)
    except TypeError:
        fin = Finance(symbol=sym, source=source)
    df = fin.ratio(period=period)
    if df is None:
        return pd.DataFrame()
    return df


def ratios_to_kpis(ratios_df: pd.DataFrame) -> dict[str, float]:
    """
    Convert KBS-style ratio table (item_id + period columns) into a small KPI dict.
    Best-effort; returns numeric values for latest period.
    """
    if ratios_df is None or ratios_df.empty:
        return {}

    df = ratios_df.copy()
    if "item_id" not in df.columns:
        return {}

    period_cols = [c for c in df.columns if c not in {"item", "item_id"}]
    if not period_cols:
        return {}

    latest_col = sorted(period_cols)[-1]
    df_latest = df[["item_id", latest_col]].copy()
    df_latest[latest_col] = pd.to_numeric(df_latest[latest_col], errors="coerce")
    m = dict(zip(df_latest["item_id"].astype(str), df_latest[latest_col]))

    out: dict[str, float] = {}
    for k in ["pe", "pb", "roe", "roa", "beta"]:
        v = m.get(k)
        if v is not None and pd.notna(v):
            out[k.upper()] = float(v)
    return out

