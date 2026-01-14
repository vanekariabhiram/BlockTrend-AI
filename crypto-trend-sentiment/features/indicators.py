
import pandas as pd

def sma(s, w): return s.rolling(w).mean()

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = (delta.clip(lower=0)).rolling(window).mean()
    down = (-delta.clip(upper=0)).rolling(window).mean()
    rs = up / (down + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_f = series.ewm(span=fast, adjust=False).mean()
    ema_s = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_f - ema_s
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def build_feature_frame(df_prices: pd.DataFrame, senti_score: float = 0.0) -> pd.DataFrame:
    df = df_prices.copy()
    df["sma_7"] = sma(df["price"], 7)
    df["sma_21"] = sma(df["price"], 21)
    df["rsi_14"] = rsi(df["price"], 14)
    macd_line, sig, hist = macd(df["price"])
    df["macd"] = macd_line
    df["macd_sig"] = sig
    df["macd_hist"] = hist
    df["sentiment"] = senti_score
    df["return_1d"] = df["price"].pct_change().shift(-1)
    df = df.dropna().reset_index(drop=True)
    return df
