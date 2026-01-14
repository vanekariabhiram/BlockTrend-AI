
import requests
import pandas as pd
from config import settings

def fetch_market_chart(symbol: str, vs_currency: str = "usd", days: int = 365) -> pd.DataFrame:
    """Fetch historical price/volume for a coin (by CoinGecko id, e.g., 'bitcoin'). Returns daily df."""
    url = f"{settings.COINGECKO_BASE}/coins/{symbol}/market_chart"
    r = requests.get(url, params={"vs_currency": vs_currency, "days": days}, timeout=30)
    r.raise_for_status()
    data = r.json()
    prices = data.get("prices", [])
    volumes = data.get("total_volumes", [])
    df_p = pd.DataFrame(prices, columns=["ts", "price"]).sort_values("ts")
    df_v = pd.DataFrame(volumes, columns=["ts", "volume"]).sort_values("ts")
    df = pd.merge_asof(df_p, df_v, on="ts")
    df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.date
    daily = df.groupby("date").agg(price=("price", "last"), volume=("volume", "sum")).reset_index()
    return daily.sort_values("date")
