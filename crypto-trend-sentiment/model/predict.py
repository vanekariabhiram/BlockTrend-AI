
import argparse, pickle
import tensorflow as tf
from config import settings
from data_fetch.coingecko_client import fetch_market_chart
from data_fetch.news_client import fetch_news_headlines
from nlp.sentiment import build_sentiment_pipeline, score_headlines
from features.indicators import build_feature_frame
from model.dataset import windowize

def load_scaler():
    with open(settings.SCALER_PATH, "rb") as f:
        return pickle.load(f)

def main(symbol: str, window: int):
    model = tf.keras.models.load_model(settings.MODEL_PATH)
    scaler = load_scaler()
    prices = fetch_market_chart(symbol=symbol, days=120).rename(columns={"date":"ds"})
    arts = fetch_news_headlines(query=f"{symbol} OR bitcoin OR crypto", days=2)
    heads = [a["title"] for a in arts]
    nlp = build_sentiment_pipeline(model_name=settings.SENTI_MODEL)
    senti = score_headlines(heads, nlp=nlp)

    feat = build_feature_frame(prices.rename(columns={'ds':'date'}), senti_score=senti["avg_score"])
    features = [c for c in feat.columns if c not in ("return_1d","date")]
    vals = scaler.transform(feat[features].values)
    feat_scaled = feat.copy(); feat_scaled[features] = vals
    X, _ = windowize(feat_scaled, features, target="return_1d", window=window)
    x_last = X[-1:]
    pred_ret = float(model.predict(x_last, verbose=0)[0][0])
    direction = "UP" if pred_ret > 0 else "DOWN"
    print(f"Prediction: {symbol} likely to go {direction} (next-day return ≈ {pred_ret:.2%})")
    print(f"News sentiment avg: {senti['avg_score']:.2f} using {senti['count']} headlines")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", type=str, default=settings.DEFAULT_SYMBOL)
    p.add_argument("--window", type=int, default=settings.DEFAULT_WINDOW)
    args = p.parse_args()
    main(args.symbol, args.window)
