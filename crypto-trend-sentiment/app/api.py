
from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf, pickle
from config import settings
from data_fetch.coingecko_client import fetch_market_chart
from data_fetch.news_client import fetch_news_headlines
from nlp.sentiment import build_sentiment_pipeline, score_headlines
from features.indicators import build_feature_frame
from model.dataset import windowize

app = FastAPI(title="Crypto Trend Predictor API")

class PredictRequest(BaseModel):
    symbol: str = "bitcoin"
    window: int = settings.DEFAULT_WINDOW

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    model = tf.keras.models.load_model(settings.MODEL_PATH)
    with open(settings.SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    prices = fetch_market_chart(symbol=req.symbol, days=120).rename(columns={"date":"ds"})
    arts = fetch_news_headlines(query=f"{req.symbol} OR bitcoin OR crypto", days=2)
    heads = [a["title"] for a in arts]
    nlp = build_sentiment_pipeline(model_name=settings.SENTI_MODEL)
    senti = score_headlines(heads, nlp=nlp)

    feat = build_feature_frame(prices.rename(columns={'ds':'date'}), senti_score=senti["avg_score"])
    features = [c for c in feat.columns if c not in ("return_1d","date")]
    vals = scaler.transform(feat[features].values)
    feat_scaled = feat.copy(); feat_scaled[features] = vals
    X, _ = windowize(feat_scaled, features, target="return_1d", window=req.window)
    x_last = X[-1:]
    pred_ret = float(model.predict(x_last, verbose=0)[0][0])
    return {
        "symbol": req.symbol,
        "direction": "UP" if pred_ret > 0 else "DOWN",
        "predicted_return": pred_ret,
        "sentiment_avg": senti["avg_score"],
        "headlines_used": int(senti["count"]),
    }
