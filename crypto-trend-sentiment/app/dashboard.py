
import streamlit as st, pickle, tensorflow as tf
from config import settings
from data_fetch.coingecko_client import fetch_market_chart
from data_fetch.news_client import fetch_news_headlines
from nlp.sentiment import build_sentiment_pipeline, score_headlines
from features.indicators import build_feature_frame
from model.dataset import windowize

st.set_page_config(page_title="Crypto Trend Predictor", layout="wide")
st.title("📈 Crypto Trend Predictor with News & Social Sentiment")

symbol = st.sidebar.text_input("CoinGecko coin id", value="bitcoin")
window = st.sidebar.number_input("Window (days)", value=settings.DEFAULT_WINDOW, min_value=10, max_value=120, step=1)
days = st.sidebar.number_input("History days", value=365, min_value=60, max_value=2000, step=10)
run_pred = st.sidebar.button("Run Prediction")

prices = fetch_market_chart(symbol=symbol, days=days).rename(columns={"date":"ds"})
st.subheader("Price History")
st.line_chart(prices.set_index("ds")["price"])

arts = fetch_news_headlines(query=f"{symbol} OR bitcoin OR crypto", days=2)
heads = [a["title"] for a in arts]
if heads:
    st.subheader("Latest Headlines (48h)")
    for a in arts[:10]:
        st.write(f"- **{a['title']}**  
({a['source']})")
else:
    st.info("No NewsAPI key set or no headlines found. Sentiment will default to 0.")

nlp = build_sentiment_pipeline(model_name=settings.SENTI_MODEL)
senti = score_headlines(heads, nlp=nlp)
st.metric("Avg Sentiment (48h)", f"{senti['avg_score']:.2f}")

feat = build_feature_frame(prices.rename(columns={'ds':'date'}), senti_score=senti["avg_score"])
features = [c for c in feat.columns if c not in ("return_1d","date")]

if run_pred:
    try:
        model = tf.keras.models.load_model(settings.MODEL_PATH)
        with open(settings.SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        vals = scaler.transform(feat[features].values)
        feat_scaled = feat.copy(); feat_scaled[features] = vals
        X, _ = windowize(feat_scaled, features, target="return_1d", window=window)
        x_last = X[-1:]
        pred_ret = float(model.predict(x_last, verbose=0)[0][0])
        direction = "UP" if pred_ret > 0 else "DOWN"
        st.success(f"Prediction: {symbol} likely to go **{direction}** (next-day return ≈ {pred_ret:.2%})")
    except Exception as e:
        st.error(f"Model not trained yet or error: {e}")

st.caption("Educational use only — not financial advice.")
