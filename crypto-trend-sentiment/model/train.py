
import argparse, os
from config import settings
from data_fetch.coingecko_client import fetch_market_chart
from data_fetch.news_client import fetch_news_headlines
from nlp.sentiment import build_sentiment_pipeline, score_headlines
from features.indicators import build_feature_frame
from model.dataset import windowize, scale_features
from model.lstm_model import build_lstm

def main(symbol: str, days: int, window: int, epochs: int):
    print(f"Fetching price data for {symbol} ...")
    prices = fetch_market_chart(symbol=symbol, days=days).rename(columns={"date":"ds"})
    print(f"Rows: {len(prices)}")

    print("Fetching news headlines (optional) ...")
    arts = fetch_news_headlines(query=f"{symbol} OR bitcoin OR crypto", days=2)
    heads = [a["title"] for a in arts]
    nlp = build_sentiment_pipeline(model_name=settings.SENTI_MODEL)
    senti = score_headlines(heads, nlp=nlp)
    print(f"Sentiment avg: {senti['avg_score']:.3f} over {senti['count']} headlines")

    feat = build_feature_frame(prices.rename(columns={'ds':'date'}), senti_score=senti["avg_score"])
    features = [c for c in feat.columns if c not in ("return_1d","date")]
    target = "return_1d"

    # hold-out last 30 days for test
    train_df, test_df = feat.iloc[:-30], feat.iloc[-30:]
    train_df_s, test_df_s = scale_features(train_df, test_df, features)

    X_train, y_train = windowize(train_df_s, features, target, window)
    X_test, y_test = windowize(test_df_s, features, target, window)
    print(f"X_train:{X_train.shape} X_test:{X_test.shape}")

    model = build_lstm(input_shape=(window, len(features)))
    os.makedirs(settings.ARTIFACT_DIR, exist_ok=True)
    print("Training ...")
    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=32, verbose=1)
    model.save(settings.MODEL_PATH)
    print(f"Saved model to {settings.MODEL_PATH}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", type=str, default=settings.DEFAULT_SYMBOL)
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--window", type=int, default=settings.DEFAULT_WINDOW)
    p.add_argument("--epochs", type=int, default=settings.DEFAULT_EPOCHS)
    args = p.parse_args()
    main(args.symbol, args.days, args.window, args.epochs)
