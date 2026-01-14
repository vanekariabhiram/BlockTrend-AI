
# Crypto Trend Predictor with News & Social Sentiment

An end-to-end AI system that predicts cryptocurrency price movements by combining **historical market data** with **news & social sentiment analysis**.

## Quickstart
1) Create venv & install deps
```
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
2) (Optional) Add `NEWSAPI_KEY` in `.env` or environment.
3) Train:
```
python -m model.train --symbol bitcoin --days 365 --window 30 --epochs 8
```
4) Predict:
```
python -m model.predict --symbol bitcoin --window 30
```
5) Dashboard:
```
streamlit run app/dashboard.py
```
6) API:
```
uvicorn app.api:app --reload --port 8000
```

