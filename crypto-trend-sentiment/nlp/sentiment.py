
from typing import List, Dict
from transformers import pipeline

def build_sentiment_pipeline(model_name: str = "ProsusAI/finbert"):
    try:
        return pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)
    except Exception:
        fb = "distilbert-base-uncased-finetuned-sst-2-english"
        return pipeline("sentiment-analysis", model=fb, tokenizer=fb)

def score_headlines(headlines: List[str], nlp=None) -> Dict[str, float]:
    if not headlines:
        return {"count": 0, "avg_score": 0.0}
    nlp = nlp or build_sentiment_pipeline()
    results = nlp(headlines)
    total = 0.0
    for r in results:
        label = (r.get("label") or "").lower()
        score = float(r.get("score") or 0.0)
        if "neg" in label:
            total += -score
        elif "pos" in label or "bullish" in label:
            total += +score
        else:
            total += 0.0
    return {"count": len(headlines), "avg_score": total / max(len(headlines), 1)}
