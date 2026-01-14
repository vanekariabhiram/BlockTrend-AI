
import requests
from datetime import datetime, timedelta
from typing import List, Dict
from config import settings

def fetch_news_headlines(query: str = "bitcoin OR crypto", days: int = 2) -> List[Dict]:
    """Fetch headlines via NewsAPI. If key missing, return []."""
    if not settings.NEWSAPI_KEY:
        return []
    base = "https://newsapi.org/v2/everything"
    frm = (datetime.utcnow() - timedelta(days=days)).date().isoformat()
    params = {
        "q": query,
        "from": frm,
        "sortBy": "publishedAt",
        "language": "en",
        "pageSize": 100,
        "apiKey": settings.NEWSAPI_KEY,
    }
    r = requests.get(base, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    arts = data.get("articles", [])
    out = []
    for a in arts:
        out.append({
            "title": a.get("title") or "",
            "description": a.get("description") or "",
            "publishedAt": a.get("publishedAt") or "",
            "source": (a.get("source") or {}).get("name", ""),
            "url": a.get("url") or "",
        })
    return [x for x in out if x["title"]]
