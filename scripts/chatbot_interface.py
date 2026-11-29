"""Functions connecting the Flask interface to news and NLP modules."""
from scripts.news_fetcher import fetch_news, load_saved_articles
from scripts.nlp_engine import categorize_article
from scripts.summarizer import summarize_text

def get_news_for_category(category="general"):
    """Fetch fresh news; use locally saved articles if feeds are temporarily unavailable."""
    try:
        articles = fetch_news(category)
        if articles:
            return articles
    except Exception as error:
        print(f"News refresh failed: {error}")
    articles = load_saved_articles()
    if category != "general":
        articles = [a for a in articles if categorize_article(a.get("title","") + " " + a.get("content","")) == category]
    return articles

def summarize_article(article_text):
    """Create a short extractive summary."""
    return summarize_text(article_text)
