"""Fetch articles from public RSS feeds; no paid API key is needed."""
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES_FILE = os.path.join(BASE, "data", "news_sources.json")
ARTICLES_FILE = os.path.join(BASE, "data", "articles.json")
HEADERS = {"User-Agent": "NewsAggregatorStudentProject/1.0"}

def clean_html(value):
    """Remove HTML markup from an RSS title or description."""
    if not value:
        return ""
    value = BeautifulSoup(value, "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", value).strip()

def fetch_news(category=None, limit_per_source=15):
    """Fetch RSS entries, remove duplicate links, and save articles to JSON."""
    with open(SOURCES_FILE, encoding="utf-8") as file:
        sources = json.load(file)["sources"]
    articles, seen = [], set()

    for source in sources:
        try:
            response = requests.get(source["url"], headers=HEADERS, timeout=15)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            items = root.findall(".//item")
            if not items:
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")

            count = 0
            for item in items:
                title = item.findtext("title") or item.findtext("{http://www.w3.org/2005/Atom}title")
                link = item.findtext("link")
                if not link:
                    link_node = item.find("{http://www.w3.org/2005/Atom}link")
                    link = link_node.attrib.get("href") if link_node is not None else ""
                description = item.findtext("description") or item.findtext("{http://www.w3.org/2005/Atom}summary")
                published = item.findtext("pubDate") or item.findtext("{http://www.w3.org/2005/Atom}updated")
                title, description, link = clean_html(title), clean_html(description), (link or "").strip()

                if not title or not link or link in seen:
                    continue
                seen.add(link)
                articles.append({
                    "source": source["name"], "title": title,
                    "description": description, "content": description or title,
                    "url": link, "publishedAt": published or ""
                })
                count += 1
                if count >= limit_per_source:
                    break
            print(f"Fetched {count} articles from {source['name']}")
        except Exception as error:
            print(f"Could not fetch {source['name']}: {error}")
        time.sleep(0.3)

    with open(ARTICLES_FILE, "w", encoding="utf-8") as file:
        json.dump(articles, file, indent=4, ensure_ascii=False)

    if category and category != "general":
        from scripts.nlp_engine import categorize_article
        articles = [a for a in articles if categorize_article(a["title"] + " " + a["content"]) == category]
    return articles

def load_saved_articles():
    """Load the most recently saved article collection."""
    if not os.path.exists(ARTICLES_FILE):
        return []
    try:
        with open(ARTICLES_FILE, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return []

if __name__ == "__main__":
    results = fetch_news()
    print(f"Saved {len(results)} articles.")
