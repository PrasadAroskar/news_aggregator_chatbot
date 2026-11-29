"""Main Flask web application."""
import json
import os
import time
from flask import Flask, jsonify, render_template, request
from scripts.chatbot_interface import get_news_for_category
from scripts.nlp_engine import categorize_article, preprocess_articles
from scripts.summarizer import summarize_text

BASE = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_FILE = os.path.join(BASE, "data", "feedback.json")
app = Flask(__name__)

def save_feedback(item):
    """Append one feedback record to the local JSON file."""
    records = []
    if os.path.exists(FEEDBACK_FILE):
        try:
            with open(FEEDBACK_FILE, encoding="utf-8") as file:
                records = json.load(file)
        except (OSError, json.JSONDecodeError):
            records = []
    records.append(item)
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, ensure_ascii=False)

@app.route("/")
def home():
    """Render the home page."""
    return render_template("index.html")

@app.route("/get_news", methods=["POST"])
def get_news():
    """Fetch articles for the selected category and preprocess them."""
    category = request.form.get("category", "general").lower()
    articles = get_news_for_category(category)
    if articles:
        preprocess_articles(articles)
    results = []
    for article in articles:
        text = article.get("content") or article.get("description") or article.get("title", "")
        results.append({
            "source": article.get("source", "Unknown"),
            "title": article.get("title", "Untitled"),
            "description": article.get("description", ""),
            "content": text,
            "url": article.get("url", ""),
            "publishedAt": article.get("publishedAt", ""),
            "category": categorize_article(article.get("title", "") + " " + text)
        })
    return jsonify(results)

@app.route("/summarize_article", methods=["POST"])
def summarize_article():
    """Return a summary of the article text sent by the browser."""
    article = request.form.get("article", "")
    summary_type = request.form.get("summary_type", "extractive")
    return jsonify({"summary": summarize_text(article), "summary_type": summary_type})

@app.route("/categorize_article", methods=["POST"])
def categorize_article_route():
    """Return a category label for an article."""
    return jsonify({"category": categorize_article(request.form.get("article", ""))})

@app.route("/feedback", methods=["POST"])
def feedback():
    """Store the user's rating locally."""
    title = request.form.get("article", "Unknown article")
    try:
        rating = max(1, min(5, int(request.form.get("rating", "3"))))
    except ValueError:
        rating = 3
    save_feedback({"article": title, "rating": rating, "submittedAt": time.strftime("%Y-%m-%d %H:%M:%S")})
    return jsonify({"message": "Thank you for your feedback!"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5051")), debug=False)
