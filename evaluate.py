"""Basic categorization and response-time evaluation."""
import json
import os
import time
import requests
from scripts.nlp_engine import categorize_article

BASE = os.path.dirname(os.path.abspath(__file__))
ARTICLES_FILE = os.path.join(BASE, "data", "articles.json")

def evaluate_categorization():
    """Show predicted category counts and optional labeled-test metrics."""
    if not os.path.exists(ARTICLES_FILE):
        print("No articles found. Fetch news from the app first.")
        return
    with open(ARTICLES_FILE, encoding="utf-8") as file:
        articles = json.load(file)
    predictions = [categorize_article(a.get("title", "") + " " + a.get("content", "")) for a in articles]
    print("Predicted category counts:")
    for label in sorted(set(predictions)):
        print(f"{label}: {predictions.count(label)}")
    test_path = os.path.join(BASE, "data", "test_articles.json")
    if not os.path.exists(test_path):
        print("Add labeled records to data/test_articles.json to calculate precision, recall, and F1-score.")
        return
    from sklearn.metrics import classification_report
    with open(test_path, encoding="utf-8") as file:
        test_data = json.load(file)
    actual = [x["category"] for x in test_data]
    predicted = [categorize_article(x.get("content", "")) for x in test_data]
    print(classification_report(actual, predicted, zero_division=0))

def measure_response_time():
    """Measure response time for the local summarization endpoint."""
    sample = "Technology companies announced new artificial intelligence tools today. The tools help organizations analyze information faster. Researchers said privacy and accuracy remain important."
    start = time.time()
    response = requests.post("http://127.0.0.1:5000/summarize_article",
                             data={"article": sample, "summary_type": "extractive"}, timeout=20)
    response.raise_for_status()
    print(f"Summarization response time: {time.time() - start:.3f} seconds")
    print("Summary:", response.json().get("summary"))

if __name__ == "__main__":
    evaluate_categorization()
    try:
        measure_response_time()
    except requests.RequestException as error:
        print("Could not measure response time:", error)
        print("Start app.py in another terminal and run evaluate.py again.")
