"""Run the chapter's labeled categorization and summarization timing evaluation."""
import json
import os
import time
from sklearn.metrics import accuracy_score, classification_report
from scripts.nlp_engine import categorize_article

BASE = os.path.dirname(os.path.abspath(__file__))
ARTICLES_FILE = os.path.join(BASE, "data", "articles.json")
TEST_FILE = os.path.join(BASE, "data", "test_articles.json")


def evaluate_categorization():
    """Print live article category counts and labeled test-set metrics."""
    if os.path.exists(ARTICLES_FILE):
        with open(ARTICLES_FILE, encoding="utf-8") as file:
            articles = json.load(file)
        predictions = [categorize_article(a.get("title", "") + " " + a.get("content", "")) for a in articles]
        print("Predicted category counts:")
        for label in sorted(set(predictions)):
            print(f"{label}: {predictions.count(label)}")
    else:
        print("No fetched RSS articles are saved; skipping live category counts.")

    if not os.path.exists(TEST_FILE):
        print("No labeled test set found at data/test_articles.json.")
        return
    with open(TEST_FILE, encoding="utf-8") as file:
        test_data = json.load(file)
    actual = [item["category"] for item in test_data]
    predicted = [categorize_article(item.get("title", "") + " " + item.get("content", "")) for item in test_data]
    print(f"Categorization accuracy: {accuracy_score(actual, predicted):.3f}")
    print(classification_report(actual, predicted, zero_division=0))


def measure_response_time():
    """Measure the summarization endpoint using Flask's local test client."""
    from app import app

    sample = (
        "Technology companies announced new artificial intelligence tools today. "
        "The tools help organizations analyze information faster. "
        "Researchers said privacy and accuracy remain important. "
        "The companies plan to release updates later this year."
    )
    with app.test_client() as client:
        start = time.perf_counter()
        response = client.post(
            "/summarize_article",
            data={"article": sample, "summary_type": "extractive"},
        )
        elapsed = time.perf_counter() - start
        if response.status_code >= 400:
            raise RuntimeError(f"Summarization endpoint returned HTTP {response.status_code}")
    print(f"Summarization response time: {elapsed:.4f} seconds")
    print("Summary:", response.get_json().get("summary"))


if __name__ == "__main__":
    evaluate_categorization()
    measure_response_time()
