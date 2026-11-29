"""Preprocessing, TF-IDF vectorization, LDA topics, and category prediction."""
import json
import os
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
os.makedirs(DATA, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

# Download small NLTK resources when internet access is available.
try:
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
except Exception:
    pass

# Use NLTK stopwords or a small built-in fallback if the corpus is unavailable.
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = {"the","a","an","and","or","is","are","was","were","to","of","in","on","for","with","at","by","from","it","this","that","be","as","has","have"}

lemmatizer = WordNetLemmatizer()

# Keyword groups provide clear labels for the website.
CATEGORY_KEYWORDS = {
    "business": ["business","market","stock","company","economy","trade","bank","finance","invest","profit"],
    "technology": ["technology","tech","artificial intelligence","software","computer","digital","cyber","robot","data","internet"],
    "sports": ["sport","football","soccer","basketball","baseball","tennis","olympic","league","team","match","player"],
    "entertainment": ["film","movie","music","actor","celebrity","television","show","entertainment","artist"],
    "politics": ["government","president","minister","election","politic","congress","senate","policy","vote","parliament"]
}

def preprocess_text(text):
    """Lowercase, tokenize, remove punctuation/stopwords, and lemmatize."""
    tokens = re.findall(r"[a-zA-Z]+", (text or "").lower())
    tokens = [word for word in tokens if word not in STOP_WORDS]
    cleaned = []
    for word in tokens:
        try:
            cleaned.append(lemmatizer.lemmatize(word))
        except LookupError:
            cleaned.append(word)
    return " ".join(cleaned)

def categorize_article(article):
    """Predict a readable category using keyword counts."""
    text = (article or "").lower()
    scores = {name: sum(text.count(word) for word in words)
              for name, words in CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "general"

def preprocess_articles(articles):
    """Preprocess articles and save the TF-IDF matrix and optional LDA model."""
    processed = []
    for article in articles:
        raw = article.get("content") or article.get("description") or article.get("title", "")
        processed.append({
            "source": article.get("source", "Unknown"),
            "title": article.get("title", "Untitled"),
            "description": article.get("description", ""),
            "content": preprocess_text(raw),
            "url": article.get("url", ""),
            "publishedAt": article.get("publishedAt", ""),
            "category": categorize_article(article.get("title", "") + " " + raw)
        })

    with open(os.path.join(DATA, "preprocessed_articles.json"), "w", encoding="utf-8") as file:
        json.dump(processed, file, indent=4, ensure_ascii=False)

    documents = [a["content"] or a["title"].lower() for a in processed]
    if documents:
        vectorizer = TfidfVectorizer(max_features=3000)
        matrix = vectorizer.fit_transform(documents)
        with open(os.path.join(MODELS, "vectorizer.pickle"), "wb") as file:
            pickle.dump(vectorizer, file)
        with open(os.path.join(DATA, "vectorized_articles.pickle"), "wb") as file:
            pickle.dump(matrix, file)

        # LDA is fitted locally to discover broad themes when enough documents exist.
        if matrix.shape[0] >= 2 and matrix.shape[1] >= 2:
            lda = LatentDirichletAllocation(
                n_components=min(5, matrix.shape[0]), random_state=42, max_iter=10
            )
            lda.fit(matrix)
            with open(os.path.join(MODELS, "lda_model.pickle"), "wb") as file:
                pickle.dump(lda, file)
    return processed
