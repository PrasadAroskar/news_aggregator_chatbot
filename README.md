# News Aggregator Chatbot — Chapter 12

This project follows the book's Chapter 12 structure: news collection, preprocessing, categorization, summarization, Flask interface, feedback, evaluation, and local execution.

## No-cost setup
- No NewsAPI key or paid API is needed. Public RSS feeds are used instead.
- No paid cloud hosting is needed. Run the Flask app locally.
- Summarization is extractive and runs locally. No large Hugging Face model is downloaded.
- NLTK downloads only small language resources; a fallback stopword list is included.

## Folder structure
```text
news_aggregator_chatbot/
├── data/
│   ├── news_sources.json
│   ├── test_articles.json             # hand-labeled evaluation examples
│   ├── articles.json                 # generated after fetching
│   ├── preprocessed_articles.json    # generated after preprocessing
│   └── feedback.json                 # generated after ratings
├── models/
│   ├── vectorizer.pickle             # generated after preprocessing
│   └── lda_model.pickle              # generated when enough data exists
├── scripts/
│   ├── __init__.py
│   ├── news_fetcher.py
│   ├── nlp_engine.py
│   ├── summarizer.py
│   └── chatbot_interface.py
├── templates/index.html
├── static/style.css
├── app.py
├── evaluate.py
└── requirements.txt
```

## Install on macOS using the nlp311 environment
Activate your environment, then navigate into the extracted project directory:
```bash
conda activate nlp311
python -m pip install -r requirements.txt
```

## Run
```bash
python app.py
```
Open http://127.0.0.1:5051 in your browser. Port 5051 avoids the macOS service occupying port 5000. The page loads general news automatically. Select a category to filter the articles.

## Optional commands
Fetch and save articles from Terminal:
```bash
python -m scripts.news_fetcher
```

Run categorization accuracy/precision/recall/F1 and summarization response-time measurement (no server needed):
```bash
python evaluate.py
```

## Notes
- RSS publishers may change feeds or temporarily limit requests. If one feed fails, the others may still work.
- RSS entries often contain short descriptions, not full article text. Use the Read Article link for the publisher's full story.
- Category labels use keyword matching. The local LDA model is also fitted to discover themes; the UI uses readable keyword categories.
- Extractive summaries select original sentences from the available RSS text. This implementation intentionally avoids a large transformer model download.
- Ratings are stored locally in data/feedback.json.
- `data/test_articles.json` contains 18 small hand-labeled examples for the requested evaluation; it is an illustrative fixture because no supplied test set was present.
