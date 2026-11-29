"""Extractive summarization using sentence scoring."""
import re
from collections import Counter
from scripts.nlp_engine import STOP_WORDS

def summarize_text(text, num_sentences=3):
    """Choose high-scoring original sentences and retain their original order."""
    if not text:
        return "No article text is available to summarize."
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) <= num_sentences:
        return " ".join(sentences)
    words = re.findall(r"[a-zA-Z]+", text.lower())
    frequencies = Counter(w for w in words if w not in STOP_WORDS)
    scores = {}
    for index, sentence in enumerate(sentences):
        sentence_words = re.findall(r"[a-zA-Z]+", sentence.lower())
        scores[index] = sum(frequencies[w] for w in sentence_words) / max(len(sentence_words), 1)
    selected = sorted(sorted(scores, key=scores.get, reverse=True)[:num_sentences])
    return " ".join(sentences[i] for i in selected)

def abstractive_summarize_text(text, max_length=130, min_length=30):
    """Free, no-model fallback; avoids downloading a large transformer."""
    return summarize_text(text, num_sentences=3)
