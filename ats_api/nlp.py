from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ats_api.ontology import normalize_phrase

STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "candidate",
    "role",
    "job",
    "team",
    "teams",
    "work",
    "working",
    "experience",
    "required",
    "preferred",
    "responsibilities",
    "requirements",
}


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.replace("\u2022", " ").replace("\u2013", "-").replace("\u2014", "-")
    normalized = re.sub(r"[\t\r]+", " ", normalized)
    normalized = re.sub(r"[ ]{2,}", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def normalized_matching_text(text: str) -> str:
    return normalize_phrase(clean_text(text))


@lru_cache(maxsize=1)
def load_spacy_runtime() -> tuple[Any | None, str]:
    try:
        import spacy  # type: ignore
    except Exception:
        return None, "regex-fallback"

    for model_name in ("en_core_web_sm", "en_core_web_md"):
        try:
            return spacy.load(model_name), model_name
        except Exception:
            continue

    try:
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp, "spacy-blank-en"
    except Exception:
        return None, "regex-fallback"


@lru_cache(maxsize=1)
def load_sentence_encoder() -> tuple[Any | None, str]:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except Exception:
        return None, "tfidf-fallback"

    try:
        return SentenceTransformer("all-MiniLM-L6-v2"), "all-MiniLM-L6-v2"
    except Exception:
        return None, "tfidf-fallback"


@lru_cache(maxsize=256)
def cached_embedding(cleaned_text: str) -> tuple[float, ...] | None:
    model, _provider = load_sentence_encoder()
    if model is None:
        return None

    vector = model.encode(cleaned_text, normalize_embeddings=True)
    return tuple(float(value) for value in vector)


def semantic_similarity_score(resume_text: str, job_description: str) -> tuple[int, str]:
    cleaned_resume = clean_text(resume_text)
    cleaned_job = clean_text(job_description)

    embedding = cached_embedding(cleaned_resume)
    job_embedding = cached_embedding(cleaned_job)
    if embedding and job_embedding:
        dot_product = sum(left * right for left, right in zip(embedding, job_embedding, strict=False))
        similarity = max(0.0, min(1.0, dot_product))
        return round(similarity * 100), "sentence-transformers"

    word_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500)
    word_matrix = word_vectorizer.fit_transform([cleaned_resume, cleaned_job])
    word_similarity = float(cosine_similarity(word_matrix[0:1], word_matrix[1:2])[0][0])

    char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1500)
    char_matrix = char_vectorizer.fit_transform([cleaned_resume, cleaned_job])
    char_similarity = float(cosine_similarity(char_matrix[0:1], char_matrix[1:2])[0][0])

    similarity = (word_similarity * 0.4) + (char_similarity * 0.6)
    return round(max(0.0, similarity) * 100), "tfidf-hybrid-fallback"


def split_sentences(text: str) -> list[str]:
    cleaned = clean_text(text)
    nlp, _provider = load_spacy_runtime()
    if nlp is not None:
        doc = nlp(cleaned)
        sentences = [segment.text.strip() for segment in getattr(doc, "sents", []) if segment.text.strip()]
        if sentences:
            return sentences

    return [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if chunk.strip()]


def extract_candidate_terms(text: str) -> list[str]:
    cleaned = clean_text(text)
    nlp, provider = load_spacy_runtime()
    candidates: list[str] = []

    if nlp is not None:
        doc = nlp(cleaned)
        for token in doc:
            token_text = token.text.strip()
            if not token_text or token.is_space:
                continue
            lowered = token_text.lower()
            if lowered in STOP_WORDS or len(token_text) < 2:
                continue
            if provider.startswith("en_core") and token.pos_ in {"NOUN", "PROPN"}:
                candidates.append(token_text)
            elif re.match(r"^[A-Za-z][A-Za-z0-9+#./-]+$", token_text):
                candidates.append(token_text)

        if provider.startswith("en_core"):
            try:
                for chunk in doc.noun_chunks:
                    phrase = chunk.text.strip()
                    if phrase and phrase.lower() not in STOP_WORDS:
                        candidates.append(phrase)
            except Exception:
                pass

    if not candidates:
        tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9+#./-]{1,}\b", cleaned)
        candidates.extend(token for token in tokens if token.lower() not in STOP_WORDS)

    normalized = []
    for candidate in candidates:
        phrase = normalize_phrase(candidate)
        if not phrase or phrase in STOP_WORDS or phrase.isdigit():
            continue
        if len(phrase) <= 2:
            continue
        normalized.append(phrase)

    return normalized


def keyword_candidates(text: str, limit: int = 18) -> list[str]:
    candidates = extract_candidate_terms(text)
    counts = Counter(candidates)
    ranked = sorted(
        counts.items(),
        key=lambda item: (
            -item[1],
            -len(item[0].split()),
            -len(item[0]),
            item[0],
        ),
    )

    keywords = []
    for phrase, _count in ranked:
        if phrase in STOP_WORDS:
            continue
        if phrase in keywords:
            continue
        keywords.append(phrase)
        if len(keywords) >= limit:
            break
    return keywords


def safe_word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", clean_text(text)))


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def capped_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return max(0.0, min(1.0, numerator / denominator))


def smooth_density_score(value: float, ideal_low: float = 0.015, ideal_high: float = 0.08) -> int:
    if value <= 0:
        return 0
    if ideal_low <= value <= ideal_high:
        return 100
    if value < ideal_low:
        return round(max(0.0, min(1.0, value / ideal_low)) * 100)

    overflow = (value - ideal_high) / max(ideal_high, 1e-6)
    penalty = min(0.8, overflow)
    return round(max(20.0, 100 * (1 - penalty)))


def cosine_from_token_counters(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0

    vocabulary = set(left) | set(right)
    numerator = sum(left[token] * right[token] for token in vocabulary)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)
