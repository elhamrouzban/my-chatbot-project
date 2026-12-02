"""Dense embeddings with a multilingual Sentence Transformers model (notebooks 03, 04).

Unlike TF-IDF, a dense embedding compares meaning, not exact words:
"Rohrbruch" is close to "Bruchschäden an Rohren", and an English or Persian question
can find a German clause.

The model (multilingual-e5-small, 384 numbers per text) is downloaded once on first use.
e5 models expect a prefix: "passage: " for the documents and "query: " for the question.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_passages(texts: list[str]) -> np.ndarray:
    """One normalized vector (row) per chunk."""
    return get_model().encode(
        ["passage: " + t for t in texts], normalize_embeddings=True, show_progress_bar=True
    )


def count_tokens(text: str) -> int:
    """Tokens the model sees for a chunk (with the "passage: " prefix and special tokens)."""
    return len(get_model().tokenizer("passage: " + text)["input_ids"])


def embed_query(question: str) -> np.ndarray:
    return get_model().encode("query: " + question, normalize_embeddings=True)
