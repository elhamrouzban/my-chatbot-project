"""Retrieve: find the chunks in the vector store that best match a question.

Run it with:
    uv run retrieve "Ist Hagel in der Teilkasko versichert?"               (TF-IDF)
    uv run retrieve --embedding "Is hail covered by partial insurance?"   (dense embedding)

Steps:
1. Load the vector store (built by `uv run ingest`)
2. Turn the question into a vector, the same way as the chunks
3. Score every chunk with cosine similarity (notebook 04)
4. Return the top 3, or nothing if even the best score is below the threshold
"""

import json
import sys

import numpy as np

from my_chatbot_project.embeddings import embed_query
from my_chatbot_project.ingest import EMBEDDINGS_PATH, STORE_PATH, vectorize

TOP_K = 3
# Below these scores we say "I don't know". The two methods give scores on different scales,
# so each needs its own threshold.
THRESHOLDS = {"tfidf": 0.1, "embedding": 0.80}


def load_store() -> dict:
    store = json.loads(STORE_PATH.read_text())
    store["embeddings"] = np.load(EMBEDDINGS_PATH)  # row i = chunk with id i
    return store


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    # Both vectors are already normalized, so cosine = sum of products of shared words.
    return sum(value * b[word] for word, value in a.items() if word in b)


def tfidf_scores(question: str, store: dict) -> list[float]:
    question_vector = vectorize(question, store["idf"])
    return [cosine_similarity(question_vector, c["vector"]) for c in store["chunks"]]


def embedding_scores(question: str, store: dict) -> list[float]:
    # Normalized vectors: one matrix product gives the cosine similarity with every chunk.
    return (store["embeddings"] @ embed_query(question)).tolist()


def search(
    question: str, store: dict, method: str = "tfidf", top_k: int = TOP_K
) -> list[tuple[float, dict]]:
    scores = tfidf_scores(question, store) if method == "tfidf" else embedding_scores(question, store)
    scored = sorted(zip(scores, store["chunks"]), key=lambda pair: pair[0], reverse=True)
    best = scored[:top_k]
    if not best or best[0][0] < THRESHOLDS[method]:
        return []  # fallback: nothing relevant enough
    return best


def main() -> None:
    args = sys.argv[1:]
    method = "tfidf"
    if args and args[0] == "--embedding":
        method, args = "embedding", args[1:]
    question = " ".join(args) or input("Question: ")

    results = search(question, load_store(), method)
    if not results:
        print("I don't know: no part of the documents matches this question.")
        return

    for score, chunk in results:
        print(f"\n[{score:.2f}] {chunk['source']}, page {chunk['page']}")
        print(chunk["text"][:400])


if __name__ == "__main__":
    main()
