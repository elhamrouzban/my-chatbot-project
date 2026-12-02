"""Evaluate: measure how well each search method finds the right clause (notebooks 05, 06).

Run it with:  uv run evaluate

Questions and their correct clauses come from data/golden_set.csv.
A question with an empty `expected_clause` cannot be answered from the documents:
the correct behavior is "I don't know".

Metrics per method:
- hit@k: the answer clause is in the top k and the best score is above the threshold
- correct "I don't know": for questions without an answer, the best score is below the threshold

To compare a new method (e.g. hybrid), add it to METHODS and compare with
results/baseline_2026-12-02.md.
"""

import csv

from my_chatbot_project.ingest import DATA_DIR
from my_chatbot_project.retrieve import THRESHOLDS, embedding_scores, load_store, tfidf_scores

GOLDEN_SET_PATH = DATA_DIR / "golden_set.csv"
METHODS = {"tfidf": tfidf_scores, "embedding": embedding_scores}


def load_golden_set() -> list[tuple[str, list[str]]]:
    with GOLDEN_SET_PATH.open(encoding="utf-8") as f:
        return [
            (row["question"], [c for c in row["expected_clause"].split(";") if c])
            for row in csv.DictReader(f)
        ]


def evaluate_question(question: str, expected: list[str], store: dict, method: str) -> dict:
    scores = METHODS[method](question, store)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    best = scores[order[0]]
    rank = None
    if expected:
        rank = next(
            (r for r, i in enumerate(order, 1) if set(expected) & set(store["chunks"][i]["clauses"])),
            None,
        )
    return {"best": best, "answered": best >= THRESHOLDS[method], "rank": rank}


def is_hit(result: dict, k: int) -> bool:
    return result["answered"] and result["rank"] is not None and result["rank"] <= k


def main() -> None:
    store = load_store()
    tests = load_golden_set()
    with_answer = [(q, e) for q, e in tests if e]
    without_answer = [(q, e) for q, e in tests if not e]

    for method in METHODS:
        results = {q: evaluate_question(q, e, store, method) for q, e in tests}
        hit3 = sum(is_hit(results[q], 3) for q, _ in with_answer)
        hit5 = sum(is_hit(results[q], 5) for q, _ in with_answer)
        idk = sum(not results[q]["answered"] for q, _ in without_answer)
        print(f"\n=== {method}: hit@3 {hit3}/{len(with_answer)}, hit@5 {hit5}/{len(with_answer)}, "
              f"correct \"I don't know\" {idk}/{len(without_answer)}")

        for question, expected in tests:
            r = results[question]
            if expected:
                ok = is_hit(r, 3)
                detail = f"rank {r['rank']}" + ("" if r["answered"] else ", I don't know")
            else:
                ok = not r["answered"]
                detail = "I don't know" if ok else "answered"
            print(f"  {'OK' if ok else 'XX'}  best={r['best']:.2f}  {question[:60]:60}  {detail}")


if __name__ == "__main__":
    main()
