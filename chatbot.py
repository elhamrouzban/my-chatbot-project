"""Stage 0: a retrieval-only course assistant (no LLM yet).

Run it with:  uv run chatbot.py

Your plan for Stage 0 (write the code yourself, step by step):

1. Load data/course_catalog.csv (lesson_id, title, module, description).
2. Turn every lesson into a vector (TF-IDF, like notebook 03).
3. Loop: read a question from the user with input(); stop on "quit".
4. Turn the question into a vector with the same IDF weights.
5. Score it against every lesson with cosine similarity and pick the top 3.
6. If the top score is below a threshold, answer "I don't know" (fallback, notebook 04).
   Otherwise, print the best lessons with their scores.
"""


def main() -> None:
    print("Course assistant (Stage 0). Type 'quit' to exit.")
    # TODO: start here with step 1.


if __name__ == "__main__":
    main()
