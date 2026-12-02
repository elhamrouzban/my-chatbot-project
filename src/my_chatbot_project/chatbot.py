"""The insurance chatbot (RAG over the GDV model terms in data/).

Run it with:  uv run chatbot

Plan:
1. Extract   - get the text out of the PDFs (ingest.py)
2. Chunk     - split the text into small pieces (e.g. one clause each)
3. Index     - turn every chunk into a vector (TF-IDF, notebook 03)
4. Retrieve  - compare the question with all chunks, keep the top 3 (notebook 04)
5. Generate  - send the question + top 3 chunks to Claude (RAG)
6. Evaluate  - test the bot with questions whose answers we know (notebooks 05, 06)
"""


def main() -> None:
    print("Insurance chatbot. Type 'quit' to exit.")
    # TODO: later, after ingest.py works.


if __name__ == "__main__":
    main()
