# my-chatbot-project

A practice insurance chatbot (RAG over GDV model terms), built step by step while learning
LLM foundations and embeddings.

## Setup

```bash
uv sync
uv run ingest                                        # build the vector store from the PDFs
uv run retrieve "Ist Hagel in der Teilkasko versichert?"   # top 3 chunks (TF-IDF)
uv run retrieve --embedding "Is storm damage covered?"     # top 3 chunks (embedding)
uv run streamlit run src/my_chatbot_project/app.py   # chat UI in the browser
```

The first `uv run ingest` downloads the embedding model `intfloat/multilingual-e5-small`
(about 470 MB) from Hugging Face into `~/.cache/huggingface/`. This takes a few minutes once;
after that the model is read from the cache and runs locally.

From the Generate step on, copy `.env.example` to `.env` and add your API key.

## Architecture

```
PDFs in data/
   │  uv run ingest
   ▼
data/vector_store.json   (chunks: text, source, page, clause ids, TF-IDF vectors)
data/embeddings.npy      (dense embeddings, row i = chunk with id i)
   │  question
   ▼
retrieve.py  →  top 3 chunks (TF-IDF or embedding)  →  app.py (chat UI)
```

Code in `src/my_chatbot_project/`:

| File | What it does |
|---|---|
| `ingest.py` | Reads the PDFs, cleans the text, groups clauses into chunks (max 450 tokens), builds TF-IDF vectors and embeddings, saves both files |
| `embeddings.py` | Loads the multilingual embedding model; turns chunks and questions into vectors; counts tokens |
| `retrieve.py` | Compares a question with all chunks (cosine similarity), returns the top 3 or "I don't know" below a threshold |
| `evaluate.py` | Measures the search methods with the questions in `data/golden_set.csv` |
| `app.py` | Streamlit chat UI; shows the retrieved chunks, with a switch between TF-IDF and embedding |
| `chatbot.py` | Terminal chat. Only a skeleton for now; it will be filled in the Generate step |

The bot does not generate answers yet: it shows the retrieved chunks. The next step (Generate)
sends the question and the chunks to Claude.

## Data

- `data/*.pdf`: GDV model insurance terms (the bot's knowledge base)
- `data/SOURCES.md`: where each document comes from
- `data/golden_set.csv`: test questions with their correct clauses (for the evaluation)
- `data/vector_store.json`, `data/embeddings.npy`: built by `uv run ingest` (git-ignored)

## Evaluation

```bash
uv run evaluate
```

`evaluate.py` measures how well each search method finds the right clause. It sends every
question of `data/golden_set.csv` to the search and counts:

- **hit@3 / hit@5**: how often the correct clause is in the top 3 / top 5 results
- **correct "I don't know"**: for questions the documents cannot answer, how often the bot
  says "I don't know" instead of returning unrelated clauses

Run it after every change to the chunking or the search (e.g. hybrid search) and compare the
numbers with the baseline in `results/baseline_2026-12-02.md`. To test a new method, add it
to `METHODS` in `evaluate.py`. To test more questions, add rows to `data/golden_set.csv`.

## More

- `CLAUDE.md`: roadmap and current stage
- `CHALLENGES.md`: problems we found and how we tried to solve them
