# About this project

Practice chatbot built while learning the neue fische MLE course
(week 23: LLM foundations & embeddings). The course repo is at
`../screen-shots/w23/mle-llms-foundations-embeddings` (notebooks 01–06, `retrieval_helpers.py`).

The bot is an **insurance assistant**: it answers questions about insurance terms using
the GDV model terms (PDFs in `data/`, sources in `data/SOURCES.md`) as its knowledge base.
An evaluation set (questions with known answers) will be written later, in the Evaluate step.

# How to work with me

- We build this together: I (the user) decide what to build next; Claude writes the code.
  Writing code myself is not the goal. Understanding the steps and the architecture is.
- For every step, explain briefly: what the step does, why it is needed, where it sits in the
  pipeline, and what the new code does. Show the result of running it.
- Do not end replies with homework, "now it's your turn", or quiz questions.
- Explain in Persian (technical terms may stay in English inside sentences). Keep the text
  right-to-left friendly: every line starts with a Persian word; code and commands go in code blocks.
- Link explanations back to the course notebooks (tokens, context window, TF-IDF, cosine similarity,
  threshold/fallback, RAG, evaluation).
- Keep the code simple and readable; prefer plain Python over libraries until a stage needs one.

# Roadmap (pipeline)

| Step | Goal | Notebooks |
|---|---|---|
| 1 Extract | Read the text of all PDFs in `data/` and save it (`ingest.py`, pypdf) | - |
| 2 Chunk | Split the text into small pieces (e.g. one clause each), clean the noise | 02 |
| 3 Index | Turn every chunk into a vector (TF-IDF now, in `data/vector_store.json`; later add dense embeddings and hybrid search = TF-IDF + embeddings) | 03 |
| 4 Retrieve | Cosine similarity between question and chunks, keep top 3; "I don't know" below a threshold | 04 |
| 5 Generate | Send question + top-3 chunks to Claude (RAG), show sources | 01 |
| 6 Evaluate | Golden test set, fallback checks, prompt-injection checks | 05, 06 |

# Current stage

Project switched to an insurance chatbot (RAG over GDV model terms in `data/`, sources in `data/SOURCES.md`). Code lives in `src/my_chatbot_project/`. Current step: Extract — `ingest.py` (`uv run ingest`) already reads all pages of all PDFs; next: save the extracted text.

# Handoff from the course chat (2026-12-02)

This project was set up in a Claude Code session that lives in the course folder
(session ID `5dd86ee4-7821-4ff3-8e1d-70cd9f268a24`). The course folder is readable from here
via `.claude/settings.local.json` (`additionalDirectories`): read the notebooks
(`01-…ipynb` … `06-…ipynb`) and `retrieval_helpers.py` there when a lesson topic is needed.

Learning progress so far (taught in Persian, step by step, with check questions):
- Notebook 01, part 1: what an LLM is (next-token prediction), base vs instruction-tuned vs chat
  models, packaged request, the three debugging layers (input construction, model generation,
  output handling), vocabulary (token, embedding, context window, logits, decoding).
- Notebook 01, part 2: prediction vs truth lookup, the prediction-loop code line by line,
  the transformer flow diagram, transformer architecture, self-attention (Q/K/V).
- Notebook 01, part 3 (started): decoding settings (greedy, temperature, top-k, top-p) taught
  with the Paris/beautiful/London example. Notebook check questions 1–3 answered and corrected.
  Open: question 4 (which decoding setting for JSON extraction, and why).
- Misconceptions already corrected: "the model searches its training data", "output handling
  converts numbers to text", "retrieval/APIs avoid sending info to the model".
- Notebooks 02–06 not yet taught.

Setup notes: GitHub remote is `git@github.com:elhamrouzban/my-chatbot-project.git`
(repo exists and is empty). No commit or push has been made yet; ask before committing.

# Rules

- API keys live only in `.env` (git-ignored). Never print, log, or commit them.
