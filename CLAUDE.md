# About this project

Practice chatbot built while learning the neue fische MLE course
(week 23: LLM foundations & embeddings). The course repo is at
`../screen-shots/w23/mle-llms-foundations-embeddings` (notebooks 01–06, `retrieval_helpers.py`).

The bot is a **course assistant**: it answers questions about the course using
`data/course_catalog.csv` (72 lessons) as its knowledge base.
`data/support_questions.csv` (140 labeled questions) is for evaluation.

# How to work with me

- I am learning. Do NOT write the full solution for me: guide me with hints, explain, and review my code.
  Only write code when I explicitly ask for it.
- Explain concepts in Persian (keep technical terms in English).
- Link explanations back to the course notebooks (tokens, context window, TF-IDF, cosine similarity,
  threshold/fallback, RAG, evaluation).
- Keep the code simple and readable; prefer plain Python over libraries until a stage needs one.

# Roadmap

| Stage | Goal | Notebooks |
|---|---|---|
| 0 | Retrieval-only bot, no LLM: return the best-matching lesson, or "I don't know" below a threshold | 03, 04 |
| 1 | Chat loop with an LLM API: system prompt, message history | 01 |
| 2 | Count tokens and cost per turn, trim old history | 02 |
| 3 | RAG: put the top-3 retrieved lessons into the prompt | 03, 04 |
| 4 | Fallback, golden test set, prompt-injection checks | 05, 06 |

# Current stage

Stage 0: retrieval-only bot, no LLM. Work happens in `chatbot.py`.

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
