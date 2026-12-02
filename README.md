# my-chatbot-project

A practice course-assistant chatbot, built step by step while learning LLM foundations and embeddings.

## Setup

```bash
uv sync
uv run chatbot.py
```

From Stage 1 on, copy `.env.example` to `.env` and add your API key.

## Data

- `data/course_catalog.csv`: 72 course lessons (the bot's knowledge base)
- `data/support_questions.csv`: 140 labeled questions for evaluation

See `CLAUDE.md` for the roadmap and the current stage.
