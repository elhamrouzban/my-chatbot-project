# my-chatbot-project

A practice course-assistant chatbot, built step by step while learning LLM foundations and embeddings.

## Setup

```bash
uv sync
uv run chatbot
uv run streamlit run src/my_chatbot_project/app.py   # chat UI in the browser
```

From Stage 1 on, copy `.env.example` to `.env` and add your API key.

## Data

- `data/*.pdf`: GDV model insurance terms (the bot's knowledge base)
- `data/SOURCES.md`: where each document comes from

See `CLAUDE.md` for the roadmap and the current stage.
