# Pedantle

AI-powered Pedantle game where an AI agent tries to guess Wikipedia articles by progressively revealing words.

## Setup

1. Install dependencies:
```bash
uv sync
```

2. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your credentials
```

## Run

```bash
python ui.py
```

Open browser at `http://localhost:7860`

## Customize

Update AI strategy in `prompts.py` to modify how the player guesses words.