# Ollama Experiments

Two small Python programs I use to explore local AI models via [Ollama](https://ollama.com): what they can do, where their limits are, and why anyone would use them in the first place.

| Project | What it shows |
|---|---|
| [`memory/`](memory/) | How the "memory" of AI assistants works: facts are stored as text and sent along with every chat. The model itself learns nothing. |
| [`medical_letters/`](medical_letters/) | Why local models matter for sensitive data: medical letters are processed without any data leaving the computer, plus a plausibility check against hallucinations. |

## Requirements

1. Install [Ollama](https://ollama.com) and pull a model:
   ```
   ollama pull qwen3.5:4b
   ```
2. Python 3.10+ and the dependency:
   ```
   python -m pip install -r requirements.txt
   ```

## 1. Chat with memory

```
cd memory
python chat_with_memory.py
```

- After each message, a second, hidden model call checks whether it contains a lasting fact about you (name, location, goals …).
- Facts are saved to `memory.json` and added to the system prompt on the next start.
- Commands: `/facts`, `/forget <nr>`, `/bye`

**Short-term vs. long-term memory:** Within a chat, the entire conversation is simply sent again with every message. Across chats, only the stored facts remain.

## 2. Extracting medical letters (locally)

```
cd medical_letters
python extract_letters.py
```

- Reads the (fictional) letters in `sample_letters/` and extracts diagnoses, medications, recommendations, follow-up and urgency as JSON.
- Ollama's structured output (`format` with a JSON schema) enforces a fixed structure.
- **Plausibility check:** every medication the model finds is matched against the original text. If it isn't there, the program prints a warning.
- **Safety belt:** the program aborts if the model address is not `localhost`.
- Results are saved to `output/`.

> ⚠️ Learning/demo project. All sample letters are entirely fictional. The results do not replace a doctor's review.

## Findings

- Running on my laptop (Lenovo ThinkPad), the local AI is almost unbearably slow.
