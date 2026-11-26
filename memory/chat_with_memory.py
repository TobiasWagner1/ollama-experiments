"""
Chat with memory - a local model that remembers things about you.

The idea (this is also how "memory" works in Claude & co.):
  The model itself learns NOTHING - its weights never change.
  Instead, facts about you are stored as plain text in a file
  and silently sent along as a "system prompt" in every new chat.

How it works:
  1. On start: load facts from memory.json -> put them into the system prompt.
  2. You chat normally (short-term memory = the conversation so far).
  3. After each of your messages, a second, hidden call asks the model:
     "Does this message contain a lasting fact about the user?"
     -> new facts are saved to long-term memory (the file).

Chat commands:
  /facts           show everything that is stored
  /forget <nr>     delete a fact
  /bye             quit

Run:  python chat_with_memory.py             (default model)
      python chat_with_memory.py gemma3:4b   (different model)
"""

import json
import sys
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
MEMORY_FILE = Path(__file__).parent / "memory.json"


# ---------------------------------------------------------------------------
# Long-term memory: a simple list of sentences in a JSON file
# ---------------------------------------------------------------------------

def load_facts() -> list[str]:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    return []


def save_facts(facts: list[str]) -> None:
    MEMORY_FILE.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")


def build_system_prompt(facts: list[str]) -> str:
    prompt = "You are a helpful assistant. Reply in the user's language and keep it short."
    if facts:
        fact_list = "\n".join(f"- {f}" for f in facts)
        prompt += (
            "\n\nThis is what you know about the user from earlier conversations:\n"
            f"{fact_list}\n"
            "Only use this information when it is actually relevant to the answer."
        )
    return prompt


# ---------------------------------------------------------------------------
# Talking to Ollama
# ---------------------------------------------------------------------------

def chat_stream(messages: list[dict]) -> str:
    """Sends the conversation to Ollama and prints the reply word by word."""
    reply = ""
    with requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "messages": messages, "stream": True},
        stream=True,
        timeout=300,
    ) as r:
        r.raise_for_status()
        # Ollama sends many small JSON lines - each one contains a piece of text
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line).get("message", {}).get("content", "")
            print(chunk, end="", flush=True)
            reply += chunk
    print()
    return reply


def extract_new_facts(message: str, known: list[str]) -> list[str]:
    """Second, hidden model call: does the message contain lasting facts?"""
    instruction = (
        "Read the user's message. Return lasting facts about the user "
        "(name, location, job/education, preferences, goals, important people). "
        "NO one-off questions, moods or tasks. Each fact is a short sentence in "
        "the third person, in English, e.g. 'The user's name is Tobias.'. "
        "If there is nothing lasting, return an empty list.\n\n"
        f"Already known (do not repeat):\n{json.dumps(known, ensure_ascii=False)}\n\n"
        f"Message:\n{message}"
    )
    # "format" forces the model to answer in exactly this JSON structure
    schema = {
        "type": "object",
        "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
        "required": ["facts"],
    }
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": instruction}],
        "format": schema,
        "stream": False,
        # Turn off "thinking" (reasoning): unnecessary and very slow for this simple task
        "think": False,
        "options": {"temperature": 0},  # no randomness -> more stable results
    }
    try:
        r = requests.post(OLLAMA_URL, json=request, timeout=300)
        if r.status_code == 400:
            # Some models don't support the "think" option -> retry without it
            request.pop("think")
            r = requests.post(OLLAMA_URL, json=request, timeout=300)
        r.raise_for_status()
        data = json.loads(r.json()["message"]["content"])
        new = [f.strip() for f in data.get("facts", []) if f.strip()]
    except (requests.RequestException, json.JSONDecodeError, KeyError):
        return []  # memory is "nice to have" - errors here should not stop the chat
    # Filter out duplicates (simple text comparison - a model could do this better)
    known_lower = {k.lower() for k in known}
    return [f for f in new if f.lower() not in known_lower]


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main() -> None:
    facts = load_facts()
    print(f"Model: {MODEL} | stored facts: {len(facts)}")
    print("Commands: /facts, /forget <nr>, /bye\n")

    # Short-term memory: the history of this one chat
    history = [{"role": "system", "content": build_system_prompt(facts)}]

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = "/bye"
        if not user_input:
            continue

        if user_input == "/bye":
            print("Bye! Your memory stays saved in memory.json.")
            break
        if user_input == "/facts":
            if not facts:
                print("(nothing stored yet)\n")
            for i, f in enumerate(facts, 1):
                print(f"  {i}. {f}")
            print()
            continue
        if user_input.startswith("/forget"):
            try:
                nr = int(user_input.split()[1])
                print(f"Forgotten: {facts.pop(nr - 1)}\n")
                save_facts(facts)
                history[0]["content"] = build_system_prompt(facts)
            except (IndexError, ValueError):
                print("Usage: /forget <nr>  (see /facts for numbers)\n")
            continue

        history.append({"role": "user", "content": user_input})
        print("AI: ", end="", flush=True)
        try:
            reply = chat_stream(history)
        except requests.ConnectionError:
            print("\nCan't connect to Ollama. Is it running? (llama icon in the taskbar)")
            history.pop()
            continue
        history.append({"role": "assistant", "content": reply})

        print("  (checking whether there's something to remember ...)", end="\r", flush=True)
        new = extract_new_facts(user_input, facts)
        print(" " * 60, end="\r")  # clear the status line
        if new:
            facts.extend(new)
            save_facts(facts)
            # Update the system prompt so the model knows right away
            history[0]["content"] = build_system_prompt(facts)
            for f in new:
                print(f"  [remembered: {f}]")
        print()


if __name__ == "__main__":
    main()
