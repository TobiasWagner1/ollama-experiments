"""
Extracting medical letters locally - a privacy demo for a GP practice.

Scenario:
  A general practice receives medical letters from specialists and hospitals
  every day (free text). Someone has to pick out diagnoses, medications and
  recommendations and copy them into the practice software. That takes time.

  A cloud model often can't simply be used for this: under the GDPR, health
  data is specially protected. A LOCAL model sends nothing to the internet -
  the data never leaves the practice computer.

What the program does:
  1. Reads all .txt letters from a folder (default: sample_letters/).
  2. Has the local model turn each one into structured data (JSON).
  3. PLAUSIBILITY CHECK: verifies that every medication the model found actually
     appears in the original text. Small models sometimes "hallucinate" -
     with medications that would be dangerous. Anything suspicious is flagged.
  4. Saves one .json file per letter to output/ and prints an overview.

IMPORTANT: This is a learning/demo project. The results do not replace a
doctor's review, and the sample letters are entirely fictional.

Run:  python extract_letters.py
      python extract_letters.py path/to/folder gemma3:4b
"""

import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "sample_letters"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3.5:4b"
OUTPUT = Path(__file__).parent / "output"

# The structure the model MUST fill in (Ollama enforces this via "format")
SCHEMA = {
    "type": "object",
    "properties": {
        "diagnoses": {"type": "array", "items": {"type": "string"}},
        "medications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "dose": {"type": "string"},
                    "schedule": {"type": "string"},
                    "status": {"type": "string", "enum": ["new", "continued", "stopped", "changed"]},
                },
                "required": ["name", "dose", "schedule", "status"],
            },
        },
        "recommendations": {"type": "array", "items": {"type": "string"}},
        "next_follow_up": {"type": "string"},
        "urgency": {"type": "string", "enum": ["routine", "soon", "urgent"]},
    },
    "required": ["diagnoses", "medications", "recommendations", "next_follow_up", "urgency"],
}

INSTRUCTION = """You are an assistant in a general practice.
Extract the information from the following medical letter into the given structure.
Rules:
- Only include what is literally stated in the letter. Do not invent or add anything.
- Write medication names exactly as they appear in the letter.
- If a piece of information is missing, write "not specified".
- urgency: "urgent" only if the letter asks for immediate action.

Medical letter:
"""


def require_local(url: str) -> None:
    """Safety belt: the program refuses any address other than this computer."""
    host = urlparse(url).hostname
    if host not in ("localhost", "127.0.0.1", "::1"):
        sys.exit(f"Aborted: {host} is not local. Patient data must not leave this computer.")


def extract(letter: str) -> dict:
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": INSTRUCTION + letter}],
        "format": SCHEMA,
        "stream": False,
        "think": False,  # no long "thinking" - extraction doesn't need it
        "options": {"temperature": 0},  # reproducible: same letter -> same result
    }
    r = requests.post(OLLAMA_URL, json=request, timeout=600)
    if r.status_code == 400:
        # Some models don't support the "think" option -> retry without it
        request.pop("think")
        r = requests.post(OLLAMA_URL, json=request, timeout=600)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def plausibility_check(data: dict, letter: str) -> list[str]:
    """Finds medications the model listed that don't appear in the letter."""
    text = letter.lower()
    warnings = []
    for med in data.get("medications", []):
        name = med.get("name", "").strip()
        # the first word is enough ("Ramipril 5 mg" -> "ramipril")
        core = name.split()[0].lower() if name else ""
        if not core or core not in text:
            warnings.append(f"Medication '{name}' does NOT appear in the original letter - please check!")
    return warnings


def main() -> None:
    require_local(OLLAMA_URL)
    letters = sorted(FOLDER.glob("*.txt"))
    if not letters:
        sys.exit(f"No .txt files found in {FOLDER}.")
    OUTPUT.mkdir(exist_ok=True)
    print(f"Model: {MODEL} | {len(letters)} letter(s) | everything runs locally\n")

    for file in letters:
        print(f"== {file.name} ==")
        letter = file.read_text(encoding="utf-8")
        try:
            data = extract(letter)
        except requests.ConnectionError:
            sys.exit("Can't connect to Ollama. Is it running? (llama icon in the taskbar)")
        except (requests.RequestException, json.JSONDecodeError, KeyError) as error:
            print(f"  Extraction failed: {error}\n")
            continue

        data["warnings"] = plausibility_check(data, letter)
        data["source"] = file.name
        target = OUTPUT / f"{file.stem}.json"
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        # Short overview in the terminal
        print(f"  Urgency:     {data.get('urgency')}")
        print(f"  Diagnoses:   {'; '.join(data.get('diagnoses', []))}")
        for med in data.get("medications", []):
            print(f"  Medication:  {med['name']} {med['dose']} ({med['schedule']}) [{med['status']}]")
        print(f"  Follow-up:   {data.get('next_follow_up')}")
        for w in data["warnings"]:
            print(f"  ⚠ {w}")
        print(f"  -> saved to {target.relative_to(Path(__file__).parent)}\n")

    print("Done. ALWAYS have a doctor review the results before adding them to a patient record.")


if __name__ == "__main__":
    main()
