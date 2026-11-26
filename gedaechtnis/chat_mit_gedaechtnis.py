"""
Chat mit Gedächtnis – ein lokales Modell, das sich Dinge über dich merkt.

Idee (so funktioniert "Memory" auch bei Claude & Co.):
  Das Modell selbst lernt NICHTS dazu – seine Gewichte bleiben fix.
  Stattdessen speichern wir Fakten über dich als Text in einer Datei
  und schicken sie bei jedem neuen Chat unsichtbar als "System-Prompt" mit.

Ablauf:
  1. Beim Start: Fakten aus gedaechtnis.json laden -> in den System-Prompt.
  2. Du chattest ganz normal (Kurzzeitgedächtnis = der bisherige Chatverlauf).
  3. Nach jeder deiner Nachrichten fragt das Programm das Modell in einem
     zweiten, versteckten Aufruf: "Steht hier ein dauerhafter Fakt über den
     Nutzer drin?" -> neue Fakten landen im Langzeitgedächtnis (der Datei).

Befehle im Chat:
  /fakten          zeigt alles, was gespeichert ist
  /vergiss <nr>    löscht einen Fakt
  /bye             beendet den Chat

Start:  python chat_mit_gedaechtnis.py            (Standardmodell)
        python chat_mit_gedaechtnis.py gemma3:4b  (anderes Modell)
"""

import json
import sys
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODELL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
GEDAECHTNIS_DATEI = Path(__file__).parent / "gedaechtnis.json"


# ---------------------------------------------------------------------------
# Langzeitgedächtnis: eine einfache Liste von Sätzen in einer JSON-Datei
# ---------------------------------------------------------------------------

def lade_fakten() -> list[str]:
    if GEDAECHTNIS_DATEI.exists():
        return json.loads(GEDAECHTNIS_DATEI.read_text(encoding="utf-8"))
    return []


def speichere_fakten(fakten: list[str]) -> None:
    GEDAECHTNIS_DATEI.write_text(
        json.dumps(fakten, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def baue_system_prompt(fakten: list[str]) -> str:
    prompt = "Du bist ein hilfreicher Assistent. Antworte auf Deutsch und eher kurz."
    if fakten:
        liste = "\n".join(f"- {f}" for f in fakten)
        prompt += (
            "\n\nDas weißt du aus früheren Gesprächen über den Nutzer:\n"
            f"{liste}\n"
            "Nutze diese Infos nur, wenn sie für die Antwort wirklich relevant sind."
        )
    return prompt


# ---------------------------------------------------------------------------
# Kommunikation mit Ollama
# ---------------------------------------------------------------------------

def chat_stream(nachrichten: list[dict]) -> str:
    """Schickt den Verlauf an Ollama und gibt die Antwort Wort für Wort aus."""
    antwort = ""
    with requests.post(
        OLLAMA_URL,
        json={"model": MODELL, "messages": nachrichten, "stream": True},
        stream=True,
        timeout=300,
    ) as r:
        r.raise_for_status()
        # Ollama schickt viele kleine JSON-Zeilen – jede enthält ein Stück Text
        for zeile in r.iter_lines():
            if not zeile:
                continue
            stueck = json.loads(zeile).get("message", {}).get("content", "")
            print(stueck, end="", flush=True)
            antwort += stueck
    print()
    return antwort


def extrahiere_neue_fakten(nachricht: str, bekannte: list[str]) -> list[str]:
    """Zweiter, versteckter Modellaufruf: Enthält die Nachricht dauerhafte Fakten?"""
    anweisung = (
        "Lies die Nachricht des Nutzers. Gib dauerhafte Fakten über den Nutzer "
        "zurück (Name, Wohnort, Beruf/Ausbildung, Vorlieben, Ziele, wichtige "
        "Personen). KEINE einmaligen Fragen, Stimmungen oder Aufgaben. "
        "Jeder Fakt ist ein kurzer Satz in der dritten Person, z.B. "
        "'Der Nutzer heißt Tobias.'. Wenn nichts Dauerhaftes drinsteht, gib "
        "eine leere Liste zurück.\n\n"
        f"Bereits bekannt (nicht wiederholen):\n{json.dumps(bekannte, ensure_ascii=False)}\n\n"
        f"Nachricht:\n{nachricht}"
    )
    # Mit "format" erzwingen wir eine Antwort in genau dieser JSON-Struktur
    schema = {
        "type": "object",
        "properties": {"fakten": {"type": "array", "items": {"type": "string"}}},
        "required": ["fakten"],
    }
    anfrage = {
        "model": MODELL,
        "messages": [{"role": "user", "content": anweisung}],
        "format": schema,
        "stream": False,
        # "Nachdenken" (Reasoning) aus: für diese einfache Aufgabe unnötig und sehr langsam
        "think": False,
        "options": {"temperature": 0},  # kein Würfeln -> stabilere Ergebnisse
    }
    try:
        r = requests.post(OLLAMA_URL, json=anfrage, timeout=300)
        if r.status_code == 400:
            # Manche Modelle kennen die "think"-Option nicht -> ohne nochmal versuchen
            anfrage.pop("think")
            r = requests.post(OLLAMA_URL, json=anfrage, timeout=300)
        r.raise_for_status()
        daten = json.loads(r.json()["message"]["content"])
        neue = [f.strip() for f in daten.get("fakten", []) if f.strip()]
    except (requests.RequestException, json.JSONDecodeError, KeyError):
        return []  # Gedächtnis ist "nice to have" – Fehler hier sollen den Chat nicht stoppen
    # Duplikate rausfiltern (einfacher Textvergleich – ein Modell könnte das besser)
    bekannt_klein = {b.lower() for b in bekannte}
    return [f for f in neue if f.lower() not in bekannt_klein]


# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------

def main() -> None:
    fakten = lade_fakten()
    print(f"Modell: {MODELL} | gespeicherte Fakten: {len(fakten)}")
    print("Befehle: /fakten, /vergiss <nr>, /bye\n")

    # Kurzzeitgedächtnis: der Verlauf dieses einen Chats
    verlauf = [{"role": "system", "content": baue_system_prompt(fakten)}]

    while True:
        try:
            eingabe = input("Du: ").strip()
        except (EOFError, KeyboardInterrupt):
            eingabe = "/bye"
        if not eingabe:
            continue

        if eingabe == "/bye":
            print("Tschüss! Das Gedächtnis bleibt in gedaechtnis.json gespeichert.")
            break
        if eingabe == "/fakten":
            if not fakten:
                print("(noch nichts gespeichert)\n")
            for i, f in enumerate(fakten, 1):
                print(f"  {i}. {f}")
            print()
            continue
        if eingabe.startswith("/vergiss"):
            try:
                nr = int(eingabe.split()[1])
                print(f"Vergessen: {fakten.pop(nr - 1)}\n")
                speichere_fakten(fakten)
                verlauf[0]["content"] = baue_system_prompt(fakten)
            except (IndexError, ValueError):
                print("Benutzung: /vergiss <nr>  (Nummer siehe /fakten)\n")
            continue

        verlauf.append({"role": "user", "content": eingabe})
        print("KI: ", end="", flush=True)
        try:
            antwort = chat_stream(verlauf)
        except requests.ConnectionError:
            print("\nKeine Verbindung zu Ollama. Läuft Ollama? (Lama-Symbol in der Taskleiste)")
            verlauf.pop()
            continue
        verlauf.append({"role": "assistant", "content": antwort})

        print("  (prüfe, ob ich mir etwas merken soll …)", end="\r", flush=True)
        neue = extrahiere_neue_fakten(eingabe, fakten)
        print(" " * 50, end="\r")  # Statuszeile wieder löschen
        if neue:
            fakten.extend(neue)
            speichere_fakten(fakten)
            # System-Prompt aktualisieren, damit das Modell es sofort weiß
            verlauf[0]["content"] = baue_system_prompt(fakten)
            for f in neue:
                print(f"  [gemerkt: {f}]")
        print()


if __name__ == "__main__":
    main()
