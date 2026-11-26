"""
Arztbriefe lokal auswerten – Datenschutz-Demo für eine Hausarztpraxis.

Szenario:
  In eine Hausarztpraxis kommen täglich Arztbriefe von Fachärzten und Spitälern
  (Freitext). Jemand muss daraus Diagnosen, Medikamente und Empfehlungen
  heraussuchen und in die Praxissoftware übertragen. Das kostet Zeit.

  Ein Cloud-Modell darf man dafür oft nicht einfach nutzen: Gesundheitsdaten
  sind laut DSGVO besonders geschützt. Ein LOKALES Modell schickt nichts ins
  Internet – die Daten verlassen den Praxis-PC nie.

Was das Programm macht:
  1. Liest alle .txt-Arztbriefe aus einem Ordner (Standard: beispieldaten/).
  2. Lässt das lokale Modell daraus strukturierte Daten (JSON) erstellen.
  3. PLAUSIBILITÄTSCHECK: Prüft, ob jedes erkannte Medikament wirklich im
     Originaltext vorkommt. Kleine Modelle "halluzinieren" manchmal –
     bei Medikamenten wäre das gefährlich. Auffälliges wird markiert.
  4. Speichert pro Brief eine .json-Datei in ausgabe/ und zeigt eine Übersicht.

WICHTIG: Das ist ein Lern-/Demoprojekt. Die Ergebnisse ersetzen keine ärztliche
Kontrolle, und die Beispielbriefe sind komplett erfunden.

Start:  python arztbriefe_auswerten.py
        python arztbriefe_auswerten.py pfad/zum/ordner gemma3:4b
"""

import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
ORDNER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "beispieldaten"
MODELL = sys.argv[2] if len(sys.argv) > 2 else "qwen3.5:4b"
AUSGABE = Path(__file__).parent / "ausgabe"

# Die Struktur, die das Modell ausfüllen MUSS (Ollama erzwingt das über "format")
SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosen": {"type": "array", "items": {"type": "string"}},
        "medikamente": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "dosierung": {"type": "string"},
                    "einnahme": {"type": "string"},
                    "status": {"type": "string", "enum": ["neu", "weiter", "abgesetzt", "geändert"]},
                },
                "required": ["name", "dosierung", "einnahme", "status"],
            },
        },
        "empfehlungen": {"type": "array", "items": {"type": "string"}},
        "naechste_kontrolle": {"type": "string"},
        "dringlichkeit": {"type": "string", "enum": ["routine", "zeitnah", "dringend"]},
    },
    "required": ["diagnosen", "medikamente", "empfehlungen", "naechste_kontrolle", "dringlichkeit"],
}

ANWEISUNG = """Du bist eine Assistenz in einer Hausarztpraxis.
Extrahiere aus dem folgenden Arztbrief die Informationen in die vorgegebene Struktur.
Regeln:
- Übernimm NUR, was wörtlich im Brief steht. Erfinde nichts, ergänze nichts.
- Medikamentennamen genau so schreiben wie im Brief.
- Wenn eine Angabe fehlt, schreibe "nicht angegeben".
- dringlichkeit: "dringend" nur, wenn der Brief rasches Handeln verlangt.

Arztbrief:
"""


def nur_lokal_erlaubt(url: str) -> None:
    """Sicherheitsgurt: Das Programm verweigert jede Adresse außer dem eigenen PC."""
    host = urlparse(url).hostname
    if host not in ("localhost", "127.0.0.1", "::1"):
        sys.exit(f"Abbruch: {host} ist nicht lokal. Patientendaten dürfen den PC nicht verlassen.")


def werte_aus(brief: str) -> dict:
    anfrage = {
        "model": MODELL,
        "messages": [{"role": "user", "content": ANWEISUNG + brief}],
        "format": SCHEMA,
        "stream": False,
        "think": False,  # kein langes "Nachdenken" – Extraktion braucht das nicht
        "options": {"temperature": 0},  # reproduzierbar: gleicher Brief -> gleiches Ergebnis
    }
    r = requests.post(OLLAMA_URL, json=anfrage, timeout=600)
    if r.status_code == 400:
        # Manche Modelle kennen die "think"-Option nicht -> ohne nochmal versuchen
        anfrage.pop("think")
        r = requests.post(OLLAMA_URL, json=anfrage, timeout=600)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def plausibilitaetscheck(daten: dict, brief: str) -> list[str]:
    """Findet Medikamente, die das Modell genannt hat, die aber nicht im Brief stehen."""
    text = brief.lower()
    warnungen = []
    for med in daten.get("medikamente", []):
        name = med.get("name", "").strip()
        # erstes Wort reicht ("Ramipril 5 mg" -> "ramipril")
        kern = name.split()[0].lower() if name else ""
        if not kern or kern not in text:
            warnungen.append(f"Medikament '{name}' steht NICHT im Originalbrief – bitte prüfen!")
    return warnungen


def main() -> None:
    nur_lokal_erlaubt(OLLAMA_URL)
    briefe = sorted(ORDNER.glob("*.txt"))
    if not briefe:
        sys.exit(f"Keine .txt-Dateien in {ORDNER} gefunden.")
    AUSGABE.mkdir(exist_ok=True)
    print(f"Modell: {MODELL} | {len(briefe)} Brief(e) | alles läuft lokal\n")

    for datei in briefe:
        print(f"== {datei.name} ==")
        brief = datei.read_text(encoding="utf-8")
        try:
            daten = werte_aus(brief)
        except requests.ConnectionError:
            sys.exit("Keine Verbindung zu Ollama. Läuft Ollama? (Lama-Symbol in der Taskleiste)")
        except (requests.RequestException, json.JSONDecodeError, KeyError) as fehler:
            print(f"  Fehler bei der Auswertung: {fehler}\n")
            continue

        daten["warnungen"] = plausibilitaetscheck(daten, brief)
        daten["quelle"] = datei.name
        ziel = AUSGABE / f"{datei.stem}.json"
        ziel.write_text(json.dumps(daten, ensure_ascii=False, indent=2), encoding="utf-8")

        # Kurze Übersicht im Terminal
        print(f"  Dringlichkeit: {daten.get('dringlichkeit')}")
        print(f"  Diagnosen:     {'; '.join(daten.get('diagnosen', []))}")
        for med in daten.get("medikamente", []):
            print(f"  Medikament:    {med['name']} {med['dosierung']} ({med['einnahme']}) [{med['status']}]")
        print(f"  Kontrolle:     {daten.get('naechste_kontrolle')}")
        for w in daten["warnungen"]:
            print(f"  ⚠ {w}")
        print(f"  -> gespeichert in {ziel.relative_to(Path(__file__).parent)}\n")

    print("Fertig. Ergebnisse IMMER ärztlich prüfen, bevor sie in die Akte übernommen werden.")


if __name__ == "__main__":
    main()
