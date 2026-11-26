# Ollama-Experimente

Zwei kleine Python-Programme, mit denen ich lokale KI-Modelle über [Ollama](https://ollama.com) ausprobiere: was sie können, wo ihre Grenzen liegen und warum man sie überhaupt einsetzt.

| Projekt | Was es zeigt |
|---|---|
| [`gedaechtnis/`](gedaechtnis/) | Wie das „Gedächtnis“ von KI-Assistenten funktioniert: Fakten werden als Text gespeichert und bei jedem Chat mitgeschickt, das Modell selbst lernt nichts dazu. |
| [`arztpraxis/`](arztpraxis/) | Warum lokale Modelle für sensible Daten interessant sind: Arztbriefe werden ausgewertet, ohne dass Daten den PC verlassen. Dazu kommt ein Plausibilitätscheck gegen Halluzinationen. |

## Voraussetzungen

1. [Ollama](https://ollama.com) installieren und ein Modell laden:
   ```
   ollama pull qwen3.5:4b
   ```
2. Python 3.10+ und die Abhängigkeit:
   ```
   pip install -r requirements.txt
   ```

## 1. Chat mit Gedächtnis

```
cd gedaechtnis
python chat_mit_gedaechtnis.py
```

- Nach jeder Nachricht prüft ein zweiter, versteckter Modellaufruf, ob darin ein dauerhafter Fakt über dich steckt (Name, Wohnort, Ziele …).
- Gefundene Fakten landen in `gedaechtnis.json` und werden beim nächsten Start in den System-Prompt eingebaut.
- Befehle: `/fakten`, `/vergiss <nr>`, `/bye`

**Kurzzeit- vs. Langzeitgedächtnis:** Innerhalb eines Chats wird einfach der ganze Verlauf jedes Mal neu mitgeschickt. Über Chats hinweg bleiben nur die gespeicherten Fakten.

## 2. Arztbriefe auswerten (lokal)

```
cd arztpraxis
python arztbriefe_auswerten.py
```

- Liest die (erfundenen) Briefe aus `beispieldaten/` und extrahiert Diagnosen, Medikamente, Empfehlungen, Kontrolltermin und Dringlichkeit als JSON.
- Ollamas Structured Output (`format` mit JSON-Schema) erzwingt eine feste Struktur.
- **Plausibilitätscheck:** Jedes erkannte Medikament wird mit dem Originaltext abgeglichen. Fehlt es dort, gibt das Programm eine Warnung aus.
- **Sicherheitsgurt:** Das Programm bricht ab, wenn die Modell-Adresse nicht `localhost` ist.
- Ergebnisse landen in `ausgabe/`.

> ⚠️ Lern- und Demoprojekt. Alle Beispielbriefe sind frei erfunden. Die Ergebnisse ersetzen keine ärztliche Kontrolle.

## Erkenntnisse

_Hier trage ich ein, was mir beim Testen auffällt, z.B. welche Fehler das Modell macht, wie sich verschiedene Modellgrößen unterscheiden und wo der Plausibilitätscheck anschlägt._

- …
