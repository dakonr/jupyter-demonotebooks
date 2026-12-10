# Die Rechenleistung, die KI groß machte

Druckfertiges A1-Querformat-Poster (841 × 594 mm) über 546 bemerkenswerte
KI-Modelle von 1950 bis 2026. Editorial-Light-Gestaltung mit warmem
Off-White, Tiefnavy und Koralle-/Teal-Akzenten. Alle Texte auf Deutsch,
Modellnamen bleiben unverändert.

## Dateien

| Datei | Inhalt |
| --- | --- |
| `poster_a1_landscape.pdf` | Druckvorlage, vektorbasiert, exaktes A1-Querformat |
| `poster_a1_landscape.png` | Raster-Vorschau des Gesamtposters |
| `panels/01_frontier.pdf/.png` | Einzelgrafik: Frontier-Verlauf 1950–2026 |
| `panels/02_top15.pdf/.png` | Einzelgrafik: die 15 größten Trainingsläufe |
| `panels/03_verteilung.pdf/.png` | Einzelgrafik: Verteilung nach Jahrzehnt |
| `panels/04_transparenz.pdf/.png` | Einzelgrafik: Anteil berichteter Compute-Werte |
| `../make_poster.py` | Erzeugt Poster und alle Panels |
| `../computation-used-to-train-notable-ai-models.csv` | Quelldaten |

Das PDF ist die Druckvorlage. Die PNG-Dateien sind Vorschauen; ihre Auflösung
lässt sich beim Erzeugen über `--dpi` steuern.

## Kernaussagen

- **25 Größenordnungen in 76 Jahren:** von 40 FLOP (Theseus, 1950) bis
  9,4 × 10²⁶ FLOP (GPT-6 Astra, 2026) – exakt 25,4 Zehnerpotenzen.
- **Verdopplung alle ~6 Monate:** Die Frontier (jeweils größtes Modell bis
  dato) verdoppelt sich seit 2010 rechnerisch alle **5,9 Monate**
  (log-linearer Fit, R² = 0,976).
- **Transparenz ist die Ausnahme:** Nur **30 von 546 Modellen (5,5 %)**
  nennen ihren Trainings-Compute selbst. Unter den 15 größten Trainingsläufen
  sind es nur **zwei**: Llama 3.1-405B und Grok-2.
- **Die ganze Verteilung wächst:** Der Median stieg von den 1980ern bis in die
  2020er um den Faktor **6,1 × 10¹²** – rund 12,8 Größenordnungen.
- **Kaum Fortschritt bei der Offenlegung:** Seit 2020 berichten konstant nur
  etwa **7–8 %** der Modelle ihren Compute.

## Neu erzeugen

```bash
cd visuals/noteable_ai_models
python3.11 make_poster.py --only all --dpi 300
```

Nur das Poster bzw. nur die Panels:

```bash
python3.11 make_poster.py --only poster --dpi 300
python3.11 make_poster.py --only panels --dpi 300
```

Voraussetzungen: Python 3.10+, `matplotlib`, `pandas`, `numpy`. Getestet mit
Python 3.11, matplotlib 3.6.2, pandas 3.0.6 und numpy 1.26.4.

Das Skript nutzt **Helvetica Neue**. Fehlt die Schrift, in
`make_poster.py` die Konstante `FONT` anpassen (z. B. auf `Arial` oder
`Helvetica`); Superscript-Ziffern wie „10²⁶“ benötigen eine Schrift mit
entsprechenden Glyphen.

Beim PDF-Export können Meldungen wie `feat NOT subset ... dropped` auftreten.
Sie betreffen optionale OpenType-Tabellen und sind für die Ausgabe harmlos.

## Daten und Methodik

- **Quelle:** Epoch AI (2026), „Data on AI Models“, aufbereitet von Our World
  in Data (2026). Lizenz: CC BY 4.0. Stand der Daten: 10. Dezember 2026.
- **Compute:** Trainings-Compute in FLOP (Pretraining + Finetuning). Bei
  älteren Modellen können auch Integer-Operationen gemeint sein; verschiedene
  Präzisionsformate werden nicht umgerechnet.
- **Berichtet vs. geschätzt:** 30 Werte wurden von den Entwicklern berichtet,
  516 von Epoch AI geschätzt – aus Architektur, Datenmenge, Hardware, Kosten
  oder Benchmarks. Die Konfidenzintervalle liegen bei ±3× („confident“),
  ±10× („likely“) bzw. ±31× („speculative“).
- **Fehlende Modelle:** Rund die Hälfte der von Epoch AI als „notable“
  eingestuften Modelle hat keinen Compute-Wert und ist im Datensatz nicht
  enthalten. Das Poster zeigt alle 546 Modelle **mit** einem Wert.
- **Frontier:** Für jeden Zeitpunkt das bis dahin größte Modell
  (Step-Funktion). Der gestrichelte Trend ist ein OLS-Fit auf
  log₁₀(Compute) seit 2010; die Verdopplungszeit folgt aus der Steigung.
- **Jahrzehnte:** 1950er bis 2020er; die 2020er umfassen 2020–2026.
  Balken zeigen das 25.–75.-Perzentil, dünne Linien das 10.–90.-Perzentil;
  die koralle gestrichelte Querlinie markiert den Median über alle 546
  Modelle (≈1,8 × 10²¹ FLOP).
- **Transparenz-Panel:** Anteil der Modelle mit berichtetem Compute je
  Zeitfenster; die gestrichelte Linie markiert den Gesamtanteil von 5,5 %.

## Gestaltung

- Format: A1 quer, 841 × 594 mm; Beschnitt und Ränder sind im PDF enthalten.
- Farben: Papier `#F5F0E6`, Karten `#FCF9F3`, Tinte `#14213D`,
  Koralle `#D9552B`, Teal `#2A9D8F`, Gold `#D9A441`, Slate `#62708F`.
- Aufbau: Kopf mit Titel und vier Kennzahlen, Frontier-Hero, Top-15-Ranking,
  Verteilungs- und Transparenz-Panel, Fuß mit Quelle, Lesehilfe und
  Methodenhinweisen.
- Alle vier Panels existieren zusätzlich als eigenständige Grafiken mit
  eigenem Titel und Untertitel.
