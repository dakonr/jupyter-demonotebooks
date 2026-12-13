# Die Rechenleistung, die KI groß machte

Druckfertiges A1-Querformat-Poster (841 × 594 mm) über 546 bemerkenswerte
KI-Modelle von 1950 bis 2026. Kontraststarke Signal-Palette auf tieferem
Mistblau-Grund: Signalorange für berichtete Werte, Kobaltblau für
geschätzte, Smaragd für den Trend. Alle Texte auf Deutsch, Modellnamen
bleiben unverändert.

## Dateien

| Datei | Inhalt |
| --- | --- |
| `poster_a1_landscape.pdf` | Druckvorlage, vektorbasiert, exaktes A1-Querformat |
| `poster_a1_landscape.png` | Raster-Vorschau des Gesamtposters |
| `panels/01_frontier.pdf/.png` | Einzelgrafik: Rekordwert-Verlauf 1950–2026 |
| `panels/02_top15.pdf/.png` | Einzelgrafik: die 15 größten Trainingsläufe |
| `panels/03_verteilung.pdf/.png` | Einzelgrafik: Verteilung nach Jahrzehnt |
| `panels/04_transparenz.pdf/.png` | Einzelgrafik: Anteil der Modelle mit berichteter Rechenleistung |
| `../make_poster.py` | Erzeugt Poster und alle Panels |
| `../computation-used-to-train-notable-ai-models.csv` | Quelldaten |

Das PDF ist die Druckvorlage. Die PNG-Dateien sind Vorschauen; ihre Auflösung
lässt sich beim Erzeugen über `--dpi` steuern.

## Kernaussagen

Alle Zahlen im Poster werden beim Erzeugen aus den Daten (`ctx`) abgeleitet –
kein hartcodierter Wert, sodass ein Daten-Refresh die Kernaussagen automatisch
aktualisiert.

- **25 Größenordnungen in 76 Jahren:** von 40 FLOP (Theseus, 1950) bis
  9,4 × 10²⁶ FLOP (GPT-6 Astra, 2026) – exakt 25,4 Zehnerpotenzen, gerundet 25.
- **Verdopplung alle ~6 Monate:** Der Rekordwert (jeweils größtes Modell bis
  dato) verdoppelt sich seit 2010 rechnerisch alle **6,1 Monate**
  (log-linearer Fit auf einem monatlichen Raster des Rekordwerts, R² = 0,974).
  Über vier Schätzvarianten (monatliches Raster, alle Zeilen, nur
  Rekordmodelle, jährliches 90 %-Perzentil) ergibt sich ein robuster Bereich
  von **5,6–6,1 Monaten**.
- **Menschliche Skala:** Das größte Modell (≈9,4 × 10²⁶ FLOP) entspricht bei
  1 PFLOP/s BF16 und 40 % Auslastung rund **74.000 H100-GPU-Jahren** – eigene
  Rechnung, Annahmen stehen auf dem Poster.
- **Transparenz ist die Ausnahme:** Nur **30 von 546 Modellen (5,5 %)**
  nennen ihre Trainings-Rechenleistung selbst. Unter den 15 größten Trainingsläufen
  sind es nur **zwei**: Llama 3.1-405B und Grok-2.
- **Die ganze Verteilung wächst:** Der Jahrzehnts-Median stieg von den
  1980ern bis in die 2020er um rund **13 Größenordnungen** (Faktor ≈ 6 × 10¹²).
- **Die wenigen Berichte häufen sich erst spät:** Vor 2019 gibt es keine
  einzige offizielle Angabe; die 30 gemeldeten Werte konzentrieren sich auf
  2019–2026 (Panel 04 als Einheitschart, ein Quadrat je Modell).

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
- **Rekordwert:** Für jeden Zeitpunkt das bis dahin größte Modell
  (Step-Funktion). Der gestrichelte Trend ist ein OLS-Fit auf
  log₁₀(Compute) seit 2010 auf einem **monatlichen Raster** des Rekordwerts
  (ein Wert je Monat, gleichgewichtet – kein Übergewicht durch
  Publikationsdichte); die Verdopplungszeit folgt aus der Steigung. Die Linie
  endet am letzten Datenpunkt (5. November 2026) statt zu extrapolieren.
- **Unsicherheitsband:** Das blaue Band im Hauptdiagramm zeigt die dokumentierte
  Epoch-AI-Schätzunsicherheit. Da der vorliegende Auszug keine
  Konfidenzklasse je Modell enthält, wird der **schlechteste dokumentierte
  Fall** (±31×, 90 %-Intervall) gezeichnet und auf dem Poster entsprechend
  beschriftet – es ist eine Obergrenze der Unsicherheit, kein Per-Modell-Band.
- **Top 15:** **Lollipop-Chart** statt Balken. Auf einer logarithmischen
  Achse kodiert Balkenlänge kein sinnvolles Verhältnis; die Position des
  Punktes trägt den Wert, der Stamm führt nur das Auge.
- **Jahrzehnte:** 1950er bis 2020er; die 2020er umfassen 2020–2026.
  Balken zeigen das 25.–75.-Perzentil, dünne Linien das 10.–90.-Perzentil;
  die orange gestrichelte Querlinie markiert einen globalen Median
  (≈1,8 × 10²¹ FLOP). Achtung Abdeckungsbias: Die Zahl der Modelle je
  Jahrzehnt wächst von 4 (1950er) auf 333 (2020er) – ein Teil des Anstiegs
  spiegelt die wachsende Erfassung durch Epoch AI, nicht nur wachsenden
  Compute. Die 1970er haben nur n = 1.
- **Transparenz-Panel:** **Einheitschart** – ein Quadrat je Modell (546),
  chronologisch gereiht, vom Entwickler berichtete Werte in Orange. Das
  macht „30 von 546“ wörtlich sichtbar und zeigt zugleich, wann die wenigen
  Berichte auftreten. (Ein gestapelter Balken auf einer 0–100-%-Achse würde
  über 90 % der Fläche an die uninteressante Mehrheit verschwenden.)
- **Formale Redundanz:** Berichtete Werte sind dunkel **gefüllt**, geschätzte
  helle **Ringmarker** – die Kategorie trägt sich über Helligkeit und Form,
  nicht nur über die Farbe, und bleibt für farbfehlsichtige Leser:innen
  unterscheidbar. Jedes eigenständige Panel trägt eine Quellenzeile
  (Epoch AI / Our World in Data, CC BY 4.0, Stand aus den Metadaten).

## Gestaltung

- Format: A1 quer, 841 × 594 mm; Beschnitt und Ränder sind im PDF enthalten.
- Farben: Papier `#DFEAF6`, Karten `#FFFFFF` mit Kante `#8FA9C4`,
  Tinte `#0A2540`, Sekundärtext `#2E4A67`, Hinweisgrau `#4B6076`,
  berichtet Signalorange `#B34700`, geschätzt Kobaltblau `#0057D9`
  (hell `#7FA9DC`), Trend Smaragd `#00705A`, Eigenrechnung Magenta
  `#C2185B`. Die „Signal“-Palette trennt zuerst Figur und Grund (deeper
  Mistblau-Grund, dunklere Texte und Kanten, kräftigere Bänder) und setzt
  dann gesättigte, in Helligkeit und Farbton gespreizte Signalfarben ein.
  Das Schlüsselpaar Orange (berichtet) vs. Kobaltblau (geschätzt) bleibt
  unter simulierter Deuteranopie, Protanopie und Tritanopie getrennt;
  zusätzlich unterscheiden sich die Kategorien über **Helligkeit und Form**
  (gefüllt vs. Ring). Alle Textfarben erreichen ≥ 4,5:1 Kontrast auf Weiß
  (WCAG AA), das Hinweisgrau auf dem Papier 5,3:1.
- Aufbau: Kopf mit Titel und vier Kennzahlen, Rekordwert-Hauptgrafik, Top-15-Lollipop,
  Verteilungs-Panel und Transparenz-Einheitschart, Fuß mit Quelle, Lesehilfe,
  Methodik und einem Fazit („Was folgt daraus?“). Das Poster ist als
  eigenständiges Artefakt lesbar – alle Annahmen und Grenzen stehen darauf.
- Alle vier Panels existieren zusätzlich als eigenständige Grafiken mit
  eigenem Titel, Untertitel und Quellenzeile.
