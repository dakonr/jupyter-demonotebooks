# Bahnjahr: Grafiken und A3-Poster aus einem Fahrten-Export

`make_visuals.py` erzeugt aus einem Fahrten-Export (JSON-Liste, ein Eintrag pro Fahrt) Social-Media-Grafiken, eine
Querformat-Heatmap und ein A3-Poster. Das Skript funktioniert für beliebige Datensätze: Jahr, Strecken, Länder und
Kartenausschnitt werden aus den Daten abgeleitet.

## Benutzung

Abhängigkeiten werden zentral für das gesamte Repository verwaltet (siehe [README.md](../../README.md) im
Repository-Root). Einmalig im Root:

```bash
uv sync
```

Danach aus diesem Ordner:

```bash
../../.venv/bin/python make_visuals.py                             # fahrten.json, jüngstes Jahr, alle Farbvarianten
../../.venv/bin/python make_visuals.py glut                        # nur eine Farbvariante (glut | papier)
../../.venv/bin/python make_visuals.py --input andere.json --year 2025 --out out_2025
```

Oder, nach `uv sync` im Root, über `uv run` von überall im Repository:

```bash
uv run --project /pfad/zum/repo python visuals/train_travel_2026/make_visuals.py
```

### Geodaten einmalig herunterladen

Die Länderumrisse (`data/ne_10m_admin_0_countries.*`, [Natural Earth](https://www.naturalearthdata.com/), Admin 0,
10m) liegen **nicht** im Repository (`.gitignore`: `ne_*`, `ne.zip`) und müssen einmalig heruntergeladen werden:

```bash
../../.venv/bin/python download_data.py
```

Das Skript lädt nur, was fehlt oder nicht zur erwarteten Dateigröße passt; `--force` lädt alles neu herunter. Quelle
ist der [GitHub-Spiegel des Datensatzes](https://github.com/nvkelso/natural-earth-vector) (Version 5.1.1), da
naturalearthdata.com selbst öfter nicht erreichbar ist. Ohne `data/`-Ordner bricht `make_visuals.py` beim Start ab.

Weitere Optionen: `--config none|PFAD`, `--map-radius-km N`, `--timezone ZONE`, `--poster-theme NAME` (mehrfach
angebbar, Standard: Poster für alle gewählten Farbvarianten).

Ausgabe unter `<out>/<variante>/`: `post/` (4:5), `story/` (9:16), `wide/` (16:9), `poster/` (A3-PDF und PNG-Vorschau).

## Erwartetes Datenformat

Pflichtfelder je Fahrt: `checkin_ts`, `from_latlon`, `to_latlon`, `from_name`, `to_name`. Optional (mit Rückfall):
`km_route` (sonst `distance`/1000), `polyline` (sonst Haltestellen aus `route`), `type`, `rt_duration`,
`sched_duration`, `delay_arr` (Sekunden), `from_eva`/`to_eva`, `id`.

## Regeln

| Bereich | Regel |
|---|---|
| Jahr | Standard ist das jüngste Jahr im Datensatz (Check-in, lokale Zeitzone). Mit `--year` wählbar. Fahrten anderer Jahre werden ignoriert. |
| Strecke | Die Polyline im Export umfasst oft den ganzen Zuglauf. Gezeichnet wird nur der Abschnitt zwischen Einstieg und Ausstieg. Ohne Polyline werden die Haltestellen verbunden. |
| Heatmap | Jede Fahrt zählt pro Pixel höchstens einmal. Die Helligkeit wächst logarithmisch mit der Zahl der Fahrten. |
| Ausreißer | Fahrten, deren Start oder Ziel weiter als `max(900 km, 2,5 × P95)` vom Schwerpunkt aller Fahrten liegt, fehlen in den Karten (sonst zoomt die Karte zu weit heraus). Statistiken zählen sie mit. Mit `--map-radius-km` änderbar. |
| Kartenausschnitt | Umriss aller gefahrenen Streckenpunkte plus 7 % Rand, angepasst an das Seitenverhältnis. `post` zeigt nur den dichten Kern (ohne die äußersten 1 % der Punkte), `wide` lässt rechts Platz für die Textspalte. |
| Beschriftungen | Die 7 meistbesuchten Bahnhöfe plus die Endhaltestellen ganz im Norden, Süden, Osten und Westen. Namen ohne Gleis, Klammerzusatz und Zusatzwort (Hbf, Est, ...). |
| Lage der Beschriftung | Rechts oberhalb des Punktes. Bei Überlappung mit anderen Beschriftungen, Punkten, Textbereichen oder dem Bildrand wird die nächste Lage in größeren Ringen gewählt, sonst die mit der kleinsten Überlappung. |
| Länder | Aus der Streckengeometrie und den Natural-Earth-Umrissen. Name (deutsch) und Flagge kommen aus den Umrissdaten. Passen nicht alle Länder, steht am Ende „+ n weitere Länder“. |
| Zugarten | Bekannte Kürzel haben deutsche Namen, unbekannte erscheinen unverändert. Die sechs häufigsten werden gezeigt. |
| Pünktlichkeit | Ankunft mit weniger als 6 Minuten Verspätung gilt als pünktlich. |
| Lange Texte | Streckennamen und Länder werden gekürzt, wenn sie nicht ins Layout passen. |

## Feintuning (`config.json`)

Wer einen Kartenausschnitt oder Beschriftungen von Hand festlegen möchte, kann sie in `config.json` ablegen. Die Datei
gilt nur für einen Datensatz: Sie enthält einen `fingerprint` (aus den Fahrt-IDs des gewählten Jahres). Passt er nicht,
wird die Datei ignoriert und die Regeln oben gelten. Mit `--config PFAD` gilt eine Datei immer, mit `--config none`
nie. Schlüssel:

- `layouts`: je `post`, `wide`, `story`, `poster` die Breitengrade `lat: [Süd, Nord]` und `center` oder `left` (Länge).
- `labels`: Bahnhöfe, die zusätzlich zu den meistbesuchten beschriftet werden (statt der Himmelsrichtungs-Regel).
- `label_offsets`: feste Lage je Kurzname, `[dx, dy, Ausrichtung]` in Grad. `label_offset_scale: 1.0` hält die Abstände fest.

Die mitgelieferte `config.json` hält das Layout für `fahrten.json` (2026) fest. Damit sind alle Grafiken
pixelgleich zu den zuvor von Hand abgestimmten.

## Grenzen

- Flaggen nutzen die macOS-Schrift „Apple Color Emoji“. Ohne sie erscheinen Länderkürzel in einem Kasten.
- Texte sind deutsch. Die Schrift ist Avenir Next, falls vorhanden.
- Kilometer je Land sind aus der Geometrie berechnet und bei dünn erfassten Auslandsstrecken nur ungefähr.
