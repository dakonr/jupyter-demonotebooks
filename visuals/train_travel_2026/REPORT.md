# Bericht: Mein Bahnjahr 2026 als A3-Poster

## Abgabe

Die Abgabe ist das A3-Poster (Hochformat, 297 × 420 mm, PDF mit eingebetteten
Schriften). Es fasst alle Bahn-/ÖPNV-Fahrten des Jahres 2026 aus dem persönlichen Travelynx-Export zusammen:
eine Heatmap der befahrenen Strecken, Kennzahlen, Kilometer pro Monat, Pünktlichkeit, genutzte Zugarten und
bereiste Länder.

## Datensatz

- **Quelle:** persönlicher Export aus [Travelynx](https://github.com/derf/travelynx), einem offenen Check-in-Dienst
  für Bahn- und ÖPNV-Fahrten (Eigenbetrieb, keine kommerzielle Plattform).
- **Datei:** `fahrten.json`, 1.222 Fahrten über mehrere Jahre, gefiltert auf das Jahr 2026 (334 Fahrten).
- **Felder je Fahrt:** Start-/Zielbahnhof mit Koordinaten, Check-in-/Check-out-Zeit, gefahrene Strecke als
  Polyline, Zuggattung, geplante/tatsächliche Ankunftszeit (für die Verspätungsstatistik).
- **Umfang:** 34.962 km, 327 Stunden im Zug, 87 verschiedene Bahnhöfe/Haltestellen, 5 Länder (Deutschland,
  Österreich, Frankreich, Niederlande, Estland).
- **Zweite Geodatenquelle:** [Natural Earth](https://www.naturalearthdata.com/) „Admin 0 – Countries“ (1:10m,
  Version 5.1.1, gemeinfrei) für die Kartengrundrisse und die Zuordnung von Streckenabschnitten zu Ländern.

## Werkzeuge

| Werkzeug                          | Verwendungszweck                                                                                 |
| --------------------------------- | ------------------------------------------------------------------------------------------------ |
| Python 3.12                       | Laufzeitumgebung                                                                                 |
| [uv](https://docs.astral.sh/uv/)  | Abhängigkeitsverwaltung (zentrales `pyproject.toml`/`uv.lock` im Repository-Root)                |
| matplotlib 3.11                   | Sämtliche Grafiken (Heatmap, Balkendiagramme, Textlayout, PDF-Export)                            |
| NumPy 2.6                         | Numerische Berechnungen (Distanzen, Pixel-Raster der Heatmap, Perzentile für die Ausreißerregel) |
| SciPy 1.18                        | Gauß-Weichzeichnung der Heatmap (`scipy.ndimage.gaussian_filter`)                                |
| Pillow 13                         | Rasterung der Streckenlinien zu Pixel-Zählungen; Rendern der Flaggen-Emojis                      |
| PyShp 3.2 / Shapely 2.2           | Einlesen der Natural-Earth-Shapefiles bzw. geometrische Zuordnung von Streckenpunkten zu Ländern |
| Apple Color Emoji (Systemschrift) | Flaggensymbole in der Länderübersicht                                                            |

## Methodik (Kurzfassung)

Das Skript leitet Jahr, Kartenausschnitt, hervorgehobene Bahnhöfe und bereiste Länder automatisch aus den Daten
ab (keine für diesen Datensatz hartcodierte Logik). Für die Heatmap wird je Fahrt nur der tatsächlich gefahrene
Abschnitt der Zugpolyline verwendet (nicht die gesamte Zugfahrt vor/nach Ein-/Ausstieg). Fahrten, deren
Start oder Ziel weiter als 900 km bzw. das 2,5-Fache des 95. Perzentils vom Schwerpunkt aller Fahrten entfernt
liegt, werden in Kartenansichten ausgeblendet (hier: eine Fahrt nach/in Tallinn/Estland), fließen aber weiterhin in
alle Kennzahlen ein. Pünktlich ist eine Fahrt bei unter 6 Minuten Ankunftsverspätung. Details zu allen Regeln,
der Konfigurationsdatei `config.json` in der weitere Einstellungen vorgenommen werden können unter anderem die Umsteigebahnhöfe welche auf der Heatmap angezeigt werden sollen und an welcher Position dieses Label gesetzt wird.
Die Positionierung der Städtelabel auf der Karte wurde manuell, iterativ vorgenommen.
Die Visualisierungen wurden zusätzlich in Formaten für soziale Netzwerke zur Veröffentlichung aufbereitet und exportiert, welche bei Interesse nachgeliefert werden können.
