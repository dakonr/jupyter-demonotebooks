"""Lädt die Natural-Earth-Länderumrisse herunter, die make_visuals.py für die Kartenhintergründe und die
Länderzuordnung braucht (data/ne_10m_admin_0_countries.*). Die Dateien liegen nicht im Repository
(.gitignore: ne_* / ne.zip), deshalb muss dieses Skript einmalig nach dem Klonen laufen.

Aufruf (aus diesem Ordner):
    ../../.venv/bin/python download_data.py            # lädt nur, was fehlt oder nicht passt
    ../../.venv/bin/python download_data.py --force     # lädt alle Dateien neu herunter

Quelle: der GitHub-Spiegel des offiziellen Natural-Earth-Datensatzes (naturalearthdata.com selbst ist seit
längerem unzuverlässig erreichbar, siehe https://github.com/nvkelso/natural-earth-vector/issues/948).
Datensatz: Admin 0 – Countries, 1:10m, Version 5.1.1. Lizenz: gemeinfrei (Public Domain), siehe
ne_10m_admin_0_countries.README.html nach dem Download.
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path
from urllib.error import URLError

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
BASE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/10m_cultural/"
EXPECTED_VERSION = "5.1.1"

# Dateiname -> erwartete Größe in Bytes (zur Integritätsprüfung nach dem Download).
FILES = {
    "ne_10m_admin_0_countries.shp": 8_806_224,
    "ne_10m_admin_0_countries.shx": 2_164,
    "ne_10m_admin_0_countries.dbf": 932_404,
    "ne_10m_admin_0_countries.prj": 145,
    "ne_10m_admin_0_countries.cpg": 5,
    "ne_10m_admin_0_countries.VERSION.txt": 6,
    "ne_10m_admin_0_countries.README.html": 39_383,
}


def sha256(path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:12]


def already_ok(path, size):
    return path.exists() and path.stat().st_size == size


def download(name, size, force):
    path = DATA_DIR / name
    if not force and already_ok(path, size):
        print(f"schon vorhanden: {name}")
        return
    url = BASE_URL + name
    print(f"lade herunter: {name}")
    try:
        urllib.request.urlretrieve(url, path)
    except URLError as e:
        raise SystemExit(f"Download von {url} fehlgeschlagen: {e}")
    actual = path.stat().st_size
    if actual != size:
        raise SystemExit(
            f"{name}: erwartet {size} Bytes, erhalten {actual} Bytes. Natural Earth hat die Datei vermutlich "
            f"aktualisiert. Prüfe FILES in download_data.py und passe die Größen an, falls das beabsichtigt ist."
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="alle Dateien neu herunterladen, auch wenn sie schon passen")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for name, size in FILES.items():
        download(name, size, args.force)

    version_file = DATA_DIR / "ne_10m_admin_0_countries.VERSION.txt"
    version = version_file.read_text().strip()
    if version != EXPECTED_VERSION:
        print(f"Warnung: heruntergeladene Version ist {version}, erwartet wurde {EXPECTED_VERSION}.")

    shp = DATA_DIR / "ne_10m_admin_0_countries.shp"
    print(f"fertig: {DATA_DIR} (Version {version}, shp sha256[:12] = {sha256(shp)})")


if __name__ == "__main__":
    main()
