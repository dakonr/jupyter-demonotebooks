"""Bahnjahr: Social-Media-Grafiken und A3-Poster aus einem Fahrten-Export (JSON).

Aufruf (aus diesem Ordner):
    .venv/bin/python make_visuals.py                         # fahrten.json, jüngstes Jahr, alle Farbvarianten
    .venv/bin/python make_visuals.py glut                    # nur eine Farbvariante (glut | papier)
    .venv/bin/python make_visuals.py --input meine.json --year 2025 --out out_2025

Ausgabe: <out>/<variante>/{post,story,wide,poster}/
    post   = 4:5   (2160x2700)  Instagram/LinkedIn Feed
    story  = 9:16  (2160x3840)  Instagram/TikTok Story
    wide   = 16:9  (3840x2160)  Querformat, Heatmap inkl. Auslandsstrecken
    poster = A3 PDF (+ PNG-Vorschau)

Alle Layout-Entscheidungen folgen allgemeinen Regeln (siehe README.md). Eine optionale
config.json fixiert Feintuning (Kartenausschnitte, Beschriftungen) für genau einen Datensatz.
"""
import argparse
import calendar
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import shapefile
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.transforms import Bbox
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).parent
DPI = 200
POST, STORY, WIDE = (10.8, 13.5), (10.8, 19.2), (19.2, 10.8)  # Zoll
A3 = (297 / 25.4, 420 / 25.4)
KICKER = "MEIN BAHNJAHR"

# ---- Regeln (siehe README.md) ----
MAP_RADIUS_MIN_KM = 900.0   # Karten blenden Fahrten aus, die weiter als max(900 km, 2,5 x P95) vom Schwerpunkt liegen
MAP_RADIUS_P95_FACTOR = 2.5
TOP_LABELS = 7              # so viele meistbesuchte Bahnhöfe werden in Karten beschriftet
EXTENT_PADDING = 0.07       # Rand um die Strecken bei automatischem Kartenausschnitt
MIN_SPAN_DEG = 1.5          # kleinster Kartenausschnitt (Grad)
LABEL_REF_IN_PER_DEG = 1.4  # Referenzmaßstab für Beschriftungsabstände (Zoll pro Grad)

plt.rcParams["pdf.fonttype"] = 42  # Schrift im PDF einbetten
for fam in ["Avenir Next", "Helvetica Neue", "Helvetica", "Arial"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break

# ---------- Farbvarianten ----------
THEMES = {
    # dunkel, warm: Violett -> Magenta -> Orange -> Gelb
    "glut": dict(bg="#0a0e1a", land="#131a2c", border="#2a3550", text="#f2f4fa", muted="#8c96b3",
                 accent="#ffb43c", bar="#d1307f", bar_hi="#ffb43c", bar2="#7a1fa2",
                 heat=["#2b0a5e", "#7a1fa2", "#d1307f", "#ff6b35", "#ffb43c", "#fff3c4"]),
    # hell, Papier-Look: Gelb -> Orange -> Rot -> Dunkelviolett
    "papier": dict(bg="#ffffff", land="#ebe4d4", border="#cdc3ab", text="#1c2233", muted="#7a7466",
                   accent="#d9381e", bar="#e0572f", bar_hi="#8a1538", bar2="#5a2a7a",
                   heat=["#f9d27a", "#f2993f", "#dc4a26", "#a31d3d", "#4a0f4f"]),
}
T = {}    # aktive Farbvariante, siehe set_theme()
RUN = {}  # Laufzeit-Einstellungen: year, tz, out, cfg, ...


def set_theme(name):
    T.clear()
    T.update(THEMES[name])
    T["cmap"] = LinearSegmentedColormap.from_list(name, T["heat"])
    T["name"] = name


# ---------- Daten ----------
def load_trips(path):
    """Liest den Export und ergänzt fehlende optionale Felder, damit der Rest des Codes einheitlich arbeiten kann."""
    trips = json.loads(Path(path).read_text())
    if not isinstance(trips, list) or not trips:
        raise SystemExit(f"{path}: erwartet wird eine nicht leere JSON-Liste von Fahrten.")
    required = ("checkin_ts", "from_latlon", "to_latlon", "from_name", "to_name")
    for i, t in enumerate(trips):
        missing = [k for k in required if k not in t]
        if missing:
            raise SystemExit(f"{path}: Fahrt {i} hat nicht die Felder {', '.join(missing)}.")
        t["dt"] = datetime.fromtimestamp(t["checkin_ts"], RUN["tz"])
        t.setdefault("polyline", None)
        t["route"] = t.get("route") or []
        t.setdefault("route_dep_index", 0)
        t.setdefault("route_arr_index", max(len(t["route"]) - 1, 0))
        t.setdefault("from_eva", t["from_name"])
        t.setdefault("to_eva", t["to_name"])
        if "km_route" not in t:
            t["km_route"] = (t.get("distance") or 0) / 1000
        t["type"] = t.get("type") or ""
    return trips


def select_year(trips, year=None):
    """Filtert auf ein Jahr (Standard: jüngstes Jahr im Datensatz, nach Check-in in lokaler Zeit)."""
    years = Counter(t["dt"].year for t in trips)
    year = year or max(years)
    if year not in years:
        raise SystemExit(f"Keine Fahrten für {year}. Vorhanden: " + ", ".join(f"{y} ({n})" for y, n in sorted(years.items())))
    return year, [t for t in trips if t["dt"].year == year]


def fingerprint(trips):
    ids = sorted(str(t.get("id", t["checkin_ts"])) for t in trips)
    return hashlib.sha1(",".join(ids).encode()).hexdigest()[:16]


def load_config(arg, trips):
    """config.json gilt nur für den Datensatz, dessen Fingerabdruck darin steht (oder wenn explizit angegeben)."""
    if arg == "none":
        return {}
    explicit = arg is not None
    path = Path(arg) if explicit else HERE / "config.json"
    if not path.exists():
        if explicit:
            raise SystemExit(f"Konfiguration {path} nicht gefunden.")
        return {}
    cfg = json.loads(path.read_text())
    if not explicit and cfg.get("fingerprint") != fingerprint(trips):
        print(f"{path.name} gehört zu einem anderen Datensatz und wird ignoriert: Layout folgt den automatischen Regeln.")
        return {}
    print(f"Feintuning aus {path.name} aktiv.")
    return cfg


def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def mark_off_map(trips, radius_km=None):
    """Regel: Fahrten, deren Start oder Ziel sehr weit vom Schwerpunkt aller Fahrten liegt, bleiben in Karten
    unberücksichtigt (sonst zoomt die Karte zu weit heraus). Statistiken zählen sie weiter mit."""
    pts = [t[k] for t in trips for k in ("from_latlon", "to_latlon")]
    center = (float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts])))
    dist = [haversine_km(center, p) for p in pts]
    if radius_km is None:
        radius_km = max(MAP_RADIUS_MIN_KM, MAP_RADIUS_P95_FACTOR * float(np.percentile(dist, 95)))
    for t in trips:
        t["off_map"] = max(haversine_km(center, t["from_latlon"]), haversine_km(center, t["to_latlon"])) > radius_km
    far = [t for t in trips if t["off_map"]]
    if far:
        names = ", ".join(sorted({f"{t['from_name']} – {t['to_name']}" for t in far}))
        print(f"Karten lassen {len(far)} Fahrt(en) weiter als {radius_km:.0f} km vom Schwerpunkt aus: {names}")
    return radius_km


def _near(pts, ll, lo=0, hi=None):
    hi = len(pts) if hi is None else hi
    la, lon = ll
    return min(range(lo, hi), key=lambda k: (pts[k][0] - lon) ** 2 + (pts[k][1] - la) ** 2)


def trip_lines(t):
    """(lon, lat)-Punkte genau der gefahrenen Teilstrecke.

    Die Polyline in der Datei umfasst oft den ganzen Zuglauf (z.B. bis Brüssel oder Budapest),
    deshalb wird sie auf den Abschnitt zwischen Einstieg und Ausstieg gekürzt.
    """
    if "_lines" in t:
        return t["_lines"]
    pl = t["polyline"]
    if pl:
        i = next((k for k, p in enumerate(pl) if len(p) > 2 and p[2] == t["from_eva"]), None)
        if i is None:
            i = _near(pl, t["from_latlon"])
        j = next((k for k in range(i, len(pl)) if len(pl[k]) > 2 and pl[k][2] == t["to_eva"]), None)
        if j is None:
            j = _near(pl, t["to_latlon"], lo=i)
        lines = [(p[0], p[1]) for p in pl[i : j + 1]]
    else:
        stops = t["route"][t["route_dep_index"] : t["route_arr_index"] + 1]
        pts = [(s[2]["lon"], s[2]["lat"]) for s in stops if len(s) > 2 and "lat" in s[2]]
        lines = pts or [t["from_latlon"][::-1], t["to_latlon"][::-1]]
    t["_lines"] = lines
    return lines


def line_km(pts):
    return sum(math.hypot((b[0] - a[0]) * math.cos(math.radians(a[1])), b[1] - a[1]) * 111.2
               for a, b in zip(pts, pts[1:]))


def clean(name):
    """Vereinheitlicht Bahnhofsnamen: ohne Gleisangabe und ohne Klammerzusatz, 'XHbf' -> 'X Hbf'."""
    name = re.sub(r"\s+Gl(?:\.|eis)\s*[\d\-]+.*$", "", name)
    name = re.sub(r"\((?:[^)]{1,8})\)(?=\s*Hbf|$)", "", name)
    name = re.sub(r"(\S)Hbf", r"\1 Hbf", name)
    return re.sub(r"\s+", " ", name).strip()


SUFFIX_WORDS = {"Hbf", "Hauptbahnhof", "Est", "Central", "Centraal", "Centrale", "Station"}


def short_label(name):
    """Kurzname für Kartenbeschriftungen: ohne Bahnhofs-Zusatzwort am Ende (Hbf, Est, ...)."""
    words = name.split()
    if len(words) > 1 and words[-1] in SUFFIX_WORDS:
        return " ".join(words[:-1])
    return name


def shorten(text, n):
    return text if len(text) <= n else text[: n - 1] + "…"


def de(x, dec=0):
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def stats(trips):
    km = sum(t["km_route"] for t in trips)
    secs = sum((t.get("rt_duration") or t.get("sched_duration") or 0) for t in trips)
    stations = {t["from_eva"] for t in trips} | {t["to_eva"] for t in trips}
    delay = [(t.get("delay_arr") or 0) for t in trips]  # Sekunden
    return dict(km=km, hours=secs / 3600, n=len(trips), stations=len(stations),
                punct=sum(d < 360 for d in delay) / len(delay),
                delay_h=sum(d for d in delay if d > 0) / 3600)


def days_in_year():
    return 366 if calendar.isleap(RUN["year"]) else 365


def top_stations(trips, n=8):
    c, pos = Counter(), {}
    for t in trips:
        for key, ll in (("from_name", "from_latlon"), ("to_name", "to_latlon")):
            nm = clean(t[key])
            c[nm] += 1
            pos[nm] = t[ll]
    return [(nm, k, pos[nm]) for nm, k in c.most_common(n)], pos


def extreme_stations(trips):
    """Regel: die Endhaltestellen ganz im Norden, Süden, Osten und Westen werden beschriftet."""
    ends = [(clean(t[n]), t[ll]) for t in trips for n, ll in (("from_name", "from_latlon"), ("to_name", "to_latlon"))]
    keys = (lambda e: -e[1][0], lambda e: e[1][0], lambda e: -e[1][1], lambda e: e[1][1])
    return list(dict.fromkeys(min(ends, key=k)[0] for k in keys))


# ---------- Layout-Helfer (Maße in Zoll, y von oben) ----------
def new_fig(size):
    return plt.figure(figsize=size, dpi=DPI, facecolor=T["bg"])


def txt(fig, x, ytop, s, **kw):
    w, h = fig.get_size_inches()
    kw.setdefault("va", "top")
    kw.setdefault("color", T["text"])
    return fig.text(x / w, 1 - ytop / h, s, **kw)


def axes_in(fig, l, t, w, h, **kw):
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, 1 - (t + h) / H, w / W, h / H], **kw)


def header(fig, title, size=50, sub=None):
    txt(fig, 0.6, 0.55, KICKER, color=T["accent"], fontsize=22, weight="bold")
    txt(fig, 0.6, 1.0, title, fontsize=size, weight="bold")
    if sub:
        txt(fig, 0.6, 1.0 + size / 72 * 1.15 + 0.15, sub, color=T["muted"], fontsize=16)


def _shown(path):
    try:
        return path.relative_to(HERE)
    except ValueError:
        return path


def save(fig, folder, name):
    d = RUN["out"] / T["name"] / folder
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name, dpi=DPI, facecolor=T["bg"])
    plt.close(fig)
    print("geschrieben:", _shown(d / name))


# ---------- Karte ----------
def extent_for(size, lat_range, left=None, center=None):
    w, h = size
    lat0, lat1 = lat_range
    span = (lat1 - lat0) * (w / h) / math.cos(math.radians((lat0 + lat1) / 2))
    lon0 = left if left is not None else center - span / 2
    return (lon0, lon0 + span, lat0, lat1)


def data_bbox(mt, core=False):
    """Umriss aller gefahrenen Streckenpunkte (core=True: ohne die äußersten 1 %, also ohne dünne Fernstrecken)."""
    pts = np.array([p for t in mt for p in trip_lines(t)])
    if core:
        lo, hi = np.percentile(pts, [1, 99], axis=0)
    else:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
    return lo[0], hi[0], lo[1], hi[1]


def auto_extent(bbox, size, usable=1.0):
    """Regel: Kartenausschnitt = Streckenumriss + Rand, an das Seitenverhältnis des Bildes angepasst.
    usable < 1: Die Strecken liegen nur im linken Bildanteil (rechts steht eine Textspalte)."""
    lon0, lon1, lat0, lat1 = bbox
    lat_c, lon_c = (lat0 + lat1) / 2, (lon0 + lon1) / 2
    cx = math.cos(math.radians(lat_c))
    h = max(lat1 - lat0, MIN_SPAN_DEG) * (1 + 2 * EXTENT_PADDING)
    w = max((lon1 - lon0) * cx, MIN_SPAN_DEG * cx) * (1 + 2 * EXTENT_PADDING)
    aspect = usable * size[0] / size[1]
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    h = min(h, 170.0)
    lat_range = (max(lat_c - h / 2, -85.0), min(lat_c + h / 2, 85.0))
    span = (lat_range[1] - lat_range[0]) * (size[0] / size[1]) / math.cos(math.radians(sum(lat_range) / 2))
    return extent_for(size, lat_range, left=lon_c - span * usable / 2)


LAYOUT_RULES = {"post": dict(core=True), "wide": dict(usable=0.66), "story": {}, "poster": {}}


def layout_extent(key, size, mt):
    tuned = RUN["cfg"].get("layouts", {}).get(key)
    if tuned:
        return extent_for(size, tuned["lat"], left=tuned.get("left"), center=tuned.get("center"))
    rule = LAYOUT_RULES[key]
    return auto_extent(data_bbox(mt, core=rule.get("core", False)), size, rule.get("usable", 1.0))


def proj_x(lon, extent):
    return lon * math.cos(math.radians((extent[2] + extent[3]) / 2))


_SHP = {}


def draw_basemap(ax, extent):
    lon0, lon1, lat0, lat1 = extent
    if "r" not in _SHP:
        _SHP["r"] = list(shapefile.Reader(str(HERE / "data/ne_10m_admin_0_countries.shp")).shapes())
    cx = math.cos(math.radians((lat0 + lat1) / 2))
    for shp in _SHP["r"]:
        x0, y0, x1, y1 = shp.bbox
        if x1 < lon0 - 1 or x0 > lon1 + 1 or y1 < lat0 - 1 or y0 > lat1 + 1:
            continue
        pts = np.array(shp.points)
        parts = list(shp.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            ring = pts[a:b]
            ax.fill(ring[:, 0] * cx, ring[:, 1], color=T["land"], ec=T["border"], lw=0.9, zorder=1)


_HEAT = {}


def heat_counts(trips, extent, width_px):
    """Pro Pixel: Anzahl der Fahrten, die dort vorbeiführen (jede Fahrt max. 1x je Pixel)."""
    key = (tuple(round(e, 4) for e in extent), width_px)
    if key in _HEAT:
        return _HEAT[key]
    lon0, lon1, lat0, lat1 = extent
    x0, x1 = proj_x(lon0, extent), proj_x(lon1, extent)
    w = width_px
    h = round(w * (lat1 - lat0) / (x1 - x0))
    acc = np.zeros((h, w), dtype=np.float32)
    for t in trips:
        xy = [((proj_x(lo, extent) - x0) / (x1 - x0) * w, (lat1 - la) / (lat1 - lat0) * h)
              for lo, la in trip_lines(t)]
        if len(xy) < 2:
            continue
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).line(xy, fill=1, width=3, joint="curve")
        acc += np.asarray(img, dtype=np.float32)
    _HEAT[key] = acc
    return acc


def heat_rgba(acc):
    k = acc.shape[1] / 2000
    v = gaussian_filter(acc, 1.5 * k) + gaussian_filter(acc, 9 * k) * 6
    v = np.log1p(v * 1.6) / np.log1p(np.percentile(v[v > 0.02], 99.7) * 1.6)
    v = np.clip(v, 0, 1)
    rgba = T["cmap"](v)
    rgba[..., 3] = np.clip(v * 1.8, 0, 1) ** 0.8
    return rgba


def label_candidates():
    """Lagen einer Beschriftung relativ zum Punkt (dx, dy in Grad bei Referenzmaßstab, Ausrichtung).
    Erst nah am Punkt (rechts oben zuerst), dann in größeren Ringen."""
    for r in (1.0, 1.9, 3.0):
        yield (0.12 * r, 0.07 * r, "left")
        yield (0.12 * r, -0.2 * r, "left")
        yield (-0.12 * r, 0.07 * r, "right")
        yield (-0.12 * r, -0.2 * r, "right")
        yield (0.0, 0.14 * r + 0.05, "center")
        yield (0.0, -0.3 * r, "center")


def label_names(mt, layout):
    """Meistbesuchte Bahnhöfe plus Extrempunkte (oder die in config.json festgelegten Zusatz-Bahnhöfe)."""
    top, pos = top_stations(mt, TOP_LABELS)
    extra = RUN["cfg"].get("labels", {}).get(layout)
    if extra is None:
        extra = extreme_stations(mt)
    return [nm for nm, _, _ in top] + [n for n in extra if n in pos], pos


def draw_map(fig, trips, extent, rect, layout, font=15, keepouts=()):
    """rect = (links, oben, breite, höhe) in Zoll; extent muss zum Seitenverhältnis von rect passen."""
    ax = axes_in(fig, *rect)
    ax.set_facecolor(T["bg"])
    draw_basemap(ax, extent)
    lon0, lon1, lat0, lat1 = extent
    x0, x1 = proj_x(lon0, extent), proj_x(lon1, extent)
    acc = heat_counts(trips, extent, int(rect[2] * DPI * 0.92))
    ax.imshow(heat_rgba(acc), extent=(x0, x1, lat0, lat1), zorder=3, interpolation="bilinear")
    ax.set_xlim(x0, x1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    names, pos = label_names(trips, layout)
    stations, seen = [], set()
    for nm in names:
        la, lo = pos[nm]
        short = short_label(nm)
        if not (lon0 < lo < lon1 and lat0 < la < lat1) or short in seen:
            continue
        seen.add(short)
        stations.append((short, proj_x(lo, extent), la))
    for _, px, la in stations:
        ax.plot(px, la, "o", ms=6, mfc="white", mec=T["bg"], mew=1.5, zorder=5)
    scale = RUN["cfg"].get("label_offset_scale")
    if scale is None:
        scale = LABEL_REF_IN_PER_DEG / (rect[2] / (x1 - x0))  # gleicher Abstand in Zoll, egal wie groß der Ausschnitt
    place_labels(fig, ax, stations, font, scale, keepouts)
    return ax


def _overlap_area(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def place_labels(fig, ax, stations, font, scale, keepouts=()):
    """Regel: Beschriftung rechts oberhalb des Punktes; überlappt sie eine andere Beschriftung, einen anderen
    Punkt, einen Textbereich (keepouts, Zoll von links oben) oder den Bildrand, wird die nächste Lage aus
    label_candidates() genommen, bei Dauerkonflikt die mit der kleinsten Überlappung. Feste Positionen aus
    config.json haben Vorrang."""
    ax.apply_aspect()
    renderer = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(renderer)
    W, H = fig.get_size_inches()
    pad = 0.015 * fig.dpi
    blocked = [Bbox.from_extents(l * fig.dpi, (H - t - h) * fig.dpi, (l + w) * fig.dpi, (H - t) * fig.dpi)
               for l, t, w, h in keepouts]
    dots = []
    for _, px, la in stations:
        x, y = ax.transData.transform((px, la))
        dots.append(Bbox.from_extents(x - 7, y - 7, x + 7, y + 7))
    tuned = RUN["cfg"].get("label_offsets", {})
    placed = []

    def put(short, px, la, dx, dy, ha):
        return ax.text(px + dx * scale, la + dy * scale, short, color=T["text"], fontsize=font, weight="bold",
                       ha=ha, zorder=6, path_effects=[pe.withStroke(linewidth=4, foreground=T["bg"])])

    for i, (short, px, la) in enumerate(stations):
        if short in tuned:
            t = put(short, px, la, *tuned[short])
            placed.append(t.get_window_extent(renderer))
            continue
        obstacles = placed + blocked + [d for j, d in enumerate(dots) if j != i]
        best = None
        for cand in label_candidates():
            t = put(short, px, la, *cand)
            bb = t.get_window_extent(renderer)
            bb = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
            t.remove()
            out = max(axbb.x0 - bb.x0, 0) + max(bb.x1 - axbb.x1, 0) + max(axbb.y0 - bb.y0, 0) + max(bb.y1 - axbb.y1, 0)
            score = sum(_overlap_area(bb, o) for o in obstacles) + out * 50
            if best is None or score < best[0]:
                best = (score, cand, bb)
            if score == 0:
                break
        t = put(short, px, la, *best[1])
        placed.append(best[2])


def edge_fade(fig, l, t, w, h, fade=1.0):
    """Blendet die Kartenränder oben und unten in die Hintergrundfarbe aus."""
    n = 256
    a = np.zeros(n)
    k = int(n * fade / h)
    a[:k] = np.linspace(1, 0, k)
    a[-k:] = np.linspace(0, 1, k)
    img = np.zeros((n, 2, 4))
    img[..., :3] = to_rgb(T["bg"])
    img[..., 3] = a[:, None]
    ax = axes_in(fig, l, t, w, h)
    ax.imshow(img, aspect="auto", extent=(0, 1, 0, 1), zorder=10)
    ax.axis("off")


def heat_legend(fig, l, t, w, h=0.16):
    ax = axes_in(fig, l, t, w, h)
    ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=T["cmap"], aspect="auto")
    ax.axis("off")
    txt(fig, l, t + h + 0.08, "seltener gefahren", color=T["muted"], fontsize=13)
    txt(fig, l + w, t + h + 0.08, "häufiger", color=T["muted"], fontsize=13, ha="right")


# ---------- Heatmap-Karten ----------
def map_trips(trips):
    return [t for t in trips if not t["off_map"]]


def heatmap_post(trips):
    """4:5, Ausschnitt auf den dichten Kern der Strecken."""
    mt = map_trips(trips)
    s = stats(trips)
    fig = new_fig(POST)
    W, H = POST
    ext = layout_extent("post", (W, H * 0.84), mt)
    draw_map(fig, mt, ext, (0, H * 0.16, W, H * 0.84), "post")
    txt(fig, 0.6, 0.55, KICKER, color=T["accent"], fontsize=22, weight="bold")
    txt(fig, 0.6, 1.0, str(RUN["year"]), fontsize=66, weight="bold")
    txt(fig, W - 0.6, 0.55, f"{s['n']} Fahrten", fontsize=24, weight="bold", ha="right")
    txt(fig, W - 0.6, 1.0, f"{de(s['km'])} km", fontsize=24, weight="bold", ha="right")
    txt(fig, W - 0.6, 1.6, "Heatmap meiner häufigsten Strecken", color=T["muted"], fontsize=13, ha="right")
    save(fig, "post", "01_heatmap_kern.png")


def heatmap_wide(trips):
    """16:9 mit allen Strecken, Textspalte rechts."""
    mt = map_trips(trips)
    s = stats(trips)
    W, H = WIDE
    fig = new_fig(WIDE)
    ext = layout_extent("wide", WIDE, mt)
    draw_map(fig, mt, ext, (0, 0, W, H), "wide", font=17, keepouts=[(12.6, 0, W - 12.6, H)])
    # Verlauf, damit die Textspalte lesbar bleibt
    fade = np.zeros((2, 256, 4))
    fade[..., :3] = to_rgb(T["bg"])
    fade[..., 3] = np.clip((np.linspace(0, 1, 256) - 0.08) / 0.3, 0, 1)[None, :] * 0.96
    axf = axes_in(fig, 12.6, 0, W - 12.6, H)
    axf.imshow(fade, aspect="auto", extent=(0, 1, 0, 1))
    axf.axis("off")

    x = 14.0
    txt(fig, x, 0.7, KICKER, color=T["accent"], fontsize=26, weight="bold")
    txt(fig, x, 1.15, str(RUN["year"]), fontsize=100, weight="bold")
    items = [(de(s["km"]), "Kilometer"), (str(s["n"]), "Fahrten"),
             (de(s["hours"]), "Stunden im Zug"), (str(s["stations"]), "Bahnhöfe & Haltestellen")]
    y = 3.35
    for i, (big, lab) in enumerate(items):
        txt(fig, x, y, big, fontsize=46, weight="bold", color=T["accent"] if i == 0 else T["text"])
        txt(fig, x, y + 0.82, lab, fontsize=17, color=T["muted"])
        y += 1.55
    heat_legend(fig, x, 9.55, 4.6)
    save(fig, "wide", "01_heatmap_gesamt.png")


def heatmap_story(trips):
    """9:16, Karte mit allen Strecken in der Mitte."""
    mt = map_trips(trips)
    s = stats(trips)
    W, H = STORY
    fig = new_fig(STORY)
    mh = 9.6
    ext = layout_extent("story", (W, mh), mt)
    draw_map(fig, mt, ext, (0, 3.0, W, mh), "story", font=15)
    edge_fade(fig, 0, 3.0, W, mh)
    header(fig, str(RUN["year"]), size=80, sub="Heatmap meiner häufigsten Strecken")
    items = [(de(s["km"]), "Kilometer"), (str(s["n"]), "Fahrten"), (de(s["hours"]), "Stunden im Zug")]
    for i, (big, lab) in enumerate(items):
        cx = W * (i + 0.5) / 3
        txt(fig, cx, 13.3, big, fontsize=40, weight="bold", ha="center", color=T["accent"] if i == 0 else T["text"])
        txt(fig, cx, 14.1, lab, fontsize=15, color=T["muted"], ha="center")
    heat_legend(fig, 2.2, 15.6, W - 4.4)
    save(fig, "story", "01_heatmap_gesamt.png")


# ---------- Karten mit Zahlen und Diagrammen ----------
def number_card(trips, size, folder):
    W, H = size
    s = stats(trips)
    longest = max(trips, key=lambda t: t["km_route"])
    fig = new_fig(size)
    header(fig, f"{RUN['year']} in Zahlen")
    items = [
        (de(s["km"]), "Kilometer", f"das sind {de(s['km'] / 40075, 2)}x um die Erde"),
        (f"{s['hours']:.0f}", "Stunden im Zug", f"ca. {de(s['hours'] / 24, 1)} volle Tage"),
        (f"{s['n']}", "Fahrten", f"im Schnitt {de(s['n'] / days_in_year(), 1)} pro Tag"),
        (f"{s['stations']}", "verschiedene Bahnhöfe und Haltestellen", ""),
        (f"{longest['km_route']:.0f} km", "längste Fahrt",
         shorten(f"{clean(longest['from_name'])} – {clean(longest['to_name'])}", 60)),
        (f"{s['punct'] * 100:.0f} %", "pünktlich angekommen",
         f"(unter 6 min Verspätung), {s['delay_h']:.0f} h Verspätung gesamt"),
    ]
    top, pitch = 3.0, (H - 3.0 - 0.6) / 6
    k = min(1.25, pitch / 1.6)
    for i, (big, label, sub) in enumerate(items):
        y = top + i * pitch
        txt(fig, 0.6, y, big, color=T["accent"] if i % 2 == 0 else T["text"], fontsize=52 * k, weight="bold")
        txt(fig, 0.6, y + 0.95 * k, label, fontsize=19, weight="bold")
        if sub:
            txt(fig, 0.6, y + 1.3 * k, sub, color=T["muted"], fontsize=14)
    save(fig, folder, "02_zahlen.png")


MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
          "November", "Dezember"]


def month_card(trips, size, folder):
    W, H = size
    km, cnt = np.zeros(12), np.zeros(12, int)
    for t in trips:
        km[t["dt"].month - 1] += t["km_route"]
        cnt[t["dt"].month - 1] += 1
    pk = int(km.argmax())
    fig = new_fig(size)
    header(fig, "Kilometer pro Monat",
           sub=f"Spitzenmonat: {MONTHS[pk]} mit {de(km[pk])} km in {cnt[pk]} Fahrten"
           )
    ax = axes_in(fig, 1.7, 3.1, W - 2.3, H - 3.1 - 0.9, facecolor=T["bg"])
    y = np.arange(12)[::-1]
    ax.barh(y, km, color=[T["bar_hi"] if i == pk else T["bar"] for i in range(12)], height=0.68)
    for yi, k in zip(y, km):
        ax.text(k + km.max() * 0.015, yi, f"{de(k)} km", va="center", color=T["text"], fontsize=15, weight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([m[:3] for m in MONTHS], color=T["text"], fontsize=18, weight="bold")
    ax.set_xlim(0, km.max() * 1.22)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, folder, "03_monate.png")


# Bekannte Zuggattungen; unbekannte Kürzel erscheinen unverändert, leere als "Sonstige"
TYPE_LABEL = {"ICE": "ICE", "IC": "IC", "EC": "EuroCity", "ECE": "EuroCity Express", "EN": "EuroNight",
              "NJ": "Nightjet", "TGV": "TGV", "RE": "Regional-Express", "RB": "Regionalbahn", "S": "S-Bahn",
              "U": "U-Bahn", "STB": "Straßenbahn", "STR": "Straßenbahn", "RJ": "Railjet", "RJX": "Railjet",
              "BRB": "Bayerische Regiobahn"}
TYPE_SHORT = {"Bayerische Regiobahn": "Regiobahn BY"}  # für schmale Beschriftungen (Poster)


def type_counts(trips, n):
    return Counter(TYPE_LABEL.get(t["type"], t["type"]) or "Sonstige" for t in trips).most_common(n)


def label_bars(ax, rows, colors, height, fs_label, fs_val, unit=""):
    n = len(rows)
    y = np.arange(n)[::-1]
    vals = [v for _, v in rows]
    ax.barh(y, vals, color=colors, height=height)
    for yi, (nm, v) in zip(y, rows):
        ax.text(0, yi + height / 2 + 0.06, nm, color=T["text"], fontsize=fs_label, weight="bold", va="bottom")
        ax.text(v + max(vals) * 0.015, yi, f"{v}{unit}", color=T["text"], fontsize=fs_val, weight="bold", va="center")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_ylim(-0.6, n - 0.1)
    ax.axis("off")


def top_card(trips, size, folder):
    W, H = size
    routes = Counter(tuple(sorted([clean(t["from_name"]), clean(t["to_name"])])) for t in trips)
    top = [(shorten(f"{a} – {b}", 48), v) for (a, b), v in routes.most_common(6)]
    types = type_counts(trips, 6)
    fig = new_fig(size)
    header(fig, "Meine Lieblingsstrecken")
    avail = H - 3.0 - 0.8
    h1, h2 = avail * 0.56, avail * 0.30
    label_bars(axes_in(fig, 0.6, 3.0, W - 1.2, h1, facecolor=T["bg"]), top,
               [T["accent"]] + [T["bar"]] * 5, 0.38, 16, 18, "x")
    y2 = 3.0 + h1 + 0.5
    txt(fig, 0.6, y2, "Womit ich unterwegs war", fontsize=34, weight="bold")
    label_bars(axes_in(fig, 0.6, y2 + 1.0, W - 1.2, h2, facecolor=T["bg"]), types, [T["bar2"]] * 6, 0.34, 14, 15)
    save(fig, folder, "04_strecken.png")


# ---------- Länder ----------
def country_stats(trips):
    """Pro Land: Anzahl Fahrten, die das Land berühren, und gefahrene km (aus der Streckengeometrie, ca.).
    Namen (deutsch) und Länderkürzel für die Flaggen stammen aus den Natural-Earth-Daten."""
    if "countries" in RUN:
        return RUN["countries"]
    from shapely.geometry import Point, shape
    from shapely.prepared import prep

    pts = np.array([p for t in trips for p in trip_lines(t)])
    (lo0, la0), (lo1, la1) = pts.min(axis=0) - 1, pts.max(axis=0) + 1
    geoms = []
    for sr in shapefile.Reader(str(HERE / "data/ne_10m_admin_0_countries.shp")).shapeRecords():
        x0, y0, x1, y1 = sr.shape.bbox
        if x1 < lo0 or x0 > lo1 or y1 < la0 or y0 > la1:
            continue
        rec = sr.record
        code = rec["ISO_A2_EH"] if re.fullmatch(r"[A-Z]{2}", str(rec["ISO_A2_EH"])) else rec["ISO_A2"]
        geoms.append((rec["ADM0_A3"], rec["NAME_DE"] or rec["NAME"], code, prep(shape(sr.shape.__geo_interface__))))

    def where(lon, lat):
        pt = Point(lon, lat)
        return next((a for a, _, _, g in geoms if g.contains(pt)), None)

    info = {a: (n, c) for a, n, c, _ in geoms}
    count, km = Counter(), Counter()
    for t in trips:
        line = trip_lines(t)
        line = line[::4] + [line[-1]]
        seen = set()
        for a, b in zip(line, line[1:]):
            c = where((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if c:
                km[c] += line_km([a, b])
                seen.add(c)
        count.update(seen)
    RUN["countries"] = [(a, info[a][0], info[a][1], count[a], km[a]) for a in sorted(km, key=lambda c: -km[c])]
    return RUN["countries"]


FLAG_CACHE_DIR = HERE / "data" / "flags"


def flag_image(code):
    """Lädt Länderflagge als RGBA-Bild (aus lokalem Cache oder per Download von flagcdn.com)."""
    import urllib.request
    from PIL import Image
    import io

    if not re.fullmatch(r"[A-Z]{2}", str(code)):
        return None
    code = code.lower()
    cache_path = FLAG_CACHE_DIR / f"{code}.png"
    FLAG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        try:
            return Image.open(cache_path).convert("RGBA")
        except Exception:
            cache_path.unlink(missing_ok=True)

    # Download von flagcdn.com (320px Breite)
    url = f"https://flagcdn.com/w320/{code}.png"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = resp.read()
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        im.save(cache_path)
        return im
    except Exception:
        return None


def split_rows(rows, max_rows):
    """Regel: Passen nicht alle Länder auf die Grafik, werden die letzten zu '+ n weitere Länder' zusammengefasst."""
    if len(rows) <= max_rows:
        return rows, None
    shown, rest = rows[: max_rows - 1], rows[max_rows - 1 :]
    return shown, (len(rest), sum(r[4] for r in rest))


def country_card(trips, size, folder):
    from matplotlib.patches import FancyBboxPatch

    W, H = size
    rows = country_stats(trips)
    fig = new_fig(size)
    header(fig, "Meine Länder", sub=f"{len(rows)} {'Land' if len(rows) == 1 else 'Länder'} mit dem Zug bereist")
    cv = axes_in(fig, 0, 0, W, H)
    cv.set_xlim(0, W)
    cv.set_ylim(H, 0)
    cv.axis("off")
    top = 3.3
    shown, rest = split_rows(rows, int((H - top - 1.0) // 1.35))
    pitch = min(2.2, (H - top - 1.0) / max(len(shown) + (rest is not None), 1))
    for i, (_, name, code, n, km) in enumerate(shown):
        y = top + i * pitch
        flag = flag_image(code)
        if flag is not None:
            fw = 1.7
            fh = fw * flag.height / flag.width
            fig_ax = axes_in(fig, 0.6, y + (1.2 - fh) / 2, fw, fh)
            fig_ax.imshow(np.asarray(flag), interpolation="lanczos")
            fig_ax.axis("off")
        else:
            cv.add_patch(FancyBboxPatch((0.6, y), 1.7, 1.2, boxstyle="round,pad=0,rounding_size=0.22",
                                        fc=T["accent"] if i == 0 else T["bar"], ec="none"))
            cv.text(1.45, y + 0.6, code, color=T["bg"], fontsize=40, weight="bold", ha="center", va="center")
        cv.text(2.75, y + 0.02, name, color=T["text"], fontsize=36, weight="bold", va="top")
        cv.text(2.75, y + 0.78, f"{n} {'Fahrt' if n == 1 else 'Fahrten'}  ·  ca. {de(km)} km", color=T["muted"],
                fontsize=17, va="top")
    if rest:
        y = top + len(shown) * pitch
        cv.text(0.6, y + 0.3, f"+ {rest[0]} weitere Länder  ·  ca. {de(rest[1])} km", color=T["muted"], fontsize=24,
                va="top")
    txt(fig, 0.6, H - 0.7, "Kilometer aus der Streckengeometrie berechnet, daher nur ungefähr.",
        color=T["muted"], fontsize=11)
    save(fig, folder, "05_laender.png")


# ---------- A3-Poster ----------
def poster_a3(trips):
    """A3-Poster (Hochformat) als PDF im aktuellen Farbschema, dazu eine PNG-Vorschau."""
    global DPI
    old_dpi, DPI = DPI, 300
    try:
        _poster_a3(trips)
    finally:
        DPI = old_dpi


def _poster_a3(trips):
    from matplotlib.patches import Rectangle

    W, H = A3
    m, gap = 0.7, 0.3
    mt = map_trips(trips)
    s = stats(trips)
    fig = new_fig(A3)
    cv = axes_in(fig, 0, 0, W, H)
    cv.set_xlim(0, W)
    cv.set_ylim(H, 0)
    cv.axis("off")

    # Karte
    mh = 7.4
    ext = layout_extent("poster", (W, mh), mt)
    draw_map(fig, mt, ext, (0, 2.3, W, mh), "poster", font=13,
             keepouts=[(0, 0, W, 2.95), (m, 8.85, 3.0, 0.5)])
    edge_fade(fig, 0, 2.3, W, mh, fade=0.7)
    heat_legend(fig, m, 8.85, 3.0, h=0.12)

    # Kopf
    txt(fig, m, 0.65, KICKER, color=T["accent"], fontsize=26, weight="bold")
    txt(fig, m - 0.05, 1.0, str(RUN["year"]), fontsize=110, weight="bold")
    # txt(fig, W - m, 0.7, "Heatmap meiner Bahnstrecken", color=T["muted"], fontsize=15, ha="right")
    txt(fig, W - m, 1.1, f"{s['n']} Fahrten", fontsize=30, weight="bold", ha="right")
    txt(fig, W - m, 1.65, f"{de(s['km'])} km", fontsize=30, weight="bold", ha="right", color=T["accent"])

    # Kennzahlen
    longest = max(trips, key=lambda t: t["km_route"])
    route = f"{clean(longest['from_name'])} – {clean(longest['to_name'])}"
    st, _ = top_stations(trips, 1)
    top_station = st[0][0]
    kp = [
        (f"{s['hours']:.0f}", "Stunden im Zug"),
        (str(s["stations"]), "Bahnhöfe & Haltestellen"),
        (f"{longest['km_route']:.0f} km", "Längste Fahrt"),
        (f"{s['punct'] * 100:.0f} %", "Pünktlichkeit")
    ]
    gap_kpi = 0.25
    cw = (W - 2 * m - 3 * gap_kpi) / 4
    for i, (big, lab) in enumerate(kp):
        x = m + i * (cw + gap_kpi)
        txt(fig, x, 9.95, big, fontsize=40, weight="bold", color=T["accent"] if i == 0 else T["text"])
        txt(fig, x, 10.65, lab, fontsize=13, color=T["muted"])
    txt(fig, m + 2 * (cw + gap_kpi), 10.9, shorten(route, 26), fontsize=11, color=T["muted"])
    txt(fig, m + cw + gap_kpi, 10.9, shorten(f"Top-Bahnhof: {top_station}", 26), fontsize=11, color=T["muted"])
    # Erklärtext für Pünktlichkeit (4. Spalte)
    txt(fig, m + 3 * (cw + gap_kpi) + 0.97, 10.9, "unter 6 Minuten Verspätung", fontsize=11, color=T["muted"], ha="center")
    cv.plot([m, W - m], [11.2, 11.2], color=T["border"], lw=1)

    colw = (W - 2 * m - 2 * gap) / 3
    xs = [m + i * (colw + gap) for i in range(3)]
    y0 = 11.5

    def heading(x, y, title):
        cv.add_patch(Rectangle((x, y), 0.45, 0.06, color=T["accent"], lw=0))
        txt(fig, x, y + 0.14, title, fontsize=17, weight="bold")

    # Spalte 1: Monate
    heading(xs[0], y0, "Kilometer pro Monat")
    km, cnt = np.zeros(12), np.zeros(12, int)
    for t in trips:
        km[t["dt"].month - 1] += t["km_route"]
        cnt[t["dt"].month - 1] += 1
    pk = int(km.argmax())
    ax = axes_in(fig, xs[0], y0 + 0.65, colw, 3.0, facecolor=T["bg"])
    y = np.arange(12)[::-1]
    ax.barh(y, km, color=[T["bar_hi"] if i == pk else T["bar"] for i in range(12)], height=0.7)
    for yi, k in zip(y, km):
        ax.text(k + km.max() * 0.02, yi, de(k), va="center", color=T["text"], fontsize=11, weight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([mo[:3] for mo in MONTHS], color=T["text"], fontsize=11, weight="bold")
    ax.set_xlim(0, km.max() * 1.25)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Zusatz-Kennzahl unter dem Monatschart
    txt(fig, xs[0], y0 + 3.75, f"Ø {de(km.sum() / cnt.sum(), 1)} km pro Fahrt\nØ {de(km.sum() / 12, 1)} km pro Monat",
        fontsize=11, color=T["muted"])

    # Spalte 2: Pünktlichkeit und Zugarten
    heading(xs[1], y0, "Distanz zum Erdmittelpunkt\nund zurück")
    txt(fig, xs[1], y0 + 0.7, f"{de(s['km'] / 6371 / 2, 1)} x", fontsize=48, weight="bold", color=T["accent"])
    heading(xs[1], y0 + 1.85, "Womit ich unterwegs war")
    types = [(shorten(TYPE_SHORT.get(n, n), 18), v) for n, v in type_counts(trips, 6)]
    ax2 = axes_in(fig, xs[1] + 1.2, y0 + 2.4, colw - 1.2, 1.35, facecolor=T["bg"])
    y2 = np.arange(len(types))[::-1]
    ax2.barh(y2, [v for _, v in types], color=T["bar2"], height=0.64)
    for yi, (nm, v) in zip(y2, types):
        ax2.text(v + types[0][1] * 0.03, yi, str(v), va="center", color=T["text"], fontsize=11, weight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([n for n, _ in types], color=T["text"], fontsize=11, weight="bold")
    ax2.set_xlim(0, types[0][1] * 1.2)
    ax2.set_xticks([])
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    # Spalte 3: Länder
    heading(xs[2], y0, "Länder")
    shown, rest = split_rows(country_stats(trips), 5)
    for i, (_, name, code, n, kmc) in enumerate(shown):
        yy = y0 + 0.75 + i * 0.73
        flag = flag_image(code)
        if flag is not None:
            fw = 0.60  # etwas kleiner
            fh = fw * flag.height / flag.width
            # Weißer Rahmen hinter der Flagge
            pad = 0.025
            cv.add_patch(plt.Rectangle((xs[2] - pad, yy + (0.6 - fh) / 2 - pad),
                                       fw + 2 * pad, fh + 2 * pad,
                                       facecolor=T["muted"], edgecolor="none", zorder=4))
            fa = axes_in(fig, xs[2], yy + (0.6 - fh) / 2, fw, fh)
            fa.imshow(np.asarray(flag), interpolation="lanczos")
            fa.axis("off")
        txt(fig, xs[2] + 0.95, yy - 0.02, shorten(name, 22), fontsize=16, weight="bold")
        txt(fig, xs[2] + 0.95, yy + 0.3, f"{n} {'Fahrt' if n == 1 else 'Fahrten'} · ca. {de(kmc)} km",
            fontsize=11, color=T["muted"])
    if rest:
        yy = y0 + 0.75 + len(shown) * 0.73
        txt(fig, xs[2], yy + 0.1, f"+ {rest[0]} weitere Länder · ca. {de(rest[1])} km", fontsize=12, color=T["muted"])

    # Fußzeile (nutzt longest, route, st von oben)
    cv.plot([m, W - m], [15.95, 15.95], color=T["border"], lw=1)
    left = (f"Autor: Daniel Konrad  ·  Datenquelle: Travelynx, eigene Datenerhebung")
    right = (f"Ø Verspätung: {de(s['delay_h'] * 60 / s['n'], 1)} min/Fahrt  ·  {de(s['n'] / days_in_year(), 2)} Fahrten/Tag")
    txt(fig, m, 16.07, shorten(left, 80), fontsize=11, color=T["text"])
    txt(fig, W - m, 16.07, shorten(right, 80), fontsize=11, color=T["text"], ha="right")

    d = RUN["out"] / T["name"] / "poster"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "poster_A3.pdf", facecolor=T["bg"])
    fig.savefig(d / "poster_A3_vorschau.png", dpi=150, facecolor=T["bg"])
    plt.close(fig)
    print("geschrieben:", _shown(d / "poster_A3.pdf"))


# ---------- Ablauf ----------
def main():
    ap = argparse.ArgumentParser(description="Bahnjahr-Grafiken aus einem Fahrten-Export erzeugen.")
    ap.add_argument("themes", nargs="*", help=f"Farbvarianten ({' | '.join(THEMES)}), Standard: alle")
    ap.add_argument("--input", default=str(HERE / "fahrten.json"), help="Fahrten-Export (JSON)")
    ap.add_argument("--year", type=int, help="Jahr (Standard: jüngstes Jahr im Datensatz)")
    ap.add_argument("--out", default=str(HERE / "out"), help="Ausgabeordner")
    ap.add_argument("--config", help="Feintuning-Datei, oder 'none' (Standard: config.json, falls zum Datensatz passend)")
    ap.add_argument("--map-radius-km", type=float, help="Karten: Fahrten weiter als das vom Schwerpunkt auslassen")
    ap.add_argument("--timezone", default="Europe/Berlin", help="Zeitzone für Jahres- und Monatszuordnung")
    ap.add_argument("--poster-theme", action="append",
                     help=f"Farbvariante(n), für die das A3-Poster erzeugt wird (mehrfach angebbar), Standard: alle")
    args = ap.parse_args()

    themes = args.themes or list(THEMES)
    unknown = [t for t in themes if t not in THEMES]
    if unknown:
        raise SystemExit(f"Unbekannte Farbvariante: {', '.join(unknown)} (verfügbar: {', '.join(THEMES)})")
    poster_themes = args.poster_theme or list(THEMES)
    unknown_poster = [t for t in poster_themes if t not in THEMES]
    if unknown_poster:
        raise SystemExit(f"Unbekannte Poster-Farbvariante: {', '.join(unknown_poster)} (verfügbar: {', '.join(THEMES)})")
    RUN.update(tz=ZoneInfo(args.timezone), out=Path(args.out))
    year, trips = select_year(load_trips(args.input), args.year)
    RUN.update(year=year, cfg=load_config(args.config, trips))
    mark_off_map(trips, args.map_radius_km)
    print(f"{len(trips)} Fahrten im Jahr {year}")

    for name in themes:
        set_theme(name)
        heatmap_post(trips)
        heatmap_wide(trips)
        heatmap_story(trips)
        for size, folder in ((POST, "post"), (STORY, "story")):
            number_card(trips, size, folder)
            month_card(trips, size, folder)
            top_card(trips, size, folder)
            country_card(trips, size, folder)
        if name in poster_themes:
            poster_a3(trips)


if __name__ == "__main__":
    main()
