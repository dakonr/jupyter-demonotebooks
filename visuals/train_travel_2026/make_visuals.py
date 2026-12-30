"""Bahnjahr 2026: Social-Media-Grafiken aus fahrten.json.

Aufruf (aus diesem Ordner):
    .venv/bin/python make_visuals.py              # alle Farbvarianten
    .venv/bin/python make_visuals.py glut         # nur eine Variante (glut | neon | papier)

Ausgabe: out/<variante>/{post,story,wide}/*.png
    post  = 4:5   (2160x2700)  Instagram/LinkedIn Feed
    story = 9:16  (2160x3840)  Instagram/TikTok Story
    wide  = 16:9  (3840x2160)  Querformat, Heatmap mit Paris und Wien

Fahrten in Estland werden nur in Karten weggelassen, die Statistiken zählen alle Fahrten.
"""
import json
import math
import re
import sys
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
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).parent
OUT = HERE / "out"
TZ = ZoneInfo("Europe/Berlin")
DPI = 200
POST, STORY, WIDE = (10.8, 13.5), (10.8, 19.2), (19.2, 10.8)  # Zoll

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
    # dunkel, kühl: Indigo -> Blau -> Cyan -> Weiß (wirkt wie Nachtkarte)
    "neon": dict(bg="#070b14", land="#0f1626", border="#25314d", text="#eef6ff", muted="#7f90b0",
                 accent="#3df5d0", bar="#2f7bff", bar_hi="#3df5d0", bar2="#6a4cff",
                 heat=["#1a1060", "#2a3fd0", "#1e90ff", "#22d3ee", "#7dfbe0", "#f0fffd"]),
    # hell, Papier-Look: Gelb -> Orange -> Rot -> Dunkelviolett
    "papier": dict(bg="#f6f1e7", land="#ebe4d4", border="#cdc3ab", text="#1c2233", muted="#7a7466",
                   accent="#d9381e", bar="#e0572f", bar_hi="#8a1538", bar2="#5a2a7a",
                   heat=["#f9d27a", "#f2993f", "#dc4a26", "#a31d3d", "#4a0f4f"]),
}
T = {}  # aktive Farbvariante, siehe set_theme()


def set_theme(name):
    T.clear()
    T.update(THEMES[name])
    T["cmap"] = LinearSegmentedColormap.from_list(name, T["heat"])
    T["name"] = name


# ---------- Daten ----------
def in_estonia(lat, lon):
    return 57.4 < lat < 59.8 and 21.5 < lon < 28.3


def load():
    trips = json.loads((HERE / "fahrten.json").read_text())
    for t in trips:
        t["dt"] = datetime.fromtimestamp(t["checkin_ts"], TZ)
        t["estonia"] = in_estonia(*t["from_latlon"]) or in_estonia(*t["to_latlon"])
    return trips


def _near(pts, ll, lo=0, hi=None):
    hi = len(pts) if hi is None else hi
    la, lon = ll
    return min(range(lo, hi), key=lambda k: (pts[k][0] - lon) ** 2 + (pts[k][1] - la) ** 2)


def trip_lines(t):
    """(lon, lat)-Punkte genau der gefahrenen Teilstrecke.

    Die Polyline in der Datei umfasst oft den ganzen Zuglauf (z.B. bis Brüssel oder Budapest),
    deshalb wird sie auf den Abschnitt zwischen Einstieg und Ausstieg gekürzt.
    """
    pl = t["polyline"]
    if pl:
        i = next((k for k, p in enumerate(pl) if len(p) > 2 and p[2] == t["from_eva"]), None)
        if i is None:
            i = _near(pl, t["from_latlon"])
        j = next((k for k in range(i, len(pl)) if len(pl[k]) > 2 and pl[k][2] == t["to_eva"]), None)
        if j is None:
            j = _near(pl, t["to_latlon"], lo=i)
        return [(p[0], p[1]) for p in pl[i : j + 1]]
    stops = t["route"][t["route_dep_index"] : t["route_arr_index"] + 1]
    pts = [(s[2]["lon"], s[2]["lat"]) for s in stops if "lat" in s[2]]
    return pts or [t["from_latlon"][::-1], t["to_latlon"][::-1]]


def line_km(pts):
    return sum(math.hypot((b[0] - a[0]) * math.cos(math.radians(a[1])), b[1] - a[1]) * 111.2
               for a, b in zip(pts, pts[1:]))


def clean(name):
    name = re.sub(r"\s+Gl\.[\d\-]+.*$", "", name)
    name = name.replace("Frankfurt(Main)Hbf", "Frankfurt Hbf")
    name = re.sub(r"\((Oberfr|Main|Westf)\)", "", name)
    return name.strip()


def de(x, dec=0):
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def stats(trips):
    km = sum(t["km_route"] for t in trips)
    secs = sum((t["rt_duration"] or t["sched_duration"] or 0) for t in trips)
    stations = {t["from_eva"] for t in trips} | {t["to_eva"] for t in trips}
    delay = [(t["delay_arr"] or 0) for t in trips]  # Sekunden
    return dict(km=km, hours=secs / 3600, n=len(trips), stations=len(stations),
                punct=sum(d < 360 for d in delay) / len(delay),
                delay_h=sum(d for d in delay if d > 0) / 3600)


def top_stations(trips, n=8):
    c, pos = Counter(), {}
    for t in trips:
        for key, ll in (("from_name", "from_latlon"), ("to_name", "to_latlon")):
            nm = clean(t[key])
            c[nm] += 1
            pos[nm] = t[ll]
    return [(nm, k, pos[nm]) for nm, k in c.most_common(n)], pos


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
    txt(fig, 0.6, 0.55, "MEIN BAHNJAHR", color=T["accent"], fontsize=22, weight="bold")
    txt(fig, 0.6, 1.0, title, fontsize=size, weight="bold")
    if sub:
        txt(fig, 0.6, 1.0 + size / 72 * 1.15 + 0.15, sub, color=T["muted"], fontsize=16)


def save(fig, folder, name):
    d = OUT / T["name"] / folder
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name, dpi=DPI, facecolor=T["bg"])
    plt.close(fig)
    print("geschrieben:", (d / name).relative_to(HERE))


# ---------- Karte ----------
def extent_for(size, lat_range, left=None, center=None):
    w, h = size
    lat0, lat1 = lat_range
    span = (lat1 - lat0) * (w / h) / math.cos(math.radians((lat0 + lat1) / 2))
    lon0 = left if left is not None else center - span / 2
    return (lon0, lon0 + span, lat0, lat1)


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


OFFS = {"Würzburg": (-0.12, -0.12, "right"), "Bamberg": (0.14, 0.14, "left"), "Forchheim": (0.14, -0.06, "left"),
        "Nürnberg": (0.14, -0.22, "left"), "Wien": (-0.15, 0.12, "right"), "Köln": (-0.15, 0.1, "right"),
        "Berlin": (0.15, 0.1, "left"), "Paris": (0.15, 0.1, "left"), "Hannover": (0.15, 0.1, "left")}


def draw_map(fig, trips, extent, rect, labels, font=15, extra=()):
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
    top, pos = top_stations(trips, labels)
    names = [nm for nm, _, _ in top] + [n for n in extra if n in pos]
    for nm in dict.fromkeys(names):
        la, lo = pos[nm]
        if not (lon0 < lo < lon1 and lat0 < la < lat1):
            continue
        px = proj_x(lo, extent)
        ax.plot(px, la, "o", ms=6, mfc="white", mec=T["bg"], mew=1.5, zorder=5)
        short = nm.replace(" Hbf", "").replace(" Est", "")
        dx, dy, ha = OFFS.get(short, (0.12, 0.07, "left"))
        ax.text(px + dx, la + dy, short, color=T["text"], fontsize=font, weight="bold", ha=ha, zorder=6,
                path_effects=[pe.withStroke(linewidth=4, foreground=T["bg"])])
    return ax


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
def heatmap_post(trips):
    """4:5, Ausschnitt Deutschland (ohne Paris/Wien)."""
    mt = [t for t in trips if not t["estonia"]]
    s = stats(trips)
    fig = new_fig(POST)
    W, H = POST
    ext = extent_for((W, H * 0.84), (47.2, 54.5), center=9.6)
    draw_map(fig, mt, ext, (0, H * 0.16, W, H * 0.84), 7)
    txt(fig, 0.6, 0.55, "MEIN BAHNJAHR", color=T["accent"], fontsize=22, weight="bold")
    txt(fig, 0.6, 1.0, "2026", fontsize=66, weight="bold")
    txt(fig, W - 0.6, 0.55, f"{s['n']} Fahrten", fontsize=24, weight="bold", ha="right")
    txt(fig, W - 0.6, 1.0, f"{de(s['km'])} km", fontsize=24, weight="bold", ha="right")
    txt(fig, W - 0.6, 1.6, "Heatmap meiner häufigsten Strecken", color=T["muted"], fontsize=13, ha="right")
    save(fig, "post", "01_heatmap_deutschland.png")


EXTRA = ("Paris Est", "Wien Hbf", "Berlin Hbf", "Hannover Hbf", "Köln Hbf")


def heatmap_wide(trips):
    """16:9 mit Paris und Wien, Textspalte rechts."""
    mt = [t for t in trips if not t["estonia"]]
    s = stats(trips)
    W, H = WIDE
    fig = new_fig(WIDE)
    ext = extent_for(WIDE, (47.0, 54.5), left=1.7)
    draw_map(fig, mt, ext, (0, 0, W, H), 7, font=17, extra=EXTRA)
    # Verlauf, damit die Textspalte lesbar bleibt
    fade = np.zeros((2, 256, 4))
    fade[..., :3] = to_rgb(T["bg"])
    fade[..., 3] = np.clip((np.linspace(0, 1, 256) - 0.08) / 0.3, 0, 1)[None, :] * 0.96
    axf = axes_in(fig, 12.6, 0, W - 12.6, H)
    axf.imshow(fade, aspect="auto", extent=(0, 1, 0, 1))
    axf.axis("off")

    x = 14.0
    txt(fig, x, 0.7, "MEIN BAHNJAHR", color=T["accent"], fontsize=26, weight="bold")
    txt(fig, x, 1.15, "2026", fontsize=100, weight="bold")
    items = [(de(s["km"]), "Kilometer"), (str(s["n"]), "Fahrten"),
             (de(s["hours"]), "Stunden im Zug"), (str(s["stations"]), "Bahnhöfe & Haltestellen")]
    y = 3.35
    for i, (big, lab) in enumerate(items):
        txt(fig, x, y, big, fontsize=46, weight="bold", color=T["accent"] if i == 0 else T["text"])
        txt(fig, x, y + 0.82, lab, fontsize=17, color=T["muted"])
        y += 1.55
    heat_legend(fig, x, 9.55, 4.6)
    save(fig, "wide", "01_heatmap_europa.png")


def heatmap_story(trips):
    """9:16, Karte mit Paris und Wien in der Mitte."""
    mt = [t for t in trips if not t["estonia"]]
    s = stats(trips)
    W, H = STORY
    fig = new_fig(STORY)
    mh = 9.6
    ext = extent_for((W, mh), (46.4, 55.0), center=9.4)
    draw_map(fig, mt, ext, (0, 3.0, W, mh), 7, font=15, extra=EXTRA)
    edge_fade(fig, 0, 3.0, W, mh)
    header(fig, "2026", size=80, sub="Heatmap meiner häufigsten Strecken")
    items = [(de(s["km"]), "Kilometer"), (str(s["n"]), "Fahrten"), (de(s["hours"]), "Stunden im Zug")]
    for i, (big, lab) in enumerate(items):
        cx = W * (i + 0.5) / 3
        txt(fig, cx, 13.3, big, fontsize=40, weight="bold", ha="center", color=T["accent"] if i == 0 else T["text"])
        txt(fig, cx, 14.1, lab, fontsize=15, color=T["muted"], ha="center")
    heat_legend(fig, 2.2, 15.6, W - 4.4)
    save(fig, "story", "01_heatmap_europa.png")


# ---------- Karten mit Zahlen und Diagrammen ----------
def number_card(trips, size, folder):
    W, H = size
    s = stats(trips)
    longest = max(trips, key=lambda t: t["km_route"])
    fig = new_fig(size)
    header(fig, "2026 in Zahlen")
    items = [
        (de(s["km"]), "Kilometer", f"das sind {de(s['km'] / 40075, 2)}x um die Erde"),
        (f"{s['hours']:.0f}", "Stunden im Zug", f"ca. {de(s['hours'] / 24, 1)} volle Tage"),
        (f"{s['n']}", "Fahrten", f"im Schnitt {de(s['n'] / 365, 1)} pro Tag"),
        (f"{s['stations']}", "verschiedene Bahnhöfe und Haltestellen", ""),
        (f"{longest['km_route']:.0f} km", "längste Fahrt", f"{clean(longest['from_name'])} – {clean(longest['to_name'])}"),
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
           sub=f"Spitzenmonat: {MONTHS[pk]} mit {de(km[pk])} km in {cnt[pk]} Fahrten")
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


TYPE_LABEL = {"ICE": "ICE", "RE": "Regional-Express", "S": "S-Bahn", "RJ": "Railjet", "RJX": "Railjet",
              "U": "U-Bahn", "STB": "Straßenbahn", "STR": "Straßenbahn", "RB": "Regionalbahn", "IC": "IC",
              "BRB": "Bayerische Regiobahn"}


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
    top = [(f"{a} – {b}", v) for (a, b), v in routes.most_common(6)]
    types = Counter(TYPE_LABEL.get(t["type"], "Sonstige") for t in trips).most_common(6)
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


COUNTRY = {"DEU": ("Deutschland", "DE"), "AUT": ("Österreich", "AT"), "FRA": ("Frankreich", "FR"),
           "NLD": ("Niederlande", "NL"), "EST": ("Estland", "EE"), "CHE": ("Schweiz", "CH"),
           "BEL": ("Belgien", "BE"), "CZE": ("Tschechien", "CZ"), "POL": ("Polen", "PL"),
           "DNK": ("Dänemark", "DK"), "LUX": ("Luxemburg", "LU"), "ITA": ("Italien", "IT"),
           "HUN": ("Ungarn", "HU"), "SVK": ("Slowakei", "SK"), "LTU": ("Litauen", "LT"), "LVA": ("Lettland", "LV")}


def country_stats(trips):
    """Pro Land: Anzahl Fahrten, die das Land berühren, und gefahrene km (aus der Streckengeometrie, ca.)."""
    from shapely.geometry import Point, shape
    from shapely.prepared import prep

    geoms = []
    for sr in shapefile.Reader(str(HERE / "data/ne_10m_admin_0_countries.shp")).shapeRecords():
        x0, y0, x1, y1 = sr.shape.bbox
        if x1 < -12 or x0 > 35 or y1 < 35 or y0 > 72:
            continue
        geoms.append((sr.record["ADM0_A3"], sr.record["NAME"], prep(shape(sr.shape.__geo_interface__))))

    def where(lon, lat):
        pt = Point(lon, lat)
        return next((a for a, _, g in geoms if g.contains(pt)), None)

    names = {a: n for a, n, _ in geoms}
    count, km = Counter(), Counter()
    for t in trips:
        pts = trip_lines(t)
        pts = pts[::4] + [pts[-1]]
        seen = set()
        for a, b in zip(pts, pts[1:]):
            c = where((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if c:
                km[c] += line_km([a, b])
                seen.add(c)
        count.update(seen)
    return [(a, names[a], count[a], km[a]) for a in sorted(km, key=lambda c: -km[c])]


EMOJI_FONT = "/System/Library/Fonts/Apple Color Emoji.ttc"


def flag_image(code):
    """Flaggen-Emoji (Apple Color Emoji) als zugeschnittenes RGBA-Bild, oder None ohne Emoji-Schrift."""
    from PIL import ImageFont

    try:
        font = ImageFont.truetype(EMOJI_FONT, 160)  # Bitmap-Schrift, nur diese Größe verfügbar
    except OSError:
        return None
    sym = "".join(chr(0x1F1E6 + ord(c) - 65) for c in code)
    im = Image.new("RGBA", (320, 200), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((0, 0), sym, font=font, embedded_color=True)
    return im.crop(im.getbbox())


def country_card(trips, size, folder):
    from matplotlib.patches import FancyBboxPatch

    W, H = size
    rows = country_stats(trips)
    fig = new_fig(size)
    header(fig, "Meine Länder", sub=f"{len(rows)} Länder mit dem Zug bereist")
    cv = axes_in(fig, 0, 0, W, H)
    cv.set_xlim(0, W)
    cv.set_ylim(H, 0)
    cv.axis("off")
    top = 3.3
    pitch = min(2.2, (H - top - 1.0) / max(len(rows), 1))
    for i, (a3, en, n, km) in enumerate(rows):
        de_name, code = COUNTRY.get(a3, (en, a3[:2]))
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
        cv.text(2.75, y + 0.02, de_name, color=T["text"], fontsize=36, weight="bold", va="top")
        km_txt = f"{de(km)} km" if km >= 10 else f"{de(km)} km"
        cv.text(2.75, y + 0.78, f"{n} {'Fahrt' if n == 1 else 'Fahrten'}  ·  ca. {km_txt}", color=T["muted"],
                fontsize=17, va="top")
    txt(fig, 0.6, H - 0.7, "Kilometer aus der Streckengeometrie berechnet, daher nur ungefähr.",
        color=T["muted"], fontsize=11)
    save(fig, folder, "05_laender.png")


A3 = (297 / 25.4, 420 / 25.4)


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
    mt = [t for t in trips if not t["estonia"]]
    s = stats(trips)
    fig = new_fig(A3)
    cv = axes_in(fig, 0, 0, W, H)
    cv.set_xlim(0, W)
    cv.set_ylim(H, 0)
    cv.axis("off")

    # Karte
    mh = 7.4
    ext = extent_for((W, mh), (47.3, 54.4), center=9.4)
    draw_map(fig, mt, ext, (0, 2.3, W, mh), 7, font=13, extra=EXTRA)
    edge_fade(fig, 0, 2.3, W, mh, fade=1.1)
    heat_legend(fig, m, 8.85, 3.0, h=0.12)

    # Kopf
    txt(fig, m, 0.65, "MEIN BAHNJAHR", color=T["accent"], fontsize=26, weight="bold")
    txt(fig, m - 0.05, 1.0, "2026", fontsize=110, weight="bold")
    txt(fig, W - m, 0.7, "Heatmap meiner Bahnstrecken", color=T["muted"], fontsize=15, ha="right")
    txt(fig, W - m, 1.1, f"{s['n']} Fahrten", fontsize=30, weight="bold", ha="right")
    txt(fig, W - m, 1.65, f"{de(s['km'])} km", fontsize=30, weight="bold", ha="right", color=T["accent"])

    # Kennzahlen
    kp = [(de(s["km"]), "Kilometer"), (f"{s['hours']:.0f}", "Stunden im Zug"), (str(s["n"]), "Fahrten"),
          (str(s["stations"]), "Bahnhöfe & Haltestellen")]
    cw = (W - 2 * m) / 4
    for i, (big, lab) in enumerate(kp):
        x = m + i * cw
        txt(fig, x, 9.95, big, fontsize=40, weight="bold", color=T["accent"] if i == 0 else T["text"])
        txt(fig, x, 10.65, lab, fontsize=13, color=T["muted"])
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
        ax.text(k + km.max() * 0.02, yi, de(k), va="center", color=T["text"], fontsize=10, weight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([mo[:3] for mo in MONTHS], color=T["text"], fontsize=11, weight="bold")
    ax.set_xlim(0, km.max() * 1.25)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    txt(fig, xs[0], y0 + 3.75, f"Spitzenmonat {MONTHS[pk]}: {de(km[pk])} km in {cnt[pk]} Fahrten",
        fontsize=10.5, color=T["muted"])

    # Spalte 2: Strecken und Zugarten
    heading(xs[1], y0, "Lieblingsstrecken")
    routes = Counter(tuple(sorted([clean(t["from_name"]), clean(t["to_name"])])) for t in trips)
    top = [(f"{a} – {b}", v) for (a, b), v in routes.most_common(5)]
    label_bars(axes_in(fig, xs[1], y0 + 0.65, colw, 1.9, facecolor=T["bg"]), top,
               [T["accent"]] + [T["bar"]] * 4, 0.36, 11, 12, "x")
    heading(xs[1], y0 + 2.75, "Womit ich unterwegs war")
    types = Counter(TYPE_LABEL.get(t["type"], "Sonstige") for t in trips).most_common(4)
    types = [("Regiobahn BY" if n.startswith("Bayerische") else n, v) for n, v in types]
    ax2 = axes_in(fig, xs[1] + 1.15, y0 + 3.4, colw - 1.15, 0.95, facecolor=T["bg"])
    y2 = np.arange(len(types))[::-1]
    ax2.barh(y2, [v for _, v in types], color=T["bar2"], height=0.62)
    for yi, (nm, v) in zip(y2, types):
        ax2.text(v + types[0][1] * 0.03, yi, str(v), va="center", color=T["text"], fontsize=11, weight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([n for n, _ in types], color=T["text"], fontsize=10.5, weight="bold")
    ax2.set_xlim(0, types[0][1] * 1.2)
    ax2.set_xticks([])
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    # Spalte 3: Länder und Pünktlichkeit
    heading(xs[2], y0, "Länder")
    rows = country_stats(trips)
    for i, (a3, en, n, kmc) in enumerate(rows):
        de_name, code = COUNTRY.get(a3, (en, a3[:2]))
        yy = y0 + 0.7 + i * 0.47
        flag = flag_image(code)
        if flag is not None:
            fw = 0.5
            fh = fw * flag.height / flag.width
            fa = axes_in(fig, xs[2], yy + (0.42 - fh) / 2, fw, fh)
            fa.imshow(np.asarray(flag), interpolation="lanczos")
            fa.axis("off")
        txt(fig, xs[2] + 0.75, yy - 0.04, de_name, fontsize=14, weight="bold")
        txt(fig, xs[2] + 0.75, yy + 0.24, f"{n} {'Fahrt' if n == 1 else 'Fahrten'} · ca. {de(kmc)} km",
            fontsize=10, color=T["muted"])
    heading(xs[2], y0 + 3.2, "Pünktlichkeit")
    txt(fig, xs[2], y0 + 3.7, f"{s['punct'] * 100:.0f} %", fontsize=36, weight="bold", color=T["accent"])
    txt(fig, xs[2] + 1.45, y0 + 3.82, "pünktlich angekommen\n(unter 6 min Verspätung)",
        fontsize=10, color=T["muted"], linespacing=1.4)

    # Fußzeile
    longest = max(trips, key=lambda t: t["km_route"])
    st, _ = top_stations(trips, 1)
    cv.plot([m, W - m], [15.95, 15.95], color=T["border"], lw=1)
    foot = (f"Längste Fahrt {clean(longest['from_name'])} – {clean(longest['to_name'])} ({longest['km_route']:.0f} km)"
            f"  ·  {de(s['km'] / 40075, 2)}x um die Erde  ·  Top-Bahnhof {st[0][0]} ({st[0][1]} Ein-/Ausstiege)"
            f"  ·  {de(s['delay_h'])} h Verspätung")
    txt(fig, W / 2, 16.07, foot, fontsize=10.5, color=T["muted"], ha="center")

    d = OUT / T["name"] / "poster"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "poster_A3.pdf", facecolor=T["bg"])
    fig.savefig(d / "poster_A3_vorschau.png", dpi=150, facecolor=T["bg"])
    plt.close(fig)
    print("geschrieben:", (d / "poster_A3.pdf").relative_to(HERE))


def main(themes):
    trips = load()
    assert all(t["dt"].year == 2026 for t in trips), "fahrten.json enthält Fahrten außerhalb 2026"
    # Plausibilitätscheck: gekürzte Polyline vs. km_route
    bad = [t for t in trips if t["polyline"] and abs(line_km(trip_lines(t)) / max(t["km_route"], 0.1) - 1) > 0.3
           and t["km_route"] > 5]
    print(f"Polyline-Länge weicht >30 % von km_route ab: {len(bad)} von {len(trips)}")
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
        if name == "glut":
            poster_a3(trips)


if __name__ == "__main__":
    main(sys.argv[1:] or list(THEMES))
