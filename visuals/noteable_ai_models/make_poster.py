#!/usr/bin/env python3
"""
A1-landscape poster: "Die Rechenleistung, die KI groß machte"

Reads the Our World in Data / Epoch AI CSV next to this script and writes:

    poster/poster_a1_landscape.pdf   (vector, print master)
    poster/poster_a1_landscape.png   (raster preview)
    poster/panels/01_frontier.{pdf,png}
    poster/panels/02_top15.{pdf,png}
    poster/panels/03_verteilung.{pdf,png}
    poster/panels/04_transparenz.{pdf,png}

Run:
    python make_poster.py                 # poster + panels
    python make_poster.py --only poster   # only the composed poster
    python make_poster.py --dpi 300       # larger PNG preview

Only matplotlib, pandas and numpy are required.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.transforms import Bbox

# ---------------------------------------------------------------------------
# Canvas & style
# ---------------------------------------------------------------------------

MM_PER_INCH = 25.4
A1_LANDSCAPE_MM = (841.0, 594.0)
W = A1_LANDSCAPE_MM[0] / MM_PER_INCH  # 33.11 in
H = A1_LANDSCAPE_MM[1] / MM_PER_INCH  # 23.39 in

# High-contrast "signal" palette on a deeper mist-blue ground. Figure/ground
# separation comes first: the paper is dark enough for white cards to lift
# clearly, card rules and gridlines are visible, and all text colours are
# darkened so small labels stay legible. The categorical colours are saturated
# and spread apart in lightness AND hue: REPORTED (signal orange) vs
# ESTIMATED (cobalt blue) is the strongest colourblind-safe axis (verified by
# deuteranopia/protanopia/tritanopia simulation) and is reinforced by filled
# vs hollow shapes. Contrast ratios are vs CARD (white).
PAPER = "#DFEAF6"  # mist blue — deeper ground so white cards pop (1.22:1 vs CARD)
CARD = "#FFFFFF"
INK = "#0A2540"  # near-black navy — 15.5:1
INK_SOFT = "#2E4A67"  # 9.2:1
MUTED = "#4B6076"  # 6.5:1 on CARD, 5.3:1 on PAPER
RULE = "#8FA9C4"  # card edges — clearly visible against paper and card
GRID = "#B9CFE6"
REPORTED = "#B34700"  # signal orange — 5.5:1; "reported", filled
REPORTED_SOFT = "#FFD9B3"  # decorative tint only
TREND = "#00705A"  # emerald — 6.1:1; dashed trend line
HIGHLIGHT = "#C2185B"  # magenta — 5.9:1; own-estimate (GPU-years) stat only
ESTIMATED = "#0057D9"  # cobalt blue — 6.2:1; "estimated", hollow rings
ESTIMATED_LIGHT = "#7FA9DC"  # unit-chart fill (516 estimated squares)

FONT = "Helvetica Neue"

plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 12,
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": PAPER,
        "figure.facecolor": PAPER,
    }
)

DATA_FILE = Path(__file__).resolve().parent / "computation-used-to-train-notable-ai-models.csv"
OUT_DIR = Path(__file__).resolve().parent / "poster"
PANEL_DIR = OUT_DIR / "panels"

# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------


def fmt_de(value: float, decimals: int = 1) -> str:
    """German number formatting: 1234.5 -> '1.234,5'."""
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "\u00a0").replace(".", ",").replace("\u00a0", ".")


def sci(value: float, decimals: int = 1) -> str:
    """Mathtext scientific notation with German decimal comma."""
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10**exponent
    m = f"{mantissa:.{decimals}f}".replace(".", "{,}")
    return rf"${m}\times10^{{{exponent}}}$"


def log_tick(value: float, _pos: int | None = None) -> str:
    if value <= 0:
        return ""
    exponent = int(round(np.log10(value)))
    if not np.isclose(value, float(10**exponent)):
        return ""
    return rf"$10^{{{exponent}}}$"


def wrap(text: str, width_in: float, fontsize: float, factor: float = 0.52) -> str:
    """Conservative character-based wrapping for Helvetica-like fonts."""
    chars = max(18, int(width_in / (factor * fontsize / 72.0)))
    return textwrap.fill(text, width=chars)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class Context:
    df: pd.DataFrame
    records: pd.DataFrame
    slope: float
    intercept: float
    r2: float
    doubling_months: float
    doubling_range: tuple[float, float]
    decade_stats: dict[int, dict[str, float]]
    reporting_bins: list[dict[str, object]]
    data_end: pd.Timestamp
    downloaded: str


def load_data(path: Path) -> Context:
    df = pd.read_csv(path, parse_dates=["Day"])
    df = df.rename(columns={"Training computation": "compute"})
    df["compute"] = pd.to_numeric(df["compute"], errors="coerce")
    df = df.dropna(subset=["Day", "compute"]).copy()
    df["reported"] = df["Source of training compute"].str.startswith("Reported")
    df["year"] = df["Day"].dt.year
    # Numeric decimal year: the frontier axes use plain year numbers (1947..2029),
    # not matplotlib date numbers, so plotting ``Day`` directly would be off-scale.
    df["x"] = df["year"] + df["Day"].dt.dayofyear / 366.0
    df["decade"] = (df["year"] // 10) * 10
    df = df.sort_values("Day").reset_index(drop=True)

    df["frontier"] = df["compute"].cummax()
    previous = df["compute"].cummax().shift(1).fillna(-np.inf)
    records = df[df["compute"] > previous].copy()

    # Frontier growth rate.
    #
    # The headline fit uses a UNIFORM MONTHLY GRID of the frontier rather than
    # the raw rows: fitting the cummax across all rows would weight the slope by
    # publication density instead of by time, and inflates R² because a
    # monotone step function is trivially "explained". The grid fit is the
    # defensible estimator; the three alternatives below are kept as a
    # robustness check and the resulting range is printed on the poster.
    start = pd.Timestamp("2010-01-01")
    data_end = df["Day"].max()

    def loglin(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
        s, b = np.polyfit(x, y, 1)
        r2_ = 1 - ((y - (s * x + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return float(s), float(b), float(r2_)

    grid = pd.date_range(start, data_end, freq="MS")
    grid_values = np.array([df.loc[df["Day"] <= g, "compute"].max() for g in grid])
    x_grid = (grid - start).days.to_numpy() / 365.25
    slope, intercept, r2 = loglin(x_grid, np.log10(grid_values))
    doubling_months = 12 * np.log10(2) / slope

    variants = [doubling_months]
    modern = df[df["Day"] >= start]
    x_rows = (modern["Day"] - start).dt.days.to_numpy() / 365.25
    variants.append(12 * np.log10(2) / loglin(x_rows, np.log10(modern["frontier"].to_numpy()))[0])
    rec = records[records["Day"] >= start]
    x_rec = (rec["Day"] - start).dt.days.to_numpy() / 365.25
    variants.append(12 * np.log10(2) / loglin(x_rec, np.log10(rec["compute"].to_numpy()))[0])
    p90 = modern.groupby(modern["Day"].dt.year)["compute"].quantile(0.90)
    x_p90 = p90.index.to_numpy(dtype=float) - 2010.0
    variants.append(12 * np.log10(2) / loglin(x_p90, np.log10(p90.to_numpy()))[0])
    doubling_range = (min(variants), max(variants))

    decade_stats: dict[int, dict[str, float]] = {}
    for decade in range(1950, 2030, 10):
        g = df[df["decade"] == decade]
        if g.empty:
            continue
        decade_stats[decade] = {
            "n": len(g),
            "p10": g["compute"].quantile(0.10),
            "p25": g["compute"].quantile(0.25),
            "median": g["compute"].median(),
            "p75": g["compute"].quantile(0.75),
            "p90": g["compute"].quantile(0.90),
        }

    bin_specs = [
        ("bis 2014", df["Day"] < pd.Timestamp("2015-01-01")),
        ("2015–19", (df["Day"] >= "2015-01-01") & (df["Day"] < "2020-01-01")),
        ("2020–24", (df["Day"] >= "2020-01-01") & (df["Day"] < "2025-01-01")),
        ("2025–26", df["Day"] >= pd.Timestamp("2025-01-01")),
    ]
    reporting_bins: list[dict[str, object]] = []
    for label, mask in bin_specs:
        g = df[mask]
        n = len(g)
        reported = int(g["reported"].sum())
        reporting_bins.append(
            {
                "label": label,
                "n": n,
                "reported": reported,
                "pct": 100.0 * reported / n if n else 0.0,
            }
        )

    meta_path = path.parent / f"{path.stem}.metadata.json"
    downloaded = ""
    if meta_path.exists():
        downloaded = json.loads(meta_path.read_text()).get("dateDownloaded", "")

    return Context(
        df=df,
        records=records,
        slope=float(slope),
        intercept=float(intercept),
        r2=float(r2),
        doubling_months=float(doubling_months),
        doubling_range=doubling_range,
        decade_stats=decade_stats,
        reporting_bins=reporting_bins,
        data_end=data_end,
        downloaded=downloaded,
    )


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def new_figure(width_in: float = W, height_in: float = H) -> plt.Figure:
    fig = plt.figure(figsize=(width_in, height_in), facecolor=PAPER)
    return fig


def add_card(fig: plt.Figure, rect: tuple[float, float, float, float]) -> None:
    """Draw a subtle paper card and a short ochre rule at its top edge."""
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    x, y, w, h = rect
    fig.patches.append(
        Rectangle(
            (x / fw, y / fh),
            w / fw,
            h / fh,
            transform=fig.transFigure,
            facecolor=CARD,
            edgecolor=RULE,
            linewidth=0.6,
            zorder=-100,
        )
    )
    fig.add_artist(
        Line2D(
            [x / fw, (x + min(1.35, 0.22 * w)) / fw],
            [(y + h) / fh, (y + h) / fh],
            transform=fig.transFigure,
            color=REPORTED,
            linewidth=2.6,
            solid_capstyle="butt",
            zorder=-90,
        )
    )


def axes_from_card(
    fig: plt.Figure,
    card: tuple[float, float, float, float],
    *,
    left: float,
    right: float,
    bottom: float,
    top: float,
) -> plt.Axes:
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    x, y, w, h = card
    return fig.add_axes(
        [
            (x + left) / fw,
            (y + bottom) / fh,
            (w - left - right) / fw,
            (h - bottom - top) / fh,
        ]
    )


def estimate_text_width(text: str, fontsize: float, factor: float = 0.56) -> float:
    longest = max(text.split("\n"), key=len)
    return len(longest) * factor * fontsize / 72.0


def fit_fontsize(text: str, width_in: float, size: float, floor: float = 10.0) -> float:
    while estimate_text_width(text, size) > width_in and size > floor:
        size -= 0.5
    return size


def draw_panel_header(
    fig: plt.Figure,
    card: tuple[float, float, float, float],
    kicker: str,
    title: str,
    subtitle: str,
    *,
    title_size: float = 24.0,
    subtitle_size: float = 11.5,
) -> float:
    """Draw kicker/title/subtitle at the top of a card. Returns subtitle bottom (inches)."""
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    x, y, w, h = card
    top = y + h

    title_size = fit_fontsize(title, w * 0.98, title_size, floor=15.0)
    subtitle_size = min(subtitle_size, fit_fontsize(subtitle, w * 0.98, subtitle_size, floor=8.0))

    fig.text(
        x / fw,
        (top - 0.10) / fh,
        kicker,
        va="top",
        ha="left",
        fontsize=11.0,
        color=REPORTED,
        fontweight="bold",
    )
    fig.text(
        x / fw,
        (top - 0.37) / fh,
        title,
        va="top",
        ha="left",
        fontsize=title_size,
        color=INK,
        fontweight="bold",
    )
    title_height = title_size / 72.0 * 1.12
    subtitle_top = top - 0.37 - title_height - 0.08
    fig.text(
        x / fw,
        subtitle_top / fh,
        subtitle,
        va="top",
        ha="left",
        fontsize=subtitle_size,
        color=INK_SOFT,
        linespacing=1.28,
    )
    n_lines = subtitle.count("\n") + 1
    return subtitle_top - n_lines * subtitle_size / 72.0 * 1.28


def style_axes(ax: plt.Axes, *, grid_axis: str = "y", fontsize: float = 11.0) -> None:
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fontsize,
        colors=INK_SOFT,
        length=0,
        pad=6,
    )
    ax.tick_params(axis="both", which="minor", length=0)
    ax.grid(axis=grid_axis, which="major", color=GRID, linewidth=0.8, alpha=0.95)
    ax.set_axisbelow(True)


def setup_log_y(
    ax: plt.Axes,
    ylim: tuple[float, float],
    *,
    major_exponents: tuple[int, ...] = (0, 5, 10, 15, 20, 25),
    fontsize: float = 11.0,
) -> None:
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    major = [10.0**e for e in major_exponents]
    ax.yaxis.set_major_locator(FixedLocator(major))
    ax.yaxis.set_major_formatter(FuncFormatter(log_tick))
    minor = [10.0**e for e in range(0, 28) if e not in major_exponents]
    ax.yaxis.set_minor_locator(FixedLocator(minor))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=2.5, color=GRID, width=0.8)
    style_axes(ax, grid_axis="y", fontsize=fontsize)


def block_from_axes_fraction(ax: plt.Axes, frac: tuple[float, float, float, float]):
    bb = ax.get_window_extent()
    x0, y0, w, h = frac
    return Bbox.from_extents(
        bb.x0 + x0 * bb.width,
        bb.y0 + y0 * bb.height,
        bb.x0 + (x0 + w) * bb.width,
        bb.y0 + (y0 + h) * bb.height,
    )


DEFAULT_OFFSETS = [
    (16, 18),
    (16, -26),
    (-16, 18),
    (-16, -26),
    (30, 38),
    (-30, 38),
    (30, -42),
    (-30, -42),
    (52, 0),
    (-52, 0),
    (0, 40),
    (0, -44),
    (64, 22),
    (-64, 22),
]


def place_callouts(
    ax: plt.Axes,
    fig: plt.Figure,
    items: list[dict[str, object]],
    *,
    blocked: tuple[tuple[float, float, float, float], ...] = (),
    fontsize: float = 10.5,
) -> None:
    """Place annotations without letting their text boxes collide.

    Each item is looked up by exact Entity name and needs ``text`` plus an
    optional list of ``offsets`` and ``ha``/``va``. Candidate positions are
    tried in order; a simple bounding-box test picks the first free one.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer).expanded(1.005, 1.005)
    dpi = fig.dpi
    placed: list[Bbox] = [
        block_from_axes_fraction(ax, frac) for frac in blocked
    ]

    for item in items:
        entity = str(item["entity"])
        row = ax._poster_df[ax._poster_df["Entity"] == entity]  # type: ignore[attr-defined]
        if row.empty:
            print(f"  ! annotation target not found: {entity}")
            continue
        x = float(row.iloc[0]["Day"].year) + float(row.iloc[0]["Day"].dayofyear) / 366.0
        y = float(row.iloc[0]["compute"])
        text = str(item["text"])
        ha = str(item.get("ha", "left"))
        va = str(item.get("va", "center"))
        fs = float(item.get("fontsize", fontsize))
        color = str(item.get("color", INK))
        weight = str(item.get("weight", "normal"))
        offsets = list(item.get("offsets", DEFAULT_OFFSETS))
        fixed_at = item.get("at")  # optional absolute data position for the label

        # Measure the text once with a throwaway figure text.
        probe = fig.text(0.5, 0.5, text, fontsize=fs, fontweight=weight, linespacing=1.12)
        bb = probe.get_window_extent(renderer)
        probe.remove()
        tw, th = bb.width, bb.height
        pad = 5.0

        def candidate_box(anchor_x: float, anchor_y: float) -> Bbox:
            if ha == "right":
                x0 = anchor_x - tw - pad
            elif ha == "center":
                x0 = anchor_x - tw / 2 - pad / 2
            else:
                x0 = anchor_x - pad
            if va == "top":
                y0 = anchor_y - th - pad
            elif va == "bottom":
                y0 = anchor_y - pad
            else:
                y0 = anchor_y - th / 2 - pad / 2
            return Bbox.from_extents(x0, y0, x0 + tw + pad, y0 + th + pad)

        def free(candidate: Bbox) -> bool:
            inside = (
                candidate.x0 >= ax_bbox.x0
                and candidate.y0 >= ax_bbox.y0
                and candidate.x1 <= ax_bbox.x1
                and candidate.y1 <= ax_bbox.y1
            )
            return inside and not any(candidate.overlaps(b) for b in placed)

        chosen: tuple[float, float] | None = None
        textcoords = "offset points"
        if fixed_at is not None:
            tx, ty = float(fixed_at[0]), float(fixed_at[1])
            anchor_x, anchor_y = ax.transData.transform((tx, ty))
            candidate = candidate_box(anchor_x, anchor_y)
            if free(candidate):
                chosen = (tx, ty)
                textcoords = "data"
                placed.append(candidate)

        if chosen is None:
            if fixed_at is not None:
                print(f"  ! fixed label spot blocked for {entity}; using offsets")
            px, py = ax.transData.transform((x, y))
            for dx, dy in offsets:
                anchor_x = px + dx * dpi / 72.0
                anchor_y = py + dy * dpi / 72.0
                candidate = candidate_box(anchor_x, anchor_y)
                if free(candidate):
                    chosen = (dx, dy)
                    placed.append(candidate)
                    break

        if chosen is None:
            chosen = tuple(offsets[0])
            print(f"  ! no free spot for {entity}; using preferred offset")

        ax.annotate(
            text,
            xy=(x, y),
            xytext=chosen,
            textcoords=textcoords,
            ha=ha,
            va=va,
            fontsize=fs,
            color=color,
            fontweight=weight,
            linespacing=1.12,
            arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=0.6, alpha=0.55, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.22", fc=CARD, ec="none", alpha=0.92),
            zorder=30,
            clip_on=False,
        )


# ---------------------------------------------------------------------------
# Panel 1: frontier scatter
# ---------------------------------------------------------------------------

HERO_ANNOTATIONS = [
    # Labels sit in the empty area above the frontier curve and are connected
    # to their points by leader lines, so they cover neither dots nor lines.
    {
        "entity": "GPT-6 Astra",
        # Text is derived from the data in draw_frontier; value here is a fallback.
        "text": "GPT-6 Astra",
        "ha": "right",
        "at": (2008, 4e26),
        "offsets": [(-14, -44), (-14, 30), (-40, 44), (14, -44), (14, 30), (-60, 0)],
        "weight": "bold",
    },
    {
        "entity": "GPT-4 (Mar 2023)",
        "text": "GPT-4 (2023)",
        "ha": "right",
        "at": (2006, 1.2e25),
        "offsets": [(-22, 38), (-22, -38), (18, 38), (18, -38), (-50, 0)],
    },
    {
        "entity": "GPT-3 175B (davinci)",
        "text": "GPT-3 (2020)",
        "ha": "right",
        "at": (2004, 2e23),
        "offsets": [(20, 30), (20, -32), (-20, 30), (-20, -32), (44, 0)],
    },
    {
        "entity": "Transformer (2017)",
        "text": "Transformer (2017)",
        "ha": "right",
        "at": (2001, 2e19),
        "offsets": [(22, -28), (22, 28), (-22, -28), (-22, 28), (46, 0)],
    },
    {
        "entity": "AlphaGo Lee",
        "text": "AlphaGo Lee (2016)",
        "ha": "right",
        "at": (1997, 2e21),
        "offsets": [(-22, -32), (-22, 32), (20, -32), (20, 32), (-50, 0)],
    },
    {
        "entity": "AlexNet",
        "text": "AlexNet (2012)",
        "ha": "right",
        "at": (1993, 2e16),
        "offsets": [(-20, 30), (-20, -32), (18, 30), (18, -32), (-48, 0)],
    },
    {
        "entity": "Perceptron Mark I",
        "text": "Perceptron Mark I (1957)",
        "ha": "right",
        "at": (1956, 1e7),
        "offsets": [(18, 42), (18, 34), (-18, 42), (18, -30), (44, 0)],
    },
    {
        "entity": "Theseus",
        # Text is derived from the data in draw_frontier; value here is a fallback.
        # Label sits centred ABOVE the point, clear of the uncertainty band
        # (band top = frontier x31 ~ 1,2 x 10^3 at this point), so all
        # candidate offsets keep the box above the band.
        "text": "Theseus",
        "ha": "center",
        "offsets": [(0, 58), (0, 78), (-26, 64), (26, 64), (0, 98), (-44, 44)],
        "weight": "bold",
    },
]


def draw_frontier(ax: plt.Axes, ctx: Context, fs: float = 1.0) -> None:
    df = ctx.df
    ax._poster_df = df  # used by place_callouts

    ax.set_xlim(1947, 2029)
    setup_log_y(ax, (1.0, 3.0e27), fontsize=11.0 * fs)

    # Era bands in the plot; labels in a slim strip just above it so the busy
    # upper-right corner stays clear for the 2020s data and its callouts.
    eras = [
        (1947, 2012, None, "FRÜHE NETZE"),
        (2012, 2017, TREND, "DEEP LEARNING"),
        (2017, 2022, HIGHLIGHT, "TRANSFORMER"),
        (2022, 2029, REPORTED, "SPITZENMODELLE"),
    ]
    fig = ax.figure
    ax_pos = ax.get_position()
    era_y = (ax_pos.y1 * fig.bbox.height + 14) / fig.bbox.height
    for start, end, colour, label in eras:
        if colour is not None:
            ax.axvspan(start, end, color=colour, alpha=0.08, zorder=0, lw=0)
        x_display, _ = ax.transData.transform(((start + end) / 2, 1.0))
        fig.text(
            x_display / fig.bbox.width,
            era_y,
            label,
            transform=fig.transFigure,
            ha="center",
            va="bottom",
            fontsize=8.6 * fs,
            color=MUTED,
            fontweight="bold",
            zorder=6,
        )
    for year in (2012, 2017, 2022):
        ax.axvline(year, color=RULE, lw=0.8, ls=(0, (4, 4)), zorder=1)

    # Documented estimation uncertainty around the frontier. Epoch AI reports
    # 90 % intervals of ±3× / ±10× / ±31× by confidence class; this extract
    # carries no per-model class, so the band shows the documented WORST case
    # (±31×, ~1,5 Größenordnungen) and is labelled as such.
    ax.fill_between(
        df["x"],
        df["frontier"] / 31.0,
        df["frontier"] * 31.0,
        step="post",
        color=ESTIMATED,
        alpha=0.18,
        lw=0,
        zorder=1.2,
    )

    # Dots: lightness + shape carry the distinction, not hue alone.
    # Estimated = light hollow rings, reported = dark filled discs.
    estimated = df[~df["reported"]]
    reported = df[df["reported"]]
    ax.scatter(
        estimated["x"],
        estimated["compute"],
        s=26 * fs,
        facecolors="none",
        edgecolors=ESTIMATED,
        alpha=0.45,
        linewidths=0.7 * fs,
        zorder=2,
    )
    ax.scatter(
        reported["x"],
        reported["compute"],
        s=52 * fs,
        color=REPORTED,
        alpha=0.95,
        edgecolors=CARD,
        linewidths=0.8,
        zorder=4,
    )

    # Frontier (step) with a light halo, plus record markers
    ax.step(df["x"], df["frontier"], where="post", color=CARD, lw=4.8, zorder=3.5)
    ax.step(df["x"], df["frontier"], where="post", color=INK, lw=2.2, zorder=4)
    ax.scatter(
        ctx.records["x"],
        ctx.records["compute"],
        s=12 * fs,
        color=INK,
        zorder=5,
        linewidths=0,
    )

    # Exponential fit, clipped to the last data point (no silent extrapolation)
    end_x = float(ctx.data_end.year) + float(ctx.data_end.dayofyear) / 366.0
    years = np.linspace(2010, end_x, 160)
    fit_values = 10 ** (ctx.intercept + ctx.slope * (years - 2010))
    ax.plot(years, fit_values, color=TREND, lw=2.3, ls=(0, (5, 3)), zorder=5)

    # Doubling-time callout in the empty upper-left area
    lo, hi = ctx.doubling_range
    r2_math = fmt_de(ctx.r2, 2).replace(",", "{,}")
    callout = (
        f"Seit 2010: Verdopplung alle {fmt_de(ctx.doubling_months, 1)} Monate\n"
        f"Vier Rechenvarianten ergeben {fmt_de(lo, 1)}–{fmt_de(hi, 1)} Monate\n"
        f"(Log-linearer Trend des Rekordwerts, $R^2 = {r2_math}$)"
    )
    ax.text(
        0.015,
        0.905,
        callout,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.8 * fs,
        color=INK,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.55", fc=CARD, ec=RULE, lw=0.6, alpha=0.96),
        zorder=25,
    )

    # Legend in the empty lower-right corner
    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=REPORTED,
               markeredgecolor=CARD, markeredgewidth=0.8, markersize=7.5,
               label=f"Vom Entwickler berichtet ({len(reported)})"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
               markeredgecolor=ESTIMATED, markeredgewidth=0.9, markersize=6.5,
               label=f"Von Epoch AI geschätzt ({len(estimated)})"),
        Line2D([], [], color=INK, lw=2.0, label="Rekordwert: größtes Modell bis dato"),
        Line2D([], [], color=TREND, lw=2.0, ls=(0, (5, 3)), label="Log-linearer Trend ab 2010"),
        Patch(facecolor=ESTIMATED, alpha=0.18, label="Dokumentierte Schätzunsicherheit (bis Faktor 31)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.02),
        frameon=True,
        facecolor=CARD,
        edgecolor=RULE,
        framealpha=0.96,
        fontsize=9.8 * fs,
        handlelength=1.9,
        labelspacing=0.75,
        borderpad=0.9,
    )

    ax.set_ylabel("Trainings-Rechenleistung (FLOP, logarithmisch)", fontsize=11.0 * fs, color=INK_SOFT, labelpad=12)
    ax.set_xlabel("Erscheinungsjahr", fontsize=11.0 * fs, color=INK_SOFT, labelpad=10)
    ax.set_xticks(range(1950, 2030, 10))
    ax.set_xticklabels([str(y) for y in range(1950, 2030, 10)])

    # Derive the two value-bearing labels from the data so the poster stays
    # correct if the CSV is refreshed.
    _ann = [dict(a) for a in HERO_ANNOTATIONS]
    for _a in _ann:
        if _a["entity"] == "GPT-6 Astra":
            _a["text"] = f"GPT-6 Astra ({ctx.data_end.year})\n{sci(ctx.df['compute'].max())} FLOP"
        elif _a["entity"] == "Theseus":
            _cm = ctx.df["compute"].min()
            _a["text"] = f"Theseus ({int(ctx.df['Day'].min().year)})\n{f'{int(_cm)}' if _cm < 1000 else sci(_cm)} FLOP"

    place_callouts(
        ax,
        ax.figure,
        _ann,
        blocked=((0.0, 0.80, 0.38, 0.20), (0.77, 0.0, 0.23, 0.21)),
        fontsize=10.2 * fs,
    )


# ---------------------------------------------------------------------------
# Panel 2: top 15 training runs
# ---------------------------------------------------------------------------


def draw_top15(ax: plt.Axes, ctx: Context, fs: float = 1.0) -> None:
    top = ctx.df.nlargest(15, "compute").reset_index(drop=True)
    y = np.arange(len(top))
    xmin, xmax = 1.0e25, 3.0e27

    # Lollipop, not bars: on a logarithmic axis the LENGTH of a bar encodes no
    # meaningful ratio (a bar twice as long can be 40× the value), so the dot
    # carries the value as a position and the stem only guides the eye.
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(len(top) - 0.35, -1.55)
    ax.hlines(y, xmin, top["compute"], color=RULE, lw=1.4, zorder=2)
    est = ~top["reported"].to_numpy()
    rep = top["reported"].to_numpy()
    ax.scatter(
        top["compute"][est], y[est],
        s=130 * fs, facecolors=CARD, edgecolors=ESTIMATED, linewidths=1.6 * fs, zorder=4,
    )
    ax.scatter(
        top["compute"][rep], y[rep],
        s=150 * fs, color=REPORTED, edgecolors=CARD, linewidths=1.2, zorder=5,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(top["Entity"].tolist(), fontsize=10.8 * fs)
    for tick, reported in zip(ax.get_yticklabels(), top["reported"]):
        tick.set_color(REPORTED if reported else INK)
        tick.set_fontweight("bold" if reported else "normal")
    ax.tick_params(axis="y", pad=10)

    for yi, value in zip(y, top["compute"]):
        ax.text(
            value * 1.30,
            yi,
            sci(value),
            va="center",
            ha="left",
            fontsize=9.8 * fs,
            color=INK_SOFT,
            zorder=6,
        )

    ax.xaxis.set_major_locator(FixedLocator([1e25, 1e26, 1e27]))
    ax.xaxis.set_major_formatter(FuncFormatter(log_tick))
    ax.minorticks_off()
    style_axes(ax, grid_axis="x", fontsize=10.2 * fs)
    ax.set_xlabel("Trainings-Rechenleistung (FLOP, logarithmisch)", fontsize=9.8 * fs, color=INK_SOFT, labelpad=8)
    ax.set_ylabel("Modell", fontsize=9.8 * fs, color=INK_SOFT, labelpad=8)

    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", markerfacecolor=REPORTED,
                   markeredgecolor=CARD, markeredgewidth=1.0, markersize=9.0),
            Line2D([], [], marker="o", linestyle="", markerfacecolor=CARD,
                   markeredgecolor=ESTIMATED, markeredgewidth=1.5, markersize=8.5),
        ],
        labels=["berichtet", "geschätzt"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=True,
        facecolor=CARD,
        edgecolor=RULE,
        framealpha=0.96,
        fontsize=9.6 * fs,
        handlelength=1.0,
        handleheight=0.9,
        columnspacing=1.6,
        borderpad=0.7,
    )


# ---------------------------------------------------------------------------
# Panel 3: distribution by decade
# ---------------------------------------------------------------------------


def draw_distribution(ax: plt.Axes, ctx: Context, fs: float = 1.0) -> None:
    decades = sorted(ctx.decade_stats)
    x = np.arange(len(decades))
    rng = np.random.default_rng(7)

    setup_log_y(ax, (1.0, 3.0e27), fontsize=10.6 * fs)
    ax.set_xlim(-0.65, len(decades) - 0.35)

    for xi, decade in zip(x, decades):
        g = ctx.df[ctx.df["decade"] == decade]
        est = g[~g["reported"]]
        rep = g[g["reported"]]
        ax.scatter(
            xi + rng.uniform(-0.29, 0.29, len(est)),
            est["compute"],
            s=20 * fs,
            facecolors="none",
            edgecolors=ESTIMATED,
            alpha=0.40,
            linewidths=0.6 * fs,
            zorder=3,
        )
        if len(rep):
            ax.scatter(
                xi + rng.uniform(-0.25, 0.25, len(rep)),
                rep["compute"],
                s=32 * fs,
                color=REPORTED,
                alpha=0.90,
                edgecolors=CARD,
                linewidths=0.5,
                zorder=4,
            )
        s = ctx.decade_stats[decade]
        # Percentile bars sit behind the dots so no model is hidden by them.
        ax.vlines(xi, s["p10"], s["p90"], color=INK, alpha=0.20, lw=2.6, zorder=1.5)
        ax.vlines(xi, s["p25"], s["p75"], color=INK, alpha=0.55, lw=7.0, zorder=2)

        ax.text(
            xi,
            1.85e27,
            f"n = {int(s['n'])}",
            ha="center",
            va="top",
            fontsize=8.6 * fs,
            color=MUTED,
            zorder=6,
        )

    # One reference line for the median across the whole dataset, labelled in
    # the empty left part of the plot instead of over the dense recent years.
    overall_median = float(ctx.df["compute"].median())
    ax.axhline(
        overall_median,
        color=REPORTED,
        lw=1.8,
        ls=(0, (5, 4)),
        alpha=0.85,
        zorder=2.5,
    )
    ax.text(
        -0.55,
        overall_median,
        f"Median aller {len(ctx.df)} Modelle: {sci(overall_median)} FLOP",
        ha="left",
        va="bottom",
        fontsize=9.6 * fs,
        color=REPORTED,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc=CARD, ec="none", alpha=0.92),
        zorder=10,
    )

    # Legend in the empty lower-right corner: point colours and median line.
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", markerfacecolor=REPORTED,
            markeredgecolor=CARD, markeredgewidth=0.6, markersize=7.0,
            label="berichtet",
        ),
        Line2D(
            [], [], marker="o", linestyle="", markerfacecolor="none",
            markeredgecolor=ESTIMATED, markeredgewidth=1.1, markersize=6.5,
            label="geschätzt",
        ),
        Line2D(
            [], [], color=REPORTED, lw=1.8, ls=(0, (5, 4)),
            label="Median aller Modelle",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.035),
        frameon=True,
        facecolor=CARD,
        edgecolor=RULE,
        framealpha=0.96,
        fontsize=9.6 * fs,
        handlelength=1.0,
        labelspacing=0.7,
        borderpad=0.9,
        handletextpad=0.8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}er" for d in decades], fontsize=10.2 * fs)
    ax.set_ylabel("Trainings-Rechenleistung (FLOP, logarithmisch)", fontsize=10.4 * fs, color=INK_SOFT, labelpad=10)


# ---------------------------------------------------------------------------
# Panel 4: reporting transparency
# ---------------------------------------------------------------------------


def draw_transparency(ax: plt.Axes, ctx: Context, fs: float = 1.0) -> None:
    """Unit chart: one square per model, ordered by publication date.

    A stacked bar on a 0–100 % axis would spend over 90 % of its area on the
    uninteresting majority. One square per model encodes the reported share
    literally and, because the squares run in chronological order, also shows
    *when* the few reports appear.
    """
    models = ctx.df.sort_values("Day").reset_index(drop=True)
    total = len(models)
    reported = models["reported"].to_numpy()
    years = models["Day"].dt.year.to_numpy()

    # Choose a grid that fills the panel's aspect ratio with square cells.
    pos = ax.get_position()
    fig = ax.figure
    target = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
    rows = max(1, int(round(np.sqrt(total / max(target, 0.1)))))
    cols = int(np.ceil(total / rows))

    idx = np.arange(total)
    col = idx % cols
    row = idx // cols

    # Headroom above the grid for the legend, space below for the caption.
    ax.set_xlim(-4.2, cols - 0.2)
    ax.set_ylim(rows + 1.3, -2.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")

    size = 0.78
    for c, r, rep in zip(col, row, reported):
        ax.add_patch(
            Rectangle(
                (c - size / 2, r - size / 2),
                size,
                size,
                facecolor=REPORTED if rep else ESTIMATED_LIGHT,
                edgecolor=CARD if rep else ESTIMATED_LIGHT,
                linewidth=0.5,
                zorder=4 if rep else 3,
            )
        )

    # Each row starts at a new point in time: label rows with that year, which
    # is unambiguous for a wrapped sequence (unlike markers inside the grid).
    previous_year = None
    for r in range(rows):
        first = r * cols
        if first >= total:
            break
        year = int(years[first])
        if year == previous_year:
            continue  # same year as the row above: do not repeat the label
        previous_year = year
        ax.text(
            -1.4,
            r,
            str(year),
            ha="right",
            va="center",
            fontsize=8.8 * fs,
            color=MUTED,
            zorder=6,
        )

    ax.text(
        -4.2,
        rows + 0.55,
        f"Die Jahreszahl links nennt den Beginn jeder Zeile (bis {ctx.data_end.year}).",
        ha="left",
        va="top",
        fontsize=9.4 * fs,
        color=MUTED,
        zorder=6,
    )

    ax.legend(
        handles=[
            Patch(facecolor=REPORTED, edgecolor=CARD, linewidth=0.5),
            Patch(facecolor=ESTIMATED_LIGHT, edgecolor=ESTIMATED_LIGHT, linewidth=0.5),
        ],
        labels=[
            f"berichtet ({int(reported.sum())})",
            f"geschätzt ({int((~reported).sum())})",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9.6 * fs,
        handlelength=1.0,
        handleheight=0.9,
        columnspacing=1.6,
    )


# ---------------------------------------------------------------------------
# Poster furniture: title block, stat strip, footer
# ---------------------------------------------------------------------------

HERO_CARD = (0.80, 8.25, 20.90, 10.30)
TOP15_CARD = (22.25, 8.25, 10.06, 10.30)
DIST_CARD = (0.80, 2.25, 15.48, 5.55)
TRANS_CARD = (16.83, 2.25, 15.48, 5.55)


def draw_header(fig: plt.Figure, ctx: Context) -> None:
    fw, fh = fig.get_figwidth(), fig.get_figheight()

    fig.text(
        0.80 / fw,
        (H - 0.67) / fh,
        "EPOCH AI  ·  OUR WORLD IN DATA",
        va="top",
        ha="left",
        fontsize=13.0,
        color=REPORTED,
        fontweight="bold",
    )
    fig.text(
        0.80 / fw,
        (H - 0.98) / fh,
        "Die Rechenleistung, die KI groß macht",
        va="top",
        ha="left",
        fontsize=70,
        color=INK,
        fontweight="bold",
    )
    first_year = int(ctx.df["Day"].min().year)
    fig.text(
        0.80 / fw,
        (H - 2.24) / fh,
        f"{len(ctx.df)} bemerkenswerte KI-Modelle von {first_year} bis {ctx.data_end.year} – "
        "und wie viel Rechenleistung ihr Training gekostet hat.\n"
        "Die Rechenleistung ist logarithmisch skaliert: Eine Stufe nach oben bedeutet das Zehnfache.",
        va="top",
        ha="left",
        fontsize=21.0,
        color=INK_SOFT,
        linespacing=1.30,
    )

    fig.add_artist(
        Line2D(
            [0.80 / fw, (0.80 + 31.51) / fw],
            [(H - 3.12) / fh, (H - 3.12) / fh],
            transform=fig.transFigure,
            color=RULE,
            linewidth=0.9,
        )
    )

    total_reported = int(ctx.df["reported"].sum())
    span_om = int(round(np.log10(ctx.df["compute"].max() / ctx.df["compute"].min())))
    # Human-scale translation of the largest run: 1 PFLOP/s BF16 (H100 peak),
    # 40 % realised utilisation. Own calculation, assumptions stated on poster.
    gpu_years = int(ctx.df["compute"].max() / (1.0e15 * 0.40 * 365.25 * 24 * 3600))
    _cmin = ctx.df["compute"].min()
    _min_str = f"{int(_cmin)}" if _cmin < 1000 else sci(_cmin)
    stats = [
        (str(span_om), "Mal verzehnfacht",
         f"von {_min_str} FLOP ({int(ctx.df['Day'].min().year)}) "
         f"bis {sci(ctx.df['compute'].max())} FLOP ({ctx.data_end.year})", INK),
        (fmt_de(ctx.doubling_months, 1), "Monate Verdopplungszeit",
         f"des Rekordwerts seit 2010 (robust {fmt_de(ctx.doubling_range[0], 1)}–{fmt_de(ctx.doubling_range[1], 1)} Monate)", TREND),
        (f"{100 * total_reported / len(ctx.df):.1f}".replace(".", ",") + " %",
         f"von {len(ctx.df)} Modellen", "nennen ihre Trainings-Rechenleistung selbst", REPORTED),
        (f"{gpu_years:,}".replace(",", "."), "H100-GPU-Jahre (≈)",
         f"für {ctx.df.loc[ctx.df['compute'].idxmax(), 'Entity']} bei 1 PFLOP/s BF16 · 40 % Auslastung · eigene Rechnung", HIGHLIGHT),
    ]
    cell = 31.51 / 4.0
    for i, (number, line1, line2, colour) in enumerate(stats):
        x = 0.80 + i * cell
        fig.text(
            x / fw,
            (H - 3.20) / fh,
            number,
            va="top",
            ha="left",
            fontsize=38,
            color=colour,
            fontweight="bold",
        )
        fig.text(
            x / fw,
            (H - 3.84) / fh,
            f"{line1}\n{line2}",
            va="top",
            ha="left",
            fontsize=12.0,
            color=INK_SOFT,
            linespacing=1.25,
        )
        if i:
            fig.add_artist(
                Line2D(
                    [x / fw, x / fw],
                    [(H - 4.15) / fh, (H - 3.22) / fh],
                    transform=fig.transFigure,
                    color=RULE,
                    linewidth=0.8,
                )
            )


def draw_footer(fig: plt.Figure, ctx: Context) -> None:
    fw, fh = fig.get_figwidth(), fig.get_figheight()

    fig.add_artist(
        Line2D(
            [0.80 / fw, (0.80 + 31.51) / fw],
            [2.05 / fh, 2.05 / fh],
            transform=fig.transFigure,
            color=RULE,
            linewidth=0.9,
        )
    )

    columns = [
        (
            0.80,
            "QUELLE & LIZENZ",
            f"Epoch AI (2026), „Data on AI Models“; aufbereitet von Our World in Data (2026).\n"
            f"Lizenz: CC BY 4.0. Stand: {ctx.downloaded or '10. Dezember 2026'}.\n"
            "ourworldindata.org/grapher/notable-ai-models",
        ),
        (
            11.60,
            "LESEHILFE",
            "1 FLOP ist eine einzelne Gleitkomma-Rechenoperation, z. B. eine Addition oder Multiplikation.\n"
            "Die Rechenleistung ist logarithmisch skaliert: eine Stufe = das Zehnfache.\n"
            "„Bemerkenswert“ folgt den Kriterien von Epoch AI.",
        ),
        (
            22.40,
            "METHODIK & GRENZEN",
            f"Trend ab 2010: log-linearer Trend des Rekordwerts (Monatswerte, $R^2$ = {fmt_de(ctx.r2, 2)});\n"
            f"vier Rechenvarianten ergeben {fmt_de(ctx.doubling_range[0], 1)}–{fmt_de(ctx.doubling_range[1], 1)} Monate Verdopplungszeit.\n"
            "Schätzungen können laut Epoch AI um Faktor ~31 (90 %-Intervall) abweichen — Band im Hauptdiagramm.\n"
            "Nur Modelle mit Rechenleistungswert sind gezeigt; frühe Jahrzehnte enthalten nur besonders große Modelle.",
        ),
    ]
    for x, heading, body in columns:
        fig.text(
            x / fw,
            1.96 / fh,
            heading,
            va="top",
            ha="left",
            fontsize=9.8,
            color=REPORTED,
            fontweight="bold",
        )
        fig.text(
            x / fw,
            1.74 / fh,
            body,
            va="top",
            ha="left",
            fontsize=10.6,
            color=INK_SOFT,
            linespacing=1.38,
        )

    fig.add_artist(
        Line2D(
            [0.80 / fw, (0.80 + 31.51) / fw],
            [1.00 / fh, 1.00 / fh],
            transform=fig.transFigure,
            color=RULE,
            linewidth=0.7,
        )
    )
    fig.text(
        0.80 / fw,
        0.86 / fh,
        f"Was folgt daraus? Der Rekordwert verdoppelt sich alle ~{fmt_de(ctx.doubling_months, 1)} Monate — doch nur "
        f"{int(ctx.df['reported'].sum())} von {len(ctx.df)} Modellen sind vom Entwickler gemeldet. "
        f"Geschwindigkeit ohne Prüfbarkeit ist kein Fortschritt.   ·   Zitiervorschlag: Epoch AI (2026), „Data on AI Models“, via Our World in Data · Stand {ctx.downloaded or '10. Dezember 2026'}",
        va="top",
        ha="left",
        fontsize=9.4,
        color=MUTED,
    )


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def draw_poster(ctx: Context) -> plt.Figure:
    fig = new_figure()

    draw_header(fig, ctx)
    for card in (HERO_CARD, TOP15_CARD, DIST_CARD, TRANS_CARD):
        add_card(fig, card)

    span_om = int(round(np.log10(ctx.df["compute"].max() / ctx.df["compute"].min())))
    span_years = int(ctx.data_end.year) - int(ctx.df["Day"].min().year)
    draw_panel_header(
        fig,
        HERO_CARD,
        "01 · REKORDWERTE",
        f"Der Rekordwert hat sich in {span_years} Jahren rund {span_om}-mal verzehnfacht",
        f"Jeder Punkt ist ein Modell ({int(ctx.df['Day'].min().year)}–{ctx.data_end.year}), platziert nach Jahr und Trainings-Rechenleistung.\n"
        f"Die dunkle Linie ist der Rekordwert – das jeweils größte Modell bis dahin; das blaue Band zeigt die dokumentierte Schätzunsicherheit (bis Faktor 31).",
        title_size=36.0,
        subtitle_size=15.0,
    )
    _top15 = ctx.df.nlargest(15, "compute")
    _top15_reported = _top15[_top15["reported"]]["Entity"].tolist()
    draw_panel_header(
        fig,
        TOP15_CARD,
        "02 · TOP 15",
        "Fast ausschließlich Schätzungen",
        f"Die 15 größten Läufe nach Rechenleistung. Nur {len(_top15_reported)} ({', '.join(_top15_reported)}) "
        f"hat der Entwickler berichtet.\n"
        f"Je weiter rechts ein Punkt steht, desto größer der Trainingslauf.",
        title_size=27.0,
        subtitle_size=13.0,
    )
    _med_1980 = ctx.decade_stats.get(1980, {}).get("median", np.nan)
    _med_2020 = ctx.decade_stats.get(2020, {}).get("median", np.nan)
    _med_om = int(round(np.log10(_med_2020 / _med_1980))) if _med_1980 and _med_2020 else 13
    draw_panel_header(
        fig,
        DIST_CARD,
        "03 · VERTEILUNG",
        "Auch typische Modelle werden größer",
        f"Verteilung je Jahrzehnt: Punkte = Modelle, dicke Balken = mittlere 50 %, dünne Linien = mittlere 80 %.\n"
        f"Der typische Wert (Median) hat sich seit den 1980ern rund {_med_om}-mal verzehnfacht.",
        title_size=28.0,
        subtitle_size=13.0,
    )
    _rep = int(ctx.df["reported"].sum())
    draw_panel_header(
        fig,
        TRANS_CARD,
        "04 · TRANSPARENZ",
        f"Nur {_rep} von {len(ctx.df)} Modellen nennen ihre Rechenleistung",
        "Jedes Quadrat ein Modell, chronologisch angeordnet — orange = vom Entwickler berichtet.\n"
        "Vor 2019 gibt es keine einzige offizielle Angabe; die wenigen Berichte häufen sich erst danach.",
        title_size=27.0,
        subtitle_size=13.0,
    )

    hero_ax = axes_from_card(fig, HERO_CARD, left=1.35, right=0.35, bottom=0.85, top=1.95)
    top_ax = axes_from_card(fig, TOP15_CARD, left=3.05, right=0.55, bottom=0.95, top=1.48)
    dist_ax = axes_from_card(fig, DIST_CARD, left=1.30, right=0.45, bottom=0.80, top=1.42)
    trans_ax = axes_from_card(fig, TRANS_CARD, left=1.05, right=0.45, bottom=0.90, top=1.42)

    draw_frontier(hero_ax, ctx, fs=1.2)
    draw_top15(top_ax, ctx, fs=1.2)
    draw_distribution(dist_ax, ctx, fs=1.2)
    draw_transparency(trans_ax, ctx, fs=1.2)

    draw_footer(fig, ctx)
    return fig


def draw_single_panel(
    ctx: Context,
    card: tuple[float, float, float, float],
    kicker: str,
    title: str,
    subtitle: str,
    draw_fn,
    *,
    title_size: float,
    subtitle_size: float,
    left: float,
    right: float,
    bottom: float,
    top: float,
) -> plt.Figure:
    margin = 0.14
    fig = new_figure(card[2] + 2 * margin, card[3] + 2 * margin)
    inner = (margin, margin, card[2], card[3])
    add_card(fig, inner)
    draw_panel_header(
        fig,
        inner,
        kicker,
        title,
        subtitle,
        title_size=title_size,
        subtitle_size=subtitle_size,
    )
    ax = axes_from_card(fig, inner, left=left, right=right, bottom=bottom, top=top)
    draw_fn(ax, ctx, fs=1.2)
    # Source line so the panel stands alone when separated from the poster.
    fig.text(
        margin / fig.get_figwidth(),
        0.22 / fig.get_figheight(),
        f"Epoch AI (2026), „Data on AI Models“, via Our World in Data · CC BY 4.0 · Stand {ctx.downloaded or '10. Dezember 2026'}",
        va="bottom",
        ha="left",
        fontsize=8.4,
        color=MUTED,
    )
    return fig


def check_layout(fig: plt.Figure) -> None:
    """Report text that leaves the canvas or collides with other figure text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    problems: list[str] = []

    for text in fig.texts:
        if not text.get_visible() or not text.get_text().strip():
            continue
        bb = text.get_window_extent(renderer)
        if bb.x0 < -2 or bb.y0 < -2 or bb.x1 > width + 2 or bb.y1 > height + 2:
            problems.append(f"outside canvas: {text.get_text()[:55]!r}")

    labels = [
        t
        for t in fig.texts
        if t.get_visible() and t.get_text().strip()
    ]
    for i, a in enumerate(labels):
        ba = a.get_window_extent(renderer)
        for b in labels[i + 1 :]:
            bb = b.get_window_extent(renderer)
            if ba.overlaps(bb):
                problems.append(
                    f"figure text overlap: {a.get_text()[:32]!r} / {b.get_text()[:32]!r}"
                )

    for ax in fig.axes:
        labels = []
        tick_labels = [
            t
            for t in ax.get_xticklabels() + ax.get_yticklabels()
            if t.get_visible() and t.get_text().strip()
        ]
        for text in ax.texts:
            if not text.get_visible() or not text.get_text().strip():
                continue
            labels.append(text)
            bb = Text.get_window_extent(text, renderer)
            ab = ax.get_window_extent(renderer)
            if bb.x0 < ab.x0 - 8 or bb.x1 > ab.x1 + 8 or bb.y0 < ab.y0 - 8 or bb.y1 > ab.y1 + 8:
                problems.append(f"annotation outside axes: {text.get_text()[:45]!r}")

        def overlap_area(a: Bbox, b: Bbox) -> float:
            width = min(a.x1, b.x1) - max(a.x0, b.x0)
            height = min(a.y1, b.y1) - max(a.y0, b.y0)
            return width * height if width > 0 and height > 0 else 0.0

        for i, a in enumerate(labels):
            ba = Text.get_window_extent(a, renderer)
            for b in labels[i + 1 :]:
                if overlap_area(ba, Text.get_window_extent(b, renderer)) > 1.0:
                    problems.append(
                        f"annotation overlap: {a.get_text()[:32]!r} / {b.get_text()[:32]!r}"
                    )
            for b in tick_labels:
                if overlap_area(ba, Text.get_window_extent(b, renderer)) > 1.0:
                    problems.append(
                        f"annotation overlaps tick label: {a.get_text()[:32]!r} / {b.get_text()[:24]!r}"
                    )

    if problems:
        print("Layout checks found:")
        for problem in problems:
            print("  -", problem)
    else:
        print("Layout checks: no text outside canvas, no overlapping text or annotations.")


def print_summary(ctx: Context) -> None:
    total = len(ctx.df)
    reported = int(ctx.df["reported"].sum())
    ratio = ctx.decade_stats[2020]["median"] / ctx.decade_stats[1980]["median"]
    print(f"Models:            {total}")
    print(f"Reported compute:  {reported} ({100 * reported / total:.1f}%)")
    print(f"Compute span:      {ctx.df['compute'].min():.3g} … {ctx.df['compute'].max():.3g} FLOP")
    print(f"Frontier doubling: {ctx.doubling_months:.2f} months (R² = {ctx.r2:.3f})")
    print(f"Median 1980→2020:  ×{ratio:.3g}")
    print(f"Top-15 reported:   {int(ctx.df.nlargest(15, 'compute')['reported'].sum())}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the A1-landscape AI-compute poster.")
    parser.add_argument(
        "--only",
        choices=["poster", "panels", "all"],
        default="all",
        help="Render the composed poster, only the four panels, or both (default).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Raster resolution for PNG previews (default 200 dpi; PDF is always vector).",
    )
    args = parser.parse_args()

    if not DATA_FILE.exists():
        raise SystemExit(f"Data file not found: {DATA_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    ctx = load_data(DATA_FILE)
    print_summary(ctx)

    if args.only in ("poster", "all"):
        print("Drawing composed A1 landscape poster …")
        fig = draw_poster(ctx)
        check_layout(fig)
        pdf_path = OUT_DIR / "poster_a1_landscape.pdf"
        png_path = OUT_DIR / "poster_a1_landscape.png"
        fig.savefig(pdf_path, facecolor=PAPER)
        fig.savefig(png_path, dpi=args.dpi, facecolor=PAPER)
        plt.close(fig)
        print(f"  wrote {pdf_path.relative_to(DATA_FILE.parent)}")
        print(f"  wrote {png_path.relative_to(DATA_FILE.parent)}")

    if args.only in ("panels", "all"):
        _span_om = int(round(np.log10(ctx.df["compute"].max() / ctx.df["compute"].min())))
        _span_years = int(ctx.data_end.year) - int(ctx.df["Day"].min().year)
        _top15 = ctx.df.nlargest(15, "compute")
        _top15_rep = _top15[_top15["reported"]]["Entity"].tolist()
        _med_om = int(round(np.log10(ctx.decade_stats[2020]["median"] / ctx.decade_stats[1980]["median"])))
        _rep_count = int(ctx.df["reported"].sum())
        specs = [
            dict(
                filename="01_frontier",
                card=HERO_CARD,
                kicker="01 · REKORDWERTE",
                title=f"Der Rekordwert hat sich in {_span_years} Jahren rund {_span_om}-mal verzehnfacht",
                subtitle=f"Jeder Punkt ist ein Modell ({int(ctx.df['Day'].min().year)}–{ctx.data_end.year}), platziert nach Jahr und Trainings-Rechenleistung.\n"
                f"Die dunkle Linie ist der Rekordwert – das jeweils größte Modell bis dahin; das blaue Band zeigt die dokumentierte Schätzunsicherheit (bis Faktor 31).",
                draw_fn=draw_frontier,
                title_size=36.0,
                subtitle_size=15.0,
                left=1.35,
                right=0.35,
                bottom=0.85,
                top=1.95,
            ),
            dict(
                filename="02_top15",
                card=TOP15_CARD,
                kicker="02 · TOP 15",
                title="Fast ausschließlich Schätzungen",
                subtitle=f"Die 15 größten Läufe nach Rechenleistung. Nur {len(_top15_rep)} ({', '.join(_top15_rep)}) "
                f"hat der Entwickler berichtet.\n"
                f"Je weiter rechts ein Punkt steht, desto größer der Trainingslauf.",
                draw_fn=draw_top15,
                title_size=27.0,
                subtitle_size=13.0,
                left=3.05,
                right=0.55,
                bottom=0.95,
                top=1.48,
            ),
            dict(
                filename="03_verteilung",
                card=DIST_CARD,
                kicker="03 · VERTEILUNG",
                title="Auch typische Modelle werden größer",
                subtitle="Verteilung je Jahrzehnt: Punkte = Modelle, dicke Balken = mittlere 50 %, dünne Linien = mittlere 80 %.\n"
                f"Der typische Wert (Median) hat sich seit den 1980ern rund {_med_om}-mal verzehnfacht.",
                draw_fn=draw_distribution,
                title_size=28.0,
                subtitle_size=13.0,
                left=1.30,
                right=0.45,
                bottom=0.80,
                top=1.42,
            ),
            dict(
                filename="04_transparenz",
                card=TRANS_CARD,
                kicker="04 · TRANSPARENZ",
                title=f"Nur {_rep_count} von {len(ctx.df)} Modellen nennen ihre Rechenleistung",
                subtitle="Jedes Quadrat ein Modell, chronologisch angeordnet — orange = vom Entwickler berichtet.\n"
                "Vor 2019 gibt es keine einzige offizielle Angabe; die wenigen Berichte häufen sich erst danach.",
                draw_fn=draw_transparency,
                title_size=27.0,
                subtitle_size=13.0,
                left=1.05,
                right=0.45,
                bottom=0.90,
                top=1.42,
            ),
        ]

        for spec in specs:
            print(f"Drawing panel {spec['filename']} …")
            fig = draw_single_panel(
                ctx,
                spec["card"],
                spec["kicker"],
                spec["title"],
                spec["subtitle"],
                spec["draw_fn"],
                title_size=spec["title_size"],
                subtitle_size=spec["subtitle_size"],
                left=spec["left"],
                right=spec["right"],
                bottom=spec["bottom"],
                top=spec["top"],
            )
            check_layout(fig)
            pdf_path = PANEL_DIR / f"{spec['filename']}.pdf"
            png_path = PANEL_DIR / f"{spec['filename']}.png"
            fig.savefig(pdf_path, facecolor=PAPER)
            fig.savefig(png_path, dpi=args.dpi, facecolor=PAPER)
            plt.close(fig)
            print(f"  wrote {pdf_path.relative_to(DATA_FILE.parent)}")
            print(f"  wrote {png_path.relative_to(DATA_FILE.parent)}")

    print("Done.")


if __name__ == "__main__":
    main()
