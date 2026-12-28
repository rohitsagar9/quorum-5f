"""Generate crisp high-DPI equity and drawdown PNG charts directly from saved outputs CSVs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path("assets")


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    dates: list[pd.Timestamp],
    series_list: list[tuple[str, list[float], tuple[int, int, int], int]],
    y_fmt: str,
    shade_holdout: bool = False,
    font_title: ImageFont.ImageFont | ImageFont.FreeTypeFont | None = None,
    font_sm: ImageFont.ImageFont | ImageFont.FreeTypeFont | None = None,
) -> None:
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 130, y0 + 98, x1 - 40, y1 - 95

    all_vals = [v for _, vals, _, _ in series_list for v in vals]
    vmin, vmax = min(all_vals), max(all_vals)
    pad = max((vmax - vmin) * 0.08, 1e-4)
    ymin, ymax = vmin - pad, vmax + pad

    n = len(dates)
    if n < 2:
        return

    def tx(idx: int) -> float:
        return px0 + (idx / (n - 1)) * (px1 - px0)

    def ty(val: float) -> float:
        return py1 - ((val - ymin) / (ymax - ymin)) * (py1 - py0)

    draw.rectangle([px0, py0, px1, py1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)

    if shade_holdout:
        h_start = next((i for i, d in enumerate(dates) if d >= pd.Timestamp("2024-01-01")), None)
        if h_start is not None:
            draw.rectangle([tx(h_start), py0 + 2, px1 - 2, py1 - 2], fill=(239, 246, 255))

    # Horizontal grid + y labels
    for step in range(5):
        frac = step / 4
        yv = ymin + frac * (ymax - ymin)
        yp = ty(yv)
        draw.line([(px0, yp), (px1, yp)], fill=(232, 237, 243), width=2)
        lbl = y_fmt.format(yv)
        draw.text((px0 - 12, yp), lbl, fill=(71, 85, 105), font=font_sm, anchor="rm")

    # X axis year ticks
    seen_years: set[int] = set()
    step_yr = 2 if n > 1500 else 1
    for i, d in enumerate(dates):
        if d.year not in seen_years and (d.year % step_yr == 0 or i == 0):
            seen_years.add(d.year)
            xp = tx(i)
            draw.line([(xp, py1), (xp, py1 + 8)], fill=(148, 163, 184), width=2)
            draw.text((xp, py1 + 16), str(d.year), fill=(71, 85, 105), font=font_sm, anchor="mt")

    # Draw series
    for _, vals, color, width in series_list:
        pts = [(tx(i), ty(vals[i])) for i in range(n)]
        draw.line(pts, fill=color, width=width)

    draw.text((px0, y0 + 16), title, fill=(15, 23, 42), font=font_title)

    # Legend strip cleanly under title
    lx = px0
    ly = y0 + 56
    for name, _, color, _ in series_list:
        draw.line([(lx, ly + 8), (lx + 32, ly + 8)], fill=color, width=5)
        draw.text((lx + 40, ly), name, fill=(51, 65, 85), font=font_sm)
        lx += 40 + int(draw.textlength(name, font=font_sm)) + 28


def build_charts() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    font_title = _load_font(28)
    font_sm = _load_font(21)

    eq_hold = pd.read_csv("outputs/holdout/equity_curve.csv", parse_dates=["date"])
    eq_full = pd.read_csv("outputs/full/equity_curve.csv", parse_dates=["date"])
    s_hold = json.loads(Path("outputs/holdout/summary.json").read_text(encoding="utf-8"))["summary"]
    s_full = json.loads(Path("outputs/full/summary.json").read_text(encoding="utf-8"))["summary"]

    # 1. Two-panel Equity Curves (Holdout + Full)
    img_eq = Image.new("RGB", (2400, 960), (255, 255, 255))
    d_eq = ImageDraw.Draw(img_eq)
    _draw_panel(
        d_eq,
        (20, 20, 1180, 940),
        "Equity Curve — Holdout (2024–2026, Unseen)",
        eq_hold["date"].tolist(),
        [
            ("System (0% cash)", (eq_hold["equity"] / 1e5).tolist(), (37, 99, 235), 5),
            ("Buy & Hold (100%)", (eq_hold["bh_equity"] / 1e5).tolist(), (100, 116, 139), 4),
            (f"B&H ({s_hold['avg_capital_invested_pct']:.1%} cap)", (eq_hold["bh_scaled_equity"] / 1e5).tolist(), (245, 158, 11), 4),
        ],
        "₹{:.2f}L",
        shade_holdout=False,
        font_title=font_title,
        font_sm=font_sm,
    )
    _draw_panel(
        d_eq,
        (1220, 20, 2380, 940),
        "Equity Curve — Full History (2012–2026; Shaded = Holdout)",
        eq_full["date"].tolist(),
        [
            ("System (0% cash)", (eq_full["equity"] / 1e5).tolist(), (37, 99, 235), 5),
            ("Buy & Hold (100%)", (eq_full["bh_equity"] / 1e5).tolist(), (100, 116, 139), 4),
            (f"B&H ({s_full['avg_capital_invested_pct']:.1%} cap)", (eq_full["bh_scaled_equity"] / 1e5).tolist(), (245, 158, 11), 4),
        ],
        "₹{:.1f}L",
        shade_holdout=True,
        font_title=font_title,
        font_sm=font_sm,
    )
    img_eq.resize((1200, 480), Image.Resampling.LANCZOS).save(ASSETS_DIR / "equity_curves.png")

    # 2. Two-panel Drawdown Curves (Holdout + Full)
    def dd_pct(s: pd.Series) -> list[float]:
        return ((s / s.cummax() - 1.0) * 100.0).tolist()

    img_dd = Image.new("RGB", (2400, 960), (255, 255, 255))
    d_dd = ImageDraw.Draw(img_dd)
    _draw_panel(
        d_dd,
        (20, 20, 1180, 940),
        "Drawdown (%) — Holdout (2024–2026, Unseen)",
        eq_hold["date"].tolist(),
        [
            ("System Max DD (-8.09%)", dd_pct(eq_hold["equity"]), (220, 38, 38), 5),
            ("B&H 100% (-27.64%)", dd_pct(eq_hold["bh_equity"]), (100, 116, 139), 4),
            (f"B&H {s_hold['avg_capital_invested_pct']:.1%} (-2.29%)", dd_pct(eq_hold["bh_scaled_equity"]), (245, 158, 11), 4),
        ],
        "{:.1f}%",
        shade_holdout=False,
        font_title=font_title,
        font_sm=font_sm,
    )
    _draw_panel(
        d_dd,
        (1220, 20, 2380, 940),
        "Drawdown (%) — Full History (2012–2026)",
        eq_full["date"].tolist(),
        [
            ("System Max DD (-9.99%)", dd_pct(eq_full["equity"]), (220, 38, 38), 5),
            ("B&H 100% (-45.09%)", dd_pct(eq_full["bh_equity"]), (100, 116, 139), 4),
            (f"B&H {s_full['avg_capital_invested_pct']:.1%} (-2.63%)", dd_pct(eq_full["bh_scaled_equity"]), (245, 158, 11), 4),
        ],
        "{:.1f}%",
        shade_holdout=True,
        font_title=font_title,
        font_sm=font_sm,
    )
    img_dd.resize((1200, 480), Image.Resampling.LANCZOS).save(ASSETS_DIR / "drawdown_curves.png")
    print("Generated assets/equity_curves.png and assets/drawdown_curves.png")


if __name__ == "__main__":
    build_charts()
