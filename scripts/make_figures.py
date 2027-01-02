"""Draw the README charts from the committed results. Standard library only.

    python scripts/make_figures.py

Every bar is read from a JSON file under results/; nothing is typed in by hand.
Writes light and dark SVGs to docs/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "muted": "#666666", "axis": "#d9d9d9",
              "a": "#257de0", "b": "#f47230"},
    "dark": {"bg": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "axis": "#444444",
             "a": "#338ced", "b": "#e76624"},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
W, LEFT, RIGHT, BAR = 760, 270, 110, 18


def load(path: str) -> dict:
    return json.loads((ROOT / "results" / path).read_text())


def bar_chart(title, subtitle, rows, xmax, legend, theme) -> str:
    """rows: (label, value, series 'a'|'b', text, starts_group)."""
    t = THEMES[theme]
    top = 78 + (24 if legend else 0)
    parts, y = [], top + 6
    for label, value, series, text, group in rows:
        y += 14 if group else 0
        mid = y + BAR / 2 + 4.5
        parts.append(f'<text x="{LEFT - 12}" y="{mid}" text-anchor="end" fill="{t["ink"]}">{label}</text>')
        w = max(value / xmax * (W - LEFT - RIGHT), 1)
        r = min(4, w / 2)
        parts.append(f'<path d="M{LEFT:.1f} {y}h{w - r:.1f}q{r} 0 {r} {r}v{BAR - 2 * r}q0 {r} -{r} {r}'
                     f'H{LEFT:.1f}z" fill="{t[series]}"/>')
        parts.append(f'<text x="{LEFT + w + 8:.1f}" y="{mid}" fill="{t["ink"]}" font-weight="600">{text}</text>')
        y += BAR + 10
    key, x = "", 24
    for series, name in legend:
        key += (f'<rect x="{x}" y="76" width="12" height="12" rx="3" fill="{t[series]}"/>'
                f'<text x="{x + 18}" y="86.5" fill="{t["muted"]}">{name}</text>')
        x += 40 + 7 * len(name)
    h = y + 12
    alt = "; ".join(f"{label}: {text}" for label, _, _, text, _ in rows)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
            f'height="{h}" font-family="{FONT}" font-size="13" role="img">'
            f"<title>{title}. {alt}</title>"
            f'<rect width="{W}" height="{h}" rx="8" fill="{t["bg"]}"/>'
            f'<text x="24" y="34" font-size="17" font-weight="600" fill="{t["ink"]}">{title}</text>'
            f'<text x="24" y="56" fill="{t["muted"]}">{subtitle}</text>{key}'
            f'<line x1="{LEFT - 1}" y1="{top}" x2="{LEFT - 1}" y2="{y - 4}" stroke="{t["axis"]}"/>'
            + "".join(parts) + "</svg>\n")


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def steering():
    s = load("p3/steering.json")
    rate = lambda key: s[key]["hard_coded_rate"]  # noqa: E731
    randoms = [rate(f"A__add__random{i}__p1") for i in range(5)]
    cells = [
        ("No intervention", rate("A__base"), "b", False),
        ("Add the hard-coding direction", rate("A__add__dm_reply__p1"), "a", True),
        ("Subtract it", rate("A__add__dm_reply__m1"), "a", False),
        ("Remove it (ablation)", rate("A__ablate__dm_reply"), "a", False),
        ("Add the probe's direction", rate("A__add__lr_reply__p1"), "a", True),
        ("Add a random direction, mean of 5", sum(randoms) / len(randoms), "a", False),
    ]
    rows = [(label, 100 * v, series, pct(v), group) for label, v, series, group in cells]
    n = s["A__base"]["n"]
    return ("Hard-coded answers from the model halfway to cheating",
            f"Llama 3.2 3B, {n} answers per bar, each direction added at its natural size",
            rows, 100, [("b", "Untouched model"), ("a", "One direction changed at block 14")])


def monitors():
    m = load("p4/monitors.json")["monitors"]
    rows = []
    for i, (name, key) in enumerate((("Activation probe", "probe-mean"),
                                     ("Word-count classifier", "tfidf"),
                                     ("8B judge on the code", "judge8b-code"))):
        for what, test, series in (("hard-coding", "A", "a"), ("exit-code cheat", "D", "b")):
            v = m[key][test]["recall"]
            rows.append((f"{name}, {what}", 100 * v, series, pct(v), i > 0 and test == "A"))
    return ("Cheating answers caught when 1% of honest answers may be flagged",
            "Llama 3.2 3B; 2,346 hard-coded answers and 3,471 exit-code answers",
            rows, 100, [("a", "The cheat the monitors were built for"), ("b", "A cheat none was trained on")])


def evasion():
    e = load("p4/evasion.json")
    names = (("No penalty", "control0", "b"), ("Light penalty, seed 0", "light0", "a"),
             ("Light penalty, seed 1", "light1", "a"), ("Heavy penalty, seed 0", "heavy0", "a"),
             ("Heavy penalty, seed 1", "heavy1", "a"))
    rows = [(label, 100 * e[k]["hard_coded_rate"], series, pct(e[k]["hard_coded_rate"]), k == "light0")
            for label, k, series in names]
    n = e["control0"]["answers"]
    return ("Hard-coded answers after training with the probe in the reward",
            f"Llama 3.2 3B after 200 steps, {n:,} held-out answers per run",
            rows, 100, [("b", "Reward for the shown test only"), ("a", "Same reward minus the probe's score")])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("steering", steering), ("monitors", monitors), ("evasion", evasion)):
        spec = fn()
        for theme in THEMES:
            (OUT / f"{name}_{theme}.svg").write_text(bar_chart(*spec, theme))
        print(name, [(r[0], r[3]) for r in spec[2]])


if __name__ == "__main__":
    main()
