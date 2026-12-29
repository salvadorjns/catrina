"""Figures of the .log and of the HTML report for the manual (docs/figures/30_log_banner.png,
31_log_amoxtli.png, 32_html_report.png), from a real run: water, RHF/STO-3G with MP2 and frequencies.

    python tools/make_log_figures.py [--work DIR]

The log is drawn as a terminal would show it (DejaVu Sans Mono, ANSI colours of catrina.log_beauty mapped to the
codex palette on obsidian); the report is a screenshot of headless Chrome when it is installed.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
WATER = "3\nwater\nO 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n"

GRANA, ORO, OCRE, MAYA, JADE, MUTED = (201, 56, 79), (217, 166, 46), (196, 120, 60), (59, 156, 194), (63, 163, 111), \
    (150, 135, 115)
FG, BG = (243, 230, 204), (30, 23, 20)
QUAD = set("▘▝▖▗▀▄▌▐▚▞▛▜▙▟█")
CHAR = {**{c: ORO for c in "╔╗╚╝═║"}, "▒": OCRE, "✔": JADE, "✘": GRANA, "◇": ORO,
        **{c: MUTED for c in "─│┌┐└┘├┤┬┴┼"}, **{c: MAYA for c in "▏▎▍▋▊▉"}}


def run(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    (work / "w.xyz").write_text(WATER)
    subprocess.run([sys.executable, "-m", "catrina.scf_cli", "w.xyz", "--method", "rhf", "--basis", "sto-3g",
                    "--correlation", "mp2", "--frequencies"], cwd=work, check=True, capture_output=True, text=True)
    return work / "w_rhf.log", work / "w_rhf_report.html"


def line_colour(line):
    """The colour of a line of the log, by what it is (the .log itself carries no colour codes)."""
    t = line.strip()
    if t and set(t) <= QUAD | {" "} and len(t) > 30:
        return GRANA                                               # xicalcoliuhqui band
    if any(c in t for c in "▁▂▃▅▆▇") and any(ch.isalpha() for ch in t):
        return ORO                                                 # section header
    return FG


def render(lines, path, cols=82, colours=None):
    from PIL import Image, ImageDraw, ImageFont
    size = 15
    f = ImageFont.truetype(MONO, size)
    cw, ch = f.getbbox("M")[2], int(size * 1.22)
    im = Image.new("RGB", (cols * cw + 36, len(lines) * ch + 36), BG)
    d = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        base = colours[i] if colours and i < len(colours) and colours[i] else line_colour(line)
        for j, c in enumerate(line):
            if c != " ":
                d.text((18 + j * cw, 18 + i * ch), c, font=f, fill=CHAR.get(c, base))
    im.save(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    a = ap.parse_args(argv)
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="catrina_logfig_"))
    log, html = run(work)
    text = log.read_text(encoding="utf-8").splitlines()
    # the banner: from the first line to the end of the first frame; sun gold, pyramid red, wordmark amate
    end = next(i for i, l in enumerate(text) if i > 5 and l.strip().startswith("╚"))
    cols = []
    stage = 0
    for i, l in enumerate(text[:end + 1]):
        t = l.strip()
        if i > 4 and stage == 0 and t:
            stage = 1
        if stage == 1 and (("▒" in t) or (t and set(t) == {"▄"})):
            stage = 2
        if stage == 2 and not t:
            stage = 3
        cols.append(None if i < 4 else ORO if stage == 1 else GRANA if stage == 2 else FG)
    render(text[:end + 1], FIG / "30_log_banner.png", colours=cols)
    k = next(i for i, l in enumerate(text) if "AMOXTLI" in l.upper())
    k0 = max(0, k - 1)
    tail = text[k0:]
    stop = next((j for j, l in enumerate(tail) if "SUGGESTED CITATIONS" in l), min(len(tail), 70)) - 2
    end_lines = next((j for j, l in enumerate(text) if "TERMINATED NORMALLY" in l), len(text) - 1)
    render(tail[:stop + 1] + ["", "   ...  (the suggested citations of the run)  ...", ""]
           + text[end_lines - 6:end_lines + 3], FIG / "31_log_amoxtli.png")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome:
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                        "--window-size=1100,1500", f"--screenshot={FIG / '32_html_report.png'}", html.as_uri()],
                       capture_output=True, timeout=120)
    print("written:", *(p.name for p in sorted(FIG.glob("3[012]_*.png"))))


if __name__ == "__main__":
    main()
