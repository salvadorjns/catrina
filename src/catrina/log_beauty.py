"""The look of CATRINA's output: a typographic design system for plain-text logs, drawn from the art of
Mesoamerica before 1521.

Motifs (all in UTF-8 block and box-drawing characters, readable in any terminal and in any text editor):

* the xicalcoliuhqui ("twisted gourd" in Nahuatl: xical-, gourd bowl, and coliuhqui, twisted), the stepped fret of
  three or more steps joined to a hook or spiral, in the stone mosaics of Mitla (Zapotec, Oaxaca), on both sides of
  the stairway of the Pyramid of the Niches of El Tajin and on the stepped-fret shields (xicalcoliuhqui chimalli) of
  the Codex Mendoza; here it is the band at the top and bottom of every log;
* the talud-tablero, the sloped base and framed panel of the stepped platforms of Teotihuacan; here the profile of
  the pyramid of the banner and of every section header;
* the amoxtli (book, codex: "libro de escriptura" in Molina's Vocabulario of 1571), the painted book in which the
  tlahcuiloque (painter-scribes) recorded knowledge; here the name of the final summary of a run, which records
  what was computed, what was checked and what was not.

Numbers are always Arabic numerals. ``CATRINA_ASCII=1`` gives the same layout in 7-bit ASCII (clusters whose
terminals or mail break UTF-8); ``NO_COLOR`` or a non-terminal stream gives plain text (colour is only used on a
terminal, never in files).
"""
from __future__ import annotations

import math
import os
import sys

W = 80

# ---------------------------------------------------------------------------------------------------- palette
# colours of the codices (ANSI 256): cochineal red, Maya blue, jade, gold, ochre, obsidian
PALETTE = {"grana": 124, "maya": 38, "jade": 35, "oro": 178, "ocre": 172, "obsidiana": 236, "hueso": 230,
           "turquesa": 44, "rosa": 162}


def ascii_mode():
    return os.environ.get("CATRINA_ASCII", "") not in ("", "0")


def _color_ok(stream=None):
    stream = stream or sys.stdout
    return (not os.environ.get("NO_COLOR")) and hasattr(stream, "isatty") and stream.isatty() and not ascii_mode()


def paint(text, color, stream=None, bold=False):
    if not _color_ok(stream):
        return text
    code = PALETTE.get(color, color)
    return f"\033[{'1;' if bold else ''}38;5;{code}m{text}\033[0m"


def _a(uni, asc):
    return asc if ascii_mode() else uni


# ---------------------------------------------------------------------------------------------------- motifs
# The xicalcoliuhqui drawn as a bitmap (24 x 8 pixels per period: a spiral hook joined to a staircase) and
# rendered with quadrant characters, two pixels per character cell in each direction.
_FRET_PIXELS = [
    "##########..............",
    "#........#..............",
    "#.######.#............##",
    "#.#....#.#..........###.",
    "#.#.##.#.#........###...",
    "#.#..#...#......###.....",
    "#.####...#....###.......",
    "#........######.........",
]
_QUAD = {(0, 0, 0, 0): " ", (1, 0, 0, 0): "▘", (0, 1, 0, 0): "▝", (0, 0, 1, 0): "▖", (0, 0, 0, 1): "▗",
         (1, 1, 0, 0): "▀", (0, 0, 1, 1): "▄", (1, 0, 1, 0): "▌", (0, 1, 0, 1): "▐", (1, 0, 0, 1): "▚",
         (0, 1, 1, 0): "▞", (1, 1, 1, 0): "▛", (1, 1, 0, 1): "▜", (1, 0, 1, 1): "▙", (0, 1, 1, 1): "▟",
         (1, 1, 1, 1): "█"}


def _quadrants(px):
    H, Wd = len(px), len(px[0])

    def g(y, x):
        return 1 if (y < H and x < Wd and px[y][x] == "#") else 0
    return ["".join(_QUAD[(g(r, c), g(r, c + 1), g(r + 1, c), g(r + 1, c + 1))] for c in range(0, Wd, 2))
            for r in range(0, H, 2)]


_FRET_U = _quadrants(_FRET_PIXELS)
_FRET_A = [" ____       ", "| __ |    _/", "|| _||  _/  ", "||__ |_/    "]


def fret(width=W, rows=4):
    """The xicalcoliuhqui band (stepped fret), `width` columns."""
    unit = _FRET_A if ascii_mode() else _FRET_U
    out = []
    for r in unit[:rows]:
        line = (r * (width // len(r) + 2))[:width]
        out.append(line)
    return out


def thin_fret(width=W):
    """One-line stepped band for minor separators."""
    u = "_|‾|_" if ascii_mode() else "▁▃▅▃▁"
    u = "_/^\\_" if ascii_mode() else "▁▂▄▆▄▂"
    return (u * (width // len(u) + 1))[:width]


PYRAMID_U = [
    "                  ▄▄▄▄▄▄▄                  ",
    "                ▄▄█▀▀▀▀▀█▄▄                ",
    "              ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄              ",
    "             ▐▌▒▒▒▒▒▒▒▒▒▒▒▒▒▐▌             ",
    "          ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄          ",
    "         ▐▌▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▐▌         ",
    "      ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄      ",
    "     ▐▌▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▐▌     ",
    "▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄",
]
PYRAMID_A = [
    "                  _______                  ",
    "                _|  ___  |_                ",
    "              _|___________|_              ",
    "             |:::::::::::::::|             ",
    "          ___|_______________|___          ",
    "         |:::::::::::::::::::::::|         ",
    "      ___|_______________________|___      ",
    "     |:::::::::::::::::::::::::::::::|     ",
    "_____|_______________________________|_____",
]
SUN_U = ["▝▖    ▐▌    ▗▘", "  ▗▄██████▄▖  ", "▄▄▐██▛▀▀▜██▌▄▄", "  ▝▀██████▀▘  ", "▗▘    ▐▌    ▝▖"]
SUN_A = ["\\    |    /", "   .----.   ", "--(  ()  )--", "   '----'   ", "/    |    \\"]

FONT = {  # 5-row block letters for the wordmark (each glyph a fixed width)
    "C": [" ▄▀▀▀▄", "█     ", "█     ", "█     ", " ▀▄▄▄▀"],
    "A": [" ▄▀▀▄ ", "█    █", "█▄▄▄▄█", "█    █", "█    █"],
    "T": ["▀▀██▀▀", "  ██  ", "  ██  ", "  ██  ", "  ██  "],
    "R": ["█▀▀▀▄ ", "█    █", "█▀▀▀▄ ", "█   ▀▄", "█    █"],
    "I": ["▀█▀", " █ ", " █ ", " █ ", "▄█▄"],
    "N": ["█▄   █", "█▀▄  █", "█  ▀▄█", "█    █", "█    █"],
}


def wordmark(text="CATRINA"):
    if ascii_mode():
        return [" C   A   T   R   I   N   A ".center(W)]
    rows = ["", "", "", "", ""]
    for ch in text:
        g = FONT[ch]
        wd = max(len(x) for x in g)
        for i in range(5):
            rows[i] += g[i].ljust(wd) + "  "
    wd = max(len(r) for r in rows)
    pad = (W - wd) // 2
    return [(" " * pad + r).rstrip() for r in rows]


# ---------------------------------------------------------------------------------------------------- frames
def _box_chars(double=True):
    if ascii_mode():
        return dict(tl="+", tr="+", bl="+", br="+", h="=" if double else "-", v="|", ml="+", mr="+")
    if double:
        return dict(tl="╔", tr="╗", bl="╚", br="╝", h="═", v="║", ml="╟", mr="╢")
    return dict(tl="┌", tr="┐", bl="└", br="┘", h="─", v="│", ml="├", mr="┤")


def frame(lines, width=W - 2, title=None, double=True, indent=1, center=False, rule_char=None):
    """Lines inside a frame; a line equal to None draws a separator."""
    b = _box_chars(double)
    inner = width - 2
    pad = " " * indent
    top = b["tl"] + b["h"] * inner + b["tr"]
    if title:
        t = f" {title} "
        top = b["tl"] + b["h"] * 2 + t + b["h"] * max(0, inner - 2 - len(t)) + b["tr"]
    out = [pad + top]
    for ln in lines:
        if ln is None:
            sep = _a("─", "-")
            out.append(pad + b["ml"] + sep * inner + b["mr"])
            continue
        txt = ln.center(inner - 2) if center else ln
        for piece in _wrap(txt, inner - 2):
            out.append(pad + b["v"] + " " + piece.ljust(inner - 2) + " " + b["v"])
    out.append(pad + b["bl"] + b["h"] * inner + b["br"])
    return out


def _wrap(text, width):
    if len(text) <= width:
        return [text]
    lead = len(text) - len(text.lstrip())
    words, lines, cur = text.split(" "), [], ""
    for w_ in words:
        if len(cur) + len(w_) + 1 > width and cur.strip():
            lines.append(cur)
            cur = " " * (lead + 2) + w_
        else:
            cur = (cur + " " + w_) if cur else w_
    lines.append(cur)
    return lines


def section(title, number=None):
    """Header of a major section: the talud-tablero profile around the title."""
    t = f"{number}  {title.upper()}" if number is not None else title.upper()
    if ascii_mode():
        return ["", "_/" + "=" * (W - 4) + "\\_", ("| " + t + " |").center(W), " \\" + "=" * (W - 4) + "/"]
    steps_l, steps_r = "▁▂▃▅▆▇█", "█▇▆▅▃▂▁"
    mid = f" {t} "
    side = (W - len(mid) - 2 * len(steps_l)) // 2
    line = "▔" * side + steps_l + mid + steps_r + "▔" * (W - side - len(mid) - 2 * len(steps_l))
    return ["", thin_fret(), line[:W], ""]


def subsection(title):
    t = title
    if ascii_mode():
        return ["", f"--- {t} " + "-" * max(3, W - len(t) - 6)]
    return ["", f"▐▌ {t} " + "─" * max(3, W - len(t) - 5)]


# ---------------------------------------------------------------------------------------------------- data
def table(headers, rows, aligns=None, width=None, double=False):
    """A table with box-drawing rules; aligns: 'l', 'r' or 'c' per column."""
    n = len(headers)
    aligns = aligns or ["l"] + ["r"] * (n - 1)
    cells = [[str(c) for c in r] for r in rows]
    wid = [max([len(str(headers[i]))] + [len(r[i]) for r in cells]) for i in range(n)]
    b = _box_chars(double)
    h, v = b["h"], b["v"]
    cross = _a("┼", "+")
    top_t, bot_t = _a("┬", "+"), _a("┴", "+")

    def fmt(r):
        out = []
        for i, c in enumerate(r):
            out.append(c.rjust(wid[i]) if aligns[i] == "r" else c.center(wid[i]) if aligns[i] == "c" else c.ljust(wid[i]))
        return " " + v + " " + f" {v} ".join(out) + " " + v
    L = [" " + b["tl"] + top_t.join(h * (w_ + 2) for w_ in wid) + b["tr"], fmt(headers),
         " " + b["ml"] + cross.join(_a("─", "-") * (w_ + 2) for w_ in wid) + b["mr"]]
    L += [fmt(r) for r in cells]
    L.append(" " + b["bl"] + bot_t.join(h * (w_ + 2) for w_ in wid) + b["br"])
    return L


def bar(value, vmax, width=30):
    """Horizontal bar with eighth-block resolution."""
    if vmax <= 0:
        return ""
    f = max(0.0, min(1.0, value / vmax)) * width
    if ascii_mode():
        return "#" * int(round(f))
    full = int(f)
    eighths = "▏▎▍▌▋▊▉"
    rest = int((f - full) * 8)
    return "█" * full + (eighths[rest - 1] if rest > 0 else "")


def sparkline(values, width=40, log=True):
    """A one-line chart (eight levels), e.g. of the SCF gradient on a log scale."""
    vals = [v for v in values if v is not None and (v > 0 or not log)]
    if not vals:
        return ""
    if log:
        vals = [math.log10(v) for v in vals]
    if len(vals) > width:
        step = len(vals) / width
        vals = [vals[int(i * step)] for i in range(width)]
    lo, hi = min(vals), max(vals)
    chars = "_.-=+*#@" if ascii_mode() else "▁▂▃▄▅▆▇█"
    if hi - lo < 1e-12:
        return chars[3] * len(vals)
    return "".join(chars[int((v - lo) / (hi - lo) * 7.999)] for v in vals)


def mark(ok):
    if ok is None:
        return _a("◇", "o")
    return _a("✔", "+") if ok else _a("✘", "x")


# ---------------------------------------------------------------------------------------------------- banner
def banner(program, job, version, build, cites=None):
    L = []
    L += fret()
    L.append("")
    sun = SUN_A if ascii_mode() else SUN_U
    pyr = PYRAMID_A if ascii_mode() else PYRAMID_U
    L += [s.center(W).rstrip() for s in sun]
    L += [p.center(W).rstrip() for p in pyr]
    L.append("")
    L += wordmark()
    L.append("")
    L += frame(["Chemical Atoms via Topology:", "Relativistic Integration and Numerical Analysis", "",
                f"Program version {version}   {_a('·', '-')}   build {build}",
                f"Module: {program}", f"({job})" if job else ""], center=True)
    L.append("")
    if cites:
        L.append(" Built on (please cite them too; the full list is at the end of this file):")
        for name, what in cites:
            L.append(f"   {name:<44s}: {what}")
        L.append("")
    return L


def closing(ok, runtime):
    msg = "CATRINA TERMINATED NORMALLY" if ok else "CATRINA TERMINATED WITH ERRORS"
    L = [""] + fret()
    L += frame([msg, f"TOTAL RUN TIME: {runtime}"], width=70, indent=(W - 70) // 2, center=True)
    return L


# ---------------------------------------------------------------------------------------------------- amoxtli
def _e(x, nd=10):
    return "—" if x is None else f"{x:.{nd}f}"


def corr_methods(out):
    """{method: record} for one (key 'correlation') or several (key 'correlation_methods') correlated methods."""
    cm = out.get("correlation_methods")
    if cm:
        return dict(cm)
    c = out.get("correlation")
    if isinstance(c, dict) and "e_corr" in c:
        return {c.get("method", "correlation"): c}
    return {}


def certificate_items(out, args=None):
    """What a catrina-scf run checked, against what threshold, and what it did not check (with the tool that would).
    Each item: (checked: True/False/None, what, value, note)."""
    items = []
    cv = out.get("convergence") or {}
    req, rea = cv.get("requested") or {}, cv.get("reached") or {}
    if cv:
        ok = cv.get("state") == "converged_strict"
        items.append((ok, "SCF energy change", f"{rea.get('energy_change_Eh', float('nan')):.1e} Eh",
                      f"threshold {req.get('energy_change_Eh', float('nan')):.0e}"))
        items.append((ok, "SCF orbital gradient", f"{rea.get('max_gradient', float('nan')):.1e}",
                      f"threshold {req.get('max_gradient', float('nan')):.0e}; state {cv.get('state')}"))
    else:
        items.append((bool(out.get("converged")), "SCF convergence", str(out.get("converged")), ""))
    s2 = out.get("s2")
    if isinstance(s2, (int, float)) and s2 == s2:
        mult = ((out.get("molecule") or {}).get("multiplicity") or 1)
        s = (mult - 1) / 2
        dev = s2 - s * (s + 1)
        items.append((abs(dev) < 0.1, "spin contamination <S^2> - S(S+1)", f"{dev:+.4f}", "below 0.1 accepted"))
    g = out.get("geometry") or {}
    if "frequencies_cm1" in g:
        nimag = sum(1 for f in g["frequencies_cm1"] if f < 0)
        items.append((nimag == 0, "stationary point is a minimum", f"{nimag} imaginary frequencies",
                      "harmonic frequencies"))
    for name, c in corr_methods(out).items():
        ch = c.get("correlation_character") or {}
        fl = ch.get("flags") or []
        items.append((not fl, f"single-reference character ({name})",
                      ", ".join(fl) if fl else "no warning flag", "T1/D1/NOON diagnostics"))
    items.append((None, "basis-set convergence", "not checked", "catrina-cbs extrapolates over a basis series"))
    if out.get("method") in ("rhf", "uhf", "rks", "uks", "ghf", "gks"):
        items.append((None, "SCF stability (lowest solution)", "not checked",
                      "restart from another guess, or --method ghf for symmetry breaking"))
    if out.get("hamiltonian") in (None, "nr"):
        items.append((None, "relativistic effects", "not included", "--hamiltonian sfx2c1e / x2c1e, --method dhf"))
    rep = out.get("four_component_representation")
    if rep and rep != "none (no small component)":
        items.append((True, "four-component representation", str(rep)[:60], ""))
    return items


def amoxtli(out, args=None, files=(), timings=(), warnings=()):
    """The final summary of a catrina-scf run: the codex of what happened."""
    L = section("Amoxtli: the codex of this calculation")
    L.append("  amoxtli (Nahuatl): the painted book of the tlahcuiloque, the painter-scribes")
    L.append("")
    mol = out.get("molecule") or {}
    syms = mol.get("symbols") or []
    from collections import Counter
    formula = "".join(f"{s}{n if n > 1 else ''}" for s, n in sorted(Counter(syms).items()))
    te = out.get("two_electron")
    te = (te.get("mode", "") + (f", {te['algorithm']}" if te.get("algorithm") else "")) if isinstance(te, dict) else (te or "")
    what = [f"system        {formula or '?'}   charge {mol.get('charge', 0)}   multiplicity {mol.get('multiplicity', 1)}",
            f"method        {str(out.get('method', '?')).upper()}" + (f" / {out['xc']}" if out.get("xc") else "")
            + f"   Hamiltonian {out.get('hamiltonian', 'nr')}",
            f"integrals     {te}",
            f"basis         {getattr(args, 'basis', '') if args is not None else ''}"]
    L += frame(what, title="WHAT WAS COMPUTED")
    L.append("")
    rows = [["SCF total energy", _e(out.get("e_tot")), "Eh"]]
    for name, c in corr_methods(out).items():
        rows.append([f"{name.upper()} correlation", _e(c.get("e_corr")), "Eh"])
        rows.append([f"{name.upper()} total", _e(c.get("e_total")), "Eh"])
    fr = out.get("frontier_orbitals") or {}
    if fr.get("gap_ev") is not None:
        rows.append(["HOMO-LUMO gap", f"{fr['gap_ev']:.4f}", "eV"])
    th = (out.get("geometry") or {}).get("thermochemistry") or {}
    if th:
        rows.append([f"Gibbs free energy ({th.get('temperature_K', 298.15):.2f} K)", _e(th.get("gibbs_free_energy")), "Eh"])
        rows.append(["zero-point energy", _e(th.get("zpe"), 6), "Eh"])
    L += table(["quantity", "value", "unit"], rows, ["l", "r", "l"])
    L.append("")
    hist = out.get("history") or []
    grads = [h.get("max_gradient") for h in hist if isinstance(h, dict)]
    if grads:
        sp = sparkline(grads, 48)
        L.append(f"  SCF convergence  |g| {grads[0]:.1e} {sp} {grads[-1]:.1e}   ({len(grads)} iterations)")
        L.append("")
    items = certificate_items(out, args)
    cert = []
    for ok, what_, val, note in items:
        cert.append(f"{mark(ok)}  {what_:<36s} {val}")
        if note:
            cert.append(f"      {_a('↳', '>')} {note}")
    L += frame(cert, title=f"CERTIFICATE  {mark(True)} checked and passed   {mark(False)} failed   {mark(None)} not checked")
    if timings:
        L.append("")
        tot = max(t for _n, t in timings) or 1.0
        L += subsection("time")
        for n, t in timings:
            L.append(f"   {n:<28s} {t:9.2f} s  {bar(t, tot, 30)}")
    if files:
        L += subsection("files of this run")
        for p, what_ in files:
            L.append(f"   {p}   {_a('·', '-')} {what_}")
    if warnings:
        L += subsection(f"{len(warnings)} warning(s), detailed below")
    return L


# ---------------------------------------------------------------------------------------------------- reports
def cbs_report(res):
    L = section("Complete-basis-set extrapolation")
    pts = res.get("points") or {}
    rows = []
    for k in sorted(pts, key=lambda x: int(x)):
        es, ec = pts[k]
        rows.append([f"X = {k}", f"{es:.10f}", "—" if ec is None else f"{ec:.10f}",
                     f"{es + (ec or 0):.10f}"])
    rows.append(["CBS", f"{res['scf_cbs']:.10f}", "—" if res.get("corr_cbs") is None else f"{res['corr_cbs']:.10f}",
                 f"{res['total_cbs']:.10f}"])
    L += table(["basis", "E(SCF) / Eh", "E(corr) / Eh", "E(total) / Eh"], rows)
    L.append(f"  SCF: {res['scf_scheme']}   correlation: {res['corr_scheme']}"
             + (f" (beta = {res.get('beta')})" if res.get("beta") else "")
             + f"   increment over the largest basis: {res['extrapolation_increment'] * 627.509474:+.3f} kcal/mol")
    return "\n".join(L)


def cp_report(res):
    L = section("Interaction energy and counterpoise correction")
    L.append(f"  {res.get('structure', '')}   fragments {res.get('fragments', '')}   {res.get('method', '').upper()}"
             f"/{res.get('basis', '')}" + (f" + {res['correlation']}" if res.get("correlation") else "")
             + (f"   frozen core {res.get('frozen_core')}" if res.get("correlation") else ""))
    rows = []
    for k in res.get("levels", []):
        r = res[k]
        rows.append([k, f"{r['dE_uncorrected_kcal']:.3f}", f"{r['dE_cp_kcal']:.3f}", f"{r['bsse_kcal']:.3f}"])
    L += table(["level", "dE uncorrected", "dE counterpoise", "BSSE"], rows)
    L.append("  kcal/mol; BSSE = [E_A(A) - E_A(AB)] + [E_B(B) - E_B(AB)] (Boys & Bernardi 1970)")
    return "\n".join(L)


def rate_report(res):
    L = section("Rate constants (transition-state theory)")
    L.append(f"  molecularity {res['molecularity']}   barrier (ZPE corrected) V1 = {res['V1_kcal']:.3f} kcal/mol"
             + (f"   reverse V2 = {res['V2_kcal']:.3f}" if res.get("V2_kcal") is not None else "")
             + f"   imaginary frequency {abs(res['imaginary_cm1']):.1f}i cm-1")
    rows = []
    for r in res["rows"]:
        rows.append([f"{r['T']:.2f}", f"{r['dG_kcal']:.3f}", f"{r['k_tst']:.4e}",
                     f"{r['kappa_wigner']:.4f}" if r.get("kappa_wigner") else "—",
                     f"{r['kappa_eckart']:.4f}" if r.get("kappa_eckart") else "—",
                     f"{r['k_eckart']:.4e}" if r.get("k_eckart") else "—"])
    L += table(["T / K", ("dG(TS) kcal/mol" if ascii_mode() else "dG‡ kcal/mol"), f"k(TST) {res['units']}", "kappa Wigner", "kappa Eckart", "k(Eckart)"], rows)
    ks = [r["k_eckart"] or r["k_tst"] for r in res["rows"]]
    if len(ks) > 2:
        L.append(f"  log k against T   {sparkline(ks, 40)}")
    return "\n".join(L)
