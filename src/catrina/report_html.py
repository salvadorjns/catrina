"""The HTML report of a catrina-scf run (<name>_report.html): the same Amoxtli as the end of the .log, with the
full design - the palette of the codices (cochineal, Maya blue, jade, gold, ochre, obsidian on amate paper), the
xicalcoliuhqui stepped fret as an SVG band, a talud-tablero pyramid under the sun, the SCF convergence drawn as an
SVG chart, and the certificate of what was checked. One self-contained file, no external resources.
"""
from __future__ import annotations

import datetime as _dt
import html
import math
from pathlib import Path

CSS = """
:root{--amate:#F3E6CC;--amate2:#E9D6B0;--ink:#2A1E17;--grana:#9B1B30;--maya:#1F7A9C;--jade:#2E8B57;
--oro:#C9961A;--ocre:#B5651D;--obsidiana:#1B1B1F;--muted:#6E5A48}
*{box-sizing:border-box}body{margin:0;background:var(--amate);color:var(--ink);
font:15px/1.5 "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif}
.page{max-width:980px;margin:0 auto;padding:0 28px 48px}
.fret{height:36px;background:url("data:image/svg+xml;utf8,FRET") repeat-x;background-size:72px 36px}
header{padding:18px 0 10px;display:grid;grid-template-columns:200px 1fr;gap:26px;align-items:center}
h1{font:700 40px/1.05 "Gill Sans","Trebuchet MS",sans-serif;letter-spacing:.32em;margin:0;color:var(--grana)}
.tag{color:var(--muted);font-style:italic;margin:.3em 0 0}
h2{font:700 15px "Gill Sans","Trebuchet MS",sans-serif;letter-spacing:.18em;text-transform:uppercase;color:var(--maya);
border-bottom:2px solid var(--oro);padding-bottom:4px;margin:34px 0 12px}
.card{background:var(--amate2);border:1px solid #CBB48A;border-radius:6px;padding:14px 18px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{text-align:left;font:600 12px "Gill Sans","Trebuchet MS",sans-serif;letter-spacing:.08em;color:var(--muted);
text-transform:uppercase;border-bottom:1px solid #CBB48A;padding:6px 8px}
td{padding:6px 8px;border-bottom:1px solid #E1CDA6}td.n{text-align:right;font-family:"DejaVu Sans Mono",Menlo,monospace}
.cert li{list-style:none;padding:5px 0 5px 30px;position:relative;border-bottom:1px dashed #D6C19A}
.cert li:before{position:absolute;left:4px;top:4px;font:700 16px sans-serif}
.ok:before{content:"\\2714";color:var(--jade)}.bad:before{content:"\\2718";color:var(--grana)}
.no:before{content:"\\25C7";color:var(--ocre)}.note{color:var(--muted);font-size:13px}
ul.cert{margin:0;padding:0}.kv{display:grid;grid-template-columns:150px 1fr;gap:4px 14px}
.kv b{font:600 12px "Gill Sans","Trebuchet MS",sans-serif;letter-spacing:.08em;color:var(--muted);text-transform:uppercase}
.bar{height:10px;background:var(--oro);border-radius:2px}
footer{margin-top:40px;color:var(--muted);font-size:13px;text-align:center}
.legend span{margin-right:16px}.mono{font-family:"DejaVu Sans Mono",Menlo,monospace;font-size:13px}
"""

def fret_svg(px=3):
    """The xicalcoliuhqui tile of the log (catrina.log_beauty._FRET_PIXELS), one rectangle per pixel."""
    from catrina.log_beauty import _FRET_PIXELS as P
    w, h = len(P[0]) * px, len(P) * px
    pad = 2 * px
    rects = "".join(f"<rect x='{x * px}' y='{y * px + pad}' width='{px}' height='{px}'/>"
                    for y, row in enumerate(P) for x, c in enumerate(row) if c == "#")
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h + 2 * pad}' viewBox='0 0 {w} {h + 2 * pad}'>"
            f"<rect width='{w}' height='{h + 2 * pad}' fill='#9B1B30'/><g fill='#F3E6CC'>{rects}</g></svg>")


PYRAMID_SVG = """<svg viewBox="0 0 200 150" width="200" height="150" aria-hidden="true">
<g fill="#C9961A"><circle cx="100" cy="30" r="14"/>
<g stroke="#C9961A" stroke-width="3">
<line x1="100" y1="6" x2="100" y2="0"/><line x1="76" y1="30" x2="68" y2="30"/><line x1="124" y1="30" x2="132" y2="30"/>
<line x1="83" y1="13" x2="78" y2="8"/><line x1="117" y1="13" x2="122" y2="8"/></g></g>
<g fill="#9B1B30"><rect x="86" y="52" width="28" height="14"/><rect x="66" y="66" width="68" height="6"/>
<rect x="70" y="72" width="60" height="16"/><rect x="48" y="88" width="104" height="6"/>
<rect x="52" y="94" width="96" height="18"/><rect x="26" y="112" width="148" height="6"/>
<rect x="30" y="118" width="140" height="20"/><rect x="6" y="138" width="188" height="8"/></g>
<g fill="#E9D6B0"><rect x="76" y="76" width="48" height="8"/><rect x="58" y="98" width="84" height="10"/>
<rect x="36" y="122" width="128" height="12"/></g>
<rect x="94" y="56" width="12" height="10" fill="#1B1B1F"/></svg>"""


def _e(x, nd=10):
    return "&mdash;" if x is None else f"{x:.{nd}f}"


def convergence_svg(hist, w=900, h=260):
    """SVG chart of log10 max|g| per SCF iteration (one series; thin line, markers, recessive grid)."""
    pts = [(i + 1, hh.get("max_gradient")) for i, hh in enumerate(hist) if isinstance(hh, dict)
           and hh.get("max_gradient")]
    if len(pts) < 2:
        return ""
    xs, ys = [p[0] for p in pts], [math.log10(p[1]) for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = math.floor(min(ys)), math.ceil(max(ys))
    L, R, T, B = 60, 20, 16, 40

    def X(v):
        return L + (v - x0) / max(1, x1 - x0) * (w - L - R)

    def Y(v):
        return T + (y1 - v) / max(1e-9, y1 - y0) * (h - T - B)
    g = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="SCF convergence">']
    for k in range(int(y0), int(y1) + 1):
        g.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="#D6C19A" stroke-width="1"/>')
        g.append(f'<text x="{L - 8}" y="{Y(k) + 4:.1f}" font-size="11" text-anchor="end" fill="#6E5A48">1e{k}</text>')
    step = max(1, (x1 - x0) // 10)
    for v in range(x0, x1 + 1, step):
        g.append(f'<text x="{X(v):.1f}" y="{h - B + 18}" font-size="11" text-anchor="middle" fill="#6E5A48">{v}</text>')
    g.append(f'<text x="{(L + w - R) / 2}" y="{h - 4}" font-size="12" text-anchor="middle" fill="#6E5A48">'
             f'iteration</text>')
    g.append(f'<text x="14" y="{(T + h - B) / 2}" font-size="12" text-anchor="middle" fill="#6E5A48" '
             f'transform="rotate(-90 14 {(T + h - B) / 2})">max |orbital gradient|</text>')
    path = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
    g.append(f'<path d="{path}" fill="none" stroke="#1F7A9C" stroke-width="2"/>')
    for x, y, (_i, val) in zip(xs, ys, pts):
        g.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="#1F7A9C" stroke="#F3E6CC" stroke-width="2">'
                 f'<title>iteration {x}: {val:.2e}</title></circle>')
    g.append("</svg>")
    return "".join(g)


def write(path, out, args=None, files=(), timings=(), warnings=()):
    from catrina import log_beauty as LB
    import catrina
    mol = out.get("molecule") or {}
    from collections import Counter
    syms = mol.get("symbols") or []
    formula = "".join(f"{s}<sub>{n}</sub>" if n > 1 else s for s, n in sorted(Counter(syms).items()))
    esc = html.escape
    rows = [("SCF total energy", _e(out.get("e_tot")), "E<sub>h</sub>")]
    for name, c in LB.corr_methods(out).items():
        rows += [(f"{esc(name.upper())} correlation energy", _e(c.get("e_corr")), "E<sub>h</sub>"),
                 (f"{esc(name.upper())} total energy", _e(c.get("e_total")), "E<sub>h</sub>")]
    fr = out.get("frontier_orbitals") or {}
    if fr.get("gap_ev") is not None:
        rows.append(("HOMO&ndash;LUMO gap", f"{fr['gap_ev']:.4f}", "eV"))
    th = (out.get("geometry") or {}).get("thermochemistry") or {}
    if th:
        rows.append((f"Gibbs free energy ({th.get('temperature_K', 298.15):.2f} K)", _e(th.get("gibbs_free_energy")),
                     "E<sub>h</sub>"))
    items = LB.certificate_items(out, args)
    cls = {True: "ok", False: "bad", None: "no"}
    cert = "".join(f'<li class="{cls[ok]}"><b>{esc(w_)}</b> &nbsp; {esc(v)}'
                   + (f' <span class="note">&mdash; {esc(n)}</span>' if n else "") + "</li>"
                   for ok, w_, v, n in items)
    tot = max([t for _n, t in timings] or [1.0]) or 1.0
    tim = "".join(f"<tr><td>{esc(n)}</td><td class='n'>{t:.2f} s</td><td style='width:55%'><div class='bar' "
                  f"style='width:{100 * t / tot:.1f}%'></div></td></tr>" for n, t in timings)
    fil = "".join(f"<tr><td class='mono'>{esc(str(p))}</td><td>{esc(w_)}</td></tr>" for p, w_ in files)
    warn = "".join(f"<li class='bad'>{esc(w_)}</li>" for w_ in warnings)
    try:
        from catrina._build import build
        bid = build()
    except Exception:
        bid = "unknown"
    css = CSS.replace("FRET", fret_svg().replace("#", "%23").replace("<", "%3C").replace(">", "%3E")
                      .replace('"', "'"))
    te = out.get("two_electron")
    te = (te.get("mode", "") + (f", {te['algorithm']}" if te.get("algorithm") else "")) if isinstance(te, dict) else (te or "")
    basis = esc(str(getattr(args, "basis", "") or "")) if args is not None else ""
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CATRINA {formula} report</title>
<style>{css}</style></head><body><div class="fret"></div><div class="page">
<header>{PYRAMID_SVG}<div><h1>CATRINA</h1>
<p class="tag">Amoxtli &mdash; the codex of this calculation. In Nahuatl, the amoxtli is the folded book in which
the tlahcuiloque, the painter-scribes, recorded what was known.</p></div></header>
<h2>What was computed</h2><div class="card kv">
<b>system</b><span>{formula} &nbsp; charge {mol.get('charge', 0)} &nbsp; multiplicity {mol.get('multiplicity', 1)}</span>
<b>method</b><span>{esc(str(out.get('method', '?')).upper())}{(' / ' + esc(str(out['xc']))) if out.get('xc') else ''}</span>
<b>Hamiltonian</b><span>{esc(str(out.get('hamiltonian', 'nr')))}</span>
<b>integrals</b><span>{esc(te)}</span>
<b>basis</b><span>{basis}</span>
<b>program</b><span>CATRINA {esc(catrina.__version__)}, build {esc(bid)}, {_dt.datetime.now():%Y-%m-%d %H:%M}</span></div>
<h2>Energies</h2><div class="card"><table><tr><th>quantity</th><th style="text-align:right">value</th><th>unit</th></tr>
{''.join(f"<tr><td>{a}</td><td class='n'>{b}</td><td>{c}</td></tr>" for a, b, c in rows)}</table></div>
<h2>Convergence of the self-consistent field</h2><div class="card">{convergence_svg(out.get('history') or [])}</div>
<h2>Certificate: what was checked, and what was not</h2><div class="card">
<p class="legend"><span>&#10004; checked and passed</span><span>&#10008; checked and failed</span>
<span>&#9671; not checked (and how to check it)</span></p><ul class="cert">{cert}</ul></div>
{f'<h2>Warnings</h2><div class="card"><ul class="cert">{warn}</ul></div>' if warn else ''}
{f'<h2>Time</h2><div class="card"><table>{tim}</table></div>' if tim else ''}
{f'<h2>Files</h2><div class="card"><table>{fil}</table></div>' if fil else ''}
<footer>Hecho en M&eacute;xico &middot; CATRINA {esc(catrina.__version__)}</footer>
</div><div class="fret"></div></body></html>"""
    Path(path).write_text(doc, encoding="utf-8")
    return Path(path)
