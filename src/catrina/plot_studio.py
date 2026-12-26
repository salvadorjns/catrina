"""Plot Studio: publication figures from CATRINA results (catrina-scf JSON) with matplotlib.

Figures: broadened spectra (UV-Vis from TDDFT/EOM, IR, Raman) with stick lines, SCF convergence, MD energies
and temperature, NEVPT2/correlation class bar charts. Style presets set the figure size for one- and two-column
journal layouts or slides, fonts, thin marks and a recessive grid; series use a fixed colour-blind-checked
categorical order (one colour per series, never cycled). Export to PNG, SVG or PDF.

Several result files: ``--panels`` stacks one panel per file (shared x axis, panel letters (a), (b), ...);
``--overlay`` draws them as series of one axis (up to 8, in the fixed colour order; a legend names each file).
Every exported figure carries provenance metadata (CATRINA version, figure kind and settings, the SHA-256 of
each input file) in the file itself (PNG text chunks, PDF Keywords/Subject, SVG Description) and in a sidecar
``<figure>.meta.json``.
"""
from __future__ import annotations

import json

import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2 = "#191919", "#666666"
STYLES = {
    "journal-1col": {"size": (3.35, 2.5), "font": 8},
    "journal-2col": {"size": (7.0, 3.2), "font": 9},
    "presentation": {"size": (10.0, 5.6), "font": 14},
}
HARTREE_EV = 27.211386245988


def _style_axes(ax, fs):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(TEXT2); ax.spines[k].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=fs, width=0.8)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def _figure(style, ax=None):
    if ax is not None:
        return ax.figure, ax, STYLES[style]["font"]
    from matplotlib.figure import Figure
    st = STYLES[style]
    fig = Figure(figsize=st["size"], dpi=150, layout="constrained")
    ax = fig.add_subplot(111)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(TEXT2); ax.spines[k].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=st["font"], width=0.8)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax, st["font"]


NORMALIZATIONS = ("peak", "area", "none")


def _default_fwhm(kind):
    return 0.3 if kind == "uvvis" else 20.0


def _check_fwhm(fwhm, kind):
    """None means the default width; zero or negative widths are refused (no silent replacement)."""
    if fwhm is None:
        return _default_fwhm(kind)
    fwhm = float(fwhm)
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError(f"FWHM must be a positive number (got {fwhm})")
    return fwhm


def broaden(x0, y0, grid, fwhm, shape="gaussian"):
    """Sum of line profiles of height y0 (unit peak). Times the area of a unit-peak profile (s*sqrt(2 pi) for a
    Gaussian, pi*FWHM/2 for a Lorentzian) it is the area-normalized density; see plot_spectrum(normalization)."""
    x0, y0 = np.asarray(x0, float), np.asarray(y0, float)
    if shape == "lorentzian":
        g = fwhm / 2
        return np.sum(y0[:, None] * g ** 2 / ((grid[None, :] - x0[:, None]) ** 2 + g ** 2), axis=0)
    s = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.sum(y0[:, None] * np.exp(-0.5 * ((grid[None, :] - x0[:, None]) / s) ** 2), axis=0)


def spectrum_data(results, kind):
    """(positions, intensities, x label, y label) from a catrina-scf result dictionary."""
    if kind == "uvvis":
        ex = results["excited_states"]
        e, f = np.asarray(ex["energies_ev"]), np.asarray(ex["oscillator_strengths"])
        return e, f, "Excitation energy (eV)", "Oscillator strength"
    g = results["geometry"]
    w = np.asarray(g["frequencies_cm1"])
    if kind == "ir":
        return w, np.asarray(g["ir_intensities_km_mol"]), "Wavenumber (cm$^{-1}$)", "IR intensity (km mol$^{-1}$)"
    if kind == "raman":
        return w, np.asarray(g["raman_activities_A4_amu"]), "Wavenumber (cm$^{-1}$)", "Raman activity (Å$^4$ amu$^{-1}$)"
    raise ValueError(kind)


def _profile_area(fwhm, shape):
    return np.pi * fwhm / 2 if shape == "lorentzian" else fwhm / (2 * np.sqrt(2 * np.log(2))) * np.sqrt(2 * np.pi)


def spectrum_curve(x, y, grid, fwhm, shape="gaussian", normalization="peak"):
    """The broadened curve: 'peak' scales it so that its maximum is the largest stick (a picture: areas are not
    comparable between spectra); 'area' makes each line a profile whose area is its intensity (y unit per x
    unit: integrable, comparable); 'none' sums unit-peak profiles (heights add where lines overlap)."""
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
    curve = broaden(x, y, grid, fwhm, shape)
    if normalization == "area":
        return curve / _profile_area(fwhm, shape)
    if normalization == "peak":
        return curve * ((y.max() / curve.max()) if curve.max() > 0 else 1.0)
    return curve


def plot_spectrum(results, kind="ir", style="journal-1col", fwhm=None, shape="gaussian", sticks=True, ax=None,
                  color=None, label=None, xlim=None, normalization="peak"):
    x, y, xl, yl = spectrum_data(results, kind)
    if x.size == 0:
        raise ValueError(f"no {kind} lines in the result")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError(f"{kind}: non-finite line positions or intensities")
    fwhm = _check_fwhm(fwhm, kind)
    fig, ax, fs = _figure(style, ax)
    lo, hi = xlim or (max(0.0, x.min() - 4 * fwhm), x.max() + 4 * fwhm)
    grid = np.linspace(lo, hi, 2000)
    curve = spectrum_curve(x, y, grid, fwhm, shape, normalization)
    if normalization == "area":
        yl = yl + " per " + (xl.split("(")[-1].rstrip(")") if "(" in xl else "x unit")
    ax.plot(grid, curve, color=color or SERIES[0], linewidth=1.5,
            label=label or f"{shape}, FWHM {fwhm:g}" + ("" if normalization == "peak" else f", {normalization}"))
    if sticks:
        ax.vlines(x, 0, y, color=color or TEXT2, linewidth=0.8, alpha=0.7 if color else 1.0,
                  label=None if label else "transitions")
    ax.set_xlim(lo, hi); ax.set_ylim(0, None)
    ax.set_xlabel(xl, fontsize=fs, color=TEXT); ax.set_ylabel(yl, fontsize=fs, color=TEXT)
    if kind in ("ir", "raman") and not ax.xaxis_inverted():
        ax.invert_xaxis()
    ax.legend(fontsize=fs - 1, frameon=False, labelcolor=TEXT)
    return fig


def _common_xlim(results_list, kind, fwhm):
    fwhm = _check_fwhm(fwhm, kind)
    xs = [spectrum_data(r, kind)[0] for r in results_list]
    return max(0.0, min(x.min() for x in xs) - 4 * fwhm), max(x.max() for x in xs) + 4 * fwhm


def plot_many(results_list, names, kind, style="journal-2col", mode="panels", fwhm=None, shape="gaussian",
              normalization="peak"):
    """Several result files: one panel each (shared x axis, letters (a), (b), ...) or overlaid series."""
    from matplotlib.figure import Figure
    if len(results_list) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} files per figure (one colour each)")
    st = STYLES[style]
    fs = st["font"]
    spectral = kind in ("uvvis", "ir", "raman")
    xlim = _common_xlim(results_list, kind, fwhm) if spectral else None
    if mode == "overlay":
        fig, ax, _ = _figure(style)
        for k, (r, nm) in enumerate(zip(results_list, names)):
            if not spectral:
                raise ValueError("--overlay: spectra only (uvvis, ir, raman)")
            plot_spectrum(r, kind, style, fwhm, shape, sticks=True, ax=ax, color=SERIES[k], label=nm, xlim=xlim,
                          normalization=normalization)
        return fig
    n = len(results_list)
    w, h = st["size"]
    fig = Figure(figsize=(w, h * (0.55 * n + 0.45)), dpi=150, layout="constrained")
    axes = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
    for k, (ax, r, nm) in enumerate(zip(axes, results_list, names)):
        _style_axes(ax, fs)
        if spectral:
            plot_spectrum(r, kind, style, fwhm, shape, ax=ax, color=SERIES[0], label=nm, xlim=xlim,
                          normalization=normalization)
        elif kind == "convergence":
            plot_convergence(r, style, ax=ax)
        else:
            plot_md(r, style, ax=ax)
        ax.text(0.01, 0.97, f"({chr(97 + k)})", transform=ax.transAxes, va="top", ha="left", fontsize=fs,
                color=TEXT, fontweight="bold")
        if k < n - 1:
            ax.set_xlabel("")
    return fig


def plot_convergence(results, style="journal-1col", ax=None):
    h = results["history"]
    fig, ax, fs = _figure(style, ax)
    it = [r["iteration"] for r in h]
    ax.semilogy(it, [max(r["max_gradient"], 1e-16) for r in h], color=SERIES[0], linewidth=1.5, marker="o",
                markersize=3, label="max |gradient|")
    # (iteration, |dE|) pairs: an exact 0 is a valid change (drawn at the floor), only missing or non-finite
    # values are left out, and each change stays at its own iteration
    pairs = [(r["iteration"], abs(float(r["dE"]))) for r in h
             if r.get("dE") is not None and np.isfinite(float(r["dE"]))]
    if pairs:
        ax.semilogy([p for p, _ in pairs], [max(d, 1e-16) for _, d in pairs], color=SERIES[1], linewidth=1.5,
                    marker="s", markersize=3, label="|ΔE| (Eh)")
    ax.set_xlabel("SCF iteration", fontsize=fs, color=TEXT)
    ax.set_ylabel("Convergence measure", fontsize=fs, color=TEXT)
    ax.legend(fontsize=fs - 1, frameon=False, labelcolor=TEXT)
    return fig


def plot_md(results, style="journal-2col", ax=None):
    md = results["md"]
    fig, ax, fs = _figure(style, ax)
    t = np.arange(len(md["etot"])) * md["dt_au"] * 2.4188843265857e-2
    e0 = md["etot"][0]
    for k, (key, lab) in enumerate((("epot", "potential"), ("ekin", "kinetic"), ("etot", "total"))):
        ax.plot(t, (np.asarray(md[key]) - (md["epot"][0] if key == "epot" else (0 if key == "ekin" else e0))) * 1e3,
                color=SERIES[k], linewidth=1.5, label=lab)
    ax.set_xlabel("Time (fs)", fontsize=fs, color=TEXT)
    ax.set_ylabel("Energy change (mEh)", fontsize=fs, color=TEXT)
    ax.legend(fontsize=fs - 1, frameon=False, labelcolor=TEXT)
    return fig


AXES = {"uvvis": ("excitation energy, eV", "oscillator strength (sticks); broadened curve scaled to the largest stick"),
        "ir": ("wavenumber, cm^-1 (unscaled harmonic)", "IR intensity, km/mol (sticks); broadened curve scaled to the largest stick"),
        "raman": ("wavenumber, cm^-1 (unscaled harmonic)", "Raman activity, A^4/amu (sticks); broadened curve scaled"),
        "convergence": ("SCF iteration", "convergence measure (energy change and gradient norm, Eh)"),
        "md": ("time, fs", "energy change relative to step 0, mEh")}


def provenance(inputs, kind, settings):
    """Provenance record of a figure: CATRINA and Matplotlib versions, fonts, kind, axis units, spectrum treatment
    (broadening shape and FWHM, frequency scale factor 1, curve normalization), settings, the SHA-256 of each input
    result file and the method/version recorded inside it."""
    import datetime
    import hashlib
    from pathlib import Path
    import matplotlib
    try:
        from catrina import __version__ as ver
    except Exception:  # pragma: no cover
        ver = "unknown"
    ins = []
    for p in inputs:
        raw = Path(p).read_bytes()
        rec = {"file": str(p), "sha256": hashlib.sha256(raw).hexdigest()}
        try:
            d = json.loads(raw)
            rec["result_method"] = {k: d.get(k) for k in ("method", "hamiltonian", "xc") if k in d}
            rec["result_e_tot_Eh"] = d.get("e_tot")
        except Exception:  # noqa: BLE001 - provenance of non-JSON inputs is the hash alone
            pass
        ins.append(rec)
    treat = {}
    if kind in ("uvvis", "ir", "raman"):
        treat = {"broadening": settings.get("shape", "gaussian"),
                 "fwhm": settings.get("fwhm") if settings.get("fwhm") is not None else _default_fwhm(kind),
                 "fwhm_unit": "eV" if kind == "uvvis" else "cm^-1", "frequency_scale_factor": 1.0,
                 "normalization": settings.get("normalization", "peak"),
                 "note": "harmonic, unscaled" if kind in ("ir", "raman") else "vertical excitations"}
    return {"generator": f"CATRINA Plot Studio {ver}", "kind": kind, "settings": settings,
            "axes": {"x": AXES[kind][0], "y": AXES[kind][1]} if kind in AXES else {},
            "spectrum_treatment": treat,
            "software": {"matplotlib": matplotlib.__version__, "font_family": list(matplotlib.rcParams["font.family"]),
                         "font_sans": list(matplotlib.rcParams["font.sans-serif"][:3])},
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "inputs": ins}


def save(fig, path, meta=None):
    """Write the figure; with ``meta`` the provenance goes into the file (PNG text chunks, PDF Subject/Keywords,
    SVG Description) and into <path>.meta.json."""
    path = str(path)
    ext = path.lower().rsplit(".", 1)[-1]
    md = None
    if meta is not None:
        js = json.dumps(meta, sort_keys=True)
        if ext == "png":
            md = {"Software": meta["generator"], "Description": js}
        elif ext == "pdf":
            md = {"Creator": meta["generator"], "Subject": f"CATRINA {meta['kind']} figure", "Keywords": js}
        elif ext == "svg":
            md = {"Creator": meta["generator"], "Description": js}
        with open(path + ".meta.json", "w") as fh:
            json.dump(meta, fh, indent=1)
    fig.savefig(path, dpi=300 if ext == "png" else None, metadata=md)
    return path


def main(argv=None):
    """catrina-plot: publication figures from a catrina-scf JSON file."""
    import argparse
    p = argparse.ArgumentParser(prog="catrina-plot", description=main.__doc__)
    p.add_argument("results", nargs="+", help="one or more catrina-scf JSON files")
    p.add_argument("--kind", required=True, choices=["uvvis", "ir", "raman", "convergence", "md"])
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--panels", action="store_true", help="one panel per file, shared x axis (default for several files)")
    grp.add_argument("--overlay", action="store_true", help="several files as series of one axis (spectra)")
    p.add_argument("--labels", default="", help="comma-separated series/panel names (default: file names)")
    p.add_argument("--no-metadata", action="store_true", help="do not embed provenance metadata")
    p.add_argument("--style", default="journal-1col", choices=list(STYLES))
    p.add_argument("--fwhm", type=float, default=None)
    p.add_argument("--shape", default="gaussian", choices=["gaussian", "lorentzian"])
    p.add_argument("--normalization", default="peak", choices=list(NORMALIZATIONS),
                   help="peak: curve maximum = largest stick (picture); area: each line's area = its intensity "
                        "(integrable, comparable between spectra); none: sum of unit-peak profiles")
    p.add_argument("--out", default=None, help="output file (.png, .svg or .pdf)")
    a = p.parse_args(argv)
    from pathlib import Path
    results = [json.load(open(f)) for f in a.results]
    names = a.labels.split(",") if a.labels else [Path(f).stem for f in a.results]
    if len(names) != len(results):
        p.error("--labels: one name per file")
    if len(results) > 1:
        fig = plot_many(results, names, a.kind, a.style, "overlay" if a.overlay else "panels", a.fwhm, a.shape,
                        a.normalization)
    elif a.kind in ("uvvis", "ir", "raman"):
        fig = plot_spectrum(results[0], a.kind, a.style, a.fwhm, a.shape, normalization=a.normalization)
    elif a.kind == "convergence":
        fig = plot_convergence(results[0], a.style)
    else:
        fig = plot_md(results[0], a.style)
    meta = None if a.no_metadata else provenance(a.results, a.kind, {
        "style": a.style, "fwhm": a.fwhm, "shape": a.shape, "normalization": a.normalization, "mode": "overlay" if a.overlay else
        ("panels" if len(results) > 1 else "single"), "labels": names})
    print(save(fig, a.out or f"catrina_{a.kind}.pdf", meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
