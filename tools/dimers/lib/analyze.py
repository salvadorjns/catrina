"""Analysis of what the bond-breaking campaign has produced so far (results/ of the campaign folder).

    python3 analyze.py RESULTS_DIR [OUT_DIR]          (./catrina-dimers.sh analyze writes ANALYSIS/)

It reads every job folder of results/ (<system>/<system>-<point>/<basis>_<family>-<level>/) and writes:

    values.csv     one row per number: system, point, R, basis, level, step, method, quantity, value
    pec_<sys>.csv  potential-energy curves: one column per (basis, level, method), one row per point
    bonds_<sys>.csv  bond critical point and delocalization index along the curve, per density
    CHECKS.txt     what looks right and what does not: coverage, failed or missing methods, internal
                   consistency of the energies, size and sign of the relativistic and QED terms, smoothness of
                   the curves, multireference diagnostics, symmetry of the QTAIM charges
    SUMMARY.md     the same in short, with the tables of the reference point

Nothing here changes the campaign; run it as often as you like.
"""
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def parse_job(path):
    """(system, point, basis, family, level) of a job folder results/SYS/SYS-POINT/BASIS_FAMILY-LEVEL."""
    job = os.path.basename(path.rstrip("/"))
    pdir = os.path.basename(os.path.dirname(path.rstrip("/")))
    sysn = os.path.basename(os.path.dirname(os.path.dirname(path.rstrip("/"))))
    m = re.match(r"^(dz|tz|qz|[a-z0-9]+)_(scalar|2c|4c)-(.+)$", job)
    if not m:
        return None
    point = pdir[len(sysn) + 1:] if pdir.startswith(sysn + "-") else pdir
    return sysn, point, m.group(1), m.group(2), m.group(3)


def bond_length(j):
    b = j.get("bond_analysis") or {}
    if b.get("R_angstrom") is not None:
        return float(b["R_angstrom"])
    mol = j.get("molecule") or {}
    c = mol.get("coords_bohr")
    if c and len(c) >= 2:
        d = math.dist(c[0], c[1])
        return d * 0.529177210903
    return None


def read_job(path):
    """Every number of one job folder: list of dicts."""
    key = parse_job(path)
    if key is None:
        return [], None
    sysn, point, basis, family, level = key
    rows, R = [], None

    def add(step, method, qty, val, note=""):
        v = _num(val)
        rows.append({"system": sysn, "point": point, "basis": basis, "family": family, "level": level,
                     "step": step, "method": method, "quantity": qty, "value": v if v is not None else "",
                     "note": note})

    for f in sorted(glob.glob(os.path.join(path, "*_scf.json"))):
        step = os.path.basename(f).split("__")[0]
        try:
            j = json.load(open(f))
        except Exception as exc:
            add(step, "", "unreadable", None, str(exc))
            continue
        R = R or bond_length(j)
        ref = (j.get("method") or "").lower()
        add(step, ref, "e_scf", j.get("e_tot"), "" if j.get("converged", True) else "SCF NOT converged")
        if j.get("converged") is False:
            add(step, ref, "scf_not_converged", 1)
        for m, c in (j.get("correlation_methods") or {}).items():
            if c.get("error"):
                add(step, m, "error", None, c["error"][:300])
                continue
            add(step, m, "e_total", c.get("e_total"))
            add(step, m, "e_corr", c.get("e_corr"))
            if c.get("e_triples") is not None:
                add(step, m, "e_triples", c["e_triples"])
            for d in ("T1_diagnostic", "D1_diagnostic", "D2_diagnostic"):
                if c.get(d) is not None:
                    add(step, m, d, c[d])
            ch = c.get("correlation_character") or {}
            for d in ("I_ND", "nondynamic_fraction", "M_diagnostic"):
                if ch.get(d) is not None:
                    add(step, m, d, ch[d])
            if c.get("e_nevpt2_correction") is not None:
                add(step, m, "pt2_correction", c["e_nevpt2_correction"])
        b = j.get("bond_analysis") or {}
        if b.get("bcp"):
            dens = b.get("density", "SCF")
            for q in ("rho", "laplacian", "H", "ELF", "ellipticity", "abs_V_over_G", "rho_small"):
                if b["bcp"].get(q) is not None:
                    add(step, dens, "bcp_" + q, b["bcp"][q])
            pa = b.get("partition") or {}
            for q in ("DI", "N_A", "N_B", "LI_A", "LI_B"):
                if pa.get(q) is not None:
                    add(step, dens, q, pa[q])
        elif "bond_analysis" in j:
            add(step, "", "bcp_missing", 1)
        # magnetic properties (step magnetic) and the induced current (step current)
        for i, v in enumerate((j.get("nmr_shielding_ppm") or {}).get("isotropic") or []):
            add(step, ref, "sigma_iso_%d_ppm" % (i + 1), v)
        mz = j.get("magnetizability_au") or {}
        if mz.get("isotropic") is not None:
            add(step, ref, "magnetizability_iso_au", mz["isotropic"])
        for row in j.get("nics") or []:
            add(step, ref, "NICS_iso_%s_ppm" % row.get("label", "point").replace(" ", "_"), row.get("NICS_iso_ppm"))
        for row in (j.get("spin_spin_couplings") or {}).get("pairs") or []:
            add(step, ref, "J_%s_Hz" % row.get("pair", "?"), row.get("J_iso_Hz"))
        for k, v in (j.get("hyperfine_nr") or {}).items():
            add(step, ref, "A_iso_%s_MHz" % k, v.get("isotropic_MHz"))
        cd = j.get("current_density") or {}
        if cd.get("flux_through_plane_nA_T") is not None:
            add(step, ref, "current_flux_nA_T", cd["flux_through_plane_nA_T"])
        bl = cd.get("blender") or {}
        if bl.get("lines"):
            add(step, ref, "current_streamlines_diatropic", bl.get("diatropic"))
            add(step, ref, "current_streamlines_paratropic", bl.get("paratropic"))
        ch = j.get("charges") or {}
        for scheme, v in (ch.items() if isinstance(ch, dict) else []):
            qs = v.get("charges") if isinstance(v, dict) else None
            if isinstance(qs, list) and qs:
                add(step, ref, "q1_" + scheme, qs[0])
    # four-component correlated states of the engine
    for f in sorted(glob.glob(os.path.join(path, "engine__x2c_*_correlation_summary.json"))):
        m = re.search(r"engine__x2c_(.+)_correlation_summary\.json$", f).group(1)
        try:
            j = json.load(open(f))
        except Exception:
            continue
        add("engine", m, "e_total", j.get("e_total"))
        add("engine", m, "e_corr", j.get("e_corr"))
        if j.get("e_dhf") is not None:
            add("engine", "dhf", "e_scf", j["e_dhf"])
        md = j.get("method_diagnostics") or {}
        for d in ("T1_diagnostic", "D1_diagnostic", "e_triples"):
            if md.get(d) is not None and (d != "e_triples" or md[d]):
                add("engine", m, d, md[d])
    for f in sorted(glob.glob(os.path.join(path, "engine__qtaim_x2c_*__atomic_qtaim.csv"))):
        m = re.search(r"engine__qtaim_x2c_(.+)__atomic_qtaim\.csv$", f).group(1)
        try:
            rr = list(csv.DictReader(open(f)))
        except Exception:
            continue
        atoms = [r for r in rr if r.get("Atom") and r["Atom"] != "Total"]
        if atoms:
            add("engine-qtaim", m, "q1_qtaim", atoms[0].get("q(A)"))
            if len(atoms) > 1:
                add("engine-qtaim", m, "q2_qtaim", atoms[1].get("q(A)"))
            di = _num(atoms[0].get("DI(A,A')/2"))
            if di is not None:
                add("engine-qtaim", m, "DI", 2 * di)
    st = os.path.join(path, "status.json")
    if os.path.exists(st):
        try:
            s = json.load(open(st))
            for k, v in (s.get("steps") or {}).items():
                if v == "failed":
                    add(k, "", "step_failed", 1)
        except Exception:
            pass
    for r in rows:
        r["R"] = R if R is not None else ""
    return rows, R


def collect(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "*", "*_*"))):
        if os.path.isdir(path):
            rows += read_job(path)[0]
    return rows


# ---------------------------------------------------------------------------------------------- checks
def checks(rows):
    out = []
    W = lambda tag, msg: out.append("%-5s %s" % (tag, msg))          # noqa: E731
    by = defaultdict(dict)                    # (sys, point, basis, level) -> {(step, method, qty): value}
    for r in rows:
        if r["value"] != "":
            by[(r["system"], r["point"], r["basis"], r["level"])][(r["step"], r["method"], r["quantity"])] = r["value"]
    errs = [r for r in rows if r["quantity"] == "error"]
    for e in sorted({(r["method"], r["note"][:160]) for r in errs}):
        n = sum(1 for r in errs if (r["method"], r["note"][:160]) == e)
        W("FAIL", "%s failed in %d jobs: %s" % (e[0], n, e[1]))
    for r in rows:
        if r["quantity"] in ("step_failed",):
            W("FAIL", "%s %s %s_%s: step %s failed" % (r["system"], r["point"], r["basis"], r["level"], r["step"]))
        if r["quantity"] == "scf_not_converged":
            W("FAIL", "%s %s %s_%s %s: SCF not converged" % (r["system"], r["point"], r["basis"], r["level"], r["step"]))
        if r["quantity"] == "bcp_missing":
            W("WARN", "%s %s %s_%s %s: no bond critical point found" % (r["system"], r["point"], r["basis"],
                                                                      r["level"], r["step"]))
    for (sysn, pt, bas, lev), d in sorted(by.items()):
        tag = "%s %s %s_%s" % (sysn, pt, bas, lev)
        # the same reference in every step of a job
        refs = {k[0]: v for k, v in d.items() if k[2] == "e_scf" and k[0] in ("hf", "cc", "mr", "dhf", "current", "iqa")}
        if refs:
            spread = max(refs.values()) - min(refs.values())
            if spread > 1e-5:
                W("FAIL", "%s: the SCF reference differs between steps by %.2e Eh %s" % (tag, spread, refs))
        # correlation ordering and sizes
        for st in ("cc", "engine"):
            mp2 = d.get((st, "mp2" if st == "cc" else "gmp2", "e_corr"))
            ccsd = d.get((st, "ccsd" if st == "cc" else "gccsd", "e_corr"))
            cct = d.get((st, "ccsd(t)" if st == "cc" else "gccsd_t", "e_corr"))
            if ccsd is not None and cct is not None:
                t = cct - ccsd
                if t > 0:
                    W("FAIL", "%s %s: (T) is positive (%.3e Eh)" % (tag, st, t))
                if ccsd and abs(t / ccsd) > 0.15:
                    W("WARN", "%s %s: (T) is %.0f %% of the CCSD correlation: strong static correlation, (T) not "
                              "reliable" % (tag, st, 100 * abs(t / ccsd)))
            if mp2 is not None and ccsd is not None and mp2 > 0:
                W("FAIL", "%s %s: positive MP2 correlation energy" % (tag, st))
        for k, v in d.items():
            if k[2] == "T1_diagnostic" and v > 0.02:
                W("WARN", "%s %s %s: T1 = %.3f (> 0.02: single reference questionable)" % (tag, k[0], k[1], v))
            if k[2] == "D1_diagnostic" and v > 0.05:
                W("WARN", "%s %s %s: D1 = %.3f (> 0.05)" % (tag, k[0], k[1], v))
        q1, q2 = d.get(("engine-qtaim", "gccsd", "q1_qtaim")), d.get(("engine-qtaim", "gccsd", "q2_qtaim"))
        if sysn in ("N2", "C2", "O2", "P2", "As2", "Sb2", "Bi2", "V2", "Nb2", "Cr2", "Mo2", "W2", "Tc2", "Re2",
                    "Ce2", "Th2", "Pa2", "U2") and q1 is not None and abs(q1) > 1e-3:
            W("FAIL", "%s: homonuclear dimer with QTAIM charge %.4f" % (tag, q1))
    # relativistic ladder at each point and basis: sizes and signs
    lev_e = defaultdict(dict)
    for (sysn, pt, bas, lev), d in by.items():
        e = d.get(("hf", "rhf", "e_scf")) or d.get(("hf", "uhf", "e_scf")) or d.get(("hf", "ghf", "e_scf")) \
            or d.get(("dhf", "dhf", "e_scf"))
        if e is not None:
            lev_e[(sysn, pt, bas)][lev] = e
    for (sysn, pt, bas), L in sorted(lev_e.items()):
        tag = "%s %s %s" % (sysn, pt, bas)
        nr, sf = L.get("nr"), L.get("sfx2c1e")
        if nr is not None and sf is not None and sf > nr:
            W("FAIL", "%s: scalar relativity raises the SCF energy (%.6f > %.6f)" % (tag, sf, nr))
        for a, b in (("dkh2", "sfx2c1e"), ("dkh4", "sfx2c1e"), ("x2c1e", "sfx2c1e")):
            if a in L and b in L and abs(L[a] - L[b]) > 2e-3 * max(1.0, abs(L["sfx2c1e"]) / 1000):
                W("WARN", "%s: %s and %s differ by %.2e Eh" % (tag, a, b, L[a] - L[b]))
        c, g, br, qed = L.get("coulomb"), L.get("gaunt"), L.get("breit"), L.get("qed")
        if c is not None and g is not None and g < c:
            W("FAIL", "%s: the Gaunt term lowers the DHF energy (%.3e Eh)" % (tag, g - c))
        if g is not None and br is not None and br > g:
            W("WARN", "%s: Breit above Gaunt (%.3e Eh): the gauge term should lower it" % (tag, br - g))
        if c is not None and "x2c1e" in L and abs(c - L["x2c1e"]) > 0.02 * max(1.0, abs(c) / 100):
            W("WARN", "%s: DC and X2C SCF differ by %.3e Eh" % (tag, c - L["x2c1e"]))
    # smoothness of the curves (equidistant stretches: second differences)
    curves = pec_tables(rows)
    for sysn, (pts, cols) in curves.items():
        for col, vals in cols.items():
            xs = [(p, v) for p, v in zip(pts, vals) if v is not None and p[1] is not None]
            for (pa, a), (pb, b), (pc, c) in zip(xs, xs[1:], xs[2:]):
                ha, hb = pb[1] - pa[1], pc[1] - pb[1]
                if ha <= 0 or hb <= 0:
                    continue
                d2 = 2 * ((c - b) / hb - (b - a) / ha) / (ha + hb)
                if abs(d2) > 5.0:
                    W("WARN", "%s %s: kink at R=%.3f A (second derivative %.2f Eh/A^2): different state or a "
                              "jump of the SCF solution?" % (sysn, col, pb[1], d2))
    if not out:
        out.append("OK    nothing suspicious found")
    return out


def pec_tables(rows):
    """{system: (points sorted by R, {column: [energy per point]})} with columns basis_level:method."""
    data = defaultdict(dict)
    Rs = defaultdict(dict)
    for r in rows:
        if r["value"] == "" or r["quantity"] not in ("e_scf", "e_total"):
            continue
        if r["quantity"] == "e_scf" and r["step"] not in ("hf", "dhf", "dft", "dks"):
            continue
        meth = r["method"] if r["quantity"] == "e_total" else ({"dft": "ks", "dks": "dks"}.get(r["step"], r["method"]))
        col = "%s_%s:%s" % (r["basis"], r["level"], meth)
        data[r["system"]][(r["point"], col)] = r["value"]
        if r["R"] != "":
            Rs[r["system"]][r["point"]] = float(r["R"])
    out = {}
    for sysn, d in data.items():
        pts = sorted({p for p, _ in d}, key=lambda p: Rs[sysn].get(p, 1e9))
        cols = sorted({c for _, c in d})
        out[sysn] = ([(p, Rs[sysn].get(p)) for p in pts], {c: [d.get((p, c)) for p in pts] for c in cols})
    return out


def reference_status(res, sysn):
    """What the reference ('opt') geometry of a system is: a 4c DC-CCSD(T) optimum, or the starting value
    (literature/estimate) because every optimization level failed. None if reference.json is not there yet."""
    p = os.path.join(res, sysn, "%s-opt" % sysn, "optimization", "reference.json")
    if not os.path.exists(p):
        return None
    ref = json.load(open(p))
    if ref.get("fallback"):
        return ("NOT OPTIMIZED: every 4c DC-CCSD(T) level failed; the reference is the starting geometry (%s). "
                "Energies and properties at 'opt' are at that geometry, not at a 4c CCSD(T) minimum."
                % ref.get("note", "literature value"))
    if ref.get("provisional"):
        return "provisional (optimization still running or failed): %s" % ref.get("note", "")
    return "optimized: %s / %s%s" % (ref.get("level"), ref.get("basis"),
                                    (" (virtual cutoff %s)" % ref["virtual_cutoff"]) if ref.get("virtual_cutoff") else "")


def write(rows, outdir, res=None):
    os.makedirs(outdir, exist_ok=True)
    keys = ["system", "point", "R", "basis", "family", "level", "step", "method", "quantity", "value", "note"]
    with open(os.path.join(outdir, "values.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    for sysn, (pts, cols) in pec_tables(rows).items():
        with open(os.path.join(outdir, "pec_%s.csv" % sysn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["point", "R_A"] + list(cols))
            for i, (p, R) in enumerate(pts):
                w.writerow([p, R] + [("%.10f" % cols[c][i]) if cols[c][i] is not None else "" for c in cols])
    bonds = defaultdict(list)
    for r in rows:
        if r["quantity"] in ("bcp_rho", "bcp_laplacian", "bcp_H", "DI") and r["value"] != "":
            bonds[r["system"]].append(r)
    for sysn, rr in bonds.items():
        with open(os.path.join(outdir, "bonds_%s.csv" % sysn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["point", "R_A", "basis", "level", "step", "density", "quantity", "value"])
            for r in sorted(rr, key=lambda r: (r["point"], r["basis"], r["level"], r["step"], r["quantity"])):
                w.writerow([r["point"], r["R"], r["basis"], r["level"], r["step"], r["method"], r["quantity"],
                            r["value"]])
    ch = checks(rows)
    refs = {s: reference_status(res, s) for s in sorted({r["system"] for r in rows})} if res else {}
    for s, t in refs.items():
        if t and t.startswith("NOT OPTIMIZED"):
            ch.append("WARN %s: reference geometry %s" % (s, t))
    open(os.path.join(outdir, "CHECKS.txt"), "w").write("\n".join(ch) + "\n")
    # summary
    L = ["# Campaign analysis", "", "%d numbers from %d jobs." % (
        len(rows), len({(r["system"], r["point"], r["basis"], r["level"]) for r in rows})), ""]
    nf = sum(1 for c in ch if c.startswith("FAIL"))
    nw = sum(1 for c in ch if c.startswith("WARN"))
    L += ["Checks: %d FAIL, %d WARN (CHECKS.txt)." % (nf, nw), ""]
    for sysn, (pts, cols) in sorted(pec_tables(rows).items()):
        L += ["## %s" % sysn, ""]
        if refs.get(sysn):
            L += ["**Reference geometry:** " + refs[sysn], ""]
        L += ["points: " + ", ".join("%s (R=%s)" % (p, "%.4f" % R if R else "?") for p, R in pts), ""]
        ref = [i for i, (p, _) in enumerate(pts) if p == "opt"]
        if ref:
            i = ref[0]
            L += ["| level:method | E at the reference point (Eh) |", "|---|---|"]
            for c in cols:
                if cols[c][i] is not None:
                    L.append("| %s | %.8f |" % (c, cols[c][i]))
            L.append("")
    open(os.path.join(outdir, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    return ch


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    res = argv[1]
    outdir = argv[2] if len(argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(res)), "ANALYSIS")
    rows = collect(res)
    ch = write(rows, outdir, res)
    print("%d numbers; %d FAIL, %d WARN -> %s" % (len(rows), sum(c.startswith("FAIL") for c in ch),
                                               sum(c.startswith("WARN") for c in ch), outdir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
