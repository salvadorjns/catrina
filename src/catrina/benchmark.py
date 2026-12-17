"""catrina-benchmark: a matrix of Hamiltonians x correlation methods (static and dynamic) x basis sets
(contracted and decontracted), on one structure or along a dissociation curve, with the static/dynamic
analysis of bond formation and breaking.

    catrina-benchmark --dimer Au,Au --distances 2.2:3.4:0.1 --hamiltonians nr,sfx2c1e,dkh2,x2c1e,dc \\
        --methods hf,mp2,ccsd(t),casscf,nevpt2 --cas 2,2 --basis "dyall-v2z" --contraction both \\
        --frozen-core auto --workdir au2_bench --workers 2
    catrina-benchmark ... --scheduler lsf [--submit] [--resources cpus=8,mem=32G,time=24:00,queue=q_residual]
    catrina-benchmark --report au2_bench                       # tables, curves and constants from the results

One job per (Hamiltonian, basis, contraction, geometry): the SCF reference is computed once and every
correlation method of the list runs on it (catrina-scf --correlation m1,m2,...; a method that fails is
recorded and the others go on). The reference follows the Hamiltonian: rhf (or uhf: --reference uhf, or open
shells) for nr / sfx2c1e / dkh1-5 / zora; ghf for the spin-orbit x2c1e / x2c1e-snso / zora-so; dhf for dc
(Dirac-Coulomb), dcg (Dirac-Coulomb-Gaunt) and dcb (Dirac-Coulomb-Breit). Methods a reference cannot run are
marked n/a in the matrix (catrina.correlation.supported) instead of failing. Decontracted basis sets append
':uncontracted' to every basis name of the specification.

Jobs run through catrina-campaign: in parallel on this computer (--workers, cached: a finished job is not run
again), or as batch scripts for LSF, Slurm or PBS (--scheduler) with --collect afterwards.

Report (benchmark_results.csv / .json, benchmark_report.md, figures):
  * the energy matrix and the correlation energies;
  * per curve: R_e, D_e (relative to the last point or --asymptote), harmonic omega_e (quartic fit around the
    minimum, reduced mass of the most abundant isotopes) and the energy at each distance;
  * static/dynamic decomposition along the curve: E_static = E(CASSCF) - E(HF), E_dynamic = E(dynamic
    method on top of the CAS, NEVPT2/CASPT2/MRCI) - E(CASSCF), and the natural-occupation indices I_ND
    (nondynamic) and I_D (dynamic) of every method (Ramos-Cordoba, Salvador & Matito 2016), with T1/D1/D2/M
    diagnostics;
  * figures: E(R) for each method and Hamiltonian, the static/dynamic decomposition and the I_ND/I_D curves.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

SPIN_ORBIT = ("x2c1e", "x2c1e-snso", "zora-so")
FOUR_COMPONENT = {"dc": "coulomb", "dcg": "gaunt", "dcb": "breit", "dhf": "coulomb"}
SCALAR = ("nr", "sfx2c1e", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora")
ALL_HAMILTONIANS = SCALAR + SPIN_ORBIT + ("dc", "dcg", "dcb")
BOHR = 0.529177210903
HARTREE_CM = 219474.6313632
AMU_ME = 1822.888486209


def parse_distances(text):
    """'2.0:3.0:0.1' (inclusive) or '2.0,2.2,2.5'."""
    text = str(text).strip()
    if ":" in text:
        a, b, h = (float(x) for x in text.split(":"))
        n = int(round((b - a) / h))
        return [round(a + k * h, 6) for k in range(n + 1)]
    return [float(x) for x in text.split(",") if x.strip()]


def decontracted(spec):
    """Append ':uncontracted' to every basis name in a CATRINA basis specification ('cc-pVDZ; Au=dyall-v2z')."""
    parts = []
    for p in str(spec).split(";"):
        p = p.strip()
        if not p:
            continue
        if "=" in p:
            el, nm = p.split("=", 1)
            nm = nm.strip()
            parts.append(f"{el.strip()}={nm if nm.endswith(':uncontracted') else nm + ':uncontracted'}")
        else:
            parts.append(p if p.endswith(":uncontracted") else p + ":uncontracted")
    return "; ".join(parts)


def reference_for(ham, reference="auto", multiplicity=1):
    if ham in FOUR_COMPONENT:
        return "dhf"
    if ham in SPIN_ORBIT:
        return "ghf"
    if reference in ("rhf", "uhf"):
        return reference
    return "uhf" if (multiplicity or 1) > 1 else "rhf"


def _tag(text):
    return re.sub(r"[^A-Za-z0-9.+-]+", "-", str(text)).strip("-") or "x"


def build(a):
    """The campaign specification and the matrix description."""
    from catrina.correlation import supported
    wd = Path(a.workdir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    geoms = []
    if a.dimer:
        A, B = [x.strip() for x in a.dimer.split(",")]
        for r in parse_distances(a.distances):
            f = wd / f"geom_R{r:.4f}".replace(".", "p")                   # no dots: the file stem names the outputs
            f = f.with_suffix(".xyz")
            f.write_text(f"2\nR = {r} Angstrom\n{A} 0 0 0\n{B} 0 0 {r:.8f}\n")
            geoms.append({"label": f"R{r:.4f}", "R": r, "file": f.name})
    for s in a.structures or []:
        src = Path(s)
        dst = wd / src.name
        if src.resolve() != dst:
            dst.write_text(src.read_text())
        geoms.append({"label": _tag(src.stem), "R": None, "file": dst.name})
    if not geoms:
        raise SystemExit("give --dimer A,B with --distances, or --structures file.xyz ...")
    hams = [h.strip().lower() for h in a.hamiltonians.split(",") if h.strip()]
    hams = list(ALL_HAMILTONIANS) if hams == ["all"] else hams
    for h in hams:
        if h not in ALL_HAMILTONIANS:
            raise SystemExit(f"Hamiltonian {h!r}: one of {', '.join(ALL_HAMILTONIANS)} or all")
    methods = [m.strip().lower() for m in re.split(r",(?![^()]*\))", a.methods) if m.strip()]
    bases = [b.strip() for b in a.basis.split("|") if b.strip()]
    contr = {"contracted": ["contracted"], "decontracted": ["decontracted"],
             "both": ["contracted", "decontracted"]}[a.contraction]
    jobs, matrix = [], []
    for h in hams:
        ref = reference_for(h, a.reference, a.multiplicity)
        runnable = []
        for m in methods:
            ok, why = supported(m, ref, h)
            if not ok:
                matrix.append({"hamiltonian": h, "reference": ref, "method": m, "status": "n/a", "reason": why})
            elif m not in ("hf", "scf"):
                runnable.append(m)
        for b in bases:
            for c in contr:
                bs = b if c == "contracted" else decontracted(b)
                for g in geoms:
                    jid = f"{_tag(h)}__{_tag(b)}__{c}__{g['label']}"
                    cmd = ["catrina-scf", g["file"], "--method", ref, "--basis", bs, "--outdir", "."]
                    if ref == "dhf":
                        cmd += ["--interaction", FOUR_COMPONENT[h]]
                    else:
                        cmd += ["--hamiltonian", h]
                    if runnable:
                        cmd += ["--correlation", ",".join(runnable)]
                    if a.cas:
                        ne_, no_ = a.cas.split(",")
                        cmd += ["--cas", a.cas if ref in ("rhf", "uhf") else f"{ne_},{2 * int(no_)}"]
                    if a.frozen_core:
                        cmd += ["--frozen-core", a.frozen_core]
                    if a.charge is not None:
                        cmd += ["--charge", str(a.charge)]
                    if a.multiplicity is not None:
                        cmd += ["--multiplicity", str(a.multiplicity)]
                    if a.nucleus:
                        cmd += ["--nucleus", a.nucleus]
                    cmd += list(a.extra or [])
                    jobs.append({"id": jid, "command": cmd})
                    matrix.append({"job": jid, "hamiltonian": h, "reference": ref, "basis": b, "basis_used": bs,
                                   "contraction": c, "geometry": g["label"], "R": g["R"], "file": g["file"],
                                   "methods": ["hf"] + runnable})
    spec = {"name": a.name, "workdir": "jobs", "jobs": jobs, "_dir": str(wd)}
    if a.resources:
        spec["resources"] = dict(kv.split("=", 1) for kv in a.resources.split(","))
        if "cpus" in spec["resources"]:
            spec["resources"]["cpus"] = int(spec["resources"]["cpus"])
    meta = {"matrix": matrix, "methods": methods, "hamiltonians": hams, "bases": bases, "contraction": contr,
            "geometries": geoms, "dimer": a.dimer, "cas": a.cas, "asymptote": a.asymptote,
            "dynamic_on_cas": a.dynamic_on_cas, "command": sys.argv}
    (wd / "campaign.json").write_text(json.dumps({k: v for k, v in spec.items() if k != "_dir"}, indent=1))
    (wd / "benchmark.json").write_text(json.dumps(meta, indent=1))
    return spec, meta, wd


# ---------------------------------------------------------------------------------------------- results
def _result_file(jobdir, geomfile, ref):
    stem = Path(geomfile).stem
    f = jobdir / f"{stem}_{ref}_scf.json"
    if f.exists():
        return f
    c = sorted(jobdir.glob(f"{stem}_*_scf.json"))
    return c[0] if c else None


def collect(wd):
    """Rows (one per job and method) from the finished jobs."""
    meta = json.loads((wd / "benchmark.json").read_text())
    rows = []
    for e in meta["matrix"]:
        if "job" not in e:
            rows.append({**{k: e.get(k) for k in ("hamiltonian", "reference", "method")}, "status": "n/a",
                         "note": e.get("reason", "")})
            continue
        jd = wd / "jobs" / e["job"]
        f = _result_file(jd, e["file"], e["reference"])
        base = {k: e[k] for k in ("hamiltonian", "reference", "basis", "contraction", "geometry", "R")}
        if f is None:
            st = "failed" if (jd / "exitcode").exists() or (jd / "stderr.log").exists() else "missing"
            for m in e["methods"]:
                rows.append({**base, "method": m, "status": st})
            continue
        d = json.loads(f.read_text())
        e_hf = d.get("e_tot", d.get("e_final"))
        rows.append({**base, "method": "hf", "status": "ok", "e_total": e_hf, "e_corr": 0.0})
        allc = d.get("correlation_methods") or ({d["correlation"]["method"]: d["correlation"]}
                                                if d.get("correlation") else {})
        for m in e["methods"][1:]:
            c = allc.get(m)
            if c is None:
                rows.append({**base, "method": m, "status": "missing"})
                continue
            if "error" in c:
                rows.append({**base, "method": m, "status": "failed", "note": c["error"][:300]})
                continue
            ch = c.get("correlation_character", {})
            row = {**base, "method": m, "status": "ok", "e_total": c.get("e_total"), "e_corr": c.get("e_corr"),
                   "e_reference": c.get("e_reference"), "seconds": c.get("seconds")}
            for k in ("I_ND", "I_D", "I_T", "N_U", "M_diagnostic", "T1_diagnostic", "D1_diagnostic",
                      "D2_diagnostic", "c0_squared"):
                if ch.get(k) is not None:
                    row[k] = ch[k]
            for k in ("e_casscf", "e_cas", "e_triples"):
                if c.get(k) is not None:
                    row[k] = c[k]
            row["flags"] = "; ".join(ch.get("flags", []))
            rows.append(row)
    return meta, rows


def _mass(sym):
    from pyscf.data import elements
    z = elements.charge(sym)
    try:
        return float(elements.ISOTOPE_MAIN[z]) if hasattr(elements, "ISOTOPE_MAIN") else float(elements.MASSES[z])
    except Exception:
        return float(elements.MASSES[z])


def constants(R, E, mu_amu, asymptote=None):
    """R_e (Angstrom), D_e (Eh, vs. the last point or the asymptote), omega_e (cm-1) from a quartic fit of the
    five points around the lowest one; None when the minimum is at an end of the curve."""
    R, E = np.asarray(R, float), np.asarray(E, float)
    ok = np.isfinite(E)
    R, E = R[ok], E[ok]
    if len(R) < 5:
        return None
    i = int(np.argmin(E))
    if i == 0 or i == len(R) - 1:
        return {"R_e": None, "note": "minimum at an end of the curve"}
    lo, hi = max(0, i - 3), min(len(R), i + 4)
    x, y = R[lo:hi], E[lo:hi]
    deg = min(4, len(x) - 1)
    p = np.polyfit(x - R[i], y, deg)
    dp, d2 = np.polyder(p), np.polyder(p, 2)
    roots = [r.real + R[i] for r in np.roots(dp) if abs(r.imag) < 1e-10 and x[0] <= r.real + R[i] <= x[-1]]
    if not roots:
        return {"R_e": None, "note": "no stationary point in the fit window"}
    re_ = min(roots, key=lambda r: np.polyval(p, r - R[i]))
    emin = float(np.polyval(p, re_ - R[i]))
    k = float(np.polyval(d2, re_ - R[i])) * BOHR ** 2                  # Eh / bohr^2
    mu = mu_amu * AMU_ME
    we = math.sqrt(k / mu) * HARTREE_CM if k > 0 else None
    e_inf = asymptote if asymptote is not None else float(E[-1])
    return {"R_e": float(re_), "E_min": emin, "D_e": float(e_inf - emin), "D_e_eV": float((e_inf - emin) * 27.211386245988),
            "omega_e": we, "k_Eh_bohr2": k, "D_e_reference": "asymptote" if asymptote is not None else f"R = {R[-1]}"}


def analyse(meta, rows):
    """Curves, spectroscopic constants and the static/dynamic decomposition."""
    out = {"curves": [], "decomposition": []}
    mu = None
    if meta.get("dimer"):
        A, B = [x.strip() for x in meta["dimer"].split(",")]
        mA, mB = _mass(A), _mass(B)
        mu = mA * mB / (mA + mB)
    ok = [r for r in rows if r.get("status") == "ok" and r.get("R") is not None]
    keys = sorted({(r["hamiltonian"], r["basis"], r["contraction"], r["method"]) for r in ok})
    for key in keys:
        pts = sorted((r["R"], r["e_total"]) for r in ok if (r["hamiltonian"], r["basis"], r["contraction"],
                                                            r["method"]) == key and r.get("e_total") is not None)
        if not pts:
            continue
        R, E = zip(*pts)
        c = constants(R, E, mu, meta.get("asymptote")) if mu else None
        out["curves"].append({"hamiltonian": key[0], "basis": key[1], "contraction": key[2], "method": key[3],
                              "R": list(R), "E": list(E), "constants": c})
    dyn = [m for m in (meta.get("dynamic_on_cas") or "nevpt2,caspt2,mrcisd").split(",")]
    for (h, b, c) in sorted({(k[0], k[1], k[2]) for k in keys}):
        sel = [r for r in ok if (r["hamiltonian"], r["basis"], r["contraction"]) == (h, b, c)]
        Rs = sorted({r["R"] for r in sel})
        get = {(r["method"], r["R"]): r for r in sel}
        dm = next((m for m in dyn if any((m, R) in get for R in Rs)), None)
        if not any(("casscf", R) in get for R in Rs):
            continue
        for R in Rs:
            hf, cs = get.get(("hf", R)), get.get(("casscf", R))
            if hf is None or cs is None:
                continue
            d = {"hamiltonian": h, "basis": b, "contraction": c, "R": R,
                 "E_static": cs["e_total"] - hf["e_total"]}
            if dm and (dm, R) in get:
                d["E_dynamic"] = get[(dm, R)]["e_total"] - cs["e_total"]
                d["dynamic_method"] = dm
            for k in ("I_ND", "I_D"):
                if cs.get(k) is not None:
                    d[f"{k}_casscf"] = cs[k]
            out["decomposition"].append(d)
    return out


def write_report(wd, meta, rows, ana):
    cols = ["hamiltonian", "reference", "basis", "contraction", "geometry", "R", "method", "status", "e_total",
            "e_corr", "I_ND", "I_D", "I_T", "N_U", "M_diagnostic", "T1_diagnostic", "D1_diagnostic",
            "D2_diagnostic", "c0_squared", "seconds", "flags", "note"]
    with open(wd / "benchmark_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (wd / "benchmark_results.json").write_text(json.dumps({"rows": rows, "analysis": ana}, indent=1,
                                                          default=float))
    L = [f"# CATRINA benchmark matrix: {meta.get('dimer') or ', '.join(g['label'] for g in meta['geometries'])}",
         "", f"Hamiltonians: {', '.join(meta['hamiltonians'])}  ", f"Methods: {', '.join(meta['methods'])}  ",
         f"Basis sets: {', '.join(meta['bases'])} ({', '.join(meta['contraction'])})", ""]
    nst = {}
    for r in rows:
        nst[r["status"]] = nst.get(r["status"], 0) + 1
    L += ["Status: " + ", ".join(f"{k} {v}" for k, v in sorted(nst.items())), ""]
    na = [r for r in rows if r["status"] == "n/a"]
    if na:
        L += ["## Not applicable", ""] + [f"- {r['method']} with {r['hamiltonian']} ({r['reference']}): {r['note']}"
                                          for r in na] + [""]
    bad = [r for r in rows if r["status"] in ("failed", "missing")]
    if bad:
        L += ["## Failed or missing", ""] + [f"- {r.get('hamiltonian')} / {r.get('basis')} / {r.get('contraction')} / "
                                             f"{r.get('geometry')} / {r['method']}: {r['status']} {r.get('note', '')}"
                                             for r in bad] + [""]
    cur = [c for c in ana["curves"] if c.get("constants") and c["constants"].get("R_e")]
    if cur:
        L += ["## Spectroscopic constants", "",
              "| Hamiltonian | basis | contraction | method | R_e (Å) | D_e (eV) | ω_e (cm⁻¹) |", "|---|---|---|---|---|---|---|"]
        for c in cur:
            k = c["constants"]
            L.append(f"| {c['hamiltonian']} | {c['basis']} | {c['contraction']} | {c['method']} | {k['R_e']:.4f} | "
                     f"{k['D_e_eV']:.4f} | {k['omega_e']:.1f} |" if k.get("omega_e") else
                     f"| {c['hamiltonian']} | {c['basis']} | {c['contraction']} | {c['method']} | {k['R_e']:.4f} | "
                     f"{k['D_e_eV']:.4f} | - |")
        L.append("")
    single = [r for r in rows if r["status"] == "ok" and r.get("R") is None]
    if single or not cur:
        L += ["## Energies", "", "| Hamiltonian | basis | contraction | geometry | method | E (Eh) | E_corr (Eh) | I_ND | I_D |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in [r for r in rows if r["status"] == "ok"]:
            L.append(f"| {r['hamiltonian']} | {r['basis']} | {r['contraction']} | {r['geometry']} | {r['method']} | "
                     f"{r['e_total']:.10f} | {r.get('e_corr', 0):.10f} | {_f(r.get('I_ND'))} | {_f(r.get('I_D'))} |")
        L.append("")
    if ana["decomposition"]:
        L += ["## Static and dynamic correlation along the curve", "",
              "E_static = E(CASSCF) − E(HF); E_dynamic = E(method on the CAS) − E(CASSCF); I_ND, I_D of the CASSCF "
              "natural occupations.", "",
              "| Hamiltonian | basis | contraction | R (Å) | E_static (Eh) | E_dynamic (Eh) | I_ND | I_D |",
              "|---|---|---|---|---|---|---|---|"]
        for d in ana["decomposition"]:
            L.append(f"| {d['hamiltonian']} | {d['basis']} | {d['contraction']} | {d['R']:.4f} | {d['E_static']:.8f} | "
                     f"{_f(d.get('E_dynamic'), 8)} | {_f(d.get('I_ND_casscf'))} | {_f(d.get('I_D_casscf'))} |")
        L.append("")
    flagged = [r for r in rows if r.get("flags")]
    if flagged:
        L += ["## Multireference flags (T1 > 0.02, D1 > 0.05, D2 > 0.18, M > 0.10, c0² < 0.90)", ""]
        L += [f"- {r['hamiltonian']} / {r['basis']} / {r['contraction']} / {r['geometry']} / {r['method']}: {r['flags']}"
              for r in flagged] + [""]
    (wd / "benchmark_report.md").write_text("\n".join(L))
    _figures(wd, ana)
    return wd / "benchmark_report.md"


def _f(x, n=5):
    return "-" if x is None else f"{x:.{n}f}"


def _figures(wd, ana):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                               # pragma: no cover
        return
    curves = [c for c in ana["curves"] if len(c["R"]) > 1]
    groups = {}
    for c in curves:
        groups.setdefault((c["basis"], c["contraction"]), []).append(c)
    for (b, cn), cs in groups.items():
        hams = sorted({c["hamiltonian"] for c in cs})
        fig, axes = plt.subplots(1, len(hams), figsize=(4.2 * len(hams), 3.6), squeeze=False, sharey=False)
        for ax, h in zip(axes[0], hams):
            for c in [c for c in cs if c["hamiltonian"] == h]:
                e = np.asarray(c["E"])
                ax.plot(c["R"], (e - e.min()) * 27.211386245988, marker="o", ms=3, lw=1.4, label=c["method"])
            ax.set_title(h)
            ax.set_xlabel("R (Å)")
            ax.set_ylabel("E − E_min (eV)")
            ax.grid(alpha=0.25)
        axes[0][-1].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{b} ({cn})", fontsize=10)
        fig.tight_layout()
        fig.savefig(wd / f"curves_{_tag(b)}_{cn}.png", dpi=150)
        plt.close(fig)
    dec = ana["decomposition"]
    if dec:
        keys = sorted({(d["hamiltonian"], d["basis"], d["contraction"]) for d in dec})
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
        for k in keys:
            ds = sorted([d for d in dec if (d["hamiltonian"], d["basis"], d["contraction"]) == k], key=lambda d: d["R"])
            R = [d["R"] for d in ds]
            lab = f"{k[0]}/{k[1]}/{k[2][0]}"
            axes[0].plot(R, [d["E_static"] for d in ds], lw=1.5, label=f"static {lab}")
            if all("E_dynamic" in d for d in ds):
                axes[0].plot(R, [d["E_dynamic"] for d in ds], lw=1.5, ls="--", label=f"dynamic {lab}")
            if all(d.get("I_ND_casscf") is not None for d in ds):
                axes[1].plot(R, [d["I_ND_casscf"] for d in ds], lw=1.5, label=f"I_ND {lab}")
                axes[1].plot(R, [d["I_D_casscf"] for d in ds], lw=1.5, ls="--", label=f"I_D {lab}")
        axes[0].set_ylabel("correlation energy (Eh)")
        axes[1].set_ylabel("index")
        for ax in axes:
            ax.set_xlabel("R (Å)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(wd / "static_dynamic.png", dpi=150)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="catrina-benchmark", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--dimer", default="", help="two element symbols, e.g. Au,Au or Pb,O (curve along z)")
    p.add_argument("--distances", default="", help="R values in Angstrom: start:stop:step or a comma list")
    p.add_argument("--structures", nargs="*", help="xyz files (single points) instead of or besides --dimer")
    p.add_argument("--hamiltonians", default="nr,sfx2c1e,x2c1e,dc",
                   help=f"comma list or all: {', '.join(ALL_HAMILTONIANS)}")
    p.add_argument("--methods", default="hf,mp2,ccsd(t)",
                   help="comma list: hf and any --correlation method of catrina-scf (static: casscf, casci, dmrg, "
                        "hci, fci; dynamic: mp2 ... ccsdtq, nevpt2, caspt2, mrcisd)")
    p.add_argument("--basis", default="cc-pVDZ", help="basis specifications separated by |")
    p.add_argument("--contraction", default="both", choices=["contracted", "decontracted", "both"])
    p.add_argument("--cas", default="", help="active space for the multireference methods (electrons,orbitals; "
                                             "spinors for x2c1e/dc references are 2x orbitals automatically)")
    p.add_argument("--frozen-core", default="", help="frozen core for the correlated methods (number or auto)")
    p.add_argument("--reference", default="auto", choices=["auto", "rhf", "uhf"], help="scalar reference")
    p.add_argument("--charge", type=int, default=None)
    p.add_argument("--multiplicity", type=int, default=None)
    p.add_argument("--nucleus", default="", help="nuclear model passed to catrina-scf (point, gaussian, fermi)")
    p.add_argument("--asymptote", type=float, default=None, help="dissociation limit (Eh) for D_e")
    p.add_argument("--dynamic-on-cas", default="nevpt2,caspt2,mrcisd",
                   help="methods taken as the dynamic correlation on top of the CAS, by preference")
    p.add_argument("--extra", nargs=argparse.REMAINDER, help="further catrina-scf options for every job")
    p.add_argument("--name", default="benchmark")
    p.add_argument("--workdir", default="benchmark")
    p.add_argument("--workers", type=int, default=1, help="jobs run at the same time on this computer")
    p.add_argument("--scheduler", choices=["lsf", "slurm", "pbs"], help="write batch scripts instead of running")
    p.add_argument("--submit", action="store_true", help="with --scheduler: run the generated submit.sh")
    p.add_argument("--resources", default="", help="batch resources, e.g. cpus=8,mem=32G,time=24:00,queue=q")
    p.add_argument("--dry-run", action="store_true", help="write the matrix and the campaign only")
    p.add_argument("--report", metavar="WORKDIR", help="collect the results of a benchmark folder and report")
    a = p.parse_args(argv)
    if a.report:
        wd = Path(a.report).resolve()
        if (wd / "campaign.json").exists():
            from catrina import campaign
            spec = json.loads((wd / "campaign.json").read_text())
            spec["_dir"] = str(wd)
            if any((wd / "jobs" / j["id"] / "exitcode").exists() for j in spec["jobs"]):
                campaign.collect(spec, log=lambda s: None)
        meta, rows = collect(wd)
        rep = write_report(wd, meta, rows, analyse(meta, rows))
        print(f"report: {rep}")
        return 0
    spec, meta, wd = build(a)
    njobs = len(spec["jobs"])
    nna = sum(1 for e in meta["matrix"] if e.get("status") == "n/a")
    print(f"benchmark matrix: {njobs} jobs ({len(meta['hamiltonians'])} Hamiltonians x {len(meta['bases'])} basis "
          f"sets x {len(meta['contraction'])} contraction x {len(meta['geometries'])} geometries), methods "
          f"{', '.join(meta['methods'])}; {nna} method/Hamiltonian pairs not applicable -> {wd}")
    if a.dry_run:
        return 0
    from catrina import campaign
    if a.scheduler:
        path, _ = campaign.write_batch(spec, a.scheduler)
        print(f"batch scripts: {path}; afterwards: catrina-benchmark --report {wd}")
        if a.submit:
            import subprocess
            subprocess.run(["bash", str(path)], check=True)
        return 0
    campaign.run(spec, workers=a.workers, log=print)
    meta, rows = collect(wd)
    rep = write_report(wd, meta, rows, analyse(meta, rows))
    print(f"report: {rep}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
