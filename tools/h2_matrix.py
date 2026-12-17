#!/usr/bin/env python3
"""Run every calculation that CATRINA offers on one ORCA .gbw (default: the H2 test file) and report it.

    python tools/h2_matrix.py --gbw h2.gbw --out /tmp/h2matrix [--jobs 2] [--only id1,id2] [--timeout 1800]

The cases are:
  * every entry of the Calculations catalog (catrina.calculations.CALCS) that runs a program, with its default
    options, the molecule replaced by the .gbw and the extra files it needs written next to it;
  * the QTAIM engine (catrina-engine) with every option family: the AIMAll integration algorithms, the
    Dirac-Hartree-Fock two-electron interactions, the CATRINA SCF states, each correlated method, the
    two-component Hamiltonian comparison, maps/cubes, the presets of the Run QTAIM dialog and the full
    production command of a user report;
  * the AIMAll-style programs (catrina-qb, catrina-sum, catrina-ext, catrina-int, catrina-util).

Each case runs in its own folder.  A case passes when the program ends with exit code 0 (or, for requests that
cannot be valid for this molecule, when it stops with a clear message and no Python traceback).  The report is
written as matrix.json and matrix.md in the output folder.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

ENTRY = {
    "catrina-scf": ("catrina.scf_cli", "main"),
    "catrina-engine": ("catrina.engine.core", "main"),
    "catrina-geom": ("catrina.geom_cli", "main"),
    "catrina-plot": ("catrina.plot_studio", "main"),
    "catrina-view": ("catrina.viewer_vtk", "main"),
    "catrina-campaign": ("catrina.campaign", "main"),
    "catrina-convert": ("catrina.convert_cli", "main"),
    "catrina-gbw": ("catrina.orca_gbw", "main"),
    "catrina-qb": ("catrina.launchers", "qb"),
    "catrina-sum": ("catrina.launchers", "sum_"),
    "catrina-ext": ("catrina.launchers", "ext"),
    "catrina-int": ("catrina.launchers", "int_"),
    "catrina-util": ("catrina.launchers", "util"),
}


def command(program: str, argv: list[str]) -> list[str]:
    mod, fn = ENTRY[program]
    code = (f"import sys; from {mod} import {fn} as _f; sys.argv=[{program!r}]+{argv!r}; "
            f"r=_f(); sys.exit(r if isinstance(r,int) else 0)")
    return [sys.executable, "-X", "utf8", "-c", code]


class Case:
    def __init__(self, cid, program, argv, *, expect="pass", needs=(), prepare=None, group="catalog", seed_cache=False,
                 note=""):
        self.id = cid; self.program = program; self.argv = list(argv); self.expect = expect
        self.needs = tuple(needs); self.prepare = prepare; self.group = group; self.seed_cache = seed_cache
        self.note = note


def write_files(folder: Path):
    (folder / "h2_env.xyz").write_text("2\nenvironment H2 4 angstrom away\nH 0 4.0 0\nH 0 4.0 0.74\n")
    (folder / "charges.pc").write_text("2\n0.5 0.0 5.0 0.0\n-0.5 0.0 -5.0 0.0\n")


def catalog_cases(gbw: Path) -> list[Case]:
    from catrina import calculations as C
    cases = []
    adjust = {
        # requests that need an open shell: H2+ (same geometry, charge +1, doublet)
        "dirac-gtensor": {"--charge": "1"},
        "dirac-hyperfine": {"--charge": "1"},
        "analysis-arom": {"--aromaticity": "1,2"},
        "env-charges": {"--point-charges": "charges.pc"},
        "env-fde": {"--fde": "h2_env.xyz"},
        "md-bomd": {"--md": 3},
        "spectra-uvvis": {"--excited": 3},
        "geom-analysis": {"file": gbw.name},
        "tool-inspect": {"file": gbw.name},
    }
    expect = {"analysis-arom": "refuse-or-pass", "scf-smiles": "pass"}
    needs = {"tool-plot": ("spectra-uvvis",), "tool-mode": ("geom-freq",), "tool-cube": ("e-maps",)}
    for c in C.CALCS:
        if not c.program or c.program not in ENTRY:
            continue
        if c.program == "catrina-engine":
            continue                       # the engine cases are listed below with explicit options
        v = C.defaults(c)
        if any(f.key == "structure" for f in c.fields):
            v["structure"] = gbw.name
        v.update(adjust.get(c.id, {}))
        if c.id == "tool-plot":
            v["results"] = ["../spectra-uvvis/h2_rks_scf.json"]; v["--out"] = "figure.pdf"
        if c.id == "tool-mode":
            v["--frequencies-json"] = "../geom-freq/h2_rks_scf.json"
        if c.id == "tool-cube":
            v["--cube"] = "../e-maps/CUBE"
        if c.id == "tool-campaign":
            v["campaign"] = "campaign.json"
        argv = [str(a) for a in C.build_argv(c, v)]
        cases.append(Case(c.id, c.program, argv, expect=expect.get(c.id, "pass"), needs=needs.get(c.id, ())))
    return cases


def engine_cases(gbw: Path) -> list[Case]:
    g = gbw.name
    E = lambda cid, extra, **k: Case(cid, "catrina-engine", [g] + extra, group="engine", seed_cache=True, **k)
    cases = [
        Case("e-base", "catrina-engine", [g], group="engine", note="default run (computes the SCF cache)"),
        E("e-int-proaim", ["--qtaim-integration", "proaim"]),
        E("e-int-promega1", ["--qtaim-integration", "promega1"]),
        E("e-int-promega5", ["--qtaim-integration", "promega5"]),
        E("e-int-grid", ["--qtaim-primary-basin-backend", "grid", "--qtaim-allow-legacy-grid-production"]),
        E("e-dhf-coulomb", ["--dhf-interaction", "coulomb"]),
        E("e-dhf-gaunt", ["--dhf-interaction", "gaunt"]),
        E("e-scf-states", ["--scf-states", "rhf,uhf,ghf,rks/b3lyp,uks/pbe,gks/pbe0/x2c1e,dhf,dks/b3lyp"]),
        E("e-x2c-amf", ["--x2c-amf-comparison", "all"]),
        E("e-maps", ["--laplacian-cps-atoms", "all", "--laplacian-maps", "--cube-properties", "rho,laplacian"]),
        E("e-wfn-export", ["--wavefunction-export"]),
    ]
    for m in ("gmp2", "gcisd", "gccsd", "gccsd_t", "cis", "cisd_ci", "casci", "casscf", "mrcisd", "fci", "dmrg"):
        cases.append(E(f"e-posthf-{m}", ["--post-hf", m], note="active space chosen automatically" if m in
                       ("casci", "casscf", "mrcisd", "dmrg") else ""))
    cases += [
        E("e-posthf-mmf2c", ["--post-hf", "gccsd", "--post-hf-reference", "mmf2c"]),
        E("e-posthf-sharing", ["--post-hf", "gcisd", "--qtaim-correlated-sharing", "muller"]),
        E("e-posthf-roots", ["--post-hf", "casci", "--post-hf-cas", "2,4", "--post-hf-roots", "3"]),
        E("e-user-command", ["--dhf-interaction", "breit", "--basis", "dyall-v2z", "--post-hf",
                             "gmp2,gcisd,gccsd,gccsd_t,cis,casci,casscf,mrcisd,fci,dmrg", "--post-hf-reference",
                             "nopair4c", "--qtaim-correlated-sharing", "2rdm", "--x2c-amf-comparison",
                             "x2c1e,amfi,x2camf,amfx2c,eamfx2c", "--laplacian-cps-atoms", "all", "--no-laplacian-maps",
                             "--wavefunction-export", "--qtaim-memory-fraction", "0.8", "--qtaim-cleanup", "auto",
                             "--gpu", "auto", "--process-priority", "low"],
          note="the production command of the al3 report, on H2"),
        Case("e-selftest", "catrina-engine", ["--self-test"], group="engine"),
    ]
    # presets of the Run QTAIM dialog (Calculations hub entries of the engine)
    try:
        from catrina import calculations as C
        from catrina.jobs import RunOptions
        for c in C.CALCS:
            if c.program == "catrina-engine" and c.dialog:
                cases.append(E(f"e-dialog-{c.id}", RunOptions(**c.dialog).to_args(), note="Run QTAIM dialog preset"))
    except Exception as exc:              # the interface package is optional
        print(f"[matrix] dialog presets skipped: {exc}")
    return cases


def aimall_cases(gbw: Path) -> list[Case]:
    g = gbw.name
    art = "../e-base/h2_catrina_v1.0.0_artifacts"
    return [
        Case("aim-qb", "catrina-qb", ["-nogui", g], group="aimall", seed_cache=True),
        Case("aim-sum", "catrina-sum", [art], group="aimall", needs=("e-base",)),
        Case("aim-ext", "catrina-ext", [art], group="aimall", needs=("e-base",)),
        Case("aim-int", "catrina-int", [art], group="aimall", needs=("e-base",)),
        Case("aim-util-gbw", "catrina-util", ["gbw", g], group="aimall"),
        Case("aim-util-convert", "catrina-util", ["convert", g], group="aimall"),
    ]


def run_case(case: Case, out: Path, gbw: Path, timeout: float) -> dict:
    d = out / case.id
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy(gbw, d / gbw.name)
    write_files(d)
    if case.id == "tool-campaign":
        (d / "campaign.json").write_text(json.dumps({"name": "h2-matrix", "workdir": "runs", "jobs": [
            {"id": "rhf", "command": ["catrina-scf", gbw.name, "--method", "rhf", "--basis", "sto-3g"]},
            {"id": "plot", "command": ["catrina-plot", "../rhf/h2_rhf_scf.json", "--kind", "convergence",
                                       "--out", "conv.pdf"], "after": ["rhf"]}]}))
    if case.id == "tool-cube":
        cubes = sorted((out / "e-maps").rglob("*.cube"))
        if cubes:
            case.argv = [a if a != "../e-maps/CUBE" else str(cubes[0]) for a in case.argv]
    if case.seed_cache and (out / "e-base" / "h2_calc").is_dir():
        shutil.copytree(out / "e-base" / "h2_calc", d / "h2_calc")
    cmd = command(case.program, case.argv)
    env = dict(os.environ, PYTHONPATH=str(SRC), CATRINA_NO_GUI="1", QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        rc, so, se = -9, (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "TIMEOUT"
    wall = time.time() - t0
    (d / "stdout.txt").write_text(so or ""); (d / "stderr.txt").write_text(se or "")
    text = (so or "") + "\n" + (se or "")
    tb = "Traceback (most recent call last)" in (se or "")
    err_lines = [l for l in text.splitlines() if l.strip() and ("FATAL" in l or "Error" in l or "error:" in l)]
    last = err_lines[-1][:300] if err_lines else ""
    if rc == 0:
        status = "PASS"
    elif case.expect.startswith("refuse") and not tb and rc not in (-9,):
        status = "REFUSED_CLEANLY"
    else:
        status = "FAIL"
    return {"id": case.id, "group": case.group, "program": case.program, "argv": case.argv, "rc": rc,
            "wall_s": round(wall, 1), "status": status, "traceback": tb, "message": last, "note": case.note}


def write_tex(rows, gbw, path):
    """The matrix as a LaTeX longtable for the manual (Validation chapter)."""
    esc = lambda t: (str(t).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
                     .replace("#", "\\#").replace("$", "\\$").replace("{", "(").replace("}", ")").replace("~", "-")
                     .replace("^", "").replace("--", "-{}-"))
    npass = sum(r["status"] in ("PASS", "REFUSED_CLEANLY") for r in rows)
    L = ["% generated by tools/h2_matrix.py -- do not edit",
         f"\\noindent{{}}{npass} of {len(rows)} calculations pass on \\cli{{{esc(gbw.name)}}}.",
         "{\\footnotesize\\begin{longtable}{@{}p{0.20\\linewidth}p{0.13\\linewidth}p{0.47\\linewidth}p{0.08\\linewidth}r@{}}",
         "\\toprule Case & Program & Options & Result & s\\\\ \\midrule\\endhead"]
    for r in rows:
        opts = " ".join(a for a in r.get("argv", []) if a != gbw.name)
        opts = opts if len(opts) < 150 else opts[:147] + "..."
        L.append(f"{esc(r['id'])} & {esc(r['program'])} & \\texttt{{{esc(opts)}}} & {esc(r['status'])} & {r['wall_s']}\\\\")
    L += ["\\bottomrule\\end{longtable}}", ""]
    Path(path).write_text("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gbw", default=str(ROOT / "validation" / "h2.gbw"))
    ap.add_argument("--out", default="h2_matrix")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--groups", default="catalog,engine,aimall")
    ap.add_argument("--tex-out", default="", help="also write the table as LaTeX (docs/generated/h2_matrix.tex)")
    a = ap.parse_args(argv)
    gbw = Path(a.gbw).resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    groups = set(a.groups.split(","))
    cases = [c for c in catalog_cases(gbw) + engine_cases(gbw) + aimall_cases(gbw) if c.group in groups]
    if a.only:
        keep = set(a.only.split(",")); cases = [c for c in cases if c.id in keep]
    print(f"[matrix] {len(cases)} cases on {gbw.name}, {a.jobs} at a time -> {out}", flush=True)
    results = {}
    done = set()
    # e-base first: the other engine cases reuse its SCF cache
    first = [c for c in cases if c.id == "e-base"]
    rest = [c for c in cases if c.id != "e-base"]
    for c in first:
        results[c.id] = run_case(c, out, gbw, a.timeout); done.add(c.id)
        print(f"[matrix] {c.id:28s} {results[c.id]['status']:16s} {results[c.id]['wall_s']:7.1f}s {results[c.id]['message'][:120]}", flush=True)
    pending = list(rest)
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {}
        while pending or futs:
            ready = [c for c in pending if all(n in done or n not in {x.id for x in cases} for n in c.needs)]
            for c in ready[:max(0, a.jobs - len(futs))]:
                pending.remove(c); futs[ex.submit(run_case, c, out, gbw, a.timeout)] = c
            if not futs:
                if pending:      # dependencies that never ran
                    for c in pending:
                        results[c.id] = {"id": c.id, "group": c.group, "status": "SKIPPED_DEPENDENCY", "rc": None,
                                         "wall_s": 0, "message": f"needs {c.needs}", "argv": c.argv, "program": c.program,
                                         "traceback": False, "note": c.note}
                    pending = []
                continue
            fin, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
            for f in fin:
                c = futs.pop(f); r = f.result(); results[c.id] = r; done.add(c.id)
                print(f"[matrix] {c.id:28s} {r['status']:16s} {r['wall_s']:7.1f}s {r['message'][:120]}", flush=True)
            (out / "matrix.partial.json").write_text(json.dumps(results, indent=1))
    allcases = [c for c in catalog_cases(gbw) + engine_cases(gbw) + aimall_cases(gbw) if c.group in groups]
    if a.only and (out / "matrix.json").exists():
        # a partial rerun updates the cases it ran and keeps the others of the previous report
        try:
            old = json.loads((out / "matrix.json").read_text())
            old = old if isinstance(old, dict) else {r["id"]: r for r in old}
            results = {**old, **results}
        except Exception:
            pass
    rows = [results[c.id] for c in allcases if c.id in results]
    (out / "matrix.json").write_text(json.dumps(rows, indent=1))
    npass = sum(r["status"] in ("PASS", "REFUSED_CLEANLY") for r in rows)
    md = [f"# CATRINA test matrix on {gbw.name}", "", f"{npass}/{len(rows)} cases pass.", "",
          "| case | program | status | time (s) | message |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['program']} | {r['status']} | {r['wall_s']} | {str(r['message']).replace('|', '/')[:160]} |")
    (out / "matrix.md").write_text("\n".join(md) + "\n")
    write_tex(rows, gbw, out / "matrix.tex")
    if a.tex_out:
        write_tex(rows, gbw, Path(a.tex_out))
    print(f"[matrix] {npass}/{len(rows)} pass; report {out / 'matrix.md'}")
    return 0 if npass == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
