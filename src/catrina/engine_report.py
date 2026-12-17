"""ORCA-style output files of a catrina-engine (four-component QTAIM) run.

Written next to the input, after the run (successful or not), from the run's own artifacts:

* ``<stem>_electronic.log``: input, molecule, basis, the four-component SCF stages with their cycles and
  energies, the X2C decoupling, checks, warnings, timings and citations;
* ``<stem>_qtaim.log``: the density that was partitioned, the critical points, the molecular graph, the atomic
  properties, the delocalization indices, the integration checks, the scientific status, timings and citations;
* ``<stem>.err``: when the run stopped with an error (what, where, the traceback, what to try).

The engine itself is not modified: everything is read from ``<stem>_execution.log`` and the JSON/CSV files.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import re
from pathlib import Path

from catrina import run_report as RR

BOHR_A = 0.529177210903
_LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]\[([A-Z_0-9]*)\] ?(.*)$")
_CYCLE = re.compile(r"^(.*?) cycle (\d+) .*?E=(-?\d+\.\d+) dE=([-+0-9.e]+) \|g\|=([0-9.e+-]+)(?:.*?max\|dD\|=([0-9.e+-]+))?")
_ELECTRONIC_LEVELS = {"INIT", "PROVENANCE", "SYSTEM", "CONFIG", "CHECK", "OK", "SCF", "GUESS", "INTEGRALS", "X2C",
                      "CACHE", "DHF", "SOURCE", "IMPORT", "NATIVE", "BASIS", "POSTHF", "CORRELATION"}


def _parse_log(path):
    rows = []
    if not path or not Path(path).is_file():
        return rows
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LINE.match(raw)
        if m:
            rows.append([m.group(1), m.group(2), m.group(3)])
        elif rows:
            rows[-1][2] += "\n" + raw
    return rows


def _ts(s):
    try:
        return _dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def _csv(p):
    try:
        with open(p, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def _f(x, fmt="{:.6f}"):
    try:
        return fmt.format(float(x))
    except Exception:
        return "-"


def _features(args, text, inp):
    t = text.upper()
    return {"qtaim": True, "four_component": True, "basis": getattr(args, "basis", None) or "",
            "dcb": ("BREIT" in t) or ("TRANSVERSE" in t), "interaction": "breit" if "BREIT" in t else "coulomb",
            "orca": str(inp).lower().endswith(".gbw"), "imported": "IMPORT" in t, "populations": False,
            "iqa": "IQA" in t and "--iqa" in " ".join(getattr(args, "_argv", []) or []),
            "correlation": next((w for w in ("mp2", "ccsd", "casscf", "dmrg") if f"POST_HF={w.upper()}" in t
                                 or f"{w.upper()} DENSITY" in t), "")}


def _geometry_block(rep, art, state_dir):
    geo = _json(art / "qtaim_molecular_geometry.json") or {}
    ap = _json(state_dir / "atomic_properties.json") if state_dir else None
    els = [a.get("element", "?") for a in (ap or {}).get("atoms", [])]
    xyz = geo.get("coords_bohr") or [a.get("position_bohr") for a in (ap or {}).get("atoms", [])]
    if not xyz:
        return els
    if len(els) != len(xyz):
        els = ["?"] * len(xyz)
    rep.title("CARTESIAN COORDINATES (ANGSTROEM)")
    for e, c in zip(els, xyz):
        rep.w(f"  {e:2s} {c[0] * BOHR_A:14.6f} {c[1] * BOHR_A:12.6f} {c[2] * BOHR_A:12.6f}")
    rep.title("CARTESIAN COORDINATES (A.U.)")
    rep.w("  NO LB        X              Y              Z")
    for i, (e, c) in enumerate(zip(els, xyz)):
        rep.w(f"  {i:2d} {e:2s} {c[0]:14.6f} {c[1]:14.6f} {c[2]:14.6f}")
    return els


def _state_dirs(art):
    idx = _json(art / "results_index.json") or {}
    out = []
    for name, st in (idx.get("states") or {}).items():
        out.append((name, art / name, st))
    if not out:
        out = [(p.name, p, {}) for p in sorted(art.glob("qtaim_*")) if p.is_dir()]
    return idx, out


def final_energy(rows):
    """Total four-component energy of the run, from the execution-log rows (None if there is none)."""
    ok_lines = [m for _, lev, m in rows if lev == "OK" and ("RDHF" in m or "DHF" in m or "SCF" in m)]
    # a run that reuses the converged 4c state from the SCF cache logs its energy on the cache line
    cache = [m for _, lev, m in rows if lev in ("CHECKPOINT", "CACHE") and "SCF CACHE HIT" in m and "E=" in m]
    final = None
    for m in ok_lines:
        mm = re.search(r"production convergence PASS.*?E=(-?\d+\.\d+)", m)
        if mm:
            final = float(mm.group(1))
    if final is None:
        for m in reversed(cache):
            mm = re.search(r"E=(-?\d+\.\d+)", m)
            if mm:
                return float(mm.group(1))
    if final is None:
        for m in reversed(ok_lines):
            mm = re.search(r"E=(-?\d+\.\d+)", m)
            if mm:
                return float(mm.group(1))
    return final


def _timing_from(rows, levels=None, contains=None):
    sel = [r for r in rows if (levels is None or r[1] in levels) and (contains is None or contains in r[2])]
    if not sel:
        return None
    a, b = _ts(sel[0][0]), _ts(sel[-1][0])
    return (b - a).total_seconds() if a and b else None


def _common_tail(rep, rows):
    for _, lev, msg in rows:
        if lev in ("WARN", "WARNING"):
            first = msg.splitlines()[0]
            if first not in rep.warnings and len(rep.warnings) < 60:
                rep.warn(first[:400])
    if len(rep.warnings) >= 60:
        rep.warn("... more warnings in the execution log")


def _pyscf_block(rep, rows, art, dest, stem, mol, feats, final):
    """The four-component Dirac-Hartree-Fock output in PySCF's own format (header, flags, cycles, summary, spinors)."""
    from catrina import pyscf_log as PL
    import numpy as np
    rep.big("PYSCF-FORMAT OUTPUT OF THE DIRAC-HARTREE-FOCK CALCULATION")
    rep.w("What follows is what PySCF prints for the same calculation (its own routines produce the header and")
    rep.w("the flags; the cycles are those recorded by CATRINA's staged four-component solver).")
    rep.w("")
    calc = Path(dest) / f"{stem}_calc"
    man = {}
    dd = PL.dhf_files(calc)
    if dd:
        man = dd.get("manifest", {}) or {}
    model = man.get("model", {})
    conv = model.get("scf_tol", 1e-9)
    maxc = model.get("scf_max_cycle", 200)
    inter = model.get("dhf_interaction") or feats.get("interaction", "coulomb")
    if mol is not None:
        try:
            rep.w(PL.header(mol).rstrip())
            rep.w("")
            rep.w(PL.flags(mol, "dhf", conv=conv, max_cycle=maxc, interaction=inter,
                           light_speed=model.get("speed_of_light")).rstrip())
            rep.w("")
        except Exception as e:
            rep.warn(f"PySCF header could not be produced: {type(e).__name__}: {e}")
    stages, cur = [], None
    for t, lev, msg in rows:
        if lev != "SCF":
            continue
        m = _CYCLE.match(msg.splitlines()[0])
        if m:
            if cur is None or cur[0] != m.group(1):
                cur = (m.group(1), [], [])
                stages.append(cur)
            cur[1].append(dict(cycle=int(m.group(2)), E=float(m.group(3)), dE=float(m.group(4)),
                               g=float(m.group(5)), ddm=float(m.group(6)) if m.group(6) else None))
        elif cur is not None and ("transverse" in msg or "full-DCB" in msg):
            cur[2].append(msg.splitlines()[0][:200])
    if stages:
        rep.w(PL.cycles(stages).rstrip())
        rep.w("")
    e_tot = man.get("energy_ha", final)
    if e_tot is None:
        return
    terms = {}
    try:
        d = dd["dir"]
        D, h, v = (np.load(d / f) for f in ("dhf_dm_4c.npy", "dcb_h1e_4c.npy", "dcb_vhf_4c.npy"))
        e1 = float(np.einsum("ij,ji", D, h).real)
        e2 = 0.5 * float(np.einsum("ij,ji", D, v).real)
        enuc = float(mol.energy_nuc()) if mol is not None else float(e_tot) - e1 - e2
        if abs(e1 + e2 + enuc - e_tot) < 1e-6:
            terms = {"nuclear_repulsion": enuc, "one_electron": e1, "two_electron": e2}
        else:
            rep.w(f"(energy terms not printed: E1e+E2e+Enuc differs from the total by {e1 + e2 + enuc - e_tot:.2e})")
    except Exception:
        pass
    ev = None
    gap = None
    if dd is not None and dd.get("energy") is not None:
        e = np.asarray(dd["energy"], float)
        occ = dd.get("occ")
        nneg = len(e) // 2
        if occ is not None and len(occ) == len(e):
            occ_idx = np.where(np.asarray(occ) > 0.5)[0]
            if len(occ_idx) and occ_idx.max() + 1 < len(e):
                gap = (e[occ_idx.max() + 1] - e[occ_idx.max()]) * RR.EH_EV
        rep.w(PL.summary(e_tot, True, terms, gap_ev=gap).rstrip())
        rep.w("")
        rep.w(PL.mo_energies(e, occ, n_neg=nneg).rstrip())
    else:
        rep.w(PL.summary(e_tot, True, terms).rstrip())


def write_engine_logs(inp, args, artifacts=None, base=None, exc=None, argv=None, mol=None):
    """Write <stem>_electronic.log, <stem>_qtaim.log and (on failure) <stem>.err next to the input.

    Returns the list of files written. Never raises."""
    written = []
    try:
        inp = Path(inp) if inp else None
        dest = (Path(artifacts).parent if artifacts else (inp.parent if inp else Path(".")))
        stem = base or (inp.stem if inp else "catrina")
        art = Path(artifacts) if artifacts else None
        exec_log = art / f"{stem}_execution.log" if art else None
        rows = _parse_log(exec_log)
        text = "\n".join(r[2] for r in rows)
        ok = exc is None
        err = None
        if not ok:
            tail = [f"[{t}][{lev}] {m.splitlines()[0]}" for t, lev, m in rows[-80:]]
            err = RR.write_err(dest / f"{stem}.err", exc, argv=argv, log_tail=tail, inputs=[inp] if inp else [])
            written.append(err)
        feats = _features(args, text, inp)
        idx, states = _state_dirs(art) if art and art.is_dir() else ({}, [])
        sdir = states[0][1] if states else None
        # -------------------------------------------------------------- electronic structure
        rep = RR.Report(dest / f"{stem}_electronic.log", "catrina-engine",
                        "four-component electronic structure", argv=argv)
        rep.input_section([inp] if inp else [])
        rep.box(["Four-Component Electronic Structure (Dirac-Coulomb(-Breit) SCF + X2C decoupling)"])
        els = _geometry_block(rep, art, sdir) if art else []
        rep.title("BASIS SET AND SOURCE")
        ba = _json(art / "basis_audit.json") if art else None
        if getattr(args, "basis", None):
            rep.kv("Basis set", args.basis)
        if ba:
            rep.kv("Basis functions (scalar AO)", ba.get("pyscf_ao_count", "?"))
            rep.kv("AO per atom", ba.get("shell_ao_count", {}).get("per_atom", "?"))
            rep.kv("Source basis", ba.get("basis_source_path", "?"))
        for _, lev, msg in rows:
            if lev in ("INIT", "PROVENANCE", "SYSTEM", "CONFIG", "GUESS", "INTEGRALS") or \
                    (lev in ("CHECK",) and any(k in msg for k in ("Molecule built", "kinetic balance", "overlap preflight",
                                                                  "Basis", "units"))):
                rep.w(f"  [{lev}] {msg.splitlines()[0][:300]}")
        rep.big("FOUR-COMPONENT SCF")
        stage, table = None, []
        for t, lev, msg in rows:
            if lev != "SCF":
                continue
            m = _CYCLE.match(msg.splitlines()[0])
            if m:
                if m.group(1) != stage:
                    stage = m.group(1)
                    table.append(("stage", stage))
                table.append(("cycle", m.group(2), m.group(3), m.group(4), m.group(5), t))
            elif "transverse" in msg or "full-DCB" in msg:
                table.append(("note", msg.splitlines()[0]))
        if table:
            for row in table:
                if row[0] == "stage":
                    rep.w("")
                    rep.w(f"--- {row[1]}")
                    rep.w("Iteration    Energy (Eh)               Delta-E       |gradient|     time")
                elif row[0] == "cycle":
                    rep.w(f"{int(row[1]):5d}    {float(row[2]):22.12f}  {float(row[3]):12.3e}  {float(row[4]):12.3e}  "
                          f"{row[5][11:]}")
                else:
                    rep.w(f"   * {row[1][:300]}")
        ok_lines = [m for _, lev, m in rows if lev == "OK" and ("RDHF" in m or "DHF" in m or "SCF" in m)]
        if ok_lines:
            rep.title("SCF STAGES")
            for m in ok_lines:
                rep.w("  " + m.splitlines()[0][:300])
        final = final_energy(rows)
        if final is not None:
            rep.box(["SUCCESS", "FOUR-COMPONENT SCF CONVERGED"])
            rep.title("TOTAL SCF ENERGY")
            rep.w(f"Total Energy       : {final:24.14f} Eh {final * RR.EH_EV:20.5f} eV")
            hamil = "Dirac-Coulomb-Breit" if feats["dcb"] else "Dirac-Coulomb"
            rep.w(f"Hamiltonian        : {hamil}, Gaussian nuclear charge distribution")
        elif not ok:
            rep.box(["FAILURE", "THE RUN STOPPED BEFORE THE SCF CONVERGED"])
        if ok and final is not None:
            try:
                _pyscf_block(rep, rows, art, dest, stem, mol, feats, final)
            except Exception as _e:
                rep.warn(f"PySCF-format block incomplete: {type(_e).__name__}: {_e}")
        x2c = [m for _, lev, m in rows if lev == "X2C"]
        if x2c:
            rep.title("X2C DECOUPLING (POSITIVE-ENERGY STATE)")
            for m in x2c:
                rep.w("  " + m.splitlines()[0][:300])
        cache = [m for _, lev, m in rows if lev == "CACHE" and "QTAIM" not in m and "IAS" not in m]
        if cache:
            rep.title("CACHES")
            for m in cache[:20]:
                rep.w("  " + m.splitlines()[0][:300])
        _common_tail(rep, [r for r in rows if r[1] in ("WARN",) and "QTAIM" not in r[2]])
        t_scf = _timing_from(rows, {"SCF", "OK", "X2C", "GUESS", "INTEGRALS"})
        if t_scf:
            rep.timing("Four-component SCF + X2C", t_scf)
        if exec_log and exec_log.is_file():
            rep.file(exec_log, "complete execution log of the engine")
        if not ok:
            rep.w("")
            rep.w(f"ERROR: {type(exc).__name__}: {exc}")
        rep.finish(ok=ok, features={**feats, "qtaim": False}, elements=sorted(set(e for e in els if e != "?")) or None,
                   err_file=err)
        written.append(rep.path)
        # -------------------------------------------------------------- QTAIM
        if not rows or not any(r[1] == "QTAIM" for r in rows):
            return written
        rep = RR.Report(dest / f"{stem}_qtaim.log", "catrina-engine", "QTAIM of the four-component density", argv=argv)
        rep.input_section([inp] if inp else [])
        rep.box(["Quantum Theory of Atoms in Molecules (relativistic, four-component density)"])
        prov = [m for _, lev, m in rows if lev == "QTAIM" and ("DENSITY PROVENANCE" in m or m.strip().startswith("Density:"))]
        if prov:
            rep.title("DENSITY ANALYSED")
            for m in prov[:4]:
                rep.w("  " + m.strip().splitlines()[0][:600])
        for name, sd, st in states:
            rep.big(f"STATE {name}")
            rep.kv("Scientific status", st.get("scientific_status", "?"))
            graph = [m for _, lev, m in rows if lev == "QTAIM" and "MOLECULAR GRAPH:" in m]
            if graph:
                rep.kv("Molecular graph", graph[-1].split("MOLECULAR GRAPH:")[1].split(" files=")[0].strip())
            try:
                from catrina import aim_summary as AS
                for line in AS.build(art, sd, stem, rows=rows, energy=final, features=feats, args=args,
                                     version=__import__("catrina").__version__, program="CATRINA"):
                    rep.w(line)
            except Exception as _e:  # the summary must never break the run
                rep.warn(f"AIMAll-style summary could not be completed: {type(_e).__name__}: {_e}")
            fl = _json(sd / "flux_validation.json") or _json(art / "flux_validation.json")
            if isinstance(fl, dict) and fl.get("status"):
                rep.kv("Zero-flux validation", fl.get("status"))
            files = [("atomic_properties.csv", "atomic properties (table)"),
                     ("delocalization_pairs.csv", "delocalization indices (table)"),
                     ("critical_point_properties.csv", "critical points (table)"),
                     ("molecular_graph.html", "molecular graph (interactive)"),
                     ("molecular_graph.png", "molecular graph (picture)")]
            for fn, what in files:
                if (sd / fn).is_file():
                    rep.file(sd / fn, what)
        csvp = dest / f"{stem}_qtaim_properties.csv"
        if csvp.is_file():
            rep.file(csvp, "summary of the requested atomic properties")
        _common_tail(rep, [r for r in rows if r[1] == "WARN" and "QTAIM" in r[2]])
        last_x2c = max([i for i, r in enumerate(rows) if r[1] in ("X2C", "SCF")] or [0])
        first_q = next((i for i, r in enumerate(rows) if i > last_x2c and r[1] == "QTAIM"), None)
        t_q = None
        if first_q is not None:
            a, b = _ts(rows[first_q][0]), _ts(rows[-1][0])
            t_q = (b - a).total_seconds() if a and b else None
        if t_q:
            rep.timing("QTAIM (critical points, basins, integration)", t_q)
        if rows:
            a, b = _ts(rows[0][0]), _ts(rows[-1][0])
            if a and b:
                rep.timing("Whole engine run (wall)", (b - a).total_seconds())
        sb = _json(art / "scientific_basis.json") or {}
        cits = sb.get("citations") or {}
        if cits:
            rep.title("METHODS LEDGER OF THE QTAIM ENGINE (scientific_basis.json)")
            rep.w("Documentation and papers whose definitions or algorithms the engine follows:")
            for k, v in cits.items():
                c = v.get("citation", "") if isinstance(v, dict) else str(v)
                doi = v.get("doi") if isinstance(v, dict) else None
                rep.w(f"  {k}: {c}" + (f" doi.org/{doi}" if doi else ""))
        if not ok:
            rep.w("")
            rep.w(f"ERROR: {type(exc).__name__}: {exc}")
        rep.finish(ok=ok, features={**feats, "four_component": True}, elements=None, err_file=err)
        written.append(rep.path)
    except Exception as e:  # the reports must never break a run
        try:
            print(f"WARNING: the CATRINA output files could not be written completely: {type(e).__name__}: {e}")
        except Exception:
            pass
    return written
