"""Output files of a CATRINA run, in the manner of ORCA's output: ``<name>.log`` with everything about the
calculation, ``<name>.err`` when something went wrong, ``<name>.bibtex`` with the papers to cite.

* ``Report``: the writer (banner, sections, dotted settings, tables, warnings, timings, citations,
  normal/abnormal termination).
* ``scf_report``: the electronic-structure log of catrina-scf (input, geometry, basis, settings, SCF
  iterations, energy components, orbital energies, Mulliken/Löwdin/Mayer analyses, dipole moment, rotational
  constants, every property computed, timings, citations).
* ``write_err``: the .err file (what failed, where, the traceback, the input, the versions and what to try).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

EH_EV = 27.211386245988
BOHR_A = 0.529177210903
AU_DEBYE = 2.541746473

ART = r"""
                         .-""-.
                        / .--. \             C   A   T   R   I   N   A
                       / /    \ \
                       | |    | |     Chemical Atoms via Topology: Relativistic
                       | |.-""-.|           Integration and Numerical Analysis
                      ///`.::::.`\
                     ||| ::/  \:: ;
                     ||; ::\__/:: ;
                      \\\ '::::' /
                       `=':-..-'`
"""

SKULL = r"""
                             ___________
                          .-'  *  *  *  '-.
                        .'   (o)     (o)   '.
                       /         /\          \
                      |         /__\          |
                       \    \_________/      /
                        '.    | | | | |    .'
                          '-._|_|_|_|_|_.-'
"""


def _versions():
    out = {"python": platform.python_version()}
    # package metadata, not imports: importing PySide6/rdkit/cclib only to print their versions cost ~2 s per run
    from importlib import metadata
    dist = {"PySide6": "PySide6", "rdkit": "rdkit", "basis_set_exchange": "basis_set_exchange"}
    for m in ("numpy", "scipy", "pyscf", "zquatev", "PySide6", "cclib", "rdkit", "basis_set_exchange"):
        try:
            out[m] = metadata.version(dist.get(m, m))
        except Exception:
            if m in sys.modules:
                out[m] = getattr(sys.modules[m], "__version__", "installed")
    try:
        from pyscf.dft import libxc
        out["libxc"] = libxc.libxc_version()
    except Exception:
        pass
    return out


def _system():
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.1f} GB"
        cores = f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads"
    except Exception:
        ram, cores = "?", f"{os.cpu_count()} threads"
    try:
        from pyscf import lib
        thr = lib.num_threads()
    except Exception:
        thr = "?"
    d = {"host": socket.gethostname(), "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
         "processor": platform.processor() or platform.machine(), "cores": cores, "memory": ram,
         "threads_used": thr}
    try:
        from catrina import resources
        cap = resources.memory_cap_mb()
        if cap:
            d["memory_used_limit"] = resources.format_memory(cap)
        g = resources.scheduler_grant()
        if g["scheduler"]:
            d["batch_job"] = f"{g['scheduler']} job {os.environ.get('SLURM_JOB_ID') or os.environ.get('LSB_JOBID') or os.environ.get('PBS_JOBID') or os.environ.get('JOB_ID')}"
    except Exception:
        pass
    return d


class Report:
    """ORCA-style output file."""

    def __init__(self, path, program, job, argv=None):
        self.path = Path(path)
        self.fh = open(self.path, "w", encoding="utf-8")
        self.t0 = time.time()
        self.program = program
        self.job = job
        self.warnings = []
        self.timings = []
        self.files = []
        self.argv = list(argv if argv is not None else sys.argv)
        self._banner()

    # ---------------------------------------------------------------- primitives
    def w(self, s=""):
        # flushed line by line: the .log grows while the calculation runs (tail -f / less +F, as with ORCA)
        self.fh.write(s + "\n")
        self.fh.flush()

    def title(self, t, char="-"):
        from catrina import log_art
        for line in log_art.subsection(t):
            self.w(line)

    def big(self, t):
        from catrina import log_art
        for line in log_art.section(t):
            self.w(line)

    def box(self, lines):
        from catrina import log_art
        for line in log_art.box(list(lines)):
            self.w(line)

    def kv(self, label, value, width=44):
        self.w(f" {label:<{width}}... {value}")

    def table(self, header, rows, fmt=None):
        self.w(header)
        for r in rows:
            self.w(fmt.format(*r) if fmt else "  ".join(str(x) for x in r))

    def warn(self, msg):
        self.warnings.append(msg)

    def timing(self, name, seconds):
        self.timings.append((name, float(seconds)))

    def file(self, path, what):
        self.files.append((str(path), what))

    # ---------------------------------------------------------------- blocks
    def _banner(self):
        import catrina
        try:
            from catrina._build import build
            bid = build()
        except Exception:
            bid = "unknown"
        from catrina import log_art
        for line in log_art.banner(self.program, self.job, catrina.__version__, bid, cites=[
                ("PySCF (Q. Sun et al.)", "integrals, SCF infrastructure, response"),
                ("Libcint (Q. Sun)", "Gaussian integrals, incl. relativistic ones"),
                ("Libxc (S. Lehtola, M. A. L. Marques et al.)", "exchange-correlation functionals"),
                ("zquatev (T. Shiozaki)", "quaternion (Kramers) eigensolver, 4c SCF"),
                ("Basis Set Exchange (B. P. Pritchard et al.)", "basis sets")]):
            self.w(line)
        v = _versions()
        self.w(" This run uses: " + ", ".join(f"{k} {val}" for k, val in v.items()))
        s = _system()
        self.w(f" Computer: {s['host']} - {s['os']} - {s['cores']} - {s['memory']} RAM - {s['threads_used']} "
               "threads used" + (f" - memory limit {s['memory_used_limit']}" if s.get("memory_used_limit") else "")
               + (f" - {s['batch_job']}" if s.get("batch_job") else ""))
        self.w(f" Started: {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   Working directory: {os.getcwd()}")
        self.w("=" * 80)

    def input_section(self, files=()):
        self.big("Input")
        self.w("COMMAND = " + " ".join(self.argv))
        for f in files:
            p = Path(f)
            if not p.is_file():
                continue
            self.w(f"NAME = {p.name}")
            try:
                data = p.read_bytes()
                text = data.decode("utf-8")
                lines = text.splitlines()
                if len(lines) > 400 or "\0" in text:
                    raise ValueError
                wide = [ln for ln in lines if len(ln) > 300]
                if wide and p.suffix.lower() in (".json", ".gbw") or len(text) > 60000:
                    raise ValueError  # a serialized (JSON) input is summarized, not echoed
                for i, ln in enumerate(lines, 1):
                    self.w(f"|{i:3d}> {ln[:200]}" + (" ..." if len(ln) > 200 else ""))
                self.w(" " * 25 + "****END OF INPUT****")
            except Exception:
                import hashlib
                self.w(f"   (serialized, binary or long file, not echoed: {p.stat().st_size} bytes, "
                       f"sha256 {hashlib.sha256(p.read_bytes()).hexdigest()})")
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    nat = d.get("CATRINANativeSource", {})
                    mol = nat.get("molecule", {})
                    if mol:
                        self.w(f"   molecule: {' '.join(mol.get('symbols', []))}  charge={mol.get('charge')}  "
                               f"multiplicity={mol.get('multiplicity')}  source={mol.get('source', '?')}")
                    bas = nat.get("basis", {}).get("spec")
                    if bas:
                        self.w(f"   basis: {bas}")
                except Exception:
                    pass
        self.w("=" * 80)

    def warnings_section(self):
        if not self.warnings:
            return
        self.w("")
        self.w("=" * 80)
        self.w("WARNINGS".center(80))
        self.w("Please study these warnings very carefully!".center(80))
        self.w("=" * 80)
        for x in self.warnings:
            self.w("")
            self.w("WARNING: " + x)

    def finish(self, ok=True, features=None, elements=None, err_file=None):
        if getattr(self, "summary_out", None) is not None:
            try:
                from catrina import log_beauty
                for line in log_beauty.amoxtli(self.summary_out, getattr(self, "summary_args", None),
                                               self.files, self.timings, self.warnings):
                    self.w(line)
            except Exception as exc:                      # the summary never breaks a finished run
                self.w(f" (summary not written: {type(exc).__name__}: {exc})")
        self.warnings_section()
        summarized = getattr(self, "summary_out", None) is not None
        if self.timings and not summarized:
            self.title("TIMINGS")
            tot = max(t for _, t in self.timings) or 1.0
            for n, t in self.timings:
                self.w(f"{n:<46s}....  {t:12.3f} sec ({100 * t / tot:5.1f}%)")
        if self.files and not summarized:
            self.title("FILES WRITTEN")
            for p, what in self.files:
                self.w(f"  {p}  -  {what}")
        if features is not None:
            from catrina import run_citations as RC
            bib = self.path.with_suffix(".bibtex")
            self.w("")
            self.w(RC.section(features, elements, bib))
        dt = time.time() - self.t0
        d, r = divmod(dt, 86400)
        h, r = divmod(r, 3600)
        m, s = divmod(r, 60)
        from catrina import log_art
        for line in log_art.closing(ok, f"{int(d)} days {int(h)} hours {int(m)} minutes {int(s)} seconds "
                                        f"{int((s % 1) * 1000)} msec"):
            self.w(line)
        if not ok and err_file:
            self.w(f" The error and what to do about it are described in {Path(err_file).name}")
        self.fh.close()


# --------------------------------------------------------------------------------------- .err
HINTS = [
    ("not converge", "The SCF did not converge: raise --max-iter, use --level-shift / --damp if available, start from "
                     "a better guess (--guess-from a converged file), or check charge and multiplicity."),
    ("basis", "A basis-set problem: check the name (Basis Set Exchange names, e.g. cc-pVDZ, def2-SVP, dyall-v2z) and "
              "that it covers every element of the molecule."),
    ("memory", "Not enough memory: use fewer threads, a smaller basis, --eri cd/df, or a computer with more RAM."),
    ("multiplicity", "Charge and multiplicity are inconsistent with the number of electrons: check --charge and "
                     "--multiplicity (or the comment line of the .xyz)."),
    ("No such file", "A file was not found: check the path and that the file is next to the input."),
    ("orbitals cannot be used", "The orbitals of the other program could not be used: start from its geometry "
                                "(--import-mode geometry --basis ...)."),
]


def write_err(path, exc, argv=None, log_tail=None, inputs=()):
    """Write the .err file of a failed run; returns its path."""
    path = Path(path)
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc is not None else ""
    msg = str(exc) if exc is not None else "unknown error"
    import catrina
    try:
        from catrina._build import build
        bid = build()
    except Exception:
        bid = "unknown"
    L = ["CATRINA ERROR REPORT", "=" * 78, "",
         f"Date      : {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
         f"Program   : CATRINA {catrina.__version__} (build {bid})",
         f"Command   : {' '.join(argv if argv is not None else sys.argv)}",
         f"Directory : {os.getcwd()}", "",
         "WHAT HAPPENED", "-" * 13, f"{type(exc).__name__ if exc is not None else 'Error'}: {msg}", ""]
    hints = [h for k, h in HINTS if k.lower() in msg.lower()]
    if hints:
        L += ["WHAT TO TRY", "-" * 11] + [f"* {h}" for h in hints] + [""]
    if tb:
        L += ["WHERE (traceback)", "-" * 17, tb.rstrip(), ""]
    if inputs:
        L += ["INPUT FILES", "-" * 11]
        for f in inputs:
            p = Path(f)
            if p.is_file():
                import hashlib
                L.append(f"{p}  ({p.stat().st_size} bytes, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]})")
        L.append("")
    L += ["SOFTWARE", "-" * 8] + [f"{k:20s} {v}" for k, v in _versions().items()] + [""]
    L += ["COMPUTER", "-" * 8] + [f"{k:20s} {v}" for k, v in _system().items()] + [""]
    if log_tail:
        L += ["LAST LINES OF THE OUTPUT", "-" * 24] + list(log_tail)[-60:] + [""]
    L += ["If you report this problem, attach this file and the input files."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------- SCF analysis
def _atom_of_ao(mol):
    return np.array([int(lab.split()[0]) for lab in mol.ao_labels()])


def _scalar_densities(dm, nao):
    """(P_alpha, P_beta) real nao x nao from restricted/unrestricted/generalized density matrices."""
    dm = np.asarray(dm)
    if dm.ndim == 3:
        return np.asarray(dm[0].real), np.asarray(dm[1].real)
    if dm.shape[0] == 2 * nao:
        return np.asarray(dm[:nao, :nao].real), np.asarray(dm[nao:, nao:].real)
    return np.asarray(dm.real) / 2, np.asarray(dm.real) / 2


def populations(mol, dm):
    S = mol.intor("int1e_ovlp")
    nao = mol.nao_nr()
    Pa, Pb = _scalar_densities(dm, nao)
    P = Pa + Pb
    aoat = _atom_of_ao(mol)
    Z = np.array([mol.atom_charge(i) for i in range(mol.natm)], float)
    PS = P @ S
    gross = np.diag(PS)
    mull = np.array([gross[aoat == a].sum() for a in range(mol.natm)])
    w, U = np.linalg.eigh(S)
    Sh = U @ np.diag(np.sqrt(w)) @ U.T
    lo = np.diag(Sh @ P @ Sh)
    low = np.array([lo[aoat == a].sum() for a in range(mol.natm)])
    PaS, PbS = Pa @ S, Pb @ S
    B = np.zeros((mol.natm, mol.natm))
    for a in range(mol.natm):
        ia = aoat == a
        for b in range(mol.natm):
            if a == b:
                continue
            ib = aoat == b
            B[a, b] = 2 * (np.sum(PaS[np.ix_(ia, ib)] * PaS[np.ix_(ib, ia)].T)
                           + np.sum(PbS[np.ix_(ia, ib)] * PbS[np.ix_(ib, ia)].T))
    VA = np.zeros(mol.natm)
    for a in range(mol.natm):
        ia = aoat == a
        VA[a] = 2 * mull[a] - np.sum(PS[np.ix_(ia, ia)] * PS[np.ix_(ia, ia)].T)
    Ps = Pa - Pb
    spin = np.diag(Ps @ S)
    spin_at = np.array([spin[aoat == a].sum() for a in range(mol.natm)])
    return {"Z": Z, "mulliken_pop": mull, "mulliken_q": Z - mull, "mulliken_ao": gross, "loewdin_pop": low,
            "loewdin_q": Z - low, "loewdin_ao": lo, "mayer_bonds": B, "mayer_valence": VA, "spin_mulliken": spin_at,
            "open_shell": bool(np.abs(Ps).max() > 1e-8)}


def _reduced_orbital_charges(rep, mol, ao_pop):
    labels = mol.ao_labels(fmt=False)
    shells = "spdfghi"
    for a in range(mol.natm):
        first = True
        for l in range(0, 7):
            idx = [i for i, lab in enumerate(labels) if lab[0] == a and _l_of(lab) == l]
            if not idx:
                continue
            tot = float(sum(ao_pop[i] for i in idx))
            comp = {}
            for i in idx:
                comp[labels[i][3] or shells[l]] = comp.get(labels[i][3] or shells[l], 0.0) + float(ao_pop[i])
            for k, (name, val) in enumerate(comp.items()):
                head = f"{a:3d} {mol.atom_pure_symbol(a):2s}" if first else " " * 6
                first = False
                tail = f"  {shells[l]} :{tot:12.6f}" if k == 0 else ""
                rep.w(f"{head} {name:8s}:{val:12.6f}{tail}")
        rep.w("")


def _l_of(lab):
    s = lab[2].lstrip("0123456789")
    return "spdfghi".index(s[0]) if s and s[0] in "spdfghi" else -1


def pyscf_format_section(rep, args, mol, out, hist, result=None, dirac=None):
    """Header, flags, cycles, converged energy, SCF Summaries and orbital energies in PySCF's own format."""
    from catrina import pyscf_log as PL
    method = getattr(args, "method", "rhf")
    rep.big("PYSCF-FORMAT OUTPUT")
    rep.w("What follows is what PySCF prints for the same calculation: its own routines write the header and the")
    rep.w("flags; the cycles, energies and orbital energies are those of CATRINA's solver.")
    rep.w("")
    rep.w(PL.header(mol).rstrip())
    rep.w("")
    c = None
    try:
        c = getattr(getattr(dirac, "c", None), "real", None) or getattr(dirac, "speed_of_light", None)
    except Exception:
        c = None
    rep.w(PL.flags(mol, method, xc=getattr(args, "xc", None), conv=getattr(args, "conv", 1e-8),
                   max_cycle=getattr(args, "max_iter", 100), interaction=getattr(args, "interaction", "coulomb"),
                   light_speed=c).rstrip())
    rep.w("")
    if hist:
        rows = []
        prev = None
        for h in hist:
            e = h.get("energy")
            de = h.get("dE")
            if de is None:
                de = 0.0 if prev is None else e - prev
            prev = e
            rows.append(dict(cycle=int(h.get("iteration", len(rows) + 1)), E=e, dE=de,
                             g=h.get("max_gradient", h.get("gradient", float("nan"))), ddm=h.get("max_ddm")))
        rep.w(PL.cycles([("SCF cycles", rows, [])]).rstrip())
        rep.w("")
    if "e_tot" in out:
        terms = dict(out.get("energy_terms") or {})
        if "nuclear_repulsion" not in terms:
            try:
                terms["nuclear_repulsion"] = float(out.get("e_nuc", mol.energy_nuc()))
            except Exception:
                pass
        if out.get("e_one") is not None:
            terms.setdefault("one_electron", out["e_one"])
        if not method.endswith("ks"):
            terms.pop("xc", None)
        if "one_electron" in terms and "nuclear_repulsion" in terms and "coulomb" not in terms:
            terms["two_electron"] = float(out["e_tot"]) - terms["nuclear_repulsion"] - terms["one_electron"]
        gap = None
        en, occ, nneg = None, None, 0
        if dirac is not None and getattr(dirac, "mo_energy", None) is not None:
            en = np.asarray(dirac.mo_energy)
            nneg = int(getattr(dirac, "n_negative_energy", 0))
            nel = int(mol.nelectron)
            occ = np.zeros(len(en))
            occ[nneg:nneg + nel] = 1.0
        elif result is not None and getattr(result, "mo_energy", None) is not None:
            en, occ = np.asarray(result.mo_energy), np.asarray(result.mo_occ)
        if en is not None and en.ndim == 1 and occ is not None:
            idx = np.where(occ > 0.5 * max(1.0, occ.max()) * 0.5)[0]
            if len(idx) and idx.max() + 1 < len(en):
                gap = (en[idx.max() + 1] - en[idx.max()]) * EH_EV
        rep.w(PL.summary(float(out["e_tot"]), bool(out.get("converged", True)), terms, gap_ev=gap).rstrip())
        rep.w("")
        if en is not None:
            if en.ndim == 1:
                rep.w(PL.mo_energies(en, occ, n_neg=nneg).rstrip())
            else:
                for k, name in enumerate(("alpha", "beta")):
                    rep.w(f"**** MO energy ({name}) ****")
                    for i, x in enumerate(en[k]):
                        rep.w(f"MO #{i + 1:<4d} energy= {x:<19.15g} occ= {float(occ[k][i]):g}")


def scf_report(rep: Report, args, mol, m, result=None, out=None, history=None, settings=None, dirac=None):
    """Fill the electronic-structure log of a catrina-scf run."""
    out = out or {}
    method = getattr(args, "method", "")
    rep.input_section([args.structure] if not str(args.structure).startswith("smiles:") else [])
    jobs = []
    if getattr(args, "optimize", False):
        jobs.append("Geometry Optimization")
    if getattr(args, "frequencies", False):
        jobs.append("Frequencies")
    if getattr(args, "md", 0):
        jobs.append("Molecular Dynamics")
    rep.box([(" + ".join(jobs) if jobs else "Single Point Calculation")])
    # geometry
    rep.title("CARTESIAN COORDINATES (ANGSTROEM)")
    for i in range(mol.natm):
        x, y, z = mol.atom_coord(i) * BOHR_A
        rep.w(f"  {mol.atom_pure_symbol(i):2s} {x:14.6f} {y:12.6f} {z:12.6f}")
    rep.title("CARTESIAN COORDINATES (A.U.)")
    from pyscf.data import elements
    rep.w("  NO LB      ZA        MASS         X              Y              Z")
    for i in range(mol.natm):
        x, y, z = mol.atom_coord(i)
        zc = mol.atom_charge(i)
        rep.w(f"  {i:2d} {mol.atom_pure_symbol(i):2s} {zc:9.4f} {elements.MASSES[int(elements.charge(mol.atom_pure_symbol(i)))]:10.3f}"
              f" {x:14.6f} {y:14.6f} {z:14.6f}")
    try:
        from catrina.structure_tools import analyse
        g = analyse([mol.atom_pure_symbol(i) for i in range(mol.natm)], mol.atom_coords(), mol.charge, mol.spin + 1)
        rep.title("GEOMETRY ANALYSIS")
        rep.kv("Formula", g["formula"])
        rep.kv("Point group (geometry)", g["point_group"])
        rep.kv("Rotor", g["rotor"])
        rep.kv("Mass (amu)", f"{g['mass_amu']:.5f}")
        rep.w("")
        rep.w(" Bond lengths (Angstrom), R < 1.2 x sum of covalent radii:")
        for b in g["bonds"]:
            rep.w(f"   {'-'.join(b['atoms']):14s} {b['length_angstrom']:10.5f}")
        if g["angles"]:
            rep.w(" Angles (degrees):")
            for a in g["angles"][:200]:
                rep.w(f"   {'-'.join(a['atoms']):18s} {a['degrees']:10.3f}")
        rep.w(" Rotational constants (cm-1): " + "  ".join(f"{b:.6f}" if math.isfinite(b) else "inf"
                                                        for b in g["rotational_constants_cm-1"]))
        rep.w(" Rotational constants (MHz) : " + "  ".join(f"{b * 1000:.3f}" if math.isfinite(b) else "inf"
                                                        for b in g["rotational_constants_GHz"]))
    except Exception as exc:
        rep.warn(f"geometry analysis not printed ({exc})")
    # basis
    rep.title("BASIS SET INFORMATION")
    groups = {}
    for i in range(mol.natm):
        groups.setdefault(mol.atom_pure_symbol(i), []).append(i)
    rep.w(f"There are {len(groups)} groups of distinct atoms")
    rep.w("")
    for k, (el, atoms) in enumerate(groups.items(), 1):
        ia = atoms[0]
        prim, cont, pattern = {}, {}, {}
        for ib in range(mol.nbas):
            if mol.bas_atom(ib) != ia:
                continue
            l = "spdfghi"[mol.bas_angular(ib)]
            nprim, nctr = mol.bas_nprim(ib), mol.bas_nctr(ib)
            prim[l] = prim.get(l, 0) + nprim
            cont[l] = cont.get(l, 0) + nctr
            pattern.setdefault(l, []).extend([str(nprim)] * nctr)
        ps = "".join(f"{v}{l}" for l, v in prim.items())
        cs = "".join(f"{v}{l}" for l, v in cont.items())
        pat = "/".join("".join(v) for v in pattern.values())
        rep.w(f" Group {k:3d} Type {el:2s} : {ps} contracted to {cs} pattern {{{pat}}}")
    rep.w("")
    rep.kv("Basis set", getattr(args, "basis", ""))
    rep.kv("Number of basis functions", mol.nao_nr())
    rep.kv("Number of shells", mol.nbas)
    rep.kv("Maximum angular momentum", max(mol.bas_angular(i) for i in range(mol.nbas)))
    rep.kv("Spherical (pure) functions", "yes" if not mol.cart else "no (Cartesian)")
    S = mol.intor("int1e_ovlp")
    smin = float(np.linalg.eigvalsh(S)[0])
    rep.kv("Smallest eigenvalue of the overlap", f"{smin:.3e}")
    if smin < 1e-6:
        rep.warn(f"the basis is nearly linearly dependent (smallest overlap eigenvalue {smin:.1e})")
    rep.kv("Nuclear repulsion energy", f"{mol.energy_nuc():.10f} Eh")
    # settings
    rep.big("CATRINA SCF")
    rep.title("SCF SETTINGS")
    rep.w("Hamiltonian:")
    kind = {"rhf": "Restricted Hartree-Fock", "uhf": "Unrestricted Hartree-Fock", "ghf": "Generalized (2c) Hartree-Fock",
            "rks": "Restricted Kohn-Sham", "uks": "Unrestricted Kohn-Sham", "gks": "Generalized (2c) Kohn-Sham",
            "dhf": "Dirac-Hartree-Fock (4c)", "dks": "Dirac-Kohn-Sham (4c)"}.get(method, method)
    rep.kv(" Method", kind)
    if method.endswith("ks"):
        rep.kv(" Exchange-correlation functional", getattr(args, "xc", ""))
        try:
            from pyscf.dft import libxc
            hyb = libxc.hybrid_coeff(args.xc)
            om, alpha, beta = libxc.rsh_coeff(args.xc)
            rep.kv("   Fraction of exact (HF) exchange", f"{hyb:.6f}")
            if om:
                rep.kv("   Range separation omega", f"{om:.4f}")
        except Exception:
            pass
        rep.kv(" Integration grid level", getattr(args, "grid_level", ""))
    rep.kv(" One-electron Hamiltonian", getattr(args, "hamiltonian", "nr") if method not in ("dhf", "dks")
           else f"Dirac ({getattr(args, 'interaction', 'coulomb')} interaction)")
    rep.kv(" Nuclear model", getattr(args, "nucleus", "gaussian") + (" + Uehling" if getattr(args, "uehling", False) else ""))
    rep.w("")
    rep.w("General Settings:")
    rep.kv(" Total charge", mol.charge)
    rep.kv(" Multiplicity", mol.spin + 1)
    rep.kv(" Number of electrons", mol.nelectron)
    rep.kv(" Basis dimension", mol.nao_nr())
    rep.kv(" Two-electron integrals", getattr(args, "eri", "exact"))
    rep.kv(" Energy convergence", f"{getattr(args, 'conv', 1e-8):.1e} Eh")
    rep.kv(" Maximum iterations", getattr(args, "max_iter", ""))
    rep.kv(" Convergence acceleration", "DIIS (Pulay)")
    rep.kv(" Starting orbitals", getattr(args, "guess_from", "auto"))
    if getattr(args, "pcm", None):
        rep.kv(" Solvent model", f"{args.pcm} ({getattr(args, 'solvent', '')})")
    for k, v in (settings or {}).items():
        rep.kv(" " + k, v)
    # iterations
    hist = history if history is not None else out.get("history") or []
    if hist:
        rep.title("SCF ITERATIONS")
        rep.w("Iteration    Energy (Eh)               Delta-E       Max gradient")
        rep.w("-" * 70)
        for h in hist:
            de = h.get("dE", 0.0) or 0.0
            g = h.get("max_gradient", h.get("gradient", float("nan")))
            rep.w(f"{h.get('iteration', 0):5d}    {h.get('energy', float('nan')):22.12f}  {de:12.3e}  {g:12.3e}")
    conv = out.get("converged")
    if conv is not None:
        if conv:
            rep.box(["SUCCESS", f"SCF CONVERGED AFTER {out.get('iterations', len(hist)):3d} CYCLES"])
        else:
            rep.box(["FAILURE", f"SCF NOT CONVERGED AFTER {out.get('iterations', len(hist)):3d} CYCLES"])
            rep.warn("the SCF did not converge: the energy and every property below are not reliable")
    try:
        pyscf_format_section(rep, args, mol, out, hist, result, dirac)
    except Exception as exc:
        rep.warn(f"PySCF-format block incomplete: {type(exc).__name__}: {exc}")
    # energy
    if "e_tot" in out:
        rep.title("TOTAL SCF ENERGY")
        E = out["e_tot"]
        rep.w(f"Total Energy       : {E:24.14f} Eh {E * EH_EV:20.5f} eV")
        rep.w("")
        rep.w("Components:")
        terms = out.get("energy_terms") or {}
        enuc = out.get("e_nuc", terms.get("nuclear_repulsion", mol.energy_nuc()))
        e1 = out.get("e_one", terms.get("one_electron"))
        ej = out.get("e_coul", terms.get("coulomb"))
        ek = out.get("e_exch", terms.get("exchange"))
        exc = out.get("e_xc", terms.get("xc"))
        rep.w(f"Nuclear Repulsion  : {enuc:24.14f} Eh {enuc * EH_EV:20.5f} eV")
        rep.w(f"Electronic Energy  : {E - enuc:24.14f} Eh {(E - enuc) * EH_EV:20.5f} eV")
        if e1 is not None:
            rep.w(f"One Electron Energy: {e1:24.14f} Eh {e1 * EH_EV:20.5f} eV")
            rep.w(f"Two Electron Energy: {E - enuc - e1:24.14f} Eh {(E - enuc - e1) * EH_EV:20.5f} eV")
        for lab, v in (("  Coulomb", ej), ("  Exchange (HF)", ek), ("  XC (DFT)", exc)):
            if v:
                rep.w(f"{lab:<19s}: {v:24.14f} Eh")
        if result is not None and getattr(args, "hamiltonian", "nr") == "nr" and method in ("rhf", "uhf", "rks", "uks"):
            Pa, Pb = _scalar_densities(result.dm, mol.nao_nr())
            T = float(np.sum((Pa + Pb) * mol.intor("int1e_kin")))
            rep.w("")
            rep.w("Virial components:")
            rep.w(f"Potential Energy   : {E - T:24.14f} Eh")
            rep.w(f"Kinetic Energy     : {T:24.14f} Eh")
            rep.w(f"Virial Ratio       : {-(E - T) / T:24.14f}")
        if out.get("s2") is not None:
            rep.w("")
            S2 = out["s2"]
            s = (mol.spin) / 2
            rep.w(f"Expectation value of <S**2>     : {S2:12.6f}")
            rep.w(f"Ideal value S*(S+1) for S={s:.1f}  : {s * (s + 1):12.6f}")
            rep.w(f"Deviation                       : {S2 - s * (s + 1):12.6f}")
            if S2 - s * (s + 1) > 0.1:
                rep.warn(f"spin contamination: <S**2> = {S2:.4f} vs {s * (s + 1):.4f}")
    # orbitals
    if result is not None and getattr(result, "mo_energy", None) is not None:
        rep.title("ORBITAL ENERGIES")
        en = np.asarray(result.mo_energy)
        occ = np.asarray(result.mo_occ)
        blocks = [("", en, occ)] if en.ndim == 1 else [("SPIN UP ORBITALS", en[0], occ[0]),
                                                       ("SPIN DOWN ORBITALS", en[1], occ[1])]
        for name, e_, o_ in blocks:
            if name:
                rep.w(name)
            rep.w("  NO   OCC          E(Eh)            E(eV)")
            nocc = int(np.sum(o_ > 1e-8))
            for i in range(min(len(e_), nocc + 10)):
                rep.w(f"{i:4d}   {o_[i]:6.4f} {e_[i]:16.6f} {e_[i] * EH_EV:16.4f}")
            if len(e_) > nocc + 10:
                rep.w("*Only the first 10 virtual orbitals were printed.")
            if 0 < nocc < len(e_):
                gap = (e_[nocc] - e_[nocc - 1]) * EH_EV
                rep.w(f"HOMO-LUMO gap: {gap:.4f} eV")
                if gap < 0.5:
                    rep.warn(f"small HOMO-LUMO gap ({gap:.2f} eV): check the occupation / multiplicity")
            rep.w("")
        # populations
        try:
            pop = populations(mol, result.dm)
            rep.box(["MULLIKEN POPULATION ANALYSIS"])
            rep.title("MULLIKEN ATOMIC CHARGES")
            for a in range(mol.natm):
                extra = f"   spin {pop['spin_mulliken'][a]:10.6f}" if pop["open_shell"] else ""
                rep.w(f"{a:4d} {mol.atom_pure_symbol(a):2s}: {pop['mulliken_q'][a]:12.6f}{extra}")
            rep.w(f"Sum of atomic charges: {pop['mulliken_q'].sum():12.7f}")
            rep.title("MULLIKEN REDUCED ORBITAL CHARGES")
            _reduced_orbital_charges(rep, mol, pop["mulliken_ao"])
            rep.box(["LOEWDIN POPULATION ANALYSIS"])
            rep.title("LOEWDIN ATOMIC CHARGES")
            for a in range(mol.natm):
                rep.w(f"{a:4d} {mol.atom_pure_symbol(a):2s}: {pop['loewdin_q'][a]:12.6f}")
            rep.title("LOEWDIN REDUCED ORBITAL CHARGES")
            _reduced_orbital_charges(rep, mol, pop["loewdin_ao"])
            rep.box(["MAYER POPULATION ANALYSIS"])
            rep.w("  NA   - Mulliken gross atomic population")
            rep.w("  ZA   - Total nuclear charge")
            rep.w("  QA   - Mulliken gross atomic charge")
            rep.w("  VA   - Mayer's total valence")
            rep.w("  BVA  - Mayer's bonded valence")
            rep.w("  FA   - Mayer's free valence")
            rep.w("")
            rep.w("  ATOM       NA         ZA         QA         VA         BVA        FA")
            for a in range(mol.natm):
                bva = pop["mayer_bonds"][a].sum()
                rep.w(f"{a:4d} {mol.atom_pure_symbol(a):2s} {pop['mulliken_pop'][a]:10.4f} {pop['Z'][a]:10.4f} "
                      f"{pop['mulliken_q'][a]:10.4f} {pop['mayer_valence'][a]:10.4f} {bva:10.4f} "
                      f"{pop['mayer_valence'][a] - bva:10.4f}")
            rep.w("")
            rep.w("  Mayer bond orders larger than 0.100000")
            items = [(a, b, pop["mayer_bonds"][a, b]) for a in range(mol.natm) for b in range(a + 1, mol.natm)
                     if pop["mayer_bonds"][a, b] > 0.1]
            line = ""
            for k, (a, b, v) in enumerate(items, 1):
                line += f"B({a:3d}-{mol.atom_pure_symbol(a):2s},{b:3d}-{mol.atom_pure_symbol(b):2s}) : {v:8.4f} "
                if k % 3 == 0:
                    rep.w(line)
                    line = ""
            if line:
                rep.w(line)
            # dipole
            Pa, Pb = _scalar_densities(result.dm, mol.nao_nr())
            from pyscf.data import elements as E_
            masses = np.array([E_.MASSES[int(mol.atom_charge(i))] if mol.atom_charge(i) > 0 else 0.0
                               for i in range(mol.natm)])
            com = masses @ mol.atom_coords() / masses.sum()
            with mol.with_common_orig(com):
                r = mol.intor("int1e_r")
            el = -np.einsum("xij,ji->x", r, Pa + Pb, optimize=True)
            nu = np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords() - com, optimize=True)
            tot = el + nu
            rep.title("DIPOLE MOMENT")
            rep.kv("Choice of origin", "centre of mass", 24)
            rep.w("                                X                 Y                 Z")
            rep.w(f"Electronic contribution: {el[0]:17.9f} {el[1]:17.9f} {el[2]:17.9f}")
            rep.w(f"Nuclear contribution   : {nu[0]:17.9f} {nu[1]:17.9f} {nu[2]:17.9f}")
            rep.w("                        -----------------------------------------")
            rep.w(f"Total Dipole Moment    : {tot[0]:17.9f} {tot[1]:17.9f} {tot[2]:17.9f}")
            rep.w("                        -----------------------------------------")
            rep.w(f"Magnitude (a.u.)       : {np.linalg.norm(tot):17.9f}")
            rep.w(f"Magnitude (Debye)      : {np.linalg.norm(tot) * AU_DEBYE:17.9f}")
            if abs(mol.charge) > 0:
                rep.w("(charged molecule: the dipole moment depends on the origin)")
        except Exception as exc:
            rep.warn(f"population analysis not printed ({type(exc).__name__}: {exc})")
    elif method in ("dhf", "dks"):
        pe = out.get("positive_energy_orbital_energies") or []
        if pe:
            rep.title("SPINOR ENERGIES (POSITIVE-ENERGY BRANCH)")
            nneg = out.get("n_negative_energy_solutions", 0)
            rep.w(f"{nneg} negative-energy solutions are not listed. Closed shells: Kramers pairs (two lines each).")
            rep.w("  NO   OCC          E(Eh)            E(eV)")
            ne = mol.nelectron
            for i, e_ in enumerate(pe[:ne + 20]):
                rep.w(f"{i:4d}   {1.0 if i < ne else 0.0:6.4f} {e_:16.6f} {e_ * EH_EV:16.4f}")
            if len(pe) > ne + 20:
                rep.w("*Only the first 20 virtual spinors were printed.")
            if 0 < ne < len(pe):
                rep.w(f"HOMO-LUMO gap: {(pe[ne] - pe[ne - 1]) * EH_EV:.4f} eV")
        rep.w("")
        rep.w("Four-component run: the QTAIM engine (catrina-engine) analyses the four-component density.")
    # properties
    props_section(rep, out)


_SKIP = {"method", "hamiltonian", "xc", "two_electron", "converged", "iterations", "e_tot", "e_nuc", "e_one", "e_coul",
         "e_exch", "e_xc", "s2", "orbital_energies", "history", "molecule", "basis_provenance", "nuclear_model",
         "seconds", "four_component_representation", "energy_terms", "molden",
         "positive_energy_orbital_energies", "n_negative_energy_solutions"}

_TITLES = {"excited_states": "EXCITED STATES (LINEAR RESPONSE)", "polarizability_au": "STATIC POLARIZABILITY (a.u.)",
           "nmr_shielding_ppm": "NMR SHIELDING TENSORS (ppm, GIAO)", "ibo": "INTRINSIC BOND ORBITALS",
           "aromaticity": "AROMATICITY INDICES", "iqa": "INTERACTING QUANTUM ATOMS (IQA)",
           "pauli_first_order": "FIRST-ORDER PAULI CORRECTIONS", "efg": "ELECTRIC FIELD GRADIENTS",
           "geometry": "GEOMETRY OPTIMIZATION / FREQUENCIES", "md": "MOLECULAR DYNAMICS", "fukui": "FUKUI FUNCTIONS",
           "elf_topology": "ELF TOPOLOGY", "g_tensor": "EPR g TENSOR", "hyperfine": "HYPERFINE COUPLING TENSORS",
           "solvation": "SOLVATION", "fde": "FROZEN-DENSITY EMBEDDING", "external_perturbation": "EXTERNAL FIELD / CHARGES",
           "nuclear_model_qed": "NUCLEAR MODEL AND QED"}


def _fmt_value(v, ind=0):
    pad = " " * ind
    if isinstance(v, dict):
        out = []
        for k, x in v.items():
            if isinstance(x, (dict, list)) and not (isinstance(x, list) and len(x) <= 6 and
                                                   all(isinstance(y, (int, float)) for y in x)):
                out.append(f"{pad}{k}:")
                out += _fmt_value(x, ind + 2)
            else:
                out.append(f"{pad}{k:<40s} {_short(x)}")
        return out
    if isinstance(v, list):
        if v and all(isinstance(y, (int, float)) for y in v):
            rows = [v[i:i + 6] for i in range(0, len(v), 6)]
            return [pad + "  ".join(f"{y:14.8f}" if isinstance(y, float) else f"{y:14d}" for y in r) for r in rows[:200]]
        if v and all(isinstance(y, list) for y in v):
            return [pad + "  ".join(f"{y:14.8f}" if isinstance(y, float) else str(y) for y in r) for r in v[:300]]
        out = []
        for i, x in enumerate(v[:300]):
            out.append(f"{pad}[{i}]")
            out += _fmt_value(x, ind + 2)
        return out
    return [pad + _short(v)]


def _short(x):
    if isinstance(x, float):
        return f"{x:.10f}" if abs(x) < 1e6 else f"{x:.6e}"
    if isinstance(x, list):
        return "  ".join(_short(y) for y in x)
    return str(x)


def props_section(rep: Report, out: dict):
    for k, v in out.items():
        if k in _SKIP or v is None:
            continue
        rep.title(_TITLES.get(k, k.replace("_", " ").upper()))
        try:
            v = json.loads(json.dumps(v, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            for ln in _fmt_value(v):
                rep.w(ln)
        except Exception as exc:
            rep.w(f"(not printable: {exc})")
