"""Correlated energies on any CATRINA SCF reference: nonrelativistic, scalar relativistic (DKH1/2, ZORA,
SFX2C1e), two-component spin-orbit (X2C1e, X2C1e-SNSO, ZORA-SO) and four-component Dirac-Coulomb(-Gaunt/Breit).

    catrina-scf mo.xyz --method rhf --hamiltonian dkh2 --basis cc-pVTZ-DK --correlation "ccsd(t)"
    catrina-scf mo.xyz --method ghf --hamiltonian x2c1e --basis dyall-v2z --correlation ccsd --frozen-core auto
    catrina-scf mo.xyz --method dhf --basis dyall-v2z --correlation mrcisd --cas 2,4 --corr-roots 3

Methods (static: multiconfigurational references; dynamic: everything built on a reference)
    mp2, mp2.5, mp3, mp4(dq), mp4(sdq), mp4                 Moller-Plesset (catrina.manybody for mp2.5-mp4)
    scs-mp2, sos-mp2                                        spin-component-scaled MP2 (rhf/uhf)
    cisd, cisd+q, lccd, lccsd (cepa(0)), cepa(1), cepa(3),  CI and coupled-pair functionals
      acpf, aqcc
    ccd, ccsd, ccsd(t), qcisd, qcisd(t)                     coupled cluster / quadratic CI
    bccd, bccd(t), ccsdt, ccsdt(q), ccsdtq                  Brueckner, full triples and quadruples (rhf; uhf ccsdt)
    fci, hci                                                full CI; heat-bath selected CI + PT2 (no active space)
    casci, casscf, nevpt2, caspt2, mrcisd, dmrg             multireference, active space --cas electrons,orbitals

Routes
    restricted / unrestricted scalar references (rhf, uhf with nr, sfx2c1e, dkh1, dkh2, zora): PySCF's
      spin-adapted solvers (Sun et al., J. Chem. Phys. 153, 024109 (2020)) with the one-electron operator of the
      CATRINA SCF (the relativistic Hamiltonian enters through h, as in the SCF);
    spinor references (ghf with x2c1e / x2c1e-snso / zora-so, and dhf): the spinor (Kramers-unrestricted)
      Hamiltonian of the correlation engine (catrina.engine.correlated: GMP2, GCISD, GCCSD, GCCSD(T), GAS-CI for
      FCI/CASCI/MRCISD, block2 DMRG), with no-pair four-component integrals for DHF (Visscher, Lee & Dyall,
      J. Chem. Phys. 105, 8769 (1996)) and the X2C-1e (2c) integrals otherwise. Active spaces count spinors.
"""
from __future__ import annotations

import time

import os

import numpy as np

from catrina.manybody import METHODS as MANYBODY

SINGLE = ("mp2", "cisd", "qcisd", "qcisd(t)", "ccsd", "ccsd(t)")
# closed/open-shell scalar references only (spin-adapted PySCF solvers): spin-component-scaled MP2, full triples
# and quadruples, Brueckner doubles
SCALAR_ONLY = ("scs-mp2", "sos-mp2", "ccsdt", "ccsdt(q)", "ccsdtq", "bccd", "bccd(t)", "lno-ccsd", "lno-ccsd(t)", "mp2-f12", "ccsd-f12", "ccsd(t)-f12", "ccsd-f12a", "ccsd(t)-f12a", "ccsd-f12b", "ccsd(t)-f12b", "pno-mp2")
MULTI = ("casci", "casscf", "nevpt2", "caspt2", "ms-caspt2", "xms-caspt2", "qd-nevpt2", "mrcisd", "dmrg")
METHODS = SINGLE + MANYBODY + SCALAR_ONLY + ("fci", "hci", "cipsi") + MULTI
# static (multiconfigurational reference) and dynamic correlation, as used by the benchmark matrix
STATIC = ("casci", "casscf", "dmrg", "hci", "cipsi", "fci")
DYNAMIC = SINGLE + MANYBODY + SCALAR_ONLY + ("nevpt2", "caspt2", "mrcisd")

# core orbitals (spatial) frozen by --frozen-core auto: the noble-gas cores (as ORCA and Gaussian do)
_CORE_BY_PERIOD = [(2, 0), (10, 1), (18, 5), (36, 9), (54, 18), (86, 27), (118, 43)]


def auto_core(mol):
    n = 0
    for i in range(mol.natm):
        z = int(mol.atom_charge(i)) + int(getattr(mol, "_ecp_charge", lambda *_: 0)(i) if False else 0)
        z = int(round(mol.atom_charge(i)))
        core = 0
        for zmax, nc in _CORE_BY_PERIOD:
            if z <= zmax:
                break
            core = {2: 1, 10: 5, 18: 9, 36: 18, 54: 27, 86: 43}.get(zmax, core)
        n += core
    return n


# double-hybrid functionals: (exchange-correlation of the SCF, opposite-spin and same-spin MP2 scaling) on KS orbitals
DOUBLE_HYBRIDS = {
    "b2plyp": ("0.53*HF + 0.47*B88, 0.73*LYP", 0.27, 0.27),                   # Grimme, JCP 124, 034108 (2006)
    "b2gp-plyp": ("0.65*HF + 0.35*B88, 0.64*LYP", 0.36, 0.36),                # Karton et al., JPCA 112, 12868 (2008)
    "mpw2plyp": ("0.55*HF + 0.45*GGA_X_MPW91, 0.75*LYP", 0.25, 0.25),         # Schwabe & Grimme, PCCP 8, 4398 (2006)
    "pbe0-dh": ("0.5*HF + 0.5*PBE, 0.875*PBE", 0.125, 0.125),                 # Bremond & Adamo, JCP 135, 024106 (2011)
    "pbe-qidh": ("0.693361*HF + 0.306639*PBE, 0.666667*PBE", 0.333333, 0.333333),   # Bremond et al., JCP 140, 18A516
}


def double_hybrid_pt2(args, mol, ctx, log):
    """The MP2 part of a double hybrid on the Kohn-Sham orbitals and orbital energies of the SCF (RKS/UKS, any
    scalar Hamiltonian): E_PT2 = c_os E_os + c_ss E_ss."""
    from pyscf import mp, scf
    from catrina.scf_native import one_electron
    name = args._double_hybrid
    xc, cos, css = DOUBLE_HYBRIDS[name]
    r = ctx["result"]
    unr = args.method == "uks"
    h, _ = one_electron(mol, args.hamiltonian, False, ctx.get("nuclear_model"))
    mf = (scf.UHF if unr else scf.RHF)(mol)
    mf.verbose = 0
    mf.get_hcore = lambda *a, **k: np.asarray(h).real
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
    mf.e_tot, mf.converged = float(r.e_tot), True
    fc = getattr(args, "frozen_core", "0") or "0"
    nf = auto_core(mol) if str(fc).lower() == "auto" else int(fc)
    s = mp.MP2(mf, frozen=nf or None)
    s.verbose = 0
    s.kernel()
    e_os, e_ss = _mp2_spin_components(s, unr)
    e2 = cos * e_os + css * e_ss
    log(f"double hybrid {name.upper()}: E(KS part) = {r.e_tot:.12f}  E_os = {e_os:.10f}  E_ss = {e_ss:.10f}  "
        f"E_PT2 = {e2:.12f}  E = {r.e_tot + e2:.12f} Eh")
    return {"functional": name, "xc_scf": xc, "c_os": cos, "c_ss": css, "e_ks_part": float(r.e_tot),
            "e_opposite_spin": e_os, "e_same_spin": e_ss, "e_pt2": float(e2), "e_total": float(r.e_tot + e2),
            "frozen_core_orbitals": nf, "note": "no dispersion correction"}


def supported(method, reference, hamiltonian="nr"):
    """(True, '') if --correlation method runs on this SCF reference (rhf, uhf, ghf, dhf), else (False, reason).
    Every method runs with every Hamiltonian of its reference type."""
    m = method.lower()
    if m in ("hf", "scf", ""):
        return True, ""
    if m not in METHODS:
        return False, f"unknown method {method}"
    if reference in ("rks", "uks", "gks", "dks"):
        return False, "correlated methods need a Hartree-Fock reference"
    if m in SCALAR_ONLY and reference in ("ghf", "dhf"):
        return False, "spin-adapted solver: rhf/uhf references only"
    if m in ("ccsdt(q)", "ccsdtq") and reference != "rhf":
        return False, "rhf references only"
    return True, ""


def parse_cas(text):
    if not text:
        return None
    a = [int(x) for x in str(text).replace("(", "").replace(")", "").split(",")]
    if len(a) != 2 or a[0] < 0 or a[1] <= 0:
        raise SystemExit("--cas: electrons,orbitals (e.g. 2,2)")
    return a[0], a[1]


def _check_cas(method, cas, mol, args):
    """A clear message for an active space the molecule cannot hold (instead of an index error later).
    Units: spinors for ghf/dhf references, spatial orbitals for rhf/uhf."""
    if cas is None or method not in MULTI:
        return
    ne, no = cas
    nel = int(mol.nelectron)
    spinors = args.method in ("ghf", "dhf")
    unit = "spinors" if spinors else "orbitals"
    if ne > nel:
        raise SystemExit(f"active space ({ne},{no}): {ne} active electrons, but the molecule has {nel}")
    if ne > (no if spinors else 2 * no):
        raise SystemExit(f"active space ({ne},{no}): more electrons than {no} active {unit} can hold")
    inactive = nel - ne
    if spinors:
        need, have = inactive + no, 2 * mol.nao_nr()
    elif method in ("mrcisd", "dmrg"):                         # spin-orbital route: no parity condition
        need, have = inactive + 2 * no, 2 * mol.nao_nr()
        unit = "spin orbitals"
    else:
        if inactive % 2:
            raise SystemExit(f"active space ({ne},{no}): the {inactive} inactive electrons must be an even number "
                             f"(doubly occupied orbitals); with {nel} electrons use e.g. ({ne + 1},{no}) or "
                             f"({ne - 1},{no})")
        need, have = inactive // 2 + no, mol.nao_nr()
    if need > have:
        raise SystemExit(f"active space ({ne},{no}) larger than the molecule: it needs {need} {unit}, the basis has "
                         f"{have}")


def run(args, mol, ctx, log):
    method = args.correlation.lower()
    if method not in METHODS:
        raise SystemExit(f"--correlation: one of {', '.join(METHODS)}")
    cas = parse_cas(getattr(args, "cas", ""))
    if method in MULTI and cas is None:
        raise SystemExit(f"--correlation {method} needs an active space: --cas electrons,orbitals "
                         f"(orbitals are spatial for rhf/uhf references, spinors for ghf/dhf)")
    if args.method in ("rks", "uks", "gks", "dks"):
        raise SystemExit("--correlation needs a Hartree-Fock reference (rhf, uhf, ghf, dhf), not Kohn-Sham")
    fc = getattr(args, "frozen_core", "0") or "0"
    t0 = time.perf_counter()
    args._dirac = ctx.get("dirac")
    args._ctx = ctx
    args._log = log
    _check_cas(method, cas, mol, args)
    fno = float(getattr(args, "fno", 0) or 0) if method in SINGLE else 0.0
    args._fno_now = fno
    fno_info = None
    if method in SCALAR_ONLY and (ctx.get("dirac") is not None or args.method == "ghf"
                                  or ctx["result"].mo_coeff.dtype.kind == "c"):
        raise SystemExit(f"--correlation {method}: rhf/uhf references only (spin-adapted solvers); with spin-orbit "
                         f"coupling or four components use ccsd(t), qcisd(t), mp4, the coupled-pair methods or "
                         f"fci/hci")
    spinor_ref = ctx.get("dirac") is not None or args.method == "ghf" or \
        getattr(ctx.get("result"), "mo_coeff", np.zeros(1)).dtype.kind == "c"
    if method == "mp2" and spinor_ref and not fno and os.environ.get("CATRINA_SPINOR_MP2", "direct") != "hamiltonian":
        out = direct_mp2(args, mol, ctx, log)
    elif ctx.get("dirac") is not None:
        key = ("4c", _frozen_spinors(args, mol), fno)
        hc = ctx.setdefault("_spinor_H", {})
        if key not in hc:                                   # one Hamiltonian for all methods of this SCF
            args._fno_info = None
            hc[key] = _dirac_hamiltonian(args, mol, ctx["dirac"])
            ctx.setdefault("_fno_info", {})[key] = args._fno_info
        out = _spinor_route(method, *hc[key], fc, cas, args, log, spinor=True)
        fno_info = ctx.get("_fno_info", {}).get(key)
    elif method in SCALAR_ONLY and (args.method == "ghf" or ctx["result"].mo_coeff.dtype.kind == "c"):
        raise SystemExit(f"--correlation {method}: rhf/uhf references (spin-adapted solvers); with spin-orbit "
                         f"coupling use ccsd(t), qcisd(t), mp4, the coupled-pair methods or fci/hci")
    elif (args.method == "ghf" or ctx["result"].mo_coeff.dtype.kind == "c" or method in ("mrcisd", "dmrg", "hci", "cipsi", "ms-caspt2", "xms-caspt2", "qd-nevpt2")
          or method in MANYBODY or (method == "caspt2" and args.method == "uhf")
          or (args.method == "uhf" and method in ("qcisd", "qcisd(t)"))
          or (args.method == "uhf" and fno > 0)):
        key = ("so", args.method, _frozen_spinors(args, mol), fno)
        hc = ctx.setdefault("_spinor_H", {})
        if key not in hc:
            args._fno_info = None
            hc[key] = (_ghf_hamiltonian(args, mol, ctx), (getattr(args, "_spinor_C", None),
                                                          getattr(args, "_spinor_nf", 0)))
            ctx.setdefault("_fno_info", {})[key] = args._fno_info
        (H_, e_), (args._spinor_C, args._spinor_nf) = hc[key]
        args._H_spinor = H_
        out = _spinor_route(method, H_, e_, fc, cas, args, log, spinor=args.method == "ghf")
        fno_info = ctx.get("_fno_info", {}).get(key)
    else:
        # PySCF's correlated solvers take their print level and stream from the molecule: iterations go to the log
        v0, so0 = mol.verbose, mol.stdout
        mol.verbose, mol.stdout = _verbosity(), _LogStream(log)
        try:
            out = _scalar_route(method, args, mol, ctx, fc, cas, log)
        finally:
            mol.verbose, mol.stdout = v0, so0
    if not fno_info and isinstance(out.get("fno"), dict) and "e_corr_kept_space" not in out:
        fno_info = out["fno"]                                 # scalar route (PySCF make_fno)
    if fno_info:
        d = float(fno_info["delta_mp2"])
        out["fno"] = dict(fno_info)
        out["e_corr_kept_space"] = out["e_corr"]
        out["e_corr"] = out["e_corr"] + d
        out["e_total"] = out["e_total"] + d
    out["method"] = method
    out["reference"] = args.method
    out["hamiltonian"] = "dirac-coulomb" + ("" if getattr(args, "interaction", "coulomb") == "coulomb"
                                            else f" ({args.interaction} in the mean field)") \
        if ctx.get("dirac") is not None else args.hamiltonian
    out["seconds"] = time.perf_counter() - t0
    log(f"correlation {method.upper()}: E(ref) = {out['e_reference']:.12f}  E(corr) = {out['e_corr']:.12f}  "
        f"E(total) = {out['e_total']:.12f} Eh" + (f"  [(T) {out['e_triples']:.10f}]" if "e_triples" in out else ""))
    nos = out.pop("_natural_orbitals", None)
    if nos is not None:
        # the density of this method for the step's bond analysis and QTAIM (the last method of the list wins:
        # for mp2,ccsd,ccsd(t) the CCSD Lambda density, which (T) does not change in PySCF)
        ctx["correlated_natural_orbitals"] = dict(nos, method={"ccsd(t)": "CCSD"}.get(method, method.upper()))
    _character(out, ctx, mol, log)
    return out


def _character(out, ctx, mol, log):
    """Static/dynamic correlation indices and amplitude diagnostics (catrina.correlation_diagnostics)."""
    from catrina import correlation_diagnostics as CD
    occ = out.pop("_occupations", None)
    kind = None
    if occ is not None:
        kind, occ = occ
    elif ctx.get("correlated_natural_orbitals") is not None:
        cno = ctx["correlated_natural_orbitals"]
        kind, occ = "spatial", np.asarray(cno["occ"], float)
        if np.asarray(occ).ndim == 2:
            kind, occ = "unrestricted", list(occ)
    na, nb = (mol.nelec if kind == "spatial" else (None, None))
    try:
        d = CD.summarize(out, occ, kind or "spatial", na, nb)
    except Exception as exc:                                         # pragma: no cover
        log(f"correlation character: not available ({exc})")
        return
    if occ is not None:
        nn = CD.spin_occupations(occ, kind)
        d["natural_occupations_spin"] = [float(x) for x in np.sort(nn)[::-1] if 1e-6 < x < 1 - 1e-6][:40]
    out["correlation_character"] = d
    if "I_T" in d:
        log(f"correlation character: I_ND (nondynamic) = {d['I_ND']:.5f}  I_D (dynamic) = {d['I_D']:.5f}  "
            f"I_T = {d['I_T']:.5f}  N_U = {d['N_U']:.4f}" + (f"  M = {d['M_diagnostic']:.4f}" if "M_diagnostic" in d
                                                             else "") + f"  [{kind} occupations]")
    for f in d["flags"]:
        log(f"  multireference flag: {f}")


class _LogStream:
    """File-like object for PySCF's logger: every finished line goes through CATRINA's log (live output + .log)."""

    def __init__(self, log):
        self.log, self.buf = log, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.log("    " + line)

    def flush(self):
        pass


def _verbosity():
    import os
    try:
        return int(os.environ.get("CATRINA_PRINT_PYSCF", "4"))
    except ValueError:
        return 4


# ------------------------------------------------------------------------------- scalar (spin-adapted) route
def _scalar_route(method, args, mol, ctx, fc, cas, log):
    from pyscf import cc, ci, mcscf, mp, scf
    from catrina.scf_native import one_electron
    r = ctx["result"]
    unr = args.method == "uhf"
    h, _s = one_electron(mol, args.hamiltonian, False, ctx.get("nuclear_model"))
    h = np.asarray(h).real
    mf = (scf.UHF if unr else scf.RHF)(mol)
    # the correlated solvers print their iterations (amplitude residuals, energies, CI/CASSCF macro-iterations)
    mf.verbose = _verbosity()
    mf.stdout = _LogStream(log)
    mf.get_hcore = lambda *a, **k: h
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
    mf.e_tot, mf.converged = float(r.e_tot), True
    nf = auto_core(mol) if str(fc).lower() == "auto" else int(fc)
    frozen = nf or None
    out = {"e_reference": float(r.e_tot), "frozen_core_orbitals": nf, "route": "spin-adapted (PySCF)"}
    if method == "mp2":
        s = mp.MP2(mf, frozen=frozen)
        s.kernel()
        out["e_corr"] = float(s.e_corr)
        _rdm_occupations(out, s, unr)
    elif method == "cisd":
        s = ci.CISD(mf, frozen=frozen)
        s.conv_tol = 1e-9
        s.kernel()
        if not s.converged:
            raise SystemExit("CISD did not converge: no energy is reported")
        out["e_corr"] = float(np.atleast_1d(s.e_corr)[0])
        c0 = float(np.ravel(s.ci)[0]) if not unr else None
        if c0 is not None:
            out["c0_squared"] = c0 * c0 / float(np.vdot(np.ravel(s.ci), np.ravel(s.ci)).real)
        _rdm_occupations(out, s, unr)
    elif method in ("qcisd", "qcisd(t)"):
        if unr:
            raise SystemExit("QCISD is available for rhf references")
        from pyscf.cc import qcisd
        s = qcisd.QCISD(mf, frozen=frozen)
        s.conv_tol, s.conv_tol_normt = 1e-10, 1e-7
        s.kernel()
        if not s.converged:
            raise SystemExit("QCISD did not converge: no energy is reported")
        out["e_corr"] = float(s.e_corr)
        if method == "qcisd(t)":
            from pyscf.cc import qcisd_t
            et = float(qcisd_t.kernel(s, s.ao2mo()))
            out["e_triples"] = et
            out["e_corr"] += et
    elif method in ("scs-mp2", "sos-mp2"):
        s = mp.MP2(mf, frozen=frozen)
        s.kernel()
        os_, ss_ = _mp2_spin_components(s, unr)
        cos, css = (1.2, 1.0 / 3.0) if method == "scs-mp2" else (1.3, 0.0)   # Grimme 2003; Jung et al. 2004
        out.update(e_mp2=float(s.e_corr), e_opposite_spin=os_, e_same_spin=ss_, c_os=cos, c_ss=css)
        out["e_corr"] = cos * os_ + css * ss_
    elif method in ("ccsdt", "ccsdt(q)", "ccsdtq"):
        if method != "ccsdt" and unr:
            raise SystemExit(f"{method.upper()}: rhf references only (PySCF's RCCSDT(Q)/RCCSDTQ); uhf: ccsdt")
        if getattr(mf, "_eri", None) is None:                      # the CCSDT codes need the AO integrals in core
            mf._eri = mol.intor("int2e", aosym="s8")
        if unr:
            from pyscf.cc import uccsdt as mod
            s = mod.UCCSDT(mf, frozen=frozen)
        elif method == "ccsdtq":
            from pyscf.cc import rccsdtq as mod
            s = mod.RCCSDTQ(mf, frozen=frozen)
        else:
            from pyscf.cc import rccsdt as mod
            s = mod.RCCSDT(mf, frozen=frozen)
        s.conv_tol, s.conv_tol_normt = 1e-10, 1e-8                  # PySCF's default 1e-7 Eh is too loose here
        s.kernel()
        if not s.converged:
            raise SystemExit(f"{method.upper()} did not converge")
        out["e_corr"] = float(s.e_corr)
        if method == "ccsdt(q)":
            from pyscf.cc import rccsdt_q
            qb, qp = rccsdt_q.kernel(s)
            out.update(e_quadruples=float(qp), e_quadruples_bracket=float(qb), e_ccsdt_corr=float(s.e_corr))
            out["e_corr"] += float(qp)
    elif method == "pno-mp2":
        from catrina.pno import pno_mp2
        if unr:
            raise SystemExit("--correlation pno-mp2: closed-shell rhf references here")
        res = pno_mp2(mf, frozen=nf, t_cut_pno=float(getattr(args, "pno_thresh", 1e-8)),
                      t_cut_pairs=float(getattr(args, "pno_pair_thresh", 0.0)), log=log)
        out.update({k: v for k, v in res.items() if k != "e_corr"},
                   note="PNO-LMP2 (Pipek-Mezey occupied, PNOs from semicanonical pair amplitudes in the canonical "
                        "virtual space, Delta E_PNO correction); = canonical MP2 as --pno-thresh -> 0")
        out["e_corr"] = float(res["e_corr"])
    elif method in ("mp2-f12", "ccsd-f12", "ccsd(t)-f12", "ccsd-f12a", "ccsd(t)-f12a", "ccsd-f12b", "ccsd(t)-f12b"):
        # MP2-F12/3C(FIX) with a Slater geminal and CABS singles (catrina.f12; libcint built with its F12 integrals)
        from catrina import f12 as _f12
        open_shell = bool(unr or int(mol.spin) != 0)
        rel = args.hamiltonian != "nr"
        if (open_shell or rel) and method != "mp2-f12":
            raise SystemExit(f"--correlation {method}: closed-shell rhf references with the nonrelativistic "
                             "Hamiltonian (open shells and sfX2C-1e: mp2-f12)")
        if rel and args.hamiltonian != "sfx2c1e":
            raise SystemExit(f"--correlation {method}: nr or sfx2c1e (the relativistic operator enters the CABS Fock "
                             "matrices as one sfX2C-1e matrix of the OBS + RI basis)")
        bn = str(getattr(args, "basis", "")).lower()
        ri = getattr(args, "f12_ri", "") or (bn + "-optri" if bn.endswith("-f12") or bn.startswith("aug-cc-p")
                                              else "")
        if not ri:
            raise SystemExit("--correlation mp2-f12: give --f12-ri <basis> (the OptRI of the orbital basis; automatic "
                             "for cc-pVXZ-F12 and aug-cc-pVXZ)")
        beta = getattr(args, "f12_beta", None)
        if beta is None:
            beta = {"d": 0.9, "t": 1.0, "q": 1.1, "5": 1.2}.get(next((c for c in bn.split("pv")[-1][:1]), "t"), 1.0) \
                if "pv" in bn else 1.0
        if open_shell or rel:
            from catrina import f12_open as _f12o
            res = _f12o.ump2f12(mf, ri, beta=float(beta), frozen=nf, flip=not open_shell,
                                hamiltonian=args.hamiltonian, log=log)
            out.update({k: v for k, v in res.items() if k != "e_corr"}, f12_ri_basis=ri,
                       note=("open-shell MP2-F12/3C(FIX) (catrina.f12_open): spin blocks, SP geminal amplitudes "
                             "(1/2 opposite spin, 1/4 same spin); ROHF references semicanonical (RMP2-F12), UHF as "
                             "they are; OBS + CABS singles" if open_shell else
                             "MP2-F12/3C(FIX) with the sfX2C-1e operator (catrina.f12_open, spin-adapted geminal): "
                             "one X2C matrix of the OBS + RI basis, the SCF redone with its OBS block; cusp and "
                             "commutator terms non-relativistic") +
                       ("; sfX2C-1e" if rel and open_shell else ""))
            out["e_corr"] = float(res["e_corr"])
            if rel:
                out["e_scf_obs_block_x2c"] = res["e_scf"]
            out["e_total"] = out["e_reference"] + out["e_corr"]
            return out
        res = _f12.mp2f12(mf, ri, beta=float(beta), frozen=nf, log=log)
        out.update({k: v for k, v in res.items() if k != "e_corr"}, f12_ri_basis=ri,
                   note="MP2-F12/3C(FIX), Slater geminal -exp(-beta r12)/beta, CABS from OBS+OptRI, CABS singles "
                        "included; checked against Psi4/MPQC4 water/cc-pVDZ-F12 (4e-5 Eh: their 6-Gaussian fit of "
                        "the geminal)")
        out["e_corr"] = float(res["e_corr"])
        if method.endswith(("f12a", "f12b")):
            cc = _f12.ccsd_f12ab(mf, ri, beta=float(beta), frozen=nf, triples=method.startswith("ccsd(t)"),
                                 variant=method[-4:], log=log)
            out.update(cc)
            out["e_corr"] = float(cc["e_corr"])
            out["note"] = (f"CCSD{'(T)' if method.startswith('ccsd(t)') else ''}-{method[-4:].upper()} of Knizia, Adler & "
                           "Werner, J. Chem. Phys. 130, 054104 (2009): (V + C) T coupling in the CCSD doubles residual, "
                           "Hylleraas-type F12 energy with the coupled amplitudes (F12b: plus Eq. 42), SP geminal "
                           "amplitudes, 3C/CABS, (T*) scaling; singles-residual F12 terms not included; H2O/aug-cc-pVDZ "
                           "(gamma 1.5): F12a -293.46, F12b -287.01 mEh against -293.22, -287.27 of that paper")
        elif method != "mp2-f12":
            cc = _f12.ccsd_t_f12(mf, res, frozen=nf, triples=method == "ccsd(t)-f12", log=log)
            out.update(cc)
            out["note"] = ("CCSD(T)+F12 in the decoupled (additive) approximation: CCSD(T) in the orbital basis plus "
                           "the MP2-F12/3C(FIX) geminal and CABS-singles corrections, the (T) scaled by "
                           "E(MP2-F12)/E(MP2) as in the (T*) of Knizia, Adler & Werner (2009); it neglects the "
                           "coupling of the geminal to the CC amplitudes that CCSD-F12a/b keep")
    elif method in ("lno-ccsd", "lno-ccsd(t)"):
        # local natural orbital CCSD(T) (Rolik & Kallay 2011; Ye & Berkelbach, J. Chem. Theory Comput. 20, 8948
        # (2024); pyscf-forge, Apache-2.0): Pipek-Mezey occupied orbitals as fragments, MP2 natural orbitals per
        # fragment, density-fitted integrals
        try:
            from pyscf.lno import LNOCCSD, LNOCCSD_T, ULNOCCSD, ULNOCCSD_T
        except ImportError:
            raise SystemExit("--correlation lno-ccsd(t) needs pyscf-forge (pip install pyscf-forge)")
        from pyscf import lo
        # fitting basis: the RI set of the orbital basis when it has one, else def2-universal-JKFIT (Weigend). PySCF's
        # automatic even-tempered set for a basis given as data gave 2.9e-4 Eh of fitting error (water dimer/6-31G)
        bn = str(getattr(args, "basis", "")).lower()
        aux = (getattr(args, "auxbasis", "") if getattr(args, "auxbasis", "") not in ("", "auto") else "") or (
            bn + "-ri" if bn.startswith(("cc-p", "aug-cc-p", "def2-")) else "def2-universal-jkfit")
        mfd = mf.density_fit(auxbasis=aux)
        mfd.get_hcore = lambda *a, **k: h
        # LNO treats the orbitals as canonical for the density-fitted Fock operator, so the SCF is re-converged
        # with density fitting from CATRINA's density (with the exact-integral orbitals the error was 2e-4 Eh)
        mfd.verbose = 0
        mfd.conv_tol = 1e-10
        mfd.kernel(dm0=mf.make_rdm1())
        if not mfd.converged:
            raise SystemExit("lno-ccsd(t): the density-fitted SCF did not converge")
        thr = float(getattr(args, "lno_thresh", 1e-5) or 1e-5)
        if unr:
            raise SystemExit("--correlation lno-ccsd(t): closed-shell rhf references here (ULNO is not wired)")
        nocc = int(np.count_nonzero(mfd.mo_occ))
        orbocc = mfd.mo_coeff[:, nf:nocc]
        loc = lo.PipekMezey(mol, orbocc)
        loc.verbose = 0
        lc = loc.kernel()
        for _ in range(50):
            lc1, stable = loc.stability_jacobi(return_status=True)
            if stable:
                break
            loc = lo.PipekMezey(mol, lc1)
            loc.verbose, loc.init_guess = 0, None
            lc = loc.kernel()
        s = (LNOCCSD_T if method == "lno-ccsd(t)" else LNOCCSD)(mfd, lc, [[i] for i in range(lc.shape[1])],
                                                                 frozen=frozen)
        s.verbose = 0
        s.lno_thresh = [10 * thr, thr]
        s.kernel()
        out.update(lno_thresh_occ_vir=[10 * thr, thr], fragments=int(lc.shape[1]),
                   e_corr_lno_mp2=float(s.e_corr_pt2), e_corr_lno_ccsd=float(s.e_corr_ccsd),
                   e_reference_density_fitted=float(mfd.e_tot), auxbasis=aux,
                   note="density-fitted LNO on the density-fitted SCF; E(total) = E(reference) + E(corr, LNO); the "
                        "canonical DF-CCSD(T) is reached as --lno-thresh -> 0 (tests)")
        out["e_corr"] = float(s.e_corr_ccsd_t if method == "lno-ccsd(t)" else s.e_corr_ccsd)
    elif method in ("bccd", "bccd(t)"):
        from pyscf.cc import bccd
        s = cc.CCSD(mf, frozen=frozen)
        s.conv_tol = 1e-9
        s.kernel()
        s = bccd.bccd_kernel_(s, conv_tol_normu=1e-7, max_cycle=50, verbose=0)
        out["e_corr"] = float(s.e_tot - r.e_tot)
        out["t1_norm_brueckner"] = float(np.linalg.norm(np.asarray(s.t1, dtype=object).tolist()[0])
                                         if unr else np.linalg.norm(s.t1))
        if method == "bccd(t)":
            et = float(s.ccsd_t())
            out["e_triples"] = et
            out["e_corr"] += et
    elif method in ("ccsd", "ccsd(t)"):
        fno = float(getattr(args, "fno", 0) or 0)
        if fno and not unr:
            # MP2 frozen natural orbitals (Taube & Bartlett 2008; PySCF MP2.make_fno, semicanonical virtuals);
            # the MP2 energy of the dropped virtuals is added back (as Psi4 / ORCA FNO-CCSD(T))
            m_full = mp.MP2(mf, frozen=frozen)
            m_full.kernel()
            fr_no, c_no = m_full.make_fno(thresh=fno)
            m_kept = mp.MP2(mf, frozen=fr_no, mo_coeff=c_no)
            m_kept.kernel()
            nv0 = mol.nao_nr() - mol.nelectron // 2
            ncore_n = len(frozen) if hasattr(frozen, "__len__") else int(frozen or 0)
            nkept = nv0 - (len(fr_no) - ncore_n)
            delta = float(m_full.e_corr - m_kept.e_corr)
            out["fno"] = {"threshold": fno, "virtuals_before": int(nv0), "virtuals_kept": int(max(nkept, 0)),
                          "e_mp2_full": float(m_full.e_corr), "e_mp2_kept": float(m_kept.e_corr), "delta_mp2": delta,
                          "reference": "MP2 frozen natural orbitals (Taube & Bartlett 2008; PySCF make_fno)"}
            log(f"correlation: frozen natural orbitals (occupation > {fno:g}): {max(nkept, 0)} of {nv0} virtuals "
                f"kept; MP2 {m_full.e_corr:.10f} (all) {m_kept.e_corr:.10f} (kept); {delta:+.10f} Eh added back")
            s = cc.CCSD(mf, frozen=fr_no, mo_coeff=c_no)
        else:
            s = cc.CCSD(mf, frozen=frozen)
        s.conv_tol = 1e-9
        s.kernel()
        if not s.converged:
            raise SystemExit("CCSD did not converge")
        out["e_corr"] = float(s.e_corr)
        # an open-shell restricted reference (ROHF/ROKS) runs as UCCSD in PySCF: spin-resolved amplitudes
        unr = unr or isinstance(s.t1, tuple)
        out["t1_diagnostic"] = float(cc.ccsd.get_t1_diagnostic(s.t1)) if not unr else None
        if out["t1_diagnostic"] is not None:
            out["T1_diagnostic"] = out["t1_diagnostic"]
            out["D1_diagnostic"] = float(cc.ccsd.get_d1_diagnostic(s.t1))
            out["D2_diagnostic"] = float(cc.ccsd.get_d2_diagnostic(s.t2))
        try:
            _rdm_occupations(out, s, unr)
        except Exception as exc:                                    # noqa: BLE001 - lambda equations may fail
            out["natural_occupations_error"] = f"{type(exc).__name__}: {exc}"
            log(f"CCSD natural occupations not computed (Lambda/RDM step: {type(exc).__name__}: {exc})")
        if method == "ccsd(t)":
            et = float(s.ccsd_t())
            out["e_triples"] = et
            out["e_corr"] += et
    elif method == "fci":
        nmo = mf.mo_coeff.shape[-1]
        ne = mol.nelectron - 2 * nf
        _cas_size_guard(method, ne, nmo - nf, int(mol.spin), int(getattr(args, "corr_roots", 1) or 1))
        mc = mcscf.CASCI(mf, nmo - nf, ne)
        mc.fcisolver.nroots = int(getattr(args, "corr_roots", 1) or 1)
        e = np.atleast_1d(mc.kernel()[0])
        out["e_corr"] = float(e[0] - r.e_tot)
        if len(e) > 1:
            out["roots_e_total"] = [float(x) for x in e]
    else:                                                          # casci, casscf, nevpt2
        ne, no = cas
        nroots = int(getattr(args, "corr_roots", 1) or 1)

        _cas_size_guard(method, ne, no, int(mol.spin), nroots)

        def make_mc():
            mc = (mcscf.CASCI if method == "casci" else mcscf.CASSCF)(mf, no, ne)
            # keep the CI in the spin state of the molecule (otherwise CASSCF can walk into another spin state:
            # a doublet water cation became a quartet and then diverged)
            spin_s = 0.5 * int(mol.spin)
            if spin_s == 0 and not unr:
                # singlets: the spin-symmetric solver (only even-S states; no costly S^2 penalty)
                from pyscf import fci as _fci
                mc.fcisolver = _fci.direct_spin0.FCISolver(mol)
            else:
                try:
                    mc.fix_spin_(ss=spin_s * (spin_s + 1))
                except Exception as exc:                            # noqa: BLE001
                    out["spin_penalty"] = f"not applied ({type(exc).__name__}: {exc}); check <S^2> of the CI"
                    log(f"CAS: the spin penalty was not applied ({exc}); the CI may drift to another spin state")
            if method != "casci":
                mc.max_stepsize = 0.01                              # small orbital steps: no jumps between minima
                mc.max_cycle_macro = 200
                # tight convergence: with PySCF's default (|g| ~ 3e-4) a saddle point of the orbital rotations can
                # be accepted
                mc.conv_tol, mc.conv_tol_grad = 1e-11, 1e-6
            if nroots > 1:
                if method == "casci":
                    mc.fcisolver.nroots = nroots
                else:
                    mc = mc.state_average_([1.0 / nroots] * nroots)
            return mc

        # CASSCF has several stationary points; the start decides which one is reached (water/STO-3G (4,4): the
        # SCF orbitals gave -74.976, -74.985 or -75.009 Eh depending on the CI guess). The default tries the SCF
        # orbitals and the MP2 natural orbitals (restricted) or the UHF natural orbitals (unrestricted) and keeps
        # the lowest converged solution; the CI start is made deterministic.
        guesses = [("SCF orbitals", None)]
        gmode = str(getattr(args, "cas_guess", "auto") or "auto").lower()
        if method != "casci" and gmode in ("auto", "no"):
            try:
                guesses.append(_cas_start_orbitals(mf, unr, frozen))
            except Exception as exc:                                    # pragma: no cover - guess is optional
                log(f"  CASSCF: natural-orbital start not available ({exc})")
            if gmode == "no":
                guesses = guesses[1:]
        best, tried = None, []
        ckey = (method == "casci", ne, no, nroots, gmode, unr)
        cache = ctx.setdefault("_cas_cache", {})
        if ckey in cache:                                   # several methods on one CASSCF (casscf, nevpt2, caspt2)
            best, tried = cache[ckey]
            guesses = []
        for label, mo0 in guesses:
            np.random.seed(12345)
            mc_ = make_mc()
            res_ = mc_.kernel(mo0) if mo0 is not None else mc_.kernel()
            e_ = float(np.atleast_1d(res_[0])[0])
            ok = method == "casci" or mc_.converged
            tried.append({"start": label, "e_total": e_, "converged": bool(ok)})
            if method != "casci":
                log(f"  CASSCF({ne},{no}) from {label}: E = {e_:.10f} Eh" + ("" if ok else " (not converged)"))
            if ok and (best is None or e_ < best[0] - 1e-9):
                best = (e_, mc_, res_)
        if best is None:
            raise SystemExit(f"CASSCF({ne},{no}) did not converge in 200 macro-iterations from any start "
                             f"({', '.join(f'{t['start']}: {t['e_total']:.8f}' for t in tried)}): no energy is "
                             f"reported")
        cache[ckey] = (best, tried)
        _, mc, res = best
        if len(tried) > 1:
            out["casscf_starts"] = tried
            es = [t["e_total"] for t in tried if t["converged"]]
            if max(es) - min(es) > 1e-6:
                log(f"  CASSCF: different solutions from different starts (spread {max(es) - min(es):.2e} Eh); "
                    f"the lowest is kept")
        e = np.atleast_1d(getattr(mc, "e_states", None) if nroots > 1 and method != "casci" else res[0])
        out["e_corr"] = float(e[0] - r.e_tot)
        out["active_space"] = {"electrons": ne, "orbitals": no}
        if len(e) > 1:
            out["roots_e_total"] = [float(x) for x in e]
        if method == "caspt2":
            out["e_casscf"] = float(e[0])
            pt = _caspt2_on_casscf(mol, mc, h, ne, no, log, nf=nf)
            out.update(e_caspt2_correction=pt["E2"], caspt2_E0=pt["E0"], caspt2_dimension=pt["dimension"],
                       caspt2_note="IC-CASPT2 (IPEA shift 0) in spin orbitals on the CASSCF orbitals")
            out["e_corr"] += pt["E2"]
        if method == "nevpt2" and nf:
            # PySCF's NEVPT2 has no frozen core: the frozen orbitals are folded into an effective Hamiltonian
            # over the others, and PySCF's spin-adapted SC-NEVPT2 runs on that (the spin-orbital SC-NEVPT2 of
            # CATRINA, the former route, needs every double excitation out of the CAS: 7e8 determinants for N2
            # in ANO-RCC-VTZP)
            ept = _nevpt2_frozen_core(mol, mc, h, nf, log)
            out["e_casscf"] = float(e[0])
            out["e_nevpt2_correction"] = ept
            out["nevpt2_route"] = "PySCF SC-NEVPT2 (spin-adapted) on the frozen-core effective Hamiltonian"
            out["e_corr"] += ept
        elif method == "nevpt2":
            from pyscf import mrpt
            ept = float(mrpt.NEVPT(mc).kernel())
            out["e_casscf"] = float(e[0])
            out["e_nevpt2_correction"] = ept
            out["e_corr"] += ept
        try:
            no_occ, no_coeff = mcscf.addons.make_natural_orbitals(mc)
            out["active_natural_occupations"] = [float(x) for x in np.asarray(no_occ)[mc.ncore:mc.ncore + no]]
            # every natural orbital of the (first or state-averaged) correlated density, for the bond analysis
            ctx["correlated_natural_orbitals"] = {"coeff": np.asarray(no_coeff), "occ": np.asarray(no_occ, float),
                                                  "kind": "spatial", "method": method.upper(),
                                                  "unrestricted": bool(unr)}
        except Exception as exc:                                    # noqa: BLE001
            out["natural_orbitals_error"] = f"{type(exc).__name__}: {exc}"
            log(f"CAS natural orbitals not made ({exc}): a bond analysis of this run uses the SCF density")
    out["e_total"] = out["e_reference"] + out["e_corr"]
    return out


def _rdm_occupations(out, s, unr):
    """Natural occupations of a PySCF correlated object's (unrelaxed) 1-RDM, MO basis, and the natural orbitals
    (AO coefficients) that the bond analysis and the QTAIM of the step use (ctx['correlated_natural_orbitals'])."""
    d = s.make_rdm1()
    C = getattr(s, "mo_coeff", None)
    if unr:
        out["_occupations"] = ("unrestricted", [np.linalg.eigvalsh(np.asarray(x))[::-1] for x in d])
        if C is not None:
            nos = []
            for x, Cx in zip(d, C):
                w, U = np.linalg.eigh(np.asarray(x))
                nos.append((np.asarray(Cx) @ U[:, ::-1], w[::-1]))
            out["_natural_orbitals"] = {"kind": "unrestricted", "coeff": [nos[0][0], nos[1][0]],
                                        "occ": [nos[0][1], nos[1][1]]}
    else:
        w, U = np.linalg.eigh(np.asarray(d))
        out["_occupations"] = ("spatial", w[::-1])
        if C is not None:
            out["_natural_orbitals"] = {"kind": "spatial", "coeff": np.asarray(C) @ U[:, ::-1], "occ": w[::-1]}


def _cas_start_orbitals(mf, unr, frozen):
    """Natural orbitals for a CASSCF start: MP2 natural orbitals (restricted reference) or UHF natural orbitals."""
    from pyscf import mp
    if unr:
        from pyscf import scf
        dm = np.asarray(mf.make_rdm1())
        S = mf.get_ovlp()
        P = dm[0] + dm[1]
        from scipy.linalg import eigh
        occ, C = eigh(S @ P @ S, S)
        return "UHF natural orbitals", C[:, ::-1]
    s = mp.MP2(mf, frozen=frozen)
    s.verbose = 0
    s.kernel()
    d = np.asarray(s.make_rdm1())                                       # MO basis
    if d.ndim == 3:        # open-shell restricted reference: PySCF runs ROMP2 as UMP2 on the same orbitals
        d = d[0] + d[1]
    occ, U = np.linalg.eigh(d)
    order = np.argsort(-occ)
    return "MP2 natural orbitals", np.asarray(mf.mo_coeff) @ U[:, order]


def _mp2_spin_components(s, unr):
    """Opposite-spin and same-spin MP2 correlation energies of a PySCF MP2 object (restricted or unrestricted)."""
    eris = s.ao2mo()
    if not unr:
        t2 = s.t2
        no = t2.shape[0]
        ovov = np.asarray(eris.ovov).reshape(no, t2.shape[2], no, t2.shape[2])
        g = ovov.transpose(0, 2, 1, 3)                                  # (ia|jb) -> [i,j,a,b]
        e_os = float(np.einsum("ijab,ijab", t2, g).real)
        e_ss = float(np.einsum("ijab,ijab", t2 - t2.transpose(1, 0, 2, 3), g).real)
        return e_os, e_ss
    t2aa, t2ab, t2bb = s.t2
    na, nb = t2ab.shape[0], t2ab.shape[1]
    va, vb = t2ab.shape[2], t2ab.shape[3]
    gaa = np.asarray(eris.ovov).reshape(na, va, na, va).transpose(0, 2, 1, 3)
    gbb = np.asarray(eris.OVOV).reshape(nb, vb, nb, vb).transpose(0, 2, 1, 3)
    gab = np.asarray(eris.ovOV).reshape(na, va, nb, vb).transpose(0, 2, 1, 3)
    e_os = float(np.einsum("ijab,ijab", t2ab, gab).real)
    e_ss = float(0.25 * (np.einsum("ijab,ijab", t2aa, gaa - gaa.transpose(0, 1, 3, 2)) +
                        np.einsum("ijab,ijab", t2bb, gbb - gbb.transpose(0, 1, 3, 2))).real)
    return e_os, e_ss


def _nevpt2_frozen_core(mol, mc, h, nf, log):
    """PySCF's spin-adapted SC-NEVPT2 with the first nf orbitals of the CASSCF frozen. Those orbitals are folded
    into h_eff = h + 2J - K over the other orbitals, which become an orthonormal basis of a model system with
    the same CAS; the CASCI there reproduces the CASSCF energy, and NEVPT2 sees no frozen orbitals."""
    from pyscf import ao2mo, gto as _gto, mcscf as _mcscf, mrpt, scf as _scf
    C = np.asarray(mc.mo_coeff)
    if np.iscomplexobj(C):
        raise SystemExit("--correlation nevpt2: the frozen-core spin-adapted route needs real orbitals")
    m = C.shape[1]
    Cf, Ca = C[:, :nf], C[:, nf:]
    hao = np.asarray(h).real
    dmf = 2.0 * Cf @ Cf.T
    vj, vk = _scf.hf.get_jk(mol, dmf)
    vf = vj - 0.5 * vk
    e_fc = float(np.einsum("ij,ji", dmf, hao + 0.5 * vf))
    n = m - nf
    heff = Ca.T @ (hao + vf) @ Ca
    eri = ao2mo.restore(8, ao2mo.full(mol, Ca), n)
    fm = _gto.M(verbose=0)
    fm.nelectron = int(mol.nelectron) - 2 * nf
    fm.spin = int(mol.spin)
    fm.incore_anyway = True
    fm.nao_nr = lambda *a: n
    e_shift = float(mol.energy_nuc()) + e_fc
    fm.energy_nuc = lambda *a: e_shift
    fs = _scf.RHF(fm) if fm.spin == 0 else _scf.ROHF(fm)
    fs.get_hcore = lambda *a: heff
    fs.get_ovlp = lambda *a: np.eye(n)
    fs._eri = eri
    fs.mo_coeff = np.eye(n)
    occ = np.zeros(n)
    nb, na = (fm.nelectron - fm.spin) // 2, (fm.nelectron + fm.spin) // 2
    occ[:nb] = 2
    occ[nb:na] = 1
    fs.mo_occ = occ
    fs.mo_energy = np.zeros(n)
    fs.e_tot = 0.0
    fs.converged = True
    c2 = _mcscf.CASCI(fs, mc.ncas, mc.nelecas)
    c2.fcisolver.conv_tol = 1e-12
    e2 = float(c2.kernel(np.eye(n))[0])
    e1 = float(np.atleast_1d(mc.e_tot)[0])
    if abs(e2 - e1) > 1e-6:
        log(f"WARNING: frozen-core NEVPT2: the model CASCI gives {e2:.10f} Eh, the CASSCF {e1:.10f} Eh")
    ept = float(mrpt.NEVPT(c2).kernel())
    log(f"NEVPT2 (SC, spin-adapted, {nf} frozen orbitals): correction {ept:.10f} Eh")
    return ept


def _caspt2_on_casscf(mol, mc, h, ne, no, log, nf=0, method="caspt2"):
    """IC-CASPT2 (or SC-NEVPT2) on a converged (restricted) PySCF CASSCF/CASCI: spin-orbital Hamiltonian over
    the CAS orbitals ordered inactive | active | virtual (alpha and beta of each block together), the first nf
    spatial orbitals frozen (folded through their Coulomb/exchange potential)."""
    from catrina import caspt2, nevpt2
    from catrina.engine.correlated import spinorbital_hamiltonian
    C = np.asarray(mc.mo_coeff)
    n, m = C.shape
    nc = mc.ncore
    nf = min(int(nf), nc)
    blocks = [range(0, nf), range(nf, nc), range(nc, nc + no), range(nc + no, m)]
    cols = []
    for b in blocks:
        cols += [(k, 0) for k in b] + [(k, 1) for k in b]
    Cs = np.zeros((2 * n, 2 * m))
    for j, (k, sp) in enumerate(cols):
        Cs[sp * n:(sp + 1) * n, j] = C[:, k]
    H = spinorbital_hamiltonian(mol, np.kron(np.eye(2), np.asarray(h).real), Cs, int(mol.nelectron), 2 * nf)
    ncore = 2 * (nc - nf)
    _pt2_guard(method, ncore, 2 * no, H.n - ncore - 2 * no, ne)
    fn = caspt2.ic_caspt2 if method == "caspt2" else nevpt2.sc_nevpt2
    return fn(H.h, H.eri, ncore, 2 * no, ne, H.ecore, log=log)


# ------------------------------------------------------------------------------- spinor route
def _spinor_ao_eri(mol, C):
    """(pq|rs) over spin-orbitals C (rows: alpha AOs, then beta AOs) with the spin-free Coulomb interaction."""
    from catrina.engine.correlated import _tr4g
    n = mol.nao_nr()
    ao = mol.intor("int2e", aosym="s1").reshape(n, n, n, n)
    A, B = np.asarray(C[:n], complex), np.asarray(C[n:], complex)
    eri = 0
    for X in (A, B):
        for Y in (A, B):
            eri = eri + _tr4g(ao, X, X, Y, Y)
    return eri


def _ghf_hamiltonian(args, mol, ctx):
    """Spin-orbital Hamiltonian from an rhf/uhf/ghf reference (one-electron operator of the SCF)."""
    h, C, eps, nelec, nf, pc2e = _ghf_spinors(args, mol, ctx)
    _memory_check(args, mol, C.shape[1] - nf, log=getattr(args, "_log", print))
    from catrina.engine.correlated import spinorbital_hamiltonian
    H = spinorbital_hamiltonian(mol, h, C, nelec, nf)               # frozen core folded, AO integrals batched
    if pc2e is not None and args.method == "ghf":
        # the fixed amfX2C term enters the correlated one-electron operator; it stands for a two-electron term, so
        # the reference energy counts it once (the constant 1/2 Tr(dF D) goes into the core energy)
        H.ecore -= float(getattr(ctx["scf"], "e_fixed_two_electron", 0.0))
    args._spinor_C, args._spinor_nf = C, nf                       # the spinors of H (for natural-spinor starts)
    return H, float(ctx["result"].e_tot)


def _ghf_spinors(args, mol, ctx):
    """(h, C, eps, nelec, nfrozen, pc2e): spin-orbitals (GHF layout) of an rhf/uhf/ghf reference, occupied first,
    after the virtual cut and (with --fno) the frozen natural spinors."""
    from catrina.scf_native import one_electron
    r = ctx["result"]
    n = mol.nao_nr()
    pc2e = getattr(ctx.get("scf"), "fixed_two_electron", None)      # amfX2C correction of the SCF (or None)
    if args.method == "ghf":
        h, _ = one_electron(mol, args.hamiltonian, True, ctx.get("nuclear_model"))
        if pc2e is not None:
            h = h + pc2e
        C = np.asarray(r.mo_coeff, complex)
        eps = np.asarray(r.mo_energy, float)
        occ = np.asarray(r.mo_occ, float)
    else:
        h1, _ = one_electron(mol, args.hamiltonian, False, ctx.get("nuclear_model"))
        h = np.zeros((2 * n, 2 * n), complex)
        h[:n, :n] = h[n:, n:] = np.asarray(h1).real
        if args.method == "uhf":
            Ca, Cb = np.asarray(r.mo_coeff)
            ea, eb = np.asarray(r.mo_energy)
            oa, ob = np.asarray(r.mo_occ)
        else:
            Ca = Cb = np.asarray(r.mo_coeff)
            ea = eb = np.asarray(r.mo_energy)
            oa = ob = (np.asarray(r.mo_occ) > 1).astype(float)
        m = Ca.shape[1]
        C = np.zeros((2 * n, 2 * m), complex)
        C[:n, :m] = Ca
        C[n:, m:] = Cb
        eps = np.concatenate([ea, eb])
        occ = np.concatenate([oa, ob])
    order = np.lexsort((eps, occ < 0.5))                         # occupied first, by energy
    C, eps = C[:, order], eps[order]
    nelec = int(round(np.sum(occ)))
    C, eps = _virtual_cut(args, C, eps, nelec, with_eps=True)
    nf = _frozen_spinors(args, mol)
    if getattr(args, "_fno_now", 0):
        C, eps = frozen_natural_spinors(args, mol, C, eps, nelec, nf, "2c")
    return h, C, eps, nelec, nf, pc2e


def _array_budget_mb():
    """Memory for the arrays of one step (MB): the guard's budget minus what the process holds, at most 85 %."""
    try:
        from catrina import memguard
        b = memguard._STATE.get("budget_mb") or memguard.budget_mb()[0]
        return max(200.0, 0.6 * memguard.headroom_mb(b)) if b else 1500.0
    except Exception:                                                 # noqa: BLE001
        return 1500.0


def direct_mp2(args, mol, ctx, log):
    """Spinor MP2 (2c GHF/X2C or 4c no-pair) without any spinor Hamiltonian: only (ia|jb) is formed, AO integrals
    in batches, occupied spinors in blocks sized by the memory budget; E2 = 1/4 sum |<ij||ab>|^2 / D over
    canonical spinors. The full n^4 spinor Hamiltonian that the general route builds needed 32 GB for AuH and
    120 GB for YbF/x2c-SVPall (tools/heavy_matrix.py); this needs o^2 v^2 at most, in blocks."""
    from catrina.engine import correlated as CR
    route = "4c" if ctx.get("dirac") is not None else "2c"
    if route == "4c":
        d = ctx["dirac"]
        npos0 = int(d.n_negative_energy)
        C = np.asarray(d.mo_coeff)[:, npos0:]
        C, eps = _virtual_cut(args, C, np.asarray(d.mo_energy)[npos0:], int(mol.nelectron), with_eps=True)
        nelec, nf = int(mol.nelectron), _frozen_spinors(args, mol)
        e_ref = float(d.e_tot)
    else:
        _h, C, eps, nelec, nf, _pc = _ghf_spinors(args, mol, ctx)
        e_ref = float(ctx["result"].e_tot)
    eps = np.asarray(eps, float)
    Co, Cv = C[:, nf:nelec], C[:, nelec:]
    eo, ev = eps[nf:nelec], eps[nelec:]
    no, nv = Co.shape[1], Cv.shape[1]
    budget = _array_budget_mb()
    per_i = 3.0 * nv * no * nv * 16 / 1e6                              # block, its antisymmetrized copy, D
    blk = int(max(1, min(no, budget // max(per_i, 1e-9))))
    if os.environ.get("CATRINA_MP2_OCC_BLOCK"):                        # tests: force several blocks
        blk = max(1, min(no, int(os.environ["CATRINA_MP2_OCC_BLOCK"])))
    log(f"correlation MP2 ({route}, integral-direct): {no} correlated occupied and {nv} virtual spinors, "
        f"{nf} frozen; (ia|jb) in {int(np.ceil(no / blk))} block(s) of {blk} occupied spinors "
        f"({blk * per_i / 3:.0f} MB each, budget {budget:.0f} MB)")
    e2 = 0.0
    t0 = time.perf_counter()
    for i0 in range(0, no, blk):
        i1 = min(no, i0 + blk)
        g = _ovov(mol, Co[:, i0:i1], Cv, route, Co2=Co, max_block_mb=min(1500.0, 0.3 * budget))
        anti = g - g.transpose(0, 3, 2, 1)                             # (ia|jb) - (ib|ja)
        del g
        dnm = (eo[i0:i1, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None]
               - ev[None, None, None, :])
        e2 += 0.25 * float(np.real(np.sum(np.abs(anti) ** 2 / dnm)))
        del anti, dnm
    log(f"correlation MP2: E(corr) = {e2:.12f} Eh ({time.perf_counter() - t0:.1f} s)")
    return {"e_reference": e_ref, "e_scf": e_ref, "e_corr": e2, "e_total": e_ref + e2, "frozen_core_spinors": nf,
            "route": f"integral-direct spinor MP2 ({route})", "n_spinors": C.shape[1]}


def _virtual_cut(args, C, eps, nocc, with_eps=False):
    """--virtual-cutoff EH: drop the virtual spinors above EH hartree from the correlation space (as DIRAC's
    virtual cutoff); the occupied ones (the first nocc columns) always stay. 0 keeps every spinor."""
    cut = float(getattr(args, "virtual_cutoff", 0) or 0)
    if cut <= 0:
        return (C, np.asarray(eps)) if with_eps else C
    keep = np.ones(C.shape[1], bool)
    keep[nocc:] = np.asarray(eps)[nocc:] <= cut
    n_drop = int((~keep).sum())
    log = getattr(args, "_log", print)
    log(f"correlation: virtual cutoff {cut:g} Eh: {n_drop} of {C.shape[1] - nocc} virtual spinors dropped, "
        f"{int(keep.sum()) - nocc} kept")
    return (C[:, keep], np.asarray(eps)[keep]) if with_eps else C[:, keep]


def _frozen_spinors(args, mol):
    fc = getattr(args, "frozen_core", "0") or "0"
    return (2 * auto_core(mol)) if str(fc).lower() == "auto" else 2 * int(fc)


def _memory_check(args, mol, nact, log=print):
    """Stop with advice before building an active-space spinor Hamiltonian that cannot fit in memory
    (eri n^4 complex plus about four copies in the CC/CI solvers: water/dyall-v2z, 102 spinors, 4c CCSD(T) was
    killed at 7 GB with the earlier factor of 4). Without a job limit the memory available now is used
    (MemAvailable), not the installed total."""
    from catrina.resources import memory_cap_mb
    need = 5.0 * nact ** 4 * 16 / 1e6
    have = memory_cap_mb()
    if not have:
        try:
            with open("/proc/meminfo") as fh:
                have = next(int(l.split()[1]) / 1e3 for l in fh if l.startswith("MemAvailable:"))
        except (OSError, StopIteration, ValueError):
            try:
                have = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e6
            except (ValueError, OSError, AttributeError):
                have = None
    log(f"correlation: {nact} correlated spinors, two-electron integrals {nact ** 4 * 16 / 1e9:.2f} GB "
        f"(about {need / 1e3:.1f} GB with the solver's copies)" + (f"; memory {have / 1e3:.1f} GB" if have else ""))
    if have:
        from catrina import memguard
        memguard.admit(f"correlation with {nact} correlated spinors", need, 0.9 * have,
                       "freeze the core (FrozenCore / --frozen-core auto) or use a smaller basis", log)


def _dirac_hamiltonian(args, mol, d):
    """No-pair Hamiltonian over the positive-energy spinors of a four-component SCF."""
    from pyscf import lib
    from catrina.engine.correlated import SpinorHamiltonian, nopair_eri
    from catrina.engine.correlated import nopair_hamiltonian
    h4, _S, _n2c = d.matrices()
    npos0 = int(d.n_negative_energy)
    C = np.asarray(d.mo_coeff)[:, npos0:]
    C, eps = _virtual_cut(args, C, np.asarray(d.mo_energy)[npos0:], int(mol.nelectron), with_eps=True)
    nf = _frozen_spinors(args, mol)
    if getattr(args, "_fno_now", 0):
        C, eps = frozen_natural_spinors(args, mol, C, eps, int(mol.nelectron), nf, "4c")
    _memory_check(args, mol, C.shape[1] - nf, log=getattr(args, "_log", print))
    H = nopair_hamiltonian(mol, h4, C, nf, lib.param.LIGHT_SPEED)  # frozen core folded, AO integrals batched
    return H, float(d.e_tot if hasattr(d, "e_tot") else np.nan)


def _ovov(mol, Co, Cv, route, Co2=None, max_block_mb=1500.0):
    """(ia|jb) over occupied Co and virtual Cv spinors, chemists' notation, without any other MO block:
    2c (GHF layout, spin-free Coulomb) or the no-pair Dirac-Coulomb operator (PySCF 4c layout, LL, SL+LS, SS).
    Co2: the occupied spinors of the second pair (default Co; a block of Co in the first pair batches MP2)."""
    from catrina.engine.correlated import _batched_transform
    Co2 = Co if Co2 is None else Co2
    if route == "2c":
        from catrina.engine.correlated import _batched_transform_sum
        n = mol.nao_nr()
        loc = mol.ao_loc_nr()
        sp1 = ((Co[:n], Cv[:n]), (Co[n:], Cv[n:]))
        sp2 = ((Co2[:n], Cv[:n]), (Co2[n:], Cv[n:]))
        return _batched_transform_sum(mol, "int2e", [(Xo, Xv, Yo, Yv) for Xo, Xv in sp1 for Yo, Yv in sp2], loc,
                                      max_block_mb=max_block_mb)
    from pyscf import lib
    n2c = int(mol.nao_2c())
    c1 = 0.5 / float(lib.param.LIGHT_SPEED)
    loc = mol.ao_loc_2c()
    oL, vL, oS, vS = Co[:n2c], Cv[:n2c], Co[n2c:] * c1, Cv[n2c:] * c1
    pL, pS = Co2[:n2c], Co2[n2c:] * c1
    kw = {"max_block_mb": max_block_mb}
    out = _batched_transform(mol, "int2e_spinor", oL, vL, pL, vL, loc, **kw)
    out += _batched_transform(mol, "int2e_spsp1_spinor", oS, vS, pL, vL, loc, **kw)
    out += _batched_transform(mol, "int2e_spsp1_spinor", pS, vS, oL, vL, loc, **kw).transpose(2, 3, 0, 1)
    out += _batched_transform(mol, "int2e_spsp1spsp2_spinor", oS, vS, pS, vS, loc, **kw)
    return out


def frozen_natural_spinors(args, mol, C, eps, nocc, nfrozen, route):
    """MP2 frozen natural spinors (Taube & Bartlett 2005/2008; relativistic: Yuan, Visscher & Gomes, J. Chem.
    Phys. 156, 224108 (2022); Chamoli et al., arXiv:2412.18395): the virtual block of the MP2 one-particle
    density, D_ab = 1/2 sum_ijc t_ij^ac* t_ij^bc, is diagonalized; the virtual natural spinors with occupation
    below --fno are dropped and the kept ones are semicanonicalized (Fock matrix diagonal in the kept space),
    so every single-reference method runs unchanged in the smaller space. The MP2 energy lost by the truncation
    (MP2 full minus MP2 in the kept space) is returned in args._fno_info and added to the correlation energy
    (as Psi4 and ORCA do for FNO-CCSD(T)). Only the (ia|jb) integrals are formed, no other MO block."""
    log = getattr(args, "_log", print)
    thr = float(getattr(args, "fno", 0) or 0)
    eps = np.asarray(eps, float)
    Co, Cv = C[:, nfrozen:nocc], C[:, nocc:]
    eo, ev = eps[nfrozen:nocc], eps[nocc:]
    no, nv = Co.shape[1], Cv.shape[1]
    if no == 0 or nv == 0:
        return C, eps
    t0 = time.perf_counter()
    g = _ovov(mol, Co, Cv, route)                                      # (ia|jb)
    oovv = g.transpose(0, 2, 1, 3) - g.transpose(0, 2, 3, 1)           # <ij||ab> = (ia|jb) - (ib|ja)
    del g
    dnm = eo[:, None, None, None] + eo[None, :, None, None] - ev[None, None, :, None] - ev[None, None, None, :]
    t2 = oovv / dnm
    e_full = 0.25 * float(np.real(np.einsum("ijab,ijab->", oovv.conj(), t2)))
    D = 0.5 * np.einsum("ijac,ijbc->ab", t2.conj(), t2, optimize=True)
    D = 0.5 * (D + D.conj().T)
    w, U = np.linalg.eigh(D)
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    keep = int(np.sum(w > thr))
    keep = max(keep, 1)
    Uk = U[:, :keep]
    Fk = Uk.conj().T @ np.diag(ev) @ Uk                                # Fock matrix of the kept natural spinors
    ek, W = np.linalg.eigh(0.5 * (Fk + Fk.conj().T))
    R = Uk @ W
    oovv_k = np.einsum("ijab,ac,bd->ijcd", oovv, R, R, optimize=True)
    dk = eo[:, None, None, None] + eo[None, :, None, None] - ek[None, None, :, None] - ek[None, None, None, :]
    e_kept = 0.25 * float(np.real(np.einsum("ijab,ijab->", oovv_k.conj(), oovv_k / dk)))
    Cnew = np.concatenate([C[:, :nocc], Cv @ R], axis=1)
    epsnew = np.concatenate([eps[:nocc], ek])
    info = {"threshold": thr, "virtuals_before": nv, "virtuals_kept": keep, "fraction_kept": keep / nv,
            "e_mp2_full": e_full, "e_mp2_kept": e_kept, "delta_mp2": e_full - e_kept,
            "seconds": time.perf_counter() - t0,
            "reference": "MP2 frozen natural spinors (Taube & Bartlett 2008; Yuan, Visscher & Gomes 2022)"}
    args._fno_info = info
    log(f"correlation: frozen natural spinors (occupation > {thr:g}): {keep} of {nv} virtual spinors kept "
        f"({100 * keep / nv:.1f} %); MP2 {e_full:.10f} (all) {e_kept:.10f} (kept); the difference "
        f"{e_full - e_kept:+.10f} Eh is added to the correlation energies; {info['seconds']:.1f} s")
    return Cnew, epsnew


def gqcisd(H, nfrozen=0, triples=False, *, conv_tol=1e-9, max_cycle=200, log=print):
    """QCISD and QCISD(T) in spin orbitals / spinors (Pople, Head-Gordon & Raghavachari, J. Chem. Phys. 87, 5968
    (1987)) for any reference determinant of a SpinorHamiltonian: uhf (as spin orbitals), ghf/X2C and the
    four-component no-pair Hamiltonian.

    The QCISD residuals are taken from the spin-orbital CCSD residual R(t1, t2) (PySCF's GCCSD, complex
    integrals) by keeping exactly the QCISD terms:
        singles  R1 = f_ai + [H (T1 + T2 + T1 T2)]_c          (no T1^2, T1^3)
        doubles  R2 = <ab||ij> + [H (T1 + T2 + T2^2/2)]_c     (no T1 T2, T1^2, ...)
    Both are polynomials in a scaling of T1 and T2, so the wanted coefficients are extracted exactly from a few
    residual evaluations (five-point central differences, exact for the quartic dependence on T1).  The energy is
    E = sum f_ia t_ia + 1/4 sum <ij||ab> t_ij^ab.  (T) of QCISD(T) is E_T[4] + 2 E_ST[5] (Raghavachari et al.
    1989), i.e. 2 E(T)[t1, t2] - E(T)[0, t2] with CCSD(T)'s formula."""
    from pyscf import lib
    from catrina.engine import correlated as CR
    from catrina.engine.ccsd import triples_correction, antisym
    Ha = H.fold_core(nfrozen) if nfrozen else H
    R, eps = CR.semicanonical(Ha)[:2]
    Hs = Ha.rotated(R)
    e_ref = Hs.reference_energy()
    nmo, nocc = Hs.n, Hs.nelec
    CC, _MP, _CI = CR._classes()
    fmf = CR._fake_ghf(nmo, nocc, eps, e_ref)
    eris = CR._phys_eris(Hs.eri, eps, nocc, e_ref)
    eris.fock = Hs.fock()
    cc = CC(fmf)
    cc._ehf = e_ref
    eia = eps[:nocc, None] - eps[None, nocc:]
    eijab = eia[:, None, :, None] + eia[None, :, None, :]
    fov = np.asarray(eris.fock)[:nocc, nocc:]

    def resid(t1, t2):                          # the CCSD residual (zero at the CCSD solution)
        n1, n2 = cc.update_amps(t1, t2, eris)
        return (n1 - t1) * eia, (n2 - t2) * eijab

    def qci(t1, t2):
        z1, z2 = np.zeros_like(t1), np.zeros_like(t2)
        g = {lam: resid(lam * t1, z2) for lam in (1, -1, 2, -2)}
        r00 = resid(z1, z2)
        lin = [(8 * (g[1][k] - g[-1][k]) - (g[2][k] - g[-2][k])) / 12 for k in (0, 1)]   # d/dlam at 0
        r02 = resid(z1, t2)                     # T2 terms (+ T2^2 in the doubles)
        r12 = resid(t1, t2)                     # adds the T1 T2 terms (singles) to r(t1, 0)
        r1 = r00[0] + lin[0] + (r02[0] - r00[0]) + (r12[0] - g[1][0] - r02[0] + r00[0])
        r2 = r00[1] + lin[1] + (r02[1] - r00[1])
        return r1, r2

    t1 = np.zeros((nocc, nmo - nocc), complex)
    t2 = np.asarray(eris.oovv).conj() / eijab
    adiis = lib.diis.DIIS()
    adiis.space = 8

    def energy(t1, t2):
        return complex(np.einsum("ia,ia", fov, t1) + 0.25 * np.einsum("ijab,ijab", np.asarray(eris.oovv), t2))

    e_old = energy(t1, t2)
    conv = False
    for it in range(1, max_cycle + 1):
        r1, r2 = qci(t1, t2)
        t1n, t2n = t1 + r1 / eia, t2 + r2 / eijab
        vec = adiis.update(np.concatenate([t1n.ravel(), t2n.ravel()]))
        t1n, t2n = vec[:t1.size].reshape(t1.shape), vec[t1.size:].reshape(t2.shape)
        nrm = float(np.sqrt(np.linalg.norm(r1) ** 2 + np.linalg.norm(r2) ** 2))
        t1, t2 = t1n, t2n
        e = energy(t1, t2)
        log(f"    QCISD iteration {it:3d}  E_corr = {e.real:.12f}  dE = {(e - e_old).real:+.2e}  |R| = {nrm:.2e}")
        if abs(e - e_old) < conv_tol and nrm < 1e-6:
            conv = True
            break
        e_old = e
    if not conv:
        raise SystemExit(f"QCISD did not converge in {max_cycle} iterations")
    out = {"e_corr": float(e.real), "e_corr_imaginary": float(e.imag), "qcisd_iterations": it,
           "e_reference": e_ref}
    if triples:
        V = antisym(Hs.eri)
        f = np.asarray(eris.fock)
        e_full = float(np.real(triples_correction(t1, t2, f, V, nocc)))
        e_t2 = float(np.real(triples_correction(np.zeros_like(t1), t2, f, V, nocc)))
        et = 2 * e_full - e_t2
        out.update(e_triples=et, e_triples_T4=e_t2, e_triples_ST5=e_full - e_t2)
        out["e_corr"] += et
        log(f"    QCISD(T): E_T[4] = {e_t2:.12f}  E_ST[5] = {e_full - e_t2:.12f}  (T) = {et:.12f} Eh")
    return out


def _casscf4c(args, H, e_scf, nf, cas, out, log):
    """Four-component CASSCF (Kramers-unrestricted, with electron-positron rotations) of catrina.engine.mcscf4c
    on the spinors of the DHF/DKS calculation; --cas electrons,spinors."""
    from pyscf import lib
    from catrina.engine import mcscf4c
    d = args._dirac
    mol = args._mol
    ne, no = cas
    nel = int(mol.nelectron)
    nneg = int(d.n_negative_energy)
    C = np.asarray(d.mo_coeff)
    e = np.asarray(d.mo_energy)
    ni = nel - nf - ne
    if ni < 0 or nf + ni + no > C.shape[1] - nneg:
        raise SystemExit(f"--cas {ne},{no}: active space larger than the molecule ({nel} electrons, "
                         f"{C.shape[1] - nneg} positive-energy spinors)")
    nroots = int(getattr(args, "corr_roots", 1) or 1)
    inter = str(getattr(args, "interaction", "coulomb") or "coulomb").lower()
    cache = getattr(args, "_ctx", {}).setdefault("_cas_cache", {}) if hasattr(args, "_ctx") else {}
    key = ("4c", ne, no, nf, nroots, inter)
    if key in cache:
        mc = cache[key]
    else:
        mc = mcscf4c.CASSCF4c(mol, C[:, nneg:], e[nneg:], C[:, :nneg], e[:nneg], nel, nf, ni, no, ne,
                              interaction=inter, c=lib.param.LIGHT_SPEED, nroots=nroots, log=log)
        mc.kernel(max_iter=100, gtol=1e-6)
        if not mc.converged:
            raise SystemExit(f"CASSCF did not converge in {mc.iterations} iterations (max|g| = "
                             f"{mc.final_gradient:.2e})")
        cache[key] = mc
    out["_mc4c"] = mc
    roots = mc.result["roots"]
    e_ref = H.reference_energy()
    out.update(e_corr=float(roots[0]["e_total"] - e_ref), casscf_iterations=mc.iterations,
               casscf_final_gradient=float(mc.final_gradient), electron_positron_rotations=bool(mc.ep),
               route="four-component CASSCF (catrina.engine.mcscf4c)")
    if len(roots) > 1:
        out["roots_e_total"] = [float(r["e_total"]) for r in roots]
    out["e_total"] = e_ref + out["e_corr"]
    return out


def _gasscf2c(args, ne, no_s, log):
    """Two-component CASSCF (catrina.mcscf2c.GASSCF) on the GHF reference of this calculation (cached)."""
    from catrina import mcscf2c
    ctx = args._ctx
    mol = args._mol
    nroots = int(getattr(args, "corr_roots", 1) or 1)
    cache = ctx.setdefault("_cas_cache", {})
    key = ("2c", ne, no_s, nroots)
    if key not in cache:
        import types
        starts = [("SCF spinors", ctx["result"])]
        gmode = str(getattr(args, "cas_guess", "auto") or "auto").lower()
        if gmode in ("auto", "no") and getattr(args, "_spinor_C", None) is not None and args._H_spinor is not None:
            try:                                                  # MP2 natural spinors as a second start
                from catrina.engine import correlated as CR
                H = args._H_spinor
                r = CR.single_reference("gmp2", H, 0, log=lambda *_: None)
                occ, U = np.linalg.eigh(np.asarray(r["dm1"]))
                U = U[:, np.argsort(-occ)]
                F = U.conj().T @ H.fock() @ U
                C0 = np.asarray(args._spinor_C)
                nf0 = int(getattr(args, "_spinor_nf", 0) or 0)        # H is over the spinors after the frozen core
                Cno = np.concatenate([C0[:, :nf0], C0[:, nf0:] @ U], axis=1)
                eps0 = np.concatenate([np.full(nf0, -1e3), np.real(np.diag(F))])
                res2 = types.SimpleNamespace(mo_coeff=Cno, mo_energy=eps0, converged=True)
                starts.append(("MP2 natural spinors", res2))
                if gmode == "no":
                    starts = starts[1:]
            except Exception as exc:                              # pragma: no cover
                log(f"  two-component CASSCF: natural-spinor start not available ({exc})")
        best = None
        for label, res0 in starts:
            g = mcscf2c.GASSCF(mol, int(mol.nelectron) - ne, no_s, ne, hamiltonian=args.hamiltonian, nroots=nroots,
                               scf=(ctx["scf"], res0), nuclear_model=ctx.get("nuclear_model"), log=lambda *_: None)
            g.kernel(max_iter=150, gtol=1e-6)
            log(f"  two-component CASSCF({ne},{no_s}) from {label}: E = {g.e_tot:.10f} Eh"
                + ("" if g.converged else " (not converged)"))
            if g.converged and (best is None or g.e_tot < best.e_tot - 1e-9):
                best = g
        if best is None:
            raise SystemExit(f"two-component CASSCF({ne},{no_s}) did not converge from any start")
        cache[key] = best
    return cache[key]


def _cas_size_guard(method, ne, no, spin2, nroots=1):
    """Refuse, with the numbers, an active space whose CI vector cannot fit in memory (instead of being killed)."""
    from math import comb
    from catrina.engine.correlated import _max_determinants
    na, nb = (ne + spin2) // 2, (ne - spin2) // 2
    if na > no or nb < 0:
        raise SystemExit(f"{method.upper()}({ne},{no}): {ne} electrons do not fit in {no} active orbitals")
    ndet = comb(no, na) * comb(no, nb)
    cap = _max_determinants(nroots)
    if ndet > cap:
        from catrina import memguard
        need = ndet * 16 * 40 * max(1, nroots) / 0.6 / 2 ** 20          # the inverse of _max_determinants
        have = cap * 16 * 40 * max(1, nroots) / 0.6 / 2 ** 20
        memguard.admit(f"{method.upper()}({ne},{no}) with {ndet:.2e} determinants", need, have,
                       f"choose a smaller active space, or DMRG({ne},{no}) for large ones")


def _pt2_guard(method, ncore, nact, nv, ne):
    from math import comb
    ndet = comb(nact, ne) * (1 + ncore * nv + comb(ncore, 2) * comb(nv, 2) + (ncore + nv) * nact
                             + comb(ncore, 2) * nact * nact + comb(nv, 2) * nact * nact)
    if ndet > 3e7:
        from catrina import memguard
        need = ndet * 16 * 30 / 2 ** 20                   # about 30 vectors of the first-order space
        have = (memguard.budget_mb()[0] or 8000.0)
        memguard.admit(f"spinor {method.upper()} in the space of double excitations out of the CAS "
                       f"({ndet:.1e} determinants for {ncore} inactive and {nv} virtual spinors)",
                       need, min(have, 3e7 * 16 * 30 / 2 ** 20) if need > have else have,
                       "freeze the core (--frozen-core auto / FrozenCore) or use a smaller basis")


def _sa_casscf_hamiltonian(args, ne, no, nst, nf, log):
    """Spin-orbital Hamiltonian over state-averaged CASSCF orbitals (PySCF SA-CASSCF, equal weights), the first
    nf spatial orbitals frozen; spin orbitals interleaved (alpha p, beta p) in the order core, active, virtual."""
    from pyscf import mcscf, scf
    from catrina.scf_native import one_electron
    from catrina.engine.correlated import spinorbital_hamiltonian
    mol = args._mol
    h, _ = one_electron(mol, args.hamiltonian, False, args._ctx.get("nuclear_model"))
    h = np.asarray(h).real
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a, **k: h
    r = args._ctx["result"]
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
    mf.e_tot, mf.converged, mf.verbose = float(r.e_tot), True, 0
    mc = mcscf.CASSCF(mf, no, ne)
    mc.fix_spin_(ss=(mol.spin / 2) * (mol.spin / 2 + 1))     # state average over one multiplet (as Molcas)
    mc = mc.state_average_([1.0 / nst] * nst)
    mc.verbose = 0
    mc.conv_tol = 1e-11
    mc.kernel()
    if not mc.converged:
        raise SystemExit("SA-CASSCF did not converge")
    log(f"  SA-CASSCF({ne},{no}), {nst} states: E(average) = {mc.e_tot:.10f} Eh, roots "
        + " ".join(f"{x:.8f}" for x in mc.e_states))
    C = mc.mo_coeff
    n = C.shape[0]
    Cso = np.zeros((2 * n, 2 * C.shape[1]))
    Cso[:n, 0::2] = C
    Cso[n:, 1::2] = C
    hso = np.kron(np.eye(2), h)
    H = spinorbital_hamiltonian(mol, hso, Cso, int(mol.nelectron), 2 * nf)
    return H, float(mc.e_tot), Cso


def _spinor_route(method, H, e_scf, fc, cas, args, log, spinor):
    from catrina.engine import correlated as CR
    nf = (2 * auto_core(args._mol)) if str(fc).lower() == "auto" else 2 * int(fc)   # spinors
    nf_true = nf
    pre = int(getattr(H, "prefolded", 0) or 0)
    if pre:                                         # the frozen core is already folded into H
        if pre != nf:
            raise RuntimeError(f"internal: Hamiltonian folded with {pre} spinors, {nf} requested")
        nf = 0
    e_ref = H.reference_energy()
    out = {"e_reference": e_ref, "e_scf": e_scf, "frozen_core_spinors": nf_true,
           "route": "spinor (catrina.engine.correlated)", "n_spinors": H.n + pre}
    if np.isfinite(e_scf) and abs(e_ref - e_scf) > 1e-6:
        out["reference_energy_note"] = (f"reference determinant energy differs from the SCF energy by "
                                        f"{e_ref - e_scf:+.2e} Eh (Gaunt/Breit or DFT terms of the mean field)")
    nroots = int(getattr(args, "corr_roots", 1) or 1)
    if method in ("qcisd", "qcisd(t)"):
        r = gqcisd(H, nf, method == "qcisd(t)", log=log)
        out["e_corr"] = r["e_corr"]
        for k in ("e_triples", "qcisd_iterations", "e_triples_T4", "e_triples_ST5"):
            if k in r:
                out[k] = r[k]
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method in MANYBODY:
        from catrina import manybody
        rr = manybody.run(method, H, nf, log=log)
        occ_ = rr.pop("_spin_occupations", None)
        out.update({k: v for k, v in rr.items() if k not in ("e_reference",)})
        if occ_ is not None:
            out["_occupations"] = ("spin", occ_)
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method in MULTI + ("hci", "cipsi") and spinor and cas and cas[0] >= cas[1]:
        log(f"  note: CAS({cas[0]},{cas[1]}) in spinors has a single determinant; for a spinor reference give the "
            f"number of spinors (twice the spatial orbitals), e.g. CAS({cas[0]},{2 * cas[1]})")
    if method in ("nevpt2", "caspt2", "casscf") and spinor:
        # CASSCF orbitals: 2c GASSCF on GHF, 4c CASSCF on DHF; then SC-NEVPT2 / IC-CASPT2 in those spinors
        from catrina import caspt2 as CP, nevpt2 as NV
        ne, no = cas
        if getattr(args, "_dirac", None) is not None:
            o_ = _casscf4c(args, H, e_scf, nf_true, cas, dict(out), log)
            mc = o_.pop("_mc4c")
            e_cas = float(mc.result["roots"][0]["e_total"])
            if method == "casscf":
                out.update({k: v for k, v in o_.items()})
                return out
            from pyscf import lib
            from catrina.engine.correlated import SpinorHamiltonian, nopair_eri
            d = args._dirac
            h4, _S, _n2c = d.matrices()
            Cp = np.asarray(mc.Cp_final)
            from catrina.engine.correlated import canonical_inactive, dhf_fock, nopair_hamiltonian
            if nf_true:
                Cp = canonical_inactive(Cp, mc.nf + mc.ni, np.asarray(mc.result["dm1"]),
                                        lambda D: dhf_fock(args._mol, h4, D))
            Ha = nopair_hamiltonian(args._mol, h4, Cp, nf_true, lib.param.LIGHT_SPEED)
            ncore = Ha.nelec - ne
            _pt2_guard(method, ncore, no, Ha.n - ncore - no, ne)
            fn = NV.sc_nevpt2 if method == "nevpt2" else CP.ic_caspt2
            r_ = fn(Ha.h, Ha.eri, ncore, no, ne, Ha.ecore, log=log)
            orbs = "four-component CASSCF spinors"
        else:
            if nf_true:
                log(f"  two-component CASSCF: --frozen-core ignored (all {int(args._mol.nelectron) - ne} inactive "
                    f"spinors are optimized)")
            g = _gasscf2c(args, ne, no, log)
            e_cas = float(g.e_tot)
            if method == "casscf":
                out.update(e_corr=e_cas - e_ref, casscf_iterations=g.iterations,
                           casscf_final_gradient=float(g.final_gradient),
                           route="two-component CASSCF (catrina.mcscf2c)", active_space={"electrons": ne,
                                                                                       "spinors": no})
                out["e_total"] = e_ref + out["e_corr"]
                return out
            if nf_true:                                 # frozen core in the PT2 step: fold it into the Hamiltonian
                from catrina.engine.correlated import spinorbital_hamiltonian
                from catrina.scf_native import one_electron
                from catrina.engine.correlated import canonical_inactive, ghf_fock
                h2c, _ = one_electron(args._mol, args.hamiltonian, True, args._ctx.get("nuclear_model"))
                Cc = canonical_inactive(np.asarray(g.Cp_final), g.ni, np.asarray(g.result["dm1"]),
                                        lambda D: ghf_fock(args._mol, h2c, D))
                Ha = spinorbital_hamiltonian(args._mol, h2c, Cc, int(args._mol.nelectron), nf_true)
                ncore = Ha.nelec - ne
                _pt2_guard(method, ncore, no, Ha.n - ncore - no, ne)
                fn = NV.sc_nevpt2 if method == "nevpt2" else CP.ic_caspt2
                r_ = fn(Ha.h, Ha.eri, ncore, no, ne, Ha.ecore, log=log)
            else:
                _pt2_guard(method, g.ni, g.na, g.Cp.shape[1] - g.ni - g.na, ne)
                r_ = (NV.nevpt2_from_gasscf if method == "nevpt2" else CP.caspt2_from_gasscf)(g, log=log)
            orbs = "two-component CASSCF spinors"
        out.update(e_casscf=e_cas, e_pt2_correction=float(r_["E2"]), cas_orbitals=orbs,
                   active_space={"electrons": ne, "spinors": no})
        out["e_corr"] = float(r_["E_total"] - e_ref)
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method in ("ms-caspt2", "xms-caspt2", "qd-nevpt2"):
        from catrina import caspt2 as CP
        if not cas:
            raise SystemExit(f"--correlation {method} needs --cas electrons,orbitals")
        ne, no = cas
        no_s = no if spinor else 2 * no
        Ha = H.fold_core(nf) if nf else H
        ncore = Ha.nelec - ne
        nst = int(getattr(args, "corr_roots", 1) or 1)
        if nst < 2 and method != "qd-nevpt2":
            raise SystemExit(f"--correlation {method} needs --corr-roots N >= 2 (the states of the model space)")
        orb_note = "reference (SCF) orbitals: CASCI model states"
        Cs = getattr(args, "_spinor_C", None)
        args._spin_C = None if Cs is None else np.asarray(Cs)
        args._spin_off = int(getattr(args, "_spinor_nf", 0) or 0) + (nf if nf else 0)
        if getattr(args, "pt2_orbitals", "scf") == "sa-casscf":
            if spinor or args.method != "rhf":
                raise SystemExit(f"--pt2-orbitals sa-casscf: rhf references (spin-free CASSCF orbitals)")
            Ha, e_sa, args._spin_C = _sa_casscf_hamiltonian(args, ne, no, nst, nf_true // 2, log)
            args._spin_off = nf_true
            ncore = Ha.nelec - ne
            orb_note = f"state-averaged CASSCF orbitals ({nst} states, equal weights; E(SA) = {e_sa:.10f})"
        _pt2_guard("caspt2", ncore, no_s, Ha.n - ncore - no_s, ne)
        spin = None
        if not spinor and args.method in ("rhf", "uhf", "rohf") and args._spin_C is not None:
            Cact = args._spin_C[:, args._spin_off + ncore: args._spin_off + ncore + no_s]
            sm = CP.spin_matrices(Cact, args._mol.intor("int1e_ovlp"))
            S = args._mol.spin / 2
            spin = (sm, S * (S + 1))
        qd = method == "qd-nevpt2"
        r_ = CP.ms_caspt2(Ha.h, Ha.eri, ncore, no_s, ne, nst, Ha.ecore, xms=method == "xms-caspt2",
                          shift=0.0 if qd else float(getattr(args, "caspt2_shift", 0.0) or 0.0), log=log, spin=spin,
                          fock=None if qd else (getattr(args, "ms_fock", None) or None), h0="dyall" if qd else "fock")
        out.update(roots_e_total=r_["e_ms"], e_single_state=r_["e_diagonal"], e_cas_roots=r_["e_cas"],
                   h_eff=[[complex(x).real for x in row] for row in r_["h_eff"]], level_shift=r_["shift"],
                   cas_orbitals=orb_note, active_space={"electrons": ne, "spinors": no_s},
                   zeroth_order_fock=r_["fock"])
        out["e_corr"] = float(r_["e_ms"][0] - e_ref)
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method in ("nevpt2", "caspt2"):                  # rhf/uhf through the spin-orbital route (uhf caspt2)
        ne, no = cas
        no_s = 2 * no
        Ha = H.fold_core(nf) if nf else H
        ncore = Ha.nelec - ne
        if ncore < 0 or ncore + no_s > Ha.n:
            raise SystemExit(f"active space ({ne},{no}) does not fit")
        _pt2_guard(method, ncore, no_s, Ha.n - ncore - no_s, ne)
        if method == "nevpt2":
            from catrina import nevpt2 as NV
            r_ = NV.sc_nevpt2(Ha.h, Ha.eri, ncore, no_s, ne, Ha.ecore, log=log)
        else:
            from catrina import caspt2 as CP
            r_ = CP.ic_caspt2(Ha.h, Ha.eri, ncore, no_s, ne, Ha.ecore, log=log)
        out.update(e_cas=float(r_["E0"]), e_pt2_correction=float(r_["E2"]),
                   cas_orbitals="reference (SCF) orbitals: CASCI-based " + method.upper(),
                   active_space={"electrons": ne, "orbitals": no})
        out["e_corr"] = float(r_["E_total"] - e_ref)
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method == "cipsi":
        from catrina.selected_ci import CIPSI
        Ha = H.fold_core(nf) if nf else H
        cp = CIPSI(Ha.h, Ha.eri, Ha.nelec, Ha.ecore, log=log)
        tgt = float(getattr(args, "cipsi_pt2", 1e-5) or 1e-5)
        cp.kernel(pt2_target=tgt, max_det=int(getattr(args, "cipsi_max_det", 200000) or 200000))
        out.update(e_variational=float(cp.e_var[0]), e_pt2_correction=float(cp.e_pt2),
                   e_extrapolated=float(cp.e_extrapolated), n_determinants=int(cp.dets.shape[0]),
                   cipsi_pt2_target=tgt, cipsi_history=cp.history)
        out["e_corr"] = float(cp.e_tot - e_ref)
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method == "hci":
        from catrina.selected_ci import HeatBathCI
        Ha = H.fold_core(nf) if nf else H
        hc = HeatBathCI(Ha.h, Ha.eri, Ha.nelec, Ha.ecore, log=log)
        eps1 = float(getattr(args, "hci_eps1", 1e-4) or 1e-4)
        hc.kernel(eps1=eps1)
        out.update(e_variational=float(hc.e_var[0]), e_pt2_correction=float(hc.e_pt2),
                   n_determinants=int(hc.dets.shape[0]), hci_eps1=eps1)
        out["e_corr"] = float(hc.e_tot - e_ref)
        out["e_total"] = e_ref + out["e_corr"]
        return out
    if method in SINGLE:
        name = {"mp2": "gmp2", "cisd": "gcisd", "ccsd": "gccsd", "ccsd(t)": "gccsd_t"}[method]
        r = CR.single_reference(name, H, nf, log=log)
        out["e_corr"] = float(r["e_total"] - e_ref)
        if r.get("dm1") is not None:
            out["_occupations"] = ("spin", np.linalg.eigvalsh(np.asarray(r["dm1"]))[::-1])
            Cs, nfs = getattr(args, "_spinor_C", None), int(getattr(args, "_spinor_nf", 0) or 0)
            dm = np.asarray(r["dm1"])
            if Cs is not None and getattr(args, "_dirac", None) is None and Cs.shape[1] - nfs == dm.shape[0]:
                w, U = np.linalg.eigh(0.5 * (dm + dm.conj().T))
                out["_natural_orbitals"] = {
                    "kind": "spin", "coeff": np.hstack([Cs[:, :nfs], Cs[:, nfs:] @ U[:, ::-1]]),
                    "occ": np.concatenate([np.ones(nfs), w[::-1]])}
        for k in ("e_triples", "e_t", "triples"):
            if k in r and method == "ccsd(t)":
                out["e_triples"] = float(r[k])
    elif method in ("fci", "casci", "mrcisd"):
        if method != "fci":
            ne, no = cas
            cas_s = (ne, no if spinor else 2 * no)
        else:
            cas_s = None
        st = CR.ci_states(method, H, nf, cas_s, nroots=nroots, log=log)
        out["e_corr"] = float(st[0]["e_total"] - e_ref)
        if st[0].get("dm1") is not None:
            out["_occupations"] = ("spin", np.linalg.eigvalsh(np.asarray(st[0]["dm1"]))[::-1])
        out["n_determinants"] = st[0].get("n_determinants")
        if "e_total_plus_q" in st[0]:
            out["e_total_davidson_q"] = float(st[0]["e_total_plus_q"])
        if len(st) > 1:
            out["roots_e_total"] = [float(s["e_total"]) for s in st]
    elif method == "dmrg":
        from catrina.engine import dmrg4c
        if not dmrg4c.available():
            raise SystemExit("DMRG needs block2 (pip install block2), included in CATRINA-cluster")
        ne, no = cas
        no = no if spinor else 2 * no
        Ha = H.fold_core(nf) if nf else H
        ni = Ha.nelec - ne
        Hc = Ha.fold_core(ni) if ni else Ha
        a = np.arange(no)
        st = dmrg4c.dmrg_states(Hc.h[np.ix_(a, a)], Hc.eri[np.ix_(a, a, a, a)], ne, Hc.ecore, nroots=nroots,
                                bond_dim=int(getattr(args, "dmrg_bond_dim", 500) or 500), log=log)
        out["e_corr"] = float(st[0]["e_total"] - e_ref)
        out["bond_dimension"] = st[0]["bond_dimension"]
        if len(st) > 1:
            out["roots_e_total"] = [float(s["e_total"]) for s in st]
    if "e_corr" not in out:                         # a method no spinor solver handles: say so plainly
        raise SystemExit(f"--correlation {method}: not available for spinor (ghf/dhf) references")
    out["e_total"] = e_ref + out["e_corr"]
    return out
