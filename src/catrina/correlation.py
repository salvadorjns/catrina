"""Correlated energies on any CATRINA SCF reference: nonrelativistic, scalar relativistic (DKH1/2, ZORA,
SFX2C1e), two-component spin-orbit (X2C1e, X2C1e-SNSO, ZORA-SO) and four-component Dirac-Coulomb(-Gaunt/Breit).

    catrina-scf mo.xyz --method rhf --hamiltonian dkh2 --basis cc-pVTZ-DK --correlation "ccsd(t)"
    catrina-scf mo.xyz --method ghf --hamiltonian x2c1e --basis dyall-v2z --correlation ccsd --frozen-core auto
    catrina-scf mo.xyz --method dhf --basis dyall-v2z --correlation mrcisd --cas 2,4 --corr-roots 3

Methods
    mp2, cisd, qcisd, qcisd(t), ccsd, ccsd(t)          single reference
    fci                                                 full CI in the basis (frozen core allowed)
    casci, casscf, nevpt2, mrcisd, dmrg                 multireference, active space --cas electrons,orbitals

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

import numpy as np

SINGLE = ("mp2", "cisd", "qcisd", "qcisd(t)", "ccsd", "ccsd(t)")
MULTI = ("casci", "casscf", "nevpt2", "mrcisd", "dmrg")
METHODS = SINGLE + ("fci",) + MULTI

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
    _check_cas(method, cas, mol, args)
    if ctx.get("dirac") is not None:
        out = _spinor_route(method, *_dirac_hamiltonian(args, mol, ctx["dirac"]), fc, cas, args, log, spinor=True)
    elif (args.method == "ghf" or ctx["result"].mo_coeff.dtype.kind == "c" or method in ("mrcisd", "dmrg")
          or (args.method == "uhf" and method in ("qcisd", "qcisd(t)"))):
        out = _spinor_route(method, *_ghf_hamiltonian(args, mol, ctx), fc, cas, args, log,
                            spinor=args.method == "ghf")
    else:
        # PySCF's correlated solvers take their print level and stream from the molecule: iterations go to the log
        v0, so0 = mol.verbose, mol.stdout
        mol.verbose, mol.stdout = _verbosity(), _LogStream(log)
        try:
            out = _scalar_route(method, args, mol, ctx, fc, cas, log)
        finally:
            mol.verbose, mol.stdout = v0, so0
    out["method"] = method
    out["reference"] = args.method
    out["hamiltonian"] = "dirac-coulomb" + ("" if getattr(args, "interaction", "coulomb") == "coulomb"
                                            else f" ({args.interaction} in the mean field)") \
        if ctx.get("dirac") is not None else args.hamiltonian
    out["seconds"] = time.perf_counter() - t0
    log(f"correlation {method.upper()}: E(ref) = {out['e_reference']:.12f}  E(corr) = {out['e_corr']:.12f}  "
        f"E(total) = {out['e_total']:.12f} Eh" + (f"  [(T) {out['e_triples']:.10f}]" if "e_triples" in out else ""))
    return out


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
    elif method == "cisd":
        s = ci.CISD(mf, frozen=frozen)
        s.conv_tol = 1e-9
        s.kernel()
        if not s.converged:
            raise SystemExit("CISD did not converge: no energy is reported")
        out["e_corr"] = float(np.atleast_1d(s.e_corr)[0])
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
    elif method in ("ccsd", "ccsd(t)"):
        s = cc.CCSD(mf, frozen=frozen)
        s.conv_tol = 1e-9
        s.kernel()
        if not s.converged:
            raise SystemExit("CCSD did not converge")
        out["e_corr"] = float(s.e_corr)
        out["t1_diagnostic"] = float(cc.ccsd.get_t1_diagnostic(s.t1)) if not unr else None
        if method == "ccsd(t)":
            et = float(s.ccsd_t())
            out["e_triples"] = et
            out["e_corr"] += et
    elif method == "fci":
        nmo = mf.mo_coeff.shape[-1]
        ne = mol.nelectron - 2 * nf
        mc = mcscf.CASCI(mf, nmo - nf, ne)
        mc.fcisolver.nroots = int(getattr(args, "corr_roots", 1) or 1)
        e = np.atleast_1d(mc.kernel()[0])
        out["e_corr"] = float(e[0] - r.e_tot)
        if len(e) > 1:
            out["roots_e_total"] = [float(x) for x in e]
    else:                                                          # casci, casscf, nevpt2
        ne, no = cas
        mc = (mcscf.CASCI if method == "casci" else mcscf.CASSCF)(mf, no, ne)
        # keep the CI in the spin state of the molecule (otherwise CASSCF can walk into another spin state:
        # a doublet water cation became a quartet and then diverged)
        spin_s = 0.5 * int(mol.spin)
        try:
            mc.fix_spin_(ss=spin_s * (spin_s + 1))
        except Exception:
            pass
        if method != "casci":
            mc.max_stepsize = 0.01                                  # small orbital steps: no jumps between minima
            mc.max_cycle_macro = 200
            # tight convergence: with PySCF's default (|g| ~ 3e-4) a saddle point of the orbital rotations can be
            # accepted, and which one depends on round-off (two identical runs gave -74.985 and -75.009 Eh)
            mc.conv_tol, mc.conv_tol_grad = 1e-11, 1e-6
        nroots = int(getattr(args, "corr_roots", 1) or 1)
        if nroots > 1:
            if method == "casci":
                mc.fcisolver.nroots = nroots
            else:
                mc = mc.state_average_([1.0 / nroots] * nroots)
        res = mc.kernel()
        if method != "casci" and not mc.converged:
            raise SystemExit(f"CASSCF({ne},{no}) did not converge in {mc.max_cycle_macro} macro-iterations "
                             f"(last E = {float(np.atleast_1d(res[0])[0]):.10f} Eh): no energy is reported")
        e = np.atleast_1d(getattr(mc, "e_states", None) if nroots > 1 and method != "casci" else res[0])
        out["e_corr"] = float(e[0] - r.e_tot)
        out["active_space"] = {"electrons": ne, "orbitals": no}
        if len(e) > 1:
            out["roots_e_total"] = [float(x) for x in e]
        if method == "nevpt2":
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
        except Exception:
            pass
    out["e_total"] = out["e_reference"] + out["e_corr"]
    return out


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
    from catrina.engine.correlated import SpinorHamiltonian
    from catrina.scf_native import one_electron
    r = ctx["result"]
    n = mol.nao_nr()
    if args.method == "ghf":
        h, _ = one_electron(mol, args.hamiltonian, True, ctx.get("nuclear_model"))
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
    hmo = C.conj().T @ np.asarray(h, complex) @ C
    eri = _spinor_ao_eri(mol, C)
    H = SpinorHamiltonian(hmo, eri, nelec, float(mol.energy_nuc()))
    return H, float(ctx["result"].e_tot)


def _dirac_hamiltonian(args, mol, d):
    """No-pair Hamiltonian over the positive-energy spinors of a four-component SCF."""
    from pyscf import lib
    from catrina.engine.correlated import SpinorHamiltonian, nopair_eri
    h4, _S, _n2c = d.matrices()
    npos0 = int(d.n_negative_energy)
    C = np.asarray(d.mo_coeff)[:, npos0:]
    nelec = int(mol.nelectron)
    hmo = C.conj().T @ h4 @ C
    eri = nopair_eri(mol, C, lib.param.LIGHT_SPEED)
    H = SpinorHamiltonian(hmo, eri, nelec, float(mol.energy_nuc()))
    return H, float(d.e_tot if hasattr(d, "e_tot") else np.nan)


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
    mc = mcscf4c.CASSCF4c(mol, C[:, nneg:], e[nneg:], C[:, :nneg], e[:nneg], nel, nf, ni, no, ne,
                          interaction=inter, c=lib.param.LIGHT_SPEED, nroots=nroots, log=log)
    mc.kernel(max_iter=100, gtol=1e-6)
    if not mc.converged:
        raise SystemExit(f"CASSCF did not converge in {mc.iterations} iterations (max|g| = {mc.final_gradient:.2e})")
    roots = mc.result["roots"]
    e_ref = H.reference_energy()
    out.update(e_corr=float(roots[0]["e_total"] - e_ref), casscf_iterations=mc.iterations,
               casscf_final_gradient=float(mc.final_gradient), electron_positron_rotations=bool(mc.ep),
               route="four-component CASSCF (catrina.engine.mcscf4c)")
    if len(roots) > 1:
        out["roots_e_total"] = [float(r["e_total"]) for r in roots]
    out["e_total"] = e_ref + out["e_corr"]
    return out


def _spinor_route(method, H, e_scf, fc, cas, args, log, spinor):
    from catrina.engine import correlated as CR
    nf = (2 * auto_core(args._mol)) if str(fc).lower() == "auto" else 2 * int(fc)   # spinors
    e_ref = H.reference_energy()
    out = {"e_reference": e_ref, "e_scf": e_scf, "frozen_core_spinors": nf,
           "route": "spinor (catrina.engine.correlated)", "n_spinors": H.n}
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
    if method == "nevpt2":
        raise SystemExit("NEVPT2 is available for rhf/uhf (scalar) references; with spin-orbit use casci, mrcisd, "
                         "dmrg or (four-component) casscf")
    if method == "casscf":
        if getattr(args, "_dirac", None) is None:
            raise SystemExit("CASSCF with spin-orbit coupling is available for four-component (dhf) references; for "
                             "X2C/ghf use casci, mrcisd or dmrg")
        return _casscf4c(args, H, e_scf, nf, cas, out, log)
    if method in SINGLE:
        name = {"mp2": "gmp2", "cisd": "gcisd", "ccsd": "gccsd", "ccsd(t)": "gccsd_t"}[method]
        r = CR.single_reference(name, H, nf, log=log)
        out["e_corr"] = float(r["e_total"] - e_ref)
        for k in ("e_triples", "e_t", "triples"):
            if k in r:
                out["e_triples"] = float(r[k])
    elif method in ("fci", "casci", "mrcisd"):
        if method != "fci":
            ne, no = cas
            cas_s = (ne, no if spinor else 2 * no)
        else:
            cas_s = None
        st = CR.ci_states(method, H, nf, cas_s, nroots=nroots, log=log)
        out["e_corr"] = float(st[0]["e_total"] - e_ref)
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
    out["e_total"] = e_ref + out["e_corr"]
    return out
