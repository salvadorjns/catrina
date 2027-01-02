"""catrina-scf: CATRINA's own SCF from a structure file (no external program).

    catrina-scf water.xyz --basis cc-pVDZ --method rks --xc b3lyp
    catrina-scf auh.xyz --basis dyall-v2z --method gks --xc pbe0 --hamiltonian x2c1e
    catrina-scf water.xyz --basis cc-pVDZ --method rhf --eri cd --cd-tau 1e-6
    catrina-scf water.xyz --basis 6-31G --method dks --xc b3lyp           # four-component Dirac-Kohn-Sham

Writes <name>_scf.json (energies, convergence history, orbital energies, provenance) next to the input
or in --outdir, and a Molden file for the nonrelativistic/one-component cases.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def build(args):
    from catrina import molecule as cmol
    from catrina.native import build_pyscf_molecule
    mass = None
    m = cmol.load(args.structure, charge=args.charge, multiplicity=args.multiplicity)
    if args.nuclear_mass_numbers:
        mass = _mass_numbers(args.nuclear_mass_numbers, list(m.symbols))
    if str(args.basis).strip().lower() in ("file", "from-file", "wavefunction"):
        return (m,) + _file_basis_molecule(args, m, mass)
    mol, bprov, nuc = build_pyscf_molecule(m, args.basis, finite_nucleus=not args.point_nucleus, mass_overrides=mass)
    return m, mol, bprov, nuc


def _kinetic_balance_4c(args, mol, m, log):
    """Kinetic balance of a contracted basis in a four-component SCF (the engine's audit, catrina.engine.core).
    With restricted kinetic balance the small-component space is sigma.p of the contracted functions; near a
    heavy nucleus it cannot follow the exact small component and the energy falls BELOW the exact one (a bare
    Sb nucleus: 1s at -1372.7 Eh in x2c-SVPall and -1414.1 in ANO-RCC-VDZP, exact -1349.0; SbH3/x2c-SVPall DHF
    52 Eh too low). Every set of same-l shells whose one-electron test fails is replaced by its primitives
    (--dhf-kinetic-balance auto, as the QTAIM engine does); 'uncontract' replaces every contracted set, 'off'
    keeps the basis (labelled as not variationally safe)."""
    policy = str(getattr(args, "dhf_kinetic_balance", "auto")).lower()
    if str(args.basis).strip().lower() in ("file", "from-file", "wavefunction"):
        return mol, None
    from catrina.engine import core as EC
    rep = EC._dhf_kinetic_balance_plan(mol, args)
    groups = {}
    for r in rep["rows"]:
        if r.get("status") in ("DECONTRACT", "FAIL_KEPT"):
            groups.setdefault((r["Z"], r["l"], r["status"]), [r, []])[1].append(r["label"])
    for r, labels in groups.values():
        log(f"4c kinetic balance {labels[0]}{' (+%d atoms)' % (len(labels) - 1) if len(labels) > 1 else ''} "
            f"l={r['l']}: contracted {r['E_contracted']:.4f}, contracted large + primitive small "
            f"{r['E_mixed']:.4f}, primitives {r['E_primitive']:.4f} Eh (bare nucleus) -> {r['status']}")
    summary = {"policy": policy, "tolerance": rep["tolerance"], "plan": rep["plan"],
               "nao_contracted": rep["nao_contracted"], "failing_sets": rep["n_failing_sets"]}
    if any(r.get("status") == "FAIL_KEPT" for r in rep["rows"]):
        log("WARNING: --dhf-kinetic-balance off keeps contracted sets that fail the kinetic-balance test: the 4c "
            "energy and the core density are not variationally safe (sensitivity study only)")
    if not rep["plan"]:
        summary["nao_4c"] = int(mol.nao_nr())
        return mol, summary
    from catrina import nuclear
    mol2 = mol.copy()
    mol2.basis = EC._dhf_kinetic_balance_basis(mol, rep["plan"])
    mol2.build(False, False)
    if not args.point_nucleus:
        ov = dict(m.mass_numbers or {})
        ov.update(_mass_numbers(args.nuclear_mass_numbers, list(m.symbols)) if args.nuclear_mass_numbers else {})
        nuclear.apply_to_mole(mol2, ov)
    summary["nao_4c"] = int(mol2.nao_nr())
    log(f"4c basis: {mol.nao_nr()} -> {mol2.nao_nr()} functions (shell sets replaced by their primitives for "
        f"kinetic balance: {rep['plan']}; --dhf-kinetic-balance off keeps the contracted basis)")
    return mol2, summary


def _file_basis_molecule(args, m, mass=None):
    """--basis file: the basis set (exponents, contractions, spherical or Cartesian functions) of the wave-function
    file given as the structure (WFX, WFN, Molden, fchk, gbw, ...), so the file's orbitals are reproduced exactly."""
    from catrina import wavefunction_io as W
    from catrina import nuclear
    if str(args.structure).startswith("smiles:") or not W.is_wavefunction_file(args.structure):
        raise SystemExit("--basis file needs a wave-function file (WFX, WFN, Molden, fchk, gbw, ...) as the structure")
    wf = W.wavefunction(args.structure)
    mol = wf.mol.copy()
    mol.charge = int(m.charge)
    mol.spin = int(m.spin)
    mol.verbose = 0
    if not args.point_nucleus:
        mol.nucmod = {mol.atom_symbol(i): "G" for i in range(mol.natm)}
    mol.build(False, False)
    nuc = None
    if not args.point_nucleus:
        ov = dict(m.mass_numbers or {})
        ov.update(mass or {})
        nuc = nuclear.apply_to_mole(mol, ov)
    args._file_wavefunction = wf
    bprov = {"source": f"basis of {Path(args.structure).name} ({wf.raw.program} {wf.raw.fmt})",
             "functions": int(mol.nao_nr()), "cartesian": bool(mol.cart),
             "primitive_shells": int(mol.nbas)}
    return mol, bprov, nuc


def _file_result(args, mol, log):
    """--no-scf: the orbitals of the wave-function file as the result (density analyses without an SCF)."""
    from catrina.scf_native import SCFResult
    wf = getattr(args, "_file_wavefunction", None)
    if wf is None:
        raise SystemExit("--no-scf needs --basis file and a wave-function file as the structure")
    unr = len(wf.C) == 2
    C = np.array(wf.C) if unr else np.asarray(wf.C[0])
    occ = np.array(wf.occ) if unr else np.asarray(wf.occ[0])
    ene = np.array([e if e is not None else np.zeros(len(o)) for e, o in zip(wf.energies, wf.occ)])
    ene = ene if unr else ene[0]
    if unr:
        dm = np.array([(c * o) @ c.T for c, o in zip(C, occ)])
    else:
        dm = (C * occ) @ C.T
    S = mol.intor("int1e_ovlp")
    ne = float(np.einsum("ij,ji->", dm.sum(0) if dm.ndim == 3 else dm, S))
    e_file = getattr(wf.raw, "energy", None)
    log(f"--no-scf: orbitals of {Path(args.structure).name} used as they are ({wf.raw.program} {wf.raw.fmt}, "
        f"{'unrestricted' if unr else 'restricted'}; {ne:.6f} electrons in the overlap metric"
        + (f"; file energy {e_file:.10f} Eh" if e_file is not None else "") + ")")
    return SCFResult(method=args.method, hamiltonian=args.hamiltonian, xc=args.xc, two_electron={"source": "file"},
                     converged=True, iterations=0, e_tot=float(e_file or 0.0), e_nuc=float(mol.energy_nuc()),
                     e_one=0.0, e_coul=0.0, e_exch=0.0, e_xc=0.0, mo_energy=ene, mo_coeff=C, mo_occ=occ, dm=dm,
                     history=[])


def _export_wavefunction(args, mol, r, outdir, stem, log):
    """--wfx: the SCF orbitals as AIMAll WFX and AIMPAC WFN files (AIMAll, Multiwfn, Critic2, NCIPLOT, ...)."""
    from catrina import wfn_fields as WF
    C, occ, e = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
    if C.ndim == 2 and C.shape[0] == 2 * mol.nao_nr() and np.iscomplexobj(C):
        title = f"CATRINA {args.method.upper()}/{args.basis} {args.hamiltonian} (2c, Anderson GKS components)"
        out = {"wfx": WF.write_wfx_2c(outdir / f"{stem}.wfx", mol, C, occ, e, r.e_tot, title)}
        log(f"wave function written: {outdir / (stem + '.wfx')} (two-component state in the Anderson GKS-component "
            f"convention: Re/Im of the alpha and beta components; {out['wfx']['primitives']} primitives)")
        return out
    if C.ndim == 3:
        C, occ, e = list(C), list(occ), list(e)
    else:
        C, occ, e = [C], [occ], [e]
    title = f"CATRINA {args.method.upper()}/{args.basis} {args.hamiltonian}"
    out = {}
    out["wfx"] = WF.write_wfx(outdir / f"{stem}.wfx", mol, C, occ, e, r.e_tot, title)
    try:
        out["wfn"] = WF.write_wfn(outdir / f"{stem}.wfn", mol, C, occ, e, r.e_tot, title)
    except ValueError as exc:
        out["wfn"] = {"skipped": str(exc)}
    log(f"wave function written: {outdir / (stem + '.wfx')} ({out['wfx']['primitives']} primitives)"
        + (f", {outdir / (stem + '.wfn')}" if "file" in out["wfn"] else f"; WFN skipped: {out['wfn']['skipped']}"))
    if args.hamiltonian != "nr":
        log("  (scalar-relativistic orbitals in the nonrelativistic WFX layout: densities are exact, picture-change "
            "effects on properties are not included)")
    return out


def _mass_numbers(spec, symbols):
    """--nuclear-mass-numbers: '18,2,2' (atom order) or 'O=18,H=2' (per element) -> {element: A}.  The finite
    nucleus is set per element, so atoms of one element share a mass number."""
    out = {}
    items = [x.strip() for x in str(spec).split(",") if x.strip()]
    if all("=" in x for x in items):
        for x in items:
            k, v = x.split("=", 1)
            k = k.strip()
            if k.isdigit():                                   # 1-based atom number = mass number
                k = symbols[int(k) - 1]
            out[k.capitalize()] = int(v)
    else:
        if len(items) != len(symbols):
            raise SystemExit(f"--nuclear-mass-numbers: {len(items)} values for {len(symbols)} atoms "
                             f"(give one per atom in order, or element=A)")
        for sym, v in zip(symbols, items):
            if sym in out and out[sym] != int(v):
                raise SystemExit(f"--nuclear-mass-numbers: two mass numbers for {sym} ({out[sym]}, {v}); the "
                                 f"finite nucleus is set per element")
            out[sym] = int(v)
    return out


def _guess(args, mol, log):
    """Starting density from the orbitals of another program's file, projected onto this basis."""
    src = args.guess_from
    if str(src).lower() == "none":
        return None
    from catrina import wavefunction_io as W
    from catrina import checkpoint as CK
    if str(src).lower() == "auto":
        if str(args.structure).lower().endswith(".cchk"):
            src = args.structure
        elif str(args.structure).startswith("smiles:") or not W.is_wavefunction_file(args.structure):
            return None
        else:
            src = args.structure
    if str(src).lower().endswith(".cchk"):
        if not Path(src).is_file():
            raise SystemExit(f"--guess-from: {src} not found")
        return CK.restart_density(src, mol, args.method, log=log)
    if args.method not in ("rhf", "uhf", "rks", "uks"):
        log(f"--guess-from: orbitals of {Path(src).name} not used for {args.method} (standard guess)")
        return None
    try:
        wf = W.wavefunction(src)
    except Exception as exc:
        log(f"--guess-from: {Path(src).name} gives no usable orbitals ({exc}); standard guess")
        return None
    from pyscf.scf import addons
    dms = [(c * np.asarray(o)) @ c.T for c, o in zip(wf.C, wf.occ)]
    if len(dms) == 1 and args.method in ("uhf", "uks"):
        dms = [dms[0] / 2, dms[0] / 2]
    elif len(dms) == 2 and args.method in ("rhf", "rks"):
        dms = [dms[0] + dms[1]]
    try:
        proj = [addons.project_dm_nr2nr(wf.mol, d, mol) for d in dms]
    except Exception as exc:
        log(f"--guess-from: projection failed ({exc}); standard guess")
        return None
    S = mol.intor("int1e_ovlp")
    ne = sum(float(np.einsum("ij,ji->", d, S)) for d in proj)
    log(f"starting orbitals: {wf.raw.program} {wf.raw.fmt} file {Path(src).name} ({wf.raw.kind}), density projected "
        f"onto this basis ({ne:.4f} of {mol.nelectron} electrons)")
    return proj[0] if args.method in ("rhf", "rks") else np.array(proj)


def conceptual_dft_globals(e_n, e_cation, e_anion):
    """Global conceptual-DFT descriptors from E(N), E(N-1), E(N+1) (Eh): see catrina.reactivity.global_descriptors
    (I, A, mu, chi, eta = I - A, softness, omega, dN_max, electrodonating and electroaccepting powers,
    nucleofugality, electrofugality)."""
    from catrina.reactivity import global_descriptors
    return global_descriptors(e_n, e_cation, e_anion)


def _fukui(args, mol, log):
    """Conceptual DFT with the same method and Hamiltonian (any of rhf ... dks): the N-1, N, N+1 states, the
    Fukui functions on a grid and as cubes, the global and local descriptors (catrina.reactivity). Restricted
    methods switch to their unrestricted variant for the odd-electron ions."""
    from catrina import electronic_state as es
    from catrina import reactivity as RX

    def run(m):
        meth = args.method
        if m.spin and meth in ("rhf", "rks"):
            meth = "u" + meth[1:]
        spec = {"method": meth, "xc": args.xc, "hamiltonian": "dc" if meth in ("dhf", "dks") else args.hamiltonian,
                "eri": args.eri}
        return es.run_state(m, spec, conv=args.conv, max_iter=args.max_iter, grid_level=args.grid_level,
                            cd_tau=args.cd_tau, auxbasis=args.auxbasis)
    outdir = Path(args.outdir) if args.outdir else Path(".")
    r = RX.analyse(mol, run, grid_level=args.grid_level, cubes=outdir)
    r.pop("_states", None)
    res = {"integrals": r["integrals"], "condensed_hirshfeld": r["condensed"], "picture_change": r["picture_change"],
           "global": r["global"], "local": r["local"], "energies": r["energies"],
           "fukui_potential": r.get("fukui_potential"),
           "multiplicities": r["multiplicities"],
           "local_softness": {k: r["local"][k] for k in ("s_plus", "s_minus", "s_zero") if k in r["local"]}}
    for k, v in r.get("cubes", {}).items():
        res[k + "_cube"] = v
    for line in RX.report_lines(r):
        log(line)
    return res


def _print_orbitals(args, mol, out, log):
    """Energy components, every orbital energy with its occupation, HOMO and LUMO, written live to the output."""
    from catrina import thermo as TH
    ev = 27.211386245988
    log("")
    log(f"SCF RESULT  E = {out.get('e_tot', float('nan')):.12f} Eh   converged: {out.get('converged')}   "
        f"cycles: {out.get('iterations')}")
    for k, lab in (("e_nuc", "nuclear repulsion"), ("e_one", "one-electron"), ("e_coul", "Coulomb"),
                   ("e_exch", "exchange (HF)"), ("e_xc", "exchange-correlation (DFT)"), ("s2", "<S**2>")):
        if out.get(k) is not None:
            log(f"  {lab:<28s}{out[k]:20.12f}")
    for k, v in (out.get("energy_terms") or {}).items():
        if isinstance(v, (int, float)):
            log(f"  {k:<28s}{v:20.12f}")
    moe = out.get("orbital_energies")
    if moe is None:
        moe = out.get("positive_energy_orbital_energies")
    if moe is None:
        return
    fr = TH.frontier(args.method, int(mol.nelectron), int(mol.spin), moe)
    if fr:
        out["frontier_orbitals"] = fr
    arr = np.asarray(moe, float)
    chans = [("alpha", arr[0]), ("beta", arr[1])] if arr.ndim == 2 and args.method in ("uhf", "uks") else [("", arr.ravel())]
    for lab, e in chans:
        e = np.sort(e)
        if args.method in ("dhf", "dks"):
            e = e[e > -137.035999 ** 2]
        if fr and lab:
            nocc = fr["nocc"][0 if lab == "alpha" else 1]
        elif fr:
            nocc = fr["nocc"]
        else:
            nocc = 0
        occ = 2.0 if args.method in ("rhf", "rks") else 1.0
        log(f"ORBITAL ENERGIES{' (' + lab + ')' if lab else ''}{' (positive-energy spinors)' if args.method in ('dhf', 'dks') else ''}")
        log("    NO    OCC          E(Eh)              E(eV)")
        for i, x in enumerate(e):
            tag = "  <- HOMO" if i == nocc - 1 else ("  <- LUMO" if i == nocc else "")
            o = occ if i < nocc else 0.0
            if args.method in ("rhf", "rks") and mol.nelectron % 2 and i == nocc - 1:
                o = 1.0
            log(f"  {i + 1:4d}  {o:6.4f} {x:18.10f} {x * ev:18.6f}{tag}")
    for ln in TH.frontier_lines(fr):
        log(ln)


def _full_level(args):
    """True when the energy is more than a plain vacuum SCF with the default nucleus (correlation, Fermi nucleus,
    QED potentials, environment, fields, frozen atoms): then derivatives use the energy of the complete step."""
    return bool(getattr(args, "correlation", None) or args.nucleus == "fermi" or args.uehling
                or getattr(args, "self_energy", None) or getattr(args, "wichmann_kroll", False)
                or getattr(args, "qed", False) or getattr(args, "freeze", "") or getattr(args, "pcm", "")
                or getattr(args, "fde", "") or getattr(args, "field", "") or getattr(args, "point_charges", "")
                or getattr(args, "interaction", "coulomb") != "coulomb" or getattr(args, "recoil", False))


def _geometry_full(args, mol, log):
    """Optimization / frequencies on the energy of the whole step (catrina.geomdriver)."""
    from catrina import geomdriver as GD
    from catrina.geometry import masses
    parser = build_parser()
    frozen = GD.parse_freeze(getattr(args, "freeze", ""), mol.natm)
    srf = GD.FullSurface(args, parser, log=log, frozen=frozen)
    iso = {int(k) - 1: int(v) for k, v in (t.split("=") for t in (args.isotopes or "").split(",") if t.strip())}
    mass = np.asarray(masses(mol, iso or None), float)
    level = ("correlated " + args.correlation.upper()) if getattr(args, "correlation", None) else "SCF"
    log(f"geometry: derivatives by central finite differences of the complete {level} energy "
        f"(step {srf.h:g} bohr; {len(srf.active)} active, {len(srf.frozen)} frozen Cartesian coordinates)")
    res = {"driver": "catrina.geomdriver (energy of the complete step)", "frozen_coordinates": frozen,
           "finite_difference_step_bohr": srf.h}
    x = mol.atom_coords()
    outdir, name = _outdir_name(args)
    A = 0.529177210903
    try:
        if mol.natm == 2 and not frozen:
            X, d = GD.diatomic(srf, x, mass, optimize=args.optimize, frequencies=args.frequencies)
            x = X
            if args.optimize:
                res["optimization"] = {"energy": d["energy"] if "energy" in d else d["history"][-1]["energy"],
                                       "converged": d["converged"], "iterations": len(d["history"]),
                                       "history": d["history"], "R_angstrom": d["R_angstrom"]}
                log(f"optimized bond length R = {d['R_angstrom']:.6f} A  (E = {res['optimization']['energy']:.10f} Eh,"
                    f" {len(d['history'])} steps, converged = {d['converged']})")
            if args.frequencies:
                res["frequencies_cm1"] = d["frequencies_cm1"]
                res["diatomic"] = {k: d[k] for k in ("force_constant_Eh_bohr2", "reduced_mass_u", "B_e_cm1",
                                                     "omega_e_x_e_cm1", "d3E_dR3", "d4E_dR4") if k in d}
                res["n_imaginary"] = d["n_imaginary"]
                w = d["frequencies_cm1"][0]
                log(f"harmonic wavenumber omega_e = {abs(w):.2f}{'i' if w < 0 else ''} cm-1   omega_e x_e = "
                    f"{d.get('omega_e_x_e_cm1', float('nan')):.3f} cm-1   B_e = {d.get('B_e_cm1', float('nan')):.5f} cm-1")
        else:
            if args.optimize:
                o = GD.optimize_active(srf, x)
                x = o["coords_bohr"]
                res["optimization"] = {k: v for k, v in o.items() if k != "coords_bohr"}
                log(f"optimized: E = {o['energy']:.10f} Eh in {o['iterations']} steps; converged = {o['converged']}")
            if args.frequencies:
                hh = GD.harmonic_active(srf, x, mass)
                res["frequencies_cm1"] = hh["frequencies_cm1"].tolist()
                res["modes_cartesian"] = hh["modes_cartesian"].tolist()
                res["n_imaginary"] = hh["n_imaginary"]
                res["partial_hessian"] = hh["partial"]
                log("harmonic frequencies (cm-1)" + (" of the active atoms (partial Hessian)" if hh["partial"] else "")
                    + ": " + ", ".join(f"{abs(f):.1f}{'i' if f < 0 else ''}" for f in hh["frequencies_cm1"]))
        if args.frequencies:
            ni = res.get("n_imaginary", 0)
            log(f"imaginary frequencies: {ni}" + ("  -> NOT a minimum (saddle point or wrong geometry)" if ni else
                                                    "  -> a minimum"))
        x = np.asarray(x).reshape(-1, 3)
        res["optimized_coords_bohr"] = x.tolist()
        res["coords_angstrom"] = (x * A).tolist()
        res["symbols"] = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
        res["masses_u"] = mass.tolist()
        if args.optimize:
            e_o = res["optimization"]["energy"]
            lines = [str(mol.natm), f"CATRINA {args.method} {level} optimized, E = {e_o:.10f} Eh"]
            lines += [f"{mol.atom_pure_symbol(i)} {x[i,0]*A:.8f} {x[i,1]*A:.8f} {x[i,2]*A:.8f}" for i in range(mol.natm)]
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / f"{name}_opt.xyz").write_text("\n".join(lines) + "\n")
            res["optimized_xyz"] = str(outdir / f"{name}_opt.xyz")
            log("optimized geometry (Angstrom):")
            for ln in lines[2:]:
                log("  " + ln)
    finally:
        res["energy_evaluations"] = srf.calls
        srf.cleanup()
    return res


def _pyscf_mf(args, mol, s, r):
    """A PySCF mean-field object carrying CATRINA's converged orbitals (for pyscf.prop modules)."""
    from pyscf import dft, scf as pscf
    ks = args.method in ("rks", "uks")
    unr = args.method in ("uhf", "uks")
    if ks:
        mf = (dft.UKS if unr else dft.RKS)(mol)
        mf.xc = args.xc
        mf.grids.level = args.grid_level
    else:
        mf = (pscf.UHF if unr else pscf.RHF)(mol)
    mf.verbose = 0
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
    mf.e_tot, mf.converged = float(r.e_tot), True
    return mf


class _KrylovPerVector:
    """PySCF's lib.krylov with several right-hand sides drops one that is zero or linearly dependent on the others
    and returns fewer rows: for a linear molecule the paramagnetic right-hand side along the axis is zero by
    symmetry, and whether round-off leaves it just above or below PySCF's threshold depends on the thread count
    (Miztli: 'cannot reshape array of size 336 into shape (3,28,6)' in the GIAO magnetizability of C2, CO, N2, P2).
    Inside this context each right-hand side is solved on its own, and a zero one gives a zero solution."""

    def __enter__(self):
        from pyscf import lib
        import pyscf.scf.cphf as cphf
        self._lib, self._cphf = lib, cphf
        self._orig = lib.krylov

        def krylov(aop, b, x0=None, **kw):
            b = np.asarray(b)
            if b.ndim == 1:
                return self._orig(aop, b, x0=x0, **kw)
            out = np.zeros_like(b)
            for i in range(b.shape[0]):
                if np.linalg.norm(b[i]) < 1e-14:
                    continue
                xi = self._orig(lambda v: aop(np.asarray(v).reshape(1, -1)).reshape(-1), b[i],
                                x0=None if x0 is None else np.asarray(x0)[i], **kw)
                out[i] = np.asarray(xi).reshape(-1)
            return out
        lib.krylov = krylov
        cphf.lib.krylov = krylov
        return self

    def __exit__(self, *a):
        self._lib.krylov = self._orig
        self._cphf.lib.krylov = self._orig
        return False


def _magnetic(args, mol, ctx, log):
    """NICS at points and on planes (induced magnetic field), magnetizability, spin-spin couplings and
    nonrelativistic hyperfine tensors."""
    with _KrylovPerVector():
        return _magnetic_body(args, mol, ctx, log)


def _magnetic_body(args, mol, ctx, log):
    import warnings
    warnings.filterwarnings("ignore", message=r"Module .* (under testing|not fully tested)")
    from catrina import nmr
    from catrina.currents import BOHR_A
    s, r = ctx["scf"], ctx["result"]
    out = {}
    if args.nics:
        pts = nmr.nics_points(mol, args.nics)
        T = nmr.shielding(s, r, points=[p for _, p, _ in pts])
        rows = []
        for (lab, pnt, nrm), t in zip(pts, T):
            row = {"label": lab, "point_angstrom": (pnt * BOHR_A).tolist(), "NICS_iso_ppm": float(-np.trace(t) / 3),
                   "shielding_tensor_ppm": t.tolist()}
            if nrm is not None:
                row["NICS_zz_ppm"] = float(-nrm @ t @ nrm)
            rows.append(row)
            log(f"NICS {lab}: iso {row['NICS_iso_ppm']:+.3f} ppm" + (f", zz {row['NICS_zz_ppm']:+.3f} ppm"
                                                                     if "NICS_zz_ppm" in row else ""))
        out["nics"] = rows
    if args.nics_plane:
        from catrina import currents as CU, planeio, fieldops
        o, e1, e2, n = CU.plane_frame(mol, args.nics_plane)
        o = o + args.nics_height / BOHR_A * n
        half, npts = args.nics_size / BOHR_A, int(args.nics_points)
        g = np.linspace(-half, half, npts)
        S_, T_ = np.meshgrid(g, g, indexing="xy")
        P = o[None, :] + S_.reshape(-1)[:, None] * e1 + T_.reshape(-1)[:, None] * e2
        log(f"NICS plane: {npts} x {npts} points, {2 * args.nics_size:g} A wide, {args.nics_height:g} A from the plane")
        sig = nmr.shielding(s, r, points=list(P))
        iso = (-np.einsum("pii->p", sig) / 3).reshape(S_.shape)
        zz = (-np.einsum("i,pij,j->p", n, sig, n, optimize=True)).reshape(S_.shape)
        pm = {"definition": f"NICS (induced magnetic field for B along the normal), {args.nics_height:g} A",
              "spec": args.nics_plane, "origin_bohr": o.tolist(), "u": e1.tolist(), "v": e2.tolist(),
              "normal": n.tolist(), "x_bohr": g.tolist(), "y_bohr": g.tolist(),
              "grids": {"NICS_iso": iso, "NICS_zz": zz, "B_ind_z": zz},
              "units": {"NICS_iso": "ppm", "NICS_zz": "ppm", "B_ind_z": "ppm of B_ext"}, "annotations": {}}
        od, nm_ = _outdir_name(args)
        stem = od / f"{nm_}_{args.method}_nics"
        X = mol.atom_coords()
        atoms3 = [(mol.atom_pure_symbol(i), tuple(X[i])) for i in range(mol.natm)]
        planeio.save_npz(pm, f"{stem}.cplane.npz", molecule=nm_, atoms=[[a_, list(x)] for a_, x in atoms3])
        planeio.save_csv(pm, f"{stem}.csv")
        fieldops.save_plane_vtk(pm, f"{stem}.vtk", atoms=atoms3)
        out["nics_plane"] = {"file": f"{stem}.cplane.npz", "csv": f"{stem}.csv", "vtk": f"{stem}.vtk",
                             "NICS_zz_min_ppm": float(zz.min()), "NICS_zz_max_ppm": float(zz.max())}
        log(f"NICS_zz on the plane: {zz.min():+.2f} to {zz.max():+.2f} ppm -> {stem}.cplane.npz/.vtk/.csv")
    if args.magnetizability:
        from pyscf.prop import magnetizability
        if args.method not in ("rhf", "rks") or args.hamiltonian != "nr":
            raise SystemExit("--magnetizability: nonrelativistic rhf/rks states (PySCF's GIAO magnetizability)")
        mf = _pyscf_mf(args, mol, s, r)
        chi = np.asarray((magnetizability.RHF if args.method == "rhf" else magnetizability.RKS)(mf).kernel())
        out["magnetizability_au"] = {"tensor": chi.tolist(), "isotropic": float(np.trace(chi) / 3),
                                     "units": "au (e^2 a0^2 / m_e); 1 au = 78.9104e-30 J/T^2", "gauge": "GIAO"}
        log(f"magnetizability (GIAO): isotropic {np.trace(chi) / 3:.6f} au = {np.trace(chi) / 3 * 78.9104:.4f}e-30 J/T^2")
    if args.ssc:
        from pyscf.prop import ssc
        if args.method not in ("rhf", "uhf") or args.hamiltonian != "nr":
            raise SystemExit("--ssc: nonrelativistic rhf/uhf states (PySCF: FC, SD, PSO, DSO terms)")
        mf = _pyscf_mf(args, mol, s, r)
        obj = (ssc.RHF if args.method == "rhf" else ssc.UHF)(mf)
        pairs = None
        if args.ssc not in ("all", "1"):
            ij = [int(x) - 1 for x in args.ssc.split(",")]
            pairs = list(zip(ij[::2], ij[1::2]))
            obj.nuc_pair = pairs
        obj.with_fc = True
        obj.with_fcsd = True
        e11 = np.asarray(obj.kernel())
        from pyscf.data import nist
        from pyscf.data.gyro import get_nuc_g_factor
        unit = nist.HARTREE2J / nist.PLANCK * (.5 * nist.E_MASS / nist.PROTON_MASS) ** 2   # au -> Hz (K)
        gyro = []
        for i in range(mol.natm):     # most abundant magnetic isotope (e.g. 17O, 13C)
            try:
                gyro.append(float(get_nuc_g_factor(mol.atom_pure_symbol(i))))
            except Exception:
                gyro.append(0.0)
        pairs = obj.nuc_pair
        rows = []
        for (i, j), t in zip(pairs, e11):
            Jt = unit * gyro[i] * gyro[j] * t
            iso = float(np.trace(Jt) / 3)
            rows.append({"pair": f"{mol.atom_pure_symbol(i)}{i + 1}-{mol.atom_pure_symbol(j)}{j + 1}",
                         "J_iso_Hz": iso, "K_iso_au": float(np.trace(t) / 3), "tensor_Hz": Jt.tolist(),
                         "g_factors": [float(gyro[i]), float(gyro[j])]})
            log(f"spin-spin coupling J({rows[-1]['pair']}) = {iso:.3f} Hz  (FC+SD+PSO+DSO)")
        out["spin_spin_couplings"] = {"pairs": rows, "note": "isotopes of PySCF's nuclear g-factors (most "
                                      "abundant magnetic isotope)"}
    if getattr(args, "pnmr", "") and args.method in ("uhf", "uks"):
        out["pnmr"] = _pnmr_nonrel(args, mol, s, r, log)
    if args.hyperfine and args.method in ("uhf", "uks"):
        from pyscf.prop import hfc
        if args.hamiltonian != "nr":
            raise SystemExit("--hyperfine with uhf/uks: nonrelativistic (four-component: --method dhf)")
        mf = _pyscf_mf(args, mol, s, r)
        A = np.asarray((hfc.uhf.HFC if args.method == "uhf" else hfc.uks.HFC)(mf).kernel())
        atoms = [int(x) - 1 for x in args.hyperfine.split(",")]
        out["hyperfine_nr"] = {}
        for a_ in atoms:
            t = A[a_]
            w = np.linalg.eigvalsh(0.5 * (t + t.T))
            out["hyperfine_nr"][f"{mol.atom_pure_symbol(a_)}{a_ + 1}"] = {
                "A_MHz": t.tolist(), "principal_MHz": w.tolist(), "isotropic_MHz": float(np.trace(t) / 3)}
            log(f"hyperfine {mol.atom_pure_symbol(a_)}{a_ + 1} (UHF/UKS): A_iso = {np.trace(t) / 3:.3f} MHz, "
                f"principal " + ", ".join(f"{x:.3f}" for x in w) + " MHz")
    return out


def _pnmr_nonrel(args, mol, s, r, log):
    """Paramagnetic NMR shielding of a UHF/UKS state: orbital GIAO shielding (catrina.nmr), g tensor (PySCF
    gtensor with CATRINA's n_alpha != n_beta fix), hyperfine A (PySCF hfc: FC + SD + PSO) and, for S >= 1, the
    spin-spin ZFS D (PySCF zfs), all from the same determinant; combined by catrina.pnmr."""
    import warnings
    from catrina import nmr as NM, pnmr as PN
    from catrina.pyscf_fixes import uhf_nmr_response
    from pyscf.prop import gtensor, hfc
    from pyscf.data.gyro import get_nuc_g_factor
    if args.hamiltonian != "nr":
        raise SystemExit("--pnmr with uhf/uks: nonrelativistic (four-component: --method dhf)")
    mf = _pyscf_mf(args, mol, s, r)
    atoms = [int(x) - 1 for x in args.pnmr.split(",")]
    S = mol.spin / 2
    T = float(args.pnmr_temperature)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with uhf_nmr_response():
            go = (gtensor.uhf.GTensor if args.method == "uhf" else gtensor.uks.GTensor)(mf)
            go.verbose = 0
            g = np.asarray(go.kernel())
        ho = (hfc.uhf.HFC if args.method == "uhf" else hfc.uks.HFC)(mf)
        ho.verbose = 0
        A = np.asarray(ho.kernel())
        D = None
        if S >= 1:
            from pyscf.prop import zfs
            D = np.asarray(zfs.uhf.ZeroFieldSplitting(mf).kernel()) * 29979.2458    # cm-1 -> MHz
    sig_orb = NM._shielding_open_shell(s, r, nuclei=atoms)
    rows = {}
    for k, a_ in enumerate(atoms):
        gn = get_nuc_g_factor(mol.atom_symbol(a_))
        res = PN.shielding(g, A[a_] / gn, 1.0, T, S, D, sigma_orb_ppm=sig_orb[k])
        lab = f"{mol.atom_pure_symbol(a_)}{a_ + 1}"
        rows[lab] = {"sigma_orb_iso_ppm": float(np.trace(sig_orb[k]) / 3),
                     "sigma_para_iso_ppm": res["isotropic_para_ppm"], "contact_ppm": res["contact_ppm"],
                     "pseudocontact_ppm": res["pseudocontact_ppm"], "sigma_total_iso_ppm": res["isotropic_total_ppm"],
                     "sigma_para_ppm": res["sigma_para_ppm"].tolist(), "A_MHz": A[a_].tolist(), "g_nuclear": gn}
        log(f"pNMR {lab} ({T:g} K): sigma = {res['isotropic_total_ppm']:.2f} ppm = orbital "
            f"{rows[lab]['sigma_orb_iso_ppm']:.2f} + contact {res['contact_ppm']:.2f} + pseudocontact "
            f"{res['pseudocontact_ppm']:.2f}")
    return {"temperature_K": T, "spin": S, "g": g.tolist(), "zfs_D_MHz": None if D is None else D.tolist(),
            "nuclei": rows, "note": "sigma = sigma_orb - (mu_B / g_N mu_N) g Z A (Van den Heuvel & Soncini 2013; "
            "Vaara et al. 2015), g, A, D and sigma_orb from the same UHF/UKS state; ZFS spin-spin part only"}


def _current_density(args, mol, ctx, log):
    from catrina import currents as CU
    from catrina import planeio, fieldops
    s, r = ctx.get("scf"), ctx.get("result")
    rel = getattr(args, "current_relativistic", False)
    four_c = ctx.get("dirac") is not None
    if (s is None or r is None) and not four_c:
        raise SystemExit("--current-density needs an SCF state of catrina-scf")
    if four_c:
        from catrina import nmr4c
        J = nmr4c.dirac_current(mol, ctx["dirac"])
    elif rel or args.hamiltonian != "nr" or getattr(s, "kind", "") not in ("r", "u"):
        from catrina import currents_rel
        J = currents_rel.current_density(s, r, args, log)        # refuses clearly what it cannot do
    else:
        J = CU.CurrentDensity(s, r)
    X = mol.atom_coords()
    origin, e1, e2, normal = CU.plane_frame(mol, getattr(args, "current_plane", "") or "")
    field = normal
    if args.current_field:
        field = np.array([float(t) for t in args.current_field.split(",")])
        field /= np.linalg.norm(field)
    log(f"induced current density ({getattr(J, 'label', 'GIAO, nonrelativistic')}): field along "
        f"({field[0]:+.4f}, {field[1]:+.4f}, {field[2]:+.4f}); plane origin {np.round(origin * CU.BOHR_A, 4).tolist()} A, "
        f"normal {np.round(normal, 4).tolist()}")
    lab = getattr(J, "label", "GIAO, nonrelativistic")
    res = {"field_direction": field.tolist(), "gauge": "GIAO", "units": "au current density per au field",
           "hamiltonian": "Dirac-Coulomb (4c)" if four_c else args.hamiltonian,
           "xc": getattr(args, "xc", None) if four_c and args.method == "dks" else None,
           "reference": args.method if four_c else getattr(s, "kind", ""),
           "model": lab,
           "scope": ("first-order current induced by a static, uniform magnetic field (omega = 0; not J(omega)); "
                     "closed- or open-shell one-determinant reference; "
                     + ("four-component: j = c psi^+ alpha psi from the RMB/GIAO first-order spinors (positive- and "
                        "negative-energy response), spin-orbit coupling to all orders; Biot-Savart of it equals "
                        "the 4c shielding tensor" if four_c else
                        "nonrelativistic: no spin-orbit coupling, no relativistic magnetic operators"
                        if args.hamiltonian == "nr" else
                        "scalar-relativistic orbitals and London term of the scalar-relativistic one-electron "
                        "operator; the paramagnetic/diamagnetic current operators are nonrelativistic (no "
                        "picture-change transformation of the magnetic operators, no spin-orbit coupling)"))}
    od, nm_ = _outdir_name(args)
    stem = od / f"{nm_}_{args.method}"
    half = getattr(args, "current_size", None) or float(np.abs((X - origin) @ np.vstack([e1, e2]).T).max()) + 4.0
    npts = getattr(args, "current_points", None) or 91
    pm = CU.plane_map(J, origin, e1, e2, normal, field, half=half, n=npts, height=args.current_height,
                      definition=f"current density, {args.current_height:g} bohr from the plane "
                                 f"{getattr(args, 'current_plane', '') or 'of the molecule'}")
    atoms3 = [(mol.atom_pure_symbol(i), tuple(X[i])) for i in range(mol.natm)]
    planeio.save_npz({**pm, "grids": pm["grids"]}, f"{stem}_current.cplane.npz", molecule=nm_,
                     atoms=[[a, list(x)] for a, x in atoms3])
    planeio.save_csv(pm, f"{stem}_current.csv")
    fieldops.save_plane_vtk(pm, f"{stem}_current.vtk", vectors=("J_u", "J_v", "J_n"), atoms=atoms3)
    fld = {"s_bohr": np.asarray(pm["x_bohr"]), "j1": pm["grids"]["J_u"], "j2": pm["grids"]["J_v"],
           "jn": pm["grids"]["J_n"]}
    o0 = np.asarray(pm["origin_bohr"])
    atoms2d = [(mol.atom_pure_symbol(i), float((X[i] - o0) @ e1) * CU.BOHR_A, float((X[i] - o0) @ e2) * CU.BOHR_A)
               for i in range(mol.natm)]
    CU.draw_current(fld, atoms2d, f"{stem}_current.png",
                    title=f"induced current density, {args.current_height:g} bohr from the plane")
    res.update({"plane_file": f"{stem}_current.cplane.npz", "plane_csv": f"{stem}_current.csv",
                "plane_vtk": f"{stem}_current.vtk", "map_png": f"{stem}_current.png",
                "flux_through_plane_nA_T": fieldops.integrate_plane(pm, "J_n") * CU.CURRENT_AU_TO_NA_PER_T})
    if not getattr(args, "no_current_animation", False):
        try:
            CU.animate_current(fld, atoms2d, f"{stem}_current_flow.gif")
            res["animation"] = f"{stem}_current_flow.gif"
            if Path(f"{stem}_current_flow.mp4").exists():
                res["animation_mp4"] = f"{stem}_current_flow.mp4"
        except Exception as exc:
            log(f"(current animation not written: {exc})")
    film = getattr(args, "current_film", False)
    blender = str(getattr(args, "render", "matplotlib")).lower() == "blender"
    Jg = None
    if getattr(args, "current_cube", None) or film or blender:
        sp_ = float(args.current_cube) if getattr(args, "current_cube", None) else 0.25
        org, axes, Jg = CU.cube_field(J, mol, field, spacing=sp_)
        if getattr(args, "current_cube", None):
            res["cube_files"] = fieldops.save_vector_cube(f"{stem}_current", org, axes, Jg, atoms3,
                                                          title="induced current density (unit field)")
            log(f"current density on a 3D grid {Jg.shape[:3]}: " + ", ".join(Path(f).name for f in res["cube_files"]))
    if Jg is not None and (film or blender):
        try:
            res["blender"] = _current_blender(args, mol, s, r, J, org, axes, Jg, field, stem, film, log)
        except Exception as exc:
            log(f"current density: Blender images not made ({type(exc).__name__}: {exc})")
            res["blender"] = {"error": f"{type(exc).__name__}: {exc}"}
    rings = []
    for spec in [p_ for p_ in (args.ring_current or "").split(";") if p_.strip()]:
        bond, _, ring = spec.partition("@")
        i, j = (int(t) - 1 for t in bond.split(","))
        ring_atoms = [int(t) - 1 for t in ring.split(",") if t.strip()] if ring else list(range(mol.natm))
        cen = X[ring_atoms].mean(axis=0)
        rc = CU.ring_current(J, cen, 0.5 * (X[i] + X[j]), field)
        rc["bond"] = f"{mol.atom_pure_symbol(i)}{i + 1}-{mol.atom_pure_symbol(j)}{j + 1}"
        rc["ring_centre_atoms"] = [a + 1 for a in ring_atoms]
        rings.append(rc)
        log(f"ring current through the bond {rc['bond']}: {rc['total_nA_T']:+.3f} nA/T  (diatropic "
            f"{rc['diatropic_nA_T']:+.3f}, paratropic {rc['paratropic_nA_T']:+.3f}; positive = diatropic = aromatic)")
    if rings:
        res["ring_currents"] = rings
    return res


def _write_correlated_nos(args, mol, ctx, out, log):
    """The correlated wave function of the step as natural orbitals: <name>_<method>_<CORR>_natorb.wfx (AIMAll,
    Multiwfn, Critic2: QTAIM of the correlated density) and .molden (every orbital, occupations 0..2)."""
    from catrina import wfn_fields as WF
    nos = ctx["correlated_natural_orbitals"]
    od, nm_ = _outdir_name(args)
    tag = str(nos.get("method", "corr")).replace("(", "").replace(")", "").lower()
    stem = od / f"{nm_}_{args.method}_{tag}_natorb"
    e = (out.get("correlation") or {}).get("e_total", out.get("e_tot", 0.0)) or 0.0
    title = f"CATRINA {tag.upper()} natural orbitals on {args.method.upper()}/{args.basis} {args.hamiltonian}"
    files = {}
    kind = nos.get("kind")
    if kind == "spatial":
        C, n = [np.asarray(nos["coeff"])], [np.asarray(nos["occ"], float)]
    elif kind == "unrestricted":
        C, n = [np.asarray(x) for x in nos["coeff"]], [np.asarray(x, float) for x in nos["occ"]]
    elif kind == "spin":
        C2, n2 = np.asarray(nos["coeff"], complex), np.asarray(nos["occ"], float)
        files["wfx"] = str(stem) + ".wfx"
        WF.write_wfx_2c(files["wfx"], mol, C2, n2, np.zeros(len(n2)), float(e), title + " (natural spinors)")
        log(f"correlated wave function: {files['wfx']} (natural spinors, Anderson GKS components)")
        return files
    else:
        return {}
    files["wfx"] = str(stem) + ".wfx"
    WF.write_wfx(files["wfx"], mol, C, n, [np.zeros(len(x)) for x in n], float(e), title)
    from pyscf.tools import molden
    files["molden"] = str(stem) + ".molden"
    with open(files["molden"], "w") as fh:
        molden.header(mol, fh)
        if len(C) == 2:
            molden.orbital_coeff(mol, fh, C[0], ene=np.zeros(len(n[0])), occ=n[0], spin="Alpha")
            molden.orbital_coeff(mol, fh, C[1], ene=np.zeros(len(n[1])), occ=n[1], spin="Beta")
        else:
            molden.orbital_coeff(mol, fh, C[0], ene=np.zeros(len(n[0])), occ=n[0])
    log(f"correlated wave function: {files['wfx']} and {Path(files['molden']).name} ({tag.upper()} natural "
        f"orbitals, {float(sum(x.sum() for x in n)):.4f} electrons)")
    return files


CONVERGENCE_STATES = ("converged_strict", "numerical_floor_accepted", "stalled_accepted", "not_converged")


def convergence_record(out, conv, conv_grad, relaxed=None):
    """What 'converged' means for this SCF, for the JSON: the state (converged_strict: both criteria met;
    numerical_floor_accepted: energy and density fixed, gradient at the floor of a nearly dependent basis;
    stalled_accepted: 4c energy converged for 10 iterations, gradient stalled below 100 x its criterion;
    not_converged), the criteria asked for and the values reached at the last iteration."""
    h = out.get("history") or []
    last = h[-1] if h else {}
    de = last.get("dE")
    g = last.get("max_gradient")
    if not out.get("converged"):
        state = "not_converged"
    elif relaxed:
        state = relaxed
    else:
        state = "converged_strict"
    rec = {"state": state, "requested": {"energy_change_Eh": conv, "max_gradient": conv_grad},
           "reached": {"energy_change_Eh": None if de is None else abs(float(de)),
                       "max_gradient": None if g is None else float(g)},
           "iterations": out.get("iterations", len(h))}
    if state in ("numerical_floor_accepted", "stalled_accepted"):
        rec["note"] = ("accepted below the strict gradient criterion; CATRINA_SCF_STRICT=1 iterates to max_iter "
                       "instead (4c), and the JSON keeps this state for every property computed from it")
    return rec


def _current_blender(args, mol, s, r, J, org, axes, Jg, field, stem, film, log):
    """4K still and Full-HD film of the induced current density, rendered by Blender (catrina.render)."""
    from catrina import render as RND
    from catrina.render import scenes as RS
    if RND.find_blender() is None:
        log("current density: --current-film/--render blender asked, but Blender was not found (catrina-render "
            "check); no 3D images of the current")
        return {"error": "Blender not found"}
    atoms = [(mol.atom_pure_symbol(i), mol.atom_coord(i)) for i in range(mol.natm)]
    rho = None                                       # (a density envelope hides the streamlines: not drawn)
    lines = RS.streamlines(org, axes, Jg, field, atoms)
    nd = sum(l["tropicity"] == 1 for l in lines)
    log(f"current density in 3D: {len(lines)} streamlines ({nd} diatropic, {len(lines) - nd} paratropic) on a "
        f"{'x'.join(map(str, Jg.shape[:3]))} grid")
    cap = (f"Induced current density   {args.method.upper()}/{getattr(args, 'basis', '')} {args.hamiltonian}   "
           f"B along ({field[0]:+.2f}, {field[1]:+.2f}, {field[2]:+.2f})\n"
           "blue: diatropic   red: paratropic   (CATRINA, rendered with ALEBRIJE/Blender)")
    if not film:
        out = RS.current_film(str(stem), org, axes, Jg, field, atoms, rho=rho, frames=0, lines=lines, log=log,
                              still_resolution=getattr(args, "render_resolution", "4k"), caption=cap, film_off=True)
    else:
        out = RS.current_film(str(stem), org, axes, Jg, field, atoms, rho=rho, lines=lines, log=log,
                              frames=int(getattr(args, "current_film_frames", 144)),
                              resolution=getattr(args, "current_film_resolution", "fhd"),
                              still_resolution=getattr(args, "render_resolution", "4k"),
                              still_samples=getattr(args, "render_samples", None), caption=cap)
    if out.get("still") and not getattr(args, "render_no_caption", False):
        RND.caption_png(out["still"], cap)
    if out.get("film"):
        out["film_note"] = ("the film shows the static (omega = 0) induced current: beads move along fixed "
                            "streamlines at a speed that follows |J| and the camera turns; it is not a time "
                            "evolution of the current")
    return out


def _geometry(args, mol, log):
    if _full_level(args) or mol.natm == 2:
        return _geometry_full(args, mol, log)
    from catrina.geometry import Surface, optimize, harmonic
    meth = args.method
    spec = {"method": meth, "xc": args.xc, "hamiltonian": "dc" if meth in ("dhf", "dks") else args.hamiltonian,
            "eri": args.eri}
    srf = Surface(mol, spec, log=log)
    x = mol.atom_coords()
    res = {}
    if args.optimize:
        from catrina import checkpoint as CK
        outdir0, name0 = _outdir_name(args)
        ck = outdir0 / f"{name0}_{args.method}.cchk"

        def keep(xb, e, g, k):
            CK.write(ck, mol, method=args.method, xc=args.xc, hamiltonian=args.hamiltonian, basis_spec=args.basis,
                     e_tot=e, converged=False, coords_bohr=xb,
                     info={"optimization_in_progress": True, "step": k, "max_gradient": float(np.abs(g).max())})
        o = optimize(srf, x, on_step=keep)
        x = o["coords_bohr"]
        res["optimization"] = {k: v for k, v in o.items() if k != "coords_bohr"}
        res["optimized_coords_bohr"] = x.tolist()
        outdir = Path(args.outdir) if args.outdir else Path(".")
        name = "smiles" if args.structure.startswith("smiles:") else Path(args.structure).stem
        A = 0.529177210903
        lines = [str(mol.natm), f"CATRINA {meth} optimized, E = {o['energy']:.10f} Eh"]
        lines += [f"{mol.atom_pure_symbol(i)} {x[i,0]*A:.8f} {x[i,1]*A:.8f} {x[i,2]*A:.8f}" for i in range(mol.natm)]
        (outdir / f"{name}_opt.xyz").write_text("\n".join(lines) + "\n")
        res["optimized_xyz"] = str(outdir / f"{name}_opt.xyz")
        log(f"optimized: E = {o['energy']:.10f} Eh in {o['iterations']} steps; converged = {o['converged']}")
        log("optimized geometry (Angstrom):")
        for ln in lines[2:]:
            log("  " + ln)
    e_here = res.get("optimization", {}).get("energy")
    try:
        # SCF at the final geometry: orbital energies, HOMO/LUMO (as ORCA prints them after an optimization)
        from catrina import thermo as TH
        e_fin, st_fin, _m = srf.energy(x, want_state=True)
        e_here = float(e_fin)
        if st_fin.mo_energy is not None:
            moe = np.asarray(st_fin.mo_energy)
            res["final_orbital_energies"] = moe.tolist()
            fr = TH.frontier(args.method, int(mol.nelectron), int(mol.spin), moe)
            if fr:
                res["frontier_orbitals"] = fr
                log(f"orbitals at the {'optimized' if args.optimize else 'final'} geometry (E = {e_fin:.12f} Eh):")
                for ln in TH.frontier_lines(fr):
                    log(ln)
    except Exception as exc:
        log(f"(orbital energies at the final geometry not available: {exc})")
    if args.frequencies:
        iso = {int(k) - 1: int(v) for k, v in (t.split("=") for t in args.isotopes.split(",") if t.strip())}
        h = harmonic(srf, x, mass_numbers=iso or None)
        res["derivatives"] = (f"Hessian by central differences of analytic gradients ({srf.analytic_used} gradients, "
                              f"{srf.calls} SCFs)" if srf.analytic_used else
                              f"Hessian by central differences of finite-difference gradients ({srf.calls} SCFs, "
                              f"each started from the density of the previous geometry)")
        log(res["derivatives"])
        res["masses_u"] = h["masses_u"]
        res["frequencies_cm1"] = h["frequencies_cm1"].tolist()
        mw = np.repeat(np.asarray(h["masses_u"]), 3)
        res["modes_cartesian"] = (np.asarray(h["modes_mass_weighted"]) / np.sqrt(mw)[:, None]).tolist()
        res["coords_angstrom"] = (np.asarray(x).reshape(-1, 3) * 0.529177210903).tolist()
        res["symbols"] = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
        if args.raman:
            if args.method not in ("rhf", "rks"):
                raise SystemExit("--raman: analytic polarizabilities need a closed-shell rhf/rks state (any "
                                 "spin-free Hamiltonian)")
            if args.hamiltonian != "nr":
                log("Raman: polarizabilities with the scalar-relativistic Hamiltonian; the dipole operator without "
                    "picture change (a small effect on valence polarizabilities)")
            from catrina.properties import polarizability_response, raman_activities
            from catrina.scf_native import NativeSCF

            def afn(m):
                sc = NativeSCF(m, args.method, args.hamiltonian, args.xc, args.eri)
                return polarizability_response(sc, sc.kernel())
            res["raman_activities_A4_amu"] = raman_activities(mol, None, x, h["modes_mass_weighted"], h["masses_u"],
                                                              alpha_fn=afn).tolist()
        res["ir_intensities_km_mol"] = h["ir_intensities_km_mol"].tolist()
        log("harmonic frequencies (cm-1): " + ", ".join(f"{f:.1f}" for f in h["frequencies_cm1"]))
        log("")
        log("  mode   frequency (cm-1)   IR intensity (km/mol)")
        for k_, (f_, i_) in enumerate(zip(h["frequencies_cm1"], h["ir_intensities_km_mol"])):
            log(f"  {k_ + 1:4d} {f_:16.2f}{'i' if f_ < 0 else ' '} {i_:20.4f}")
        try:
            from catrina import thermo as TH
            from catrina.structure_tools import analyse
            syms = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
            pg = analyse(syms, np.asarray(x).reshape(-1, 3), mol.charge, mol.spin + 1).get("point_group", "C1")
            if e_here is None:
                e_here = srf.energy(x)
            tt = TH.thermochemistry(h["frequencies_cm1"], h["masses_u"], x, e_here, multiplicity=mol.spin + 1,
                                    point_group=pg, temperature=args.thermo_temperature, pressure_atm=args.pressure,
                                    symmetry=args.symmetry_number)
            res["thermochemistry"] = tt
            for ln in TH.report_lines(tt):
                log(ln)
        except Exception as exc:
            log(f"(thermochemistry not available: {exc})")
    res["energy_evaluations"] = srf.calls
    return res


def _excited(args, s, r, log):
    from catrina.tddft import LinearResponse, spectrum, EV
    kind = ("CIS" if args.tda else "TDHF") if not s.dft else ("TDA" if args.tda else "TDDFT")
    if s.kind == "r" and (args.hamiltonian == "nr" or args.triplets):
        # closed shell: spin-adapted singlets or triplets; scalar-relativistic (spin-free) Hamiltonians too
        # (their triplets have no oscillator strength, so the dipole needs no picture change)
        lr = LinearResponse(s, r, singlet=not args.triplets, tda=args.tda)
        w, f = lr.kernel(args.excited)
        res = {"method": f"{kind} ({'triplet' if args.triplets else 'singlet'})", "transition_dipoles_au": lr.tdm.T.tolist()}
    else:
        # open-shell (UHF/UKS, spin-conserving), generalized (GHF) and two-component X2C references: matrix-free
        # spin-orbital solver; transition dipoles with the picture-changed operator
        if args.triplets:
            raise SystemExit("--triplets: only for closed-shell rhf/rks references (with any spin-free Hamiltonian); "
                             "uhf/ghf/gks and spin-orbit references give every state at once")
        from catrina.response import MatrixFreeResponse
        lr = MatrixFreeResponse(s, r, tda=args.tda)
        if lr.note:
            log(lr.note)
        w, f = lr.kernel(args.excited, log=log)
        keep = w > 1e-4
        if not keep.all():
            log(f"{int((~keep).sum())} root(s) below 1e-4 Eh dropped (rotations within a degenerate open-shell ground "
                f"state, e.g. the pi components of a 2Pi state)")
            w, f = w[keep], f[keep]
        res = {"method": f"{kind} ({s.kind}-reference, spin-orbital, matrix-free)", "converged": lr.converged}
        if not lr.converged:
            log(f"WARNING: the {kind} Davidson solver did not converge every root (residual tolerance 1e-6); the "
                f"energies are flagged converged = false in the JSON")
    res.update({"energies_hartree": w.tolist(), "energies_ev": (w * EV).tolist(),
                "wavelengths_nm": (1239.8419843320026 / (w * EV)).tolist(), "oscillator_strengths": f.tolist()})
    for k, (e, ff) in enumerate(zip(w * EV, f), 1):
        log(f"excited state {k}: {e:.4f} eV ({1239.8419843320026 / e:.1f} nm)  f = {ff:.5f}")
    if not args.triplets:
        outdir = Path(args.outdir) if args.outdir else Path(".")
        name = "smiles" if args.structure.startswith("smiles:") else Path(args.structure).stem
        x, eps = spectrum(w * EV, f, args.fwhm)
        csv = outdir / f"{name}_uvvis.csv"
        csv.write_text("energy_eV,wavelength_nm,epsilon_L_mol-1_cm-1\n" +
                       "\n".join(f"{a:.5f},{1239.8419843320026 / a if a > 0 else 0:.3f},{b:.6g}" for a, b in zip(x, eps)))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.plot(x, eps, color="#1f4e79", lw=1.6)
            ax2 = ax.twinx()
            ax2.vlines(w * EV, 0, f, color="#c0392b", lw=1.2)
            ax.set_xlabel("Excitation energy (eV)"); ax.set_ylabel(r"$\varepsilon$ (L mol$^{-1}$ cm$^{-1}$)")
            ax2.set_ylabel("Oscillator strength"); ax2.set_ylim(bottom=0); ax.set_ylim(bottom=0)
            ax.set_title(f"{kind} absorption spectrum (FWHM {args.fwhm} eV)", fontsize=9)
            fig.tight_layout(); fig.savefig(outdir / f"{name}_uvvis.png", dpi=200); plt.close(fig)
            res["spectrum_png"] = str(outdir / f"{name}_uvvis.png")
        except Exception as exc:                                         # plotting is optional
            log(f"spectrum plot skipped: {exc}")
        res["spectrum_csv"] = str(csv)
    return res


def _iqa(args, mol, r, nmodel, env, log):
    """Interacting quantum atoms of the converged nonrelativistic state (fail-closed otherwise)."""
    from catrina import iqa
    if args.hamiltonian != "nr" or args.method not in ("rhf", "uhf", "rks", "uks"):
        raise SystemExit("--iqa: nonrelativistic rhf/uhf/rks/uks states, or four-component --method dhf; scalar or "
                         "two-component Hamiltonians (X2C, DKH, ZORA) are not partitioned (their one-electron "
                         "operators are not local)")
    if nmodel is not None or env is not None or args.field or args.point_charges:
        raise SystemExit("--iqa: external fields, point charges, PCM, FDE, Fermi nuclei and QED potentials are not "
                         "partitioned; run IQA on the isolated molecule")
    if args.iqa_wavefunction == "scf":
        res = iqa.iqa_from_scf(mol, r, partition=args.iqa, level=args.iqa_grid, log=log)
    else:
        if args.method != "rhf":
            raise SystemExit("--iqa-wavefunction needs --method rhf")
        from pyscf import scf as pscf
        mf = pscf.RHF(mol)
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
        mf.e_tot, mf.converged = r.e_tot, True
        ncas = nel = None
        if args.iqa_wavefunction == "casscf":
            from catrina.correlation import parse_cas
            if not args.iqa_cas:
                raise SystemExit("--iqa-wavefunction casscf needs --iqa-cas ELECTRONS,ORBITALS (e.g. 8,7)")
            nel, ncas = parse_cas(args.iqa_cas)          # electrons,orbitals, as CASSCF(8,7) everywhere else
            if nel > 2 * ncas or (mol.nelectron - nel) % 2 or nel > mol.nelectron:
                raise SystemExit(f"--iqa-cas {args.iqa_cas}: {nel} electrons in {ncas} orbitals is not a valid "
                                 f"active space for {mol.nelectron} electrons (ELECTRONS,ORBITALS)")
        res, ecorr = iqa.iqa_correlated(mol, mf, args.iqa_wavefunction, partition=args.iqa, level=args.iqa_grid,
                                        ncas=ncas, nelecas=nel, log=log)
    log(iqa.format_table(res))
    args._iqa_result = res                     # for the AIMAll-style summary of --aim-properties
    return res.to_dict()


def _write_checkpoint(args, mol, ctx, out, path):
    from catrina import checkpoint as CK
    geo = (out.get("geometry") or {}).get("optimized_coords_bohr")
    extra = {}
    no = out.get("natural_orbitals") or {}
    if no.get("_arrays"):
        extra = no.pop("_arrays")
    d, r = ctx.get("dirac"), ctx.get("result")
    common = dict(method=args.method, xc=args.xc, basis_spec=args.basis, coords_bohr=geo, extra_arrays=extra,
                  converged=out.get("converged"), e_tot=out.get("e_tot"))
    if d is not None:
        return CK.write(path, mol, hamiltonian="dc", mo_coeff=d.mo_coeff, mo_energy=d.mo_energy, dm=d.dm,
                        n_negative_energy=d.n_negative_energy, info={"interaction": args.interaction}, **common)
    if r is not None:
        return CK.write(path, mol, hamiltonian=args.hamiltonian, mo_coeff=r.mo_coeff, mo_occ=r.mo_occ,
                        mo_energy=r.mo_energy, dm=r.dm, **common)
    return CK.write(path, mol, hamiltonian=args.hamiltonian, **common)


def _moved_model(model, mol2):
    """The nuclear model (finite nuclei, QED potentials) for the same nuclei at another geometry."""
    if model is None:
        return None
    if type(model).__name__ == "PerturbedNucleus":
        raise SystemExit("--recoil of a molecule with external fields or point charges is not available")
    import copy
    m = copy.copy(model)
    m.mol = mol2
    for attr in ("_cache", "_matrices"):
        if hasattr(m, attr):
            setattr(m, attr, None)
    return m


def _recoil(args, mol, ctx, log):
    """Nuclear recoil (finite nuclear mass): normal and specific mass shifts of every nucleus (Hughes-Eckart)."""
    from catrina import recoil
    r = ctx.get("result")
    if r is None:
        raise SystemExit("--recoil: rhf/uhf/ghf/rks/uks/gks states (the four-component recoil operator is not "
                         "implemented)")
    syms = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    mm = _mass_numbers(args.nuclear_mass_numbers, syms) if args.nuclear_mass_numbers else {}
    masses = [mm.get(sy) for sy in syms]
    if mol.natm > 1:
        s = ctx.get("scf")
        if s is None or getattr(s, "kind", "") not in ("r", "u", "g"):
            raise SystemExit("--recoil of a molecule: rhf/uhf/ghf/rks/uks/gks states")
        Ms = [recoil.nuclear_mass_me(mol, i, masses[i] if i < len(masses) else None) for i in range(mol.natm)]

        from catrina.scf_native import NativeSCF

        def run(m2):
            s2 = NativeSCF(m2, args.method, args.hamiltonian, args.xc, args.eri, args.cd_tau, args.auxbasis,
                           args.grid_level, min(args.conv, 1e-11), args.max_iter, log=lambda x: None,
                           nuclear_model=_moved_model(ctx.get("nuclear_model"), m2))
            return s2.kernel(dm0=np.asarray(r.dm))
        log("nuclear recoil of a molecule: diagonal Born-Oppenheimer correction (6 SCFs per nucleus)")
        d = recoil.dboc_determinant(mol, run, s.kind, masses_me=Ms, log=log)
        log(f"DBOC total = {d['DBOC']:.10f} Eh = {d['DBOC_cm-1']:.4f} cm-1")
        d["operator"] = ("diagonal Born-Oppenheimer correction sum_A <dPsi/dR_A|dPsi/dR_A>/(2 M_A) of the SCF "
                         "determinant (finite differences of wave-function overlaps); the nonrelativistic recoil "
                         "operator, not Shabaev's relativistic recoil")
        return d
    out = []
    for i in range(mol.natm):
        M = recoil.nuclear_mass_me(mol, i, masses[i] if i < len(masses) else None)
        ms = recoil.mass_shifts_determinant(mol, np.asarray(r.dm), M)
        ms.update(atom=i + 1, symbol=mol.atom_pure_symbol(i), nuclear_mass_me=float(M))
        out.append(ms)
        log(f"nuclear recoil {mol.atom_pure_symbol(i)}{i + 1}: M = {M:.3f} m_e  NMS = {ms['NMS']:.10f}  "
            f"SMS = {ms['SMS']:.10f}  total = {ms['total']:.10f} Eh")
    return {"operator": "nonrelativistic recoil (1/2M)(sum p_i)^2: NMS + SMS (Hughes & Eckart 1930)",
            "nuclei": out, "note": "atom: normal + specific mass shift of the determinant (equal to its DBOC)"}


def _natural_orbitals(args, mol, r, log, nuclear_model=None):
    """Natural orbitals and occupation numbers: of a correlated wave function on the rhf/uhf orbitals (mp2, cisd,
    ccsd) or of the UHF/UKS density (uno). Writes <name>_<kind>_no.molden."""
    from pyscf import scf as pscf
    from pyscf.tools import molden
    kind = args.natural_orbitals
    if r is None or args.method not in ("rhf", "uhf", "rks", "uks") or args.hamiltonian not in (
            "nr", "sfx2c1e", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora"):
        raise SystemExit("--natural-orbitals: rhf/uhf (correlated) or uhf/uks (uno) states with a scalar Hamiltonian "
                         "(nr, sfx2c1e, dkh1-5, zora); with spin-orbit coupling use --correlation (natural spinor "
                         "occupations in correlation_character)")
    if kind != "uno" and args.method not in ("rhf", "uhf"):
        raise SystemExit("--natural-orbitals mp2/cisd/ccsd: on rhf or uhf orbitals")
    if kind == "uno" and args.method not in ("uhf", "uks"):
        raise SystemExit("--natural-orbitals uno: of a uhf/uks state")
    S = mol.intor("int1e_ovlp")
    unr = args.method in ("uhf", "uks")
    mf = (pscf.UHF if unr else pscf.RHF)(mol)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
    mf.e_tot, mf.converged = r.e_tot, True
    if args.hamiltonian != "nr":                    # the scalar-relativistic one-electron operator of the SCF
        from catrina.scf_native import one_electron
        h_rel, _ = one_electron(mol, args.hamiltonian, False, nuclear_model)
        h_rel = np.asarray(h_rel).real
        mf.get_hcore = lambda *a, **k: h_rel
    ecorr = None
    if kind == "uno":
        D = np.asarray(r.dm); D = D[0] + D[1]
        C = None
    else:
        from pyscf import mp, ci, cc
        solver = {"mp2": mp.MP2, "cisd": ci.CISD, "ccsd": cc.CCSD}[kind](mf)
        solver.verbose = 0
        solver.kernel()
        ecorr = float(solver.e_corr)
        D_mo = solver.make_rdm1()
        C = mf.mo_coeff
        if unr:
            D = C[0] @ D_mo[0] @ C[0].T + C[1] @ D_mo[1] @ C[1].T
        else:
            D = C @ D_mo @ C.T
    # natural orbitals: S^1/2 D S^1/2 eigenvectors, back-transformed
    w, U = np.linalg.eigh(S)
    Sh, Smh = (U * np.sqrt(w)) @ U.T, (U / np.sqrt(w)) @ U.T
    n, V = np.linalg.eigh(Sh @ D @ Sh)
    order = np.argsort(-n)
    n, V = n[order], V[:, order]
    Cno = Smh @ V
    outdir, name = _outdir_name(args)
    path = outdir / f"{name}_{kind}_no.molden"
    with open(path, "w") as fh:
        molden.header(mol, fh)
        molden.orbital_coeff(mol, fh, Cno, ene=np.zeros_like(n), occ=n)
    k = int(np.sum(n > 1e-6))
    frac = [float(x) for x in n if 0.02 < x < 1.98]
    log(f"natural orbitals ({kind}): occupations " + ", ".join(f"{x:.5f}" for x in n[:min(len(n), 12)])
        + (f"; correlation energy {ecorr:.10f} Eh" if ecorr is not None else "") + f"; written to {path.name}")
    res = {"kind": kind, "occupations": n.tolist(), "n_electrons": float(n.sum()), "molden": str(path),
           "fractionally_occupied": frac, "n_occupied_above_1e-6": k,
           "suggested_active_space": {"electrons": int(round(sum(frac))), "orbitals": len(frac)},
           "_arrays": {"no_coeff": Cno, "no_occ": n}}
    if ecorr is not None:
        res["e_corr"] = ecorr
        res["e_tot_correlated"] = float(r.e_tot + ecorr)
    return res


def build_parser():
    """The catrina-scf command-line parser (also used to check the worked examples)."""
    p = argparse.ArgumentParser(prog="catrina-scf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("structure", help="molecule: a structure (.xyz/.mol/.sdf/.pdb/.mol2/.cube), smiles:<string>, or a file "
                   "of another program (Gaussian .fchk/.chk/.log/.gjf, GAMESS .log/.dat/.inp, ORCA .gbw/.out/.inp, "
                   "Molden, .wfx/.wfn, Psi4/NWChem/Molpro/Q-Chem/Dalton/Molcas outputs): its geometry, charge and "
                   "multiplicity are used, and its orbitals as the starting guess (see --guess-from)")
    p.add_argument("--basis", default="cc-pVDZ", help="basis specification, e.g. 'cc-pVDZ; Au=dyall-v2z'; 'file': the "
                                                         "basis of the wave-function file given as the structure")
    p.add_argument("--no-scf", action="store_true",
                   help="with --basis file: use the file's orbitals as they are (density analyses, export); response "
                        "and correlation options still converge the SCF from the file density")
    p.add_argument("--wfx", action="store_true",
                   help="write the SCF wave function as AIMAll .wfx and AIMPAC .wfn files (rhf/uhf/rks/uks; ghf/gks: WFX in "
                        "the Anderson GKS-component convention; dhf/dks: the <name>_wavefunction folder of the "
                        "Anderson script, as catrina-engine writes it)")
    p.add_argument("--charge", type=int, default=None,
                   help='total molecular charge (default: from the file, else 0)')
    p.add_argument("--guess-from", default="auto",
                   help="starting orbitals: 'auto' (the orbitals of the input file when it holds them, else the "
                        "standard guess), 'none', or a wave-function file of another program (.gbw, .fchk, .molden, "
                        ".wfx, GAMESS/Gaussian outputs ...) whose density is projected onto the new basis")
    p.add_argument("--multiplicity", type=int, default=None,
                   help='spin multiplicity 2S+1 (default: from the comment line of the file, e.g. multiplicity=2, otherwise 1 for an even and 2 for an odd number of electrons)')
    p.add_argument("--method", default="rhf", choices=["rhf", "uhf", "ghf", "rks", "uks", "gks", "dhf", "dks"],
                   help='r = restricted (closed shell), u = unrestricted (collinear spin), g = generalized (spinors; needed with spin-orbit Hamiltonians); hf = Hartree-Fock, ks = Kohn-Sham (with --xc); dhf/dks = four-component Dirac-Hartree-Fock / Dirac-Kohn-Sham')
    p.add_argument("--xc", default=None, help="exchange-correlation functional (libxc names, e.g. b3lyp, pbe0, tpss)")
    p.add_argument("--amfx2c", choices=["eamf", "amf"], default=None,
                   help="with --hamiltonian x2c1e and --method ghf: add the eamfX2C or amfX2C two-electron picture-change "
                        "correction from atomic four-component DHF densities (Knecht et al. 2022)")
    p.add_argument("--hamiltonian", default="nr", choices=["nr", "sfx2c1e", "x2c1e", "x2c1e-snso", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora", "zora-so"],
                   help="one-electron Hamiltonian for rhf..gks (dhf/dks are always Dirac-Coulomb)")
    p.add_argument("--eri", default="auto", choices=["auto", "exact", "cd", "df", "sgx"],
                   help='two-electron integrals: exact four-index (in memory when they fit, else direct), cd = Cholesky '
                        'decomposition (--cd-tau), df = density fitting (--auxbasis), sgx = density-fitted Coulomb + '
                        'seminumerical exchange (COSX; scalar and two-component; for large molecules). auto (default): '
                        'exact, except four-component dhf/dks with more than 150 two-component basis functions, which '
                        'use density fitting (AuH/x2c-SVPall: 8 min instead of hours; HBr: 25 microhartree)')
    p.add_argument("--ssss", default="full", choices=["full", "visscher", "none"],
                   help="dhf/dks: (SS|SS) two-electron integrals. full (default) = all; visscher = omitted, with "
                        "Visscher's small-component point-charge energy correction (Theor. Chem. Acc. 98, 68 (1997)); "
                        "none = omitted. Omitting them saves most of the Dirac-Coulomb cost; errors are uHartree in "
                        "valence properties and larger in core energies: check against full for your system")
    p.add_argument("--corr-eri", default="exact", choices=["exact", "cd"],
                   help="two- and four-component correlation (ghf/gks/dhf/dks references): MO integrals from the exact "
                        "AO integrals in shell batches (default) or from pivoted Cholesky vectors (threshold "
                        "--cd-tau): no n^4 AO blocks in memory, for large basis sets")
    p.add_argument("--dispersion", default=None,
                   choices=["d3zero", "d3bj", "d3mbj", "d3op", "d3zero-atm", "d3bj-atm", "d4"],
                   help="empirical dispersion correction added to the SCF energy (Grimme D3 zero/BJ/modified-BJ/"
                        "optimized-power damping, + ATM three-body; D4): simple-dftd3/dftd4 via pyscf-dispersion")
    p.add_argument("--dispersion-xc", default=None, metavar="NAME",
                   help="functional whose damping parameters --dispersion uses (default: --xc), e.g. b3lyp, pbe0")
    p.add_argument("--charges", nargs="?", const="all", default=None, metavar="SCHEMES",
                   help="atomic charges by mulliken, lowdin, npa, hirshfeld, cm5, vdd, chelpg, msk, aim (comma list; no "
                        "value or 'all' = the ten): every method, scalar, X2C and four-component (see the manual)")
    p.add_argument("--estimate", action="store_true",
                   help="print the memory and rough cost of every stage (and the algorithm chosen) and stop")
    p.add_argument("--guess", default=None, choices=["minao", "sap", "huckel", "atom"],
                   help='initial density (default minao): sap = superposition of atomic potentials (Lehtola 2019; often '
                        'best for heavy elements), huckel = parameter-free extended Hueckel, atom = atomic HF densities. '
                        'Different guesses can converge to different SCF solutions of open shells: compare energies')
    p.add_argument("--cd-tau", type=float, default=1e-8,
                   help='Cholesky threshold of --eri cd (largest neglected diagonal integral)')
    p.add_argument("--dhf-kinetic-balance", choices=["auto", "uncontract", "off"], default="auto",
                   help="dhf/dks with a contracted basis: shell sets whose restricted kinetic balance fails near the "
                        "nucleus (energies below the exact ones) are replaced by their primitives (auto); uncontract "
                        "every set; off keeps the contracted basis")
    p.add_argument("--dhf-kinetic-balance-tol", type=float, default=1e-4,
                   help="relative one-electron error above which a contracted shell set is replaced (auto)")
    p.add_argument("--auxbasis", default="auto",
                   help='auxiliary basis of --eri df: auto (def2-universal-jkfit up to Kr and for ECP atoms, an '
                        'even-tempered set from the orbital basis for heavier all-electron atoms) or any PySCF name '
                        '(e.g. cc-pvdz-jkfit)')
    p.add_argument("--grid-level", type=int, default=3,
                   help='DFT integration grid, 0 (coarse) to 9 (very fine); also used by Fukui and ELF')
    p.add_argument("--conv", type=float, default=1e-10,
                   help='SCF convergence: energy change below this (Eh) and orbital-gradient norm below max(1e-2 sqrt(conv), 1e-9)')
    p.add_argument("--max-iter", type=int, default=200,
                   help='maximum number of SCF iterations')
    p.add_argument("--point-nucleus", action="store_true",
                   help='point nuclear charges instead of the default Gaussian nuclei')
    p.add_argument("--nucleus", choices=["gaussian", "fermi"], default="gaussian",
                   help="nuclear charge distribution (Fermi: two-parameter, skin 2.30 fm, same rms radius)")
    p.add_argument("--uehling", action="store_true", help="add the Uehling vacuum-polarization potential (QED)")
    p.add_argument("--self-energy", choices=["fg", "pz"], default=None,
                   help="electron self-energy (QED) as an effective potential: fg = Flambaum-Ginges (electric and "
                        "magnetic form factors; X2C or four-component), pz = Pyykko-Zhao (29 <= Z <= 83)")
    p.add_argument("--wichmann-kroll", action="store_true",
                   help="higher-order vacuum polarization: simple Wichmann-Kroll potential (Flambaum-Ginges)")
    p.add_argument("--no-se-magnetic", action="store_true",
                   help="leave out the magnetic form-factor part of the Flambaum-Ginges self-energy")
    p.add_argument("--qed", action="store_true",
                   help="effective QED: Uehling + Flambaum-Ginges self-energy + Wichmann-Kroll (as in DIRAC; Sunaga, "
                        "Salman & Saue 2022)")
    p.add_argument("--interaction", choices=["coulomb", "gaunt", "breit"], default="coulomb",
                   help="two-electron interaction of dhf/dks")
    p.add_argument("--nuclear-mass-numbers", default="", metavar="A1,A2,...",
                   help='mass numbers of the nuclei (finite-nucleus radii), comma list in atom order; default: most abundant isotopes')
    p.add_argument("--fukui", action="store_true",
                   help="also run N+1 and N-1 electrons and write Fukui functions (condensed Hirshfeld values and cubes)")
    p.add_argument("--optimize", action="store_true",
                   help="optimize the geometry (BFGS on finite-difference gradients of this method); writes <name>_opt.xyz")
    p.add_argument("--frequencies", action="store_true",
                   help="harmonic frequencies and IR intensities at the (optimized) geometry")
    p.add_argument("--orbital-images", type=int, default=0, metavar="K",
                   help="images of HOMO-K ... HOMO, LUMO ... LUMO+K on a plane and as isosurfaces (PNG, folder "
                        "<name>_<method>_orbitals/): the orbitals themselves for rhf/uhf, |psi|^2 for spinors")
    p.add_argument("--orbital-plane", default="", metavar="SPEC",
                   help="plane of --orbital-images: '' (the molecular plane), atoms:1,2,3, points:..., "
                        "vectors:o;a;b (angstrom)")
    p.add_argument("--render", default="matplotlib", choices=["matplotlib", "blender"],
                   help="engine of the 3D images (orbitals, isosurfaces, current density): 'matplotlib' (quick "
                        "previews) or 'blender' (ray-traced with the engine of ALEBRIJE: blmol + Blender/Cycles, "
                        "Full HD or 4K; please cite ALEBRIJE, see the manual)")
    p.add_argument("--render-resolution", default="4k", metavar="RES",
                   help="size of the Blender images: 4k (3840x2160, default), fhd (1920x1080), qhd, hd or WxH")
    p.add_argument("--render-samples", type=int, default=None,
                   help="Cycles samples per pixel of the Blender images (default 48 at 4K, 64 below; denoised)")
    p.add_argument("--render-background", default="white", choices=["white", "black", "transparent"],
                   help="background of the Blender images")
    p.add_argument("--no-wavefunction-files", action="store_true",
                   help="do not write the correlated natural orbitals (<name>_<method>_<corr>_natorb.wfx/.molden)")
    p.add_argument("--render-no-caption", action="store_true",
                   help="Blender images without the caption line (orbital, energy, method) at the bottom")
    p.add_argument("--current-film", action="store_true",
                   help="with --current-density: a Blender film (MP4) of the current flowing along its streamlines "
                        "(blue diatropic, red paratropic) while the camera goes round, and a 4K still")
    p.add_argument("--current-film-frames", type=int, default=144, help="frames of the current film (24 per second)")
    p.add_argument("--current-film-resolution", default="fhd", metavar="RES",
                   help="size of the current film: fhd (default), 4k, hd or WxH")
    p.add_argument("--bond-analysis", default=None, nargs="?", const="1,2", metavar="I,J",
                   help="chemical-bond analysis of the pair I,J (1-based; default 1,2): BCP descriptors, orbital "
                        "(sigma/pi/delta/phi) decomposition, exact QTAIM N/LI/DI for homonuclear dimers, formal/effective "
                        "bond order, maps of rho, Laplacian, ELF, H in the bond plane")
    p.add_argument("--current-density", action="store_true",
                   help="magnetically induced current density (GIAO, GIMIC-type; closed-shell nonrelativistic rhf/rks): "
                        "streamlines and modulus in a plane, an animation of the current flow, ring-current strengths")
    p.add_argument("--nics", default="", metavar="SPEC",
                   help="nucleus-independent chemical shifts (GIAO, rhf/rks): 'ring:1,2,3,4,5,6@0,1' (ring centre and "
                        "1 A above), 'points:x,y,z;...' (A), 'atoms:i,j' (bond midpoint); several separated by |")
    p.add_argument("--nics-plane", default="", metavar="SPEC",
                   help="NICS_iso and NICS_zz (= induced magnetic field for B along the normal) on a plane: "
                        "atoms:i,j,k | points:... | vectors:...; writes .cplane.npz, .csv and .vtk")
    p.add_argument("--nics-height", type=float, default=1.0, help="distance (A) of the NICS plane from the plane")
    p.add_argument("--nics-size", type=float, default=5.0, help="half width (A) of the NICS plane")
    p.add_argument("--nics-points", type=int, default=41, help="points per side of the NICS plane")
    p.add_argument("--magnetizability", action="store_true", help="GIAO magnetizability tensor (rhf/rks, PySCF)")
    p.add_argument("--ssc", default="", metavar="PAIRS",
                   help="NMR spin-spin coupling constants J (Hz): 'all' or atom pairs '1,2,1,3' (rhf/uhf, PySCF)")
    p.add_argument("--current-field", default="", metavar="X,Y,Z",
                   help="direction of the magnetic field (default: normal of the best plane through the molecule)")
    p.add_argument("--current-plane", default="", metavar="SPEC",
                   help="plane of the current map: atoms:1,2,3 (best plane through atoms) | points:x,y,z;x,y,z;x,y,z "
                        "(angstrom) | vectors:ox,oy,oz;ax,ay,az;bx,by,bz (origin and two in-plane vectors, angstrom); "
                        "default: the best plane of the molecule")
    p.add_argument("--current-size", type=float, default=None, help="half width of the map (bohr; default: molecule + 4)")
    p.add_argument("--current-points", type=int, default=None, help="points per side of the map (default 91)")
    p.add_argument("--current-cube", default=None, metavar="SPACING",
                   help="also the current density on a 3D grid of this spacing (bohr): cube files Jx, Jy, Jz, |J| "
                        "and a VTK file with the vector field (ParaView)")
    p.add_argument("--no-current-animation", action="store_true", help="do not write the flow animation")
    p.add_argument("--current-relativistic", action="store_true",
                   help="relativistic induced current density (see the manual: which Hamiltonians and what it includes)")
    p.add_argument("--current-height", type=float, default=1.0,
                   help="distance (bohr) of the current-density plane from the molecular plane (default 1)")
    p.add_argument("--ring-current", default="", metavar="I,J[@A,B,...][;K,L...]",
                   help="current strength (nA/T) through the half plane that cuts the bond I-J, from the ring centre "
                        "outward; the centre is the centroid of the atoms after @ (default: all atoms); several "
                        "bonds separated by ';'")
    p.add_argument("--aim-properties", action="store_true",
                   help="with --bond-analysis of a homonuclear dimer: the complete AIMAll property set (every CP "
                        "property, Feynman and Ehrenfest forces, virial energies, interatomic-surface integrals, "
                        "isodensity surfaces with ESP statistics and volumes, dipoles, quadrupoles, radial and "
                        "distortion moments; IQA tables with --iqa) as JSON and an AIMAll-style <name>_aim.sum")
    for flag, what in (("ehrenfest", "Ehrenfest forces and basin/surface virials (costly: third derivatives, fine grid)"),
                       ("feynman", "Feynman forces and electrostatic energies between atoms and nuclei"),
                       ("ias", "interatomic-surface areas and integrals"),
                       ("ids", "isodensity surfaces with ESP statistics, volumes and populations (costly)")):
        p.add_argument(f"--aim-{flag}", action="store_true", help=f"with --aim-properties: {what}")
    p.add_argument("--aim-all", action="store_true",
                   help="with --aim-properties: every optional block (Ehrenfest, Feynman, IAS, isodensity surfaces); "
                        "IQA is --iqa qtaim")
    p.add_argument("--scan", default=None, metavar="I,J,R0,R1,N",
                   help="scan the I-J distance (atoms 1-based) from R0 to R1 Angstrom in N points; every point is the "
                        "complete step (with --bond-analysis, correlation, QED, ...), started from the previous point")
    p.add_argument("--freeze", default="",
                   help="frozen atoms or Cartesian components during --optimize/--frequencies: '1,3' (atoms, 1-based), "
                        "'2x,2z', '1-4' or 'all' (single point); the electronic structure is always relaxed")
    p.add_argument("--isotopes", default="",
                   help="isotopes for the vibrational analysis, atom number (1-based) = mass number, e.g. '2=2,3=2' (D2O)")
    p.add_argument("--excited", type=int, default=0,
                   help="number of excited states by linear response (TDHF/TDDFT; rhf/rks; uhf/uks/ghf and X2C references "
                        "through the matrix-free spin-orbital solver); writes the "
                        "UV-Vis spectrum <name>_uvvis.csv and .png")
    p.add_argument("--tda", action="store_true", help="Tamm-Dancoff approximation (CIS for HF)")
    p.add_argument("--triplets", action="store_true", help="triplet instead of singlet excitations")
    p.add_argument("--fwhm", type=float, default=0.3, help="Gaussian broadening of the spectrum (eV)")
    p.add_argument("--polarizability", action="store_true",
                   help="static dipole polarizability: analytic response for rhf/rks, finite field otherwise")
    p.add_argument("--efg", action="store_true", help="electric field gradients and quadrupole couplings at all nuclei")
    p.add_argument("--nmr", action="store_true", help="GIAO NMR shielding tensors (nonrelativistic rhf/rks; four-component dhf with restricted magnetic "
                   "balance)")
    p.add_argument("--gtensor", action="store_true",
                   help="EPR g tensor of a Kramers doublet (four-component dhf/dks states)")
    p.add_argument("--ibo", action="store_true", help="intrinsic atomic/bond orbitals: IAO charges and IBO populations")
    p.add_argument("--aromaticity", default="", metavar="RING",
                   help="ring atoms (1-based, in order, e.g. 1,2,3,4,5,6): Iring, MCI, PDI, HOMA, DI/LI")
    p.add_argument("--partition", default="becke", choices=["becke", "hirshfeld"],
                   help="fuzzy-atom partition for --aromaticity")
    p.add_argument("--pcm", default="", choices=["", "C-PCM", "COSMO", "IEF-PCM", "SS(V)PE"],
                   help="implicit solvation model (own SCF methods)")
    p.add_argument("--solvent", default="", help="solvent name for --pcm (water, acetonitrile, dmso, ...)")
    p.add_argument("--eps", type=float, default=78.3553, help="dielectric constant for --pcm (default water)")
    p.add_argument("--md", type=int, default=0, metavar="STEPS", help="Born-Oppenheimer MD steps (velocity Verlet)")
    p.add_argument("--dt", type=float, default=10.0, help="MD time step (atomic units of time; 10 au = 0.24 fs)")
    p.add_argument("--temperature", type=float, default=0.0, help="initial Maxwell-Boltzmann temperature (K)")
    p.add_argument("--thermostat", nargs="?", const="bussi", default=None, choices=["bussi", "berendsen"],
                   help="thermostat at --temperature: bussi (default; canonical sampling through velocity rescaling) or "
                        "berendsen (equilibration only: not canonical)")
    p.add_argument("--tau", type=float, default=100.0, help="thermostat coupling time (atomic units of time)")
    p.add_argument("--pnmr", default="", metavar="ATOMS",
                   help="paramagnetic NMR shielding (orbital + contact + pseudocontact) at these atoms (1-based)")
    p.add_argument("--pnmr-temperature", type=float, default=298.15, help="pNMR temperature (K)")
    p.add_argument("--hyperfine", default="", metavar="ATOMS",
                   help="hyperfine A tensors of a Kramers doublet at these atoms (1-based, e.g. 1,3; dhf/dks)")
    p.add_argument("--g-nuclear", default="", help="nuclear g factors of the --hyperfine atoms (default 1 each)")
    p.add_argument("--iqa", default="", choices=["", "qtaim", "becke"],
                   help="interacting quantum atoms energy partition (nonrelativistic rhf/uhf/rks/uks; QTAIM basins or "
                        "Becke fuzzy atoms)")
    p.add_argument("--iqa-grid", default="normal", choices=["coarse", "normal", "fine"],
                   help="IQA integration/Poisson grid (coarse ~1e-4, normal ~1e-5 Eh closure)")
    p.add_argument("--iqa-wavefunction", default="scf", choices=["scf", "mp2", "ccsd", "fci", "casscf"],
                   help="IQA of a correlated wave function on the rhf orbitals (spin-traced 1- and 2-RDMs)")
    p.add_argument("--iqa-cas", default="", metavar="NELEC,NORB", help="active space for --iqa-wavefunction casscf: electrons,orbitals "
                   "(as CASSCF(8,7))")
    p.add_argument("--thermo-temperature", type=float, default=298.15,
                   help="temperature (K) of the thermochemistry printed with --frequencies (default 298.15)")
    p.add_argument("--pressure", type=float, default=1.0, help="pressure (atm) of the thermochemistry (default 1)")
    p.add_argument("--symmetry-number", type=int, default=None,
                   help="rotational symmetry number (default: from the point group of the geometry)")
    p.add_argument("--raman", action="store_true", help="Raman activities (with --frequencies; rhf/rks)")
    p.add_argument("--field", default="", help="uniform electric field 'Fx,Fy,Fz' (au) in the Hamiltonian")
    p.add_argument("--point-charges", default="",
                   help="file of point charges 'q x y z' (Angstrom), electrostatic embedding (QM/MM)")
    p.add_argument("--pauli", action="store_true",
                   help="first-order Pauli corrections (mass velocity, Darwin) of a nonrelativistic rhf/rks state")
    p.add_argument("--elf-basins", action="store_true",
                   help="topological ELF analysis: attractors, basins (core, mono-/disynaptic) and their populations")
    p.add_argument("--fde", default="", metavar="ENV",
                   help="frozen-density embedding: structure file of the environment subsystem (same basis, neutral "
                        "closed shell unless --fde-charge); rhf/uhf/rks/uks, nonrelativistic or scalar")
    p.add_argument("--fde-charge", type=int, default=0, help="charge of the --fde environment")
    p.add_argument("--fde-kinetic", default="gga_k_lc94",
                   help="nonadditive kinetic functional (gga_k_lc94 = PW91k, default; lda_k_tf = Thomas-Fermi)")
    p.add_argument("--fde-xc", default="", help="nonadditive xc functional (default: --xc, or lda,vwn for HF)")
    p.add_argument("--freeze-thaw", action="store_true", help="relax the environment density too (freeze-and-thaw)")
    p.add_argument("--correlation", default="", type=str.lower,
                   help="correlated energy on the HF reference: mp2, mp2.5, mp3, mp4(dq), mp4(sdq), mp4, scs-mp2, "
                        "sos-mp2, cisd, cisd+q, lccd, lccsd, cepa(1), cepa(3), acpf, aqcc, ccd, ccsd, ccsd(t), qcisd, "
                        "qcisd(t), bccd, bccd(t), mp2-f12, ccsd-f12, ccsd(t)-f12, ccsd(t)-f12a, ccsd(t)-f12b, pno-mp2, ccsdt, ccsdt(q), ccsdtq, fci, hci, casci, casscf, nevpt2, caspt2, "
                        "mrcisd, dmrg; with every Hamiltonian (nr, scalar dkh/zora/sfx2c1e, "
                        "spin-orbit x2c1e/zora-so on ghf, four-component dhf with Fermi nuclei, Uehling, Gaunt/Breit)")
    p.add_argument("--cas", default="", help="active space electrons,orbitals for casci/casscf/nevpt2/mrcisd/dmrg "
                                             "(spatial orbitals for rhf/uhf, spinors for ghf/dhf)")
    p.add_argument("--virtual-cutoff", type=float, default=0.0, metavar="EH",
                   help="spinor correlation (ghf/gks, dhf/dks and rhf/uhf in spin orbitals): drop virtual spinors "
                        "above EH hartree (DIRAC-style; 0 = keep all)")
    p.add_argument("--fno", type=float, default=0.0, metavar="OCC",
                   help="frozen natural orbitals/spinors for the single-reference correlation (mp2, ccsd, ccsd(t), "
                        "qcisd, ...): MP2 natural virtuals with occupation below OCC are dropped (typical 1e-5 to "
                        "1e-6); the MP2 energy of the dropped part is added back. Spinor routes (ghf, dhf; uhf in "
                        "spin orbitals) and rhf/uhf through PySCF")
    p.add_argument("--frozen-core", default="0", help="frozen core orbitals for --correlation: a number or auto "
                                                      "(noble-gas cores)")
    p.add_argument("--corr-roots", type=int, default=1, help="roots of fci/casci/casscf/mrcisd/dmrg")
    p.add_argument("--dmrg-bond-dim", type=int, default=500, help="DMRG bond dimension")
    p.add_argument("--cas-guess", default="auto", choices=["auto", "scf", "no"],
                   help="CASSCF start: auto = SCF orbitals and natural orbitals (MP2 or UHF), lowest kept; scf; no")
    p.add_argument("--hci-eps1", type=float, default=1e-4, help="heat-bath CI selection threshold (hci)")
    p.add_argument("--pt2-orbitals", default="scf", choices=["scf", "sa-casscf"],
                   help="ms-/xms-caspt2: orbitals of the model space (sa-casscf: state-averaged CASSCF over --corr-roots)")
    p.add_argument("--ms-fock", default="", choices=["", "state", "average"],
                   help="ms-caspt2: zeroth-order Fock operator per state (default, Finley 1998 / OpenMolcas) or "
                        "state-averaged; xms-caspt2 always uses the state-averaged one")
    p.add_argument("--caspt2-shift", type=float, default=0.0, help="ms-/xms-caspt2: real level shift (Eh)")
    p.add_argument("--cipsi-pt2", type=float, default=1e-5, help="cipsi: stop when |E_PT2| is below this (Eh)")
    p.add_argument("--cipsi-max-det", type=int, default=200000, help="cipsi: largest variational space")
    p.add_argument("--pno-thresh", type=float, default=1e-8, help="pno-mp2: T_CutPNO (PNO occupation threshold)")
    p.add_argument("--pno-pair-thresh", type=float, default=0.0,
                   help="pno-mp2: drop pairs whose semicanonical pair energy is below this (Eh; their energy is added)")
    p.add_argument("--f12-beta", type=float, default=None,
                   help="mp2-f12: geminal exponent (bohr^-1); default 0.9/1.0/1.1/1.2 for DZ/TZ/QZ/5Z (Hill et al.)")
    p.add_argument("--f12-ri", default="", help="mp2-f12: RI basis for the CABS (default: <basis>-optri)")
    p.add_argument("--lno-thresh", type=float, default=1e-5,
                   help="lno-ccsd(t): virtual LNO occupation threshold (occupied: 10x); smaller = closer to canonical")
    p.add_argument("--recoil", action="store_true",
                   help="nuclear recoil: normal and specific mass shifts (finite nuclear mass) of every nucleus")
    p.add_argument("--natural-orbitals", default="", choices=["", "mp2", "cisd", "ccsd", "uno"],
                   help="natural orbitals and occupation numbers: of MP2, CISD or CCSD on the rhf/uhf orbitals, or the "
                        "UHF natural orbitals (uno) of a uhf/uks state; writes <name>_<kind>_no.molden and suggests an "
                        "active space from the fractional occupations")
    p.add_argument("--outdir", default=None,
                   help='folder for the output files (default: next to the structure)')
    from catrina import resources
    resources.add_arguments(p)
    return p


def main(argv=None):
    if (argv is None and len(sys.argv) == 1) or (argv is not None and len(argv) == 0):
        # started without arguments (double click, or from a remote window with a display): open the interface
        from catrina import launchers
        if launchers.has_display():
            return launchers.open_gui([])
    p = build_parser()
    args = p.parse_args(argv)
    args._eri_auto = args.eri == "auto"
    if args.eri == "auto" and args.method not in ("dhf", "dks"):
        args.eri = "exact"
    from catrina import capabilities
    msg = capabilities.check(args)             # one registry for the CLI, the examples and the manual table
    if msg:
        p.error(msg)
    if getattr(args, "eri", "exact") == "sgx" and args.method in ("dhf", "dks"):
        p.error("--eri sgx: seminumerical exchange is for the scalar and two-component methods; for dhf/dks use "
                "exact (screened, incremental) or cd")
    if args.method in ("rks", "uks", "gks", "dks") and not args.xc:
        p.error("Kohn-Sham methods need --xc")
    from catrina import mpi_tasks
    if mpi_tasks.size() > 1:
        # started by mpirun/srun with several ranks: only the IQA of one molecule is distributed here (the SCF is
        # repeated on every rank); a distributed SCF is catrina-mpi
        if not args.iqa or args.method in ("dhf", "dks"):
            p.error(f"catrina-scf under MPI ({mpi_tasks.size()} ranks) distributes the nonrelativistic --iqa "
                    "(qtaim or becke) of one molecule; run other jobs with one process, or catrina-mpi for an MPI SCF")
        if mpi_tasks.rank() > 0:
            import atexit
            import shutil
            import tempfile
            tmp = tempfile.mkdtemp(prefix=f"catrina_rank{mpi_tasks.rank()}_")
            atexit.register(shutil.rmtree, tmp, True)
            args.outdir = tmp                          # rank 0 alone writes the results
            sys.stdout = open(os.devnull, "w")
    from catrina import resources
    try:
        args._resources = resources.apply(args.nprocs, args.memory, force=getattr(args, "force_memory", False))
    except ValueError as exc:
        p.error(str(exc))
    if getattr(args, "scan", None):
        from catrina import scan
        return scan.run_scan(args, p, log=print)
    return _run_with_report(args, p, argv)


def _outdir_name(args):
    smi = str(args.structure).startswith("smiles:")
    outdir = Path(args.outdir) if args.outdir else (Path(args.structure).parent if not smi else Path("."))
    return outdir, ("smiles" if smi else Path(args.structure).stem)


def _run_with_report(args, p, argv):
    """Run, writing <name>_<method>.log (ORCA-style), .bibtex and, on failure or no convergence, .err."""
    import collections
    import sys as _sys
    from catrina import run_report as RR
    outdir, name = _outdir_name(args)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / f"{name}_{args.method}"
    tail = collections.deque(maxlen=200)

    live = {"rep": None}

    def log(s):
        tail.append(str(s))
        print(s, flush=True)
        if live["rep"] is not None:
            for ln in str(s).splitlines() or [""]:
                live["rep"].w(" " + ln)

    rep = RR.Report(stem.with_suffix(".log"), "catrina-scf", f"{args.method.upper()} / {args.basis}",
                    argv=["catrina-scf"] + list(argv if argv is not None else _sys.argv[1:]))
    rep.big("PROGRESS OF THE CALCULATION (written as it happens)")
    live["rep"] = rep
    ctx = {"log": log}
    inputs = [] if str(args.structure).startswith("smiles:") else [args.structure]
    try:
        code = _run(args, p, ctx)
        live["rep"] = None
    except SystemExit as exc:
        if exc.code not in (0, None):
            rep.w("")
            rep.w("ERROR: invalid combination of options (see the message printed above)")
            rep.finish(ok=False)
        raise
    except BaseException as exc:
        live["rep"] = None
        err = RR.write_err(stem.with_suffix(".err"), exc, argv=rep.argv, log_tail=tail, inputs=inputs)
        try:
            if ctx.get("mol") is not None:
                RR.scf_report(rep, args, ctx["mol"], ctx.get("m"), ctx.get("result"), ctx.get("out") or {}, dirac=ctx.get("dirac"))
            else:
                rep.input_section(inputs)
        except Exception:
            pass
        rep.w("")
        rep.w(f"ERROR: {type(exc).__name__}: {exc}")
        rep.finish(ok=False, err_file=err)
        print(f"CATRINA failed: {type(exc).__name__}: {exc}\n  details: {err}\n  output:  {rep.path}", flush=True)
        if isinstance(exc, MemoryError):
            import re as _re
            from catrina import memguard as _mg
            m_ = _re.search(r"([0-9.]+) (GiB|MiB|TiB)", str(exc))
            need = float(m_.group(1)) * {"MiB": 1, "GiB": 1024, "TiB": 2 ** 20}[m_.group(2)] if m_ else None
            print("  memory: this step did not fit in the memory of the machine"
                  + (f"; it needs at least {need / 1024:.1f} GB for one array, suggested --memory "
                     f"{_mg.suggest_mb(need) / 1024:.0f}GB on a larger node" if need else "")
                  + "; or a smaller basis / active space, density fitting, a frozen core", flush=True)
            return _mg.EXIT_MEMORY
        if isinstance(exc, KeyboardInterrupt):
            raise
        return 1
    out = ctx.get("out") or {}
    mol = ctx.get("mol")
    from catrina import run_citations as RC
    feats = RC.features_from_scf(args, out)
    elements = sorted({mol.atom_pure_symbol(i) for i in range(mol.natm)}) if mol is not None else None
    try:
        if mol is not None:
            RR.scf_report(rep, args, mol, ctx.get("m"), ctx.get("result"), out, dirac=ctx.get("dirac"))
    except Exception as exc:
        rep.warn(f"part of the report could not be written ({type(exc).__name__}: {exc})")
    if ctx.get("json"):
        rep.file(ctx["json"], "every number of this run (JSON)")
    for k, what in (("molden", "orbitals (Molden)"), ("optimized_xyz", "optimized geometry")):
        v = out.get(k) or (out.get("geometry") or {}).get(k)
        if v:
            rep.file(v, what)
    rep.timing("Total", out.get("seconds", time.time() - rep.t0))
    ok = bool(out.get("converged", True))
    err = None
    if not ok:
        err = RR.write_err(stem.with_suffix(".err"), RuntimeError(
            f"the SCF did not converge in {out.get('iterations')} iterations"), argv=rep.argv, log_tail=tail,
            inputs=inputs)
    rep.summary_out, rep.summary_args = out, args
    rep.finish(ok=ok, features=feats, elements=elements, err_file=err)
    try:
        from catrina import report_html
        html = report_html.write(rep.path.with_name(rep.path.stem + "_report.html"), out, args, rep.files,
                                 rep.timings, rep.warnings)
        print(f"  report: {html}", flush=True)
    except Exception as exc:
        print(f"  (HTML report not written: {type(exc).__name__}: {exc})", flush=True)
    print(f"  output: {rep.path}  citations: {rep.path.with_suffix('.bibtex')}" + (f"  error: {err}" if err else ""),
          flush=True)
    return code


def _dispersion(args, mol, out, log):
    """Empirical dispersion energy (Grimme D3 with zero, Becke-Johnson or modified BJ damping, D4) from the
    simple-dftd3 and dftd4 libraries (pyscf-dispersion): a function of the geometry only, added to the SCF
    energy as e_total_dispersion_corrected (the density and every density analysis are unchanged). The damping
    parameters are those of the functional named by --dispersion-xc (default: --xc)."""
    model = args.dispersion.lower()
    name = (getattr(args, "dispersion_xc", None) or args.xc or "").strip()
    if not name:
        raise SystemExit("--dispersion needs a functional: --xc or --dispersion-xc NAME (e.g. b3lyp, pbe0, r2scan)")
    try:
        if model == "d4":
            from pyscf.dispersion import dftd4
            r = dftd4.DFTD4Dispersion(mol, xc=name).get_dispersion()
        else:
            from pyscf.dispersion import dftd3
            ver = {"d3zero": "d3zero", "d3bj": "d3bj", "d3mbj": "d3mbj", "d3op": "d3op",
                   "d3zero-atm": "d3zero", "d3bj-atm": "d3bj"}[model]
            r = dftd3.DFTD3Dispersion(mol, xc=name, version=ver, atm=model.endswith("-atm")).get_dispersion()
    except ImportError:
        raise SystemExit("--dispersion needs the pyscf-dispersion package (pip install pyscf-dispersion)")
    except Exception as exc:
        raise SystemExit(f"--dispersion {model}: no parameters for the functional '{name}' ({exc}); give one the "
                         f"dispersion library knows with --dispersion-xc")
    e = float(r["energy"])
    res = {"model": model, "parameters_of": name, "energy": e,
           "e_total_dispersion_corrected": float(out["e_tot"]) + e,
           "library": "dftd4" if model == "d4" else "simple-dftd3"}
    out["e_dispersion"] = e
    out["e_total_dispersion_corrected"] = res["e_total_dispersion_corrected"]
    log(f"dispersion {model.upper()} ({name} parameters): E_disp = {e:.12f} Eh   "
        f"E(SCF) + E_disp = {res['e_total_dispersion_corrected']:.12f} Eh")
    return res


def _run(args, p, ctx):
    log = ctx["log"]
    if getattr(args, "guess", None):
        os.environ["CATRINA_SCF_GUESS"] = args.guess          # read by scf_native._atomic_guess (every SCF of the run)
    if getattr(args, "corr_eri", "exact") == "cd":
        os.environ["CATRINA_CORR_ERI"] = "cd"                 # read by engine.correlated (spinor MO integrals)
        os.environ["CATRINA_CORR_CD_TAU"] = repr(float(args.cd_tau))
    m, mol, bprov, nuc = build(args)
    if args.method in ("dhf", "dks"):
        mol, kb = _kinetic_balance_4c(args, mol, m, log)
        if kb is not None:
            bprov = dict(bprov, four_component_kinetic_balance=kb)
    ctx["m"], ctx["mol"] = m, mol
    try:
        from catrina import estimator
        fc = str(getattr(args, "frozen_core", "0") or "0")
        rows = estimator.estimate(mol, args.method, args.hamiltonian, args.eri,
                                  [c for c in (args.correlation or "").split(",") if c],
                                  int(fc) if fc.isdigit() else 0, getattr(args, "fno", 0.0))
        log(estimator.report(rows))
        ctx["estimate"] = rows
    except Exception as exc:                                   # the estimate never stops a calculation
        rows = None
        if getattr(args, "estimate", False):
            raise
    if getattr(args, "estimate", False):
        log("--estimate: nothing computed")
        return 0
    t0 = time.perf_counter()
    nmodel = None
    pert = None
    if args.field or args.point_charges:
        from catrina.perturbations import PerturbedNucleus
        F = np.array([float(x) for x in args.field.split(",")]) if args.field else None
        Q = []
        if args.point_charges:
            for line in Path(args.point_charges).read_text().splitlines():
                t = line.split()
                if len(t) == 4 and not line.lstrip().startswith("#"):
                    Q.append((float(t[0]), np.array([float(x) for x in t[1:]]) / 0.529177210903))
        pert = PerturbedNucleus(mol, field=F, charges=Q)
    if getattr(args, "qed", False):
        args.uehling, args.wichmann_kroll = True, True
        args.self_energy = args.self_energy or "fg"
        if args.method not in ("dhf", "dks") and args.hamiltonian not in ("sfx2c1e", "x2c1e", "x2c1e-snso") \
                and not getattr(args, "no_se_magnetic", False):
            # the magnetic FG term couples large and small components: only X2C and 4c carry it
            args.no_se_magnetic = True
            log(f"QED with {args.hamiltonian}: Uehling + Wichmann-Kroll + electric Flambaum-Ginges self-energy (the "
                f"magnetic self-energy term needs X2C or four-component Hamiltonians)")
    se = getattr(args, "self_energy", None)
    wk = getattr(args, "wichmann_kroll", False)
    if args.nucleus == "fermi" or args.uehling or se or wk:
        from catrina.nuclear_qed import NuclearModel
        if getattr(args, "point_nucleus", False):
            raise SystemExit("QED potentials and the Fermi model need a finite nucleus: drop --point-nucleus")
        nmodel = NuclearModel(mol, fermi=args.nucleus == "fermi", uehling=args.uehling, self_energy=se,
                              wichmann_kroll=wk, magnetic=not getattr(args, "no_se_magnetic", False))
        parts = [("Fermi" if args.nucleus == "fermi" else "Gaussian") + " nucleus"]
        if args.uehling:
            parts.append("Uehling vacuum polarization")
        if wk:
            parts.append("Wichmann-Kroll (simple FG form x 2/3)")
        if se == "fg":
            parts.append("Flambaum-Ginges self-energy (electric" + (" + magnetic" if nmodel.magnetic else "") + ")")
        elif se == "pz":
            parts.append("Pyykko-Zhao self-energy")
        log("nuclear model: " + " + ".join(parts))
        for e in nmodel.report:
            fits = {k: v for k, v in e.items() if k.endswith("fit_max_rel_error")}
            if fits:
                log(f"  atom {e['atom'] + 1} Z={e['Z']} A={e['A']} r_rms={e['r_rms_fm']:.4f} fm  fits: " +
                    ", ".join(f"{k.replace('_fit_max_rel_error', '')} {v:.1e}" for k, v in fits.items()))
            if e.get("self_energy_pz"):
                log(f"  atom {e['atom'] + 1}: Pyykko-Zhao {e['self_energy_pz']}")
    if pert is not None:
        pert.base = nmodel
        nmodel = pert
    ctx["nuclear_model"] = nmodel
    args._mol = mol
    if args.method in ("dhf", "dks"):
        from catrina.scf_dirac import DiracSCF
        if args.eri == "auto":
            args.eri = "df" if mol.nao_2c() > 150 else "exact"
            log(f"two-electron integrals: {'density fitting (even-tempered fitting set)' if args.eri == 'df' else 'exact'}"
                f" for the four-component SCF ({mol.nao_2c()} two-component functions; --eri exact/df to choose)")
        d = DiracSCF(mol, xc=args.xc if args.method == "dks" else None, conv=args.conv, max_iter=args.max_iter,
                     grid_level=args.grid_level, log=log, interaction=args.interaction, nuclear_model=nmodel,
                     with_ssss={"full": True}.get(getattr(args, "ssss", "full"), getattr(args, "ssss", "full")),
                     two_electron=getattr(args, "eri", "exact") if getattr(args, "eri", "exact") in ("exact", "cd", "df")
                     else "exact", cd_tau=getattr(args, "cd_tau", 1e-9), auxbasis=getattr(args, "auxbasis", None))
        dm0 = _guess(args, mol, log)
        if dm0 is None and int(mol.spin) != 0:
            # open shell: spin-polarized start, else the aufbau keeps Kramers pairs (O2 triplet 59 mEh too high)
            from catrina.scf_dirac import open_shell_guess
            dm0 = open_shell_guess(mol, log)
        e = d.kernel(dm0=dm0)
        ctx["dirac"] = d
        out = {"method": args.method, "hamiltonian": "Dirac-Coulomb (4c)", "xc": args.xc, "converged": d.converged,
               "iterations": d.iterations, "e_tot": e, "energy_terms": d.energy_terms,
               "n_negative_energy_solutions": d.n_negative_energy,
               "positive_energy_orbital_energies": [float(x) for x in d.mo_energy[d.n_negative_energy:]],
               "history": d.history}
        if getattr(d, "gradient_stalled", None):
            out["gradient_stalled"] = d.gradient_stalled
        if getattr(d, "rescue", None):
            out["scf_rescue"] = dict(d.rescue, method="level shift 0.5-1.0 Eh + density damping 0.4 until |g| < 5e-2")
        if getattr(args, "iqa", None):
            if args.method != "dhf" or args.interaction != "coulomb" or nmodel is not None:
                raise SystemExit("--iqa with four components: --method dhf, Dirac-Coulomb interaction, point nuclei")
            from catrina import iqa as _iqa_mod
            d.e_tot = e
            res_iqa = _iqa_mod.iqa_dirac(mol, d, partition=args.iqa, level=args.iqa_grid, log=log)
            log(_iqa_mod.format_table(res_iqa))
            args._iqa_result = res_iqa
            out["iqa"] = res_iqa.to_dict()
        out["convergence"] = convergence_record(out, d.conv, d.conv_grad,
                                                "stalled_accepted" if getattr(d, "gradient_stalled", None) else None)
        if out["convergence"]["state"] != "converged_strict":
            log(f"SCF convergence state: {out['convergence']['state']} (requested |dE| < "
                f"{out['convergence']['requested']['energy_change_Eh']}, |g| < "
                f"{out['convergence']['requested']['max_gradient']}; reached {out['convergence']['reached']})")
        ctx["out"] = out
        if args.gtensor:
            if mol.nelectron % 2 == 0:
                p.error("--gtensor needs a Kramers doublet (odd number of electrons)")
            from catrina import epr
            _, S4, _ = d.matrices()
            occ = d.mo_coeff[:, d.n_negative_energy:d.n_negative_energy + mol.nelectron]
            gt = epr.g_tensor(mol, occ, S4)
            out["g_tensor"] = {"tensor": gt["g"].tolist(), "principal": gt["principal"].tolist(),
                               "shift_ppm": ((gt["principal"] - 2.0) * 1e6).tolist(),
                               "partner_overlap": gt["partner_overlap"], "note": "four-component, first order, Dirac-Coulomb"}
            log("g tensor principal values: " + ", ".join(f"{x:.7f}" for x in gt["principal"]))
        if args.hyperfine:
            if mol.nelectron % 2 == 0:
                p.error("--hyperfine needs a Kramers doublet (odd number of electrons)")
            from catrina import epr
            _, S4, _ = d.matrices()
            occ = d.mo_coeff[:, d.n_negative_energy:d.n_negative_energy + mol.nelectron]
            atoms = [int(x) - 1 for x in args.hyperfine.split(",")]
            gns = [float(x) for x in args.g_nuclear.split(",")] if args.g_nuclear else [1.0] * len(atoms)
            out["hyperfine"] = {}
            for a, gn in zip(atoms, gns):
                hf_ = epr.a_tensor(mol, occ, S4, a, gn)
                out["hyperfine"][f"{mol.atom_pure_symbol(a)}{a + 1}"] = {
                    "g_nuclear": gn, "A_MHz": hf_["A_MHz"].tolist(), "principal_MHz": hf_["principal_MHz"].tolist(),
                    "isotropic_MHz": hf_["isotropic_MHz"], "parallel_MHz": hf_["parallel_MHz"],
                    "note": "four-component, first order, point-dipole nucleus; " + hf_["note"]}
                log(f"hyperfine {mol.atom_pure_symbol(a)}{a + 1} (g_N = {gn}): A principal = "
                    + ", ".join(f"{x:.4f}" for x in hf_["principal_MHz"]) + f" MHz; along the magnetization axis "
                    f"{hf_['parallel_MHz']:.4f} MHz")
        if getattr(args, "pnmr", ""):
            if mol.nelectron % 2 == 0:
                p.error("--pnmr with dhf/dks needs a Kramers doublet (odd number of electrons)")
            from catrina import epr, pnmr as PN
            _, S4, _ = d.matrices()
            occ = d.mo_coeff[:, d.n_negative_energy:d.n_negative_energy + mol.nelectron]
            from scipy.linalg import polar
            g_sf = np.asarray(epr.g_tensor(mol, occ, S4)["g"])           # g[pseudo-spin, field]
            # the Kramers pseudo-spin frame is arbitrary: rotate it onto the field frame (polar decomposition
            # g = R P), so that g and A are given in the molecular frame; g Z A is unchanged
            Rr, _ = polar(g_sf)
            if np.linalg.det(Rr) < 0:
                Rr = -Rr
            gt = (Rr.T @ g_sf).T                                         # g[field, spin]
            rows = {}
            for a in [int(x) - 1 for x in args.pnmr.split(",")]:
                At = Rr.T @ epr.a_tensor(mol, occ, S4, a, 1.0)["A_MHz"]     # per unit nuclear g, same frame
                res = PN.shielding(gt, At, 1.0, float(args.pnmr_temperature), 0.5, None)
                lab = f"{mol.atom_pure_symbol(a)}{a + 1}"
                rows[lab] = {"sigma_para_iso_ppm": res["isotropic_para_ppm"], "contact_ppm": res["contact_ppm"],
                             "pseudocontact_ppm": res["pseudocontact_ppm"],
                             "sigma_para_ppm": res["sigma_para_ppm"].tolist()}
                log(f"pNMR {lab} (4c, {args.pnmr_temperature:g} K): paramagnetic sigma = "
                    f"{res['isotropic_para_ppm']:.2f} ppm (contact {res['contact_ppm']:.2f}, pseudocontact "
                    f"{res['pseudocontact_ppm']:.2f})")
            out["pnmr"] = {"temperature_K": float(args.pnmr_temperature), "g": np.asarray(gt).tolist(),
                           "nuclei": rows, "note": "four-component g and A of the same Kramers doublet (spin-orbit "
                           "to all orders; Dirac-Coulomb g has no QED anomaly, so g - g_e = -0.0023 appears in the "
                           "pseudocontact part); pseudo-spin frame aligned with the field frame (polar decomposition); the orbital shielding of open-shell 4c states is not available, so "
                           "only the paramagnetic part is given; A transverse components lack core polarization "
                           "for Kramers-unrestricted determinants (see --hyperfine)"}
        if args.nmr:
            from catrina import nmr4c
            d.e_tot = e
            t4, chk = nmr4c.shielding(mol, d)
            iso = [float(np.trace(x) / 3) for x in t4]
            out["nmr_shielding_ppm"] = {"tensors": t4.tolist(), "isotropic": iso, "gauge": "GIAO",
                                        "balance": "restricted magnetic balance", "consistency": chk,
                                        "note": ("four-component DKS, Dirac-Coulomb; XC terms of the London/RMB "
                                                 "basis and multicollinear kernel (catrina.nmr4c_dks)")
                                        if getattr(d, "xc", None) else
                                        "four-component DHF, Dirac-Coulomb; response over positive- and "
                                        "negative-energy spinors (pyscf.prop.nmr.dhf)"}
            for i, v in enumerate(iso):
                log(f"NMR shielding (4c {'DKS' if getattr(d, 'xc', None) else 'DHF'}, RMB, GIAO) {mol.atom_pure_symbol(i)}{i + 1}: {v:.3f} ppm")
    else:
        from catrina.scf_native import NativeSCF
        env = None
        if args.pcm:
            from catrina.solvation import PCMSolvent
            env = PCMSolvent(mol, args.pcm, eps=args.eps, solvent=args.solvent or None)
            log(f"PCM {env.method}: eps = {env.eps}, {len(env.zeta)} surface charges")
        if args.fde:
            if env is not None:
                p.error("--fde and --pcm cannot be combined")
            from catrina import embedding as emb_
            from catrina import molecule as cmol
            from catrina.native import build_pyscf_molecule
            molB = build_pyscf_molecule(cmol.load(args.fde, charge=args.fde_charge), args.basis,
                                        finite_nucleus=not args.point_nucleus)[0]
            fxc = args.fde_xc or (args.xc if args.method in ("rks", "uks") else "lda,vwn")
            if args.freeze_thaw:
                ft = emb_.freeze_and_thaw(mol, molB, args.method, xc=args.xc, fde_xc=fxc, kinetic=args.fde_kinetic,
                                          hamiltonian=args.hamiltonian, conv=args.conv, log=log)
                log(f"freeze-and-thaw total energy {ft['e_tot']:.10f} Eh after {ft['cycles']} cycles")
                out_ft = {"method": f"FDE freeze-and-thaw ({args.method}, nonadditive {fxc} + {args.fde_kinetic})",
                          "e_tot": ft["e_tot"], "energy_A": ft["energy_A"], "energy_B": ft["energy_B"],
                          "history": ft["history"], "note": "no charge transfer between subsystems"}
                outp = Path(args.outdir or ".") / (Path(args.structure).stem + "_fde.json")
                outp.write_text(json.dumps(out_ft, indent=1, default=float))
                log(f"wrote {outp}")
                ctx["out"] = {"converged": True, **out_ft}
                # the standard results file too, so a job (catrina-job) reports the energy like any other step
                name_ = "smiles" if args.structure.startswith("smiles:") else Path(args.structure).stem
                std = Path(args.outdir or Path(args.structure).parent) / f"{name_}_{args.method}_scf.json"
                std.write_text(json.dumps({"converged": True, "method": args.method, "fde_freeze_thaw": out_ft,
                                           "e_tot": ft["e_tot"]}, indent=1, default=float))
                print(f"E = {ft['e_tot']:.12f} Eh  converged=True  -> {std}  (freeze-and-thaw: A + B)")
                return 0
            sB = NativeSCF(molB, args.method, args.hamiltonian, args.xc, conv=args.conv, log=lambda m_: None)
            rB = sB.kernel()
            PB = np.asarray(rB.dm)
            PB = PB[0] + PB[1] if PB.ndim == 3 else PB
            env = emb_.FrozenDensityEmbedding(mol, molB, PB, xc=fxc, kinetic=args.fde_kinetic, grid_level=args.grid_level)
            log(f"FDE: frozen environment {args.fde} (E = {rB.e_tot:.10f} Eh), nonadditive {fxc} + {args.fde_kinetic}")
        from catrina.correlation import DOUBLE_HYBRIDS
        if args.xc and args.xc.lower() in DOUBLE_HYBRIDS:
            if args.method not in ("rks", "uks"):
                raise SystemExit(f"double hybrid {args.xc}: rks or uks references (scalar Hamiltonians)")
            if args.optimize or args.frequencies:
                raise SystemExit("double hybrids: single points only (no analytic gradient of the PT2 part)")
            args._double_hybrid = args.xc.lower()
            args.xc = DOUBLE_HYBRIDS[args._double_hybrid][0]
            log(f"double hybrid {args._double_hybrid.upper()}: SCF with {args.xc}, then the scaled MP2 part")
        s = NativeSCF(mol, args.method, args.hamiltonian, args.xc, args.eri, args.cd_tau, args.auxbasis,
                      args.grid_level, args.conv, args.max_iter, log=log, nuclear_model=nmodel, environment=env)
        if getattr(args, "amfx2c", None):
            if args.hamiltonian not in ("x2c1e", "x2c") or args.method != "ghf" or nmodel is not None:
                raise SystemExit("--amfx2c: two-component X2C (--hamiltonian x2c1e) with --method ghf and a point "
                                 "nucleus (--point-nucleus); the correction is built from Dirac-Hartree-Fock atoms, "
                                 "so a DFT reference would need the functional's own atomic correction (not done)")
            from catrina import amfx2c as _AX
            s.fixed_two_electron = _AX.spin_orbital_correction(mol, args.amfx2c, log)
            log(f"{args.amfx2c}X2C: two-electron scalar and spin-orbit picture-change correction from atomic "
                f"four-component DHF densities added to the two-component Fock matrix (counted once in the energy)")
        if getattr(args, "_file_wavefunction", None) is not None and mol.cart:
            # WFX/WFN files hold uncontracted Cartesian primitives: with heavy atoms (shared exponents, the s-type
            # part of the d/f primitives) the basis is nearly linearly dependent (overlap eigenvalues ~1e-11)
            s.lindep = 1e-7
        if getattr(args, "no_scf", False):
            needs = [o for o in ("nmr", "current_density", "nics", "nics_plane", "magnetizability", "ssc", "hyperfine",
                                 "excited", "polarizability", "correlation", "optimize", "frequencies")
                     if getattr(args, o, None)]
            if needs:
                log(f"--no-scf ignored: {', '.join('--' + n.replace('_', '-') for n in needs)} need the Fock operator "
                    f"and the response of the orbitals; CATRINA converges the SCF in the basis of the file starting "
                    f"from its density and computes them (GIAO response included)")
                r = s.kernel(dm0=_guess(args, mol, log))
            else:
                r = _file_result(args, mol, log)
        else:
            r = s.kernel(dm0=_guess(args, mol, log))
        if getattr(args, "_file_wavefunction", None) is not None and r.iterations:
            log(f"SCF in the basis of {Path(args.structure).name}: {r.iterations} cycles from the file density")
        ctx["result"], ctx["scf"] = r, s
        out = {**r.summary(), "orbital_energies": np.asarray(r.mo_energy).tolist(), "history": r.history}
        if getattr(r, "convergence_note", ""):
            out["convergence_note"] = r.convergence_note
        if args.hamiltonian in ("zora", "zora-so"):
            from catrina import zora_pauli
            out["zora"] = zora_pauli.settings()
        note = getattr(r, "convergence_note", "") or ""
        out["convergence"] = convergence_record(out, getattr(s, "conv", args.conv), getattr(s, "conv_grad", None),
                                                "numerical_floor_accepted" if "numerical floor" in note else None)
        if out["convergence"]["state"] != "converged_strict":
            log(f"SCF convergence state: {out['convergence']['state']} (requested |dE| < "
                f"{out['convergence']['requested']['energy_change_Eh']}, |g| < "
                f"{out['convergence']['requested']['max_gradient']}; reached {out['convergence']['reached']})")
        ctx["out"] = out
        if getattr(args, "_double_hybrid", None):
            from catrina.correlation import double_hybrid_pt2
            dh = double_hybrid_pt2(args, mol, ctx, log)
            out["double_hybrid"] = dh
            out["e_tot_ks_part"] = out["e_tot"]
            out["e_tot"] = dh["e_total"]
        from catrina.electronic_state import _pc_label
        out["four_component_representation"] = _pc_label(args.hamiltonian)
        if args.fde:
            out["fde"] = {"environment": args.fde, "interaction_energy": s.e_environment,
                          "interaction_constant_part": env.e_constant,
                          "note": "e_tot is E_A + E_int (electrostatics with the nuclei and the density of the "
                          "environment, nonadditive xc and kinetic energy) without the environment's own energy E_B"}
            log(f"FDE: interaction energy E_int = {s.e_environment:.10f} Eh (of which {env.e_constant:.10f} Eh "
                f"does not depend on the density of A); E_A + E_int = {r.e_tot:.10f} Eh")
        elif env is not None:
            out["solvation"] = {"model": env.method, "eps": env.eps, "polarization_energy": s.e_environment,
                                "surface_charge": float(np.sum(env.q))}
            log(f"PCM polarization energy = {s.e_environment:.10f} Eh, total surface charge {np.sum(env.q):+.5f}")
        if args.excited > 0:
            out["excited_states"] = _excited(args, s, r, log)
        if args.polarizability and args.method in ("rhf", "rks") and args.hamiltonian == "nr" and nmodel is None:
            from catrina.properties import polarizability_response
            a = polarizability_response(s, r)
            out["polarizability_au"] = {"tensor": a.tolist(), "isotropic": float(np.trace(a) / 3), "method": "analytic response"}
            log(f"static polarizability (isotropic) = {np.trace(a) / 3:.6f} au")
        if args.nmr:
            from catrina.nmr import shielding, isotropic
            from catrina.currents import CPHF_HISTORY, cphf_summary
            h0 = len(CPHF_HISTORY)
            t = shielding(s, r)
            out["nmr_shielding_ppm"] = {"tensors": t.tolist(), "isotropic": isotropic(t).tolist(), "gauge": "GIAO",
                                        "cphf": cphf_summary(h0)}
            if getattr(s, "kind", "") == "u":
                out["nmr_shielding_ppm"]["note"] = ("open shell: orbital shielding only; the contact and "
                                                    "pseudocontact (paramagnetic) shifts are not included")
            for i, v in enumerate(isotropic(t)):
                log(f"NMR shielding {mol.atom_pure_symbol(i)}{i + 1}: {v:.3f} ppm")
        if args.nics or args.nics_plane or args.magnetizability or args.ssc or (
                (args.hyperfine or args.pnmr) and args.method in ("uhf", "uks")):
            from catrina.currents import CPHF_HISTORY, cphf_summary
            h0 = len(CPHF_HISTORY)
            out.update(_magnetic(args, mol, ctx, log))
            if cphf_summary(h0):
                out["magnetic_cphf"] = cphf_summary(h0)
        if args.ibo:
            from catrina import orbital_analysis as oa
            Cocc = np.asarray(r.mo_coeff)
            if Cocc.ndim == 3:
                p.error("--ibo: closed-shell (rhf/rks) or generalized (ghf/gks) states")
            Cocc = Cocc[:, np.asarray(r.mo_occ) > 0]
            C_ibo, info = oa.ibo(mol, Cocc)
            out["ibo"] = {"iao_charges": oa.iao_charges(mol, Cocc).tolist(), "functional": info["functional"],
                          "atomic_populations": info["atomic_populations"].tolist(),
                          "converged": info.get("converged", True), "iterations": info["iterations"],
                          "max_gradient": info["max_gradient"]}
            if not info.get("converged", True):
                log(f"IBO localization did not converge: max gradient {info['max_gradient']:.1e} > "
                    f"{info.get('gradient_tolerance', 0):.0e} after {info['iterations']} iterations (orbitals kept, "
                    f"flagged in the JSON)")
            log("IAO charges: " + ", ".join(f"{mol.atom_pure_symbol(i)}{i + 1} {q:+.4f}"
                                            for i, q in enumerate(out["ibo"]["iao_charges"])))
        if args.aromaticity:
            from catrina import chemical_indices as ci
            ring = [int(x) - 1 for x in args.aromaticity.split(",")]
            if len(ring) < 3 or min(ring) < 0 or max(ring) >= mol.natm or len(set(ring)) != len(ring):
                p.error(f"--aromaticity needs at least three different atom numbers between 1 and {mol.natm} "
                        f"(the ring, in order); got {args.aromaticity}")
            si = ci.sharing_indices(mol, np.asarray(r.dm), ci.fuzzy_aoms(mol, args.partition))
            res = {"ring": [x + 1 for x in ring], "partition": args.partition, "Iring": si.iring(ring),
                   "MCI": si.mci(ring), "DI": si.di().tolist(), "LI": si.li().tolist()}
            if len(ring) == 6:
                res["PDI"] = si.pdi(ring)
            try:
                res["HOMA"] = ci.homa(mol, ring)
            except KeyError:
                pass
            out["aromaticity"] = res
            log(f"aromaticity ({args.partition} atoms): Iring = {res['Iring']:.5f}, MCI = {res['MCI']:.5f}"
                + (f", PDI = {res['PDI']:.5f}" if "PDI" in res else "") + (f", HOMA = {res['HOMA']:.4f}" if "HOMA" in res else ""))
        if args.iqa:
            out["iqa"] = _iqa(args, mol, r, nmodel, env, log)
        if args.pauli:
            if args.method not in ("rhf", "rks") or args.hamiltonian != "nr":
                p.error("--pauli is first-order perturbation theory on a nonrelativistic rhf/rks state")
            from catrina.zora_pauli import pauli_first_order
            out["pauli_first_order"] = {**pauli_first_order(mol, np.asarray(r.dm)),
                                        "nature": "first-order perturbative energy correction (mass-velocity + Darwin) on "
                                                  "the nonrelativistic density; not a variational Hamiltonian, no Pauli "
                                                  "state or density is produced"}
            log("first-order Pauli: " + json.dumps(out["pauli_first_order"]))
        if args.method in ("rhf", "rks", "uhf", "uks"):
            from pyscf.tools import molden
            outdir = Path(args.outdir or Path(args.structure).parent if not args.structure.startswith("smiles:") else ".")
            mf_path = outdir / (Path(args.structure).stem + "_scf.molden")
            with open(mf_path, "w") as fh:
                molden.header(mol, fh)
                if r.mo_coeff.ndim == 3:
                    molden.orbital_coeff(mol, fh, r.mo_coeff[0], ene=r.mo_energy[0], occ=r.mo_occ[0], spin="Alpha")
                    molden.orbital_coeff(mol, fh, r.mo_coeff[1], ene=r.mo_energy[1], occ=r.mo_occ[1], spin="Beta")
                else:
                    molden.orbital_coeff(mol, fh, r.mo_coeff, ene=r.mo_energy, occ=r.mo_occ)
            out["molden"] = str(mf_path)
    if pert is not None:
        out["e_tot"] += pert.energy_classical()
        out["external_perturbation"] = {"field_au": pert.field.tolist(), "point_charges": len(pert.charges),
                                        "classical_energy": pert.energy_classical()}
        log(f"external field {pert.field.tolist()} au, {len(pert.charges)} point charges: nuclei-charges (and "
            f"nuclei-field) energy {pert.energy_classical():+.10f} Eh, added to the SCF energy below")
    if args.polarizability and "polarizability_au" not in out:
        from catrina.properties import polarizability_finite_field
        a = polarizability_finite_field(mol, {"method": args.method, "xc": args.xc, "eri": args.eri,
                                              "hamiltonian": "dc" if args.method in ("dhf", "dks") else args.hamiltonian},
                                        base=nmodel)
        out["polarizability_au"] = {"tensor": a.tolist(), "isotropic": float(np.trace(a) / 3), "method": "finite field"}
        log(f"static polarizability (isotropic, finite field) = {np.trace(a) / 3:.6f} au")
    if args.efg:
        from catrina import electronic_state as es
        from catrina.properties import efg
        spec = {"method": args.method, "xc": args.xc, "eri": args.eri,
                "hamiltonian": "dc" if args.method in ("dhf", "dks") else args.hamiltonian}
        st = es.run_state(mol, spec, conv=args.conv, nuclear_model=nmodel)
        rows = []
        for a in range(mol.natm):
            V = efg(mol, st.dm4, a)
            w = np.linalg.eigvalsh(V); w = w[np.argsort(np.abs(w))]
            eta = float((w[0] - w[1]) / w[2]) if abs(w[2]) > 1e-12 else 0.0
            rows.append({"atom": mol.atom_pure_symbol(a) + str(a + 1), "tensor_au": V.tolist(), "Vzz_au": float(w[2]), "eta": eta})
            log(f"EFG {rows[-1]['atom']}: Vzz = {w[2]:.6f} au, eta = {eta:.4f}")
        out["efg"] = {"picture_change": st.provenance["picture_change"], "nuclei": rows}
    try:
        _print_orbitals(args, mol, out, log)
    except Exception as exc:
        log(f"(orbital energy table not available: {exc})")
    if args.optimize or args.frequencies:
        out["geometry"] = _geometry(args, mol, log)
    if args.md > 0:
        from catrina import dynamics as dy
        spec = {"method": args.method, "xc": args.xc, "eri": args.eri,
                "hamiltonian": "dc" if args.method in ("dhf", "dks") else args.hamiltonian}
        tr = dy.run_bomd(mol, spec, steps=args.md, dt=args.dt, T0=args.temperature or None,
                         thermostat_T=args.temperature if args.thermostat else None,
                         thermostat=args.thermostat or "bussi", tau=args.tau, log=log)
        outdir = Path(args.outdir or (Path(args.structure).parent if not args.structure.startswith("smiles:") else "."))
        xyz = outdir / (Path(args.structure).stem + "_md.xyz")
        dy.write_xyz(mol, tr, xyz)
        out["md"] = {"trajectory": str(xyz), "dt_au": args.dt, "epot": tr["epot"], "ekin": tr["ekin"],
                     "etot": tr["etot"], "temperature_K": tr["temperature"]}
    if args.fukui:
        out["fukui"] = _fukui(args, mol, log)
    if args.elf_basins:
        from catrina import electronic_state as es
        from catrina.elf_topology import analyse
        meth = args.method
        spec = {"method": meth, "xc": args.xc, "hamiltonian": "dc" if meth in ("dhf", "dks") else args.hamiltonian,
                "eri": args.eri}
        st = es.run_state(mol, spec, conv=args.conv, grid_level=args.grid_level)
        out["elf_topology"] = analyse(mol, st.dm4)
        for b in out["elf_topology"]["basins"]:
            log(f"ELF basin {b['type']:<14s} population {b['population']:.3f} e   ELF(attractor) {b['elf']:.3f}")
    if args.natural_orbitals:
        out["natural_orbitals"] = _natural_orbitals(args, mol, ctx.get("result"), log, ctx.get("nuclear_model"))
    if args.correlation:
        from catrina import correlation
        ms = [c_.strip() for c_ in args.correlation.split(",") if c_.strip()]
        if len(ms) == 1:
            out["correlation"] = correlation.run(args, mol, ctx, log)
        else:                       # several methods on one SCF reference (benchmark matrices): failures are kept
            import copy
            allr = {}
            for cm_ in ms:
                a2 = copy.copy(args)
                a2.correlation = cm_
                try:
                    allr[cm_] = correlation.run(a2, mol, ctx, log)
                except (SystemExit, Exception) as exc:
                    allr[cm_] = {"method": cm_, "error": f"{type(exc).__name__}: {exc}"}
                    log(f"correlation {cm_.upper()}: FAILED ({type(exc).__name__}: {exc})")
            out["correlation_methods"] = allr
            good = [allr[k_] for k_ in ms if "error" not in allr[k_]]
            if good:
                out["correlation"] = good[-1]
    if ctx.get("correlated_natural_orbitals") is not None and not getattr(args, "no_wavefunction_files", False):
        try:
            out["natural_orbital_files"] = _write_correlated_nos(args, mol, ctx, out, log)
        except Exception as exc:
            log(f"(correlated natural orbitals not written: {type(exc).__name__}: {exc})")
    if getattr(args, "wfx", False) and args.method in ("dhf", "dks"):
        from catrina import wfn_fields as WF
        from catrina.bonding import occupied_orbitals_4c
        outdir = Path(args.outdir or Path(args.structure).parent if not args.structure.startswith("smiles:") else ".")
        stem = Path(args.structure).stem + f"_{args.method}"
        C4, o4, e4 = occupied_orbitals_4c(mol, ctx, args)
        folder = outdir / f"{stem}_wavefunction"
        out["wavefunction_export"] = WF.export_anderson_4c(
            mol, C4, o4, e4, out["e_tot"], folder, stem,
            f"{stem}: positive-energy 4c spinors (Anderson GKS components), CATRINA catrina-scf "
            f"{args.method.upper()} {args.interaction}" + (" + QED" if getattr(args, "qed", False) else ""))
        log(f"wave function written: {folder}/ (4c, Anderson GKS-component convention: "
            + ", ".join(out["wavefunction_export"]["files"]) + ")")
    if getattr(args, "wfx", False) and args.method in ("rhf", "rks", "uhf", "uks", "ghf", "gks"):
        outdir = Path(args.outdir or Path(args.structure).parent if not args.structure.startswith("smiles:") else ".")
        out["wavefunction_export"] = _export_wavefunction(args, mol, r, outdir, Path(args.structure).stem
                                                          + f"_{args.method}", log)
    if getattr(args, "current_density", False) or getattr(args, "ring_current", ""):
        from catrina.currents import CPHF_HISTORY, cphf_summary
        h0 = len(CPHF_HISTORY)
        out["current_density"] = _current_density(args, mol, ctx, log)
        cs = cphf_summary(h0)
        if cs and isinstance(out["current_density"], dict):
            out["current_density"]["cphf"] = cs
            log(f"current density CPHF: {cs['solves']} solves, largest relative residual "
                f"{cs['max_relative_residual']:.1e} (tolerance {cs['tolerance']:.0e})"
                + ("" if cs["converged"] else "  ** NOT CONVERGED (kept by CATRINA_ALLOW_UNCONVERGED) **"))
            if cs.get("indefinite_hessian"):
                log("WARNING: " + cs["note"])
    if any(getattr(args, f"aim_{k}", False) for k in ("ehrenfest", "feynman", "ias", "ids", "all")):
        args.aim_properties = True
    if getattr(args, "aim_properties", False) and not getattr(args, "bond_analysis", None):
        args.bond_analysis = "1,2"
    if getattr(args, "bond_analysis", None):
        from catrina import bonding
        ij = [int(t) - 1 for t in args.bond_analysis.split(",")]
        od, nm_ = _outdir_name(args)
        e_mol = (out.get("correlation") or {}).get("e_total", out.get("e_final", out.get("e_tot")))
        res_b = bonding.analyse_dimer(mol, ctx, args, ij[0], ij[1], maps=True,
                                      outstem=str(od / f"{nm_}_{args.method}"), log=log, e_mol=e_mol)
        out["bond_analysis"] = res_b
    if int(getattr(args, "orbital_images", 0) or 0) > 0:
        from catrina import orbital_images
        od, nm_ = _outdir_name(args)
        try:
            out["orbital_images"] = orbital_images.write(mol, ctx, args, od, f"{nm_}_{args.method}",
                                                         k=int(args.orbital_images), plane=args.orbital_plane,
                                                         log=log)
        except Exception as exc:
            log(f"orbital images: not made ({type(exc).__name__}: {exc})")
            out["orbital_images"] = {"error": f"{type(exc).__name__}: {exc}"}
    if getattr(args, "dispersion", None):
        out["dispersion"] = _dispersion(args, mol, out, log)
    if getattr(args, "charges", None):
        from catrina import bonding, charges as _ch
        sch = list(_ch.SCHEMES) if args.charges.strip().lower() == "all" else \
            [x.strip().lower() for x in args.charges.split(",") if x.strip()]
        bad = [x for x in sch if x not in _ch.SCHEMES]
        if bad:
            p.error(f"--charges: unknown scheme(s) {bad}; choose from {', '.join(_ch.SCHEMES)} or all")
        aim_exact = None
        part = (out.get("bond_analysis") or {}).get("partition") or {}
        if mol.natm == 2 and "N_A" in part:
            aim_exact = [mol.atom_charge(0) - part["N_A"], mol.atom_charge(1) - part["N_B"]]
        C4c, occc, _e = bonding.occupied_orbitals_4c(mol, ctx, args)
        tq = time.perf_counter()
        resq = _ch.compute(mol, C4c, occc, sch, aim_exact=aim_exact, log=log)
        resq["seconds"] = time.perf_counter() - tq
        out["charges"] = resq
        for line in _ch.report_lines(mol, resq):
            log(line)
    if args.recoil:
        out["nuclear_recoil"] = _recoil(args, mol, ctx, log)
    out["seconds"] = time.perf_counter() - t0
    out["molecule"] = m.to_dict()
    out["basis_provenance"] = bprov
    out["nuclear_model"] = nuc
    if nmodel is not None:
        _nq = getattr(nmodel, "report", None) or getattr(getattr(nmodel, "base", None), "report", None)
        if _nq:      # only when a finite nucleus / QED potential was actually requested
            out["nuclear_model_qed"] = _nq
    outdir = Path(args.outdir) if args.outdir else (Path(args.structure).parent if not args.structure.startswith("smiles:") else Path("."))
    outdir.mkdir(parents=True, exist_ok=True)
    name = "smiles" if args.structure.startswith("smiles:") else Path(args.structure).stem
    path = outdir / f"{name}_{args.method}_scf.json"
    try:
        out["checkpoint"] = str(_write_checkpoint(args, mol, ctx, out, outdir / f"{name}_{args.method}.cchk"))
        log(f"checkpoint (restart file): {out['checkpoint']}")
    except Exception as exc:                                    # the checkpoint never fails a finished run
        log(f"checkpoint not written: {type(exc).__name__}: {exc}")
    # e_tot is the SCF energy at the input geometry; e_final is the number to use: the optimized SCF energy when
    # the geometry was optimized (geometry.optimization.energy), otherwise e_tot
    _opt = (out.get("geometry") or {}).get("optimization") or {}
    out["e_final"] = _opt.get("energy", out.get("e_tot")) if isinstance(_opt, dict) else out.get("e_tot")
    path.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    ctx["out"], ctx["json"] = out, path
    where = "  (SCF at the input geometry; the optimized energy is printed above)" if args.optimize else ""
    print(f"E = {out['e_tot']:.12f} Eh  converged={out['converged']}  -> {path}{where}")
    return 0 if out["converged"] else 2


if __name__ == "__main__":
    sys.exit(main())
