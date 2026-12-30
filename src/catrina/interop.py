"""Exchange formats: TREXIO (Posenitskiy et al., J. Chem. Phys. 158, 174801 (2023)) and QCSchema (MolSSI;
Smith et al., WIREs Comput. Mol. Sci. 11, e1491 (2021)).

TREXIO files are written by PySCF's writer (pyscf.tools.trexio) from any wave function CATRINA reads
(catrina.wavefunction_io: gbw, fchk, molden, wfx, CATRINA's own JSON/Molden, ...). The check does not trust the
writer: ``trexio_energy`` opens the file with the TREXIO library alone and rebuilds the SCF energy from what the
file holds (MO coefficients and occupations, AO one- and two-electron integrals, nuclear repulsion), so a file
that another program would misread is caught here.

QCSchema: ``qcschema_result`` turns a catrina-scf result (``*_scf.json``, which carries its molecule) into an AtomicResult
dictionary, and ``validate_qcschema`` checks it with MolSSI's own models (qcelemental) when they are installed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BOHR_IN_ANGSTROM = 0.529177210903


def _mf_from_wavefunction(wf):
    """A PySCF mean-field object that carries the orbitals of a catrina.wavefunction_io.Wavefunction."""
    from pyscf import scf
    mol = wf.mol
    if len(wf.C) == 1:
        mf = scf.RHF(mol)
        mf.mo_coeff = np.asarray(wf.C[0])
        mf.mo_occ = np.asarray(wf.occ[0], float)[:mf.mo_coeff.shape[1]]
        e = np.asarray(wf.energies[0], float)
        mf.mo_energy = e[:mf.mo_coeff.shape[1]] if len(e) >= mf.mo_coeff.shape[1] else np.zeros(mf.mo_coeff.shape[1])
    else:
        mf = scf.UHF(mol)
        n = min(np.asarray(wf.C[0]).shape[1], np.asarray(wf.C[1]).shape[1])
        mf.mo_coeff = np.array([np.asarray(wf.C[0])[:, :n], np.asarray(wf.C[1])[:, :n]])
        mf.mo_occ = np.array([np.asarray(wf.occ[0], float)[:n], np.asarray(wf.occ[1], float)[:n]])
        es = []
        for e in wf.energies[:2]:
            e = np.asarray(e, float)
            es.append(e[:n] if len(e) >= n else np.zeros(n))
        mf.mo_energy = np.array(es)
    mf.converged = True
    dm = mf.make_rdm1()
    mf.e_tot = float(mf.energy_tot(dm=dm))
    return mf


def write_trexio(wf, path, integrals=True, source=None):
    """Write geometry, basis, orbitals (and, with integrals, the AO 1e/2e integrals) to a TREXIO HDF5 file, with
    the PySCF 2.15.1 writer vendored in catrina._pyscf_trexio (pyscf-forge replaces PySCF's own)."""
    from catrina import _pyscf_trexio as T
    mf = _mf_from_wavefunction(wf)
    T.to_trexio(mf, str(path), backend="h5", write_ao_eri=bool(integrals))
    return mf


def trexio_energy(path):
    """SCF energy rebuilt from the TREXIO file alone (TREXIO library, no PySCF): E = E_nn + sum_s Tr[D_s h]
    + 1/2 sum_s Tr[D_s (J - K_s)] with D_s from the MO coefficients and occupations of the file, the integrals
    read as TREXIO's physicist-notation <ij|kl>."""
    import trexio
    f = trexio.File(str(path), "r", trexio.TREXIO_AUTO)
    try:
        enn = float(trexio.read_nucleus_repulsion(f))
        nao = int(trexio.read_ao_num(f))
        C = np.asarray(trexio.read_mo_coefficient(f))            # (mo_num, ao_num)
        occ = np.asarray(trexio.read_mo_occupation(f))
        spin = np.asarray(trexio.read_mo_spin(f)) if trexio.has_mo_spin(f) else np.zeros(len(occ), int)
        h = np.asarray(trexio.read_ao_1e_int_core_hamiltonian(f))
        S = np.asarray(trexio.read_ao_1e_int_overlap(f))
        n = int(trexio.read_ao_2e_int_eri_size(f))
        idx, val, _, _ = trexio.read_ao_2e_int_eri(f, 0, n)
    finally:
        f.close()
    eri = np.zeros((nao,) * 4)
    for (i, j, k, l), v in zip(np.asarray(idx), np.asarray(val)):
        # TREXIO stores physicist <ij|kl> = chemist (ik|jl); fill every permutation of the real (ik|jl), since
        # the file may hold only a symmetry-unique subset
        a, b, c, d = i, k, j, l
        for p_, q_, r_, s_ in ((a, b, c, d), (b, a, c, d), (a, b, d, c), (b, a, d, c),
                               (c, d, a, b), (d, c, a, b), (c, d, b, a), (d, c, b, a)):
            eri[p_, q_, r_, s_] = v
    unrestricted = len(set(spin.tolist())) > 1
    Ds = []
    if unrestricted:
        for s in (0, 1):
            m = spin == s
            Cs = C[m]
            Ds.append(Cs.T @ np.diag(occ[m]) @ Cs)
    else:
        D = C.T @ np.diag(occ) @ C
        Ds = [D / 2, D / 2]
    Dt = Ds[0] + Ds[1]
    J = np.einsum("ijkl,kl->ij", eri, Dt)
    e = enn + float(np.sum(Dt * h))
    for Dsp in Ds:
        K = np.einsum("ikjl,kl->ij", eri, Dsp)
        e += 0.5 * float(np.sum(Dsp * (J - K)))
    # orthonormality of the stored orbitals in the stored overlap: the basis and the coefficients agree
    worst = 0.0
    for s in ((0, 1) if unrestricted else (0,)):
        Cs = C[spin == s] if unrestricted else C
        worst = max(worst, float(np.abs(Cs @ S @ Cs.T - np.eye(len(Cs))).max()))
    return {"e_tot": e, "nuclear_repulsion": enn, "orthonormality_error": worst, "ao_num": nao,
            "mo_num": int(C.shape[0]), "unrestricted": bool(unrestricted)}


# ------------------------------------------------------------------------------------------------ QCSchema
def qcschema_result(scf_json):
    """AtomicResult (QCSchema v1) dictionary from a catrina-scf result file (it carries its molecule)."""
    from catrina import __version__ as cv
    r = json.loads(Path(scf_json).read_text())
    m = r.get("molecule")
    if not isinstance(m, dict) or "coords_bohr" not in m:
        raise SystemExit(f"qcschema: {scf_json} carries no molecule (not a catrina-scf result?)")
    method = str(r.get("method", "")).lower()
    xc = r.get("xc")
    basis = sorted({v.get("basis", "?") for v in (r.get("basis_provenance") or {}).get("elements", {}).values()})
    e = float(r["e_tot"])
    props = {"return_energy": e, "scf_total_energy": e, "scf_iterations": int(r.get("iterations", 0) or 0)}
    if r.get("e_nuc") is not None:
        props["nuclear_repulsion_energy"] = float(r["e_nuc"])
    if r.get("e_one") is not None:
        props["scf_one_electron_energy"] = float(r["e_one"])
    if r.get("e_coul") is not None and r.get("e_exch") is not None:
        props["scf_two_electron_energy"] = float(r["e_coul"]) + float(r["e_exch"])
    if r.get("e_xc") not in (None, 0, 0.0):
        props["scf_xc_energy"] = float(r["e_xc"])
    return {
        "schema_name": "qcschema_output", "schema_version": 1,
        "molecule": {"schema_name": "qcschema_molecule", "schema_version": 2, "symbols": list(m["symbols"]),
                     "geometry": np.asarray(m["coords_bohr"], float).ravel().tolist(),
                     "molecular_charge": float(m.get("charge", 0) or 0),
                     "molecular_multiplicity": int(m.get("multiplicity", 1) or 1)},
        "driver": "energy",
        "model": {"method": (xc if xc else method) or "unknown", "basis": "/".join(basis) or "unknown"},
        "keywords": {"hamiltonian": r.get("hamiltonian", "nr"), "catrina_method": method},
        "provenance": {"creator": "CATRINA", "version": str(cv), "routine": "catrina-scf"},
        "properties": props, "return_result": e, "success": bool(r.get("converged", True)),
        "extras": {"catrina_result_file": str(scf_json)},
    }


def validate_qcschema(d):
    """Validate an AtomicResult dictionary with qcelemental's models; returns the model or raises."""
    try:
        from qcelemental.models import AtomicResult
    except ImportError as exc:                                  # qcelemental is optional
        raise RuntimeError("qcelemental is not installed: pip install qcelemental to validate QCSchema") from exc
    return AtomicResult(**d)

