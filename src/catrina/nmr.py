"""NMR shielding tensors of closed-shell RHF/RKS states of CATRINA's own SCF (nonrelativistic), with gauge-
including atomic orbitals (GIAO, London 1937; Ditchfield 1974; Wolinski, Hinton & Pulay 1990) or a common
gauge origin.

sigma_N = sigma^dia + sigma^para (in units of alpha^2 = 1/c^2, reported in ppm):
  * diamagnetic: Tr[D h^{11}] with h^{11} the second-order (B, m_N) operator, a11 and, for GIAO, a01 terms;
  * paramagnetic: 2 Tr[D^{10} h^{01}_i], h^{01} = PSO operator (r_N x p)/r_N^3 (imaginary part), and D^{10} from
    the first-order orbitals U^B of the coupled-perturbed SCF for the purely imaginary magnetic perturbation:
        (e_a - e_i) U_ai + [v(D^{10})]_ai = -(h^{10}_ai - S^{10}_ai e_i),     U_ij = -S^{10}_ij / 2,
    where for an antisymmetric first-order density only exchange responds: v = -a_x/2 K[D^{10}] (pure density
    functionals: uncoupled). For GIAO h^{10} includes the field derivative of the Fock operator,
    h^{10} = -1/2 <i r x p> + J^{10} - a_x/2 K^{10} - <nuc>^{10} - <kin>^{10} - V_xc^{10} (London integrals).

The one- and two-electron London/PSO integrals come from libcint; the CPHF equations, the response and the
assembly are CATRINA's.
"""
from __future__ import annotations

import numpy as np


def _giao_jk(mol, dm):
    """London-orbital J10, K10 of one AO density, or of a stack (ndm, n, n) in one pass over the integrals."""
    from pyscf.scf import _vhf
    vj, vk = _vhf.direct_mapdm(mol._add_suffix("int2e_ig1"), "a4ij", ("lk->s1ij", "jk->s1il"),
                               np.ascontiguousarray(dm), 3, mol._atm, mol._bas, mol._env)
    vk = vk - np.swapaxes(vk, -1, -2)                       # antisymmetric (imaginary) London exchange
    return -vj, -vk


def vxc_giao(scf_obj, dm0, block=4096):
    """London-orbital field derivative of the exchange-correlation matrix (LDA and GGA):
    V^{10}_mu,nu = int w [v_rho chi_mu + 2 v_sigma grad rho . grad chi_mu] (dchi_nu/dB) - (mu <-> nu),
    with dchi/dB the GIAO derivative (libcint GTOval_ig, and GTOval_ipig for its gradient)."""
    from pyscf.dft import numint
    mol, ni, grids, xc = scf_obj.mol, scf_obj.ni, scf_obj.grids, scf_obj.xc
    xctype = ni._xc_type(xc)
    if xctype not in ("LDA", "GGA"):
        raise NotImplementedError("GIAO exchange-correlation term for meta-GGA functionals")
    n = mol.nao_nr()
    vmat = np.zeros((3, n, n))
    for i0 in range(0, len(grids.weights), block):
        P, w = grids.coords[i0:i0 + block], grids.weights[i0:i0 + block]
        ao = numint.eval_ao(mol, P, deriv=1 if xctype == "GGA" else 0)
        rho = numint.eval_rho(mol, ao, dm0, xctype=xctype)
        vxc = ni.eval_xc_eff(xc, rho, deriv=1, xctype=xctype)[1]
        giao = mol.eval_gto("GTOval_ig", P, comp=3)
        if xctype == "LDA":
            aow = ao * (w * vxc[0])[:, None]
            for k in range(3):
                vmat[k] += aow.T @ giao[k]
        else:
            # vxc from eval_xc_eff is the derivative w.r.t. (rho, grad rho): [v_rho, dE/d grad rho]
            wv = vxc[:4] * w[None, :]
            aow = np.einsum("npi,np->pi", ao[:4], wv, optimize=True)
            for k in range(3):
                vmat[k] += aow.T @ giao[k]
            gg = mol.eval_gto("GTOval_ipig", P, comp=9).reshape(3, 3, len(P), n)   # [d/dx_a][B_k]
            for k in range(3):
                aow = sum(gg[a, k] * wv[1 + a][:, None] for a in range(3))
                vmat[k] += ao[0].T @ aow
    return vmat - vmat.transpose(0, 2, 1)


def vxc_giao_u(scf_obj, dms, block=4096):
    """vxc_giao for a spin-polarized LDA/GGA functional: (2, 3, n, n), one set per spin, from (rho_alpha, rho_beta)."""
    from pyscf.dft import numint
    mol, ni, grids, xc = scf_obj.mol, scf_obj.ni, scf_obj.grids, scf_obj.xc
    xctype = ni._xc_type(xc)
    if xctype not in ("LDA", "GGA"):
        raise NotImplementedError("GIAO exchange-correlation term for meta-GGA functionals")
    n = mol.nao_nr()
    vmat = np.zeros((2, 3, n, n))
    for i0 in range(0, len(grids.weights), block):
        P, w = grids.coords[i0:i0 + block], grids.weights[i0:i0 + block]
        ao = numint.eval_ao(mol, P, deriv=1 if xctype == "GGA" else 0)
        rho = np.array([numint.eval_rho(mol, ao, dms[k], xctype=xctype) for k in range(2)])
        vxc = ni.eval_xc_eff(xc, rho, deriv=1, xctype=xctype, spin=1)[1]     # (2, nvar, p)
        giao = mol.eval_gto("GTOval_ig", P, comp=3)
        gg = mol.eval_gto("GTOval_ipig", P, comp=9).reshape(3, 3, len(P), n) if xctype == "GGA" else None
        for sp in range(2):
            if xctype == "LDA":
                aow = (ao if ao.ndim == 2 else ao[0]) * (w * vxc[sp][0])[:, None]
                for k in range(3):
                    vmat[sp, k] += aow.T @ giao[k]
            else:
                wv = vxc[sp][:4] * w[None, :]
                aow = np.einsum("npi,np->pi", ao[:4], wv, optimize=True)
                for k in range(3):
                    vmat[sp, k] += aow.T @ giao[k]
                    vmat[sp, k] += ao[0].T @ sum(gg[a, k] * wv[1 + a][:, None] for a in range(3))
    return vmat - vmat.transpose(0, 1, 3, 2)


def shielding(scf_obj, result, gauge="giao", nuclei=None, points=None):
    """Shielding tensors (ppm) at the nuclei, or at arbitrary points (bohr; nucleus-independent chemical
    shifts: NICS = -sigma at a point, Schleyer et al., J. Am. Chem. Soc. 118, 6317 (1996))."""
    mol = scf_obj.mol
    if scf_obj.kind == "u" and scf_obj.hamiltonian == "nr":
        return _shielding_open_shell(scf_obj, result, gauge, nuclei, points)
    if scf_obj.kind != "r" or scf_obj.hamiltonian != "nr":
        raise NotImplementedError("NMR shielding: nonrelativistic rhf/rks/uhf/uks states")
    nuclei = range(mol.natm) if nuclei is None else nuclei
    sites = [mol.atom_coord(n) for n in nuclei] if points is None else [np.asarray(p, float) for p in points]
    C, e, occ = np.asarray(result.mo_coeff), np.asarray(result.mo_energy), np.asarray(result.mo_occ)
    dm0 = np.asarray(result.dm)
    o, v = occ > 0, occ == 0
    Co, Cv = C[:, o], C[:, v]
    eo, ev = e[o], e[v]
    ax = scf_obj.ax
    if gauge == "giao":
        h10 = -0.5 * mol.intor("int1e_giao_irjxp", 3)
        vj, vk = _giao_jk(mol, dm0)
        h10 = h10 + vj - 0.5 * ax * vk
        if scf_obj.dft:
            h10 = h10 - vxc_giao(scf_obj, dm0)          # same sign as the other local potential (nuclei)
        h10 = h10 - mol.intor_asymmetric("int1e_ignuc", 3) - mol.intor("int1e_igkin", 3)
        s10 = -mol.intor_asymmetric("int1e_igovlp", 3)
    else:
        origin = np.asarray(gauge, float)
        with mol.with_common_origin(origin):
            h10 = -0.5 * mol.intor("int1e_cg_irxp", 3)
        s10 = np.zeros_like(h10)
    h1 = np.einsum("xpq,pi,qj->xij", h10, C, Co, optimize=True)
    s1 = np.einsum("xpq,pi,qj->xij", s10, C, Co, optimize=True)
    nocc = Co.shape[1]
    # uncoupled guess and coupled solution for the virtual-occupied block
    rhs = -(h1[:, v] - s1[:, v] * eo[None, None, :])
    D = ev[:, None] - eo[None, :]
    U = np.zeros((3, C.shape[1], nocc))
    U[:, o] = -0.5 * s1[:, o]

    def response(Uvo, Uoo):
        x = np.zeros((C.shape[1], nocc)); x[v] = Uvo; x[o] = Uoo
        d1 = C @ (2 * x) @ Co.T
        d1 = d1 - d1.T
        if ax == 0:
            return np.zeros_like(Uvo)
        _, K = scf_obj.eri.jk(d1)
        return (Cv.T @ (-0.5 * ax * K) @ Co)
    from catrina.currents import solve_cphf
    for k in range(3):
        base = response(np.zeros_like(D), U[k, o])               # response of the fixed occupied-occupied part
        U[k, v] = solve_cphf(lambda x: response(x, np.zeros((nocc, nocc))), D, rhs[k] - base, ax == 0)
    unit = (1.0 / scf_obj._c() ** 2 if hasattr(scf_obj, "_c") else None)
    from pyscf.data import nist
    ppm = nist.ALPHA ** 2 * 1e6
    out = []
    dm10 = np.array([C @ (2 * U[k]) @ Co.T for k in range(3)])
    for site in sites:
        with mol.with_rinv_origin(site):
            if gauge == "giao":
                h11 = mol.intor("int1e_giao_a11part", comp=9)
            else:
                with mol.with_common_origin(np.asarray(gauge, float)):
                    h11 = mol.intor("int1e_cg_a11part", comp=9)
            e11 = np.einsum("xij,ij->x", h11, dm0, optimize=True).reshape(3, 3)
            e11 = e11 - np.eye(3) * e11.trace()
            if gauge == "giao":
                e11 = e11 + np.einsum("xij,ij->x", mol.intor("int1e_a01gp", comp=9), dm0, optimize=True).reshape(3, 3)
            h01i = mol.intor_asymmetric("int1e_prinvxp", 3)
        para = 2 * np.einsum("xji,yij->xy", dm10, h01i, optimize=True)
        out.append((e11 + para) * ppm)
    del unit
    return np.array(out)


def _shielding_open_shell(scf_obj, result, gauge="giao", nuclei=None, points=None):
    """Orbital shielding of UHF/UKS states: the spin-unrestricted GIAO first-order density of
    catrina.currents.first_order_density (one coupled-perturbed problem per spin), sigma = Tr[D0 h11] +
    Tr[D1 h01] with D1 = sum_spins (M - M^T). It is the orbital (closed-shell-like) part only: for a paramagnetic
    molecule the measured shift also has the contact and pseudocontact terms of the unpaired spin (g and A
    tensors, temperature dependent), which are not included."""
    from catrina.currents import first_order_density
    from pyscf.data import nist
    mol = scf_obj.mol
    nuclei = range(mol.natm) if nuclei is None else nuclei
    sites = [mol.atom_coord(n) for n in nuclei] if points is None else [np.asarray(p, float) for p in points]
    D1, dm0 = first_order_density(scf_obj, result, gauge)
    ppm = nist.ALPHA ** 2 * 1e6
    out = []
    for site in sites:
        with mol.with_rinv_origin(site):
            if gauge == "giao":
                h11 = mol.intor("int1e_giao_a11part", comp=9)
            else:
                with mol.with_common_origin(np.asarray(gauge, float)):
                    h11 = mol.intor("int1e_cg_a11part", comp=9)
            e11 = np.einsum("xij,ij->x", h11, dm0, optimize=True).reshape(3, 3)
            e11 = e11 - np.eye(3) * e11.trace()
            if gauge == "giao":
                e11 = e11 + np.einsum("xij,ij->x", mol.intor("int1e_a01gp", comp=9), dm0, optimize=True).reshape(3, 3)
            h01i = mol.intor_asymmetric("int1e_prinvxp", 3)
        para = np.einsum("xji,yij->xy", D1, h01i, optimize=True)
        out.append((e11 + para) * ppm)
    return np.array(out)


def nics_points(mol, spec):
    """Points of --nics (bohr) with labels: 'ring:1,2,3,4,5,6@0,1' (ring centroid and points along the ring
    normal at the given heights in Angstrom: NICS(0), NICS(1)), 'points:x,y,z;x,y,z' (Angstrom), or
    'atoms:i,j' (midpoints of pairs, e.g. bond NICS). Returns [(label, point, normal or None)]."""
    from catrina.currents import BOHR_A
    out = []
    for part in [x.strip() for x in str(spec).split("|") if x.strip()]:
        kind, _, rest = part.partition(":")
        kind = kind.lower()
        if kind == "ring":
            idx, _, h = rest.partition("@")
            at = [int(x) - 1 for x in idx.split(",")]
            X = np.array([mol.atom_coord(i) for i in at])
            c = X.mean(axis=0)
            _, _, vt = np.linalg.svd(X - c)
            nrm = vt[-1] / np.linalg.norm(vt[-1])
            for hh in [float(x) for x in (h.split(",") if h else ["0", "1"])]:
                out.append((f"NICS({hh:g}) ring {idx}", c + nrm * hh / BOHR_A, nrm))
        elif kind == "points":
            for k, xyz in enumerate(rest.split(";")):
                out.append((f"point {k + 1}", np.array([float(v) for v in xyz.split(",")]) / BOHR_A, None))
        elif kind == "atoms":
            ij = [int(x) - 1 for x in rest.split(",")]
            if len(ij) % 2:
                raise ValueError(f"--nics atoms:{rest}: pairs of atoms (bond midpoints); for a nucleus use --nmr")
            for a_, b_ in zip(ij[::2], ij[1::2]):
                out.append((f"midpoint {a_ + 1}-{b_ + 1}", 0.5 * (mol.atom_coord(a_) + mol.atom_coord(b_)), None))
        else:
            raise ValueError(f"--nics: '{part}' (ring:i,j,k@h1,h2 | points:x,y,z;... | atoms:i,j)")
    return out


def isotropic(tensors):
    return np.array([np.trace(t) / 3 for t in tensors])
